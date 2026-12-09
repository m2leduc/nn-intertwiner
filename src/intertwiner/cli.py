from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import signal
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict
from importlib import resources
from pathlib import Path
from typing import Any, Literal

_fcntl: Any = None
try:
    import fcntl as _fcntl_mod

    _fcntl = _fcntl_mod
except ImportError:
    pass

logger = logging.getLogger(__name__)

TrainTarget = Literal["clifford", "yukawa", "su2_gnn", "qec_bp", "sindy", "all"]
SingleTrainTarget = Literal["clifford", "yukawa", "su2_gnn", "qec_bp", "sindy"]
ALL_TRAIN_TARGETS: tuple[SingleTrainTarget, ...] = (
    "clifford",
    "yukawa",
    "su2_gnn",
    "qec_bp",
    "sindy",
)

def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict RFC 8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj

def _non_negative_int(value: str) -> int:
    iv = int(value)
    if iv < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {iv}")
    return iv

def _positive_int(value: str) -> int:
    iv = int(value)
    if iv < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {iv}")
    return iv

def _non_negative_float(value: str) -> float:
    fv = float(value)
    if not math.isfinite(fv) or fv < 0.0:
        raise argparse.ArgumentTypeError(f"must be a finite float >= 0, got {value!r}")
    return fv

def _positive_float(value: str) -> float:
    fv = float(value)
    if not math.isfinite(fv) or fv <= 0.0:
        raise argparse.ArgumentTypeError(f"must be a finite float > 0, got {value!r}")
    return fv

def _device_arg(value: str) -> str:
    if value in ("auto", "cpu", "cuda"):
        return value
    if value.startswith("cuda:") and value[5:].isdigit():
        return value
    raise argparse.ArgumentTypeError(
        f"invalid device {value!r}; expected 'auto', 'cpu', 'cuda', or 'cuda:<index>'"
    )

def _resolve_device(device_arg: str) -> Any:
    import torch

    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device '{device_arg}', but CUDA is not available.")
    return torch.device(device_arg)

_MIGRATION_SENTINELS: dict[str, tuple[str, ...]] = {
    "01_blackboard_schema.sql": (
        "blackboard_artifacts",
        "verification_certificates",
        "verification_jobs",
        "counterexample_feedback",
        "expr_ast_index",
        "v_cross_module_invariant_matches",
    ),
    "02_artifact_blobs_migration.sql": ("artifact_blobs", "artifact_blob_links"),
}

def _cmd_init_db(dsn: str) -> None:
    import psycopg

    sql_pkg = resources.files("intertwiner.sql")
    scripts = sorted((p for p in sql_pkg.iterdir() if p.name.endswith(".sql")), key=lambda p: p.name)
    with psycopg.connect(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS intertwiner_schema_migrations (
                    script_name TEXT PRIMARY KEY,
                    applied_at  TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            cur.execute("SELECT script_name FROM intertwiner_schema_migrations")
            applied = {str(r[0]) for r in cur.fetchall()}

            for script in scripts:
                if script.name in applied:
                    logger.info("Skipping already-applied migration %s", script.name)
                    print(f"[SKIP] Already applied {script.name}")
                    continue
                sql_text = script.read_text(encoding="utf-8")
                try:
                    cur.execute(sql_text)
                except psycopg.Error as exc:
                    # SQL scripts wrap statements in BEGIN; ... COMMIT;, so an error leaves
                    # the session in PQTRANS_INERROR until explicitly rolled back.
                    try:
                        cur.execute("ROLLBACK")
                    except psycopg.Error:
                        pass
                    # Handle idempotent bootstrap against an already-initialized database
                    if exc.sqlstate in ("42710", "42P07"):
                        sentinels = _MIGRATION_SENTINELS.get(script.name, ())
                        missing_objs: list[str] = []
                        for sentinel in sentinels:
                            cur.execute("SELECT to_regclass(%s)", (sentinel,))
                            row_s = cur.fetchone()
                            if row_s is None or row_s[0] is None:
                                missing_objs.append(sentinel)
                        if missing_objs:
                            raise RuntimeError(
                                f"Migration {script.name} failed with {exc.sqlstate}, "
                                f"and required objects are missing: {missing_objs}."
                            ) from exc
                        logger.info(
                            "Migration %s objects already exist (sqlstate=%s); recording as applied.",
                            script.name,
                            exc.sqlstate,
                        )
                    else:
                        raise
                cur.execute(
                    """
                    INSERT INTO intertwiner_schema_migrations (script_name)
                    VALUES (%s)
                    ON CONFLICT (script_name) DO NOTHING
                    """,
                    (script.name,),
                )
                print(f"[OK] Applied {script.name}")

def _cmd_worker(args: argparse.Namespace) -> None:
    from intertwiner.unified_blackboard_worker import (
        UnifiedAsyncBlackboardWorker,
        UnifiedGateDispatcher,
    )

    dispatcher = UnifiedGateDispatcher(
        gap_binary=args.gap_bin,
        lean_binary=args.lean_bin,
        lake_project_dir=args.lake_dir,
    )
    worker = UnifiedAsyncBlackboardWorker(
        dsn=args.dsn,
        dispatcher=dispatcher,
        poll_interval_sec=args.poll_interval,
        stale_lock_timeout_sec=args.stale_lock_timeout,
        auto_enqueue_lean4=(not args.no_auto_lean4),
    )
    asyncio.run(worker.run_forever())

def _cmd_search(args: argparse.Namespace) -> None:
    from intertwiner.blackboard_controller import PostgresBlackboardStore
    from intertwiner.spin10_yukawa_blackboard import (
        YukawaAdaptiveHyperparams,
        YukawaOuterSearchController,
        _run_full_shooting_and_blob_test,
    )

    if args.dsn is None:
        logger.info("Running offline in-memory shooting demo (PostgreSQL flags ignored without --dsn).")
        demo_rounds = args.rounds if args.rounds > 0 else 6
        asyncio.run(_run_full_shooting_and_blob_test(rounds=demo_rounds))
        return

    store = PostgresBlackboardStore(args.dsn)
    device = _resolve_device(args.device)
    hp = YukawaAdaptiveHyperparams(
        batch_size=args.batch_size,
        adam_steps=args.adam_steps,
        shooting_rounds=args.shooting_rounds,
        max_chi2_accept=args.max_chi2,
        max_mz_chi2_accept=args.max_mz_chi2,
        intermediate_chain=None if args.chain == "none" else args.chain,
        sum_mnu_policy=args.sum_mnu_policy,
        sum_mnu_policy_io=args.sum_mnu_policy_io,
    )
    ctrl = YukawaOuterSearchController(
        store,
        blob_root_dir=args.blob_dir,
        ckpt_root_dir=args.ckpt_dir,
        yukawa_hyperparams=hp,
        device=device,
    )
    max_r = None if args.rounds <= 0 else args.rounds
    asyncio.run(ctrl.run(max_rounds=max_r, sleep_sec=args.sleep))

def _cmd_dashboard(args: argparse.Namespace) -> None:
    from intertwiner.blackboard_dashboard import run_dashboard_cli

    asyncio.run(run_dashboard_cli(args))

_FEEDBACK_CURSORS_FILENAME = "feedback_cursors.json"

def _load_feedback_cursors(ckpt_dir: str | Path) -> dict[str, int]:
    path = Path(ckpt_dir) / _FEEDBACK_CURSORS_FILENAME
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to load persisted feedback cursors from %s: %s", path, exc)
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, int] = {}
    for k, v in raw.items():
        if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            out[k] = v
    return out

def _save_feedback_cursors(ckpt_dir: str | Path, cursors: dict[str, int]) -> None:
    root = Path(ckpt_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / _FEEDBACK_CURSORS_FILENAME
    lock_path = root / f".{_FEEDBACK_CURSORS_FILENAME}.lock"
    with open(lock_path, "a+", encoding="utf-8") as lock_fh:
        if _fcntl is not None:
            _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_EX)
        try:
            # Merge monotonically with on-disk cursors so concurrent trainers never clobber each other
            merged = _load_feedback_cursors(root)
            for k, v in cursors.items():
                merged[k] = max(merged.get(k, 0), int(v))
            tmp_path = root / f".{_FEEDBACK_CURSORS_FILENAME}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
            try:
                with open(tmp_path, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(merged, indent=2, sort_keys=True, allow_nan=False) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_path, path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
            cursors.update(merged)
        finally:
            if _fcntl is not None:
                _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_UN)

async def _ingest_replay_sources(
    gen: Any,
    *,
    dsn: str | None,
    blob_store: Any,
    limit: int,
    after_id: int = 0,
    mark_consumed: bool = False,
) -> tuple[dict[str, int], int]:
    """
    Ingest counterexample feedback and verified blobs without stealing rows from
    other model families (defaults to non-destructive per-family cursor replay).
    """
    if dsn is not None:
        # Keep disk blob I/O off the asyncio event loop by passing blob_store=None here
        # and running sync blob ingestion separately via asyncio.to_thread.
        stats = await gen.ingest_postgres_feedback(
            dsn,
            blob_store=None,
            limit=limit,
            after_id=after_id,
            mark_consumed=mark_consumed,
        )
        new_cursor = max(after_id, int(getattr(gen, "_last_feedback_id", after_id)))
        if blob_store is not None:
            blob_stats = await asyncio.to_thread(
                gen.ingest_feedback, (), blob_store=blob_store, blob_limit=limit
            )
            stats = {
                "negatives_ingested": int(stats.get("negatives_ingested", 0))
                + int(blob_stats.get("negatives_ingested", 0)),
                "positives_ingested": int(stats.get("positives_ingested", 0))
                + int(blob_stats.get("positives_ingested", 0)),
            }
        return stats, new_cursor
    if blob_store is not None:
        stats = await asyncio.to_thread(gen.ingest_feedback, (), blob_store=blob_store, blob_limit=limit)
        return stats, after_id
    return {"negatives_ingested": 0, "positives_ingested": 0}, after_id

def _restore_best_curriculum(curriculum: Any, dicts: Sequence[dict[str, Any]]) -> None:
    """Restore the most advanced curriculum state across dual-model checkpoints without clobbering."""
    valid = [d for d in dicts if isinstance(d, dict) and d]
    if not valid:
        return
    best = max(
        valid,
        key=lambda d: (int(d.get("stage", 0)), float(d.get("difficulty", 0.0)), int(d.get("steps_in_stage", 0))),
    )
    curriculum.restore_from_dict(best)

def _try_load_resume_checkpoint(
    ckpt_store: Any,
    model_family: str,
    build_model: Callable[[dict[str, Any]], Any | None],
    *,
    device: Any,
) -> tuple[Any | None, Any | None]:
    """
    Attempt to resume the latest checkpoint for `model_family`.
    `build_model(arch_config)` returns an instantiated `nn.Module` or `None` if incompatible.
    Re-raises `CheckpointIntegrityError` on tampered/corrupted checkpoints, and falls back
    to `(None, None)` on `RuntimeError` from legacy `state_dict` shape/key mismatches.
    """
    from intertwiner.training_generators_base import CheckpointIntegrityError

    ckpt_hash = ckpt_store.get_latest_hash(model_family)
    if ckpt_hash is None:
        return None, None
    meta = ckpt_store.load_metadata(ckpt_hash)
    arch = meta.get("arch_config", {})
    model = build_model(arch)
    if model is None:
        return None, None
    try:
        manifest = ckpt_store.load_into(model, ckpt_hash, device=device, verify_hash=True)
        return model, manifest
    except CheckpointIntegrityError:
        raise
    except RuntimeError as exc:
        logger.warning(
            "Skipping incompatible %s checkpoint %s (%s); re-initializing.",
            model_family,
            ckpt_hash[:12],
            exc,
        )
        return None, None

async def run_training_targets(
    target: TrainTarget,
    *,
    ckpt_dir: str | Path = "./blackboard_checkpoints",
    blob_dir: str | Path | None = None,
    dsn: str | None = None,
    steps: int | None = None,
    batch_size: int | None = None,
    seed: int = 42,
    device_arg: str = "auto",
    yukawa_mode: Literal["M1_10_126", "M3_10_126_120_scpv", "full_10_126_120"] = "M1_10_126",
    include_type_ii: bool = False,
    feedback_limit: int = 64,
    resume: bool = False,
    qec_iters: int = 8,
    feedback_cursors: dict[str, int] | None = None,
) -> dict[str, Any]:
    """
    Execute one training + checkpointing pass for a single model family or `all`.
    Uses non-destructive per-family feedback cursors (`mark_consumed=False`, `after_id`)
    when `dsn` is provided so overlapping producer_module partitions never starve
    downstream trainers, and loads verified LocalArtifactStore blobs when `blob_dir` exists.
    """
    from intertwiner.off_blackboard_store import LocalArtifactStore
    from intertwiner.training_generators_base import ContentAddressedCheckpointStore

    device = _resolve_device(device_arg)
    ckpt_store = ContentAddressedCheckpointStore(ckpt_dir)
    blob_store = None
    if blob_dir is not None:
        if Path(blob_dir).exists():
            blob_store = LocalArtifactStore(blob_dir)
        else:
            logger.warning("Requested --blob-dir %s does not exist; skipping blob replay.", blob_dir)

    if feedback_cursors is not None:
        cursors = feedback_cursors
    elif dsn is not None:
        cursors = _load_feedback_cursors(ckpt_dir)
    else:
        cursors = {}
    targets: tuple[SingleTrainTarget, ...] = ALL_TRAIN_TARGETS if target == "all" else (target,)
    results: dict[str, Any] = {}
    t_start = time.perf_counter()

    yukawa_cursor_key = f"yukawa_flow_{yukawa_mode}_{'t2' if include_type_ii else 't1'}"
    for idx, fam in enumerate(targets):
        fam_seed = seed + 101 * idx
        t0 = time.perf_counter()
        fam_cursor = cursors.get(fam, 0)

        if fam == "clifford":
            from intertwiner.clifford_bridge_proposer import SpinEquivariantBivectorLayer
            from intertwiner.clifford_yukawa_generator import (
                CliffordRealFormGenerator,
                RealFormFeasibilityNet,
                train_clifford_bivector_and_feasibility,
            )

            gen_cl = CliffordRealFormGenerator(seed=fam_seed, device=device)
            ing, cursors[fam] = await _ingest_replay_sources(
                gen_cl, dsn=dsn, blob_store=blob_store, limit=feedback_limit, after_id=fam_cursor
            )
            feas_net = None
            biv_layer = None
            if resume:
                restored_currs: list[dict[str, Any]] = []

                def _build_feas(arch_f: dict[str, Any]) -> Any | None:
                    saved_in = int(arch_f.get("in_dim", 10))
                    saved_hid = int(arch_f.get("hidden_dim", 32))
                    if saved_in != 10 or not bool(arch_f.get("use_layernorm", False)):
                        logger.warning("Skipping legacy/incompatible clifford_feasibility: %s", arch_f)
                        return None
                    return RealFormFeasibilityNet(in_dim=saved_in, hidden_dim=saved_hid)

                feas_net, man_f = _try_load_resume_checkpoint(
                    ckpt_store, "clifford_feasibility", _build_feas, device=device
                )
                if man_f is not None:
                    restored_currs.append(man_f.curriculum)

                def _build_biv(arch_b: dict[str, Any], gen_cl: Any = gen_cl) -> Any | None:
                    if arch_b.get("signature", [2, 1]) != [2, 1] or arch_b.get("subalgebra", "sl2r") != "sl2r":
                        logger.warning("Skipping clifford_biv due to arch_config mismatch: %s", arch_b)
                        return None
                    alg21 = gen_cl.get_algebra((2, 1))
                    return SpinEquivariantBivectorLayer(alg21, c_in=3, c_out=3)

                biv_layer, man_b = _try_load_resume_checkpoint(
                    ckpt_store, "clifford_biv_2_1_sl2r", _build_biv, device=device
                )
                if man_b is not None:
                    restored_currs.append(man_b.curriculum)

                _restore_best_curriculum(gen_cl.curriculum, restored_currs)

            out = await asyncio.to_thread(
                train_clifford_bivector_and_feasibility,
                gen_cl,
                feas_net=feas_net,
                biv_layer=biv_layer,
                steps=steps if steps is not None else 120,
                batch_size=batch_size if batch_size is not None else 32,
                checkpoint_store=ckpt_store,
            )
            results["clifford"] = {
                "ingested": ing,
                "metrics": {
                    "feasibility_acc": out["feasibility_acc"],
                    "bivector_loss": out["bivector_loss"],
                    **(
                        {"rotor_equivariance_err": out["rotor_equivariance_err"]}
                        if "rotor_equivariance_err" in out
                        else {}
                    ),
                    **(
                        {"spin21_rotor_equivariance_err": out["spin21_rotor_equivariance_err"]}
                        if "spin21_rotor_equivariance_err" in out
                        else {}
                    ),
                },
                "manifests": {k: asdict(v) for k, v in out["manifests"].items()},
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            }

        elif fam == "yukawa":
            from intertwiner.clifford_yukawa_generator import (
                CONDITION_DIM,
                ConditionalYukawaFlowPrior,
                Spin10YukawaForwardGenerator,
                train_yukawa_flow_prior,
            )
            from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
            from intertwiner.spin10_yukawa_observables import DifferentiableSpin10MassExtractor

            basis = Spin10YukawaBasis(device=device)
            extractor = DifferentiableSpin10MassExtractor(basis).to(device)
            gen_yk = Spin10YukawaForwardGenerator(
                extractor,
                mode=yukawa_mode,
                include_type_ii=include_type_ii,
                max_replay_chi2=250.0,
                seed=fam_seed,
            )
            yk_after = cursors.get(yukawa_cursor_key, cursors.get("yukawa", 0))
            ing, cursors[yukawa_cursor_key] = await _ingest_replay_sources(
                gen_yk, dsn=dsn, blob_store=blob_store, limit=feedback_limit, after_id=yk_after
            )
            flow = None
            if resume:

                def _build_flow(arch_y: dict[str, Any], gen_yk: Any = gen_yk) -> Any | None:
                    saved_theta_dim = int(arch_y.get("theta_dim", gen_yk.codec.dim))
                    saved_cond_dim = int(arch_y.get("cond_dim", CONDITION_DIM))
                    if saved_theta_dim != gen_yk.codec.dim or saved_cond_dim != CONDITION_DIM:
                        logger.warning(
                            "Skipping yukawa checkpoint due to dimension mismatch "
                            "(saved theta_dim=%d, cond_dim=%d vs expected %d, %d).",
                            saved_theta_dim,
                            saved_cond_dim,
                            gen_yk.codec.dim,
                            CONDITION_DIM,
                        )
                        return None
                    return ConditionalYukawaFlowPrior(
                        theta_dim=saved_theta_dim,
                        cond_dim=saved_cond_dim,
                        hidden_dim=int(arch_y.get("hidden_dim", 96)),
                        n_layers=int(arch_y.get("n_layers", 6)),
                    )

                flow, man_y = _try_load_resume_checkpoint(
                    ckpt_store, gen_yk.model_family, _build_flow, device=device
                )
                if man_y is not None:
                    gen_yk.curriculum.restore_from_dict(man_y.curriculum)

            _, stats = await asyncio.to_thread(
                train_yukawa_flow_prior,
                gen_yk,
                flow=flow,
                steps=steps if steps is not None else 120,
                batch_size=batch_size if batch_size is not None else 64,
                checkpoint_store=ckpt_store,
            )
            man = stats["manifest"]
            yk_metrics: dict[str, Any] = {
                "initial_nll": stats["initial_nll"],
                "final_nll": stats["final_nll"],
                "neg_margin_loss": stats["neg_margin_loss"],
            }
            for extra_k in ("skipped_mode_blobs", "skipped_high_chi2_blobs", "warm_start_validation"):
                if extra_k in stats:
                    yk_metrics[extra_k] = stats[extra_k]
            results["yukawa"] = {
                "ingested": ing,
                "metrics": yk_metrics,
                "manifests": {"yukawa_flow": asdict(man)} if man is not None else {},
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            }

        elif fam == "su2_gnn":
            from intertwiner.equivariant_simplicial_gnn import GaugeEquivariantSimplicialLayer
            from intertwiner.gnn_training_generator import (
                SU2LatticeRGGenerator,
                train_gauge_equivariant_simplicial_rg,
            )

            gen_su2 = SU2LatticeRGGenerator(seed=fam_seed, device=device)
            ing, cursors[fam] = await _ingest_replay_sources(
                gen_su2, dsn=dsn, blob_store=blob_store, limit=feedback_limit, after_id=fam_cursor
            )
            layer = None
            if resume:

                def _build_su2(arch_g: dict[str, Any]) -> Any | None:
                    return GaugeEquivariantSimplicialLayer(hidden_dim=int(arch_g.get("hidden_dim", 16)))

                layer, man_g = _try_load_resume_checkpoint(
                    ckpt_store, gen_su2.model_family, _build_su2, device=device
                )
                if man_g is not None:
                    gen_su2.curriculum.restore_from_dict(man_g.curriculum)

            _, stats = await asyncio.to_thread(
                train_gauge_equivariant_simplicial_rg,
                gen_su2,
                layer=layer,
                steps=steps if steps is not None else 40,
                batch_size=batch_size if batch_size is not None else 3,
                checkpoint_store=ckpt_store,
            )
            man = stats["manifest"]
            results["su2_gnn"] = {
                "ingested": ing,
                "metrics": {
                    "initial_loss": stats["initial_loss"],
                    "final_loss": stats["final_loss"],
                    "train_rel_rg_err": stats["train_rel_rg_err"],
                    "ood_rel_rg_err": stats["ood_rel_rg_err"],
                    "gauge_equivariance_err": stats["gauge_equivariance_err"],
                    **(
                        {"mc_noise_floor_rel": stats["mc_noise_floor_rel"]}
                        if "mc_noise_floor_rel" in stats
                        else {}
                    ),
                },
                "manifests": {"su2_simplicial_rg": asdict(man)} if man is not None else {},
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            }

        elif fam == "qec_bp":
            from intertwiner.equivariant_simplicial_gnn import EquivariantTannerNeuralBP
            from intertwiner.gnn_training_generator import (
                QECTannerTrainingGenerator,
                train_equivariant_tanner_bp,
            )

            gen_qec = QECTannerTrainingGenerator(seed=fam_seed, device=device)
            ing, cursors[fam] = await _ingest_replay_sources(
                gen_qec, dsn=dsn, blob_store=blob_store, limit=feedback_limit, after_id=fam_cursor
            )
            decoder = None
            n_iters = qec_iters
            if resume:

                def _build_qec(arch_q: dict[str, Any], n_iters: int = n_iters) -> Any | None:
                    saved_iters = int(arch_q.get("n_iters", n_iters))
                    if saved_iters != n_iters:
                        return None
                    return EquivariantTannerNeuralBP(n_iters=n_iters)

                decoder, man_q = _try_load_resume_checkpoint(
                    ckpt_store, gen_qec.model_family, _build_qec, device=device
                )
                if man_q is not None:
                    gen_qec.curriculum.restore_from_dict(man_q.curriculum)

            _, stats = await asyncio.to_thread(
                train_equivariant_tanner_bp,
                gen_qec,
                decoder=decoder,
                n_iters=n_iters,
                steps=steps if steps is not None else 60,
                codes_per_step=batch_size if batch_size is not None else 3,
                checkpoint_store=ckpt_store,
            )
            man = stats["manifest"]
            results["qec_bp"] = {
                "ingested": ing,
                "metrics": {
                    "initial_loss": stats["initial_loss"],
                    "final_loss": stats["final_loss"],
                    "mined_stalled_syndromes": stats["mined_stalled_syndromes"],
                    "n_iters": n_iters,
                    **(
                        {"mean_damp_alpha": stats["mean_damp_alpha"]}
                        if "mean_damp_alpha" in stats
                        else {}
                    ),
                    "ood_metrics": stats["ood_metrics"],
                    **(
                        {"plain_bp_ood_metrics": stats["plain_bp_ood_metrics"]}
                        if "plain_bp_ood_metrics" in stats
                        else {}
                    ),
                },
                "manifests": {"qec_tanner_neural_bp": asdict(man)} if man is not None else {},
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            }

        elif fam == "sindy":
            from intertwiner.sindy_training_generator import (
                INVARIANT_FEATURE_DIM,
                MAX_AMBIENT_DIM,
                TERM_FEATURE_DIM,
                TRAJ_GEOM_FEATURE_DIM,
                AmortizedAIPoincareEstimator,
                SINDyPrunerNet,
                SINDyTrajectoryGenerator,
                train_sindy_and_amortized_poincare,
            )

            gen_sindy = SINDyTrajectoryGenerator(seed=fam_seed, device=device)
            ing, cursors[fam] = await _ingest_replay_sources(
                gen_sindy, dsn=dsn, blob_store=blob_store, limit=feedback_limit, after_id=fam_cursor
            )
            p_net = None
            s_net = None
            if resume:
                restored_sindy_currs: list[dict[str, Any]] = []

                def _build_p(arch_p: dict[str, Any]) -> Any | None:
                    if (
                        int(arch_p.get("max_dim", MAX_AMBIENT_DIM)) != MAX_AMBIENT_DIM
                        or int(arch_p.get("geom_dim", TRAJ_GEOM_FEATURE_DIM)) != TRAJ_GEOM_FEATURE_DIM
                    ):
                        logger.warning("Skipping amortized_ai_poincare: arch mismatch %s", arch_p)
                        return None
                    return AmortizedAIPoincareEstimator(
                        max_dim=MAX_AMBIENT_DIM,
                        geom_dim=TRAJ_GEOM_FEATURE_DIM,
                        ctx_dim=int(arch_p.get("ctx_dim", 32)),
                        hidden_dim=int(arch_p.get("hidden_dim", 96)),
                    )

                p_net, man_p = _try_load_resume_checkpoint(
                    ckpt_store, "amortized_ai_poincare", _build_p, device=device
                )
                if man_p is not None:
                    restored_sindy_currs.append(man_p.curriculum)

                def _build_s(arch_s: dict[str, Any]) -> Any | None:
                    if (
                        int(arch_s.get("inv_in_dim", INVARIANT_FEATURE_DIM)) != INVARIANT_FEATURE_DIM
                        or int(arch_s.get("term_in_dim", TERM_FEATURE_DIM)) != TERM_FEATURE_DIM
                    ):
                        logger.warning("Skipping sindy_cegar_pruner: arch mismatch %s", arch_s)
                        return None
                    return SINDyPrunerNet(
                        inv_in_dim=INVARIANT_FEATURE_DIM,
                        term_in_dim=TERM_FEATURE_DIM,
                        hidden_dim=int(arch_s.get("hidden_dim", 64)),
                    )

                s_net, man_s = _try_load_resume_checkpoint(
                    ckpt_store, "sindy_cegar_pruner", _build_s, device=device
                )
                if man_s is not None:
                    restored_sindy_currs.append(man_s.curriculum)

                _restore_best_curriculum(gen_sindy.curriculum, restored_sindy_currs)

            _, _, stats = await asyncio.to_thread(
                train_sindy_and_amortized_poincare,
                gen_sindy,
                poincare_net=p_net,
                pruner_net=s_net,
                steps=steps if steps is not None else 80,
                batch_size=batch_size if batch_size is not None else 10,
                checkpoint_store=ckpt_store,
            )
            sindy_metrics: dict[str, Any] = {
                "initial_dim_mae": stats["initial_dim_mae"],
                "final_dim_mae": stats["final_dim_mae"],
                "final_denoise_loss": stats["final_denoise_loss"],
                "final_inv_acc": stats["final_inv_acc"],
                "final_term_acc": stats["final_term_acc"],
            }
            for extra_k in (
                "cegar_2loop_fp_rate",
                "high_noise_cegar_2loop_fp_rate",
                "term_precision",
                "term_recall",
                "unseen_family_dim_mae",
                "unseen_family_inv_acc",
                "unseen_family_term_acc",
            ):
                if extra_k in stats:
                    sindy_metrics[extra_k] = stats[extra_k]
            results["sindy"] = {
                "ingested": ing,
                "metrics": sindy_metrics,
                "manifests": {k: asdict(v) for k, v in stats["manifests"].items()},
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            }

        # Persist feedback cursor immediately after each family completes so mid-`all` crashes never lose progress
        if dsn is not None and cursors:
            _save_feedback_cursors(ckpt_dir, cursors)

    if dsn is not None and cursors:
        _save_feedback_cursors(ckpt_dir, cursors)
        from intertwiner.blackboard_controller import ProducerName
        from intertwiner.training_generators_base import ack_feedback_watermark_in_postgres

        yukawa_keys = tuple(sorted(k for k in cursors if k.startswith("yukawa_flow_"))) or (
            yukawa_cursor_key,
        )
        producer_families: dict[ProducerName, tuple[str, ...]] = {
            "clifford_gatr": ("clifford",),
            "bridge_opt": ("clifford", *yukawa_keys),
            "rg_generator": (*yukawa_keys, "sindy"),
            "equivariant_gnn": ("su2_gnn", "qec_bp"),
            "jet_sindy": ("su2_gnn", "sindy"),
        }
        watermarks: dict[ProducerName, int] = {}
        for prod, sharing_fams in producer_families.items():
            if all(cursors.get(sf, 0) > 0 for sf in sharing_fams):
                watermarks[prod] = min(cursors[sf] for sf in sharing_fams)
        if watermarks:
            try:
                await ack_feedback_watermark_in_postgres(dsn, watermarks)
            except Exception as exc:
                logger.warning("Failed to acknowledge counterexample feedback watermarks: %s", exc)

    return {
        "target": target,
        "device": str(device),
        "ckpt_dir": str(Path(ckpt_dir).resolve()),
        "blob_dir": str(Path(blob_dir).resolve()) if blob_dir is not None else None,
        "total_elapsed_sec": round(time.perf_counter() - t_start, 3),
        "results": results,
    }

def _render_train_summary(report: dict[str, Any]) -> str:
    lines = [
        "=" * 92,
        f" INTERTWINER TRAINING REPORT  |  target={report['target']}  |  device={report['device']}",
        f" checkpoints: {report['ckpt_dir']}",
        "=" * 92,
    ]
    for fam, info in report["results"].items():
        ing = info["ingested"]
        tags = ", ".join(m["model_version_tag"] for m in info["manifests"].values())
        lines.append(
            f"  [{fam:8s}] time={info['elapsed_sec']:.2f}s | "
            f"replay(pos={ing['positives_ingested']}, neg={ing['negatives_ingested']}) | ckpt={tags}"
        )
        m_items = [
            f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in info["metrics"].items()
            if not isinstance(v, dict)
        ]
        if m_items:
            lines.append("             " + "  ".join(m_items))
    lines.append("=" * 92)
    return "\n".join(lines)

async def _cmd_train_async(args: argparse.Namespace) -> None:
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, RuntimeError):
            pass

    feedback_cursors: dict[str, int] = _load_feedback_cursors(args.ckpt_dir) if args.dsn is not None else {}
    cycle = 0
    while not stop_event.is_set():
        cycle += 1
        try:
            report = await run_training_targets(
                args.target,
                ckpt_dir=args.ckpt_dir,
                blob_dir=args.blob_dir,
                dsn=args.dsn,
                steps=args.steps,
                batch_size=args.batch_size,
                seed=args.seed + (cycle - 1) * 997,
                device_arg=args.device,
                yukawa_mode=args.mode,
                include_type_ii=args.type_ii,
                feedback_limit=args.feedback_limit,
                resume=(args.resume or cycle > 1),
                qec_iters=args.qec_iters,
                feedback_cursors=feedback_cursors,
            )
            if args.json:
                print(json.dumps(_sanitize_json(report), indent=2, default=str, allow_nan=False))
            else:
                print(_render_train_summary(report))
            sys.stdout.flush()
        except asyncio.CancelledError:
            break
        except Exception as exc:
            if args.loop_interval <= 0.0:
                raise
            logger.exception("Training cycle %d failed: %s; retrying after %.1fs.", cycle, exc, args.loop_interval)

        if args.loop_interval <= 0.0:
            break
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=args.loop_interval)
        except TimeoutError:
            pass

def _cmd_train(args: argparse.Namespace) -> None:
    asyncio.run(_cmd_train_async(args))

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="intertwiner", description="Symbolic Physics Blackboard CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-db", help="Apply PostgreSQL DDL and blob migration")
    p_init.add_argument("--dsn", required=True, help="PostgreSQL DSN")

    p_work = sub.add_parser("worker", help="Run UnifiedAsyncBlackboardWorker daemon")
    p_work.add_argument("--dsn", required=True, help="PostgreSQL DSN")
    p_work.add_argument("--gap-bin", default="gap")
    p_work.add_argument("--lean-bin", default="lean")
    p_work.add_argument("--lake-dir", default=None)
    p_work.add_argument("--poll-interval", type=_positive_float, default=2.0)
    p_work.add_argument("--stale-lock-timeout", type=_positive_float, default=300.0)
    p_work.add_argument("--no-auto-lean4", action="store_true")

    p_search = sub.add_parser("search", help="Run 4-arm NO/IO shooting outer controller")
    p_search.add_argument("--dsn", default=None, help="PostgreSQL DSN (omit for in-memory test)")
    p_search.add_argument("--blob-dir", default="./blackboard_blobs")
    p_search.add_argument("--ckpt-dir", default="./blackboard_checkpoints")
    p_search.add_argument("--rounds", type=_non_negative_int, default=0, help="0 = infinite in PG mode")
    p_search.add_argument("--sleep", type=_non_negative_float, default=2.0)
    p_search.add_argument("--device", default="auto", type=_device_arg)
    p_search.add_argument("--batch-size", type=_positive_int, default=64)
    p_search.add_argument("--adam-steps", type=_non_negative_int, default=600)
    p_search.add_argument("--shooting-rounds", type=_positive_int, default=2)
    p_search.add_argument("--max-chi2", type=_positive_float, default=25.0)
    p_search.add_argument("--max-mz-chi2", type=_positive_float, default=35.0)
    p_search.add_argument(
        "--chain",
        default="PS_422",
        choices=["PS_422", "PS_422D", "LR_3221", "LR_3221D", "none"],
        help="Two-stage intermediate breaking chain (or 'none' for 1-stage SM)",
    )
    p_search.add_argument(
        "--sum-mnu-policy",
        default="desi_dr2_lcdm",
        choices=["desi_dr2_lcdm", "desi_dr2_lensing", "planck_2018", "desi_dr2_w0wa"],
    )
    p_search.add_argument(
        "--sum-mnu-policy-io",
        default="planck_2018",
        choices=["desi_dr2_lcdm", "desi_dr2_lensing", "planck_2018", "desi_dr2_w0wa"],
    )

    p_dash = sub.add_parser("dashboard", help="Inspect PostgreSQL blackboard or offline blobs")
    p_dash.add_argument("--dsn", default=None)
    p_dash.add_argument("--blob-dir", default=None)
    p_dash.add_argument("--chain", default="PS_422", choices=["PS_422", "PS_422D", "LR_3221", "LR_3221D"])
    p_dash.add_argument("--top", type=_positive_int, default=10)
    p_dash.add_argument("--include-refuted", action="store_true")
    p_dash.add_argument("--verify-blobs", action="store_true")
    p_dash.add_argument("--json", action="store_true")
    p_dash.add_argument("--watch", type=_non_negative_float, default=0.0)

    p_train = sub.add_parser(
        "train",
        help="Train neural generators (clifford, yukawa, su2_gnn, qec_bp, sindy, or all)",
    )
    p_train.add_argument(
        "target",
        nargs="?",
        default="all",
        choices=["clifford", "yukawa", "su2_gnn", "qec_bp", "sindy", "all"],
        help="Model family to train (default: all)",
    )
    p_train.add_argument("--dsn", default=None, help="Optional PostgreSQL DSN to read counterexample_feedback")
    p_train.add_argument("--blob-dir", default=None, help="Optional LocalArtifactStore root for positive blob replay")
    p_train.add_argument("--ckpt-dir", default="./blackboard_checkpoints", help="Content-addressed checkpoint root")
    p_train.add_argument("--steps", type=_non_negative_int, default=None, help="Override training steps per family")
    p_train.add_argument("--batch-size", type=_positive_int, default=None, help="Override batch size per family")
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--device", default="auto", type=_device_arg)
    p_train.add_argument(
        "--mode",
        default="M1_10_126",
        choices=["M1_10_126", "M3_10_126_120_scpv", "full_10_126_120"],
        help="Spin(10) Yukawa texture mode (for target=yukawa|all)",
    )
    p_train.add_argument("--type-ii", action="store_true", help="Include Type-II seesaw in Yukawa flow prior")
    p_train.add_argument("--qec-iters", type=_positive_int, default=8, help="BP iterations for QEC Tanner Neural BP")
    p_train.add_argument("--feedback-limit", type=_positive_int, default=64, help="Max counterexample rows per cycle")
    p_train.add_argument("--resume", action="store_true", help="Resume from latest checkpoint when available")
    p_train.add_argument(
        "--loop-interval",
        type=_non_negative_float,
        default=0.0,
        help="Background trainer sleep seconds (0 = one-shot)",
    )
    p_train.add_argument("--json", action="store_true", help="Emit JSON report")

    return parser

def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)
    if args.command == "init-db":
        _cmd_init_db(args.dsn)
    elif args.command == "worker":
        _cmd_worker(args)
    elif args.command == "search":
        _cmd_search(args)
    elif args.command == "dashboard":
        _cmd_dashboard(args)
    elif args.command == "train":
        _cmd_train(args)
