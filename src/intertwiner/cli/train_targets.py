from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Literal

from .train_helpers import (
    _ingest_replay_sources,
    _load_persisted_replay,
    _restore_best_curriculum,
    _save_persisted_replay,
    _try_load_resume_checkpoint,
)

if TYPE_CHECKING:
    import torch

    from intertwiner._contracts import TrainTargetResultDict
    from intertwiner.off_blackboard_store import LocalArtifactStore
    from intertwiner.training_generators_base import ContentAddressedCheckpointStore

logger = logging.getLogger(__name__)


async def _train_clifford_target(
    *,
    ckpt_store: ContentAddressedCheckpointStore,
    blob_store: LocalArtifactStore | None,
    dsn: str | None,
    steps: int | None,
    batch_size: int | None,
    fam_seed: int,
    device: torch.device | None,
    feedback_limit: int,
    resume: bool,
    fam_cursor: int,
) -> tuple[TrainTargetResultDict, int]:
    from intertwiner.clifford_bridge_proposer import SpinEquivariantBivectorLayer
    from intertwiner.clifford_yukawa_generator import (
        CliffordRealFormGenerator,
        RealFormFeasibilityNet,
        train_clifford_bivector_and_feasibility,
    )

    t0 = time.perf_counter()
    gen_cl = CliffordRealFormGenerator(seed=fam_seed, device=device)
    if resume:
        await asyncio.to_thread(_load_persisted_replay, gen_cl, ckpt_store.root, "clifford")
    ing, new_cursor = await _ingest_replay_sources(
        gen_cl, dsn=dsn, blob_store=blob_store, limit=feedback_limit, after_id=fam_cursor
    )
    feas_net = None
    biv_layer = None
    if resume:
        restored_currs: list[dict[str, Any]] = []

        def _build_feas(arch_f: dict[str, Any]) -> RealFormFeasibilityNet | None:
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

        def _build_biv(
            arch_b: dict[str, Any], gen_cl: CliffordRealFormGenerator = gen_cl
        ) -> SpinEquivariantBivectorLayer | None:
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
    await asyncio.to_thread(_save_persisted_replay, gen_cl, ckpt_store.root, "clifford")
    metrics: dict[str, Any] = {
        "feasibility_acc": out["feasibility_acc"],
        "bivector_loss": out["bivector_loss"],
    }
    for opt_k in ("ood_feasibility_acc", "rotor_equivariance_err", "spin21_rotor_equivariance_err"):
        if opt_k in out:
            metrics[opt_k] = out[opt_k]
    return {
        "ingested": ing,
        "metrics": metrics,
        "manifests": {k: asdict(v) for k, v in out["manifests"].items()},
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }, new_cursor


async def _train_yukawa_target(
    *,
    ckpt_store: ContentAddressedCheckpointStore,
    blob_store: LocalArtifactStore | None,
    dsn: str | None,
    steps: int | None,
    batch_size: int | None,
    fam_seed: int,
    device: torch.device | None,
    yukawa_mode: Literal["M1_10_126", "M3_10_126_120_scpv", "full_10_126_120"],
    include_type_ii: bool,
    feedback_limit: int,
    resume: bool,
    yk_after: int,
) -> tuple[TrainTargetResultDict, int]:
    from intertwiner.clifford_yukawa_generator import (
        CONDITION_DIM,
        ConditionalYukawaFlowPrior,
        Spin10YukawaForwardGenerator,
        train_yukawa_flow_prior,
    )
    from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
    from intertwiner.spin10_yukawa_observables import DifferentiableSpin10MassExtractor

    t0 = time.perf_counter()
    basis = Spin10YukawaBasis(device=device)
    extractor = DifferentiableSpin10MassExtractor(basis).to(device)
    gen_yk = Spin10YukawaForwardGenerator(
        extractor,
        mode=yukawa_mode,
        include_type_ii=include_type_ii,
        max_replay_chi2=250.0,
        seed=fam_seed,
    )
    if resume:
        await asyncio.to_thread(_load_persisted_replay, gen_yk, ckpt_store.root, gen_yk.model_family)
    ing, new_cursor = await _ingest_replay_sources(
        gen_yk,
        dsn=dsn,
        blob_store=blob_store,
        limit=feedback_limit,
        blob_limit=max(feedback_limit, 256),
        after_id=yk_after,
    )
    flow = None
    if resume:

        def _build_flow(
            arch_y: dict[str, Any], gen_yk: Any = gen_yk
        ) -> ConditionalYukawaFlowPrior | None:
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
    await asyncio.to_thread(_save_persisted_replay, gen_yk, ckpt_store.root, gen_yk.model_family)
    man = stats["manifest"]
    yk_metrics: dict[str, Any] = {
        "initial_nll": stats["initial_nll"],
        "final_nll": stats["final_nll"],
        "neg_margin_loss": stats["neg_margin_loss"],
    }
    for extra_k in ("skipped_mode_blobs", "skipped_high_chi2_blobs", "warm_start_validation"):
        if extra_k in stats:
            yk_metrics[extra_k] = stats[extra_k]
    return {
        "ingested": ing,
        "metrics": yk_metrics,
        "manifests": {"yukawa_flow": asdict(man)} if man is not None else {},
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }, new_cursor


async def _train_su2_gnn_target(
    *,
    ckpt_store: ContentAddressedCheckpointStore,
    blob_store: LocalArtifactStore | None,
    dsn: str | None,
    steps: int | None,
    batch_size: int | None,
    fam_seed: int,
    device: torch.device | None,
    feedback_limit: int,
    resume: bool,
    fam_cursor: int,
) -> tuple[TrainTargetResultDict, int]:
    from intertwiner.equivariant_simplicial_gnn import GaugeEquivariantSimplicialLayer
    from intertwiner.gnn_training_generator import (
        SU2LatticeRGGenerator,
        train_gauge_equivariant_simplicial_rg,
    )

    t0 = time.perf_counter()
    gen_su2 = SU2LatticeRGGenerator(seed=fam_seed, device=device)
    if resume:
        await asyncio.to_thread(_load_persisted_replay, gen_su2, ckpt_store.root, "su2_gnn")
    ing, new_cursor = await _ingest_replay_sources(
        gen_su2, dsn=dsn, blob_store=blob_store, limit=feedback_limit, after_id=fam_cursor
    )
    layer = None
    n_smear_steps = 2
    smear_dt = 0.25
    if resume:
        su2_cfg: dict[str, Any] = {"n_smear_steps": n_smear_steps, "smear_dt": smear_dt}

        def _build_su2(
            arch_g: dict[str, Any], su2_cfg: dict[str, Any] = su2_cfg
        ) -> GaugeEquivariantSimplicialLayer | None:
            su2_cfg["n_smear_steps"] = int(arch_g.get("n_smear_steps", su2_cfg["n_smear_steps"]))
            su2_cfg["smear_dt"] = float(arch_g.get("smear_dt", su2_cfg["smear_dt"]))
            return GaugeEquivariantSimplicialLayer(hidden_dim=int(arch_g.get("hidden_dim", 16)))

        layer, man_g = _try_load_resume_checkpoint(
            ckpt_store, gen_su2.model_family, _build_su2, device=device
        )
        if man_g is not None:
            gen_su2.curriculum.restore_from_dict(man_g.curriculum)
            n_smear_steps = int(su2_cfg["n_smear_steps"])
            smear_dt = float(su2_cfg["smear_dt"])

    _, stats = await asyncio.to_thread(
        train_gauge_equivariant_simplicial_rg,
        gen_su2,
        layer=layer,
        n_smear_steps=n_smear_steps,
        smear_dt=smear_dt,
        steps=steps if steps is not None else 40,
        batch_size=batch_size if batch_size is not None else 3,
        checkpoint_store=ckpt_store,
    )
    await asyncio.to_thread(_save_persisted_replay, gen_su2, ckpt_store.root, "su2_gnn")
    man = stats["manifest"]
    metrics: dict[str, Any] = {
        "initial_loss": stats["initial_loss"],
        "final_loss": stats["final_loss"],
        "train_rel_rg_err": stats["train_rel_rg_err"],
        "ood_rel_rg_err": stats["ood_rel_rg_err"],
        "gauge_equivariance_err": stats["gauge_equivariance_err"],
    }
    if "mc_noise_floor_rel" in stats:
        metrics["mc_noise_floor_rel"] = stats["mc_noise_floor_rel"]
    return {
        "ingested": ing,
        "metrics": metrics,
        "manifests": {"su2_simplicial_rg": asdict(man)} if man is not None else {},
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }, new_cursor


async def _train_qec_bp_target(
    *,
    ckpt_store: ContentAddressedCheckpointStore,
    blob_store: LocalArtifactStore | None,
    dsn: str | None,
    steps: int | None,
    batch_size: int | None,
    fam_seed: int,
    device: torch.device | None,
    feedback_limit: int,
    resume: bool,
    qec_iters: int | None,
    fam_cursor: int,
) -> tuple[TrainTargetResultDict, int]:
    from intertwiner.equivariant_simplicial_gnn import EquivariantTannerNeuralBP
    from intertwiner.gnn_training_generator import (
        QECTannerTrainingGenerator,
        train_equivariant_tanner_bp,
    )

    t0 = time.perf_counter()
    gen_qec = QECTannerTrainingGenerator(seed=fam_seed, device=device)
    if resume:
        await asyncio.to_thread(_load_persisted_replay, gen_qec, ckpt_store.root, "qec_bp")
    ing, new_cursor = await _ingest_replay_sources(
        gen_qec, dsn=dsn, blob_store=blob_store, limit=feedback_limit, after_id=fam_cursor
    )
    decoder = None
    n_iters = qec_iters if qec_iters is not None else 8
    resolved_iters = [n_iters]
    if resume:

        def _build_qec(
            arch_q: dict[str, Any],
            requested_iters: int | None = qec_iters,
            res_box: list[int] = resolved_iters,
        ) -> EquivariantTannerNeuralBP | None:
            saved_iters = int(arch_q.get("n_iters", res_box[0]))
            if requested_iters is not None and saved_iters != requested_iters:
                return None
            res_box[0] = saved_iters
            return EquivariantTannerNeuralBP(n_iters=saved_iters)

        decoder, man_q = _try_load_resume_checkpoint(
            ckpt_store, gen_qec.model_family, _build_qec, device=device
        )
        if man_q is not None:
            gen_qec.curriculum.restore_from_dict(man_q.curriculum)
            n_iters = resolved_iters[0]

    _, stats = await asyncio.to_thread(
        train_equivariant_tanner_bp,
        gen_qec,
        decoder=decoder,
        n_iters=n_iters,
        steps=steps if steps is not None else 60,
        codes_per_step=batch_size if batch_size is not None else 3,
        checkpoint_store=ckpt_store,
    )
    await asyncio.to_thread(_save_persisted_replay, gen_qec, ckpt_store.root, "qec_bp")
    man = stats["manifest"]
    metrics: dict[str, Any] = {
        "initial_loss": stats["initial_loss"],
        "final_loss": stats["final_loss"],
        "mined_stalled_syndromes": stats["mined_stalled_syndromes"],
        "n_iters": n_iters,
        "ood_metrics": stats["ood_metrics"],
    }
    for opt_k in ("mean_damp_alpha", "plain_bp_ood_metrics"):
        if opt_k in stats:
            metrics[opt_k] = stats[opt_k]
    return {
        "ingested": ing,
        "metrics": metrics,
        "manifests": {"qec_tanner_neural_bp": asdict(man)} if man is not None else {},
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }, new_cursor


async def _train_sindy_target(
    *,
    ckpt_store: ContentAddressedCheckpointStore,
    blob_store: LocalArtifactStore | None,
    dsn: str | None,
    steps: int | None,
    batch_size: int | None,
    fam_seed: int,
    device: torch.device | None,
    feedback_limit: int,
    resume: bool,
    fam_cursor: int,
) -> tuple[TrainTargetResultDict, int]:
    from intertwiner.sindy_training_generator import (
        INVARIANT_FEATURE_DIM,
        MAX_AMBIENT_DIM,
        POINCARE_ENCODER_TYPE,
        SCALE_SUMMARY_DIM,
        SPECTRAL_TOKEN_DIM,
        TERM_FEATURE_DIM,
        AmortizedAIPoincareEstimator,
        SINDyPrunerNet,
        SINDyTrajectoryGenerator,
        train_sindy_and_amortized_poincare,
    )

    t0 = time.perf_counter()
    gen_sindy = SINDyTrajectoryGenerator(seed=fam_seed, device=device)
    if resume:
        await asyncio.to_thread(_load_persisted_replay, gen_sindy, ckpt_store.root, "sindy")
    ing, new_cursor = await _ingest_replay_sources(
        gen_sindy, dsn=dsn, blob_store=blob_store, limit=feedback_limit, after_id=fam_cursor
    )
    p_net = None
    s_net = None
    if resume:
        restored_sindy_currs: list[dict[str, Any]] = []

        def _build_p(arch_p: dict[str, Any]) -> AmortizedAIPoincareEstimator | None:
            if (
                arch_p.get("encoder_type") != POINCARE_ENCODER_TYPE
                or int(arch_p.get("max_dim", MAX_AMBIENT_DIM)) != MAX_AMBIENT_DIM
                or int(arch_p.get("tok_dim", SPECTRAL_TOKEN_DIM)) != SPECTRAL_TOKEN_DIM
                or int(arch_p.get("summary_dim", SCALE_SUMMARY_DIM)) != SCALE_SUMMARY_DIM
            ):
                logger.warning("Skipping legacy/incompatible amortized_ai_poincare: %s", arch_p)
                return None
            return AmortizedAIPoincareEstimator(
                max_dim=MAX_AMBIENT_DIM,
                tok_dim=SPECTRAL_TOKEN_DIM,
                summary_dim=SCALE_SUMMARY_DIM,
                ctx_dim=int(arch_p.get("ctx_dim", 32)),
                hidden_dim=int(arch_p.get("hidden_dim", 96)),
            )

        p_net, man_p = _try_load_resume_checkpoint(
            ckpt_store, "amortized_ai_poincare", _build_p, device=device
        )
        if man_p is not None:
            restored_sindy_currs.append(man_p.curriculum)

        def _build_s(arch_s: dict[str, Any]) -> SINDyPrunerNet | None:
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
    await asyncio.to_thread(_save_persisted_replay, gen_sindy, ckpt_store.root, "sindy")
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
        "unseen_dim_mae",
        "unseen_family_inv_acc",
        "unseen_family_term_acc",
    ):
        if extra_k in stats:
            sindy_metrics[extra_k] = stats[extra_k]
    return {
        "ingested": ing,
        "metrics": sindy_metrics,
        "manifests": {k: asdict(v) for k, v in stats["manifests"].items()},
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }, new_cursor

