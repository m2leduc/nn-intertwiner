from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from intertwiner._shared import atomic_write_text, load_json_file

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
    from intertwiner.clifford_yukawa_generator.real_form import SubalgebraName
    from intertwiner.off_blackboard_store import LocalArtifactStore
    from intertwiner.training_generators_base import ContentAddressedCheckpointStore

logger = logging.getLogger(__name__)

_SUBALGEBRA_DIMS: dict[str, int] = {
    "su2": 3,
    "sl2r": 3,
    "so4": 6,
    "so31": 6,
    "so22": 6,
}

CLIFFORD_DEFAULT_SPEC: tuple[tuple[int, int], Literal["sl2r"]] = ((2, 1), "sl2r")

CLIFFORD_CYCLE_SPECS: tuple[tuple[tuple[int, int], Literal["su2", "sl2r", "so4", "so31", "so22"]], ...] = (
    ((2, 1), "sl2r"),
    ((3, 0), "su2"),
    ((3, 1), "so31"),
    ((2, 2), "so22"),
    ((4, 0), "so4"),
    ((10, 0), "so4"),
)

_CYCLE_CURSOR_FILENAME = "clifford_sig_cycle.json"
_MAX_CLIFFORD_DIM = 16


def _subalgebra_embeds_in_signature(p: int, q: int, subalgebra: str) -> bool:
    if subalgebra == "su2":
        return p >= 3 or q >= 3
    if subalgebra == "sl2r":
        return (p >= 2 and q >= 1) or (q >= 2 and p >= 1)
    if subalgebra == "so4":
        return p >= 4 or q >= 4 or (p >= 3 and q >= 3)
    if subalgebra == "so31":
        return (p >= 3 and q >= 1) or (q >= 3 and p >= 1)
    if subalgebra == "so22":
        return p >= 2 and q >= 2
    return False


def default_subalgebra_for_signature(p: int, q: int) -> SubalgebraName:
    """Select the canonical real Lie subalgebra embedding into Cl(p, q)."""
    if (p, q) in ((2, 1), (1, 2)):
        return "sl2r"
    if (p >= 3 and q >= 1) or (q >= 3 and p >= 1):
        return "so31"
    if p >= 2 and q >= 2:
        return "so22"
    if p >= 4 or q >= 4:
        return "so4"
    if p >= 3 or q >= 3:
        return "su2"
    raise ValueError(
        f"Clifford signature ({p}, {q}) admits no supported non-abelian subalgebra "
        f"(requires p + q >= 3)."
    )


def _parse_single_pair_token(
    token: str,
    *,
    subalgebra_override: str | None = None,
) -> tuple[tuple[int, int], SubalgebraName]:
    raw = token.strip()
    explicit_sub: str | None = None
    if ":" in raw:
        pair_part, explicit_sub = raw.split(":", 1)
        explicit_sub = explicit_sub.strip()
    else:
        pair_part = raw

    parts = [s.strip() for s in pair_part.split(",")]
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise ValueError(
            f"Invalid --clifford-sig token {token!r}; expected 'cycle', 'all', or 'p,q[:subalgebra]' "
            f"(e.g. '3,0', '3,1', '10,0:su2')."
        )
    p, q = int(parts[0]), int(parts[1])
    if p + q < 3 or p + q > _MAX_CLIFFORD_DIM:
        raise ValueError(
            f"Clifford signature ({p}, {q}) out of supported range 3 <= p + q <= {_MAX_CLIFFORD_DIM}."
        )

    chosen = explicit_sub or subalgebra_override or default_subalgebra_for_signature(p, q)
    if chosen not in _SUBALGEBRA_DIMS:
        raise ValueError(
            f"Unknown Clifford subalgebra {chosen!r}; expected one of {sorted(_SUBALGEBRA_DIMS)}."
        )
    if not _subalgebra_embeds_in_signature(p, q, chosen):
        raise ValueError(f"Subalgebra {chosen!r} does not embed in Cl({p}, {q}).")
    return (p, q), cast("SubalgebraName", chosen)


def _load_cycle_index(ckpt_root: Path) -> int:
    path = ckpt_root / _CYCLE_CURSOR_FILENAME
    if not path.is_file():
        return 0
    try:
        raw = load_json_file(path)
        if not isinstance(raw, dict):
            return 0
        idx = int(raw.get("next_index", 0))
        return idx % len(CLIFFORD_CYCLE_SPECS)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return 0


def _save_cycle_index(ckpt_root: Path, next_index: int) -> None:
    ckpt_root.mkdir(parents=True, exist_ok=True)
    path = ckpt_root / _CYCLE_CURSOR_FILENAME
    payload = json.dumps({"next_index": int(next_index) % len(CLIFFORD_CYCLE_SPECS)}, allow_nan=False) + "\n"
    atomic_write_text(path, payload)


def resolve_clifford_signature_specs(
    clifford_sig: str | Sequence[str] | None,
    *,
    clifford_subalgebra: str | None = None,
    ckpt_root: Path | None = None,
) -> tuple[list[tuple[tuple[int, int], SubalgebraName]], int | None]:
    """
    Resolve CLI ``--clifford-sig`` into a concrete list of ``((p, q), subalgebra)``
    targets plus an optional next cycle index when ``mode == 'cycle'``.

    Supported modes:
      - ``None`` (omitted): default ``((2, 1), 'sl2r')`` (exact backward compatibility).
      - ``'cycle'``: next canonical signature from ``CLIFFORD_CYCLE_SPECS``.
      - ``'all'``: full canonical catalog ``CLIFFORD_CYCLE_SPECS``.
      - Explicit pair(s): ``['3,0']``, ``['3,0', '3,1', '10,0']``, or ``['10,0:su2']``.
    """
    if clifford_sig is None:
        if clifford_subalgebra is not None:
            sig, sub = _parse_single_pair_token("2,1", subalgebra_override=clifford_subalgebra)
            return [(sig, sub)], None
        return [CLIFFORD_DEFAULT_SPEC], None

    tokens = [clifford_sig] if isinstance(clifford_sig, str) else list(clifford_sig)
    tokens = [t.strip() for t in tokens if t.strip()]
    if not tokens:
        return [CLIFFORD_DEFAULT_SPEC], None

    lower_tokens = [t.lower() for t in tokens]
    if "cycle" in lower_tokens or "all" in lower_tokens:
        if len(tokens) > 1:
            raise ValueError(
                f"Cannot combine {tokens!r} with explicit pairs; pass 'cycle', 'all', or p,q pairs."
            )
        if clifford_subalgebra is not None:
            raise ValueError(
                f"--clifford-subalgebra cannot be combined with --clifford-sig {lower_tokens[0]!r}."
            )
        if lower_tokens[0] == "all":
            return list(CLIFFORD_CYCLE_SPECS), None
        cur_idx = _load_cycle_index(ckpt_root) if ckpt_root is not None else 0
        spec = CLIFFORD_CYCLE_SPECS[cur_idx % len(CLIFFORD_CYCLE_SPECS)]
        return [spec], (cur_idx + 1) % len(CLIFFORD_CYCLE_SPECS)

    resolved = [
        _parse_single_pair_token(tok, subalgebra_override=clifford_subalgebra)
        for tok in tokens
    ]
    return resolved, None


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
    clifford_sig: str | Sequence[str] | None = None,
    clifford_subalgebra: str | None = None,
) -> tuple[TrainTargetResultDict, int]:
    from intertwiner.clifford_bridge_proposer import SpinEquivariantBivectorLayer
    from intertwiner.clifford_yukawa_generator import (
        CliffordRealFormGenerator,
        RealFormFeasibilityNet,
        train_clifford_bivector_and_feasibility,
    )

    t0 = time.perf_counter()
    specs, next_cycle_idx = resolve_clifford_signature_specs(
        clifford_sig,
        clifford_subalgebra=clifford_subalgebra,
        ckpt_root=ckpt_store.root,
    )

    gen_cl = CliffordRealFormGenerator(seed=fam_seed, device=device)
    if resume:
        await asyncio.to_thread(_load_persisted_replay, gen_cl, ckpt_store.root, "clifford")
    ing, new_cursor = await _ingest_replay_sources(
        gen_cl, dsn=dsn, blob_store=blob_store, limit=feedback_limit, after_id=fam_cursor
    )

    feas_net: RealFormFeasibilityNet | None = None
    restored_currs: list[dict[str, Any]] = []
    if resume:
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

    eff_steps = steps if steps is not None else 120
    eff_batch = batch_size if batch_size is not None else 32
    manifests_out: dict[str, dict[str, Any]] = {}
    per_sig_metrics: dict[str, dict[str, float]] = {}
    last_out: dict[str, Any] = {}

    for spec_idx, (sig, sub) in enumerate(specs):
        p, q = sig
        sub_dim = _SUBALGEBRA_DIMS[sub]
        biv_family = f"clifford_biv_{p}_{q}_{sub}"
        biv_layer: SpinEquivariantBivectorLayer | None = None
        if resume:
            def _build_biv(
                arch_b: dict[str, Any],
                *,
                sig_p: int = p,
                sig_q: int = q,
                sub_name: str = sub,
                c_dim: int = sub_dim,
                fam_name: str = biv_family,
            ) -> SpinEquivariantBivectorLayer | None:
                if arch_b.get("signature") != [sig_p, sig_q] or arch_b.get("subalgebra") != sub_name:
                    logger.warning("Skipping %s due to arch_config mismatch: %s", fam_name, arch_b)
                    return None
                alg_pq = gen_cl.get_algebra((sig_p, sig_q))
                return SpinEquivariantBivectorLayer(alg_pq, c_in=c_dim, c_out=c_dim)

            biv_layer, man_b = _try_load_resume_checkpoint(
                ckpt_store, biv_family, _build_biv, device=device
            )
            if spec_idx == 0:
                if man_b is not None:
                    restored_currs.append(man_b.curriculum)
                _restore_best_curriculum(gen_cl.curriculum, restored_currs)

        out = await asyncio.to_thread(
            train_clifford_bivector_and_feasibility,
            gen_cl,
            feas_net=feas_net,
            biv_layer=biv_layer,
            denoiser_sig=sig,
            denoiser_subalgebra=sub,
            steps=eff_steps,
            batch_size=eff_batch,
            checkpoint_store=ckpt_store,
        )
        feas_net = out["feasibility_net"]
        last_out = out
        sig_key = f"{p},{q}:{sub}"
        per_sig_metrics[sig_key] = {
            "bivector_loss": float(out["bivector_loss"]),
            "rotor_equivariance_err": float(out["rotor_equivariance_err"]),
        }
        if "feasibility" in out["manifests"]:
            manifests_out["feasibility"] = asdict(out["manifests"]["feasibility"])
        if "bivector_denoiser" in out["manifests"]:
            m_key = "bivector_denoiser" if len(specs) == 1 else f"bivector_denoiser_{p}_{q}_{sub}"
            manifests_out[m_key] = asdict(out["manifests"]["bivector_denoiser"])

    await asyncio.to_thread(_save_persisted_replay, gen_cl, ckpt_store.root, "clifford")
    if next_cycle_idx is not None:
        await asyncio.to_thread(_save_cycle_index, ckpt_store.root, next_cycle_idx)

    metrics: dict[str, Any] = {
        "feasibility_acc": last_out["feasibility_acc"],
        "bivector_loss": (
            float(last_out["bivector_loss"])
            if len(specs) == 1
            else float(sum(m["bivector_loss"] for m in per_sig_metrics.values()) / len(per_sig_metrics))
        ),
    }
    if len(specs) == 1:
        (p0, q0), sub0 = specs[0]
        metrics["denoiser_signature"] = f"{p0},{q0}"
        metrics["denoiser_subalgebra"] = sub0
        for opt_k in (
            "ood_feasibility_acc",
            "rotor_equivariance_err",
            f"spin{p0}{q0}_rotor_equivariance_err",
            "spin21_rotor_equivariance_err",
        ):
            if opt_k in last_out:
                metrics[opt_k] = last_out[opt_k]
    else:
        metrics["ood_feasibility_acc"] = last_out["ood_feasibility_acc"]
        metrics["max_rotor_equivariance_err"] = max(
            m["rotor_equivariance_err"] for m in per_sig_metrics.values()
        )
        metrics["signatures_trained"] = list(per_sig_metrics.keys())
        metrics["per_signature"] = per_sig_metrics

    return {
        "ingested": ing,
        "metrics": metrics,
        "manifests": manifests_out,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }, new_cursor
