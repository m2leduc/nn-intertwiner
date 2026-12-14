"""Stage-2/3 multi-basin survivor harvesting for Spin(10) Yukawa optimization."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from intertwiner.spin10_yukawa_observables import (
    BatchedSpin10YukawaTexture,
    GUTTargetBenchmarks,
)

from .models import OptimizerConfig, YukawaFitResult
from .packaging import _package_fit_result


def _sector_key(mdl: BatchedSpin10YukawaTexture, include_type_ii: bool) -> tuple[int, int, int, int]:
    """Return canonical discrete Sylvester sign-sector key for a single-candidate texture."""
    ys = mdl.y126_diag_signs[0].detach().cpu().tolist()
    vl = float(mdl.vL_sign[0].item()) if include_type_ii else 1.0
    return (
        1 if ys[0] >= 0.0 else -1,
        1 if ys[1] >= 0.0 else -1,
        1 if ys[2] >= 0.0 else -1,
        1 if vl >= 0.0 else -1,
    )


def _flat_continuous_params(mdl: BatchedSpin10YukawaTexture) -> np.ndarray:
    """Flatten trainable continuous parameters into a single FP64 NumPy vector."""
    parts = [
        p.detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1)
        for _, p in sorted(mdl.named_parameters(), key=lambda kv: kv[0])
        if p.requires_grad
    ]
    if not parts:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(parts, axis=0)


def _is_basin_distinct(
    vec: np.ndarray,
    existing: Sequence[np.ndarray],
    min_rel_dist: float,
) -> bool:
    """Check whether `vec` lies at least `min_rel_dist` away from every reference basin."""
    if vec.size == 0:
        return False
    norm_v = float(np.linalg.norm(vec))
    if not math.isfinite(norm_v):
        return False
    for ref in existing:
        if ref.shape != vec.shape:
            continue
        norm_r = float(np.linalg.norm(ref))
        scale = max(1.0, norm_v, norm_r)
        dist = float(np.linalg.norm(vec - ref))
        if (not math.isfinite(dist)) or (dist / scale < min_rel_dist):
            return False
    return True


def harvest_distinct_survivors(
    survivor_records: Sequence[tuple[tuple[Any, ...], int, float, BatchedSpin10YukawaTexture]],
    *,
    best_model: BatchedSpin10YukawaTexture,
    config: OptimizerConfig,
    target: GUTTargetBenchmarks,
    max_secondary: int = 3,
    max_loss_cutoff: float = 60.0,
    min_basin_rel_dist: float = 0.05,
) -> tuple[YukawaFitResult, ...]:
    """
    Harvest up to `max_secondary` distinct non-winning Stage-2/3 polished basins.

    Selection runs in two deterministic passes over candidates ordered by
    `(rank_key, slot_idx)`:
      1. For `M3_10_126_120_scpv`, prefer the best survivor in each distinct
         non-winning Sylvester sign sector.
      2. Fill any remaining slots (up to `max_secondary`, for both `M3` and `M1`)
         with top-ranked continuous basins separated by at least `min_basin_rel_dist`
         in parameter space from the winning basin and already-picked survivors.
    """
    if max_secondary <= 0 or len(survivor_records) <= 1:
        return ()

    ordered = sorted(
        (
            rec
            for rec in survivor_records
            if rec[3] is not best_model and math.isfinite(rec[2]) and rec[2] <= max_loss_cutoff
        ),
        key=lambda item: (item[0], item[1]),
    )
    if not ordered:
        return ()

    picked_models: list[BatchedSpin10YukawaTexture] = []
    picked_vecs: list[np.ndarray] = [_flat_continuous_params(best_model)]
    picked_slots: set[int] = set()

    # Pass 1: distinct non-winning M3 sign sectors first
    if config.mode == "M3_10_126_120_scpv":
        seen_sec: set[tuple[int, int, int, int]] = {_sector_key(best_model, config.include_type_ii)}
        for _, slot_idx, _, cand_s in ordered:
            sec_k = _sector_key(cand_s, config.include_type_ii)
            if sec_k in seen_sec:
                continue
            seen_sec.add(sec_k)
            picked_models.append(cand_s)
            picked_vecs.append(_flat_continuous_params(cand_s))
            picked_slots.add(slot_idx)
            if len(picked_models) >= max_secondary:
                break

    # Pass 2: fill remaining slots with distinct parameter-space basins (M1 and M3)
    if len(picked_models) < max_secondary:
        for _, slot_idx, _, cand_s in ordered:
            if slot_idx in picked_slots:
                continue
            vec = _flat_continuous_params(cand_s)
            if not _is_basin_distinct(vec, picked_vecs, min_basin_rel_dist):
                continue
            picked_models.append(cand_s)
            picked_vecs.append(vec)
            picked_slots.add(slot_idx)
            if len(picked_models) >= max_secondary:
                break

    return tuple(_package_fit_result(mdl, config, target, 0.0) for mdl in picked_models)


__all__ = ["harvest_distinct_survivors"]
