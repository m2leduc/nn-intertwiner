"""Adaptive repair, cold-start exploration, and secondary-sector pool policies for Yukawa shooting."""
from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from intertwiner.clifford_bridge_proposer import hash_bridge_morphism
from intertwiner.rg_gauge_yukawa_blackboard import verify_gut_boundary_at_mz
from intertwiner.spin10_leptogenesis_cosmo import (
    LeptogenesisCosmoGateConfig,
    evaluate_leptogenesis_and_cosmo,
)

from .shooting_helpers import YukawaAdaptiveHyperparams, extract_fit_sign_sector

# Empirically verified productive Sylvester inertia sectors for M3_10_126_120_scpv|NO
# (all-8 scan in blackboard_checkpoints/reports/m3_sign_sector_scan.md):
# 100% of chi2_MZ <= 35 and full-gate eta_B > 0 solutions satisfy s1 * s2 = -1.
M3_NO_PRODUCTIVE_SIGN_SECTORS: tuple[tuple[int, int, int], ...] = (
    (-1, 1, -1),
    (1, 1, -1),
    (1, -1, 1),
    (-1, -1, 1),
)

if TYPE_CHECKING:
    from intertwiner.blackboard_controller import RepairTicket
    from intertwiner.spin10_yukawa_observables import (
        GUTTargetBenchmarks,
        NeutrinoOrdering,
        TextureMode,
    )
    from intertwiner.spin10_yukawa_optimizer import OptimizerConfig, YukawaFitResult

    from .models import ConfigGridKey, YukawaBridgePackage


def resolve_repair_grid_key(
    repair: RepairTicket,
    *,
    prev_cfg: OptimizerConfig | None,
    fallback_key: ConfigGridKey,
) -> ConfigGridKey:
    """Resolve the exact 16-grid ConfigGridKey for a repair ticket without flipping hypotheses."""
    if prev_cfg is not None:
        return (
            prev_cfg.mode,
            prev_cfg.ordering,
            prev_cfg.include_type_ii,
            prev_cfg.weight_pmns_J,
        )
    fallback_mode, fallback_ord, fallback_t2, fallback_wcp = fallback_key
    hint = repair.patch_hint
    raw_m = hint.get("mode")
    mode: TextureMode = (
        raw_m if raw_m in ("M1_10_126", "M3_10_126_120_scpv", "full_10_126_120") else fallback_mode
    )
    raw_o = hint.get("ordering")
    ordering: NeutrinoOrdering = raw_o if raw_o in ("NO", "IO") else fallback_ord
    use_t2 = bool(hint["include_type_ii"]) if "include_type_ii" in hint else fallback_t2
    w_cp = float(hint["weight_pmns_J"]) if "weight_pmns_J" in hint else fallback_wcp
    return (mode, ordering, use_t2, w_cp)


def apply_repair_hyperparams(
    cfg_hp: YukawaAdaptiveHyperparams,
    code: str,
    *,
    key: ConfigGridKey,
    lam_gut_by_config: dict[ConfigGridKey, float],
) -> None:
    """Mutate isolated per-config hyperparameters in response to a counterexample code."""
    if code in {"NON_PERTURBATIVE_YUKAWA", "RG_LANDAU_POLE_HIT"}:
        cfg_hp.reg_weight = min(200.0, cfg_hp.reg_weight * 2.5)
        cfg_hp.adam_lr = max(5e-3, cfg_hp.adam_lr * 0.7)
        cfg_hp.yukawa_safety_margin = min(0.6, cfg_hp.yukawa_safety_margin + 0.15)
    elif code == "RG_HIGGS_INSTABILITY":
        cfg_hp.lam_gut = min(0.30, cfg_hp.lam_gut + 0.03)
        if key in lam_gut_by_config:
            lam_gut_by_config[key] = min(
                0.30, max(lam_gut_by_config[key] + 0.03, cfg_hp.lam_gut)
            )
    elif code in {"LEPTOGENESIS_SCALE_TOO_LOW", "SUB_GUT_MR_EXCEEDED"}:
        cfg_hp.reg_weight = min(200.0, cfg_hp.reg_weight * 2.0)
        cfg_hp.basin_hops = min(5, cfg_hp.basin_hops + 1)
    elif code in {"HIGH_CHI2_FIT", "RG_MZ_CHI2_TOO_HIGH", "RG_ORDERING_SIGN_FLIP"}:
        cfg_hp.adam_steps = min(1200, int(cfg_hp.adam_steps * 1.35))
        cfg_hp.lbfgs_steps = min(140, int(cfg_hp.lbfgs_steps * 1.35))
        cfg_hp.shooting_rounds = min(10, cfg_hp.shooting_rounds + 1)
    elif code in {
        "COSMO_DESI_SUM_MNU_EXCEEDED",
        "COSMO_PLANCK_SUM_MNU_EXCEEDED",
        "COSMO_KAMLAND_ZEN_MBB_EXCLUDED",
        "COSMO_LEGEND_200_MBB_EXCLUDED",
        "LEPTOGENESIS_WRONG_BARYON_SIGN",
        "LEPTOGENESIS_INSUFFICIENT_ETA_B",
    }:
        cfg_hp.basin_hops = min(5, cfg_hp.basin_hops + 1)
        cfg_hp.batch_size = min(128, int(cfg_hp.batch_size * 1.5))
    elif code in {
        "PROTON_DECAY_SUPER_K_EXCLUDED",
        "PROTON_DECAY_HYPER_K_EXCLUDED",
        "UNIFICATION_NON_CONVERGENT",
        "UNIFICATION_UNPHYSICAL_HIERARCHY",
    }:
        # Escalate PS_422 -> LR_3221 when Hyper-K excludes PS_422 (higher M_GUT / tau_p)
        if code == "PROTON_DECAY_HYPER_K_EXCLUDED" and cfg_hp.intermediate_chain == "PS_422":
            cfg_hp.intermediate_chain = "LR_3221"
        elif cfg_hp.intermediate_chain != "PS_422":
            cfg_hp.intermediate_chain = "PS_422"
        else:
            cfg_hp.intermediate_chain = "LR_3221"


def select_repair_priority_sectors(
    *,
    mode: TextureMode,
    ordering: NeutrinoOrdering,
    violation_code: str,
) -> tuple[tuple[int, int, int], ...]:
    """
    On M3|NO leptogenesis sign/magnitude repairs, return the empirically productive
    s1 * s2 = -1 Sylvester sectors as a soft batch-enrichment hint (preserving full
    8-sector x vL=+-1 coverage in leading batch slots; never locking out any sector).
    """
    if (
        mode != "M3_10_126_120_scpv"
        or ordering != "NO"
        or violation_code not in {"LEPTOGENESIS_WRONG_BARYON_SIGN", "LEPTOGENESIS_INSUFFICIENT_ETA_B"}
    ):
        return ()
    return M3_NO_PRODUCTIVE_SIGN_SECTORS


def should_force_cold_start(
    *,
    mode: TextureMode,
    cfg_round: int,
    sec_streak: int,
    cfg_hp: YukawaAdaptiveHyperparams,
    is_repair: bool,
) -> bool:
    """Decide whether to force a cold-start exploration round (no flow prior, no basin reuse)."""
    if is_repair:
        return False
    periodic = (
        cfg_hp.cold_start_interval > 0
        and cfg_round > 0
        and cfg_round % cfg_hp.cold_start_interval == 0
    )
    # Discrete Sylvester sign-sector streak breaking applies only to M3_10_126_120_scpv
    sector_stuck = (
        mode == "M3_10_126_120_scpv"
        and cfg_hp.max_sector_streak_before_cold > 0
        and sec_streak >= cfg_hp.max_sector_streak_before_cold
    )
    return periodic or sector_stuck


def merge_secondary_fits(
    pool: dict[tuple[int, int, int, int], tuple[int, YukawaFitResult, GUTTargetBenchmarks, float]],
    secondary_fits: Sequence[YukawaFitResult],
    *,
    s_idx: int,
    cur_target: GUTTargetBenchmarks,
    cur_lam_gut: float,
    max_chi2_accept: float,
) -> None:
    """Merge Stage-2 distinct-sector survivors into `pool` without overwriting viable fits with bad ones."""
    uv_cap = max(max_chi2_accept * 1.5, 35.0)
    for sec_fit in secondary_fits:
        if not math.isfinite(sec_fit.chi2_total):
            continue
        sec_k = extract_fit_sign_sector(sec_fit)
        prev_sec = pool.get(sec_k)
        if prev_sec is None:
            pool[sec_k] = (s_idx, sec_fit, cur_target, cur_lam_gut)
            continue
        prev_s_idx, prev_fit, _, _ = prev_sec
        new_viable = sec_fit.chi2_total <= uv_cap
        prev_viable = math.isfinite(prev_fit.chi2_total) and prev_fit.chi2_total <= uv_cap
        if prev_viable and not new_viable:
            continue
        if (
            (new_viable and not prev_viable)
            or s_idx > prev_s_idx
            or (s_idx == prev_s_idx and sec_fit.chi2_total < prev_fit.chi2_total)
        ):
            pool[sec_k] = (s_idx, sec_fit, cur_target, cur_lam_gut)


def resolve_sigma_15_flag(cfg_hp: YukawaAdaptiveHyperparams) -> bool:
    """Enable Sigma(15,2,2) on PS_422/PS_422D by default to preserve 126bar Georgi-Jarlskog splitting."""
    if cfg_hp.include_sigma_15_2_2 is not None:
        return bool(cfg_hp.include_sigma_15_2_2)
    return cfg_hp.intermediate_chain in ("PS_422", "PS_422D")


@functools.lru_cache(maxsize=32)
def _cached_stage1_mr3_cap(
    chain: Any,
    include_sigma_15_2_2: bool,
    loop_order: int,
    threshold_eta_budget: float = 0.0,
    enforce_hyper_k_10yr: bool = False,
) -> float | None:
    from intertwiner.spin10_unification_proton import (
        solve_optimal_threshold_envelope,
        solve_two_stage_unification,
    )

    lo: Literal[1, 2] = 2 if loop_order == 2 else 1
    if threshold_eta_budget > 0.0:
        env = solve_optimal_threshold_envelope(
            chain=chain,
            eta_budget=threshold_eta_budget,
            include_sigma_15_2_2=include_sigma_15_2_2,
            loop_order=lo,
            enforce_hyper_k_10yr=enforce_hyper_k_10yr,
        )
        return env.stage1_mr3_cap_gev if env.unification.is_hierarchy_physical else None
    unif = solve_two_stage_unification(
        chain=chain,
        include_sigma_15_2_2=include_sigma_15_2_2,
        loop_order=lo,
    )
    if not unif.is_hierarchy_physical:
        return None
    a2r_inv = float(unif.alpha_inv_at_mi_above.get("SU2_R", 40.0))
    g2r = math.sqrt((4.0 * math.pi) / max(a2r_inv, 1e-6))
    v_r = float(unif.m_i_gev) / max(g2r, 1e-6)
    return 0.90 * math.sqrt(4.0 * math.pi) * v_r


def resolve_stage1_mr3_cap_gev(cfg_hp: YukawaAdaptiveHyperparams, default_cap: float = 1e15) -> float:
    """Return UV M_R3 ceiling consistent with Stage-1 Majorana perturbativity ||f_R||_2 <= sqrt(4*pi)."""
    if cfg_hp.intermediate_chain is None:
        return default_cap
    cap = _cached_stage1_mr3_cap(
        cfg_hp.intermediate_chain,
        resolve_sigma_15_flag(cfg_hp),
        int(cfg_hp.rg_loop_order),
        float(cfg_hp.threshold_eta_budget),
        bool(cfg_hp.enforce_hyper_k_10yr),
    )
    if cap is None or not math.isfinite(cap) or cap <= 0.0:
        return default_cap
    return min(default_cap, cap)


def evaluate_rg_and_lepto_step(
    pkg: YukawaBridgePackage,
    *,
    ordering: NeutrinoOrdering,
    cur_lam_gut: float,
    cfg_hp: YukawaAdaptiveHyperparams,
) -> Any:
    """Run 2-loop UV->M_Z RG verification and merge leptogenesis/cosmology checks."""
    rt = verify_gut_boundary_at_mz(
        pkg.boundary_export,
        ordering=ordering,
        g_gut=cfg_hp.g_gut,
        lam_gut=cur_lam_gut,
        loop_order=cfg_hp.rg_loop_order,
        points_per_segment=cfg_hp.rg_points_per_segment,
        jet_subset="full_flavor_invariants",
        max_mz_chi2_accept=cfg_hp.max_mz_chi2_accept,
        min_higgs_lambda_bound=cfg_hp.min_higgs_lambda_bound,
        intermediate_chain=cfg_hp.intermediate_chain,
        include_sigma_15_2_2=resolve_sigma_15_flag(cfg_hp),
        enforce_hyper_k_10yr=cfg_hp.enforce_hyper_k_10yr,
        threshold_eta_budget=cfg_hp.threshold_eta_budget,
    )
    if rt.rg_result.hit_landau_pole:
        return rt
    lc_cfg = LeptogenesisCosmoGateConfig(
        enforce_leptogenesis_sign=cfg_hp.enforce_leptogenesis,
        enforce_leptogenesis_magnitude=cfg_hp.enforce_leptogenesis,
        eta_b_min_ratio=cfg_hp.eta_b_min_ratio,
        eta_b_max_ratio=cfg_hp.eta_b_max_ratio,
        sum_mnu_policy=(
            cfg_hp.sum_mnu_policy_io if ordering == "IO" else cfg_hp.sum_mnu_policy
        ),
        enforce_kamland_zen_strict=cfg_hp.enforce_kamland_zen_strict,
    )
    _, _, lc_checks, lc_syms = evaluate_leptogenesis_and_cosmo(
        pkg.boundary_export,
        rg_result=rt.rg_result,
        ordering=ordering,
        gate_cfg=lc_cfg,
    )
    merged_bridge = rt.bridge.model_copy(
        update={
            "commuting_checks": list(rt.bridge.commuting_checks) + lc_checks,
            "symbol_dictionary": {**rt.bridge.symbol_dictionary, **lc_syms},
        }
    )
    return dataclasses.replace(
        rt,
        bridge=merged_bridge,
        bridge_hash=hash_bridge_morphism(merged_bridge),
        accepted=(rt.accepted and all(c.exact_symbolic_match for c in lc_checks)),
    )


def update_sector_streak(
    *,
    mode: TextureMode,
    key: ConfigGridKey,
    primary_sec: tuple[int, int, int, int],
    sec_streak: int,
    accepted: bool,
    force_cold: bool,
    last_sector_by_config: dict[ConfigGridKey, tuple[int, int, int, int]],
    sector_streak_by_config: dict[ConfigGridKey, int],
) -> None:
    """Update consecutive passing M3 sign-sector streak counters for cold-start triggering."""
    if mode != "M3_10_126_120_scpv":
        return
    if accepted:
        if force_cold:
            sector_streak_by_config[key] = 0
        elif last_sector_by_config.get(key) == primary_sec:
            sector_streak_by_config[key] = sec_streak + 1
        else:
            sector_streak_by_config[key] = 1
        last_sector_by_config[key] = primary_sec
    elif force_cold:
        sector_streak_by_config[key] = 0


def should_abort_stalled_shooting(
    chi2_mz_hist: Sequence[float],
    *,
    s_idx: int,
    best_mz: float,
    threshold: float = 5000.0,
    min_rel_drop: float = 0.15,
) -> bool:
    """
    Return True only for provably stalled/diverged shooting trajectories (s_idx >= 3):
      - best chi2_mz remains > `threshold` (never aborts near-converging runs),
      - overall drop from iteration 0 is < `min_rel_drop` (protects initially high
        trajectories that are actively descending), and
      - the last two consecutive rounds stayed > `threshold` with < `min_rel_drop`
        relative improvement over chi2_mz_hist[s_idx - 2].
    """
    if s_idx < 3 or len(chi2_mz_hist) <= s_idx:
        return False
    if math.isfinite(best_mz) and best_mz <= threshold:
        return False

    c0 = chi2_mz_hist[0]
    if (
        math.isfinite(c0)
        and c0 > 0.0
        and math.isfinite(best_mz)
        and best_mz <= (1.0 - min_rel_drop) * c0
    ):
        return False

    c_ref = chi2_mz_hist[s_idx - 2]
    c_prev = chi2_mz_hist[s_idx - 1]
    c_curr = chi2_mz_hist[s_idx]
    if (math.isfinite(c_prev) and c_prev <= threshold) or (
        math.isfinite(c_curr) and c_curr <= threshold
    ):
        return False

    if math.isfinite(c_ref) and c_ref > 0.0:
        recent_best = min(
            c_prev if math.isfinite(c_prev) else float("inf"),
            c_curr if math.isfinite(c_curr) else float("inf"),
        )
        if math.isfinite(recent_best) and ((c_ref - recent_best) / c_ref) >= min_rel_drop:
            return False
    return True


__all__ = [
    "M3_NO_PRODUCTIVE_SIGN_SECTORS",
    "apply_repair_hyperparams",
    "evaluate_rg_and_lepto_step",
    "merge_secondary_fits",
    "resolve_repair_grid_key",
    "resolve_sigma_15_flag",
    "resolve_stage1_mr3_cap_gev",
    "select_repair_priority_sectors",
    "should_abort_stalled_shooting",
    "should_force_cold_start",
    "update_sector_streak",
]
