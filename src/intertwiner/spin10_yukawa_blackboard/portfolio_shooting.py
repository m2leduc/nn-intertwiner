"""Multi-basin portfolio shooting and eta_B > 0 sibling promotion for Spin(10) Yukawa fits."""
from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner.rg_gauge_yukawa_blackboard import (
    LowEnergyMZBenchmarks,
    refine_gut_targets_from_ir,
)
from intertwiner.spin10_leptogenesis_cosmo import evaluate_flavored_leptogenesis
from intertwiner.spin10_yukawa_observables import (
    DifferentiableSpin10MassExtractor,
    GUTTargetBenchmarks,
)
from intertwiner.spin10_yukawa_optimizer import (
    YukawaFitResult,
    optimize_spin10_yukawa_texture,
)

from .models import (
    SecondaryYukawaCandidate,
    YukawaAcceptanceGates,
    YukawaBridgePackage,
    package_yukawa_fit_as_bridge,
)
from .proposal_policy import evaluate_rg_and_lepto_step
from .shooting_helpers import (
    YukawaAdaptiveHyperparams,
    extract_fit_sign_sector,
)

logger = logging.getLogger(__name__)

_ETA_B_OBS = 6.12e-10


@dataclass(frozen=True)
class PortfolioCandidateResult:
    """Evaluated sibling basin from parallel multi-basin portfolio shooting."""

    candidate: SecondaryYukawaCandidate
    score: tuple[int, float]
    next_target: GUTTargetBenchmarks
    next_lam: float


@dataclass(frozen=True)
class PortfolioResolution:
    """Outcome of multi-basin portfolio shooting and optional sibling promotion."""

    uv_package: YukawaBridgePackage
    fit: YukawaFitResult
    round_trip: Any
    next_target: GUTTargetBenchmarks
    next_lam: float
    promoted: bool
    extras: tuple[SecondaryYukawaCandidate, ...]
    evaluated_sectors: frozenset[tuple[int, int, int, int]]


@dataclass
class _SiblingState:
    cur_fit: YukawaFitResult
    cur_tgt: GUTTargetBenchmarks
    cur_lam: float
    active: bool = True
    best_cand: SecondaryYukawaCandidate | None = None
    best_score: tuple[int, float] = (9, float("inf"))
    best_next_target: GUTTargetBenchmarks | None = None
    best_next_lam: float = 0.04


def score_shooting_candidate(pkg: YukawaBridgePackage, rt: Any) -> tuple[int, float]:
    """Canonical (rank_tier, chi2_mz) objective shared by primary and portfolio shooting."""
    rank_tier = (
        0
        if (pkg.accepted and rt.accepted)
        else (1 if rt.accepted else (2 if not rt.rg_result.hit_landau_pole else 3))
    )
    chi2_mz = rt.chi2_mz_total if math.isfinite(rt.chi2_mz_total) else 1e30
    return (rank_tier, float(chi2_mz))


def _screen_fit_eta_b(fit: YukawaFitResult, target: GUTTargetBenchmarks) -> float:
    """Fast analytic_bdp leptogenesis screening (including N_2) on a UV YukawaFitResult."""
    v_ew = float(target.v_ew_gev)
    boundary = GUTYukawaBoundaryExport(
        bridge_hash="portfolio_screen",
        config_label=fit.config.label,
        v_ew_gev=v_ew,
        Y_u=fit.M_u / v_ew,
        Y_d=fit.M_d / v_ew,
        Y_e=fit.M_e / v_ew,
        Y_nu=fit.M_nu_D / v_ew,
        M_R_gev=fit.M_R,
        M_L_gev=fit.M_L,
        M_nu_light_ev=fit.M_nu_light_ev,
    )
    try:
        eta = float(
            evaluate_flavored_leptogenesis(
                boundary, solver_mode="analytic_bdp", include_n2_contribution=True
            ).eta_B_total
        )
    except ValueError:
        return float("nan")
    return eta


def _select_positive_eta_siblings(
    final_global_portfolio: Sequence[tuple[YukawaFitResult, GUTTargetBenchmarks, float]],
    secondary_pool: dict[tuple[int, int, int, int], tuple[int, YukawaFitResult, GUTTargetBenchmarks, float]],
    *,
    cfg_hp: YukawaAdaptiveHyperparams,
    max_siblings: int = 3,
) -> list[tuple[YukawaFitResult, GUTTargetBenchmarks, float]]:
    """
    Select up to `max_siblings` distinct viable basins with analytic eta_B > 0
    (in-window first, then positive out-of-window), prioritizing the final global round.
    """
    uv_cap = max(cfg_hp.max_chi2_accept * 1.5, 35.0)
    raw_entries: list[tuple[int, YukawaFitResult, GUTTargetBenchmarks, float]] = [
        (0, sf, tgt, lam_g) for sf, tgt, lam_g in final_global_portfolio
    ]
    for s_idx, sf, tgt, lam_g in sorted(
        secondary_pool.values(), key=lambda item: (-item[0], item[1].chi2_total)
    ):
        raw_entries.append((1 + max(0, 100 - s_idx), sf, tgt, lam_g))

    scored: list[tuple[tuple[int, int, float, int], YukawaFitResult, GUTTargetBenchmarks, float]] = []
    seen_fingerprints: set[tuple[tuple[int, int, int, int], float, float]] = set()
    for idx, (source_prio, sf, tgt, lam_g) in enumerate(raw_entries):
        if (not math.isfinite(sf.chi2_total)) or sf.chi2_total > uv_cap:
            continue
        if not (sf.viability.is_perturbative and sf.viability.leptogenesis_ok and sf.viability.sub_gut_mr_ok):
            continue
        fp = (
            extract_fit_sign_sector(sf),
            round(float(sf.chi2_total), 5),
            round(math.log10(max(float(sf.viability.mr1_gev), 1.0)), 4),
        )
        if fp in seen_fingerprints:
            continue
        seen_fingerprints.add(fp)

        eta = _screen_fit_eta_b(sf, tgt)
        if (not math.isfinite(eta)) or eta <= 0.0:
            continue
        in_win = cfg_hp.eta_b_min_ratio <= (eta / _ETA_B_OBS) <= cfg_hp.eta_b_max_ratio
        lepto_tier = 0 if in_win else 1
        scored.append(((lepto_tier, source_prio, float(sf.chi2_total), idx), sf, tgt, lam_g))

    scored.sort(key=lambda item: item[0])
    return [(sf, tgt, lam_g) for _, sf, tgt, lam_g in scored[:max_siblings]]


def shoot_portfolio_siblings_parallel(
    extractor: DifferentiableSpin10MassExtractor,
    siblings: Sequence[tuple[YukawaFitResult, GUTTargetBenchmarks, float]],
    *,
    gates: YukawaAcceptanceGates,
    src_hash: str,
    cfg_hp: YukawaAdaptiveHyperparams,
    polish_shooting_rounds: int = 3,
) -> list[PortfolioCandidateResult]:
    """
    Shoot up to 3 selected sibling basins through 2-loop RG + flavored leptogenesis
    in parallel, performing local L-BFGS target updates between rounds.
    """
    if not siblings:
        return []

    n_polish = max(1, min(polish_shooting_rounds, max(1, cfg_hp.shooting_rounds)))
    ordering = siblings[0][0].config.ordering
    mz_tgt = LowEnergyMZBenchmarks.nufit60(ordering)
    states = [
        _SiblingState(
            cur_fit=sf,
            cur_tgt=tgt,
            cur_lam=lam_g,
            best_next_target=tgt,
            best_next_lam=lam_g,
        )
        for sf, tgt, lam_g in siblings
    ]

    for p_idx in range(n_polish):
        active_indices = [i for i, st in enumerate(states) if st.active]
        if not active_indices:
            break

        # 1. Optional local L-BFGS re-polish (p_idx >= 1) and UV bridge packaging on main thread
        step_pkgs: list[tuple[int, YukawaBridgePackage]] = []
        for idx in active_indices:
            st = states[idx]
            if p_idx > 0:
                if st.cur_fit.config.lbfgs_steps <= 0:
                    st.active = False
                    continue
                local_cfg = dataclasses.replace(
                    st.cur_fit.config,
                    batch_size=1,
                    adam_steps=0,
                    top_k_polish=1,
                    lbfgs_steps=min(120, max(40, st.cur_fit.config.lbfgs_steps)),
                    basin_hops=0,
                    seed=st.cur_fit.config.seed + 19 * p_idx,
                )
                st.cur_fit = optimize_spin10_yukawa_texture(
                    extractor,
                    local_cfg,
                    base_target=st.cur_tgt,
                    flow_prior=None,
                    init_state_dict=st.cur_fit.state_dict,
                )
            pkg = package_yukawa_fit_as_bridge(
                extractor,
                st.cur_fit,
                target=st.cur_tgt,
                gates=gates,
                source_hash=src_hash,
            )
            if p_idx > 0 and not pkg.accepted:
                st.active = False
                continue
            step_pkgs.append((idx, pkg))

        if not step_pkgs:
            break

        # 2. Parallel 2-loop PS_422 RG + flavored leptogenesis across active siblings
        if len(step_pkgs) == 1:
            idx0, pkg0 = step_pkgs[0]
            rt_results = [
                evaluate_rg_and_lepto_step(
                    pkg0,
                    ordering=states[idx0].cur_fit.config.ordering,
                    cur_lam_gut=states[idx0].cur_lam,
                    cfg_hp=cfg_hp,
                )
            ]
        else:
            with ThreadPoolExecutor(max_workers=len(step_pkgs)) as pool:
                futs = [
                    pool.submit(
                        evaluate_rg_and_lepto_step,
                        pkg,
                        ordering=states[idx].cur_fit.config.ordering,
                        cur_lam_gut=states[idx].cur_lam,
                        cfg_hp=cfg_hp,
                    )
                    for idx, pkg in step_pkgs
                ]
                rt_results = [f.result() for f in futs]

        # 3. Rank results and refine GUT targets for the next local shooting step
        for (idx, pkg), rt in zip(step_pkgs, rt_results, strict=True):
            st = states[idx]
            if rt.rg_result.hit_landau_pole:
                st.active = False
                continue
            sc = score_shooting_candidate(pkg, rt)
            is_new_best = sc < st.best_score or st.best_cand is None
            if is_new_best:
                st.best_score = sc
                st.best_cand = SecondaryYukawaCandidate(
                    uv_package=pkg, fit=st.cur_fit, round_trip=rt
                )
                st.best_next_target = st.cur_tgt
                st.best_next_lam = st.cur_lam

            if pkg.accepted and rt.accepted and rt.chi2_mz_total <= 0.65 * cfg_hp.max_mz_chi2_accept:
                st.active = False
                continue

            if p_idx + 1 < n_polish:
                next_tgt = refine_gut_targets_from_ir(
                    st.cur_tgt, pkg.boundary_export, rt, damping=cfg_hp.shooting_damping
                )
                final_obs = getattr(rt.rg_result, "final_observables", None) or {}
                ir_lam = float(final_obs.get("lam", st.cur_lam))
                if math.isfinite(ir_lam):
                    lam_floor = cfg_hp.min_higgs_lambda_bound + 0.005
                    next_lam = min(0.5, max(lam_floor, st.cur_lam + 0.7 * (mz_tgt.lam_mz - ir_lam)))
                else:
                    next_lam = st.cur_lam
                if is_new_best:
                    st.best_next_target = next_tgt
                    st.best_next_lam = next_lam
                st.cur_tgt = next_tgt
                st.cur_lam = next_lam

    evaluated: list[tuple[tuple[int, float], int, PortfolioCandidateResult]] = []
    for idx, st in enumerate(states):
        if st.best_cand is None or st.best_next_target is None:
            continue
        evaluated.append(
            (
                st.best_score,
                idx,
                PortfolioCandidateResult(
                    candidate=st.best_cand,
                    score=st.best_score,
                    next_target=st.best_next_target,
                    next_lam=st.best_next_lam,
                ),
            )
        )
    evaluated.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in evaluated]


def merge_secondary_candidates(
    primary_bridge_hash: str,
    *groups: Sequence[SecondaryYukawaCandidate],
) -> tuple[SecondaryYukawaCandidate, ...]:
    """Merge secondary candidate groups while deduplicating by bridge hash and excluding primary."""
    seen: set[str] = {primary_bridge_hash}
    merged: list[SecondaryYukawaCandidate] = []
    for grp in groups:
        for cand in grp:
            if cand.uv_package.bridge_hash in seen:
                continue
            seen.add(cand.uv_package.bridge_hash)
            merged.append(cand)
    return tuple(merged)


def resolve_portfolio_promotion(
    extractor: DifferentiableSpin10MassExtractor,
    *,
    best_pkg: YukawaBridgePackage,
    best_fit: YukawaFitResult,
    best_rt: Any,
    best_score: tuple[int, float],
    best_next_target: GUTTargetBenchmarks,
    best_next_lam: float,
    final_global_portfolio: Sequence[tuple[YukawaFitResult, GUTTargetBenchmarks, float]],
    secondary_pool: dict[tuple[int, int, int, int], tuple[int, YukawaFitResult, GUTTargetBenchmarks, float]],
    gates: YukawaAcceptanceGates,
    src_hash: str,
    cfg_hp: YukawaAdaptiveHyperparams,
    max_mz_export: float = 250.0,
) -> PortfolioResolution:
    """
    When leptogenesis is enforced and the primary basin has not achieved full UV+IR+lepto
    acceptance, shoot up to 3 eta_B > 0 sibling basins in parallel and promote any sibling
    that strictly improves `(rank_tier, chi2_mz)`.
    """
    no_change = PortfolioResolution(
        uv_package=best_pkg,
        fit=best_fit,
        round_trip=best_rt,
        next_target=best_next_target,
        next_lam=best_next_lam,
        promoted=False,
        extras=(),
        evaluated_sectors=frozenset(),
    )
    if (not cfg_hp.enforce_leptogenesis) or (best_pkg.accepted and best_rt.accepted):
        return no_change

    selected = _select_positive_eta_siblings(
        final_global_portfolio,
        secondary_pool,
        cfg_hp=cfg_hp,
        max_siblings=3,
    )
    if not selected:
        return no_change

    evaluated = shoot_portfolio_siblings_parallel(
        extractor,
        selected,
        gates=gates,
        src_hash=src_hash,
        cfg_hp=cfg_hp,
    )
    if not evaluated:
        return no_change

    evaluated_sectors = frozenset(extract_fit_sign_sector(res.candidate.fit) for res in evaluated)
    extras: list[SecondaryYukawaCandidate] = []
    winner = evaluated[0]
    promoted = False

    if winner.score < best_score:
        promoted = True
        logger.info(
            "Portfolio promotion for %s: sibling tier=%d chi2_mz=%.2f supersedes primary "
            "tier=%d chi2_mz=%.2f.",
            best_fit.config.label,
            winner.score[0],
            winner.score[1],
            best_score[0],
            best_score[1],
        )
        if math.isfinite(best_rt.chi2_mz_total) and best_rt.chi2_mz_total <= max_mz_export:
            extras.append(
                SecondaryYukawaCandidate(
                    uv_package=best_pkg, fit=best_fit, round_trip=best_rt
                )
            )
        best_pkg = winner.candidate.uv_package
        best_fit = winner.candidate.fit
        best_rt = winner.candidate.round_trip
        best_next_target = winner.next_target
        best_next_lam = winner.next_lam
        remaining = evaluated[1:]
    else:
        remaining = evaluated

    for res in remaining:
        mz_val = res.candidate.round_trip.chi2_mz_total
        if math.isfinite(mz_val) and mz_val <= max_mz_export:
            extras.append(res.candidate)

    return PortfolioResolution(
        uv_package=best_pkg,
        fit=best_fit,
        round_trip=best_rt,
        next_target=best_next_target,
        next_lam=best_next_lam,
        promoted=promoted,
        extras=tuple(extras),
        evaluated_sectors=evaluated_sectors,
    )


__all__ = [
    "PortfolioCandidateResult",
    "PortfolioResolution",
    "merge_secondary_candidates",
    "resolve_portfolio_promotion",
    "score_shooting_candidate",
    "shoot_portfolio_siblings_parallel",
]
