from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner.rg_gauge_yukawa import (
    CoupledRGResult,
    CoupledRGState,
    ThresholdDecouplingEvent,
    _decouple_heaviest_rhn,
    _integrate_segment_fp64,
    extract_low_energy_observables,
)
from intertwiner.rg_gauge_yukawa.takagi_contract import symmetric_majorana_matrix

from .models import M_Z_GEV, SUPER_K_TAU_E_PI0_YR, IntermediateChain
from .proton_decay import ProtonDecayReport, compute_proton_decay_e_pi0
from .stage1_rge import (
    PERTURBATIVE_FR_MAX,
    Stage1IntermediateState,
    integrate_stage1_rg,
    match_gut_boundary_to_stage1,
    match_stage1_to_sm_state,
)
from .thresholds import solve_optimal_threshold_envelope
from .unification import (
    TwoStageUnificationResult,
    _match_gut_to_intermediate,
    solve_two_stage_unification,
)

# =============================================================================
# Two-Stage Coupled Gauge-Yukawa-Seesaw Evolution (Extends rg_gauge_yukawa.py)
# =============================================================================


@dataclass(frozen=True)
class TwoStageCoupledRGResult:
    unification: TwoStageUnificationResult
    proton_decay: ProtonDecayReport
    coupled_rg: CoupledRGResult
    stage1_v_R_gev: float = 0.0
    stage1_fR_norm_gut: float = 0.0
    stage1_fR_perturbative: bool = True
    stage1_violation: str | None = None
    stage1_final_state: Stage1IntermediateState | None = None
    threshold_eta_budget: float = 0.0
    threshold_eta_max_used: float = 0.0
    stage1_gut_projection_residual: float = 0.0


def _decouple_rhns_above_scale(
    st: CoupledRGState,
    thresholds: list[ThresholdDecouplingEvent],
    *,
    decouple_rhns: bool,
    cap_to_state_scale: bool = False,
) -> CoupledRGState:
    while decouple_rhns and st.n_active_rhn > 0:
        svals = np.linalg.svd(st.M_R, compute_uv=False)
        if float(svals[0]) >= st.mu_gev * (1.0 - 1e-12):
            st, ev = _decouple_heaviest_rhn(st)
            if cap_to_state_scale and ev.threshold_mu_gev > st.mu_gev:
                ev = dataclasses.replace(ev, threshold_mu_gev=st.mu_gev)
            thresholds.append(ev)
        else:
            break
    return st


def _resolve_stage1_v_R_gev(
    unif: TwoStageUnificationResult,
    v_R_gev: float | None,
) -> float:
    """Resolve the Delta_R symmetry-breaking VEV v_R at mu = M_I (default M_I / g_{2R}(M_I))."""
    if v_R_gev is not None:
        if (not math.isfinite(v_R_gev)) or v_R_gev <= 0.0:
            raise ValueError(f"v_R_gev must be finite and positive, got {v_R_gev!r}.")
        return float(v_R_gev)
    if "SU2_R" not in unif.alpha_inv_at_mi_above:
        raise ValueError(
            f"alpha_inv_at_mi_above lacks SU2_R for chain {unif.chain!r}; "
            "refusing to fabricate a default coupling."
        )
    a2r_inv = float(unif.alpha_inv_at_mi_above["SU2_R"])
    if not (math.isfinite(a2r_inv) and a2r_inv > 0.0):
        raise ValueError(f"alpha_inv_at_mi_above['SU2_R'] must be finite and > 0, got {a2r_inv!r}.")
    g2r = math.sqrt((4.0 * math.pi) / max(a2r_inv, 1e-6))
    return float(unif.m_i_gev) / max(g2r, 1e-6)


def _evolve_two_stage_once(
    unif: TwoStageUnificationResult,
    boundary: GUTYukawaBoundaryExport,
    *,
    chain: IntermediateChain,
    complex_bidoublet: bool,
    include_sigma_15_2_2: bool,
    v_R_gev: float,
    lam_mi: float,
    loop_order: Literal[1, 2],
    include_msbar_matching: bool,
    points_per_segment: int,
    decouple_rhns: bool,
    threshold_shifts_gut: Sequence[float] | None = None,
    threshold_shifts_mi: Sequence[float] | None = None,
) -> tuple[
    list[CoupledRGState],
    list[ThresholdDecouplingEvent],
    CoupledRGState,
    Stage1IntermediateState,
    float,
    bool,
    str | None,
    bool,
]:
    t_gut = math.log(unif.m_gut_gev)
    t_mi = math.log(unif.m_i_gev)
    t_mz = math.log(M_Z_GEV)
    int_sys = unif.intermediate_beta_system
    a_int_gut = _match_gut_to_intermediate(
        chain,
        unif.alpha_gut_inv,
        include_msbar_matching=include_msbar_matching,
        threshold_shifts_gut=threshold_shifts_gut,
    )

    st1_gut, fR_norm_gut, is_fR_pert = match_gut_boundary_to_stage1(
        boundary,
        chain,
        alpha_inv_int_gut=a_int_gut,
        t_gut=t_gut,
        v_R_gev=v_R_gev,
        complex_bidoublet=complex_bidoublet,
        include_sigma_15_2_2=include_sigma_15_2_2,
    )
    sm_gut = match_stage1_to_sm_state(
        st1_gut, include_msbar_matching=include_msbar_matching, lam_sm=lam_mi
    )
    if not is_fR_pert:
        return (
            [sm_gut],
            [],
            sm_gut,
            st1_gut,
            fR_norm_gut,
            False,
            "NON_PERTURBATIVE_FR_ABOVE_MI",
            True,
        )

    # Stage 1: M_GUT -> M_I under G_int with full bidoublet + Sigma + Majorana f_R/f_L RGEs
    # and Stage-1 2-loop gauge Yukawa feedback. No RHN decoupling occurs above M_I.
    upper_states, st1_mi, hit_landau = integrate_stage1_rg(
        st1_gut,
        int_sys.b_np,
        int_sys.B_np,
        t_mi,
        loop_order=loop_order,
        n_points=max(16, points_per_segment // 2),
        include_msbar_matching=include_msbar_matching,
        lam_sm=lam_mi,
    )
    if hit_landau:
        return (
            upper_states,
            [],
            upper_states[-1],
            st1_mi,
            fR_norm_gut,
            True,
            "STAGE1_LANDAU_POLE",
            True,
        )

    # Match G_int(M_I^+) -> SM + nuSM(M_I^-), preserving Stage-1 2-loop gauge Yukawa shifts.
    # M_R(M_I) = f_R(M_I) * v_R is formed here; any RHN with M_Rk(M_I) >= M_I decouples AT M_I.
    thresholds: list[ThresholdDecouplingEvent] = []
    cur_state = match_stage1_to_sm_state(
        st1_mi,
        include_msbar_matching=include_msbar_matching,
        lam_sm=lam_mi,
        threshold_shifts_mi=threshold_shifts_mi,
    )
    all_states: list[CoupledRGState] = list(upper_states[:-1]) + [cur_state]
    cur_state = _decouple_rhns_above_scale(
        cur_state, thresholds, decouple_rhns=decouple_rhns, cap_to_state_scale=True
    )
    all_states[-1] = cur_state

    # Stage 2: M_I -> M_Z via exact 2-loop SM + nuSM engine from rg_gauge_yukawa.py
    while True:
        seg_states, hit_rhn, hit_landau = _integrate_segment_fp64(
            cur_state,
            t_mz,
            n_points=points_per_segment,
            loop_order=loop_order,
            stop_at_heaviest_rhn=decouple_rhns,
        )
        all_states.extend(seg_states[1:] if len(seg_states) > 1 else [])
        cur_state = seg_states[-1]
        if hit_landau or not hit_rhn:
            break
        cur_state, ev = _decouple_heaviest_rhn(cur_state)
        thresholds.append(ev)
        cur_state = _decouple_rhns_above_scale(cur_state, thresholds, decouple_rhns=decouple_rhns)
        if cur_state.scale_log_mu <= t_mz + 1e-12:
            all_states[-1] = cur_state
            break

    return (
        all_states,
        thresholds,
        cur_state,
        st1_mi,
        fR_norm_gut,
        True,
        "STAGE2_LANDAU_POLE" if hit_landau else None,
        hit_landau,
    )


def run_two_stage_coupled_gut_to_ir_rg(
    boundary: GUTYukawaBoundaryExport,
    *,
    chain: IntermediateChain = "PS_422",
    complex_bidoublet: bool = True,
    include_sigma_15_2_2: bool = False,
    v_R_gev: float | None = None,
    strict_fR_perturbativity: bool = False,
    g_mz: tuple[float, float, float] = (0.461425, 0.65184, 1.2143),
    lam_mi: float = 0.04,
    loop_order: Literal[1, 2] = 2,
    include_msbar_matching: bool = True,
    points_per_segment: int = 40,
    decouple_rhns: bool = True,
    super_k_bound_yr: float = SUPER_K_TAU_E_PI0_YR,
    enforce_hyper_k_10yr: bool = False,
    ordering: Literal["NO", "IO"] = "NO",
    yukawa_unification_iters: int = 4,
    threshold_eta_budget: float = 0.0,
    threshold_shifts_gut: Sequence[float] | None = None,
    threshold_shifts_mi: Sequence[float] | None = None,
) -> TwoStageCoupledRGResult:
    """
    Full two-stage Spin(10) unification + coupled bidoublet/Majorana/seesaw evolution:
      1. Solves 2-loop gauge unification (M_I, M_GUT, alpha_GUT) for `chain`,
         iteratively feeding back the integrated Stage-1 + Stage-2 2-loop Yukawa gauge
         shifts when ``loop_order == 2`` so coupled IR gauge couplings match ``g_mz``.
      2. Evaluates Super-K / Hyper-K d=6 proton lifetime tau(p -> e+ pi0).
      3. Runs M_GUT -> M_I under G_int (PS_422/PS_422D or LR_3221/LR_3221D) using exact
         1-loop bidoublet + optional Sigma(15,2,2) + Majorana f_R/f_L RGEs and Stage-1
         2-loop gauge Yukawa feedback. RHNs remain massless above M_I; non-perturbative
         ``||f_R(M_GUT)||_2 > sqrt(4*pi)`` is flagged via ``stage1_fR_perturbative=False``
         and ``hit_landau_pole=True`` (or raises ``ValueError`` when
         ``strict_fR_perturbativity=True``).
      4. At mu = M_I, breaks G_int -> SM via <Delta_R> = v_R, forming M_R(M_I) = f_R(M_I) v_R
         and matching into ``rg_gauge_yukawa``'s 2-loop SM + nuSM engine from M_I -> M_Z
         with sequential RHN decoupling at M_{Rk} <= M_I.
    """
    t_mz = math.log(M_Z_GEV)
    alpha_inv_mz_tgt = np.array([(4.0 * math.pi) / (g * g) for g in g_mz], dtype=np.float64)

    max_outer = max(1, yukawa_unification_iters) if loop_order == 2 else 1
    yuk_shift = np.zeros(3, dtype=np.float64)
    ts_gut = tuple(float(v) for v in threshold_shifts_gut) if threshold_shifts_gut is not None else None
    ts_mi = tuple(float(v) for v in threshold_shifts_mi) if threshold_shifts_mi is not None else None
    eta_max_used = 0.0
    if ts_gut is None and ts_mi is None and threshold_eta_budget > 0.0:
        env = solve_optimal_threshold_envelope(
            chain=chain,
            eta_budget=threshold_eta_budget,
            include_sigma_15_2_2=include_sigma_15_2_2,
            complex_bidoublet=complex_bidoublet,
            loop_order=loop_order,
            g_mz=g_mz,
            min_tau_p_yr=super_k_bound_yr,
            enforce_hyper_k_10yr=enforce_hyper_k_10yr,
        )
        ts_gut = env.threshold_shifts_gut
        ts_mi = env.threshold_shifts_mi
        eta_max_used = env.spec.max_abs_eta_used()
    unif = solve_two_stage_unification(
        chain=chain,
        complex_bidoublet=complex_bidoublet,
        include_sigma_15_2_2=include_sigma_15_2_2,
        g_mz=g_mz,
        loop_order=loop_order,
        include_msbar_matching=include_msbar_matching,
        threshold_shifts_gut=ts_gut,
        threshold_shifts_mi=ts_mi,
    )

    all_states: list[CoupledRGState] = []
    thresholds: list[ThresholdDecouplingEvent] = []
    hit_landau = False
    cur_state: CoupledRGState | None = None
    st1_final: Stage1IntermediateState | None = None
    resolved_vR = 0.0
    fR_norm_gut = 0.0
    is_fR_pert = True
    stage1_violation: str | None = None

    for it in range(max_outer):
        if it > 0:
            unif = solve_two_stage_unification(
                chain=chain,
                complex_bidoublet=complex_bidoublet,
                include_sigma_15_2_2=include_sigma_15_2_2,
                g_mz=g_mz,
                loop_order=loop_order,
                include_msbar_matching=include_msbar_matching,
                threshold_shifts_gut=ts_gut,
                threshold_shifts_mi=ts_mi,
                sm_yukawa_alpha_inv_shift=yuk_shift.tolist(),
                initial_guess=(unif.log10_m_i_gev, unif.log10_m_gut_gev, unif.alpha_gut_inv),
            )
        t_gut = (
            math.log(unif.m_gut_gev)
            if (math.isfinite(unif.m_gut_gev) and unif.m_gut_gev > 0.0)
            else float("nan")
        )
        t_mi = (
            math.log(unif.m_i_gev)
            if (math.isfinite(unif.m_i_gev) and unif.m_i_gev > 0.0)
            else float("nan")
        )
        if (not unif.is_hierarchy_physical) or (t_mi >= t_gut) or (t_mz >= t_mi):
            M_L_sym = symmetric_majorana_matrix(boundary.M_L_gev, "M_L_gev")
            fallback = CoupledRGState(
                scale_log_mu=t_gut if math.isfinite(t_gut) else float("nan"),
                g1=unif.g_gut,
                g2=unif.g_gut,
                g3=unif.g_gut,
                lam=lam_mi,
                Y_u=boundary.Y_u.astype(np.complex128).copy(),
                Y_d=boundary.Y_d.astype(np.complex128).copy(),
                Y_e=boundary.Y_e.astype(np.complex128).copy(),
                Y_nu=boundary.Y_nu.astype(np.complex128).copy(),
                M_R=symmetric_majorana_matrix(boundary.M_R_gev, "M_R_gev"),
                W_nu=-M_L_sym / (boundary.v_ew_gev ** 2),
            )
            all_states, thresholds, cur_state, hit_landau = [fallback], [], fallback, True
            stage1_violation = "UNPHYSICAL_GAUGE_HIERARCHY"
            break

        resolved_vR = _resolve_stage1_v_R_gev(unif, v_R_gev)
        (
            all_states,
            thresholds,
            cur_state,
            st1_final,
            fR_norm_gut,
            is_fR_pert,
            stage1_violation,
            hit_landau,
        ) = _evolve_two_stage_once(
            unif,
            boundary,
            chain=chain,
            complex_bidoublet=complex_bidoublet,
            include_sigma_15_2_2=include_sigma_15_2_2,
            v_R_gev=resolved_vR,
            lam_mi=lam_mi,
            loop_order=loop_order,
            include_msbar_matching=include_msbar_matching,
            points_per_segment=points_per_segment,
            decouple_rhns=decouple_rhns,
            threshold_shifts_gut=ts_gut,
            threshold_shifts_mi=ts_mi,
        )
        if not is_fR_pert and strict_fR_perturbativity:
            raise ValueError(
                f"Non-perturbative Majorana Yukawa ||f_R(M_GUT)||_2 = {fR_norm_gut:.3f} > "
                f"sqrt(4*pi) = {PERTURBATIVE_FR_MAX:.3f} for chain={chain!r} with v_R={resolved_vR:.3e} GeV "
                f"(M_I={unif.m_i_gev:.3e} GeV); RHNs cannot acquire M_R >> M_I above M_I."
            )
        if hit_landau or loop_order == 1 or it == max_outer - 1:
            break
        g_ir = (cur_state.g1, cur_state.g2, cur_state.g3)
        if any((not math.isfinite(g)) or g <= 0.0 for g in g_ir):
            break
        a_mz_coupled = np.array([(4.0 * math.pi) / (g * g) for g in g_ir], dtype=np.float64)
        if float(np.max(np.abs(a_mz_coupled - alpha_inv_mz_tgt))) < 1e-6:
            break
        a_mz_pure = np.asarray(unif.alpha_inv_at_mz_pred, dtype=np.float64) - yuk_shift
        yuk_shift = a_mz_coupled - a_mz_pure

    assert cur_state is not None
    pdecay = compute_proton_decay_e_pi0(
        unif, boundary=boundary, super_k_bound_yr=super_k_bound_yr
    )
    t_grid = np.array([s.scale_log_mu for s in all_states], dtype=np.float64)
    # Fail closed: never compute IR M_Z observables from an aborted or unphysical trajectory.
    final_obs = (
        {}
        if hit_landau
        else extract_low_energy_observables(
            cur_state, v_ew_gev=boundary.v_ew_gev, ordering=ordering
        )
    )
    coupled_rg = CoupledRGResult(
        loop_order=loop_order,
        t_grid=t_grid,
        states=tuple(all_states),
        thresholds=tuple(thresholds),
        final_state=cur_state,
        final_observables=final_obs,
        hit_landau_pole=hit_landau,
    )
    return TwoStageCoupledRGResult(
        unification=unif,
        proton_decay=pdecay,
        coupled_rg=coupled_rg,
        stage1_v_R_gev=resolved_vR,
        stage1_fR_norm_gut=fR_norm_gut,
        stage1_fR_perturbative=is_fR_pert,
        stage1_violation=stage1_violation,
        stage1_final_state=st1_final,
        threshold_eta_budget=float(threshold_eta_budget),
        threshold_eta_max_used=float(eta_max_used),
        stage1_gut_projection_residual=(
            float(st1_final.gut_projection_residual) if st1_final is not None else 0.0
        ),
    )
