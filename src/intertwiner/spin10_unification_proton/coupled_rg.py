from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner.rg_gauge_yukawa import (
    INV_16PI2,
    CoupledRGResult,
    CoupledRGState,
    ThresholdDecouplingEvent,
    _decouple_heaviest_rhn,
    _integrate_segment_fp64,
    extract_low_energy_observables,
)

from .models import M_Z_GEV, SUPER_K_TAU_E_PI0_YR, IntermediateChain
from .proton_decay import ProtonDecayReport, compute_proton_decay_e_pi0
from .unification import (
    TwoStageUnificationResult,
    _match_gut_to_intermediate,
    _match_intermediate_to_sm,
    solve_two_stage_unification,
)

# =============================================================================
# 4. Two-Stage Coupled Gauge-Yukawa-Seesaw Evolution (Extends rg_gauge_yukawa.py)
# =============================================================================

@dataclass(frozen=True)
class TwoStageCoupledRGResult:
    unification: TwoStageUnificationResult
    proton_decay: ProtonDecayReport
    coupled_rg: CoupledRGResult

def _intermediate_yukawa_step_rk4(
    chain: IntermediateChain,
    a_inv_int_0: np.ndarray,
    b_int: np.ndarray,
    B_int: np.ndarray,
    state_0: CoupledRGState,
    t_end: float,
    *,
    loop_order: Literal[1, 2],
    n_points: int,
    include_msbar_matching: bool,
    stop_at_heaviest_rhn: bool = True,
    blowup_cap: float = 12.0,
) -> tuple[list[CoupledRGState], np.ndarray, bool, bool]:
    """
    Evolve (alpha_inv_int, Y_u, Y_d, Y_e, Y_nu, M_R, W_nu) from ``state_0.scale_log_mu``
    down to ``t_end`` using exact intermediate-stage ``loop_order``-loop pure-gauge RGEs
    and 1-loop intermediate-group (2HDM bidoublet) RGEs for Y_u, Y_d, Y_e, Y_nu, M_R,
    and the effective dimension-5 Weinberg operator W_nu (with 2HDM SU(2)_L gauge
    anomalous dimension ``-3 g_{2L}^2``). The SM Higgs quartic ``lam`` is held at the
    matching parameter ``state_0.lam`` above M_I.

    Returns ``(states, a_inv_int_end, hit_rhn_threshold, hit_landau_pole)``.
    """
    t0 = state_0.scale_log_mu
    t_grid = np.linspace(t0, t_end, max(2, n_points), dtype=np.float64)
    c1 = -b_int / (2.0 * math.pi)
    c2 = -B_int / (8.0 * (math.pi ** 2))
    I3 = np.eye(3, dtype=np.complex128)

    def _int_rhs(
        a_inv: np.ndarray,
        Yu: np.ndarray,
        Yd: np.ndarray,
        Ye: np.ndarray,
        Ynu: np.ndarray,
        MR: np.ndarray,
        Wnu: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        safe = np.where(np.abs(a_inv) < 1e-6, 1e-6, a_inv)
        da_inv = c1 if loop_order == 1 else (c1 + c2 @ (1.0 / safe))
        g_sq = (4.0 * math.pi) / safe

        Hu = Yu @ Yu.conj().T
        Hd = Yd @ Yd.conj().T
        He = Ye @ Ye.conj().T
        Hnu = Ynu @ Ynu.conj().T if Ynu.shape[1] > 0 else np.zeros((3, 3), dtype=np.complex128)
        Rnu = Ynu.conj().T @ Ynu if Ynu.shape[1] > 0 else np.zeros((0, 0), dtype=np.complex128)
        # 2HDM bidoublet Phi(1,2,2) Yukawa traces (distinct H_u and H_d doublets above M_I)
        T_u = float(np.real(np.trace(3.0 * Hu + Hnu)))
        T_d = float(np.real(np.trace(3.0 * Hd + He)))

        if chain in ("PS_422", "PS_422D"):
            g4_2, g2L_2, g2R_2 = float(g_sq[0]), float(g_sq[1]), float(g_sq[2])
            g_q = -(45.0 / 4.0) * g4_2 - 2.25 * g2L_2 - 2.25 * g2R_2
            g_l = g_q
            g_mr = -(45.0 / 4.0) * g4_2 - 4.5 * g2R_2
        else:
            g3_2, g2L_2, g2R_2, gBL_2 = float(g_sq[0]), float(g_sq[1]), float(g_sq[2]), float(g_sq[3])
            g_q = -8.0 * g3_2 - 2.25 * g2L_2 - 2.25 * g2R_2 - 0.25 * gBL_2
            g_l = -2.25 * g2L_2 - 2.25 * g2R_2 - 2.25 * gBL_2
            g_mr = -4.5 * g2R_2 - 2.25 * gBL_2
        # Effective 2HDM dimension-5 Weinberg operator W_nu (L_L H_u)(L_L H_u) 1-loop gauge factor
        g_w = -3.0 * g2L_2

        # 2HDM bidoublet 1-loop Yukawa self-interactions (+0.5 cross-term, separate T_u/T_d)
        dYu = INV_16PI2 * ((1.5 * Hu + 0.5 * Hd + (T_u + g_q) * I3) @ Yu)
        dYd = INV_16PI2 * ((1.5 * Hd + 0.5 * Hu + (T_d + g_q) * I3) @ Yd)
        dYe = INV_16PI2 * ((1.5 * He + 0.5 * Hnu + (T_d + g_l) * I3) @ Ye)
        dYnu = (
            INV_16PI2 * ((1.5 * Hnu + 0.5 * He + (T_u + g_l) * I3) @ Ynu)
            if Ynu.shape[1] > 0
            else np.zeros_like(Ynu)
        )
        # Heavy RHN Majorana mass RGE above M_I including SU(2)_R x U(1)_{B-L} / SU(4)_C gauge charges
        dMR = (
            INV_16PI2 * (Rnu.T @ MR + MR @ Rnu + g_mr * MR)
            if MR.shape[0] > 0
            else np.zeros_like(MR)
        )
        # Weyl L-R U(3)_L-covariant 2HDM Weinberg operator RGE above M_I (+0.5 He, +0.5 Hnu)
        dWnu = INV_16PI2 * (
            (g_w + 2.0 * T_u) * Wnu
            + 0.5 * (He @ Wnu + Wnu @ He.T)
            + 0.5 * (Hnu @ Wnu + Wnu @ Hnu.T)
        )
        return da_inv, dYu, dYd, dYe, dYnu, dMR, dWnu

    def _to_state(
        t_val: float,
        a_inv: np.ndarray,
        Yu: np.ndarray,
        Yd: np.ndarray,
        Ye: np.ndarray,
        Ynu: np.ndarray,
        MR: np.ndarray,
        Wnu: np.ndarray,
    ) -> CoupledRGState:
        a_sm = _match_intermediate_to_sm(chain, a_inv, include_msbar_matching=include_msbar_matching)
        g1, g2, g3 = (math.sqrt(4.0 * math.pi / max(float(a), 1e-6)) for a in a_sm)
        return CoupledRGState(
            scale_log_mu=t_val,
            g1=g1, g2=g2, g3=g3, lam=state_0.lam,
            Y_u=Yu.copy(), Y_d=Yd.copy(), Y_e=Ye.copy(),
            Y_nu=Ynu.copy(), M_R=0.5 * (MR + MR.T), W_nu=0.5 * (Wnu + Wnu.T),
        )

    a_cur = a_inv_int_0.copy()
    Yu, Yd, Ye, Ynu = state_0.Y_u.copy(), state_0.Y_d.copy(), state_0.Y_e.copy(), state_0.Y_nu.copy()
    MR, Wnu = state_0.M_R.copy(), state_0.W_nu.copy()
    states = [_to_state(t0, a_cur, Yu, Yd, Ye, Ynu, MR, Wnu)]

    def _is_blowup(a_v: np.ndarray, u_m: np.ndarray, d_m: np.ndarray, e_m: np.ndarray, n_m: np.ndarray) -> bool:
        if not (
            np.all(np.isfinite(a_v))
            and np.all(np.isfinite(u_m))
            and np.all(np.isfinite(d_m))
            and np.all(np.isfinite(e_m))
            and np.all(np.isfinite(n_m))
        ):
            return True
        if float(np.min(a_v)) <= 0.0:
            return True
        max_g = float(np.max(np.sqrt((4.0 * math.pi) / a_v)))
        max_y = max(float(np.max(np.abs(u_m))), float(np.max(np.abs(d_m))), float(np.max(np.abs(e_m))))
        if n_m.size > 0:
            max_y = max(max_y, float(np.max(np.abs(n_m))))
        return max(max_g, max_y) >= blowup_cap

    if _is_blowup(a_cur, Yu, Yd, Ye, Ynu):
        return states, a_cur, False, True

    def _rhn_log_gap(t_val: float, mr_mat: np.ndarray) -> float:
        svals = np.linalg.svd(mr_mat, compute_uv=False)
        return t_val - math.log(max(float(svals[0]), 1e-30))

    sub = 6
    check_rhn = stop_at_heaviest_rhn and MR.shape[0] > 0 and t_end < t0
    for idx in range(len(t_grid) - 1):
        ta, tb = float(t_grid[idx]), float(t_grid[idx + 1])
        h = (tb - ta) / sub
        t_cur = ta
        for _ in range(sub):
            cur_tup = (a_cur, Yu, Yd, Ye, Ynu, MR, Wnu)
            k1 = _int_rhs(*cur_tup)
            k2 = _int_rhs(*(v + 0.5 * h * dv for v, dv in zip(cur_tup, k1, strict=True)))
            k3 = _int_rhs(*(v + 0.5 * h * dv for v, dv in zip(cur_tup, k2, strict=True)))
            k4 = _int_rhs(*(v + h * dv for v, dv in zip(cur_tup, k3, strict=True)))
            nxt = tuple(
                v + (h / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)
                for v, d1, d2, d3, d4 in zip(cur_tup, k1, k2, k3, k4, strict=True)
            )
            if _is_blowup(nxt[0], nxt[1], nxt[2], nxt[3], nxt[4]):
                return states, a_cur, False, True
            t_next = t_cur + h
            if check_rhn:
                g_prev = _rhn_log_gap(t_cur, MR)
                g_next = _rhn_log_gap(t_next, nxt[5])
                if g_prev >= 0.0 and g_next <= 0.0:
                    frac = g_prev / max(g_prev - g_next, 1e-30)
                    t_th = t_cur + frac * h
                    interp = tuple(
                        v0 + frac * (v1 - v0) for v0, v1 in zip(cur_tup, nxt, strict=True)
                    )
                    states.append(_to_state(t_th, *interp))
                    return states, interp[0], True, False
            a_cur, Yu, Yd, Ye, Ynu, MR, Wnu = nxt
            t_cur = t_next
        states.append(_to_state(tb, a_cur, Yu, Yd, Ye, Ynu, MR, Wnu))

    return states, a_cur, False, False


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


def _evolve_two_stage_once(
    unif: TwoStageUnificationResult,
    init_state: CoupledRGState,
    *,
    chain: IntermediateChain,
    lam_mi: float,
    loop_order: Literal[1, 2],
    include_msbar_matching: bool,
    points_per_segment: int,
    decouple_rhns: bool,
) -> tuple[list[CoupledRGState], list[ThresholdDecouplingEvent], CoupledRGState, bool]:
    t_mi = math.log(unif.m_i_gev)
    t_mz = math.log(M_Z_GEV)
    int_sys = unif.intermediate_beta_system
    a_int_cur = _match_gut_to_intermediate(
        chain, unif.alpha_gut_inv, include_msbar_matching=include_msbar_matching
    )

    thresholds: list[ThresholdDecouplingEvent] = []
    cur_state = _decouple_rhns_above_scale(
        init_state, thresholds, decouple_rhns=decouple_rhns, cap_to_state_scale=True
    )

    # Stage 1: M_GUT -> M_I under intermediate gauge group with exact M_Rk thresholds
    upper_states: list[CoupledRGState] = []
    hit_landau = False
    while True:
        seg_states, a_int_cur, hit_rhn, hit_landau = _intermediate_yukawa_step_rk4(
            chain,
            a_int_cur,
            int_sys.b_np,
            int_sys.B_np,
            cur_state,
            t_mi,
            loop_order=loop_order,
            n_points=max(16, points_per_segment // 2),
            include_msbar_matching=include_msbar_matching,
            stop_at_heaviest_rhn=decouple_rhns,
        )
        if upper_states and seg_states:
            upper_states.extend(seg_states[1:])
        else:
            upper_states.extend(seg_states)
        cur_state = seg_states[-1]
        if hit_landau or not hit_rhn:
            break
        cur_state, ev = _decouple_heaviest_rhn(cur_state)
        thresholds.append(ev)
        cur_state = _decouple_rhns_above_scale(cur_state, thresholds, decouple_rhns=decouple_rhns)
        if cur_state.scale_log_mu <= t_mi + 1e-12:
            upper_states[-1] = cur_state
            break

    if hit_landau:
        return upper_states, thresholds, cur_state, True

    # Lock exact matched SM gauge couplings at M_I^- before Stage 2
    cur_state = dataclasses.replace(
        upper_states[-1],
        g1=unif.g_sm_at_mi[0],
        g2=unif.g_sm_at_mi[1],
        g3=unif.g_sm_at_mi[2],
        lam=lam_mi,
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

    return all_states, thresholds, cur_state, hit_landau


def run_two_stage_coupled_gut_to_ir_rg(
    boundary: GUTYukawaBoundaryExport,
    *,
    chain: IntermediateChain = "PS_422",
    complex_bidoublet: bool = True,
    include_sigma_15_2_2: bool = False,
    g_mz: tuple[float, float, float] = (0.461425, 0.65184, 1.2143),
    lam_mi: float = 0.04,
    loop_order: Literal[1, 2] = 2,
    include_msbar_matching: bool = True,
    points_per_segment: int = 40,
    decouple_rhns: bool = True,
    super_k_bound_yr: float = SUPER_K_TAU_E_PI0_YR,
    ordering: Literal["NO", "IO"] = "NO",
    yukawa_unification_iters: int = 3,
) -> TwoStageCoupledRGResult:
    """
    Full two-stage Spin(10) unification + coupled Yukawa/seesaw evolution:
      1. Solves 2-loop gauge unification (M_I, M_GUT, alpha_GUT) for `chain`,
         iteratively feeding back the integrated Stage-2 2-loop SM Yukawa shift
         when ``loop_order == 2`` so the coupled IR gauge couplings match ``g_mz``.
      2. Evaluates Super-K / Hyper-K d=6 proton lifetime tau(p -> e+ pi0).
      3. Runs M_GUT -> M_I under G_int (PS or LR, 1-loop intermediate Yukawa/M_R/W_nu
         and exact ``loop_order``-loop intermediate gauge RGEs) with sequential RHN
         decoupling at actual thresholds ``M_I < M_{Rk} < M_GUT``, then matches into
         ``rg_gauge_yukawa``'s 2-loop SM + nuSM engine from M_I -> M_Z.
    """
    M_L_sym = 0.5 * (boundary.M_L_gev + boundary.M_L_gev.T).astype(np.complex128)
    W_nu_gut = -M_L_sym / (boundary.v_ew_gev ** 2)
    t_mz = math.log(M_Z_GEV)
    alpha_inv_mz_tgt = np.array([(4.0 * math.pi) / (g * g) for g in g_mz], dtype=np.float64)

    max_outer = max(1, yukawa_unification_iters) if loop_order == 2 else 1
    yuk_shift = np.zeros(3, dtype=np.float64)
    unif = solve_two_stage_unification(
        chain=chain,
        complex_bidoublet=complex_bidoublet,
        include_sigma_15_2_2=include_sigma_15_2_2,
        g_mz=g_mz,
        loop_order=loop_order,
        include_msbar_matching=include_msbar_matching,
    )

    all_states: list[CoupledRGState] = []
    thresholds: list[ThresholdDecouplingEvent] = []
    hit_landau = False
    cur_state: CoupledRGState | None = None

    for it in range(max_outer):
        if it > 0:
            unif = solve_two_stage_unification(
                chain=chain,
                complex_bidoublet=complex_bidoublet,
                include_sigma_15_2_2=include_sigma_15_2_2,
                g_mz=g_mz,
                loop_order=loop_order,
                include_msbar_matching=include_msbar_matching,
                sm_yukawa_alpha_inv_shift=yuk_shift.tolist(),
                initial_guess=(unif.log10_m_i_gev, unif.log10_m_gut_gev, unif.alpha_gut_inv),
            )
        t_gut = math.log(unif.m_gut_gev) if (math.isfinite(unif.m_gut_gev) and unif.m_gut_gev > 0.0) else float("nan")
        t_mi = math.log(unif.m_i_gev) if (math.isfinite(unif.m_i_gev) and unif.m_i_gev > 0.0) else float("nan")
        init_state = CoupledRGState(
            scale_log_mu=t_gut if math.isfinite(t_gut) else 0.0,
            g1=unif.g_gut, g2=unif.g_gut, g3=unif.g_gut, lam=lam_mi,
            Y_u=boundary.Y_u.astype(np.complex128).copy(),
            Y_d=boundary.Y_d.astype(np.complex128).copy(),
            Y_e=boundary.Y_e.astype(np.complex128).copy(),
            Y_nu=boundary.Y_nu.astype(np.complex128).copy(),
            M_R=0.5 * (boundary.M_R_gev + boundary.M_R_gev.T).astype(np.complex128),
            W_nu=W_nu_gut,
        )
        if (not unif.is_hierarchy_physical) or (t_mi >= t_gut) or (t_mz >= t_mi):
            all_states, thresholds, cur_state, hit_landau = [init_state], [], init_state, True
            break

        all_states, thresholds, cur_state, hit_landau = _evolve_two_stage_once(
            unif,
            init_state,
            chain=chain,
            lam_mi=lam_mi,
            loop_order=loop_order,
            include_msbar_matching=include_msbar_matching,
            points_per_segment=points_per_segment,
            decouple_rhns=decouple_rhns,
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
    # Type-II M_L was initialized into W_nu(M_GUT) = -M_L/v^2 and RG-evolved; pass M_L_gev=None
    final_obs = extract_low_energy_observables(
        cur_state, v_ew_gev=boundary.v_ew_gev, M_L_gev=None, ordering=ordering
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
    )
