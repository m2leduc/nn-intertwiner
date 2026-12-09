from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner.blackboard_ast import ExprAST, rat_ast_bounded
from intertwiner.clifford_bridge_proposer import CommutingCheck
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
    blowup_cap: float = 12.0,
) -> tuple[list[CoupledRGState], np.ndarray, bool]:
    """
    Evolve (alpha_inv_int, Y_u, Y_d, Y_e, Y_nu, M_R, W_nu) from M_GUT -> M_I
    using exact intermediate-stage 2-loop gauge RGEs and intermediate-group
    gauge anomalous dimensions on the Yukawa matrices (G_422 or G_3221).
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
            g_w = -(45.0 / 4.0) * g4_2 - 4.5 * g2L_2
        else:
            g3_2, g2L_2, g2R_2, gBL_2 = float(g_sq[0]), float(g_sq[1]), float(g_sq[2]), float(g_sq[3])
            g_q = -8.0 * g3_2 - 2.25 * g2L_2 - 2.25 * g2R_2 - 0.25 * gBL_2
            g_l = -2.25 * g2L_2 - 2.25 * g2R_2 - 2.25 * gBL_2
            g_mr = -4.5 * g2R_2 - 2.25 * gBL_2
            g_w = -4.5 * g2L_2 - 2.25 * gBL_2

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
        return max(max_g, max_y) > blowup_cap

    sub = 6
    for idx in range(len(t_grid) - 1):
        h = (float(t_grid[idx + 1]) - float(t_grid[idx])) / sub
        for _ in range(sub):
            k1 = _int_rhs(a_cur, Yu, Yd, Ye, Ynu, MR, Wnu)
            k2 = _int_rhs(*(v + 0.5 * h * dv for v, dv in zip((a_cur, Yu, Yd, Ye, Ynu, MR, Wnu), k1, strict=True)))
            k3 = _int_rhs(*(v + 0.5 * h * dv for v, dv in zip((a_cur, Yu, Yd, Ye, Ynu, MR, Wnu), k2, strict=True)))
            k4 = _int_rhs(*(v + h * dv for v, dv in zip((a_cur, Yu, Yd, Ye, Ynu, MR, Wnu), k3, strict=True)))
            nxt = tuple(
                v + (h / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)
                for v, d1, d2, d3, d4 in zip((a_cur, Yu, Yd, Ye, Ynu, MR, Wnu), k1, k2, k3, k4, strict=True)
            )
            if _is_blowup(nxt[0], nxt[1], nxt[2], nxt[3], nxt[4]):
                return states, a_cur, True
            a_cur, Yu, Yd, Ye, Ynu, MR, Wnu = nxt
        states.append(_to_state(float(t_grid[idx + 1]), a_cur, Yu, Yd, Ye, Ynu, MR, Wnu))

    return states, a_cur, False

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
) -> TwoStageCoupledRGResult:
    """
    Full two-stage Spin(10) unification + coupled Yukawa/seesaw evolution:
      1. Solves 2-loop gauge unification (M_I, M_GUT, alpha_GUT) for `chain`.
      2. Evaluates Super-K / Hyper-K d=6 proton lifetime tau(p -> e+ pi0).
      3. Runs M_GUT -> M_I under G_int (PS or LR, including Type-II M_L matched
         into W_nu(M_GUT) = -M_L/v_ew^2) and matches cleanly into
         rg_gauge_yukawa.py's 2-loop SM + nuSM engine from M_I -> M_Z with
         sequential M_R3 -> M_R2 -> M_R1 decoupling.
    """
    unif = solve_two_stage_unification(
        chain=chain,
        complex_bidoublet=complex_bidoublet,
        include_sigma_15_2_2=include_sigma_15_2_2,
        g_mz=g_mz,
        loop_order=loop_order,
        include_msbar_matching=include_msbar_matching,
    )
    pdecay = compute_proton_decay_e_pi0(
        unif, boundary=boundary, super_k_bound_yr=super_k_bound_yr
    )

    t_gut = math.log(unif.m_gut_gev)
    t_mi = math.log(unif.m_i_gev)
    t_mz = math.log(M_Z_GEV)

    M_L_sym = 0.5 * (boundary.M_L_gev + boundary.M_L_gev.T).astype(np.complex128)
    W_nu_gut = -M_L_sym / (boundary.v_ew_gev ** 2)

    init_state = CoupledRGState(
        scale_log_mu=t_gut,
        g1=unif.g_gut, g2=unif.g_gut, g3=unif.g_gut, lam=lam_mi,
        Y_u=boundary.Y_u.astype(np.complex128).copy(),
        Y_d=boundary.Y_d.astype(np.complex128).copy(),
        Y_e=boundary.Y_e.astype(np.complex128).copy(),
        Y_nu=boundary.Y_nu.astype(np.complex128).copy(),
        M_R=0.5 * (boundary.M_R_gev + boundary.M_R_gev.T).astype(np.complex128),
        W_nu=W_nu_gut,
    )

    if (not unif.is_hierarchy_physical) or (t_mi >= t_gut) or (t_mz >= t_mi):
        final_obs = extract_low_energy_observables(
            init_state, v_ew_gev=boundary.v_ew_gev, M_L_gev=None, ordering=ordering
        )
        coupled_rg = CoupledRGResult(
            loop_order=loop_order,
            t_grid=np.array([t_gut], dtype=np.float64),
            states=(init_state,),
            thresholds=(),
            final_state=init_state,
            final_observables=final_obs,
            hit_landau_pole=True,
        )
        return TwoStageCoupledRGResult(
            unification=unif,
            proton_decay=pdecay,
            coupled_rg=coupled_rg,
        )

    # Stage 1: M_GUT -> M_I under intermediate gauge group
    int_sys = unif.intermediate_beta_system
    a_int_gut = _match_gut_to_intermediate(
        chain, unif.alpha_gut_inv, include_msbar_matching=include_msbar_matching
    )
    upper_states, _, hit_landau = _intermediate_yukawa_step_rk4(
        chain,
        a_int_gut,
        int_sys.b_np,
        int_sys.B_np,
        init_state,
        t_mi,
        loop_order=loop_order,
        n_points=max(16, points_per_segment // 2),
        include_msbar_matching=include_msbar_matching,
    )

    thresholds: list[ThresholdDecouplingEvent] = []
    if hit_landau:
        all_states: list[CoupledRGState] = list(upper_states)
        cur_state = upper_states[-1]
    else:
        # Lock exact matched SM gauge couplings at M_I^- before Stage 2
        cur_state = dataclasses.replace(
            upper_states[-1],
            g1=unif.g_sm_at_mi[0],
            g2=unif.g_sm_at_mi[1],
            g3=unif.g_sm_at_mi[2],
            lam=lam_mi,
        )
        all_states = list(upper_states[:-1]) + [cur_state]

        def _decouple_above_scale(
            st: CoupledRGState, *, cap_to_state_scale: bool = False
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

        # Decouple any RHNs heavier than (or degenerate with) M_I at the matching scale
        cur_state = _decouple_above_scale(cur_state, cap_to_state_scale=True)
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
            cur_state = _decouple_above_scale(cur_state)
            if cur_state.scale_log_mu <= t_mz + 1e-12:
                all_states[-1] = cur_state
                break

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

# =============================================================================
# 5. Blackboard BridgeMorphism Gates & Rational Symbol Dictionary Helper
# =============================================================================

def build_unification_proton_bridge_checks(
    unif: TwoStageUnificationResult,
    pdecay: ProtonDecayReport,
    *,
    enforce_hyper_k_10yr: bool = False,
) -> tuple[list[CommutingCheck], dict[str, ExprAST]]:
    """
    Emit canonical CommutingChecks & ExactRational ExprASTs to attach onto any
    RG_FLOW_LIFT BridgeMorphism in spin10_yukawa_blackboard.py.
    """
    res_fin = math.isfinite(unif.residual_norm)
    tau_fin = math.isfinite(pdecay.tau_e_pi0_yr)
    log10_tau = math.log10(max(pdecay.tau_e_pi0_yr, 1.0)) if tau_fin else float("nan")
    checks = [
        CommutingCheck(
            source_op="unification_two_stage_convergence",
            target_op=f"2-loop {unif.chain} gauge unification residual < 1e-6",
            discrepancy_norm=0.0 if unif.converged else (unif.residual_norm if res_fin else 1e12),
            exact_symbolic_match=unif.converged,
        ),
        CommutingCheck(
            source_op="unification_sub_planck_hierarchy",
            target_op="M_Z < M_I < M_GUT < M_Pl_red & alpha_GUT^-1 > 1",
            discrepancy_norm=0.0 if unif.is_hierarchy_physical else 1.0,
            exact_symbolic_match=unif.is_hierarchy_physical,
        ),
        CommutingCheck(
            source_op="proton_decay_super_k_gate",
            target_op=f"tau(p -> e+ pi0) >= {pdecay.super_k_bound_yr:.2e} yr",
            discrepancy_norm=0.0
            if pdecay.passes_super_k
            else (max(0.0, math.log10(pdecay.super_k_bound_yr) - log10_tau) if tau_fin else 1e12),
            exact_symbolic_match=pdecay.passes_super_k,
        ),
    ]
    if enforce_hyper_k_10yr:
        hk_ok = (
            unif.is_hierarchy_physical
            and tau_fin
            and (pdecay.tau_e_pi0_yr >= pdecay.hyper_k_10yr_yr)
        )
        checks.append(
            CommutingCheck(
                source_op="proton_decay_hyper_k_gate",
                target_op=f"tau(p -> e+ pi0) >= {pdecay.hyper_k_10yr_yr:.2e} yr",
                discrepancy_norm=0.0
                if hk_ok
                else (max(0.0, math.log10(pdecay.hyper_k_10yr_yr) - log10_tau) if tau_fin else 1e12),
                exact_symbolic_match=hk_ok,
            )
        )

    sym_dict: dict[str, ExprAST] = {
        "GUT_Log10_M_I_GeV": rat_ast_bounded(unif.log10_m_i_gev, max_denom=1000, allow_nonfinite=True),
        "GUT_Log10_M_GUT_GeV": rat_ast_bounded(unif.log10_m_gut_gev, max_denom=1000, allow_nonfinite=True),
        "GUT_Alpha_Inv": rat_ast_bounded(unif.alpha_gut_inv, max_denom=1000, allow_nonfinite=True),
        "Proton_Log10_Tau_e_pi0_Yr": rat_ast_bounded(log10_tau, max_denom=1000, allow_nonfinite=True),
        "Proton_A_SL": rat_ast_bounded(pdecay.A_SL, max_denom=1000, allow_nonfinite=True),
        "Proton_A_SR": rat_ast_bounded(pdecay.A_SR, max_denom=1000, allow_nonfinite=True),
    }
    return checks, sym_dict
