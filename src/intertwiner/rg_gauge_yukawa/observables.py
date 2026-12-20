from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np

from intertwiner._contracts import GUTYukawaBoundaryExport

from .models import CoupledRGResult, CoupledRGState, ThresholdDecouplingEvent
from .rge import _decouple_heaviest_rhn, _integrate_segment_fp64
from .takagi_contract import checked_takagi, require_majorana_matrix, symmetric_majorana_matrix


def _wrap_deg(rad: float) -> float:
    """Wrap angle in radians to degrees in (-180, 180]."""
    deg = math.degrees(rad) % 360.0
    if deg > 180.0:
        deg -= 360.0
    return deg

def extract_low_energy_observables(
    state: CoupledRGState,
    *,
    v_ew_gev: float = 174.104,
    M_L_gev: np.ndarray | None = None,
    ordering: Literal["NO", "IO"] = "NO",
) -> dict[str, Any]:
    """
    Compute physical fermion masses, CKM, PMNS, Majorana phases, Jarlskog & m_bb
    at state.mu_gev in the 2-component Weyl L-R convention.

    Notes:
      - Uses exact Autonne-Takagi factorization on M_nu_ev (preserving Majorana phases).
      - ``ordering`` selects Normal Ordering ("NO": m1 <= m2 <= m3, dm3l = dm31 > 0)
        or Inverted Ordering ("IO": m3 <= m1 <= m2, dm3l = dm32 < 0).
      - When Type-II M_L was already initialized into W_nu(M_GUT) = -M_L / v_ew^2 and
        RG-evolved (as done by ``run_coupled_gut_to_ir_rg``), pass ``M_L_gev=None`` to
        avoid double-counting.
    """
    if ordering not in ("NO", "IO"):
        raise ValueError(f"ordering must be 'NO' or 'IO', got {ordering!r}.")

    def _svd_asc(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        U, s, _ = np.linalg.svd(M)
        return U[:, ::-1], s[::-1]

    def _mix_invs(U_mix: np.ndarray) -> dict[str, float]:
        aU = np.abs(U_mix)
        s13 = float(np.clip(aU[0, 2], 0.0, 1.0 - 1e-12))
        c13_sq = max(1.0 - s13 * s13, 1e-12)
        c13 = math.sqrt(c13_sq)
        s12 = float(np.clip(aU[0, 1] / c13, 0.0, 1.0))
        s23 = float(np.clip(aU[1, 2] / c13, 0.0, 1.0))
        Q = U_mix[0, 1] * U_mix[1, 2] * np.conj(U_mix[0, 2]) * np.conj(U_mix[1, 1])
        J = float(np.imag(Q))
        cos_s = float(np.real(Q)) + ((aU[0, 1] ** 2) * (aU[1, 2] ** 2) * (aU[0, 2] ** 2)) / c13_sq
        delta_rad = math.atan2(J, cos_s)
        return {
            "s12": s12,
            "s23": s23,
            "s13": s13,
            "J": J,
            "delta_rad": delta_rad,
            "delta_deg": math.degrees(delta_rad),
        }

    M_u = v_ew_gev * state.Y_u
    M_d = v_ew_gev * state.Y_d
    M_e = v_ew_gev * state.Y_e
    require_majorana_matrix(state.W_nu, "W_nu")
    require_majorana_matrix(state.M_R, "M_R", size=state.n_active_rhn)
    W_eff = state.effective_weinberg_gev_inv()
    M_nu_gev = -(v_ew_gev ** 2) * W_eff
    if M_L_gev is not None:
        require_majorana_matrix(M_L_gev, "M_L_gev")
        M_nu_gev = M_L_gev + M_nu_gev
    M_nu_ev = 1e9 * 0.5 * (M_nu_gev + M_nu_gev.T)

    Uu, mu = _svd_asc(M_u)
    Ud, md = _svd_asc(M_d)
    Ue, me = _svd_asc(M_e)
    Unu_asc, mnu_asc = checked_takagi(M_nu_ev)

    if ordering == "NO":
        perm = [0, 1, 2]
    else:
        perm = [1, 2, 0]
    Unu = Unu_asc[:, perm]
    mnu = mnu_asc[perm]

    U_ckm = Uu.T @ Ud.conj()
    U_pmns = Ue.T @ Unu.conj()
    ckm = _mix_invs(U_ckm)
    pmns = _mix_invs(U_pmns)

    # PDG Majorana phases from first row of U_PMNS:
    #   alpha_21 = 2 arg(U_e2 U_e1^*),  alpha_31 = 2 (arg(U_e3 U_e1^*) + delta)
    phi_e1 = float(np.angle(U_pmns[0, 0])) if abs(U_pmns[0, 0]) > 1e-30 else 0.0
    phi_e2 = float(np.angle(U_pmns[0, 1])) if abs(U_pmns[0, 1]) > 1e-30 else 0.0
    phi_e3 = float(np.angle(U_pmns[0, 2])) if abs(U_pmns[0, 2]) > 1e-30 else 0.0
    alpha21_deg = _wrap_deg(2.0 * (phi_e2 - phi_e1))
    alpha31_deg = _wrap_deg(2.0 * (phi_e3 - phi_e1 + pmns["delta_rad"]))

    M_nu_flav = Ue.conj().T @ M_nu_ev @ Ue.conj()
    dm21_sq = float(mnu[1] ** 2 - mnu[0] ** 2)
    dm31_sq = float(mnu[2] ** 2 - mnu[0] ** 2)
    dm3l_sq = dm31_sq if ordering == "NO" else float(mnu[2] ** 2 - mnu[1] ** 2)
    m_lightest = float(mnu[0] if ordering == "NO" else mnu[2])

    return {
        "mu_gev": state.mu_gev,
        "ordering": ordering,
        "g1": state.g1,
        "g2": state.g2,
        "g3": state.g3,
        "lam": state.lam,
        "m_u_gev": mu.tolist(),
        "m_d_gev": md.tolist(),
        "m_e_gev": me.tolist(),
        "m_nu_ev": mnu.tolist(),
        "m_lightest_ev": m_lightest,
        "dm21_sq_ev2": dm21_sq,
        "dm31_sq_ev2": dm31_sq,
        "dm3l_sq_ev2": dm3l_sq,
        "ckm_s12": ckm["s12"],
        "ckm_s23": ckm["s23"],
        "ckm_s13": ckm["s13"],
        "ckm_J": ckm["J"],
        "ckm_delta_rad": ckm["delta_rad"],
        "ckm_delta_deg": ckm["delta_deg"],
        "pmns_sin2_12": pmns["s12"] ** 2,
        "pmns_sin2_23": pmns["s23"] ** 2,
        "pmns_sin2_13": pmns["s13"] ** 2,
        "pmns_J": pmns["J"],
        "pmns_delta_deg": pmns["delta_deg"],
        "majorana_alpha21_deg": alpha21_deg,
        "majorana_alpha31_deg": alpha31_deg,
        "m_betabeta_ev": float(np.abs(M_nu_flav[0, 0])),
    }

def run_coupled_gut_to_ir_rg(
    boundary: GUTYukawaBoundaryExport,
    *,
    mu_gut_gev: float = 2.0e16,
    mu_ir_gev: float = 91.1876,
    g_gut: tuple[float, float, float] = (0.58071, 0.52302, 0.52400),
    lam_gut: float = 0.0,
    loop_order: Literal[1, 2] = 2,
    points_per_segment: int = 60,
    decouple_rhns: bool = True,
    intermediate_chain: Literal["PS_422", "PS_422D", "LR_3221", "LR_3221D"] | None = None,
    ordering: Literal["NO", "IO"] = "NO",
) -> CoupledRGResult:
    """
    Evolve a Spin(10) GUTYukawaBoundaryExport down from mu_gut_gev to mu_ir_gev
    under coupled 1-loop or 2-loop SM + nuSM RGEs, sequentially integrating out
    heavy right-handed neutrinos at mu = M_{R3}, M_{R2}, M_{R1} into W_nu.

    Type-II seesaw M_L (for M_Delta >= M_GUT) is matched into the dimension-5
    Weinberg operator at M_GUT via ``W_nu(M_GUT) = -M_L / v_ew^2`` so that it
    evolves under the 1-loop SM EFT Weinberg RGE down to mu_ir_gev (all
    renormalizable couplings run at exact 2-loop order when ``loop_order=2``).
    """
    if intermediate_chain is not None:
        raise ValueError(
            "intermediate_chain must be run via "
            "intertwiner.spin10_unification_proton.run_two_stage_coupled_gut_to_ir_rg()."
        )

    if (not math.isfinite(boundary.v_ew_gev)) or boundary.v_ew_gev <= 0.0:
        raise ValueError(f"boundary.v_ew_gev must be finite and positive, got {boundary.v_ew_gev}.")
    if (not math.isfinite(mu_ir_gev)) or mu_ir_gev <= 0.0:
        raise ValueError(f"mu_ir_gev must be finite and positive, got {mu_ir_gev}.")
    if (not math.isfinite(mu_gut_gev)) or mu_gut_gev <= 0.0:
        raise ValueError(f"mu_gut_gev must be finite and positive, got {mu_gut_gev}.")
    if mu_ir_gev >= mu_gut_gev:
        raise ValueError(
            f"Expected 0 < mu_ir_gev < mu_gut_gev for UV->IR running, "
            f"got mu_ir_gev={mu_ir_gev} >= mu_gut_gev={mu_gut_gev}."
        )

    t_start = math.log(mu_gut_gev)
    t_end = math.log(mu_ir_gev)

    # The SM limit has Y_nu of shape (3, 0) and an empty Majorana sector.
    if boundary.Y_nu.ndim != 2 or boundary.Y_nu.shape[0] != 3 or boundary.Y_nu.shape[1] > 3:
        raise ValueError(f"Y_nu must have shape (3, n_R) with 0 <= n_R <= 3, got {boundary.Y_nu.shape}.")
    M_L_sym = symmetric_majorana_matrix(boundary.M_L_gev, "M_L_gev")
    W_nu_gut = -M_L_sym / (boundary.v_ew_gev ** 2)

    cur_state = CoupledRGState(
        scale_log_mu=t_start,
        g1=float(g_gut[0]),
        g2=float(g_gut[1]),
        g3=float(g_gut[2]),
        lam=float(lam_gut),
        Y_u=boundary.Y_u.astype(np.complex128).copy(),
        Y_d=boundary.Y_d.astype(np.complex128).copy(),
        Y_e=boundary.Y_e.astype(np.complex128).copy(),
        Y_nu=boundary.Y_nu.astype(np.complex128).copy(),
        M_R=symmetric_majorana_matrix(boundary.M_R_gev, "M_R_gev", size=boundary.Y_nu.shape[1]),
        W_nu=W_nu_gut,
    )

    all_states: list[CoupledRGState] = []
    thresholds: list[ThresholdDecouplingEvent] = []
    hit_landau = False

    def _decouple_above_scale(st: CoupledRGState) -> CoupledRGState:
        while decouple_rhns and st.n_active_rhn > 0:
            svals = np.linalg.svd(st.M_R, compute_uv=False)
            if float(svals[0]) >= st.mu_gev * (1.0 - 1e-12):
                st, ev = _decouple_heaviest_rhn(st)
                thresholds.append(ev)
            else:
                break
        return st

    # Decouple any RHNs already heavier than (or degenerate with) mu_gut_gev upfront
    cur_state = _decouple_above_scale(cur_state)

    while True:
        seg_states, hit_rhn, hit_landau = _integrate_segment_fp64(
            cur_state,
            t_end,
            n_points=points_per_segment,
            loop_order=loop_order,
            stop_at_heaviest_rhn=decouple_rhns,
        )
        if all_states and seg_states:
            all_states.extend(seg_states[1:])
        else:
            all_states.extend(seg_states)

        cur_state = seg_states[-1]
        if hit_landau or not hit_rhn:
            break

        # Decouple the triggered RHN AND any remaining degenerate RHNs at/above this scale
        cur_state, ev = _decouple_heaviest_rhn(cur_state)
        thresholds.append(ev)
        cur_state = _decouple_above_scale(cur_state)
        if cur_state.scale_log_mu <= t_end + 1e-12:
            if all_states and abs(all_states[-1].scale_log_mu - cur_state.scale_log_mu) <= 1e-12:
                all_states[-1] = cur_state
            else:
                all_states.append(cur_state)
            break

    t_grid = np.array([s.scale_log_mu for s in all_states], dtype=np.float64)
    final_obs = extract_low_energy_observables(
        cur_state, v_ew_gev=boundary.v_ew_gev, M_L_gev=None, ordering=ordering
    )
    return CoupledRGResult(
        loop_order=loop_order,
        t_grid=t_grid,
        states=tuple(all_states),
        thresholds=tuple(thresholds),
        final_state=cur_state,
        final_observables=final_obs,
        hit_landau_pole=hit_landau,
    )
