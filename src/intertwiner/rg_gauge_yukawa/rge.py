from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np

from intertwiner._shared import attach_ivp_event_attrs

from .models import INV_16PI2, INV_16PI2_SQ, CoupledRGState, ThresholdDecouplingEvent
from .takagi_contract import checked_takagi

# =============================================================================
# 3. Exact 1-Loop & 2-Loop Machacek-Vaughn SM + nuSM Beta Functions
# =============================================================================

def compute_coupled_betas(
    state: CoupledRGState,
    *,
    loop_order: Literal[1, 2] = 2,
) -> tuple[float, float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate exact coupled derivatives (dg1/dt, dg2/dt, dg3/dt, dlam/dt,
    dY_u/dt, dY_d/dt, dY_e/dt, dY_nu/dt, dM_R/dt, dW_nu/dt) for t = ln(mu)
    in the 2-component Weyl L-R convention.

    Note: Under ``loop_order=2``, all renormalizable couplings (g1, g2, g3, lam,
    Y_u, Y_d, Y_e, Y_nu, M_R) run at exact 2-loop Machacek-Vaughn order, while
    the dimension-5 Weinberg operator W_nu runs at 1-loop SM EFT order.
    """
    g1, g2, g3, lam = state.g1, state.g2, state.g3, state.lam
    g1_2, g2_2, g3_2 = g1 * g1, g2 * g2, g3 * g3
    g1_4, g2_4, g3_4 = g1_2 * g1_2, g2_2 * g2_2, g3_2 * g3_2

    Yu, Yd, Ye, Ynu = state.Y_u, state.Y_d, state.Y_e, state.Y_nu
    MR, Wnu = state.M_R, state.W_nu
    n_R = state.n_active_rhn

    # Left-handed Hermitian combinations H_f = Y_f Y_f^dag (3x3)
    Hu = Yu @ Yu.conj().T
    Hd = Yd @ Yd.conj().T
    He = Ye @ Ye.conj().T
    Hnu = (Ynu @ Ynu.conj().T) if n_R > 0 else np.zeros((3, 3), dtype=np.complex128)
    Rnu = (Ynu.conj().T @ Ynu) if n_R > 0 else np.zeros((0, 0), dtype=np.complex128)

    I3 = np.eye(3, dtype=np.complex128)

    tr_Hu = float(np.real(np.trace(Hu)))
    tr_Hd = float(np.real(np.trace(Hd)))
    tr_He = float(np.real(np.trace(He)))
    tr_Hnu = float(np.real(np.trace(Hnu)))
    T = 3.0 * tr_Hu + 3.0 * tr_Hd + tr_He + tr_Hnu

    # -------------------------------------------------------------------------
    # A. 1-Loop Beta Functions (multiplied by 1/(16 pi^2) at end)
    # -------------------------------------------------------------------------
    b1_1 = (41.0 / 10.0) * (g1 ** 3)
    b2_1 = (-19.0 / 6.0) * (g2 ** 3)
    b3_1 = -7.0 * (g3 ** 3)

    Hu2, Hd2, He2, Hnu2 = Hu @ Hu, Hd @ Hd, He @ He, Hnu @ Hnu
    tr_H2_all = float(np.real(np.trace(3.0 * Hu2 + 3.0 * Hd2 + He2 + Hnu2)))

    blam_1 = (
        24.0 * (lam ** 2)
        - 3.0 * lam * (0.6 * g1_2 + 3.0 * g2_2)
        + 0.375 * (0.36 * g1_4 + 1.2 * g1_2 * g2_2 + 3.0 * g2_4)
        + 4.0 * lam * T
        - 2.0 * tr_H2_all
    )

    bYu_1 = (1.5 * Hu - 1.5 * Hd + (T - (17.0 / 20.0) * g1_2 - 2.25 * g2_2 - 8.0 * g3_2) * I3) @ Yu
    bYd_1 = (1.5 * Hd - 1.5 * Hu + (T - 0.25 * g1_2 - 2.25 * g2_2 - 8.0 * g3_2) * I3) @ Yd
    bYe_1 = (1.5 * He - 1.5 * Hnu + (T - 2.25 * g1_2 - 2.25 * g2_2) * I3) @ Ye
    bYnu_1 = (
        (1.5 * Hnu - 1.5 * He + (T - (9.0 / 20.0) * g1_2 - 2.25 * g2_2) * I3) @ Ynu
        if n_R > 0
        else np.zeros_like(Ynu)
    )

    # 1-loop heavy RHN Majorana mass & dim-5 Weinberg operator W_nu
    # U(3)_L covariance in Weyl L-R convention (W_nu -> U_L^T W_nu U_L, H_f -> U_L^T H_f U_L^*):
    #   H_f W_nu + W_nu H_f^T -> U_L^T (H_f W_nu + W_nu H_f^T) U_L
    bMR_1 = (Rnu.T @ MR + MR @ Rnu) if n_R > 0 else np.zeros_like(MR)
    bWnu_1 = (
        (-3.0 * g2_2 + 4.0 * lam + 2.0 * T) * Wnu
        - 1.5 * (He @ Wnu + Wnu @ He.T)
        + 0.5 * (Hnu @ Wnu + Wnu @ Hnu.T)
    )

    if loop_order == 1:
        return (
            INV_16PI2 * b1_1,
            INV_16PI2 * b2_1,
            INV_16PI2 * b3_1,
            INV_16PI2 * blam_1,
            INV_16PI2 * bYu_1,
            INV_16PI2 * bYd_1,
            INV_16PI2 * bYe_1,
            INV_16PI2 * bYnu_1,
            INV_16PI2 * bMR_1,
            INV_16PI2 * bWnu_1,
        )

    # -------------------------------------------------------------------------
    # B. 2-Loop Machacek-Vaughn Beta Functions (exact SM + nuSM)
    # -------------------------------------------------------------------------
    # 1. Gauge 2-loop (gauge + Yukawa trace)
    b1_2 = (g1 ** 3) * (
        (199.0 / 50.0) * g1_2 + (27.0 / 10.0) * g2_2 + (44.0 / 5.0) * g3_2
        - (17.0 / 10.0) * tr_Hu - 0.5 * tr_Hd - 1.5 * tr_He - (3.0 / 10.0) * tr_Hnu
    )
    b2_2 = (g2 ** 3) * (
        (9.0 / 10.0) * g1_2 + (35.0 / 6.0) * g2_2 + 12.0 * g3_2
        - 1.5 * tr_Hu - 1.5 * tr_Hd - 0.5 * tr_He - 0.5 * tr_Hnu
    )
    b3_2 = (g3 ** 3) * (
        (11.0 / 10.0) * g1_2 + 4.5 * g2_2 - 26.0 * g3_2
        - 2.0 * tr_Hu - 2.0 * tr_Hd
    )

    # 2. Shared 2-loop Yukawa trace invariants
    tr_HuHd = float(np.real(np.trace(Hu @ Hd)))
    tr_HeHnu = float(np.real(np.trace(He @ Hnu)))
    chi4_H = 2.25 * tr_H2_all - 0.5 * (3.0 * tr_HuHd + tr_HeHnu)

    # Y4_g = Tr[(17/20 g1^2 + 9/4 g2^2 + 8 g3^2) Hu + ...]; enters Yukawa as +(5/2)*Y4_g
    Y4_g = (
        ((17.0 / 20.0) * g1_2 + 2.25 * g2_2 + 8.0 * g3_2) * tr_Hu
        + (0.25 * g1_2 + 2.25 * g2_2 + 8.0 * g3_2) * tr_Hd
        + (0.75 * g1_2 + 0.75 * g2_2) * tr_He
        + ((3.0 / 20.0) * g1_2 + 0.75 * g2_2) * tr_Hnu
    )
    scalar_common = 6.0 * (lam ** 2) - chi4_H + 2.5 * Y4_g

    # 3. Exact 2-loop Yukawa matrices (Machacek-Vaughn 1984 Eq. 4.3 / Luo-Xiao 2003 Eq. 7,
    #    Hermitian-conjugated into row=L, col=R Weyl convention)
    HuHd, HdHu = Hu @ Hd, Hd @ Hu
    HeHnu, HnuHe = He @ Hnu, Hnu @ He

    bYu_2 = (
        1.5 * Hu2 - 0.25 * HuHd - HdHu + 2.75 * Hd2
        + T * (-2.25 * Hu + 1.25 * Hd)
        - 12.0 * lam * Hu
        + ((223.0 / 80.0) * g1_2 + (135.0 / 16.0) * g2_2 + 16.0 * g3_2) * Hu
        - ((43.0 / 80.0) * g1_2 - (9.0 / 16.0) * g2_2 + 16.0 * g3_2) * Hd
        + (
            scalar_common
            + (1187.0 / 600.0) * g1_4 - (23.0 / 4.0) * g2_4 - 108.0 * g3_4
            - (9.0 / 20.0) * g1_2 * g2_2 + (19.0 / 15.0) * g1_2 * g3_2 + 9.0 * g2_2 * g3_2
        ) * I3
    ) @ Yu

    bYd_2 = (
        1.5 * Hd2 - 0.25 * HdHu - HuHd + 2.75 * Hu2
        + T * (-2.25 * Hd + 1.25 * Hu)
        - 12.0 * lam * Hd
        + ((187.0 / 80.0) * g1_2 + (135.0 / 16.0) * g2_2 + 16.0 * g3_2) * Hd
        - ((79.0 / 80.0) * g1_2 - (9.0 / 16.0) * g2_2 + 16.0 * g3_2) * Hu
        + (
            scalar_common
            - (127.0 / 600.0) * g1_4 - (23.0 / 4.0) * g2_4 - 108.0 * g3_4
            - (27.0 / 20.0) * g1_2 * g2_2 + (31.0 / 15.0) * g1_2 * g3_2 + 9.0 * g2_2 * g3_2
        ) * I3
    ) @ Yd

    bYe_2 = (
        1.5 * He2 - 0.25 * HeHnu - HnuHe + 2.75 * Hnu2
        + T * (-2.25 * He + 1.25 * Hnu)
        - 12.0 * lam * He
        + ((387.0 / 80.0) * g1_2 + (135.0 / 16.0) * g2_2) * He
        - ((27.0 / 16.0) * g1_2 - (9.0 / 16.0) * g2_2) * Hnu
        + (
            scalar_common
            + (1371.0 / 200.0) * g1_4 - (23.0 / 4.0) * g2_4 + (27.0 / 20.0) * g1_2 * g2_2
        ) * I3
    ) @ Ye

    bYnu_2 = (
        (
            1.5 * Hnu2 - 0.25 * HnuHe - HeHnu + 2.75 * He2
            + T * (-2.25 * Hnu + 1.25 * He)
            - 12.0 * lam * Hnu
            + ((279.0 / 80.0) * g1_2 + (135.0 / 16.0) * g2_2) * Hnu
            - ((243.0 / 80.0) * g1_2 - (9.0 / 16.0) * g2_2) * He
            + (
                scalar_common
                + (21.0 / 40.0) * g1_4 - (23.0 / 4.0) * g2_4 - (27.0 / 20.0) * g1_2 * g2_2
            ) * I3
        ) @ Ynu
        if n_R > 0
        else np.zeros_like(Ynu)
    )

    # 4. Exact 2-loop Higgs quartic beta_lambda^(2) (Buttazzo et al. + nuSM)
    tr_H3_all = float(np.real(np.trace(3.0 * (Hu2 @ Hu) + 3.0 * (Hd2 @ Hd) + (He2 @ He) + (Hnu2 @ Hnu))))
    tr_H2_mix = float(
        np.real(np.trace(3.0 * (Hu2 @ Hd + Hu @ Hd2) + (He2 @ Hnu + He @ Hnu2)))
    )
    tr_Hu2 = float(np.real(np.trace(Hu2)))
    tr_Hd2 = float(np.real(np.trace(Hd2)))
    tr_He2 = float(np.real(np.trace(He2)))

    blam_2 = (
        -312.0 * (lam ** 3)
        + 36.0 * (lam ** 2) * (0.6 * g1_2 + 3.0 * g2_2)
        + lam * ((1887.0 / 200.0) * g1_4 + (117.0 / 20.0) * g1_2 * g2_2 - (73.0 / 8.0) * g2_4)
        - (3411.0 / 2000.0) * (g1 ** 6)
        - (1677.0 / 400.0) * g1_4 * g2_2
        - (289.0 / 80.0) * g1_2 * g2_4
        + (305.0 / 16.0) * (g2 ** 6)
        - 48.0 * (lam ** 2) * T
        - lam * (tr_H2_all + 14.0 * (3.0 * tr_HuHd + tr_HeHnu))
        + 10.0 * lam * Y4_g
        + 10.0 * tr_H3_all
        - 2.0 * tr_H2_mix
        - ((8.0 / 5.0) * g1_2 + 32.0 * g3_2) * tr_Hu2
        - ((-4.0 / 5.0) * g1_2 + 32.0 * g3_2) * tr_Hd2
        - (12.0 / 5.0) * g1_2 * tr_He2
        + (-(171.0 / 100.0) * g1_4 + (63.0 / 10.0) * g1_2 * g2_2 - 2.25 * g2_4) * tr_Hu
        + ((9.0 / 20.0) * g1_4 + (27.0 / 10.0) * g1_2 * g2_2 - 2.25 * g2_4) * tr_Hd
        + (-2.25 * g1_4 + (33.0 / 10.0) * g1_2 * g2_2 - 0.75 * g2_4) * tr_He
        + (-(9.0 / 100.0) * g1_4 - (3.0 / 10.0) * g1_2 * g2_2 - 0.75 * g2_4) * tr_Hnu
    )

    # 5. Exact 2-loop heavy RHN Majorana mass (Machacek-Vaughn 1984 /
    #    Luo-Wang-Xiao 2003 / Ibarra-Strobl-Toma PRD 102, 055011, 2020):
    #    gamma_2(nu^c) = -(1/4) R_nu^2 - (1/4) Y_nu^dag H_e Y_nu
    #                    + (-(3/2) T + (51/40) g1^2 + (51/8) g2^2) R_nu
    #    plus 1PI crossed-Higgs box term +4 R_nu^T M_R R_nu
    if n_R > 0:
        gam2_nuR = (
            -0.25 * (Rnu @ Rnu)
            - 0.25 * (Ynu.conj().T @ He @ Ynu)
            + (-1.5 * T + (51.0 / 40.0) * g1_2 + (51.0 / 8.0) * g2_2) * Rnu
        )
        bMR_2 = gam2_nuR.T @ MR + MR @ gam2_nuR + 4.0 * (Rnu.T @ MR @ Rnu)
    else:
        bMR_2 = np.zeros_like(MR)

    return (
        INV_16PI2 * b1_1 + INV_16PI2_SQ * b1_2,
        INV_16PI2 * b2_1 + INV_16PI2_SQ * b2_2,
        INV_16PI2 * b3_1 + INV_16PI2_SQ * b3_2,
        INV_16PI2 * blam_1 + INV_16PI2_SQ * blam_2,
        INV_16PI2 * bYu_1 + INV_16PI2_SQ * bYu_2,
        INV_16PI2 * bYd_1 + INV_16PI2_SQ * bYd_2,
        INV_16PI2 * bYe_1 + INV_16PI2_SQ * bYe_2,
        INV_16PI2 * bYnu_1 + INV_16PI2_SQ * bYnu_2,
        INV_16PI2 * bMR_1 + INV_16PI2_SQ * bMR_2,
        INV_16PI2 * bWnu_1,  # Weinberg operator runs at exact 1-loop SM EFT order
    )

# =============================================================================
# 4. State Vector Packing, Sequential M_R Decoupling & FP64 Integrator
# =============================================================================

def _cmat_to_f64_1d(arr: np.ndarray) -> np.ndarray:
    """Safely view a complex matrix as a contiguous 1D float64 array."""
    if arr.size == 0:
        return np.zeros((0,), dtype=np.float64)
    return np.ascontiguousarray(arr, dtype=np.complex128).view(np.float64).ravel()

def _pack_state(st: CoupledRGState) -> np.ndarray:
    """Pack CoupledRGState into a contiguous FP64 1D real vector for ODE integration."""
    parts = [
        np.array([st.g1, st.g2, st.g3, st.lam], dtype=np.float64),
        _cmat_to_f64_1d(st.Y_u),
        _cmat_to_f64_1d(st.Y_d),
        _cmat_to_f64_1d(st.Y_e),
        _cmat_to_f64_1d(st.Y_nu),
        _cmat_to_f64_1d(st.M_R),
        _cmat_to_f64_1d(st.W_nu),
    ]
    return np.concatenate(parts)

def _unpack_state(vec: np.ndarray, t: float, n_R: int) -> CoupledRGState:
    pos = 0
    g1, g2, g3, lam = float(vec[0]), float(vec[1]), float(vec[2]), float(vec[3])
    pos += 4

    def _take_cmat(r: int, c: int) -> np.ndarray:
        nonlocal pos
        count = 2 * r * c
        if count == 0:
            return np.zeros((r, c), dtype=np.complex128)
        arr = np.ascontiguousarray(vec[pos : pos + count], dtype=np.float64).view(np.complex128).reshape(r, c)
        pos += count
        return arr

    Yu = _take_cmat(3, 3)
    Yd = _take_cmat(3, 3)
    Ye = _take_cmat(3, 3)
    Ynu = _take_cmat(3, n_R)
    MR = _take_cmat(n_R, n_R)
    Wnu = _take_cmat(3, 3)
    if n_R > 0:
        MR = 0.5 * (MR + MR.T)
    Wnu = 0.5 * (Wnu + Wnu.T)
    return CoupledRGState(t, g1, g2, g3, lam, Yu, Yd, Ye, Ynu, MR, Wnu)

def _decouple_heaviest_rhn(
    state: CoupledRGState,
) -> tuple[CoupledRGState, ThresholdDecouplingEvent]:
    """
    Exact tree-level EFT matching at mu = M_{Rk} (heaviest active RHN):
      1. Takagi-diagonalize M_R = U_tak diag(M_1..M_k) U_tak^T.
      2. Rotate Y_nu -> Y_tilde = Y_nu @ U_tak^* (leaves H_nu invariant).
      3. Integrate out column k-1: W_nu <- W_nu + y_k y_k^T / M_k.
      4. Drop decoupled RHN from Y_nu and M_R and verify W_eff continuity.
    """
    n_R = state.n_active_rhn
    if n_R == 0:
        raise ValueError("No active RHNs left to decouple.")

    U_tak, m_vals = checked_takagi(state.M_R)
    W_before = state.effective_weinberg_gev_inv()
    Y_tilde = state.Y_nu @ U_tak.conj()

    m_heavy = float(m_vals[-1])
    if m_heavy <= 0.0:
        raise ValueError(
            f"Cannot decouple massless/zero heavy neutrino state (m_heavy={m_heavy})."
        )
    y_heavy = Y_tilde[:, -1]
    W_after_local = state.W_nu + np.outer(y_heavy, y_heavy) / m_heavy
    W_after_local = 0.5 * (W_after_local + W_after_local.T)

    Y_rem = Y_tilde[:, :-1].copy()
    M_rem = np.diag(m_vals[:-1].astype(np.complex128)) if n_R > 1 else np.zeros((0, 0), dtype=np.complex128)

    next_state = CoupledRGState(
        scale_log_mu=state.scale_log_mu,
        g1=state.g1,
        g2=state.g2,
        g3=state.g3,
        lam=state.lam,
        Y_u=state.Y_u.copy(),
        Y_d=state.Y_d.copy(),
        Y_e=state.Y_e.copy(),
        Y_nu=Y_rem,
        M_R=M_rem,
        W_nu=W_after_local,
    )
    W_after = next_state.effective_weinberg_gev_inv()
    cont_err = float(np.max(np.abs(W_after - W_before)) / max(1e-30, float(np.max(np.abs(W_before)))))

    ev = ThresholdDecouplingEvent(
        rhn_index_decoupled=n_R,
        threshold_mu_gev=m_heavy,
        remaining_rhn_count=n_R - 1,
        matching_continuity_err=cont_err,
    )
    return next_state, ev

def _integrate_segment_fp64(
    start_state: CoupledRGState,
    t_end: float,
    *,
    n_points: int,
    loop_order: Literal[1, 2],
    stop_at_heaviest_rhn: bool = True,
    blowup_cap: float = 12.0,
) -> tuple[list[CoupledRGState], bool, bool]:
    """
    Integrate one EFT segment with fixed n_R from start_state.scale_log_mu -> t_end.
    Returns (states_list, triggered_rhn_threshold, hit_landau_pole).
    Uses SciPy DOP853 with exact event root-finding if available, else fixed-step
    FP64 RK4 with linear threshold interpolation.

    Raises ValueError on a non-finite initial state: NaN/Inf input is a producer bug,
    a distinct failure mode from a genuine Landau pole (which returns hit_landau_pole=True).
    """
    n_R = start_state.n_active_rhn
    t0 = start_state.scale_log_mu
    if not (math.isfinite(t0) and math.isfinite(t_end)):
        raise ValueError(f"RG segment log scales must be finite, got start={t0}, end={t_end}.")
    y0 = _pack_state(start_state)
    if not np.all(np.isfinite(y0)):
        raise ValueError(
            f"Non-finite initial RG state at ln(mu/GeV) = {t0} (NaN/Inf coupling input)."
        )

    def _rhs(t: float, y: np.ndarray) -> np.ndarray:
        st = _unpack_state(y, t, n_R)
        dg1, dg2, dg3, dlam, dYu, dYd, dYe, dYnu, dMR, dWnu = compute_coupled_betas(
            st, loop_order=loop_order
        )
        return np.concatenate([
            np.array([dg1, dg2, dg3, dlam], dtype=np.float64),
            _cmat_to_f64_1d(dYu),
            _cmat_to_f64_1d(dYd),
            _cmat_to_f64_1d(dYe),
            _cmat_to_f64_1d(dYnu),
            _cmat_to_f64_1d(dMR),
            _cmat_to_f64_1d(dWnu),
        ])

    def _max_coupling(st: CoupledRGState) -> float:
        vals = [
            abs(st.g1), abs(st.g2), abs(st.g3), abs(st.lam),
            float(np.max(np.abs(st.Y_u))),
            float(np.max(np.abs(st.Y_d))),
            float(np.max(np.abs(st.Y_e))),
        ]
        if st.n_active_rhn > 0:
            vals.append(float(np.max(np.abs(st.Y_nu))))
        return max(vals)

    def _heaviest_rhn_log_gap(t: float, y: np.ndarray) -> float:
        st = _unpack_state(y, t, n_R)
        svals = np.linalg.svd(st.M_R, compute_uv=False)
        return t - math.log(max(float(svals[0]), 1e-30))

    if _max_coupling(start_state) >= blowup_cap:
        return [start_state], False, True

    t_eval = np.linspace(t0, t_end, max(2, n_points), dtype=np.float64)
    try:
        from scipy.integrate import solve_ivp

        events: list[Any] = []

        def landau_ev(t: float, y: np.ndarray) -> float:
            if not np.all(np.isfinite(y)):
                return -1.0
            return blowup_cap - _max_coupling(_unpack_state(y, t, n_R))

        attach_ivp_event_attrs(landau_ev, terminal=True, direction=-1)
        events.append(landau_ev)

        if stop_at_heaviest_rhn and n_R > 0 and t_end < t0:
            def rhn_ev(t: float, y: np.ndarray) -> float:
                return _heaviest_rhn_log_gap(t, y)

            attach_ivp_event_attrs(rhn_ev, terminal=True, direction=-1)
            events.append(rhn_ev)

        sol = solve_ivp(
            _rhs,
            (t0, t_end),
            y0,
            method="DOP853",
            t_eval=t_eval,
            rtol=1e-10,
            atol=1e-12,
            events=events,
        )

        hit_landau = len(sol.t_events[0]) > 0
        hit_rhn = (len(events) > 1) and (len(sol.t_events[1]) > 0)
        if (not sol.success) and (not hit_landau) and (not hit_rhn):
            raise RuntimeError(f"Coupled RG segment integration failed: {sol.message}")

        states = [_unpack_state(sol.y[:, col], float(sol.t[col]), n_R) for col in range(len(sol.t))]
        if not states:
            states = [start_state]

        if hit_rhn:
            t_th = float(sol.t_events[1][0])
            y_th = sol.y_events[1][0]
            if abs(states[-1].scale_log_mu - t_th) > 1e-12:
                states.append(_unpack_state(y_th, t_th, n_R))
        return states, hit_rhn, hit_landau

    except ImportError:
        # Pure-NumPy FP64 RK4 fallback with linear threshold interpolation
        y = y0.copy()
        states = [start_state]
        substeps = 12
        for idx in range(len(t_eval) - 1):
            ta, tb = float(t_eval[idx]), float(t_eval[idx + 1])
            h = (tb - ta) / substeps
            t_cur = ta
            for _ in range(substeps):
                k1 = _rhs(t_cur, y)
                k2 = _rhs(t_cur + 0.5 * h, y + 0.5 * h * k1)
                k3 = _rhs(t_cur + 0.5 * h, y + 0.5 * h * k2)
                k4 = _rhs(t_cur + h, y + h * k3)
                y_next = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                t_next = t_cur + h

                st_next = _unpack_state(y_next, t_next, n_R)
                if not np.all(np.isfinite(y_next)) or _max_coupling(st_next) > blowup_cap:
                    return states, False, True

                if stop_at_heaviest_rhn and n_R > 0 and t_end < t0:
                    g_prev = _heaviest_rhn_log_gap(t_cur, y)
                    g_next = _heaviest_rhn_log_gap(t_next, y_next)
                    if g_prev >= 0.0 and g_next <= 0.0:
                        frac = g_prev / max(g_prev - g_next, 1e-30)
                        t_th = t_cur + frac * h
                        y_th = y + frac * (y_next - y)
                        states.append(_unpack_state(y_th, t_th, n_R))
                        return states, True, False

                y, t_cur = y_next, t_next
            states.append(_unpack_state(y, tb, n_R))
        return states, False, False
