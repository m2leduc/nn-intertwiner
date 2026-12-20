"""Exact 1-loop Stage-1 (M_GUT -> M_I) bidoublet + Majorana Yukawa RGEs and 2-loop gauge Yukawa feedback."""
from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner._shared import attach_ivp_event_attrs
from intertwiner.rg_gauge_yukawa import INV_16PI2, CoupledRGState
from intertwiner.rg_gauge_yukawa.takagi_contract import symmetric_majorana_matrix

from .models import IntermediateChain, _safe_alpha_inv
from .unification import _match_intermediate_to_sm

logger = logging.getLogger(__name__)

PERTURBATIVE_FR_MAX: float = math.sqrt(4.0 * math.pi)
INV_32PI3: float = 1.0 / (32.0 * (math.pi ** 3))
SQRT24: float = math.sqrt(24.0)
SQRT2: float = math.sqrt(2.0)

Stage1BetaTuple = tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]


@dataclass(frozen=True)
class Stage1IntermediateState:
    """
    Intermediate-scale (M_I <= mu <= M_GUT) gauge, bidoublet Yukawa, and Majorana
    Yukawa state under G_int in the 2-component Weyl L-R convention:
      - LR_3221 / LR_3221D: Y_1=Y_q1, Y_2=Y_q2, Y_3=Y_l1, Y_4=Y_l2, f_R(Delta_R), f_L(Delta_L).
      - PS_422 / PS_422D: Y_1, Y_2 on Phi(1,2,2), Y_3=Z_1, Y_4=Z_2 on Sigma(15,2,2), f_R, f_L.
      - W_nu_ii tracks Type-II Weinberg operator / M_L evolution between M_GUT and M_I.
    """

    chain: IntermediateChain
    scale_log_mu: float
    alpha_inv_int: np.ndarray
    Y_1: np.ndarray
    Y_2: np.ndarray
    Y_3: np.ndarray
    Y_4: np.ndarray
    f_R: np.ndarray
    f_L: np.ndarray
    W_nu_ii: np.ndarray
    v_R_gev: float
    complex_bidoublet: bool
    include_sigma_15_2_2: bool
    gut_projection_residual: float = 0.0


def compute_lr_stage1_betas(
    g_sq: np.ndarray,
    Y_q1: np.ndarray,
    Y_q2: np.ndarray,
    Y_l1: np.ndarray,
    Y_l2: np.ndarray,
    f_R: np.ndarray,
    f_L: np.ndarray,
    W_nu_ii: np.ndarray,
    *,
    has_delta_l: bool,
) -> Stage1BetaTuple:
    """
    Exact Machacek-Vaughn 1-loop LR_3221 / LR_3221D bidoublet + Majorana Yukawa
    beta functions and 2-loop gauge Yukawa trace vector Y4(SU3, SU2_L, SU2_R, U1_BL).
    Real bidoublets (Phi = tilde(Phi)) are represented by Y_q1 = Y_q2 = Y_q / sqrt(2).
    """
    g3_2, g2L_2, g2R_2, gBL_2 = float(g_sq[0]), float(g_sq[1]), float(g_sq[2]), float(g_sq[3])
    Hq1, Hq2 = Y_q1 @ Y_q1.conj().T, Y_q2 @ Y_q2.conj().T
    Rq1, Rq2 = Y_q1.conj().T @ Y_q1, Y_q2.conj().T @ Y_q2
    Hl1, Hl2 = Y_l1 @ Y_l1.conj().T, Y_l2 @ Y_l2.conj().T
    Rl1, Rl2 = Y_l1.conj().T @ Y_l1, Y_l2.conj().T @ Y_l2
    Hl, Rl = Hl1 + Hl2, Rl1 + Rl2

    tr_q = float(np.real(np.trace(Hq1 + Hq2)))
    tr_l = float(np.real(np.trace(Hl)))
    T11 = 3.0 * tr_q + tr_l
    T12 = complex(np.trace(3.0 * (Y_q1 @ Y_q2.conj().T) + (Y_l1 @ Y_l2.conj().T)))
    T21 = T12.conjugate()

    fR_d_fR, fR_fR_d = f_R.conj().T @ f_R, f_R @ f_R.conj().T
    tr_fR = float(np.real(np.trace(fR_fR_d)))
    fL_fL_d = (f_L @ f_L.conj().T) if has_delta_l else np.zeros((3, 3), dtype=np.complex128)
    tr_fL = float(np.real(np.trace(fL_fL_d))) if has_delta_l else 0.0

    g_q = -8.0 * g3_2 - 2.25 * g2L_2 - 2.25 * g2R_2 - 0.25 * gBL_2
    g_l = -2.25 * g2L_2 - 2.25 * g2R_2 - 2.25 * gBL_2
    g_fR = -4.5 * g2R_2 - 2.25 * gBL_2
    g_fL = -4.5 * g2L_2 - 2.25 * gBL_2

    dYq1 = INV_16PI2 * (
        2.0 * (Hq1 @ Y_q1) - (Hq2 @ Y_q1) - (Y_q1 @ Rq2) + (T11 + g_q) * Y_q1 + 2.0 * T12 * Y_q2
    )
    dYq2 = INV_16PI2 * (
        2.0 * (Hq2 @ Y_q2) - (Hq1 @ Y_q2) - (Y_q2 @ Rq1) + (T11 + g_q) * Y_q2 + 2.0 * T21 * Y_q1
    )
    f_l_c1 = 0.75 * (Y_l1 @ fR_d_fR) + (0.75 * (fL_fL_d @ Y_l1) if has_delta_l else 0.0)
    f_l_c2 = 0.75 * (Y_l2 @ fR_d_fR) + (0.75 * (fL_fL_d @ Y_l2) if has_delta_l else 0.0)
    dYl1 = INV_16PI2 * (
        2.0 * (Hl1 @ Y_l1) - (Hl2 @ Y_l1) - (Y_l1 @ Rl2) + f_l_c1 + (T11 + g_l) * Y_l1 + 2.0 * T12 * Y_l2
    )
    dYl2 = INV_16PI2 * (
        2.0 * (Hl2 @ Y_l2) - (Hl1 @ Y_l2) - (Y_l2 @ Rl1) + f_l_c2 + (T11 + g_l) * Y_l2 + 2.0 * T21 * Y_l1
    )
    dfR = INV_16PI2 * ((Rl.T @ f_R + f_R @ Rl) + 1.5 * (fR_fR_d @ f_R) + (0.5 * tr_fR + g_fR) * f_R)
    if has_delta_l:
        dfL = INV_16PI2 * ((Hl @ f_L + f_L @ Hl.T) + 1.5 * (fL_fL_d @ f_L) + (0.5 * tr_fL + g_fL) * f_L)
        dWnu = INV_16PI2 * (
            (Hl @ W_nu_ii + W_nu_ii @ Hl.T)
            + 0.75 * (fL_fL_d @ W_nu_ii + W_nu_ii @ fL_fL_d.T)
            + (0.5 * tr_fL + g_fL) * W_nu_ii
        )
    else:
        dfL = np.zeros_like(f_L)
        dWnu = INV_16PI2 * ((-3.0 * g2L_2 + 2.0 * T11) * W_nu_ii + 0.5 * (Hl @ W_nu_ii + W_nu_ii @ Hl.T))

    Y4 = np.array(
        [
            4.0 * tr_q,
            3.0 * tr_q + tr_l + 0.75 * tr_fL,
            3.0 * tr_q + tr_l + 0.75 * tr_fR,
            tr_q + 3.0 * tr_l + 1.125 * (tr_fR + tr_fL),
        ],
        dtype=np.float64,
    )
    return dYq1, dYq2, dYl1, dYl2, dfR, dfL, dWnu, Y4


def compute_ps_stage1_betas(
    g_sq: np.ndarray,
    Y_1: np.ndarray,
    Y_2: np.ndarray,
    Z_1: np.ndarray,
    Z_2: np.ndarray,
    f_R: np.ndarray,
    f_L: np.ndarray,
    W_nu_ii: np.ndarray,
    *,
    has_sigma_15: bool,
    has_delta_l: bool,
) -> Stage1BetaTuple:
    """
    Exact Machacek-Vaughn 1-loop PS_422 / PS_422D bidoublet + Sigma(15,2,2) + Majorana
    Yukawa beta functions and 2-loop gauge Yukawa trace vector Y4(SU4_C, SU2_L, SU2_R).
    With Tr(T^A T^B) = (1/2) delta^{AB} and T^{15} = diag(1,1,1,-3)/sqrt(24), Z_k = sqrt(24) Y_{15,k}.
    """
    g4_2, g2L_2, g2R_2 = float(g_sq[0]), float(g_sq[1]), float(g_sq[2])
    Hy1, Hy2 = Y_1 @ Y_1.conj().T, Y_2 @ Y_2.conj().T
    Ry1, Ry2 = Y_1.conj().T @ Y_1, Y_2.conj().T @ Y_2
    Hy, Ry = Hy1 + Hy2, Ry1 + Ry2
    TY11 = float(np.real(np.trace(Hy)))
    TY12 = complex(np.trace(Y_1 @ Y_2.conj().T))
    TY21 = TY12.conjugate()

    if has_sigma_15:
        Hz1, Hz2 = Z_1 @ Z_1.conj().T, Z_2 @ Z_2.conj().T
        Rz1, Rz2 = Z_1.conj().T @ Z_1, Z_2.conj().T @ Z_2
        Hz, Rz = Hz1 + Hz2, Rz1 + Rz2
        TZ11 = float(np.real(np.trace(Hz)))
        TZ12 = complex(np.trace(Z_1 @ Z_2.conj().T))
        TZ21 = TZ12.conjugate()
    else:
        Hz1 = Hz2 = Hz = Rz1 = Rz2 = Rz = np.zeros((3, 3), dtype=np.complex128)
        TZ11, TZ12, TZ21 = 0.0, 0.0j, 0.0j

    fR_d_fR, fR_fR_d = f_R.conj().T @ f_R, f_R @ f_R.conj().T
    tr_fR = float(np.real(np.trace(fR_fR_d)))
    fL_fL_d = (f_L @ f_L.conj().T) if has_delta_l else np.zeros((3, 3), dtype=np.complex128)
    tr_fL = float(np.real(np.trace(fL_fL_d))) if has_delta_l else 0.0

    g_psi = -11.25 * g4_2 - 2.25 * g2L_2 - 2.25 * g2R_2
    g_fR = -11.25 * g4_2 - 4.5 * g2R_2
    g_fL = -11.25 * g4_2 - 4.5 * g2L_2

    y1_sig = (
        1.875 * (Hz @ Y_1 + Y_1 @ Rz) - 3.75 * (Z_2 @ Y_2.conj().T @ Z_1 + Z_1 @ Y_2.conj().T @ Z_2)
        if has_sigma_15
        else 0.0
    )
    y2_sig = (
        1.875 * (Hz @ Y_2 + Y_2 @ Rz) - 3.75 * (Z_1 @ Y_1.conj().T @ Z_2 + Z_2 @ Y_1.conj().T @ Z_1)
        if has_sigma_15
        else 0.0
    )
    dY1 = INV_16PI2 * (
        2.0 * (Hy1 @ Y_1) - (Hy2 @ Y_1) - (Y_1 @ Ry2) + y1_sig + 1.875 * (Y_1 @ fR_d_fR)
        + (1.875 * (fL_fL_d @ Y_1) if has_delta_l else 0.0) + (4.0 * TY11 + g_psi) * Y_1 + 8.0 * TY12 * Y_2
    )
    dY2 = INV_16PI2 * (
        2.0 * (Hy2 @ Y_2) - (Hy1 @ Y_2) - (Y_2 @ Ry1) + y2_sig + 1.875 * (Y_2 @ fR_d_fR)
        + (1.875 * (fL_fL_d @ Y_2) if has_delta_l else 0.0) + (4.0 * TY11 + g_psi) * Y_2 + 8.0 * TY21 * Y_1
    )

    if has_sigma_15:
        dZ1 = INV_16PI2 * (
            3.75 * (Hz1 @ Z_1) + 2.125 * (Hz2 @ Z_1 + Z_1 @ Rz2) + (Hy @ Z_1 + Z_1 @ Ry)
            - 2.0 * (Y_2 @ Z_2.conj().T @ Y_1 + Y_1 @ Z_2.conj().T @ Y_2)
            + 1.875 * (Z_1 @ fR_d_fR) + (1.875 * (fL_fL_d @ Z_1) if has_delta_l else 0.0)
            + (0.5 * TZ11 + g_psi) * Z_1 + TZ12 * Z_2
        )
        dZ2 = INV_16PI2 * (
            3.75 * (Hz2 @ Z_2) + 2.125 * (Hz1 @ Z_2 + Z_2 @ Rz1) + (Hy @ Z_2 + Z_2 @ Ry)
            - 2.0 * (Y_1 @ Z_1.conj().T @ Y_2 + Y_2 @ Z_1.conj().T @ Y_1)
            + 1.875 * (Z_2 @ fR_d_fR) + (1.875 * (fL_fL_d @ Z_2) if has_delta_l else 0.0)
            + (0.5 * TZ11 + g_psi) * Z_2 + TZ21 * Z_1
        )
    else:
        dZ1, dZ2 = np.zeros_like(Z_1), np.zeros_like(Z_2)

    R_eff = Ry + (1.875 * Rz if has_sigma_15 else 0.0)
    H_eff = Hy + (1.875 * Hz if has_sigma_15 else 0.0)
    dfR = INV_16PI2 * ((R_eff.T @ f_R + f_R @ R_eff) + 3.75 * (fR_fR_d @ f_R) + (0.5 * tr_fR + g_fR) * f_R)
    if has_delta_l:
        dfL = INV_16PI2 * ((H_eff @ f_L + f_L @ H_eff.T) + 3.75 * (fL_fL_d @ f_L) + (0.5 * tr_fL + g_fL) * f_L)
        dWnu = INV_16PI2 * (
            (H_eff @ W_nu_ii + W_nu_ii @ H_eff.T)
            + 1.875 * (fL_fL_d @ W_nu_ii + W_nu_ii @ fL_fL_d.T)
            + (0.5 * tr_fL + g_fL) * W_nu_ii
        )
    else:
        dfL = np.zeros_like(f_L)
        dWnu = INV_16PI2 * (
            (-3.0 * g2L_2 + 8.0 * TY11 + (TZ11 if has_sigma_15 else 0.0)) * W_nu_ii
            + 0.5 * (H_eff @ W_nu_ii + W_nu_ii @ H_eff.T)
        )

    base_y4 = 4.0 * TY11 + 7.5 * TZ11
    Y4 = np.array([base_y4 + 3.75 * (tr_fR + tr_fL), base_y4 + 7.5 * tr_fL, base_y4 + 7.5 * tr_fR], dtype=np.float64)
    return dY1, dY2, dZ1, dZ2, dfR, dfL, dWnu, Y4


def match_gut_boundary_to_stage1(
    boundary: GUTYukawaBoundaryExport,
    chain: IntermediateChain,
    *,
    alpha_inv_int_gut: np.ndarray,
    t_gut: float,
    v_R_gev: float,
    complex_bidoublet: bool = True,
    include_sigma_15_2_2: bool = False,
) -> tuple[Stage1IntermediateState, float, bool]:
    """Match a GUT Yukawa boundary onto G_int fields at M_GUT; returns (state, ||f_R||_2, is_pert)."""
    if (not math.isfinite(v_R_gev)) or v_R_gev <= 0.0:
        raise ValueError(f"v_R_gev must be finite and positive, got {v_R_gev!r}.")

    Yu, Yd = boundary.Y_u.astype(np.complex128), boundary.Y_d.astype(np.complex128)
    Ye, Ynu = boundary.Y_e.astype(np.complex128), boundary.Y_nu.astype(np.complex128)
    M_R = symmetric_majorana_matrix(boundary.M_R_gev, "M_R_gev")
    M_L = symmetric_majorana_matrix(boundary.M_L_gev, "M_L_gev")
    W_nu_ii = -M_L / (boundary.v_ew_gev ** 2)

    f_R = M_R / v_R_gev
    f_R_svals = np.linalg.svd(f_R, compute_uv=False)
    f_R_norm = float(f_R_svals[0]) if f_R_svals.size > 0 else 0.0
    is_fR_pert = math.isfinite(f_R_norm) and (f_R_norm <= PERTURBATIVE_FR_MAX)
    f_L = f_R.copy() if chain in ("PS_422D", "LR_3221D") else np.zeros((3, 3), dtype=np.complex128)

    if chain in ("PS_422", "PS_422D"):
        Y1_raw, Y2_raw = 0.25 * (3.0 * Yu + Ynu), 0.25 * (3.0 * Yd + Ye)
        if complex_bidoublet:
            Y_1, Y_2 = Y1_raw, Y2_raw
        else:
            Y_avg = 0.5 * (Y1_raw + Y2_raw) / SQRT2
            Y_1, Y_2 = Y_avg.copy(), Y_avg.copy()
        if include_sigma_15_2_2:
            Y_3, Y_4 = SQRT24 * 0.25 * (Yu - Ynu), SQRT24 * 0.25 * (Yd - Ye)
        else:
            Y_3, Y_4 = np.zeros((3, 3), dtype=np.complex128), np.zeros((3, 3), dtype=np.complex128)
    elif complex_bidoublet:
        Y_1, Y_2, Y_3, Y_4 = Yu.copy(), Yd.copy(), Ynu.copy(), Ye.copy()
    else:
        Yq, Yl = 0.5 * (Yu + Yd) / SQRT2, 0.5 * (Ynu + Ye) / SQRT2
        Y_1, Y_2, Y_3, Y_4 = Yq.copy(), Yq.copy(), Yl.copy(), Yl.copy()

    scale_bi = 1.0 if complex_bidoublet else SQRT2
    if chain in ("PS_422", "PS_422D"):
        Y1_eff, Y2_eff = scale_bi * Y_1, scale_bi * Y_2
        if include_sigma_15_2_2:
            Yu_p, Ynu_p = Y1_eff + Y_3 / SQRT24, Y1_eff - 3.0 * Y_3 / SQRT24
            Yd_p, Ye_p = Y2_eff + Y_4 / SQRT24, Y2_eff - 3.0 * Y_4 / SQRT24
        else:
            Yu_p, Ynu_p, Yd_p, Ye_p = Y1_eff, Y1_eff, Y2_eff, Y2_eff
    else:
        Yu_p, Yd_p, Ynu_p, Ye_p = scale_bi * Y_1, scale_bi * Y_2, scale_bi * Y_3, scale_bi * Y_4

    diff_sq = float(
        np.sum(np.abs(Yu - Yu_p) ** 2)
        + np.sum(np.abs(Yd - Yd_p) ** 2)
        + np.sum(np.abs(Ye - Ye_p) ** 2)
        + np.sum(np.abs(Ynu - Ynu_p) ** 2)
    )
    ref_sq = float(
        np.sum(np.abs(Yu) ** 2)
        + np.sum(np.abs(Yd) ** 2)
        + np.sum(np.abs(Ye) ** 2)
        + np.sum(np.abs(Ynu) ** 2)
    )
    gut_proj_res = math.sqrt(diff_sq) / max(math.sqrt(ref_sq), 1e-30) if diff_sq > 0.0 else 0.0
    if gut_proj_res > 1e-12:
        logger.warning(
            "Stage-1 GUT->%s matching (complex_bidoublet=%s, include_sigma_15_2_2=%s) "
            "projected away tree-level Yukawa splitting with relative Frobenius residual %.3e.",
            chain,
            complex_bidoublet,
            include_sigma_15_2_2,
            gut_proj_res,
        )

    st1 = Stage1IntermediateState(
        chain=chain, scale_log_mu=t_gut, alpha_inv_int=alpha_inv_int_gut.astype(np.float64).copy(),
        Y_1=Y_1, Y_2=Y_2, Y_3=Y_3, Y_4=Y_4, f_R=f_R, f_L=f_L, W_nu_ii=W_nu_ii,
        v_R_gev=v_R_gev, complex_bidoublet=complex_bidoublet, include_sigma_15_2_2=include_sigma_15_2_2,
        gut_projection_residual=gut_proj_res,
    )
    return st1, f_R_norm, is_fR_pert


def match_stage1_to_sm_state(
    st1: Stage1IntermediateState,
    *,
    include_msbar_matching: bool,
    lam_sm: float,
    threshold_shifts_mi: Sequence[float] | None = None,
) -> CoupledRGState:
    """Project an intermediate G_int state onto SM + nuSM couplings (exact at mu = M_I)."""
    a_sm = _match_intermediate_to_sm(
        st1.chain,
        st1.alpha_inv_int,
        include_msbar_matching=include_msbar_matching,
        threshold_shifts_mi=threshold_shifts_mi,
    )
    g1, g2, g3 = (math.sqrt(4.0 * math.pi / max(float(a), 1e-6)) for a in a_sm)
    scale_bi = 1.0 if st1.complex_bidoublet else SQRT2

    if st1.chain in ("PS_422", "PS_422D"):
        Y1_eff, Y2_eff = scale_bi * st1.Y_1, scale_bi * st1.Y_2
        if st1.include_sigma_15_2_2:
            Yu, Ynu = Y1_eff + st1.Y_3 / SQRT24, Y1_eff - 3.0 * st1.Y_3 / SQRT24
            Yd, Ye = Y2_eff + st1.Y_4 / SQRT24, Y2_eff - 3.0 * st1.Y_4 / SQRT24
        else:
            Yu, Ynu, Yd, Ye = Y1_eff.copy(), Y1_eff.copy(), Y2_eff.copy(), Y2_eff.copy()
    else:
        Yu, Yd, Ynu, Ye = scale_bi * st1.Y_1, scale_bi * st1.Y_2, scale_bi * st1.Y_3, scale_bi * st1.Y_4

    return CoupledRGState(
        scale_log_mu=st1.scale_log_mu, g1=g1, g2=g2, g3=g3, lam=lam_sm,
        Y_u=Yu, Y_d=Yd, Y_e=Ye, Y_nu=Ynu,
        M_R=0.5 * (st1.f_R + st1.f_R.T) * st1.v_R_gev,
        W_nu=0.5 * (st1.W_nu_ii + st1.W_nu_ii.T),
    )


def integrate_stage1_rg(
    state_0: Stage1IntermediateState,
    b_int: np.ndarray,
    B_int: np.ndarray,
    t_mi: float,
    *,
    loop_order: Literal[1, 2],
    n_points: int,
    include_msbar_matching: bool,
    lam_sm: float,
    blowup_cap: float = 12.0,
) -> tuple[list[CoupledRGState], Stage1IntermediateState, bool]:
    """
    Integrate Stage-1 (M_GUT -> M_I) intermediate gauge + bidoublet/Sigma + Majorana
    Yukawa RGEs smoothly via RK4. RHNs remain strictly massless Weyl fermions above M_I
    (no RHN decoupling occurs above M_I; M_R(M_I) = f_R(M_I) * v_R is formed at M_I).
    """
    t0 = state_0.scale_log_mu
    t_grid = np.linspace(t0, t_mi, max(2, n_points), dtype=np.float64)
    c1, c2 = -b_int / (2.0 * math.pi), -B_int / (8.0 * (math.pi ** 2))
    is_ps = state_0.chain in ("PS_422", "PS_422D")
    has_delta_l = state_0.chain in ("PS_422D", "LR_3221D")

    def _rhs(*vals: np.ndarray) -> Stage1BetaTuple:
        a_inv, y1, y2, y3, y4, fR, fL, wnu = vals
        safe = _safe_alpha_inv(a_inv)  # sign-preserving: no flip across a Landau pole
        g_sq = (4.0 * math.pi) / safe
        if is_ps:
            dy1, dy2, dy3, dy4, dfR, dfL, dwnu, Y4 = compute_ps_stage1_betas(
                g_sq, y1, y2, y3, y4, fR, fL, wnu,
                has_sigma_15=state_0.include_sigma_15_2_2, has_delta_l=has_delta_l,
            )
        else:
            dy1, dy2, dy3, dy4, dfR, dfL, dwnu, Y4 = compute_lr_stage1_betas(
                g_sq, y1, y2, y3, y4, fR, fL, wnu, has_delta_l=has_delta_l,
            )
        da_inv = c1 if loop_order == 1 else (c1 + c2 @ (1.0 / safe) + INV_32PI3 * Y4)
        return da_inv, dy1, dy2, dy3, dy4, dfR, dfL, dwnu

    def _is_blowup(vals: tuple[np.ndarray, ...]) -> bool:
        a_v = vals[0]
        if not all(np.all(np.isfinite(m)) for m in vals[:7]) or float(np.min(a_v)) <= 0.0:
            return True
        max_g = float(np.max(np.sqrt((4.0 * math.pi) / a_v)))
        max_c = max(float(np.max(np.abs(m))) for m in vals[1:7])
        return max(max_g, max_c) >= blowup_cap

    def _pack(t_val: float, tup: tuple[np.ndarray, ...]) -> Stage1IntermediateState:
        return Stage1IntermediateState(
            chain=state_0.chain, scale_log_mu=t_val, alpha_inv_int=tup[0].copy(),
            Y_1=tup[1].copy(), Y_2=tup[2].copy(), Y_3=tup[3].copy(), Y_4=tup[4].copy(),
            f_R=0.5 * (tup[5] + tup[5].T), f_L=0.5 * (tup[6] + tup[6].T),
            W_nu_ii=0.5 * (tup[7] + tup[7].T), v_R_gev=state_0.v_R_gev,
            complex_bidoublet=state_0.complex_bidoublet, include_sigma_15_2_2=state_0.include_sigma_15_2_2,
            gut_projection_residual=state_0.gut_projection_residual,
        )

    cur: tuple[np.ndarray, ...] = (
        state_0.alpha_inv_int.copy(), state_0.Y_1.copy(), state_0.Y_2.copy(), state_0.Y_3.copy(),
        state_0.Y_4.copy(), state_0.f_R.copy(), state_0.f_L.copy(), state_0.W_nu_ii.copy(),
    )
    states = [match_stage1_to_sm_state(state_0, include_msbar_matching=include_msbar_matching, lam_sm=lam_sm)]
    if _is_blowup(cur):
        return states, state_0, True

    n_a = int(cur[0].size)

    def _pack_flat(tup: Sequence[np.ndarray]) -> np.ndarray:
        return np.concatenate(
            [np.asarray(tup[0], dtype=np.float64).reshape(-1)]
            + [np.ascontiguousarray(m, dtype=np.complex128).view(np.float64).reshape(-1) for m in tup[1:]]
        )

    def _unpack_flat(y_flat: np.ndarray) -> Stage1BetaTuple:
        mats = [
            np.ascontiguousarray(y_flat[n_a + 18 * k : n_a + 18 * (k + 1)]).view(np.complex128).reshape(3, 3).copy()
            for k in range(7)
        ]
        return (y_flat[:n_a].copy(), mats[0], mats[1], mats[2], mats[3], mats[4], mats[5], mats[6])

    def _blowup_event(_t: float, y_flat: np.ndarray) -> float:
        tup = _unpack_flat(y_flat)
        if not all(np.all(np.isfinite(m)) for m in tup[:7]) or float(np.min(tup[0])) <= 0.0:
            return -1.0
        max_g = float(np.max(np.sqrt((4.0 * math.pi) / tup[0])))
        max_c = max(float(np.max(np.abs(m))) for m in tup[1:7])
        return min(float(np.min(tup[0])), blowup_cap - max(max_g, max_c))

    attach_ivp_event_attrs(_blowup_event, terminal=True, direction=-1)

    try:
        from scipy.integrate import solve_ivp

        sol = solve_ivp(
            lambda _t, y_flat: _pack_flat(_rhs(*_unpack_flat(y_flat))),
            (t0, t_mi), _pack_flat(cur), method="DOP853", t_eval=t_grid,
            events=_blowup_event, rtol=1e-9, atol=1e-11,
        )
        for idx in range(1, len(sol.t)):
            tup_i = _unpack_flat(sol.y[:, idx])
            if _is_blowup(tup_i):
                return states, _pack(float(sol.t[idx - 1]), _unpack_flat(sol.y[:, idx - 1])), True
            states.append(match_stage1_to_sm_state(
                _pack(float(sol.t[idx]), tup_i), include_msbar_matching=include_msbar_matching, lam_sm=lam_sm,
            ))
        if sol.status == 1 and sol.t_events and len(sol.t_events[0]) > 0:
            return states, _pack(float(sol.t_events[0][0]), _unpack_flat(sol.y_events[0][0])), True
        if sol.success and len(sol.t) == len(t_grid):
            return states, _pack(float(sol.t[-1]), _unpack_flat(sol.y[:, -1])), False
    except (ImportError, ValueError, RuntimeError) as exc:
        logger.debug("DOP853 Stage-1 integration fallback to RK4: %s", exc)

    states = [states[0]]
    sub = 6
    for idx in range(len(t_grid) - 1):
        ta, tb = float(t_grid[idx]), float(t_grid[idx + 1])
        h = (tb - ta) / sub
        for _ in range(sub):
            k1 = _rhs(*cur)
            k2 = _rhs(*(v + 0.5 * h * dv for v, dv in zip(cur, k1, strict=True)))
            k3 = _rhs(*(v + 0.5 * h * dv for v, dv in zip(cur, k2, strict=True)))
            k4 = _rhs(*(v + h * dv for v, dv in zip(cur, k3, strict=True)))
            nxt = tuple(
                v + (h / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)
                for v, d1, d2, d3, d4 in zip(cur, k1, k2, k3, k4, strict=True)
            )
            if _is_blowup(nxt):
                return states, _pack(ta, cur), True
            cur = nxt
        states.append(
            match_stage1_to_sm_state(_pack(tb, cur), include_msbar_matching=include_msbar_matching, lam_sm=lam_sm)
        )

    return states, _pack(float(t_grid[-1]), cur), False
