from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport

INV_16PI2 = 1.0 / (16.0 * (math.pi ** 2))
INV_16PI2_SQ = INV_16PI2 * INV_16PI2

def _safe_mr_solve(M_R: np.ndarray, rhs: np.ndarray, *, rcond: float = 1e-14) -> np.ndarray:
    """
    Solve M_R @ X = rhs cleanly for both full-rank and rank-deficient (e.g. rank-2
    seesaw with M_{R1} = 0) complex symmetric M_R matrices without crashing on LinAlgError.
    """
    if M_R.shape[0] == 0:
        return np.zeros((0, rhs.shape[1]), dtype=np.complex128)
    U, s, Vh = np.linalg.svd(M_R)
    s_max = float(s[0]) if s.size else 0.0
    if s_max <= 0.0:
        return np.zeros((M_R.shape[0], rhs.shape[1]), dtype=np.complex128)
    if float(s[-1]) > rcond * s_max:
        return np.linalg.solve(M_R, rhs)
    s_inv = np.where(s > rcond * s_max, 1.0 / np.maximum(s, 1e-300), 0.0)
    return (Vh.conj().T * s_inv[np.newaxis, :]) @ (U.conj().T @ rhs)

# =============================================================================
# 1. RG State, Threshold Record & Trajectory Output Containers
# =============================================================================

@dataclass(frozen=True)
class CoupledRGState:
    """
    Full SM + n_R right-handed neutrino coupling state at scale mu (GeV) in the
    2-component Weyl L-R Yukawa convention:
      -L_Y = Q_L^T Y_u u^c H_tilde + Q_L^T Y_d d^c H + L_L^T Y_e e^c H
             + L_L^T Y_nu nu^c H_tilde + (1/2) (nu^c)^T M_R nu^c
             - (1/2) (L_L H_tilde)^T W_nu (L_L H_tilde) + h.c.

    Under U(3)_L x U(3)_R flavor rotations (f_L -> U_L f_L, f^c -> U_R f^c):
      Y_f -> U_L^T Y_f U_R,  H_f = Y_f Y_f^dag -> U_L^T H_f U_L^*,
      W_nu -> U_L^T W_nu U_L,  V_CKM = U_u^T U_d^*,  U_PMNS = U_e^T U_tak^*.

    Fields:
      - g1, g2, g3 : GUT-normalized gauge couplings (g1^2 = 5/3 g_Y^2)
      - lam        : Higgs quartic in V(H) = -mu^2 (H^dag H) + lam (H^dag H)^2
      - Y_u, Y_d, Y_e : (3, 3) complex128 Yukawa matrices (row=L, col=R)
      - Y_nu       : (3, n_R) complex128 active neutrino Yukawa (n_R in {0..3})
      - M_R        : (n_R, n_R) complex128 symmetric heavy Majorana matrix (GeV)
      - W_nu       : (3, 3) complex128 symmetric Weinberg operator (GeV^-1)
    """
    scale_log_mu: float
    g1: float
    g2: float
    g3: float
    lam: float
    Y_u: np.ndarray
    Y_d: np.ndarray
    Y_e: np.ndarray
    Y_nu: np.ndarray
    M_R: np.ndarray
    W_nu: np.ndarray

    @property
    def n_active_rhn(self) -> int:
        return int(self.M_R.shape[0])

    @property
    def mu_gev(self) -> float:
        return math.exp(self.scale_log_mu)

    def effective_weinberg_gev_inv(self) -> np.ndarray:
        """Total effective Weinberg operator W_eff = W_nu + Y_nu M_R^-1 Y_nu^T."""
        if self.n_active_rhn == 0:
            return self.W_nu.copy()
        W_tree = self.Y_nu @ _safe_mr_solve(self.M_R, self.Y_nu.T)
        W_tot = self.W_nu + W_tree
        return 0.5 * (W_tot + W_tot.T)

@dataclass(frozen=True)
class ThresholdDecouplingEvent:
    rhn_index_decoupled: int      # 3, 2, or 1
    threshold_mu_gev: float
    remaining_rhn_count: int
    matching_continuity_err: float

@dataclass(frozen=True)
class CoupledRGResult:
    loop_order: Literal[1, 2]
    t_grid: np.ndarray
    states: tuple[CoupledRGState, ...]
    thresholds: tuple[ThresholdDecouplingEvent, ...]
    final_state: CoupledRGState
    final_observables: dict[str, Any]
    hit_landau_pole: bool

# =============================================================================
# 2. Exact Autonne-Takagi Factorization (Handles Distinct & Degenerate M_R)
# =============================================================================

def _takagi_2x2(a: complex, b: complex, d: complex) -> np.ndarray:
    """
    Compute exact 2x2 unitary V such that V^H @ [[a, b], [b, d]] @ V^* is
    real, non-negative, and diagonal without squaring the condition number.
    """
    scale = max(abs(a), abs(b), abs(d))
    if scale == 0.0:
        return np.eye(2, dtype=np.complex128)

    a_n = a / scale
    b_n = b / scale
    d_n = d / scale

    alpha = 0.5 * math.atan2(a_n.imag, a_n.real) if abs(a_n) > 0.0 else 0.0
    beta = 0.5 * math.atan2(d_n.imag, d_n.real) if abs(d_n) > 0.0 else 0.0
    ea = complex(math.cos(alpha), math.sin(alpha))
    eb = complex(math.cos(beta), math.sin(beta))

    p = abs(a_n)
    q = abs(d_n)
    b_p = b_n * complex(math.cos(-(alpha + beta)), math.sin(-(alpha + beta)))
    if abs(b_p) == 0.0:
        return np.array([[ea, 0.0], [0.0, eb]], dtype=np.complex128)

    r = b_p.real
    u = b_p.imag
    d_minus = q - p
    d_plus = q + p
    if d_plus == 0.0:
        phi = 0.0
        theta = 0.25 * math.pi
    else:
        s_minus = -1.0 if d_minus < 0.0 else 1.0
        x = -r * d_plus * s_minus
        y = u * abs(d_minus)
        rad = math.hypot(x, y)
        if rad == 0.0:
            phi = 0.5 * math.pi
            theta = 0.5 * math.atan2(2.0 * u, d_plus)
        else:
            phi = math.atan2(y, x)
            theta = 0.5 * math.atan2(2.0 * rad, abs(d_minus) * d_plus)

    c = math.cos(theta)
    s = math.sin(theta)
    ep = complex(math.cos(phi), math.sin(phi))
    em = ep.conjugate()
    v1 = np.array(
        [[ea * c, -ea * em * s], [eb * ep * s, eb * c]],
        dtype=np.complex128,
    )

    a_mat = np.array([[a_n, b_n], [b_n, d_n]], dtype=np.complex128)
    b_diag = v1.conj().T @ a_mat @ v1.conj()
    g0 = 0.5 * math.atan2(b_diag[0, 0].imag, b_diag[0, 0].real) if abs(b_diag[0, 0]) > 0.0 else 0.0
    g1 = 0.5 * math.atan2(b_diag[1, 1].imag, b_diag[1, 1].real) if abs(b_diag[1, 1]) > 0.0 else 0.0
    return v1 * np.array(
        [complex(math.cos(g0), math.sin(g0)), complex(math.cos(g1), math.sin(g1))],
        dtype=np.complex128,
    )

def takagi_factorization(M: np.ndarray, *, deg_tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute exact Autonne-Takagi factorization of a complex symmetric matrix M:
        M = U_tak @ diag(s) @ U_tak.T,   s[0] <= s[1] <= ... <= s[n-1] (real >= 0).
    Handles distinct, degenerate, and small-norm (e.g. ~1e-11 GeV) matrices to
    relative FP64 machine precision.
    """
    n = M.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.complex128), np.zeros((0,), dtype=np.float64)
    if n == 1:
        a0 = complex(M[0, 0])
        s0 = abs(a0)
        ph0 = 0.5 * math.atan2(a0.imag, a0.real) if s0 > 0.0 else 0.0
        return np.array([[complex(math.cos(ph0), math.sin(ph0))]], dtype=np.complex128), np.array([s0], dtype=np.float64)

    M_sym = 0.5 * (M + M.T).astype(np.complex128)
    U_desc, s_desc, _ = np.linalg.svd(M_sym)
    U = U_desc[:, ::-1].copy()
    s = s_desc[::-1].copy()

    s_max = float(s[-1])
    if s_max == 0.0:
        return np.eye(n, dtype=np.complex128), s

    # S = U^H M U^* is block-diagonal with unitary*sigma blocks on degenerate subspaces
    S = U.conj().T @ M_sym @ U.conj()
    s_scale = max(s_max, 1e-300)
    U_tak = np.empty_like(U)

    # Probe weights for simultaneously diagonalizing commuting (Re W, Im W)
    _probe_weights = (
        (1.0, 0.37),
        (0.37, -1.0),
        (1.0, 0.718281828459),
        (0.61803398875, 1.0),
        (1.0, 0.0),
        (0.0, 1.0),
    )

    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(s[j] - s[i]) <= deg_tol * max(s[j], s[i], 1e-300):
            j += 1
        U_blk = U[:, i:j]
        if j - i == 1:
            entry = S[i, i]
            phase = float(np.angle(entry)) if abs(entry) > 1e-30 * max(s[i], 1e-300) else 0.0
            U_tak[:, i] = U_blk[:, 0] * np.exp(0.5j * phase)
        else:
            if s[i] <= 1e-30 * s_scale:
                U_tak[:, i:j] = U_blk
            else:
                # W = S_blk / s_i is complex symmetric & unitary => Re(W), Im(W) commute
                W = S[i:j, i:j] / s[i]
                W = 0.5 * (W + W.T)
                best_O: np.ndarray | None = None
                best_off = float("inf")
                for w_re, w_im in _probe_weights:
                    _, O_cand = np.linalg.eigh(w_re * W.real + w_im * W.imag)
                    W_rot = O_cand.T @ W @ O_cand
                    off = float(np.max(np.abs(W_rot - np.diag(np.diag(W_rot)))))
                    if off < best_off:
                        best_off = off
                        best_O = O_cand
                    if off < 1e-12:
                        break
                assert best_O is not None
                diag_W = np.diag(best_O.T @ W @ best_O)
                phases = np.angle(diag_W)
                U_tak[:, i:j] = U_blk @ best_O @ np.diag(np.exp(0.5j * phases))
        i = j

    # Complex-symmetric 2x2 Jacobi Takagi sweeps eliminate off-diagonal residuals
    # across both near-degenerate subspaces (e.g. ds/s ~ 1e-9) and hierarchical blocks.
    S_cur = U_tak.conj().T @ M_sym @ U_tak.conj()
    S_cur = 0.5 * (S_cur + S_cur.T)
    for _sweep in range(25):
        max_rel_off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                off_pq = abs(S_cur[p, q])
                pair_scale = max(abs(S_cur[p, p]), abs(S_cur[q, q]), 1e-300)
                rel_pq = off_pq / pair_scale
                if rel_pq > max_rel_off:
                    max_rel_off = rel_pq
                if off_pq > 1e-15 * pair_scale:
                    v2 = _takagi_2x2(
                        complex(S_cur[p, p]),
                        complex(S_cur[p, q]),
                        complex(S_cur[q, q]),
                    )
                    idx2 = [p, q]
                    S_cur[:, idx2] = S_cur[:, idx2] @ v2.conj()
                    S_cur[idx2, :] = v2.conj().T @ S_cur[idx2, :]
                    S_cur = 0.5 * (S_cur + S_cur.T)
                    U_tak[:, idx2] = U_tak[:, idx2] @ v2
        if max_rel_off <= 1e-14:
            break

    diag_cur = np.diag(S_cur)
    s_final = np.abs(diag_cur).astype(np.float64)
    final_phases = np.where(s_final > 0.0, 0.5 * np.angle(diag_cur), 0.0)
    U_tak = U_tak * np.exp(1j * final_phases)[np.newaxis, :]
    order = np.argsort(s_final, kind="mergesort")
    U_tak = U_tak[:, order]
    s_final = s_final[order]

    m_scale = float(np.max(np.abs(M_sym)))
    recon_err = float(np.max(np.abs(U_tak @ np.diag(s_final) @ U_tak.T - M_sym)))
    if m_scale > 0.0 and recon_err > 1e-9 * m_scale:
        raise RuntimeError(
            f"Takagi factorization accuracy degraded: rel_err={recon_err / m_scale:.2e}"
        )
    return U_tak, s_final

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

    # 5. Exact 2-loop heavy RHN Majorana mass (Machacek-Vaughn 1984 Eq. 3.7-3.8 /
    #    Luo-Wang-Xiao 2003 / Ibarra-Strobl-Toma 2020):
    #    gamma_2(nu^c) = -(1/4) R_nu^2 - (1/4) Y_nu^dag H_e Y_nu
    #                    + (-(3/2) T + (3/4) g1^2 + (15/4) g2^2) R_nu
    #    plus 1PI crossed-Higgs box term +4 R_nu^T M_R R_nu
    if n_R > 0:
        gam2_nuR = (
            -0.25 * (Rnu @ Rnu)
            - 0.25 * (Ynu.conj().T @ He @ Ynu)
            + (-1.5 * T + 0.75 * g1_2 + (15.0 / 4.0) * g2_2) * Rnu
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

    W_before = state.effective_weinberg_gev_inv()
    U_tak, m_vals = takagi_factorization(state.M_R)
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
    """
    n_R = start_state.n_active_rhn
    t0 = start_state.scale_log_mu
    y0 = _pack_state(start_state)
    t_eval = np.linspace(t0, t_end, max(2, n_points), dtype=np.float64)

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

    try:
        from scipy.integrate import solve_ivp

        events: list[Any] = []

        def landau_ev(t: float, y: np.ndarray) -> float:
            return blowup_cap - _max_coupling(_unpack_state(y, t, n_R))

        landau_ev.terminal = True  # type: ignore[attr-defined]
        landau_ev.direction = -1   # type: ignore[attr-defined]
        events.append(landau_ev)

        if stop_at_heaviest_rhn and n_R > 0 and t_end < t0:
            def rhn_ev(t: float, y: np.ndarray) -> float:
                return _heaviest_rhn_log_gap(t, y)

            rhn_ev.terminal = True  # type: ignore[attr-defined]
            rhn_ev.direction = -1   # type: ignore[attr-defined]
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
    W_eff = state.effective_weinberg_gev_inv()
    M_nu_gev = -(v_ew_gev ** 2) * W_eff
    if M_L_gev is not None:
        M_nu_gev = M_L_gev + M_nu_gev
    M_nu_ev = 1e9 * 0.5 * (M_nu_gev + M_nu_gev.T)

    Uu, mu = _svd_asc(M_u)
    Ud, md = _svd_asc(M_d)
    Ue, me = _svd_asc(M_e)
    Unu_asc, mnu_asc = takagi_factorization(M_nu_ev)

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
    evolves under the Weinberg RGE down to mu_ir_gev.
    """
    if intermediate_chain is not None:
        from intertwiner.spin10_unification_proton import run_two_stage_coupled_gut_to_ir_rg

        if abs(mu_ir_gev - 91.1876) > 1e-3:
            raise ValueError(
                f"intermediate_chain={intermediate_chain!r} matches gauge unification at M_Z=91.1876 GeV; "
                f"custom mu_ir_gev={mu_ir_gev} is not supported in two-stage mode."
            )
        two_st = run_two_stage_coupled_gut_to_ir_rg(
            boundary,
            chain=intermediate_chain,
            lam_mi=lam_gut,
            loop_order=loop_order,
            points_per_segment=points_per_segment,
            decouple_rhns=decouple_rhns,
            ordering=ordering,
        )
        return two_st.coupled_rg

    if boundary.v_ew_gev <= 0.0:
        raise ValueError(f"boundary.v_ew_gev must be positive, got {boundary.v_ew_gev}.")

    t_start = math.log(mu_gut_gev)
    t_end = math.log(mu_ir_gev)

    M_L_sym = 0.5 * (boundary.M_L_gev + boundary.M_L_gev.T).astype(np.complex128)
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
        M_R=0.5 * (boundary.M_R_gev + boundary.M_R_gev.T).astype(np.complex128),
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

# =============================================================================
# 5. Iteration-1 Verification Suite (Exact Coefficients, Takagi & 3-Threshold Flow)
# =============================================================================

if __name__ == "__main__":
    from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport

    # --- Test 1: Exact 2-Loop SM Top/Bottom/Tau & Gauge Coefficients (Buttazzo / Luo-Xiao) ---
    yt, yb, ytau, ynu = 0.935, 0.017, 0.010, 0.25
    g1, g2, g3, lam = 0.46, 0.65, 1.16, 0.126
    st_diag = CoupledRGState(
        scale_log_mu=math.log(173.0),
        g1=g1, g2=g2, g3=g3, lam=lam,
        Y_u=np.diag([0.0, 0.0, yt]).astype(np.complex128),
        Y_d=np.diag([0.0, 0.0, yb]).astype(np.complex128),
        Y_e=np.diag([0.0, 0.0, ytau]).astype(np.complex128),
        Y_nu=np.zeros((3, 0), dtype=np.complex128),
        M_R=np.zeros((0, 0), dtype=np.complex128),
        W_nu=np.zeros((3, 3), dtype=np.complex128),
    )
    b_1l = compute_coupled_betas(st_diag, loop_order=1)
    b_2l = compute_coupled_betas(st_diag, loop_order=2)

    # Isolate pure 2-loop top Yukawa beta_yt^(2) / yt and compare to exact Buttazzo (A.11)
    beta_yt_2_num = float(np.real((b_2l[4][2, 2] - b_1l[4][2, 2]) / (INV_16PI2_SQ * yt)))
    g1_2, g2_2, g3_2 = g1**2, g2**2, g3**2
    beta_yt_2_ref = (
        -12.0 * yt**4 - 2.75 * yt**2 * yb**2 - 0.25 * yb**4
        - 2.25 * yt**2 * ytau**2 - 2.25 * ytau**4 + 1.25 * yb**2 * ytau**2
        + 6.0 * lam**2 - 12.0 * lam * yt**2
        + yt**2 * ((393.0 / 80.0) * g1_2 + (225.0 / 16.0) * g2_2 + 36.0 * g3_2)
        + yb**2 * ((7.0 / 80.0) * g1_2 + (99.0 / 16.0) * g2_2 + 4.0 * g3_2)
        + ytau**2 * ((15.0 / 8.0) * g1_2 + (15.0 / 8.0) * g2_2)
        + (1187.0 / 600.0) * g1_2**2 - (23.0 / 4.0) * g2_2**2 - 108.0 * g3_2**2
        - (9.0 / 20.0) * g1_2 * g2_2 + (19.0 / 15.0) * g1_2 * g3_2 + 9.0 * g2_2 * g3_2
    )
    assert abs(beta_yt_2_num - beta_yt_2_ref) < 1e-12, (beta_yt_2_num, beta_yt_2_ref)

    # Verify exact 2-loop gauge coupling beta_g3^(2)
    beta_g3_2_num = (b_2l[2] - b_1l[2]) / INV_16PI2_SQ
    beta_g3_2_ref = (g3**3) * ((11.0 / 10.0) * g1_2 + 4.5 * g2_2 - 26.0 * g3_2 - 2.0 * yt**2 - 2.0 * yb**2)
    assert abs(beta_g3_2_num - beta_g3_2_ref) < 1e-12
    print("[PASS] Exact 2-loop SM beta_yt^(2) & beta_g3^(2) match Buttazzo/Luo-Xiao to <1e-12.")

    # --- Test 2: Exact Autonne-Takagi on Both Distinct & Degenerate Complex Symmetric M_R ---
    rng = np.random.default_rng(7)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    M_gen = 0.5 * (A + A.T) * 1e12
    U_t, s_t = takagi_factorization(M_gen)
    assert np.max(np.abs(U_t @ np.diag(s_t) @ U_t.T - M_gen)) < 1e-12 * np.max(np.abs(M_gen))

    # Degenerate complex symmetric test (two identical eigenvalues 5e11)
    Q_deg = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))[0]
    M_deg = Q_deg @ np.diag([5e11, 5e11, 2e13]) @ Q_deg.T
    U_d, s_d = takagi_factorization(M_deg)
    assert np.max(np.abs(U_d @ np.diag(s_d) @ U_d.T - M_deg)) < 1e-11 * np.max(np.abs(M_deg))
    print("[PASS] Exact Autonne-Takagi verified on both generic & degenerate complex symmetric M_R.")

    # --- Test 3: Full 2-Loop UV (2e16 GeV) -> IR (M_Z) Flow with 3 Sequential M_R Thresholds ---
    # Build a realistic Spin(10)-like boundary (hierarchical quarks/leptons + non-diagonal M_R)
    V_ckm_like = np.array([
        [0.974, 0.225, 0.004 * np.exp(-1.1j)],
        [-0.225, 0.973, 0.042],
        [0.009, -0.041, 0.999],
    ], dtype=np.complex128)
    U_ckm, _ = np.linalg.qr(V_ckm_like)

    # In 2-component Weyl L-R convention, V_CKM = U_u^T @ U_d^*; with Y_u diagonal (U_u = I),
    # setting Y_d = U_ckm^* @ diag(...) yields V_CKM = U_ckm with positive delta_CKM.
    Y_u_gut = np.diag([4.5e-6, 2.2e-3, 0.42]).astype(np.complex128)
    Y_d_gut = U_ckm.conj() @ np.diag([1.0e-5, 2.0e-4, 9.6e-3]).astype(np.complex128)
    Y_e_gut = np.diag([2.9e-6, 6.0e-4, 1.03e-2]).astype(np.complex128)
    Y_nu_gut = np.array([
        [1e-4, 4e-3, 1.2e-2 * np.exp(0.6j)],
        [3e-3, 2.5e-2, 0.14],
        [8e-3, 6e-2, 0.40],
    ], dtype=np.complex128)
    M_R_gut = np.array([
        [3.0e10, 5.0e10 * np.exp(0.3j), 1.0e11],
        [5.0e10 * np.exp(0.3j), 6.0e11, 2.0e12],
        [1.0e11, 2.0e12, 4.0e13],
    ], dtype=np.complex128)

    dummy_boundary = GUTYukawaBoundaryExport(
        bridge_hash="test_gut_boundary_2loop",
        config_label="synthetic_so10_boundary",
        v_ew_gev=174.104,
        Y_u=Y_u_gut,
        Y_d=Y_d_gut,
        Y_e=Y_e_gut,
        Y_nu=Y_nu_gut,
        M_R_gev=M_R_gut,
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.zeros((3, 3), dtype=np.complex128),
    )

    rg_res = run_coupled_gut_to_ir_rg(
        dummy_boundary,
        mu_gut_gev=2.0e16,
        mu_ir_gev=91.1876,
        g_gut=(0.525, 0.525, 0.525),
        lam_gut=0.02,
        loop_order=2,
        points_per_segment=40,
    )

    assert not rg_res.hit_landau_pole
    assert len(rg_res.thresholds) == 3, f"Expected 3 RHN decouplings, got {len(rg_res.thresholds)}"
    assert rg_res.final_state.n_active_rhn == 0
    assert all(ev.matching_continuity_err < 1e-13 for ev in rg_res.thresholds)
    assert np.max(np.abs(rg_res.final_state.W_nu - rg_res.final_state.W_nu.T)) < 1e-25

    obs_ir = rg_res.final_observables
    print(f"[PASS] Full 2-loop GUT (2e16 GeV) -> M_Z (91.2 GeV) flow completed ({len(rg_res.states)} states):")
    for ev in rg_res.thresholds:
        print(
            f"       Decoupled N_{ev.rhn_index_decoupled} at mu = {ev.threshold_mu_gev:.3e} GeV "
            f"(rem={ev.remaining_rhn_count}, W_eff continuity={ev.matching_continuity_err:.1e})"
        )
    print(f"       IR gauge (g1,g2,g3,lam): ({obs_ir['g1']:.3f}, {obs_ir['g2']:.3f}, {obs_ir['g3']:.3f}, {obs_ir['lam']:.3f})")
    print(f"       IR m_t = {obs_ir['m_u_gev'][2]:.1f} GeV, m_b = {obs_ir['m_d_gev'][2]:.2f} GeV, "
          f"m_tau = {obs_ir['m_e_gev'][2]:.2f} GeV")
    print(f"       IR m_nu (eV) = {[round(x, 5) for x in obs_ir['m_nu_ev']]}, "
          f"sin2_12={obs_ir['pmns_sin2_12']:.3f}, sin2_23={obs_ir['pmns_sin2_23']:.3f}, sin2_13={obs_ir['pmns_sin2_13']:.4f}")

