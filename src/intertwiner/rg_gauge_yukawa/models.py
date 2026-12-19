from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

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
    return np.asarray((Vh.conj().T * s_inv[np.newaxis, :]) @ (U.conj().T @ rhs), dtype=np.complex128)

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
        """Convert ln(mu/GeV) without clipping a physical threshold to a different scale."""
        try:
            mu = math.exp(self.scale_log_mu)
        except OverflowError as exc:
            raise ValueError(f"No finite positive RG scale for ln(mu/GeV) = {self.scale_log_mu}.") from exc
        if not math.isfinite(mu) or mu <= 0.0:
            raise ValueError(f"No finite positive RG scale for ln(mu/GeV) = {self.scale_log_mu}.")
        return mu

    def effective_weinberg_gev_inv(self) -> np.ndarray:
        """Total effective Weinberg operator W_eff = W_nu + Y_nu M_R^-1 Y_nu^T."""
        if self.n_active_rhn == 0:
            return self.W_nu.copy()
        W_tree = self.Y_nu @ _safe_mr_solve(self.M_R, self.Y_nu.T)
        W_tot = self.W_nu + W_tree
        return np.asarray(0.5 * (W_tot + W_tot.T), dtype=np.complex128)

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
