from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from intertwiner.rg_gauge_yukawa import takagi_factorization

from .constants import equilibrium_neutrino_mass_ev


@dataclass(frozen=True)
class FlavoredCPAsymmetryReport:
    m_R_gev: tuple[float, float, float]          # Ascending (M_1, M_2, M_3)
    gamma_R_gev: tuple[float, float, float]      # Total decay widths Gamma_i
    h_dirac_mass_basis: np.ndarray               # (3, 3) complex128 in (e,mu,tau) x (N1,N2,N3)
    eps_matrix: np.ndarray                       # (3, 3) float64: eps_matrix[i, alpha] = eps_{i, alpha}
    eps_1_by_flavor: dict[str, float]            # {"e", "mu", "tau"}
    eps_1_total: float                           # sum_alpha eps_{1, alpha}
    eps_2_by_flavor: dict[str, float]            # For N2-dominated diagnostic
    eps_2_total: float
    eps_1_eft_by_flavor: dict[str, float]        # Hierarchical EFT limit (M_1 << M_2, M_3)
    m_tilde_1_by_flavor_ev: dict[str, float]     # Effective neutrino masses m_tilde_{1, alpha} (eV)
    K_1_by_flavor: dict[str, float]              # Washout parameters K_{1, alpha} = m_tilde / m_*
    K_1_total: float
    K_2_by_flavor: dict[str, float]
    K_2_total: float
    is_resonant_regime: bool                     # True if min_{j!=1} |M_j - M_1| / M_1 < 0.05
    davidson_ibarra_bound: float | None

def _loop_g_and_r_regulated(x: float, a_j: float) -> tuple[float, float]:
    """
    Exact Breit-Wigner regulated leptogenesis loop functions for x = (M_j / M_i)^2
    and regulator a_j = Gamma_j / M_i:
      g_reg(x, a_j) = sqrt(x) * [ (1 - x)/((1 - x)^2 + a_j^2) + 1 - (1 + x) ln((1 + x)/x) ]
      r_reg(x, a_j) = (1 - x) / ((1 - x)^2 + a_j^2)   (lepton-number-conserving flavor term)
    Smooth across both hierarchical (x >> 1) and quasi-degenerate resonant (x -> 1) limits.
    """
    denom = (1.0 - x) ** 2 + (a_j ** 2)
    r_reg = (1.0 - x) / max(denom, 1e-300)
    # Numerically stable evaluation of 1 - (1 + x) * ln(1 + 1/x) for large x
    if x > 1e4:
        u = 1.0 / x
        vertex = -0.5 * u + (1.0 / 6.0) * (u ** 2) - (1.0 / 12.0) * (u ** 3)
    else:
        vertex = 1.0 - (1.0 + x) * math.log((1.0 + x) / x)
    g_reg = math.sqrt(x) * (r_reg + vertex)
    return g_reg, r_reg

def compute_flavored_cp_asymmetries(
    Y_e: np.ndarray,
    Y_nu: np.ndarray,
    M_R_gev: np.ndarray,
    *,
    v_ew_gev: float = 174.104,
    m_nu_light_ev: Sequence[float] | None = None,
    M_L_gev: np.ndarray | None = None,
) -> FlavoredCPAsymmetryReport:
    """
    Rotate (Y_e, Y_nu, M_R[, M_L]) from the Spin(10) flavor basis into the exact
    charged-lepton & heavy-Majorana mass basis and compute flavored CP asymmetries
    eps_{i, alpha} (including virtual Delta_L triplet loop when M_L_gev != 0)
    and washout parameters K_{i, alpha}.
    """
    if Y_e.shape != (3, 3) or M_R_gev.shape != (3, 3) or Y_nu.shape != (3, 3):
        raise ValueError(
            "Flavored 3-RHN leptogenesis expects (3, 3) Y_e, Y_nu, and M_R, "
            f"got {Y_e.shape}, {Y_nu.shape}, {M_R_gev.shape}."
        )
    if M_L_gev is not None and M_L_gev.shape != (3, 3):
        raise ValueError(
            f"Flavored 3-RHN leptogenesis expects (3, 3) M_L_gev when provided, got {M_L_gev.shape}."
        )

    # 1. Exact charged-lepton left-handed rotation U_e (columns ordered e, mu, tau)
    U_e_desc, _, _ = np.linalg.svd(Y_e.astype(np.complex128))
    U_e = U_e_desc[:, ::-1]

    # 2. Exact Autonne-Takagi factorization M_R = U_tak @ diag(M_1, M_2, M_3) @ U_tak^T
    U_tak, m_R = takagi_factorization(M_R_gev.astype(np.complex128))
    if float(m_R[0]) <= 1e-6:
        raise ValueError(
            f"Rank-deficient heavy Majorana matrix M_R: lightest RHN mass {float(m_R[0]):.3e} GeV <= 1e-6 GeV."
        )
    m_R = np.maximum(m_R, 1e-30)

    # 3. Weyl -> Dirac Yukawa in mass basis:
    #    Weyl: L_L^T (U_e^H Y_nu U_tak^*) nu_R^c  =>  Dirac (-h_{a i} Lbar_a H~ N_i): h = Y_tilde^*
    Y_tilde = U_e.conj().T @ Y_nu.astype(np.complex128) @ U_tak.conj()
    h = Y_tilde.conj()  # shape (3, 3), row = alpha in (e, mu, tau), col = i in (1, 2, 3)

    H_R = h.conj().T @ h  # (3, 3) Hermitian matrix (h^dag h)_{ij}
    diag_HR = np.maximum(np.real(np.diag(H_R)), 1e-300)
    gamma_R = (diag_HR * m_R) / (8.0 * math.pi)

    eps_mat = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        if diag_HR[i] <= 1e-30:
            continue
        pref = 1.0 / (8.0 * math.pi * diag_HR[i])
        for j in range(3):
            if j == i:
                continue
            x_ji = (m_R[j] / m_R[i]) ** 2
            # Exact Pilaftsis-Underwood self-energy regulator: sqrt(x_ji) * Gamma_j / M_i = M_j * Gamma_j / M_i^2
            a_j = (m_R[j] * gamma_R[j]) / (m_R[i] ** 2)
            g_val, r_val = _loop_g_and_r_regulated(x_ji, a_j)
            for alpha in range(3):
                c_ai_aj = np.conj(h[alpha, i]) * h[alpha, j]
                term_lv = float(np.imag(H_R[i, j] * c_ai_aj)) * g_val
                term_lc = float(np.imag(H_R[j, i] * c_ai_aj)) * r_val
                eps_mat[i, alpha] += pref * (term_lv + term_lc)

    # Optional Type-II virtual Delta_L triplet loop contribution (Hambye & Senjanovic 2004):
    #   eps_{i, alpha}^{Delta_L} = +3 M_i / (16 pi v^2 (h^dag h)_{ii}) * Im[ h_{ai}^* sum_b h_{bi}^* (M_L^{mass})^*_{ab} ]
    if M_L_gev is not None and float(np.linalg.norm(M_L_gev)) > 1e-30:
        M_L_sym = 0.5 * (M_L_gev + M_L_gev.T).astype(np.complex128)
        M_L_mass = U_e.conj().T @ M_L_sym @ U_e.conj()
        M_L_mass_star = M_L_mass.conj()
        for i in range(3):
            if diag_HR[i] <= 1e-30:
                continue
            pref_t2 = 3.0 * m_R[i] / (16.0 * math.pi * (v_ew_gev ** 2) * diag_HR[i])
            for alpha in range(3):
                contr_t2 = np.conj(h[alpha, i]) * np.dot(np.conj(h[:, i]), M_L_mass_star[alpha, :])
                t2_raw = float(pref_t2 * np.imag(contr_t2))
                eps_mat[i, alpha] += t2_raw / math.hypot(1.0, t2_raw)

    # Hierarchical EFT cross-check for N_1 (integrating out N_2, N_3 into W_heavy)
    W_heavy_star = (
        np.outer(h[:, 1], h[:, 1]) / m_R[1] + np.outer(h[:, 2], h[:, 2]) / m_R[2]
    )
    eps_1_eft = {}
    flavors = ("e", "mu", "tau")
    for alpha, fl in enumerate(flavors):
        # -3 M_1 / (16 pi (h^dag h)_{11}) * Im[ sum_beta h_{a1}^* h_{b1}^* (W_heavy^*)_{ab} ]
        contr = np.conj(h[alpha, 0]) * np.dot(np.conj(h[:, 0]), W_heavy_star[alpha, :])
        eps_1_eft[fl] = float(-3.0 * m_R[0] / (16.0 * math.pi * diag_HR[0]) * np.imag(contr))

    # Effective neutrino masses & washout parameters K_{i, alpha}
    m_star_ev = equilibrium_neutrino_mass_ev(v_ew_gev=v_ew_gev)
    m_tilde_1_ev = {
        fl: float((abs(h[a, 0]) ** 2) * (v_ew_gev ** 2) / m_R[0] * 1e9)
        for a, fl in enumerate(flavors)
    }
    K_1_flav = {fl: m_tilde_1_ev[fl] / m_star_ev for fl in flavors}
    K_2_flav = {
        fl: float((abs(h[a, 1]) ** 2) * (v_ew_gev ** 2) / m_R[1] * 1e9) / m_star_ev
        for a, fl in enumerate(flavors)
    }

    min_split = min(abs(m_R[1] - m_R[0]) / m_R[0], abs(m_R[2] - m_R[0]) / m_R[0])
    di_bound: float | None = None
    if m_nu_light_ev is not None and len(m_nu_light_ev) == 3:
        dm_max_gev = (max(m_nu_light_ev) - min(m_nu_light_ev)) * 1e-9
        di_bound = float(3.0 * m_R[0] * dm_max_gev / (16.0 * math.pi * (v_ew_gev ** 2)))

    return FlavoredCPAsymmetryReport(
        m_R_gev=(float(m_R[0]), float(m_R[1]), float(m_R[2])),
        gamma_R_gev=(float(gamma_R[0]), float(gamma_R[1]), float(gamma_R[2])),
        h_dirac_mass_basis=h,
        eps_matrix=eps_mat,
        eps_1_by_flavor={fl: float(eps_mat[0, a]) for a, fl in enumerate(flavors)},
        eps_1_total=float(np.sum(eps_mat[0])),
        eps_2_by_flavor={fl: float(eps_mat[1, a]) for a, fl in enumerate(flavors)},
        eps_2_total=float(np.sum(eps_mat[1])),
        eps_1_eft_by_flavor=eps_1_eft,
        m_tilde_1_by_flavor_ev=m_tilde_1_ev,
        K_1_by_flavor=K_1_flav,
        K_1_total=float(sum(K_1_flav.values())),
        K_2_by_flavor=K_2_flav,
        K_2_total=float(sum(K_2_flav.values())),
        is_resonant_regime=(min_split < 0.05),
        davidson_ibarra_bound=di_bound,
    )
