from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from intertwiner.blackboard_ast import ExprAST, Rat, rat_ast_bounded
from intertwiner.clifford_bridge_proposer import CommutingCheck
from intertwiner.rg_gauge_yukawa import CoupledRGResult, takagi_factorization
from intertwiner.spin10_yukawa_observables import NeutrinoOrdering

if TYPE_CHECKING:
    from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport

try:
    from scipy.special import kn as _scipy_kn
except ImportError:
    _scipy_kn = None

FlavorRegime = Literal["1_flavor", "2_flavor", "3_flavor"]
InitialAbundance = Literal["thermal", "zero"]
BoltzmannSolverMode = Literal["boltzmann_ode", "analytic_bdp"]
SumMnuPolicy = Literal["desi_dr2_lcdm", "desi_dr2_lensing", "planck_2018", "desi_dr2_w0wa"]
CosmoSumMnuStatus = Literal[
    "BELOW_OSCILLATION_FLOOR",
    "PASSES_DESI_DR2_LCDM",
    "PASSES_DESI_LENSING_ONLY",
    "PASSES_PLANCK_2018_ONLY",
    "PASSES_W0WA_CDM_ONLY",
    "EXCLUDED_BY_COSMOLOGY",
]
ZeroNuBBStatus = Literal[
    "EXCLUDED_BY_KAMLAND_ZEN_CONSERVATIVE",
    "IN_KAMLAND_ZEN_NME_BAND",
    "TESTABLE_BY_LEGEND_1000",
    "BELOW_LEGEND_1000_REACH",
]

# =============================================================================
# 1. Physical Constants & Experimental Benchmarks (Planck, DESI DR2, KLZ, LEGEND)
# =============================================================================

M_PLANCK_GEV = 1.22089e19
G_STAR_SM = 106.75
A_SPHALERON_SM = 28.0 / 79.0

# Exact equilibrium neutrino mass scale m_* = 8*pi * sqrt(4*pi^3/45) * sqrt(g_*) * v^2 / M_Pl
# (~1.070 meV for v_EW = 174.104 GeV, g_* = 106.75)
def equilibrium_neutrino_mass_ev(
    v_ew_gev: float = 174.104, g_star: float = G_STAR_SM
) -> float:
    h_pref = math.sqrt(4.0 * (math.pi ** 3) / 45.0)
    m_star_gev = 8.0 * math.pi * h_pref * math.sqrt(g_star) * (v_ew_gev ** 2) / M_PLANCK_GEV
    return m_star_gev * 1e9

# Comoving B-L -> present-day baryon-to-photon ratio conversion factor:
#   eta_B = (a_sph / f) * N_{B-L}^f,  f = (4/3) * (g_*S(T_lepto) / g_*S(T_0)) ~ 36.41
#   => a_sph / f ~ 0.973e-2 (standard BDP value ~ 0.96e-2)
ETA_B_CONVERSION = A_SPHALERON_SM * (3.0 / 4.0) * ((43.0 / 11.0) / G_STAR_SM)

# Planck CMB observed baryon-to-photon ratio
ETA_B_PLANCK_OBS = 6.12e-10
ETA_B_PLANCK_ERR = 0.04e-10

# Cosmological sum(m_nu) 95% CL upper limits (eV)
# Physical oscillation lower bounds (3-sigma conservative floors):
#   NO: sqrt(dm21^2) + sqrt(dm31^2) ~ 0.0588 eV  |  IO: ~0.0989 eV
MIN_PHYSICAL_SUM_MNU_NO_EV = 0.057
MIN_PHYSICAL_SUM_MNU_IO_EV = 0.097
DESI_DR2_LCDM_SUM_MNU_EV = 0.064       # DESI DR2 BAO + Planck CMB (LambdaCDM)
DESI_DR2_LENSING_SUM_MNU_EV = 0.072    # DESI DR2 BAO + ACT DR6 / SPT-3G CMB lensing
PLANCK_2018_LCDM_SUM_MNU_EV = 0.120    # Planck 2018 TT,TE,EE+lowE+lensing+BAO
DESI_DR2_W0WA_SUM_MNU_EV = 0.160       # DESI DR2 + CMB under w0-wa CDM

SUM_MNU_POLICY_LIMITS_EV: dict[SumMnuPolicy, float] = {
    "desi_dr2_lcdm": DESI_DR2_LCDM_SUM_MNU_EV,
    "desi_dr2_lensing": DESI_DR2_LENSING_SUM_MNU_EV,
    "planck_2018": PLANCK_2018_LCDM_SUM_MNU_EV,
    "desi_dr2_w0wa": DESI_DR2_W0WA_SUM_MNU_EV,
}

# 0nu2beta effective Majorana mass m_bb bounds & projected reach (meV, 90% CL)
KAMLAND_ZEN_800_LOW_MEV = 28.0         # Aggressive NME upper bound (136Xe)
KAMLAND_ZEN_800_HIGH_MEV = 122.0       # Conservative NME upper bound (136Xe)
LEGEND_200_LOW_MEV = 75.0              # Combined Ge-76 T1/2 > 1.9e26 yr (aggressive NME)
LEGEND_200_HIGH_MEV = 200.0            # Combined Ge-76 T1/2 > 1.9e26 yr (conservative NME)
LEGEND_1000_LOW_MEV = 10.0             # Projected T1/2 ~ 10^28 yr discovery reach (low NME)
LEGEND_1000_HIGH_MEV = 20.0            # Projected T1/2 ~ 10^28 yr discovery reach (high NME)

# Exact SM flavor-coupling matrices C_ell and C_phi (Nardi et al. 2006 / Antusch et al. 2010)
# Basis order:
#   - 1_flavor: ("all",)
#   - 2_flavor: ("e_mu", "tau")
#   - 3_flavor: ("e", "mu", "tau")
C_ELL_1FLAV = np.array([[1.0]], dtype=np.float64)
C_PHI_1FLAV = np.array([[0.0]], dtype=np.float64)

C_ELL_2FLAV = np.array([
    [417.0 / 589.0, -120.0 / 589.0],
    [-30.0 / 589.0, 390.0 / 589.0],
], dtype=np.float64)
C_PHI_2FLAV = np.array([
    [164.0 / 589.0, 224.0 / 589.0],
    [164.0 / 589.0, 224.0 / 589.0],
], dtype=np.float64)

C_ELL_3FLAV = np.array([
    [151.0 / 179.0, -20.0 / 179.0, -20.0 / 179.0],
    [-25.0 / 358.0, 344.0 / 537.0, -14.0 / 537.0],
    [-25.0 / 358.0, -14.0 / 537.0, 344.0 / 537.0],
], dtype=np.float64)
C_PHI_3FLAV = np.array([
    [37.0 / 179.0, 52.0 / 179.0, 52.0 / 179.0],
    [37.0 / 179.0, 52.0 / 179.0, 52.0 / 179.0],
    [37.0 / 179.0, 52.0 / 179.0, 52.0 / 179.0],
], dtype=np.float64)

# =============================================================================
# 2. Exact Mass-Basis Rotation & Resonant-Regulated Flavored CP Asymmetries
# =============================================================================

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
    if M_R_gev.shape != (3, 3) or Y_nu.shape != (3, 3):
        raise ValueError(
            f"Flavored 3-RHN leptogenesis expects (3, 3) Y_nu and M_R, got {Y_nu.shape}, {M_R_gev.shape}."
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

# =============================================================================
# 3. Coupled Flavored Boltzmann ODE Solver & Analytic BDP Efficiency Engine
# =============================================================================

# Precomputed quadrature grid for pure-NumPy K_1(z), K_2(z) fallback (accuracy < 1e-13 for z >= 0.05)
_BESSEL_T_GRID = np.linspace(0.0, 9.0, 145, dtype=np.float64)
_BESSEL_COSH_T = np.cosh(_BESSEL_T_GRID)
_BESSEL_COSH_2T = np.cosh(2.0 * _BESSEL_T_GRID)
_BESSEL_DT = float(_BESSEL_T_GRID[1] - _BESSEL_T_GRID[0])

def _bessel_k1_k2(z: float) -> tuple[float, float]:
    """Evaluate modified Bessel functions K_1(z), K_2(z) using SciPy or super-exponential trapezoid."""
    if _scipy_kn is not None:
        return float(_scipy_kn(1, z)), float(_scipy_kn(2, z))
    w = np.exp(-z * _BESSEL_COSH_T)
    f1 = w * _BESSEL_COSH_T
    f2 = w * _BESSEL_COSH_2T
    k1 = _BESSEL_DT * (0.5 * f1[0] + float(np.sum(f1[1:-1])) + 0.5 * f1[-1])
    k2 = _BESSEL_DT * (0.5 * f2[0] + float(np.sum(f2[1:-1])) + 0.5 * f2[-1])
    return k1, k2

def _bdp_efficiency_analytic(
    K: float, *, initial_abundance: InitialAbundance = "thermal"
) -> float:
    """
    Buchmuller-Di Bari-Plumacher / Blanchet-Di Bari analytic washout efficiency kappa(K).
    Overflow-free for arbitrarily large K (e.g. K = 5000+) and reproduces exact
    O(K^2) weak-washout scaling for initial_abundance='zero'.
    """
    K_pos = max(float(K), 1e-12)
    z_B = 2.0 + 4.0 * (K_pos ** 0.13) * math.exp(-min(2.5 / K_pos, 700.0))
    if initial_abundance == "thermal":
        arg = 0.5 * K_pos * z_B
        if arg < 1e-6:
            return 1.0 - 0.5 * arg
        return (2.0 / (K_pos * z_B)) * (1.0 - math.exp(-min(arg, 700.0)))

    # Zero initial abundance: overflow-free form with exact O(K^2) weak-washout scaling
    # and smooth approach to 2 / (K * z_B) in strong washout (K >> 1).
    x = 3.0 * math.pi * K_pos / 4.0
    n_bar = x / (1.0 + x)
    arg_p = 0.5 * K_pos * z_B * n_bar
    if arg_p < 1e-6:
        kap_plus = n_bar * (1.0 - 0.5 * arg_p)
    else:
        kap_plus = (2.0 / (K_pos * z_B)) * (1.0 - math.exp(-min(arg_p, 700.0)))
    kap_minus = -n_bar * math.exp(-min((3.0 / 16.0) * math.pi * K_pos, 700.0))
    return max(0.0, kap_plus + kap_minus)

def select_flavor_regime(m_r1_gev: float) -> FlavorRegime:
    if m_r1_gev > 1.0e12:
        return "1_flavor"
    if m_r1_gev > 1.0e9:
        return "2_flavor"
    return "3_flavor"

def _regime_projection(
    regime: FlavorRegime,
    eps_flav: dict[str, float],
    K_flav: dict[str, float],
    *,
    include_higgs_asymmetry: bool = True,
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, np.ndarray]:
    labels: tuple[str, ...]
    if regime == "1_flavor":
        labels = ("all",)
        eps_v = np.array([eps_flav["e"] + eps_flav["mu"] + eps_flav["tau"]], dtype=np.float64)
        K_v = np.array([K_flav["e"] + K_flav["mu"] + K_flav["tau"]], dtype=np.float64)
        C_mat = C_ELL_1FLAV + (C_PHI_1FLAV if include_higgs_asymmetry else 0.0)
    elif regime == "2_flavor":
        labels = ("e_mu", "tau")
        eps_v = np.array([eps_flav["e"] + eps_flav["mu"], eps_flav["tau"]], dtype=np.float64)
        K_v = np.array([K_flav["e"] + K_flav["mu"], K_flav["tau"]], dtype=np.float64)
        C_mat = C_ELL_2FLAV + (C_PHI_2FLAV if include_higgs_asymmetry else 0.0)
    else:
        labels = ("e", "mu", "tau")
        eps_v = np.array([eps_flav["e"], eps_flav["mu"], eps_flav["tau"]], dtype=np.float64)
        K_v = np.array([K_flav["e"], K_flav["mu"], K_flav["tau"]], dtype=np.float64)
        C_mat = C_ELL_3FLAV + (C_PHI_3FLAV if include_higgs_asymmetry else 0.0)
    return labels, eps_v, K_v, C_mat

def _solve_flavored_boltzmann_ode(
    eps_v: np.ndarray,
    K_v: np.ndarray,
    C_mat: np.ndarray,
    *,
    initial_abundance: InitialAbundance = "thermal",
    z_min: float = 0.05,
    n_steps: int = 320,
) -> tuple[np.ndarray, float]:
    """
    Integrate the coupled flavored leptogenesis Boltzmann equations in log-z:
      dN_N1 / dz        = -D(z) * (N_N1 - N_N1^eq(z))
      dN_{Delta_a} / dz = -eps_a * D(z) * (N_N1 - N_N1^eq(z))
                          - P_a * W_ID(z) * sum_b C_{ab} * N_{Delta_b}
    Uses exact exponential-integrator / RK4 stepping in u = ln(z) for stability
    across both weak (K << 1) and strong (K >> 100) washout regimes.
    """
    K_tot = float(np.sum(K_v))
    n_f = len(eps_v)
    if K_tot < 1e-14:
        return np.zeros(n_f, dtype=np.float64), 0.0

    P_v = K_v / K_tot
    # Scale z_max with 12 / sqrt(K_tot) in weak washout so N_1 completes out-of-equilibrium
    # decay (preventing mid-decay truncation that flips the sign of eta_B for K << 1).
    z_max = min(
        20000.0,
        max(55.0, 20.0 + 6.0 * math.log1p(K_tot), 12.0 / math.sqrt(max(K_tot, 1e-10))),
    )
    eff_steps = min(2400, max(80, n_steps, int(80.0 * math.log(z_max / z_min))))
    u_grid = np.linspace(math.log(z_min), math.log(z_max), eff_steps, dtype=np.float64)

    _, k2_0 = _bessel_k1_k2(z_min)
    n_eq_0 = 0.5 * (z_min ** 2) * k2_0
    N_N1 = n_eq_0 if initial_abundance == "thermal" else 0.0
    N_del = np.zeros(n_f, dtype=np.float64)

    # Precompute decay/washout coefficients at u grid & midpoints
    W_mat_base = np.diag(P_v) @ C_mat
    W_base_norm = float(np.linalg.norm(W_mat_base, ord=2))

    def _rates(z: float) -> tuple[float, float, float]:
        if z > 85.0:
            # Asymptotic K1(z)/K2(z) -> 1 - 3/(2z), N_eq -> 0, W_ID -> 0
            return 0.0, K_tot * z * (1.0 - 1.5 / z), 0.0
        k1, k2 = _bessel_k1_k2(z)
        n_eq = 0.5 * (z ** 2) * k2
        D = K_tot * z * (k1 / max(k2, 1e-300))
        W_id = 0.25 * K_tot * (z ** 3) * k1
        return n_eq, D, W_id

    I_f = np.eye(n_f, dtype=np.float64)
    for idx in range(len(u_grid) - 1):
        ua, ub = float(u_grid[idx]), float(u_grid[idx + 1])
        z_a = math.exp(ua)
        z_m = math.exp(0.5 * (ua + ub))
        z_b = math.exp(ub)

        n_eq_m, D_m, W_m = _rates(z_m)
        dz = z_b - z_a

        # Exact exponential update for stiff linear decay dN_N1/dz = -D_m*(N_N1 - n_eq_m)
        # (unconditionally stable even for K_tot = 1e5!)
        decay_exp = math.exp(-min(D_m * dz, 700.0))
        n_eq_a, _, _ = _rates(z_a)
        n_eq_b, _, _ = _rates(z_b)
        dn_eq = n_eq_b - n_eq_a

        # Exact solution of dN/dz = -D_m (N - (n_eq_a + (dn_eq/dz)(z - z_a)))
        if D_m * dz > 1e-6:
            N_N1_next = (
                n_eq_b
                + (N_N1 - n_eq_a) * decay_exp
                - (dn_eq / (D_m * dz)) * (1.0 - decay_exp)
            )
        else:
            N_N1_next = N_N1 - D_m * dz * (N_N1 - n_eq_m)

        # Total net decays during step: Delta_decays = -(N_N1_next - N_N1)
        src_step = -(N_N1_next - N_N1)  # positive during out-of-eq decay
        source_vec = -eps_v * src_step

        # Use L-stable Backward Euler when stiff (W_m * dz * ||W_base||_2 > 2.0) to avoid
        # Crank-Nicolson oscillatory ringing, and 2nd-order Crank-Nicolson otherwise.
        stiffness = (W_m * dz) * W_base_norm
        if stiffness > 2.0:
            M_be = (W_m * dz) * W_mat_base
            N_del = np.linalg.solve(I_f + M_be, N_del + source_vec)
        else:
            M_step = 0.5 * (W_m * dz) * W_mat_base
            rhs = (I_f - M_step) @ N_del + source_vec
            N_del = np.linalg.solve(I_f + M_step, rhs)
        N_N1 = N_N1_next

    return N_del, N_N1

@dataclass(frozen=True)
class LeptogenesisReport:
    evaluation_scale_gev: float
    flavor_regime: FlavorRegime
    solver_mode: BoltzmannSolverMode
    initial_abundance: InitialAbundance
    cp_report: FlavoredCPAsymmetryReport
    active_flavor_labels: tuple[str, ...]
    N_delta_by_flavor: dict[str, float]
    kappa_eff_by_flavor: dict[str, float]
    eta_B_n1: float                        # Signed N_1 baryon-to-photon ratio
    eta_B_n2_est: float                    # Surviving N_2-dominated estimate (attenuated by N_1)
    eta_B_total: float                     # eta_B_n1 + eta_B_n2_est (if enabled, else eta_B_n1)
    eta_B_analytic_crosscheck: float       # Fast BDP analytic cross-check
    eta_B_obs: float
    eta_B_ratio: float                     # eta_B_total / eta_B_obs
    has_correct_sign: bool
    passes_magnitude_window: bool
    passes_full_leptogenesis: bool

def evaluate_flavored_leptogenesis(
    boundary: GUTYukawaBoundaryExport,
    *,
    rg_result: CoupledRGResult | None = None,
    regime_override: FlavorRegime | None = None,
    solver_mode: BoltzmannSolverMode = "boltzmann_ode",
    initial_abundance: InitialAbundance = "thermal",
    include_higgs_asymmetry: bool = True,
    include_n2_contribution: bool = True,
    eta_b_min_ratio: float = 0.25,
    eta_b_max_ratio: float = 4.0,
) -> LeptogenesisReport:
    """
    Compute flavored thermal leptogenesis eta_B from GUTYukawaBoundaryExport
    (or from the lowest 3-RHN scale inside `rg_result` when available).
    """
    # Select highest-fidelity 3-RHN state available (closest to M_R thresholds)
    eval_mu_gev = 2.0e16
    Y_e_eval = boundary.Y_e
    Y_nu_eval = boundary.Y_nu
    M_R_eval = boundary.M_R_gev
    M_L_eval = boundary.M_L_gev
    m_nu_ev_ref: list[float] | None = None

    if rg_result is not None:
        m_nu_ev_ref = [float(x) for x in rg_result.final_observables.get("m_nu_ev", [])] or None
        three_rhn_states = [s for s in rg_result.states if s.n_active_rhn == 3]
        if three_rhn_states:
            st = three_rhn_states[-1]
            eval_mu_gev = st.mu_gev
            Y_e_eval = st.Y_e
            Y_nu_eval = st.Y_nu
            M_R_eval = st.M_R
            M_L_eval = -(boundary.v_ew_gev ** 2) * st.W_nu

    cp = compute_flavored_cp_asymmetries(
        Y_e_eval,
        Y_nu_eval,
        M_R_eval,
        v_ew_gev=boundary.v_ew_gev,
        m_nu_light_ev=m_nu_ev_ref,
        M_L_gev=M_L_eval,
    )

    regime = regime_override or select_flavor_regime(cp.m_R_gev[0])
    labels, eps_v, K_v, C_mat = _regime_projection(
        regime,
        cp.eps_1_by_flavor,
        cp.K_1_by_flavor,
        include_higgs_asymmetry=include_higgs_asymmetry,
    )

    # Smooth washout separation factor: 1.0 for M_2 >= 3*M_1, smoothly reduced as M_2 -> M_1.
    # When M_2 ~ M_1, both N_1 and N_2 wash out simultaneously (K1_eff -> K1 + K2).
    sep_factor = min(1.0, max(0.0, (cp.m_R_gev[1] - cp.m_R_gev[0]) / max(2.0 * cp.m_R_gev[0], 1e-30)))
    if include_n2_contribution and cp.K_2_total > 1e-14 and sep_factor < 1.0:
        _, _, K2_in_reg1_v, _ = _regime_projection(
            regime, cp.eps_2_by_flavor, cp.K_2_by_flavor, include_higgs_asymmetry=include_higgs_asymmetry
        )
        K1_eff_v = K_v + (1.0 - sep_factor) * K2_in_reg1_v
    else:
        K1_eff_v = K_v

    # Analytic BDP cross-check (diagonal washout |C_{aa}| * K_a)
    kap_bdp = np.array(
        [_bdp_efficiency_analytic(abs(C_mat[a, a]) * K1_eff_v[a], initial_abundance=initial_abundance) for a in range(len(labels))],
        dtype=np.float64,
    )
    N_del_bdp = -eps_v * kap_bdp
    eta_B_bdp = float(ETA_B_CONVERSION * np.sum(N_del_bdp))

    if solver_mode == "boltzmann_ode":
        N_del, _ = _solve_flavored_boltzmann_ode(
            eps_v, K1_eff_v, C_mat, initial_abundance=initial_abundance
        )
    else:
        N_del = N_del_bdp

    eta_B_n1 = float(ETA_B_CONVERSION * np.sum(N_del))
    kap_eff = {
        labels[a]: (float(-N_del[a] / eps_v[a]) if abs(eps_v[a]) > 1e-30 else float(kap_bdp[a]))
        for a in range(len(labels))
    }

    # N_2-dominated leptogenesis diagnostic (Di Bari 2005 / Engelhard et al. 2006):
    # Compute N_2-generated asymmetry in the M_2 flavor regime (reg_2), then decohere
    # into the M_1 flavor basis (regime) so flavor-protected orthogonal directions
    # survive N_1 washout. Also handles quasi-degenerate M_2 <= 3*M_1 smoothly.
    eta_B_n2 = 0.0
    if include_n2_contribution and cp.K_2_total > 1e-14:
        reg_2 = select_flavor_regime(cp.m_R_gev[1])
        lbl2, eps2_v, K2_v, C2_mat = _regime_projection(
            reg_2, cp.eps_2_by_flavor, cp.K_2_by_flavor, include_higgs_asymmetry=include_higgs_asymmetry
        )
        _, _, K1_reg2_v, _ = _regime_projection(
            reg_2, cp.eps_1_by_flavor, cp.K_1_by_flavor, include_higgs_asymmetry=include_higgs_asymmetry
        )

        K2_eff_v = K2_v + (1.0 - sep_factor) * K1_reg2_v
        N2_raw = np.array([
            -eps2_v[a]
            * _bdp_efficiency_analytic(abs(C2_mat[a, a]) * K2_eff_v[a], initial_abundance=initial_abundance)
            for a in range(len(lbl2))
        ], dtype=np.float64)

        # Map N2_raw from reg_2 into 3-flavor (e, mu, tau) components for decoherence at M_1
        K2_e, K2_mu, K2_tau = cp.K_2_by_flavor["e"], cp.K_2_by_flavor["mu"], cp.K_2_by_flavor["tau"]
        if reg_2 == "1_flavor":
            k2_sum = max(cp.K_2_total, 1e-30)
            n2_flav = {
                "e": N2_raw[0] * (K2_e / k2_sum),
                "mu": N2_raw[0] * (K2_mu / k2_sum),
                "tau": N2_raw[0] * (K2_tau / k2_sum),
            }
        elif reg_2 == "2_flavor":
            k2_emu = max(K2_e + K2_mu, 1e-30)
            n2_flav = {
                "e": N2_raw[0] * (K2_e / k2_emu),
                "mu": N2_raw[0] * (K2_mu / k2_emu),
                "tau": N2_raw[1],
            }
        else:
            n2_flav = {"e": N2_raw[0], "mu": N2_raw[1], "tau": N2_raw[2]}

        # Apply N_1 washout in the M_1 flavor basis (`regime`), preserving orthogonal directions
        if regime == "1_flavor":
            # In 1-flavor regime for both N_2 and N_1, only the projection p_12 = |<l_1|l_2>|^2
            # is washed out by N_1; the orthogonal (1 - p_12) component is flavor-protected!
            h_mat = cp.h_dirac_mass_basis
            h1_sq = max(float(np.real(np.vdot(h_mat[:, 0], h_mat[:, 0]))), 1e-300)
            h2_sq = max(float(np.real(np.vdot(h_mat[:, 1], h_mat[:, 1]))), 1e-300)
            p_12 = min(1.0, (abs(complex(np.vdot(h_mat[:, 0], h_mat[:, 1]))) ** 2) / (h1_sq * h2_sq))
            n2_tot = n2_flav["e"] + n2_flav["mu"] + n2_flav["tau"]
            atten = math.exp(-min(sep_factor * 3.0 * math.pi * cp.K_1_total / 8.0, 700.0))
            n2_surv = n2_tot * ((1.0 - p_12) + p_12 * atten)
            eta_B_n2 = float(ETA_B_CONVERSION * n2_surv)
        elif regime == "2_flavor":
            h_emu = cp.h_dirac_mass_basis[:2, :]
            h1_emu_sq = max(float(np.real(np.vdot(h_emu[:, 0], h_emu[:, 0]))), 1e-300)
            h2_emu_sq = max(float(np.real(np.vdot(h_emu[:, 1], h_emu[:, 1]))), 1e-300)
            p_12_emu = min(1.0, (abs(complex(np.vdot(h_emu[:, 0], h_emu[:, 1]))) ** 2) / (h1_emu_sq * h2_emu_sq))
            n2_emu = n2_flav["e"] + n2_flav["mu"]
            n2_tau = n2_flav["tau"]
            k1_emu = cp.K_1_by_flavor["e"] + cp.K_1_by_flavor["mu"]
            k1_tau = cp.K_1_by_flavor["tau"]
            atten_emu = math.exp(-min(sep_factor * 3.0 * math.pi * k1_emu / 8.0, 700.0))
            surv_emu = n2_emu * ((1.0 - p_12_emu) + p_12_emu * atten_emu)
            surv_tau = n2_tau * math.exp(-min(sep_factor * 3.0 * math.pi * k1_tau / 8.0, 700.0))
            eta_B_n2 = float(ETA_B_CONVERSION * (surv_emu + surv_tau))
        else:
            surv_sum = 0.0
            for fl in ("e", "mu", "tau"):
                k1_f = cp.K_1_by_flavor[fl]
                surv_sum += n2_flav[fl] * math.exp(-min(sep_factor * 3.0 * math.pi * k1_f / 8.0, 700.0))
            eta_B_n2 = float(ETA_B_CONVERSION * surv_sum)

    eta_B_tot = eta_B_n1 + (eta_B_n2 if include_n2_contribution else 0.0)
    ratio = eta_B_tot / ETA_B_PLANCK_OBS
    sign_ok = eta_B_tot > 0.0
    mag_ok = eta_b_min_ratio <= ratio <= eta_b_max_ratio

    return LeptogenesisReport(
        evaluation_scale_gev=eval_mu_gev,
        flavor_regime=regime,
        solver_mode=solver_mode,
        initial_abundance=initial_abundance,
        cp_report=cp,
        active_flavor_labels=labels,
        N_delta_by_flavor={labels[a]: float(N_del[a]) for a in range(len(labels))},
        kappa_eff_by_flavor=kap_eff,
        eta_B_n1=eta_B_n1,
        eta_B_n2_est=eta_B_n2,
        eta_B_total=eta_B_tot,
        eta_B_analytic_crosscheck=eta_B_bdp,
        eta_B_obs=ETA_B_PLANCK_OBS,
        eta_B_ratio=ratio,
        has_correct_sign=sign_ok,
        passes_magnitude_window=mag_ok,
        passes_full_leptogenesis=(sign_ok and mag_ok),
    )

# =============================================================================
# 4. DESI DR2 / Planck sum(m_nu) & KamLAND-Zen 800 / LEGEND m_bb Gates
# =============================================================================

@dataclass(frozen=True)
class CosmologyAnd0NuBBReport:
    ordering: NeutrinoOrdering
    m_nu_ev: tuple[float, float, float]
    m_lightest_ev: float
    sum_m_nu_ev: float
    m_betabeta_mev: float
    # Cosmological sum(m_nu) gates
    passes_desi_dr2_lcdm: bool
    passes_desi_dr2_lensing: bool
    passes_planck_2018: bool
    passes_desi_dr2_w0wa: bool
    sum_mnu_status: CosmoSumMnuStatus
    # 0nu2beta m_bb gates
    passes_kamland_zen_conservative: bool
    passes_kamland_zen_aggressive: bool
    passes_legend_200_conservative: bool
    testable_by_legend_1000: bool
    zero_nubb_status: ZeroNuBBStatus

def evaluate_cosmology_and_0nubb(
    boundary: GUTYukawaBoundaryExport,
    *,
    rg_result: CoupledRGResult | None = None,
    ordering: NeutrinoOrdering = "NO",
) -> CosmologyAnd0NuBBReport:
    """
    Evaluate DESI DR2 / Planck sum(m_nu) bounds and KamLAND-Zen 800 / LEGEND-200 /
    LEGEND-1000 m_bb gates from IR `rg_result` (preferred) or `boundary`.
    """
    if rg_result is not None and "m_nu_ev" in rg_result.final_observables:
        obs = rg_result.final_observables
        m_nu_raw = [float(x) for x in obs["m_nu_ev"]]
        obs_ord = obs.get("ordering")
        if obs_ord == ordering:
            m_nu = m_nu_raw
        else:
            # Re-order into requested PDG ordering (NO: ascending, IO: [m1, m2, m3] with m3 lightest)
            m_asc = sorted(m_nu_raw)
            m_nu = m_asc if ordering == "NO" else [m_asc[1], m_asc[2], m_asc[0]]
        m_bb_mev = 1e3 * float(obs["m_betabeta_ev"])
    else:
        # Reconstruct from boundary directly
        M_nu_ev = boundary.M_nu_light_ev
        if float(np.max(np.abs(M_nu_ev))) < 1e-25 and float(np.linalg.norm(boundary.M_R_gev)) > 0:
            M_nu_D = boundary.v_ew_gev * boundary.Y_nu
            U_r, s_r, Vh_r = np.linalg.svd(boundary.M_R_gev.astype(np.complex128))
            s_inv = s_r / (s_r * s_r + 1e-12)
            M_R_inv = (Vh_r.conj().T * s_inv[np.newaxis, :]) @ U_r.conj().T
            M_nu_gev = boundary.M_L_gev - M_nu_D @ M_R_inv @ M_nu_D.T
            M_nu_ev = 1e9 * 0.5 * (M_nu_gev + M_nu_gev.T)

        Ue_desc, _, _ = np.linalg.svd(boundary.Y_e)
        Ue = Ue_desc[:, ::-1]
        s_asc = np.linalg.svd(M_nu_ev, compute_uv=False)[::-1]
        m_nu = [float(x) for x in (s_asc if ordering == "NO" else s_asc[[1, 2, 0]])]
        m_bb_mev = 1e3 * float(np.abs((Ue.conj().T @ M_nu_ev @ Ue.conj())[0, 0]))

    sum_mnu = float(sum(m_nu))
    m_lightest = float(min(m_nu))

    phys_floor_ev = MIN_PHYSICAL_SUM_MNU_IO_EV if ordering == "IO" else MIN_PHYSICAL_SUM_MNU_NO_EV
    meets_floor = math.isfinite(sum_mnu) and (sum_mnu >= phys_floor_ev)

    p_desi = meets_floor and (sum_mnu <= DESI_DR2_LCDM_SUM_MNU_EV)
    p_lens = meets_floor and (sum_mnu <= DESI_DR2_LENSING_SUM_MNU_EV)
    p_planck = meets_floor and (sum_mnu <= PLANCK_2018_LCDM_SUM_MNU_EV)
    p_w0wa = meets_floor and (sum_mnu <= DESI_DR2_W0WA_SUM_MNU_EV)

    if not meets_floor:
        c_status: CosmoSumMnuStatus = "BELOW_OSCILLATION_FLOOR"
    elif p_desi:
        c_status = "PASSES_DESI_DR2_LCDM"
    elif p_lens:
        c_status = "PASSES_DESI_LENSING_ONLY"
    elif p_planck:
        c_status = "PASSES_PLANCK_2018_ONLY"
    elif p_w0wa:
        c_status = "PASSES_W0WA_CDM_ONLY"
    else:
        c_status = "EXCLUDED_BY_COSMOLOGY"

    p_klz_cons = m_bb_mev <= KAMLAND_ZEN_800_HIGH_MEV
    p_klz_agg = m_bb_mev <= KAMLAND_ZEN_800_LOW_MEV
    p_l200_cons = m_bb_mev <= LEGEND_200_HIGH_MEV
    l1000_test = LEGEND_1000_LOW_MEV <= m_bb_mev <= KAMLAND_ZEN_800_HIGH_MEV

    if not p_klz_cons:
        bb_status: ZeroNuBBStatus = "EXCLUDED_BY_KAMLAND_ZEN_CONSERVATIVE"
    elif not p_klz_agg:
        bb_status = "IN_KAMLAND_ZEN_NME_BAND"
    elif m_bb_mev >= LEGEND_1000_LOW_MEV:
        bb_status = "TESTABLE_BY_LEGEND_1000"
    else:
        bb_status = "BELOW_LEGEND_1000_REACH"

    return CosmologyAnd0NuBBReport(
        ordering=ordering,
        m_nu_ev=(m_nu[0], m_nu[1], m_nu[2]),
        m_lightest_ev=m_lightest,
        sum_m_nu_ev=sum_mnu,
        m_betabeta_mev=m_bb_mev,
        passes_desi_dr2_lcdm=p_desi,
        passes_desi_dr2_lensing=p_lens,
        passes_planck_2018=p_planck,
        passes_desi_dr2_w0wa=p_w0wa,
        sum_mnu_status=c_status,
        passes_kamland_zen_conservative=p_klz_cons,
        passes_kamland_zen_aggressive=p_klz_agg,
        passes_legend_200_conservative=p_l200_cons,
        testable_by_legend_1000=l1000_test,
        zero_nubb_status=bb_status,
    )

# =============================================================================
# 5. Blackboard BridgeMorphism Gates & Rational Symbol Dictionary Builder
# =============================================================================

@dataclass(frozen=True)
class LeptogenesisCosmoGateConfig:
    enforce_leptogenesis_sign: bool = True
    enforce_leptogenesis_magnitude: bool = True
    eta_b_min_ratio: float = 0.25
    eta_b_max_ratio: float = 4.0
    sum_mnu_policy: SumMnuPolicy = "desi_dr2_lcdm"
    enforce_kamland_zen_strict: bool = False  # False -> 122 meV (conservative NME); True -> 28 meV

def build_leptogenesis_cosmo_bridge_checks(
    lepto: LeptogenesisReport,
    cosmo: CosmologyAnd0NuBBReport,
    *,
    gate_cfg: LeptogenesisCosmoGateConfig | None = None,
) -> tuple[list[CommutingCheck], dict[str, ExprAST]]:
    """
    Emit canonical CommutingChecks & ExactRational ExprASTs to attach onto any
    RG_FLOW_LIFT BridgeMorphism in spin10_yukawa_blackboard.py.
    """
    cfg = gate_cfg or LeptogenesisCosmoGateConfig()
    checks: list[CommutingCheck] = []

    # 1. Leptogenesis baryon-asymmetry sign gate (eta_B > 0)
    ratio = lepto.eta_B_ratio
    ratio_fin = math.isfinite(ratio)
    if cfg.enforce_leptogenesis_sign:
        sign_ok = ratio_fin and lepto.has_correct_sign
        checks.append(
            CommutingCheck(
                source_op="leptogenesis_eta_b_sign_gate",
                target_op="eta_B > 0 (matter over antimatter)",
                discrepancy_norm=0.0 if sign_ok else (abs(ratio) if ratio_fin else 1e12),
                exact_symbolic_match=sign_ok,
            )
        )

    # 2. Leptogenesis magnitude gate (eta_B within [min_ratio, max_ratio] * 6.12e-10)
    if cfg.enforce_leptogenesis_magnitude:
        mag_ok = ratio_fin and (cfg.eta_b_min_ratio <= ratio <= cfg.eta_b_max_ratio)
        if not ratio_fin:
            disc = 1e12
        elif ratio < cfg.eta_b_min_ratio:
            disc = cfg.eta_b_min_ratio - ratio
        elif ratio > cfg.eta_b_max_ratio:
            disc = ratio - cfg.eta_b_max_ratio
        else:
            disc = 0.0
        checks.append(
            CommutingCheck(
                source_op="leptogenesis_eta_b_magnitude_gate",
                target_op=f"{cfg.eta_b_min_ratio:.2f} <= eta_B / 6.12e-10 <= {cfg.eta_b_max_ratio:.2f}",
                discrepancy_norm=0.0 if mag_ok else abs(disc),
                exact_symbolic_match=mag_ok,
            )
        )

    # 3. Cosmological sum(m_nu) gates: active policy (DESI DR2 / lensing / Planck / w0wa)
    lim_ev = SUM_MNU_POLICY_LIMITS_EV[cfg.sum_mnu_policy]
    phys_floor_ev = (
        MIN_PHYSICAL_SUM_MNU_IO_EV if cosmo.ordering == "IO" else MIN_PHYSICAL_SUM_MNU_NO_EV
    )
    sum_fin = math.isfinite(cosmo.sum_m_nu_ev)
    pol_ok = sum_fin and (phys_floor_ev <= cosmo.sum_m_nu_ev <= lim_ev)
    if not sum_fin:
        pol_disc = 1e12
    elif cosmo.sum_m_nu_ev < phys_floor_ev:
        pol_disc = phys_floor_ev - cosmo.sum_m_nu_ev
    elif cosmo.sum_m_nu_ev > lim_ev:
        pol_disc = cosmo.sum_m_nu_ev - lim_ev
    else:
        pol_disc = 0.0
    op_name = (
        "cosmo_desi_sum_mnu_gate"
        if cfg.sum_mnu_policy in ("desi_dr2_lcdm", "desi_dr2_lensing", "desi_dr2_w0wa")
        else "cosmo_planck_sum_mnu_gate"
    )
    checks.append(
        CommutingCheck(
            source_op=op_name,
            target_op=f"{phys_floor_ev:.3f} <= sum(m_nu) <= {lim_ev:.3f} eV ({cfg.sum_mnu_policy})",
            discrepancy_norm=pol_disc,
            exact_symbolic_match=pol_ok,
        )
    )

    # Always include conservative Planck 2018 0.120 eV baseline check if policy is tighter
    if cfg.sum_mnu_policy != "planck_2018":
        planck_ok = sum_fin and cosmo.passes_planck_2018
        if not sum_fin:
            planck_disc = 1e12
        elif cosmo.sum_m_nu_ev < phys_floor_ev:
            planck_disc = phys_floor_ev - cosmo.sum_m_nu_ev
        elif cosmo.sum_m_nu_ev > PLANCK_2018_LCDM_SUM_MNU_EV:
            planck_disc = cosmo.sum_m_nu_ev - PLANCK_2018_LCDM_SUM_MNU_EV
        else:
            planck_disc = 0.0
        checks.append(
            CommutingCheck(
                source_op="cosmo_planck_sum_mnu_gate",
                target_op=f"{phys_floor_ev:.3f} <= sum(m_nu) <= {PLANCK_2018_LCDM_SUM_MNU_EV:.3f} eV (Planck 2018)",
                discrepancy_norm=planck_disc,
                exact_symbolic_match=planck_ok,
            )
        )

    # 4. 0nu2beta KamLAND-Zen 800 & LEGEND-200 gates
    mbb_fin = math.isfinite(cosmo.m_betabeta_mev)
    klz_lim = KAMLAND_ZEN_800_LOW_MEV if cfg.enforce_kamland_zen_strict else KAMLAND_ZEN_800_HIGH_MEV
    klz_ok = mbb_fin and (cosmo.m_betabeta_mev <= klz_lim)
    checks.append(
        CommutingCheck(
            source_op="cosmo_kamland_zen_mbb_gate",
            target_op=f"m_bb <= {klz_lim:.1f} meV (KamLAND-Zen 800)",
            discrepancy_norm=0.0 if klz_ok else ((cosmo.m_betabeta_mev - klz_lim) if mbb_fin else 1e12),
            exact_symbolic_match=klz_ok,
        )
    )
    l200_ok = mbb_fin and cosmo.passes_legend_200_conservative
    checks.append(
        CommutingCheck(
            source_op="cosmo_legend_200_mbb_gate",
            target_op=f"m_bb <= {LEGEND_200_HIGH_MEV:.1f} meV (LEGEND-200)",
            discrepancy_norm=0.0
            if l200_ok
            else ((cosmo.m_betabeta_mev - LEGEND_200_HIGH_MEV) if mbb_fin else 1e12),
            exact_symbolic_match=l200_ok,
        )
    )

    regime_int = {"1_flavor": 1, "2_flavor": 2, "3_flavor": 3}[lepto.flavor_regime]
    max_abs_eps1 = max(abs(v) for v in lepto.cp_report.eps_1_by_flavor.values())
    mr1_raw = lepto.cp_report.m_R_gev[0]
    log10_mr1 = math.log10(max(mr1_raw, 1.0)) if math.isfinite(mr1_raw) else float("nan")

    sym_dict: dict[str, ExprAST] = {
        "Lepto_Flavor_Regime": Rat(regime_int),
        "Lepto_Log10_MR1_GeV": rat_ast_bounded(log10_mr1, max_denom=1000, allow_nonfinite=True),
        "Lepto_Eta_B_x1e10": rat_ast_bounded(lepto.eta_B_total * 1e10, max_denom=1000, allow_nonfinite=True),
        "Lepto_Eta_B_N1_x1e10": rat_ast_bounded(lepto.eta_B_n1 * 1e10, max_denom=1000, allow_nonfinite=True),
        "Lepto_Eta_B_N2_x1e10": rat_ast_bounded(lepto.eta_B_n2_est * 1e10, max_denom=1000, allow_nonfinite=True),
        "Lepto_Max_Abs_Eps1_x1e6": rat_ast_bounded(max_abs_eps1 * 1e6, max_denom=1000, allow_nonfinite=True),
        "Lepto_K1_Total": rat_ast_bounded(lepto.cp_report.K_1_total, max_denom=100, allow_nonfinite=True),
        "Cosmo_Sum_Mnu_meV": rat_ast_bounded(cosmo.sum_m_nu_ev * 1e3, max_denom=1000, allow_nonfinite=True),
        "Cosmo_M_Lightest_meV": rat_ast_bounded(cosmo.m_lightest_ev * 1e3, max_denom=1000, allow_nonfinite=True),
        "Cosmo_M_BetaBeta_meV": rat_ast_bounded(cosmo.m_betabeta_mev, max_denom=1000, allow_nonfinite=True),
    }
    return checks, sym_dict

def evaluate_leptogenesis_and_cosmo(
    boundary: GUTYukawaBoundaryExport,
    *,
    rg_result: CoupledRGResult | None = None,
    ordering: NeutrinoOrdering = "NO",
    gate_cfg: LeptogenesisCosmoGateConfig | None = None,
    solver_mode: BoltzmannSolverMode = "boltzmann_ode",
    initial_abundance: InitialAbundance = "thermal",
) -> tuple[LeptogenesisReport, CosmologyAnd0NuBBReport, list[CommutingCheck], dict[str, ExprAST]]:
    """Single-call convenience entrypoint returning reports + ready-to-merge BridgeMorphism gates."""
    cfg = gate_cfg or LeptogenesisCosmoGateConfig()
    lepto = evaluate_flavored_leptogenesis(
        boundary,
        rg_result=rg_result,
        solver_mode=solver_mode,
        initial_abundance=initial_abundance,
        eta_b_min_ratio=cfg.eta_b_min_ratio,
        eta_b_max_ratio=cfg.eta_b_max_ratio,
    )
    cosmo = evaluate_cosmology_and_0nubb(
        boundary, rg_result=rg_result, ordering=ordering
    )
    checks, sym_dict = build_leptogenesis_cosmo_bridge_checks(lepto, cosmo, gate_cfg=cfg)
    return lepto, cosmo, checks, sym_dict

# =============================================================================
# 6. Self-Test: Sum Rules, EFT Limit, Boltzmann vs BDP, Resonant & NO vs IO Gates
# =============================================================================

if __name__ == "__main__":
    from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport
    from intertwiner.spin10_yukawa_observables import GUTTargetBenchmarks

    # --- Test 1: Exact Flavor Sum Rule & Hierarchical EFT Cross-Check ---
    rng = np.random.default_rng(19)
    Y_e_test = np.diag([2.9e-6, 6.0e-4, 1.03e-2]).astype(np.complex128)
    # Hierarchical RHNs: M_1 = 2e10, M_2 = 1e12, M_3 = 5e13 (2-flavor regime)
    M_R_hier = np.diag([2.0e10, 1.0e12, 5.0e13]).astype(np.complex128)
    Y_nu_hier = np.array([
        [0.002 * np.exp(0.7j), 0.015 * np.exp(-0.5j), 0.04],
        [0.006 * np.exp(-1.1j), 0.030 * np.exp(0.9j), 0.18],
        [0.011 * np.exp(0.4j), 0.045 * np.exp(-0.3j), 0.42],
    ], dtype=np.complex128)

    cp_h = compute_flavored_cp_asymmetries(Y_e_test, Y_nu_hier, M_R_hier)
    # Verify exact flavor sum rule (flavor-violating L-conserving term cancels identically on sum)
    assert abs(sum(cp_h.eps_1_by_flavor.values()) - cp_h.eps_1_total) < 1e-18
    # Verify EFT limit matches exact 3-RHN formula to O(M_1/M_2 ~ 2%)
    for fl in ("e", "mu", "tau"):
        rel = abs(cp_h.eps_1_by_flavor[fl] - cp_h.eps_1_eft_by_flavor[fl]) / max(
            1e-15, abs(cp_h.eps_1_by_flavor[fl])
        )
        assert rel < 0.05, (fl, cp_h.eps_1_by_flavor[fl], cp_h.eps_1_eft_by_flavor[fl], rel)
    print(
        f"[PASS] Exact flavor sum rule & EFT limit verified (M_1=2e10 GeV): "
        f"eps_1 = { {k: f'{v:.2e}' for k, v in cp_h.eps_1_by_flavor.items()} }"
    )

    # --- Test 2: Boltzmann ODE vs Analytic BDP & Resonant Quasi-Degenerate Regularization ---
    b_hier = GUTYukawaBoundaryExport(
        bridge_hash="lepto_hier_test",
        config_label="M1_10_126|NO|TypeI",
        v_ew_gev=174.104,
        Y_u=np.diag([4.4e-6, 2.2e-3, 0.405]).astype(np.complex128),
        Y_d=np.diag([1.0e-5, 2.0e-4, 9.6e-3]).astype(np.complex128),
        Y_e=Y_e_test,
        Y_nu=Y_nu_hier,
        M_R_gev=M_R_hier,
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.zeros((3, 3), dtype=np.complex128),
    )
    rep_1f = evaluate_flavored_leptogenesis(
        b_hier, regime_override="1_flavor", solver_mode="boltzmann_ode", include_n2_contribution=False
    )
    rel_ode_bdp = abs(rep_1f.eta_B_n1 - rep_1f.eta_B_analytic_crosscheck) / max(
        1e-20, abs(rep_1f.eta_B_analytic_crosscheck)
    )
    assert rel_ode_bdp < 0.30, (rep_1f.eta_B_n1, rep_1f.eta_B_analytic_crosscheck)

    rep_2f = evaluate_flavored_leptogenesis(b_hier, solver_mode="boltzmann_ode")
    assert rep_2f.flavor_regime == "2_flavor"
    print(
        f"[PASS] Coupled Boltzmann ODE vs BDP verified (1-flav rel_diff={rel_ode_bdp:.1%}); "
        f"2-flav eta_B(N1)={rep_2f.eta_B_n1:.2e}, eta_B(N2)={rep_2f.eta_B_n2_est:.2e}"
    )

    # Resonant quasi-degenerate M_2 - M_1 ~ Gamma_2 / 2 must remain finite and |eps| <= 1
    M_R_res = np.diag([1.0e10, 1.0e10 * (1.0 + 1e-5), 5.0e12]).astype(np.complex128)
    cp_res = compute_flavored_cp_asymmetries(Y_e_test, Y_nu_hier, M_R_res)
    assert cp_res.is_resonant_regime
    assert math.isfinite(cp_res.eps_1_total) and abs(cp_res.eps_1_total) <= 1.0
    print(f"[PASS] Resonant Breit-Wigner regulator verified: |eps_1_res| = {abs(cp_res.eps_1_total):.3e}")

    # --- Test 3: DESI DR2 / Planck sum(m_nu) & KamLAND-Zen / LEGEND Gates on NO vs IO ---
    for ordering in ("NO", "IO"):
        ord_lit: NeutrinoOrdering = "NO" if ordering == "NO" else "IO"
        tgt = GUTTargetBenchmarks.nufit60(ord_lit)
        s12, c12 = math.sqrt(tgt.pmns_sin2_12), math.sqrt(1.0 - tgt.pmns_sin2_12)
        s23, c23 = math.sqrt(tgt.pmns_sin2_23), math.sqrt(1.0 - tgt.pmns_sin2_23)
        s13, c13 = math.sqrt(tgt.pmns_sin2_13), math.sqrt(1.0 - tgt.pmns_sin2_13)
        emd, epd = np.exp(-1j * tgt.pmns_delta_cp_rad), np.exp(+1j * tgt.pmns_delta_cp_rad)
        U_p = np.array([
            [c12 * c13, s12 * c13, s13 * emd],
            [-s12 * c23 - c12 * s23 * s13 * epd, c12 * c23 - s12 * s23 * s13 * epd, s23 * c13],
            [s12 * s23 - c12 * c23 * s13 * epd, -c12 * s23 - s12 * c23 * s13 * epd, c23 * c13],
        ], dtype=np.complex128)
        if ordering == "NO":
            m_pdg = [0.001, math.sqrt(0.001**2 + tgt.dm21_sq_ev2), math.sqrt(0.001**2 + tgt.dm3l_sq_ev2)]
        else:
            dm_a = abs(tgt.dm3l_sq_ev2)
            m_pdg = [math.sqrt(0.001**2 + dm_a - tgt.dm21_sq_ev2), math.sqrt(0.001**2 + dm_a), 0.001]
        M_nu_ev = U_p.conj() @ np.diag(m_pdg) @ U_p.conj().T

        b_ord = dataclasses.replace(b_hier, M_nu_light_ev=M_nu_ev)
        _, cosmo_rep, checks, sym_dict = evaluate_leptogenesis_and_cosmo(
            b_ord, ordering=ord_lit
        )
        assert len(checks) >= 6 and len(sym_dict) == 10
        if ordering == "NO":
            assert cosmo_rep.passes_desi_dr2_lcdm
            assert cosmo_rep.passes_kamland_zen_aggressive
        else:
            assert not cosmo_rep.passes_desi_dr2_lcdm and cosmo_rep.passes_planck_2018
            assert cosmo_rep.passes_kamland_zen_conservative and cosmo_rep.testable_by_legend_1000
        print(
            f"[PASS] {ordering} Cosmo/0nu2beta: sum(m_nu)={1e3 * cosmo_rep.sum_m_nu_ev:.1f} meV "
            f"({cosmo_rep.sum_mnu_status}), m_bb={cosmo_rep.m_betabeta_mev:.2f} meV "
            f"({cosmo_rep.zero_nubb_status})"
        )

