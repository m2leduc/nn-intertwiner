from __future__ import annotations

import math
from typing import Literal

import numpy as np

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
    # Non-finite sum(m_nu): a numerical failure, NOT a physics exclusion/floor result.
    "NON_FINITE_SUM_MNU",
]
ZeroNuBBStatus = Literal[
    "EXCLUDED_BY_KAMLAND_ZEN_CONSERVATIVE",
    "IN_KAMLAND_ZEN_NME_BAND",
    "TESTABLE_BY_LEGEND_1000",
    "BELOW_LEGEND_1000_REACH",
    # Non-finite m_bb: a numerical failure, NOT a KamLAND-Zen/LEGEND exclusion.
    "NON_FINITE_M_BB",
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

# Exact SM flavor-coupling matrices C_ell and C_phi (Nardi et al. 2006 / Fong-Nardi-Riotto 2012)
# In the Boltzmann washout rate, the total coupling matrix is C = C_ell + (1/2) * C_phi
# (factor 1/2 from bosonic vs fermionic equilibrium density n_phi^eq = 2 n_ell^eq):
#   - 1_flavor (10^12 < T < 10^15 GeV): C = [[4/3]]
#   - 2_flavor (10^9 < T <= 10^12 GeV): diag(C) = (499/589, 502/589)
#   - 3_flavor (T <= 10^9 GeV)        : diag(C) = (339/358, 422/537, 422/537)
C_ELL_1FLAV = np.array([[1.0]], dtype=np.float64)
C_PHI_1FLAV = np.array([[2.0 / 3.0]], dtype=np.float64)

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
