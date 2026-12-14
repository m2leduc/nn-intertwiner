from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner.rg_gauge_yukawa import CoupledRGResult, takagi_factorization

try:
    from scipy.linalg import expm as _scipy_expm
    from scipy.special import kn as _scipy_kn
except ImportError:
    _scipy_expm = None
    _scipy_kn = None

from .constants import (
    C_ELL_1FLAV,
    C_ELL_2FLAV,
    C_ELL_3FLAV,
    C_PHI_1FLAV,
    C_PHI_2FLAV,
    C_PHI_3FLAV,
    ETA_B_CONVERSION,
    ETA_B_PLANCK_OBS,
    BoltzmannSolverMode,
    FlavorRegime,
    InitialAbundance,
    equilibrium_neutrino_mass_ev,
)
from .cp_asymmetry import (
    FlavoredCPAsymmetryReport,
    compute_flavored_cp_asymmetries,
    extract_rg_cp_report,
)

# Precomputed quadrature grid for pure-NumPy K_1(z), K_2(z) fallback (accuracy < 1e-13 for z >= 0.05)
_BESSEL_T_GRID = np.linspace(0.0, 9.0, 145, dtype=np.float64)
_BESSEL_COSH_T = np.cosh(_BESSEL_T_GRID)
_BESSEL_COSH_2T = np.cosh(2.0 * _BESSEL_T_GRID)
_BESSEL_DT = float(_BESSEL_T_GRID[1] - _BESSEL_T_GRID[0])
_BDP_OMEGA = 0.186  # Buchmuller-Di Bari-Plumacher (2005) Eq. (2.11) Delta L = 2 washout constant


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


def _matrix_expm(mat: np.ndarray) -> np.ndarray:
    if _scipy_expm is not None:
        return np.asarray(_scipy_expm(mat), dtype=np.float64)
    norm = float(np.linalg.norm(mat, ord=np.inf))
    s = max(0, int(math.ceil(math.log2(max(norm, 1e-12)))) + 2)
    A = mat / (2.0 ** s)
    n = A.shape[0]
    I_n = np.eye(n, dtype=np.float64)
    A2 = A @ A
    A3 = A2 @ A
    A4 = A2 @ A2
    U = A + (1.0 / 6.0) * A3
    V = I_n + 0.5 * A2 + (1.0 / 24.0) * A4
    R = np.linalg.solve(V - U, V + U)
    for _ in range(s):
        R = R @ R
    return np.asarray(R, dtype=np.float64)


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
            return float(1.0 - 0.5 * arg)
        return float((2.0 / (K_pos * z_B)) * (1.0 - math.exp(-min(arg, 700.0))))

    x = 3.0 * math.pi * K_pos / 4.0
    n_bar = x / (1.0 + x)
    arg_p = 0.5 * K_pos * z_B * n_bar
    if arg_p < 1e-6:
        kap_plus = n_bar * (1.0 - 0.5 * arg_p)
    else:
        kap_plus = (2.0 / (K_pos * z_B)) * (1.0 - math.exp(-min(arg_p, 700.0)))
    kap_minus = -n_bar * math.exp(-min((3.0 / 16.0) * math.pi * K_pos, 700.0))
    return float(max(0.0, kap_plus + kap_minus))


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
    """
    Project 3-flavor (e, mu, tau) asymmetries/washouts into the active flavor basis
    using exact NNRR (2006) / Fong-Nardi-Riotto (2012) spectator coupling
    ``C = C_ell + (1/2) * C_phi``.
    """
    labels: tuple[str, ...]
    h_w = 0.5 if include_higgs_asymmetry else 0.0
    if regime == "1_flavor":
        labels = ("all",)
        eps_v = np.array([eps_flav["e"] + eps_flav["mu"] + eps_flav["tau"]], dtype=np.float64)
        K_v = np.array([K_flav["e"] + K_flav["mu"] + K_flav["tau"]], dtype=np.float64)
        C_mat = C_ELL_1FLAV + h_w * C_PHI_1FLAV
    elif regime == "2_flavor":
        labels = ("e_mu", "tau")
        eps_v = np.array([eps_flav["e"] + eps_flav["mu"], eps_flav["tau"]], dtype=np.float64)
        K_v = np.array([K_flav["e"] + K_flav["mu"], K_flav["tau"]], dtype=np.float64)
        C_mat = C_ELL_2FLAV + h_w * C_PHI_2FLAV
    else:
        labels = ("e", "mu", "tau")
        eps_v = np.array([eps_flav["e"], eps_flav["mu"], eps_flav["tau"]], dtype=np.float64)
        K_v = np.array([K_flav["e"], K_flav["mu"], K_flav["tau"]], dtype=np.float64)
        C_mat = C_ELL_3FLAV + h_w * C_PHI_3FLAV
    return labels, eps_v, K_v, C_mat


def _solve_flavored_boltzmann_ode(
    eps_v: np.ndarray,
    K_v: np.ndarray,
    C_mat: np.ndarray,
    *,
    initial_abundance: InitialAbundance = "thermal",
    z_min: float = 0.05,
    n_steps: int = 320,
    M_1_gev: float | None = None,
    m_nu_light_ev: Sequence[float] | None = None,
    v_ew_gev: float = 174.104,
    include_scatterings: bool = True,
    c_scattering_dl1: float = 0.20,
) -> tuple[np.ndarray, float]:
    """
    Integrate the coupled flavored leptogenesis Boltzmann equations in log-z:
      dN_N1 / dz        = -(D(z) + S(z)) * (N_N1 - N_N1^eq(z))
      dN_{Delta_a} / dz = -eps_a * (D(z) + S(z)) * (N_N1 - N_N1^eq(z))
                          - sum_b [P_a * (W_ID(z) + W_S(z)) + Delta_W_a(z)] * C_{ab} * N_{Delta_b}
    Includes Giudice et al. (2004) Delta L = 1 top/gauge scatterings (S, W_S) and
    Buchmuller-Di Bari-Plumacher (2005) RIS-subtracted Delta L = 2 washout Delta_W(z).
    """
    K_tot = float(np.sum(K_v))
    n_f = len(eps_v)
    if K_tot < 1e-14:
        return np.zeros(n_f, dtype=np.float64), 0.0

    P_v = K_v / K_tot
    z_max = min(
        20000.0,
        max(55.0, 20.0 + 6.0 * math.log1p(K_tot), 12.0 / math.sqrt(max(K_tot, 1e-10))),
    )
    eff_steps = min(2400, max(80, n_steps, int(80.0 * math.log(z_max / z_min))))
    u_grid = np.linspace(math.log(z_min), math.log(z_max), eff_steps, dtype=np.float64)

    dl2_amp = 0.0
    if (
        M_1_gev is not None
        and m_nu_light_ev is not None
        and len(m_nu_light_ev) > 0
        and math.isfinite(M_1_gev)
        and M_1_gev > 0.0
    ):
        m_bar_sq_gev2 = sum((float(m) * 1e-9) ** 2 for m in m_nu_light_ev if math.isfinite(float(m)))
        m_star_gev = equilibrium_neutrino_mass_ev(v_ew_gev=v_ew_gev) * 1e-9
        dl2_amp = _BDP_OMEGA * (M_1_gev * m_bar_sq_gev2) / max((v_ew_gev ** 2) * m_star_gev, 1e-300)

    c_scatt = max(0.0, float(c_scattering_dl1)) if include_scatterings else 0.0

    _, k2_0 = _bessel_k1_k2(z_min)
    n_eq_0 = 0.5 * (z_min ** 2) * k2_0
    N_N1 = n_eq_0 if initial_abundance == "thermal" else 0.0
    N_del = np.zeros(n_f, dtype=np.float64)

    W_mat_base = np.diag(P_v) @ C_mat
    W_dl2_base = (1.0 / n_f) * C_mat
    I_f = np.eye(n_f, dtype=np.float64)

    def _rates(z: float) -> tuple[float, float, float, float]:
        z2 = z * z
        s_rate = (c_scatt * K_tot) / (1.0 + 0.25 * z2) if c_scatt > 0.0 else 0.0
        dl2_rate = dl2_amp * (z2 / ((1.0 + z2) ** 2)) if dl2_amp > 0.0 else 0.0
        if z > 85.0:
            d_tot = K_tot * z * (1.0 - 1.5 / z) + s_rate
            return 0.0, d_tot, 0.0, dl2_rate
        k1, k2 = _bessel_k1_k2(z)
        n_eq = 0.5 * z2 * k2
        D = K_tot * z * (k1 / max(k2, 1e-300))
        W_id = 0.25 * K_tot * (z ** 3) * k1
        W_s = 0.5 * n_eq * s_rate
        return n_eq, D + s_rate, W_id + W_s, dl2_rate

    for idx in range(len(u_grid) - 1):
        ua, ub = float(u_grid[idx]), float(u_grid[idx + 1])
        z_a = math.exp(ua)
        z_m = math.exp(0.5 * (ua + ub))
        z_b = math.exp(ub)

        n_eq_m, D_m, W_dl1_m, W_dl2_m = _rates(z_m)
        dz = z_b - z_a

        decay_exp = math.exp(-min(D_m * dz, 700.0))
        n_eq_a, _, _, _ = _rates(z_a)
        n_eq_b, _, _, _ = _rates(z_b)
        dn_eq = n_eq_b - n_eq_a

        if D_m * dz > 1e-6:
            N_N1_next = (
                n_eq_b
                + (N_N1 - n_eq_a) * decay_exp
                - (dn_eq / (D_m * dz)) * (1.0 - decay_exp)
            )
        else:
            N_N1_next = N_N1 - D_m * dz * (N_N1 - n_eq_m)

        src_step = -(N_N1_next - N_N1)
        source_vec = -eps_v * src_step

        W_step = (W_dl1_m * dz) * W_mat_base + (W_dl2_m * dz) * W_dl2_base
        stiffness = float(np.linalg.norm(W_step, ord=2))
        if stiffness > 2.0:
            N_del = np.linalg.solve(I_f + W_step, N_del + source_vec)
        else:
            M_half = 0.5 * W_step
            N_del = np.linalg.solve(I_f + M_half, (I_f - M_half) @ N_del + source_vec)
        N_N1 = N_N1_next

    return N_del, N_N1


def _compute_n2_surviving_eta_b(
    cp: FlavoredCPAsymmetryReport,
    regime: FlavorRegime,
    C_mat: np.ndarray,
    *,
    sep_factor: float,
    initial_abundance: InitialAbundance,
    include_higgs_asymmetry: bool,
) -> float:
    """
    N_2-dominated leptogenesis (Antusch-Di Bari-King-Sfakianakis 2011) with phantom
    terms Delta P_{2 alpha} on decoherence transitions and exact matrix-exponential
    N_1 washout attenuation ``expm(-sep * (3*pi/8) * diag(K_1) @ C_mat)``.
    """
    reg_2 = select_flavor_regime(cp.m_R_gev[1])
    lbl2, eps2_v, K2_v, C2_mat = _regime_projection(
        reg_2, cp.eps_2_by_flavor, cp.K_2_by_flavor, include_higgs_asymmetry=include_higgs_asymmetry
    )
    _, _, K1_reg2_v, _ = _regime_projection(
        reg_2, cp.eps_1_by_flavor, cp.K_1_by_flavor, include_higgs_asymmetry=include_higgs_asymmetry
    )
    K2_eff_v = K2_v + (1.0 - sep_factor) * K1_reg2_v
    N2_raw = np.array(
        [
            -eps2_v[a] * _bdp_efficiency_analytic(abs(C2_mat[a, a]) * K2_eff_v[a], initial_abundance=initial_abundance)
            for a in range(len(lbl2))
        ],
        dtype=np.float64,
    )

    K2_e, K2_mu, K2_tau = cp.K_2_by_flavor["e"], cp.K_2_by_flavor["mu"], cp.K_2_by_flavor["tau"]
    e2_e, e2_mu, e2_tau = cp.eps_2_by_flavor["e"], cp.eps_2_by_flavor["mu"], cp.eps_2_by_flavor["tau"]
    if reg_2 == "1_flavor":
        k2_sum = max(cp.K_2_total, 1e-30)
        p_e, p_mu, p_tau = K2_e / k2_sum, K2_mu / k2_sum, K2_tau / k2_sum
        xi_ph = _bdp_efficiency_analytic(0.5 * abs(C2_mat[0, 0]) * float(K2_eff_v[0]), initial_abundance=initial_abundance)
        ph_on = 1.0 if regime != "1_flavor" else 0.0
        n2_flav = {
            "e": float(N2_raw[0]) * p_e - ph_on * (e2_e - p_e * cp.eps_2_total) * xi_ph,
            "mu": float(N2_raw[0]) * p_mu - ph_on * (e2_mu - p_mu * cp.eps_2_total) * xi_ph,
            "tau": float(N2_raw[0]) * p_tau - ph_on * (e2_tau - p_tau * cp.eps_2_total) * xi_ph,
        }
    elif reg_2 == "2_flavor":
        k2_emu = max(K2_e + K2_mu, 1e-30)
        p_e, p_mu = K2_e / k2_emu, K2_mu / k2_emu
        eps2_emu = e2_e + e2_mu
        xi_ph = _bdp_efficiency_analytic(0.5 * abs(C2_mat[0, 0]) * float(K2_eff_v[0]), initial_abundance=initial_abundance)
        ph_on = 1.0 if regime == "3_flavor" else 0.0
        n2_flav = {
            "e": float(N2_raw[0]) * p_e - ph_on * (e2_e - p_e * eps2_emu) * xi_ph,
            "mu": float(N2_raw[0]) * p_mu - ph_on * (e2_mu - p_mu * eps2_emu) * xi_ph,
            "tau": float(N2_raw[1]),
        }
    else:
        n2_flav = {"e": float(N2_raw[0]), "mu": float(N2_raw[1]), "tau": float(N2_raw[2])}

    coeff = -sep_factor * (3.0 * math.pi / 8.0)
    if regime == "1_flavor":
        h_mat = cp.h_dirac_mass_basis
        h1_sq = max(float(np.real(np.vdot(h_mat[:, 0], h_mat[:, 0]))), 1e-300)
        h2_sq = max(float(np.real(np.vdot(h_mat[:, 1], h_mat[:, 1]))), 1e-300)
        p_12 = min(1.0, (abs(complex(np.vdot(h_mat[:, 0], h_mat[:, 1]))) ** 2) / (h1_sq * h2_sq))
        n2_tot = n2_flav["e"] + n2_flav["mu"] + n2_flav["tau"]
        atten = float(_matrix_expm(coeff * np.array([[cp.K_1_total]], dtype=np.float64) @ C_mat)[0, 0])
        return float(ETA_B_CONVERSION * n2_tot * ((1.0 - p_12) + p_12 * atten))

    if regime == "2_flavor":
        h_emu = cp.h_dirac_mass_basis[:2, :]
        h1_emu_sq = max(float(np.real(np.vdot(h_emu[:, 0], h_emu[:, 0]))), 1e-300)
        h2_emu_sq = max(float(np.real(np.vdot(h_emu[:, 1], h_emu[:, 1]))), 1e-300)
        p_12_emu = min(1.0, (abs(complex(np.vdot(h_emu[:, 0], h_emu[:, 1]))) ** 2) / (h1_emu_sq * h2_emu_sq))
        n2_emu = n2_flav["e"] + n2_flav["mu"]
        n2_tau = n2_flav["tau"]
        k1_2 = np.array([cp.K_1_by_flavor["e"] + cp.K_1_by_flavor["mu"], cp.K_1_by_flavor["tau"]], dtype=np.float64)
        A2 = _matrix_expm(coeff * np.diag(k1_2) @ C_mat)
        v_par = np.array([p_12_emu * n2_emu, n2_tau], dtype=np.float64)
        v_perp = np.array([(1.0 - p_12_emu) * n2_emu, 0.0], dtype=np.float64)
        return float(ETA_B_CONVERSION * float(np.sum(A2 @ v_par + v_perp)))

    k1_3 = np.array([cp.K_1_by_flavor["e"], cp.K_1_by_flavor["mu"], cp.K_1_by_flavor["tau"]], dtype=np.float64)
    n2_3 = np.array([n2_flav["e"], n2_flav["mu"], n2_flav["tau"]], dtype=np.float64)
    A3 = _matrix_expm(coeff * np.diag(k1_3) @ C_mat)
    return float(ETA_B_CONVERSION * float(np.sum(A3 @ n2_3)))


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
    eta_B_n1: float
    eta_B_n2_est: float
    eta_B_total: float
    eta_B_analytic_crosscheck: float
    eta_B_obs: float
    eta_B_ratio: float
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
    include_scatterings: bool = True,
    m_delta_l_gev: float | None = None,
    eta_b_min_ratio: float = 0.25,
    eta_b_max_ratio: float = 4.0,
) -> LeptogenesisReport:
    """
    Compute flavored thermal leptogenesis eta_B from GUTYukawaBoundaryExport
    (evaluating at mu = M_1^+ inside ``rg_result`` when available).
    """
    m_nu_ev_ref: list[float] | None = None
    if rg_result is not None:
        m_nu_ev_ref = [float(x) for x in rg_result.final_observables.get("m_nu_ev", [])] or None
    elif float(np.linalg.norm(boundary.M_nu_light_ev)) > 1e-30:
        _, m_nu_arr = takagi_factorization(boundary.M_nu_light_ev.astype(np.complex128))
        m_nu_ev_ref = [float(x) for x in m_nu_arr]

    if rg_result is not None:
        eval_mu_gev, cp, c_scatt = extract_rg_cp_report(
            boundary, rg_result, m_nu_ev_ref=m_nu_ev_ref, m_delta_l_gev=m_delta_l_gev
        )
    else:
        eval_mu_gev = 2.0e16
        c_scatt = 0.20
        cp = compute_flavored_cp_asymmetries(
            boundary.Y_e,
            boundary.Y_nu,
            boundary.M_R_gev,
            v_ew_gev=boundary.v_ew_gev,
            m_nu_light_ev=m_nu_ev_ref,
            M_L_gev=boundary.M_L_gev,
            m_delta_l_gev=m_delta_l_gev,
        )

    regime = regime_override or select_flavor_regime(cp.m_R_gev[0])
    labels, eps_v, K_v, C_mat = _regime_projection(
        regime,
        cp.eps_1_by_flavor,
        cp.K_1_by_flavor,
        include_higgs_asymmetry=include_higgs_asymmetry,
    )

    sep_factor = min(1.0, max(0.0, (cp.m_R_gev[1] - cp.m_R_gev[0]) / max(2.0 * cp.m_R_gev[0], 1e-30)))
    if include_n2_contribution and cp.K_2_total > 1e-14 and sep_factor < 1.0:
        _, _, K2_in_reg1_v, _ = _regime_projection(
            regime, cp.eps_2_by_flavor, cp.K_2_by_flavor, include_higgs_asymmetry=include_higgs_asymmetry
        )
        K1_eff_v = K_v + (1.0 - sep_factor) * K2_in_reg1_v
    else:
        K1_eff_v = K_v

    kap_bdp = np.array(
        [
            _bdp_efficiency_analytic(abs(C_mat[a, a]) * K1_eff_v[a], initial_abundance=initial_abundance)
            for a in range(len(labels))
        ],
        dtype=np.float64,
    )
    N_del_bdp = -eps_v * kap_bdp
    eta_B_bdp = float(ETA_B_CONVERSION * np.sum(N_del_bdp))

    if solver_mode == "boltzmann_ode":
        N_del, _ = _solve_flavored_boltzmann_ode(
            eps_v,
            K1_eff_v,
            C_mat,
            initial_abundance=initial_abundance,
            M_1_gev=cp.m_R_gev[0],
            m_nu_light_ev=m_nu_ev_ref,
            v_ew_gev=boundary.v_ew_gev,
            include_scatterings=include_scatterings,
            c_scattering_dl1=c_scatt,
        )
    else:
        N_del = N_del_bdp

    eta_B_n1 = float(ETA_B_CONVERSION * np.sum(N_del))
    kap_eff = {
        labels[a]: (float(-N_del[a] / eps_v[a]) if abs(eps_v[a]) > 1e-30 else float(kap_bdp[a]))
        for a in range(len(labels))
    }

    eta_B_n2 = 0.0
    if include_n2_contribution and cp.K_2_total > 1e-14:
        eta_B_n2 = _compute_n2_surviving_eta_b(
            cp,
            regime,
            C_mat,
            sep_factor=sep_factor,
            initial_abundance=initial_abundance,
            include_higgs_asymmetry=include_higgs_asymmetry,
        )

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
