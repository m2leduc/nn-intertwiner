from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner.rg_gauge_yukawa import CoupledRGResult, checked_takagi
from intertwiner.rg_gauge_yukawa.takagi_contract import require_majorana_matrix

from .boltzmann import _matrix_expm, _solve_flavored_boltzmann_ode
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
)
from .cp_asymmetry import (
    FlavoredCPAsymmetryReport,
    compute_flavored_cp_asymmetries,
    extract_rg_cp_report,
)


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


def _project_and_attenuate_n2(
    cp: FlavoredCPAsymmetryReport,
    reg_2: FlavorRegime,
    regime: FlavorRegime,
    C_mat: np.ndarray,
    N2_raw: np.ndarray,
    xi_ph: float,
    *,
    sep_factor: float,
) -> float:
    """Apply decoherence phantom terms and exact matrix-exponential N_1 washout to N_2 asymmetries."""
    K2_e, K2_mu, K2_tau = cp.K_2_by_flavor["e"], cp.K_2_by_flavor["mu"], cp.K_2_by_flavor["tau"]
    e2_e, e2_mu, e2_tau = cp.eps_2_by_flavor["e"], cp.eps_2_by_flavor["mu"], cp.eps_2_by_flavor["tau"]
    if reg_2 == "1_flavor":
        k2_sum = max(cp.K_2_total, 1e-30)
        p_e, p_mu, p_tau = K2_e / k2_sum, K2_mu / k2_sum, K2_tau / k2_sum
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
    N_2-dominated leptogenesis (Antusch-Di Bari-King-Sfakianakis 2011) using diagonal
    analytic BDP production, phantom terms Delta P_{2 alpha} on decoherence transitions,
    and exact matrix-exponential N_1 washout attenuation.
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
    xi_ph = (
        _bdp_efficiency_analytic(0.5 * abs(C2_mat[0, 0]) * float(K2_eff_v[0]), initial_abundance=initial_abundance)
        if reg_2 in ("1_flavor", "2_flavor")
        else 0.0
    )
    return _project_and_attenuate_n2(cp, reg_2, regime, C_mat, N2_raw, xi_ph, sep_factor=sep_factor)


def _compute_n2_surviving_eta_b_ode(
    cp: FlavoredCPAsymmetryReport,
    regime: FlavorRegime,
    C_mat: np.ndarray,
    *,
    sep_factor: float,
    initial_abundance: InitialAbundance,
    include_higgs_asymmetry: bool,
    m_nu_ev_ref: list[float] | None,
    v_ew_gev: float,
    include_scatterings: bool,
    c_scattering_dl1: float,
) -> float:
    """
    Coupled flavored Boltzmann ODE diagnostic for N_2-dominated leptogenesis (full C_ab
    spectator matrix, Delta L = 1 scatterings, and Delta L = 2 washout at M_2), followed
    by identical decoherence phantom projection and matrix-exponential N_1 attenuation.
    """
    reg_2 = select_flavor_regime(cp.m_R_gev[1])
    _, eps2_v, K2_v, C2_mat = _regime_projection(
        reg_2, cp.eps_2_by_flavor, cp.K_2_by_flavor, include_higgs_asymmetry=include_higgs_asymmetry
    )
    _, _, K1_reg2_v, _ = _regime_projection(
        reg_2, cp.eps_1_by_flavor, cp.K_1_by_flavor, include_higgs_asymmetry=include_higgs_asymmetry
    )
    K2_eff_v = K2_v + (1.0 - sep_factor) * K1_reg2_v
    N2_raw, _ = _solve_flavored_boltzmann_ode(
        eps2_v,
        K2_eff_v,
        C2_mat,
        initial_abundance=initial_abundance,
        M_1_gev=cp.m_R_gev[1],
        m_nu_light_ev=m_nu_ev_ref,
        v_ew_gev=v_ew_gev,
        include_scatterings=include_scatterings,
        c_scattering_dl1=c_scattering_dl1,
    )
    xi_ph = 0.0
    if reg_2 in ("1_flavor", "2_flavor") and float(K2_eff_v[0]) > 0.0:
        n_ph, _ = _solve_flavored_boltzmann_ode(
            np.array([-1.0], dtype=np.float64),
            np.array([0.5 * float(K2_eff_v[0])], dtype=np.float64),
            np.array([[abs(float(C2_mat[0, 0]))]], dtype=np.float64),
            initial_abundance=initial_abundance,
            M_1_gev=cp.m_R_gev[1],
            m_nu_light_ev=m_nu_ev_ref,
            v_ew_gev=v_ew_gev,
            include_scatterings=include_scatterings,
            c_scattering_dl1=c_scattering_dl1,
        )
        xi_ph = float(n_ph[0])
    return _project_and_attenuate_n2(cp, reg_2, regime, C_mat, N2_raw, xi_ph, sep_factor=sep_factor)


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
    eta_B_n2_ode_diagnostic: float | None = None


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
    if rg_result is not None and rg_result.hit_landau_pole:
        raise ValueError(
            "Refusing to evaluate leptogenesis from an RG trajectory that hit a Landau pole."
        )
    m_nu_ev_ref: list[float] | None = None
    if rg_result is not None:
        m_nu_ev_ref = [float(x) for x in rg_result.final_observables.get("m_nu_ev", [])] or None
    else:
        require_majorana_matrix(boundary.M_nu_light_ev, "M_nu_light_ev")
        if float(np.linalg.norm(boundary.M_nu_light_ev)) > 1e-30:
            _, m_nu_arr = checked_takagi(boundary.M_nu_light_ev)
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
    eta_B_n2_ode_diag: float | None = 0.0 if (solver_mode == "boltzmann_ode" and include_n2_contribution) else None
    if include_n2_contribution and cp.K_2_total > 1e-14:
        eta_B_n2 = _compute_n2_surviving_eta_b(
            cp,
            regime,
            C_mat,
            sep_factor=sep_factor,
            initial_abundance=initial_abundance,
            include_higgs_asymmetry=include_higgs_asymmetry,
        )
        if solver_mode == "boltzmann_ode":
            eta_B_n2_ode_diag = _compute_n2_surviving_eta_b_ode(
                cp,
                regime,
                C_mat,
                sep_factor=sep_factor,
                initial_abundance=initial_abundance,
                include_higgs_asymmetry=include_higgs_asymmetry,
                m_nu_ev_ref=m_nu_ev_ref,
                v_ew_gev=boundary.v_ew_gev,
                include_scatterings=include_scatterings,
                c_scattering_dl1=c_scatt,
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
        eta_B_n2_ode_diagnostic=eta_B_n2_ode_diag,
    )
