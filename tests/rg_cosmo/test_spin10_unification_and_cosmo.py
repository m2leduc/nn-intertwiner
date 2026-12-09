from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from intertwiner.spin10_leptogenesis_cosmo import (
    _bdp_efficiency_analytic,
    _solve_flavored_boltzmann_ode,
    evaluate_cosmology_and_0nubb,
)
from intertwiner.spin10_unification_proton import (
    _short_distance_rg_factor,
    build_unification_proton_bridge_checks,
    compute_proton_decay_e_pi0,
    solve_two_stage_unification,
)
from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport


def test_proton_decay_anomalous_dims_and_nonfinite_unification_checks() -> None:
    unif = solve_two_stage_unification("PS_422")
    pd_rep = compute_proton_decay_e_pi0(unif)
    assert pd_rep.tau_e_pi0_yr == pytest.approx(7.02e34, rel=0.02, abs=0.0)
    assert pd_rep.hyper_k_status == "TESTABLE_BY_HYPER_K_10YR"
    assert pd_rep.A_SR > pd_rep.A_SL

    a_hi = np.array([40.0, 40.0, 40.0])
    a_lo = np.array([59.0, 29.6, 8.5])
    b_sm = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0])
    dt = math.log(1e16 / 91.1876)
    f_sr = _short_distance_rg_factor(a_hi, a_lo, np.array([23.0 / 20.0, 9.0 / 4.0, 2.0]), b_sm, dt)
    f_sl = _short_distance_rg_factor(a_hi, a_lo, np.array([11.0 / 20.0, 9.0 / 4.0, 2.0]), b_sm, dt)
    assert f_sr > f_sl > 1.0

    chks_nan, syms_nan = build_unification_proton_bridge_checks(
        dataclasses.replace(
            unif, converged=False, is_hierarchy_physical=False, residual_norm=float("nan"), log10_m_gut_gev=float("inf")
        ),
        dataclasses.replace(pd_rep, tau_e_pi0_yr=float("nan"), passes_super_k=False),
        enforce_hyper_k_10yr=True,
    )
    assert all(math.isfinite(c.discrepancy_norm) for c in chks_nan) and len(syms_nan) == 6


def test_leptogenesis_weak_washout_large_k_and_cosmo_0nubb() -> None:
    eps_v = np.array([1e-6], dtype=np.float64)
    K_v = np.array([1e-3], dtype=np.float64)
    C_mat = np.array([[1.0]], dtype=np.float64)

    n_th, n_n1_th = _solve_flavored_boltzmann_ode(eps_v, K_v, C_mat, initial_abundance="thermal")
    n_z0, n_n1_z0 = _solve_flavored_boltzmann_ode(eps_v, K_v, C_mat, initial_abundance="zero")
    kappa_th = -float(np.sum(n_th)) / float(eps_v[0])
    kappa_z0 = -float(np.sum(n_z0)) / float(eps_v[0])
    assert math.isfinite(kappa_th) and kappa_th > 0.5
    assert math.isfinite(kappa_z0) and kappa_z0 > 0.0
    assert math.isfinite(n_n1_th) and math.isfinite(n_n1_z0)

    kap_big_th = _bdp_efficiency_analytic(5000.0, initial_abundance="thermal")
    kap_big_z0 = _bdp_efficiency_analytic(5000.0, initial_abundance="zero")
    assert math.isfinite(kap_big_th) and 0.0 < kap_big_th < 1e-2
    assert math.isfinite(kap_big_z0) and 0.0 < kap_big_z0 < 1e-2

    k1, k2 = 1e-3, 2e-3
    kap1 = _bdp_efficiency_analytic(k1, initial_abundance="zero")
    kap2 = _bdp_efficiency_analytic(k2, initial_abundance="zero")
    assert (kap2 / kap1) == pytest.approx(4.0, rel=0.125, abs=0.0)

    b_sub = GUTYukawaBoundaryExport(
        bridge_hash="x", config_label="M1|NO|TypeI", v_ew_gev=174.104,
        Y_u=np.diag([1e-6, 1e-4, 0.05]).astype(np.complex128),
        Y_d=np.diag([1e-6, 1e-5, 1e-3]).astype(np.complex128),
        Y_e=np.diag([1e-6, 1e-4, 2e-3]).astype(np.complex128),
        Y_nu=np.diag([1e-3, 1e-2, 0.05]).astype(np.complex128),
        M_R_gev=np.diag([1e10, 1e11, 1e12]).astype(np.complex128),
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.diag([0.005, 0.010, 0.020]).astype(np.complex128),
    )
    cosmo_sub = evaluate_cosmology_and_0nubb(b_sub, ordering="NO")
    assert cosmo_sub.sum_mnu_status == "BELOW_OSCILLATION_FLOOR" and not cosmo_sub.passes_desi_dr2_lcdm
