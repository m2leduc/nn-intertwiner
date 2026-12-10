from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from intertwiner.blackboard_ast import Rat
from intertwiner.spin10_leptogenesis_cosmo import (
    ETA_B_CONVERSION,
    _bdp_efficiency_analytic,
    _solve_flavored_boltzmann_ode,
    build_leptogenesis_cosmo_bridge_checks,
    compute_flavored_cp_asymmetries,
    evaluate_cosmology_and_0nubb,
    evaluate_flavored_leptogenesis,
)
from intertwiner.spin10_leptogenesis_cosmo.constants import (
    C_ELL_2FLAV,
    C_ELL_3FLAV,
    C_PHI_2FLAV,
    C_PHI_3FLAV,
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


def test_leptogenesis_shape_validation_nonfinite_symbols_and_n2_washout_coupling() -> None:
    Y_e = np.diag([2.9e-6, 6.0e-4, 1.03e-2]).astype(np.complex128)
    M_R_3f = np.diag([2.0e8, 5.0e10, 5.0e13]).astype(np.complex128)
    Y_nu = np.array(
        [
            [0.002 * np.exp(0.7j), 0.015 * np.exp(-0.5j), 0.04],
            [0.006 * np.exp(-1.1j), 0.030 * np.exp(0.9j), 0.18],
            [0.011 * np.exp(0.4j), 0.045 * np.exp(-0.3j), 0.42],
        ],
        dtype=np.complex128,
    )

    # 1. Shape validation on Y_e and optional M_L_gev
    with pytest.raises(ValueError, match="Y_e"):
        compute_flavored_cp_asymmetries(np.eye(2, dtype=np.complex128), Y_nu, M_R_3f)
    with pytest.raises(ValueError, match="M_L_gev"):
        compute_flavored_cp_asymmetries(Y_e, Y_nu, M_R_3f, M_L_gev=np.zeros((2, 2), dtype=np.complex128))

    # 2. Non-finite observables omitted from sym_dict and flagged by Lepto_Cosmo_All_Finite
    boundary = GUTYukawaBoundaryExport(
        bridge_hash="x_lepto_n2",
        config_label="M1|NO|TypeI",
        v_ew_gev=174.104,
        Y_u=np.diag([1e-6, 1e-4, 0.05]).astype(np.complex128),
        Y_d=np.diag([1e-6, 1e-5, 1e-3]).astype(np.complex128),
        Y_e=Y_e,
        Y_nu=Y_nu,
        M_R_gev=M_R_3f,
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.diag([0.001, 0.009, 0.050]).astype(np.complex128),
    )
    lepto_ok = evaluate_flavored_leptogenesis(boundary, solver_mode="analytic_bdp")
    cosmo_ok = evaluate_cosmology_and_0nubb(boundary, ordering="NO")
    _, syms_ok = build_leptogenesis_cosmo_bridge_checks(lepto_ok, cosmo_ok)
    assert syms_ok["Lepto_Cosmo_All_Finite"] == Rat(1)
    assert {
        "Lepto_Log10_MR1_GeV",
        "Lepto_Eta_B_x1e10",
        "Lepto_Max_Abs_Eps1_x1e6",
        "Cosmo_Sum_Mnu_meV",
    } <= set(syms_ok.keys())

    bad_cp = dataclasses.replace(
        lepto_ok.cp_report,
        m_R_gev=(float("inf"), lepto_ok.cp_report.m_R_gev[1], lepto_ok.cp_report.m_R_gev[2]),
        eps_1_by_flavor={"e": 1e-6, "mu": float("nan"), "tau": 0.0},
    )
    lepto_bad = dataclasses.replace(
        lepto_ok,
        cp_report=bad_cp,
        eta_B_total=float("nan"),
        eta_B_ratio=float("nan"),
    )
    cosmo_bad = dataclasses.replace(cosmo_ok, sum_m_nu_ev=float("nan"))
    chks_bad, syms_bad = build_leptogenesis_cosmo_bridge_checks(lepto_bad, cosmo_bad)
    assert syms_bad["Lepto_Cosmo_All_Finite"] == Rat(0)
    for omitted_key in (
        "Lepto_Log10_MR1_GeV",
        "Lepto_Eta_B_x1e10",
        "Lepto_Max_Abs_Eps1_x1e6",
        "Cosmo_Sum_Mnu_meV",
    ):
        assert omitted_key not in syms_bad
    assert "Cosmo_M_BetaBeta_meV" in syms_bad and "Lepto_K1_Total" in syms_bad
    assert all(math.isfinite(c.discrepancy_norm) for c in chks_bad)
    failed_ops = {c.source_op for c in chks_bad if not c.exact_symbolic_match}
    assert {
        "leptogenesis_eta_b_sign_gate",
        "leptogenesis_eta_b_magnitude_gate",
        "cosmo_desi_sum_mnu_gate",
    } <= failed_ops

    # 3. N_2 washout attenuation uses |C_mat[a, a]| consistently across 3-flavor and 2-flavor regimes
    rep_3f = evaluate_flavored_leptogenesis(
        boundary,
        regime_override="3_flavor",
        solver_mode="analytic_bdp",
        include_higgs_asymmetry=True,
        include_n2_contribution=True,
    )
    cp3 = rep_3f.cp_report
    c3 = C_ELL_3FLAV + C_PHI_3FLAV
    c2 = C_ELL_2FLAV + C_PHI_2FLAV
    # M_2 = 5e10 -> reg_2 == "2_flavor", M_2 / M_1 = 250 -> sep_factor == 1.0
    eps2_emu = cp3.eps_2_by_flavor["e"] + cp3.eps_2_by_flavor["mu"]
    k2_emu = cp3.K_2_by_flavor["e"] + cp3.K_2_by_flavor["mu"]
    n2_emu_raw = -eps2_emu * _bdp_efficiency_analytic(abs(float(c2[0, 0])) * k2_emu)
    n2_tau_raw = -cp3.eps_2_by_flavor["tau"] * _bdp_efficiency_analytic(
        abs(float(c2[1, 1])) * cp3.K_2_by_flavor["tau"]
    )
    n2_flav_exp = {
        "e": n2_emu_raw * (cp3.K_2_by_flavor["e"] / k2_emu),
        "mu": n2_emu_raw * (cp3.K_2_by_flavor["mu"] / k2_emu),
        "tau": n2_tau_raw,
    }
    expected_surv_3f = sum(
        n2_flav_exp[fl] * math.exp(-min(3.0 * math.pi * abs(float(c3[a, a])) * cp3.K_1_by_flavor[fl] / 8.0, 700.0))
        for a, fl in enumerate(("e", "mu", "tau"))
    )
    assert rep_3f.eta_B_n2_est == pytest.approx(ETA_B_CONVERSION * expected_surv_3f, rel=1e-12, abs=1e-30)

    rep_3f_nohiggs = evaluate_flavored_leptogenesis(
        boundary,
        regime_override="3_flavor",
        solver_mode="analytic_bdp",
        include_higgs_asymmetry=False,
        include_n2_contribution=True,
    )
    assert rep_3f_nohiggs.eta_B_n2_est != pytest.approx(rep_3f.eta_B_n2_est, rel=1e-3, abs=0.0)
