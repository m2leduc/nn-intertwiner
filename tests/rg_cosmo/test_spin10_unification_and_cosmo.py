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
    assert all(math.isfinite(c.discrepancy_norm) for c in chks_nan)
    assert syms_nan["Unification_Proton_All_Finite"] == Rat(0)
    assert "GUT_Log10_M_GUT_GeV" not in syms_nan
    assert "Proton_Log10_Tau_e_pi0_Yr" not in syms_nan
    assert {"GUT_Log10_M_I_GeV", "GUT_Alpha_Inv", "Proton_A_SL", "Proton_A_SR"} <= set(syms_nan.keys())

    # Unphysical/non-converged unification (incl. inverted or trans-Planckian hierarchy)
    # must fail closed with NaN proton lifetime and EXCLUDED_BY_SUPER_K status.
    for bad_unif in (
        dataclasses.replace(unif, converged=False),
        dataclasses.replace(unif, alpha_gut_inv=-5.0, alpha_gut=-0.2),
        dataclasses.replace(unif, is_hierarchy_physical=False, m_gut_gev=1e20, log10_m_gut_gev=20.0),
        dataclasses.replace(unif, is_hierarchy_physical=False, m_i_gev=1e17, m_gut_gev=1e15),
    ):
        pd_bad = compute_proton_decay_e_pi0(bad_unif)
        assert math.isnan(pd_bad.tau_e_pi0_yr)
        assert math.isnan(pd_bad.gamma_e_pi0_gev)
        assert pd_bad.passes_super_k is False
        assert pd_bad.passes_super_k_conservative is False
        assert pd_bad.hyper_k_status == "EXCLUDED_BY_SUPER_K"


def test_two_stage_yukawa_unification_consistency_and_stage1_rhn_decoupling() -> None:
    from intertwiner.rg_gauge_yukawa import CoupledRGState
    from intertwiner.spin10_unification_proton import (
        build_intermediate_beta_system,
        run_two_stage_coupled_gut_to_ir_rg,
    )
    from intertwiner.spin10_unification_proton.coupled_rg import _intermediate_yukawa_step_rk4

    g_mz_target = (0.461425, 0.65184, 1.2143)
    boundary = GUTYukawaBoundaryExport(
        bridge_hash="two_stage_consistency",
        config_label="M1|NO|TypeI|PS_422",
        v_ew_gev=174.104,
        Y_u=np.diag([4.5e-6, 2.2e-3, 0.45]).astype(np.complex128),
        Y_d=np.diag([1.0e-5, 2.0e-4, 9.6e-3]).astype(np.complex128),
        Y_e=np.diag([2.9e-6, 6.0e-4, 1.03e-2]).astype(np.complex128),
        Y_nu=np.diag([1e-3, 2e-2, 0.35]).astype(np.complex128),
        # M_R3 = 5e14 GeV lies strictly between M_I (~1e11 GeV) and M_GUT (~1e16 GeV)
        M_R_gev=np.diag([1e9, 2e10, 5e14]).astype(np.complex128),
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.zeros((3, 3), dtype=np.complex128),
    )

    res = run_two_stage_coupled_gut_to_ir_rg(
        boundary,
        chain="PS_422",
        g_mz=g_mz_target,
        loop_order=2,
        points_per_segment=24,
    )
    assert not res.coupled_rg.hit_landau_pole
    final_st = res.coupled_rg.final_state
    # Self-consistent 2-loop Yukawa feedback makes coupled IR gauge couplings match g_mz accurately
    assert final_st.g1 == pytest.approx(g_mz_target[0], rel=0.0, abs=1e-4)
    assert final_st.g2 == pytest.approx(g_mz_target[1], rel=0.0, abs=1e-4)
    assert final_st.g3 == pytest.approx(g_mz_target[2], rel=0.0, abs=1e-4)

    # M_R3 (~5e14 GeV) decouples in Stage 1 strictly above M_I rather than delayed to M_I
    assert len(res.coupled_rg.thresholds) == 3
    th_heavy = res.coupled_rg.thresholds[0]
    assert res.unification.m_i_gev * 10.0 < th_heavy.threshold_mu_gev < res.unification.m_gut_gev
    assert all(ev.matching_continuity_err < 1e-12 for ev in res.coupled_rg.thresholds)

    # Verify Stage-1 W_nu 1-loop gauge anomalous dimension is exact -3 * g_{2L}^2 (no g4_2 / -4.5 bug)
    for chain_name in ("PS_422", "LR_3221"):
        int_sys = build_intermediate_beta_system(chain_name)
        a_inv_0 = (
            np.array([25.0, 40.0, 40.0], dtype=np.float64)
            if chain_name == "PS_422"
            else np.array([25.0, 40.0, 40.0, 35.0], dtype=np.float64)
        )
        g2L_sq = 4.0 * math.pi / 40.0
        st0 = CoupledRGState(
            scale_log_mu=30.0,
            g1=0.5,
            g2=math.sqrt(g2L_sq),
            g3=0.5,
            lam=0.04,
            Y_u=np.zeros((3, 3), dtype=np.complex128),
            Y_d=np.zeros((3, 3), dtype=np.complex128),
            Y_e=np.zeros((3, 3), dtype=np.complex128),
            Y_nu=np.zeros((3, 0), dtype=np.complex128),
            M_R=np.zeros((0, 0), dtype=np.complex128),
            W_nu=np.eye(3, dtype=np.complex128) * 1e-13,
        )
        dt = -1e-4
        sts, _, hit_rhn, hit_lp = _intermediate_yukawa_step_rk4(
            chain_name,
            a_inv_0,
            int_sys.b_np,
            int_sys.B_np,
            st0,
            30.0 + dt,
            loop_order=1,
            n_points=2,
            include_msbar_matching=True,
            stop_at_heaviest_rhn=False,
        )
        assert not hit_rhn and not hit_lp
        d_log_w = float(np.real((sts[-1].W_nu[0, 0] - st0.W_nu[0, 0]) / (st0.W_nu[0, 0] * dt)))
        expected_slope = (-3.0 * g2L_sq) / (16.0 * math.pi**2)
        assert d_log_w == pytest.approx(expected_slope, rel=1e-4, abs=0.0)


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


def test_opt6_unification_pure_gauge_cache_and_warm_start_parity() -> None:
    """OPT-6: pure-gauge cache is exact and warm-started solves match cold-start to <1e-12."""
    from intertwiner.spin10_unification_proton import (
        IntermediateChain,
        compute_proton_decay_e_pi0,
        solve_two_stage_unification,
    )
    from intertwiner.spin10_unification_proton.unification import _cached_pure_gauge_unification

    _cached_pure_gauge_unification.cache_clear()
    chains: tuple[IntermediateChain, ...] = ("PS_422", "PS_422D", "LR_3221", "LR_3221D")
    yuk_shift = (-0.18, 0.24, 0.35)

    for chain in chains:
        pure_1 = solve_two_stage_unification(chain=chain, loop_order=2)
        pure_2 = solve_two_stage_unification(chain=chain, loop_order=2)
        assert pure_1 is pure_2
        assert pure_1.converged and pure_1.residual_norm < 1e-11

        cold = solve_two_stage_unification(
            chain=chain,
            loop_order=2,
            sm_yukawa_alpha_inv_shift=yuk_shift,
        )
        warm = solve_two_stage_unification(
            chain=chain,
            loop_order=2,
            sm_yukawa_alpha_inv_shift=yuk_shift,
            initial_guess=(pure_1.log10_m_i_gev, pure_1.log10_m_gut_gev, pure_1.alpha_gut_inv),
        )
        assert warm.converged and warm.residual_norm < 1e-11
        assert warm.log10_m_i_gev == pytest.approx(cold.log10_m_i_gev, rel=1e-12, abs=1e-12)
        assert warm.log10_m_gut_gev == pytest.approx(cold.log10_m_gut_gev, rel=1e-12, abs=1e-12)
        assert warm.alpha_gut_inv == pytest.approx(cold.alpha_gut_inv, rel=1e-12, abs=1e-12)
        np.testing.assert_allclose(warm.g_sm_at_mi, cold.g_sm_at_mi, rtol=1e-12, atol=1e-12)

        pd_cold = compute_proton_decay_e_pi0(cold)
        pd_warm = compute_proton_decay_e_pi0(warm)
        assert pd_warm.tau_e_pi0_yr == pytest.approx(pd_cold.tau_e_pi0_yr, rel=1e-12, abs=0.0)

    # Invalid/non-finite initial_guess falls back cleanly to analytic seed and converges
    fallback = solve_two_stage_unification(
        chain="PS_422",
        loop_order=2,
        sm_yukawa_alpha_inv_shift=yuk_shift,
        initial_guess=(float("nan"), 16.0, 40.0),
    )
    assert fallback.converged and fallback.residual_norm < 1e-11
