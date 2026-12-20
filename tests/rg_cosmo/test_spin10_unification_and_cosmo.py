from __future__ import annotations

import dataclasses
import math
from pathlib import Path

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


def test_unification_fail_closed_on_missing_su2r_and_bad_sm_vector() -> None:
    from intertwiner.spin10_unification_proton.coupled_rg import _resolve_stage1_v_R_gev

    unif = solve_two_stage_unification("PS_422")
    assert "SU2_R" in unif.alpha_inv_at_mi_above

    # Missing SU2_R must raise instead of silently fabricating alpha_2R^-1 = 40.0.
    no_su2r = dataclasses.replace(
        unif,
        alpha_inv_at_mi_above={k: v for k, v in unif.alpha_inv_at_mi_above.items() if k != "SU2_R"},
    )
    with pytest.raises(ValueError, match="SU2_R"):
        _resolve_stage1_v_R_gev(no_su2r, None)

    # A malformed SM alpha vector must raise instead of silently defaulting to 8.5.
    bad_sm = dataclasses.replace(unif, alpha_inv_at_mz_pred=(40.0, 40.0))
    with pytest.raises(ValueError, match="alpha_inv_at_mz_pred"):
        compute_proton_decay_e_pi0(bad_sm)


def test_proton_decay_anomalous_dims_and_nonfinite_unification_checks() -> None:
    unif = solve_two_stage_unification("PS_422")
    pd_rep = compute_proton_decay_e_pi0(unif)
    assert pd_rep.tau_e_pi0_yr == pytest.approx(7.216e34, rel=0.02, abs=0.0)
    assert pd_rep.hyper_k_status == "TESTABLE_BY_HYPER_K_10YR"
    assert pd_rep.A_SR > pd_rep.A_SL
    pd_yoo = compute_proton_decay_e_pi0(unif, lattice_preset="yoo_2022")
    assert pd_yoo.w0_lattice_gev2 == pytest.approx(0.151, rel=1e-12, abs=0.0)
    assert pd_yoo.tau_e_pi0_yr < pd_rep.tau_e_pi0_yr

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
    # must fail closed with NaN proton lifetime and a UNIFICATION_NOT_PHYSICAL status —
    # a distinct failure mode from a genuine Super-K exclusion on a finite lifetime.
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
        assert pd_bad.hyper_k_status == "UNIFICATION_NOT_PHYSICAL"

    # A NaN numerical input reaching the main path (NaN lattice w0) must surface as
    # NON_FINITE_TAU, not as EXCLUDED_BY_SUPER_K.
    pd_nan = compute_proton_decay_e_pi0(unif, w0_lattice_gev2=float("nan"))
    assert math.isnan(pd_nan.tau_e_pi0_yr)
    assert pd_nan.passes_super_k is False
    assert pd_nan.hyper_k_status == "NON_FINITE_TAU"


def test_two_stage_yukawa_unification_consistency_and_stage1_bidoublet_rge() -> None:
    from intertwiner.spin10_unification_proton import (
        compute_lr_stage1_betas,
        compute_ps_stage1_betas,
        run_two_stage_coupled_gut_to_ir_rg,
    )

    g_mz_target = (0.461425, 0.65184, 1.2143)
    # 1. Physical perturbative sub-M_I spectrum in PS_422 (M_I ~ 1.6e11 GeV):
    #    no RHN decoupling above M_I; Stage-1 + Stage-2 2-loop Yukawa feedback matches g_mz.
    boundary_ok = GUTYukawaBoundaryExport(
        bridge_hash="two_stage_consistency_ok",
        config_label="M1|NO|TypeI|PS_422",
        v_ew_gev=174.104,
        Y_u=np.diag([4.5e-6, 2.2e-3, 0.45]).astype(np.complex128),
        Y_d=np.diag([1.0e-5, 2.0e-4, 9.6e-3]).astype(np.complex128),
        Y_e=np.diag([2.9e-6, 6.0e-4, 1.03e-2]).astype(np.complex128),
        Y_nu=np.diag([1e-3, 2e-2, 0.35]).astype(np.complex128),
        M_R_gev=np.diag([1e9, 2e10, 1e11]).astype(np.complex128),
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.zeros((3, 3), dtype=np.complex128),
    )

    res = run_two_stage_coupled_gut_to_ir_rg(
        boundary_ok,
        chain="PS_422",
        include_sigma_15_2_2=False,
        g_mz=g_mz_target,
        loop_order=2,
        points_per_segment=24,
    )
    assert not res.coupled_rg.hit_landau_pole
    assert res.stage1_fR_perturbative and res.stage1_violation is None
    final_st = res.coupled_rg.final_state
    assert final_st.g1 == pytest.approx(g_mz_target[0], rel=0.0, abs=1e-4)
    assert final_st.g2 == pytest.approx(g_mz_target[1], rel=0.0, abs=1e-4)
    assert final_st.g3 == pytest.approx(g_mz_target[2], rel=0.0, abs=1e-4)

    # All 3 RHNs decouple strictly at or below M_I (never above M_I while SU(2)_R is unbroken)
    assert len(res.coupled_rg.thresholds) == 3
    assert all(ev.threshold_mu_gev <= res.unification.m_i_gev * (1.0 + 1e-9) for ev in res.coupled_rg.thresholds)
    assert all(ev.matching_continuity_err < 1e-12 for ev in res.coupled_rg.thresholds)

    # PS_422 without Sigma(15,2,2) strictly preserves SU(4)_C Yukawa unification (Y_u=Y_nu, Y_d=Y_e) above M_I
    for st in res.coupled_rg.states:
        if st.mu_gev >= res.unification.m_i_gev * (1.0 - 1e-9):
            np.testing.assert_allclose(st.Y_u, st.Y_nu, rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(st.Y_d, st.Y_e, rtol=1e-12, atol=1e-14)

    # 2. Unphysical M_R3 = 5e14 GeV >> M_I (~1.6e11 GeV) violates ||f_R||_2 <= sqrt(4*pi)
    boundary_nonpert = dataclasses.replace(
        boundary_ok, M_R_gev=np.diag([1e9, 2e10, 5e14]).astype(np.complex128)
    )
    res_np = run_two_stage_coupled_gut_to_ir_rg(
        boundary_nonpert, chain="PS_422", g_mz=g_mz_target, loop_order=2, points_per_segment=12
    )
    assert res_np.coupled_rg.hit_landau_pole is True
    assert res_np.stage1_fR_perturbative is False
    assert res_np.stage1_violation == "NON_PERTURBATIVE_FR_ABOVE_MI"
    with pytest.raises(ValueError, match="Non-perturbative Majorana Yukawa"):
        run_two_stage_coupled_gut_to_ir_rg(
            boundary_nonpert,
            chain="PS_422",
            g_mz=g_mz_target,
            loop_order=2,
            points_per_segment=12,
            strict_fR_perturbativity=True,
        )

    # 3. Exact U(3)_L x U(3)_R flavor covariance of Stage-1 LR and PS (with Sigma + Delta_L) RGEs
    rng = np.random.default_rng(2026)

    def _ru() -> np.ndarray:
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
        return q.astype(np.complex128)

    def _rc() -> np.ndarray:
        return (0.2 * (rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))).astype(np.complex128)

    def _rsym() -> np.ndarray:
        a = _rc()
        return 0.5 * (a + a.T)

    UL, UR = _ru(), _ru()
    y1, y2, y3, y4, fR, fL, wnu = _rc(), _rc(), _rc(), _rc(), _rsym(), _rsym(), _rsym()
    g_lr = np.array([0.8, 0.4, 0.35, 0.3], dtype=np.float64)
    b_lr = compute_lr_stage1_betas(g_lr, y1, y2, y3, y4, fR, fL, wnu, has_delta_l=True)
    b_lr_rot = compute_lr_stage1_betas(
        g_lr,
        UL.T @ y1 @ UR, UL.T @ y2 @ UR, UL.T @ y3 @ UR, UL.T @ y4 @ UR,
        UR.T @ fR @ UR, UL.T @ fL @ UL, UL.T @ wnu @ UL,
        has_delta_l=True,
    )
    for k in range(4):
        np.testing.assert_allclose(b_lr_rot[k], UL.T @ b_lr[k] @ UR, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(b_lr_rot[4], UR.T @ b_lr[4] @ UR, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(b_lr_rot[5], UL.T @ b_lr[5] @ UL, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(b_lr_rot[6], UL.T @ b_lr[6] @ UL, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(b_lr_rot[7], b_lr[7], rtol=1e-12, atol=1e-14)

    g_ps = np.array([0.7, 0.4, 0.38], dtype=np.float64)
    b_ps = compute_ps_stage1_betas(g_ps, y1, y2, y3, y4, fR, fL, wnu, has_sigma_15=True, has_delta_l=True)
    b_ps_rot = compute_ps_stage1_betas(
        g_ps,
        UL.T @ y1 @ UR, UL.T @ y2 @ UR, UL.T @ y3 @ UR, UL.T @ y4 @ UR,
        UR.T @ fR @ UR, UL.T @ fL @ UL, UL.T @ wnu @ UL,
        has_sigma_15=True,
        has_delta_l=True,
    )
    for k in range(4):
        np.testing.assert_allclose(b_ps_rot[k], UL.T @ b_ps[k] @ UR, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(b_ps_rot[4], UR.T @ b_ps[4] @ UR, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(b_ps_rot[5], UL.T @ b_ps[5] @ UL, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(b_ps_rot[6], UL.T @ b_ps[6] @ UL, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(b_ps_rot[7], b_ps[7], rtol=1e-12, atol=1e-14)

    # 4. Independent Machacek-Vaughn real-scalar contraction cross-check for LR complex bidoublet
    s2 = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    P_basis = []
    for r_i in range(2):
        for c_i in range(2):
            E = np.zeros((2, 2), dtype=np.complex128)
            E[r_i, c_i] = 1.0 / math.sqrt(2.0)
            P_basis.extend([E, 1j * E])
    nf = 3
    n_blk = 2 * nf
    Ys_mv = []
    for P in P_basis:
        Pt = s2 @ P.conj() @ s2
        B = np.kron(P, y1) + np.kron(Pt, y2)
        M = np.zeros((2 * n_blk, 2 * n_blk), dtype=np.complex128)
        M[:n_blk, n_blk:] = B
        M[n_blk:, :n_blk] = B.T
        Ys_mv.append(M)
    Y2F = sum(Y.conj().T @ Y for Y in Ys_mv)
    b0_mv = (
        0.5 * (Y2F.T @ Ys_mv[0] + Ys_mv[0] @ Y2F)
        + 2.0 * sum(Yb @ Ys_mv[0].conj().T @ Yb for Yb in Ys_mv)
        + sum(float(np.real(np.trace(Ys_mv[0] @ Yb.conj().T))) * Yb for Yb in Ys_mv)
    )
    by1_mv = (b0_mv[:nf, n_blk : n_blk + nf] * math.sqrt(2.0)) / (16.0 * (math.pi ** 2))
    # Compare with LR lepton-only zero-gauge zero-fR beta (Nc=1 color)
    _, _, dYl1_lr, _, _, _, _, _ = compute_lr_stage1_betas(
        np.zeros(4), np.zeros((3, 3), dtype=np.complex128), np.zeros((3, 3), dtype=np.complex128),
        y1, y2, np.zeros((3, 3), dtype=np.complex128), np.zeros((3, 3), dtype=np.complex128),
        np.zeros((3, 3), dtype=np.complex128), has_delta_l=False,
    )
    np.testing.assert_allclose(dYl1_lr, by1_mv, rtol=1e-13, atol=1e-15)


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

    # Non-finite sum(m_nu)/m_bb from the RG observables path must be reported as
    # NON_FINITE_* statuses — distinct from BELOW_OSCILLATION_FLOOR / KLZ exclusion.
    from intertwiner.rg_gauge_yukawa.models import CoupledRGResult, CoupledRGState

    st = CoupledRGState(
        scale_log_mu=math.log(91.1876), g1=0.5, g2=0.5, g3=0.5, lam=0.1,
        Y_u=np.zeros((3, 3), dtype=np.complex128), Y_d=np.zeros((3, 3), dtype=np.complex128),
        Y_e=np.zeros((3, 3), dtype=np.complex128), Y_nu=np.zeros((3, 0), dtype=np.complex128),
        M_R=np.zeros((0, 0), dtype=np.complex128), W_nu=np.zeros((3, 3), dtype=np.complex128),
    )
    rg_nan = CoupledRGResult(
        loop_order=2,
        t_grid=np.array([math.log(91.1876)]),
        states=(st,),
        thresholds=(),
        final_state=st,
        final_observables={
            "m_nu_ev": [float("nan"), float("nan"), float("nan")],
            "m_betabeta_ev": float("nan"),
            "ordering": "NO",
        },
        hit_landau_pole=False,
    )
    cosmo_nan = evaluate_cosmology_and_0nubb(b_sub, rg_result=rg_nan, ordering="NO")
    assert math.isnan(cosmo_nan.sum_m_nu_ev)
    assert cosmo_nan.sum_mnu_status == "NON_FINITE_SUM_MNU"
    assert cosmo_nan.zero_nubb_status == "NON_FINITE_M_BB"
    assert not cosmo_nan.passes_desi_dr2_lcdm
    assert not cosmo_nan.passes_kamland_zen_conservative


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


def test_n2_leptogenesis_m1_scale_bdp_dl2_nnrr_delta_loop_and_expm() -> None:
    """N2.2: mu=M_1^+ evaluation, BDP Delta L=2 washout, exact NNRR C_mat, Hambye-Senjanovic loop, expm N_2."""
    from scipy.linalg import expm

    from intertwiner.rg_gauge_yukawa import run_coupled_gut_to_ir_rg
    from intertwiner.spin10_leptogenesis_cosmo.cp_asymmetry import _hambye_senjanovic_delta_loop
    from intertwiner.spin10_leptogenesis_cosmo.leptogenesis import _regime_projection

    # 1. Exact NNRR / Fong-Nardi-Riotto spectator washout matrices C = C_ell + (1/2) C_phi
    dummy_e = {"e": 1e-6, "mu": 1e-6, "tau": 1e-6}
    dummy_k = {"e": 1.0, "mu": 1.0, "tau": 1.0}
    _, _, _, c1 = _regime_projection("1_flavor", dummy_e, dummy_k, include_higgs_asymmetry=True)
    _, _, _, c2 = _regime_projection("2_flavor", dummy_e, dummy_k, include_higgs_asymmetry=True)
    _, _, _, c3 = _regime_projection("3_flavor", dummy_e, dummy_k, include_higgs_asymmetry=True)
    assert float(c1[0, 0]) == pytest.approx(4.0 / 3.0, rel=1e-12, abs=0.0)
    np.testing.assert_allclose(np.diag(c2), [499.0 / 589.0, 502.0 / 589.0], rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(
        np.diag(c3), [339.0 / 358.0, 422.0 / 537.0, 422.0 / 537.0], rtol=1e-12, atol=0.0
    )

    # 2. BDP Delta L = 2 washout suppression at high M_1 = 3e14 GeV and quasi-degenerate m_1 = 0.2 eV
    eps_1f = np.array([1e-6], dtype=np.float64)
    K_1f = np.array([10.0], dtype=np.float64)
    C_1f = np.array([[4.0 / 3.0]], dtype=np.float64)
    n_lo, _ = _solve_flavored_boltzmann_ode(
        eps_1f, K_1f, C_1f, M_1_gev=1e10, m_nu_light_ev=(0.001, 0.009, 0.050)
    )
    n_hi_m1, _ = _solve_flavored_boltzmann_ode(
        eps_1f, K_1f, C_1f, M_1_gev=3e14, m_nu_light_ev=(0.001, 0.009, 0.050)
    )
    n_qd_nu, _ = _solve_flavored_boltzmann_ode(
        eps_1f, K_1f, C_1f, M_1_gev=1e14, m_nu_light_ev=(0.20, 0.20, 0.21)
    )
    assert abs(float(n_hi_m1[0])) < 0.7 * abs(float(n_lo[0]))
    assert abs(float(n_qd_nu[0])) < 0.1 * abs(float(n_lo[0]))

    # Delta L = 1 scatterings (with CPT-unitary source eps*(D+S) + washout W_ID+W_S, NNRR 2007 / FNR 2012)
    # strictly enhance initial_abundance="zero" efficiency at K = 1e-3 while preserving O(K^2) scaling
    n_z0_no_s, _ = _solve_flavored_boltzmann_ode(
        eps_1f, np.array([1e-3]), np.array([[1.0]]), initial_abundance="zero", include_scatterings=False
    )
    n_z0_with_s, _ = _solve_flavored_boltzmann_ode(
        eps_1f, np.array([1e-3]), np.array([[1.0]]), initial_abundance="zero", include_scatterings=True
    )
    assert abs(float(n_z0_with_s[0])) > 1.15 * abs(float(n_z0_no_s[0]))

    # 3. Exact Hambye-Senjanovic Type-II Delta_L loop function (EFT limit & heavy-N_1 decay)
    assert _hambye_senjanovic_delta_loop(1e8) == pytest.approx(1.0, rel=1e-7, abs=0.0)
    assert _hambye_senjanovic_delta_loop(1e-2) == pytest.approx(2e-2 * (1.0 - 1e-2 * math.log(101.0)), rel=1e-12)
    Y_e = np.diag([2.9e-6, 6.0e-4, 1.03e-2]).astype(np.complex128)
    Y_nu = np.array(
        [
            [0.003 * np.exp(0.7j), 0.01 * np.exp(-0.5j), 0.03],
            [0.005 * np.exp(-1.1j), 0.02 * np.exp(0.9j), 0.09],
            [0.008 * np.exp(0.4j), 0.03 * np.exp(-0.3j), 0.20],
        ],
        dtype=np.complex128,
    )
    M_R_hier = np.diag([1.0e10, 1.0e12, 5.0e16]).astype(np.complex128)
    M_L_t2 = np.array([[1e-11, 2e-11j, 0.0], [2e-11j, 3e-11, 1e-11], [0.0, 1e-11, 4e-11]], dtype=np.complex128)
    cp_eft = compute_flavored_cp_asymmetries(Y_e, Y_nu, M_R_hier, M_L_gev=M_L_t2, m_delta_l_gev=None)
    cp_heavy_dl = compute_flavored_cp_asymmetries(Y_e, Y_nu, M_R_hier, M_L_gev=M_L_t2, m_delta_l_gev=1e14)
    cp_light_dl = compute_flavored_cp_asymmetries(Y_e, Y_nu, M_R_hier, M_L_gev=M_L_t2, m_delta_l_gev=2e9)
    assert cp_heavy_dl.type_ii_eft_valid is True
    assert cp_light_dl.type_ii_eft_valid is False
    assert cp_heavy_dl.eps_1_total == pytest.approx(cp_eft.eps_1_total, rel=1e-4, abs=0.0)
    assert abs(cp_light_dl.eps_1_total - compute_flavored_cp_asymmetries(Y_e, Y_nu, M_R_hier).eps_1_total) < (
        0.2 * abs(cp_eft.eps_1_total - compute_flavored_cp_asymmetries(Y_e, Y_nu, M_R_hier).eps_1_total)
    )

    # 4. mu = M_1^+ RG evaluation even when M_3 > M_GUT (zero 3-RHN states in rg_result)
    b_m3_gt_gut = GUTYukawaBoundaryExport(
        bridge_hash="n2_m1_scale",
        config_label="M1|NO|TypeI",
        v_ew_gev=174.104,
        Y_u=np.diag([4.5e-6, 2.2e-3, 0.45]).astype(np.complex128),
        Y_d=np.diag([1.0e-5, 2.0e-4, 9.6e-3]).astype(np.complex128),
        Y_e=Y_e,
        Y_nu=Y_nu,
        M_R_gev=M_R_hier,  # M_3 = 5e16 > mu_gut = 2e16 => decoupled at M_GUT!
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.diag([0.001, 0.009, 0.050]).astype(np.complex128),
    )
    rg = run_coupled_gut_to_ir_rg(b_m3_gt_gut, mu_gut_gev=2.0e16, loop_order=1, points_per_segment=15)
    assert all(s.n_active_rhn < 3 for s in rg.states)
    rep_rg = evaluate_flavored_leptogenesis(b_m3_gt_gut, rg_result=rg, solver_mode="analytic_bdp")
    # Evaluation scale must track M_1^+ (~1e10 GeV), never falling back to 2e16 GeV
    assert 0.5 * rep_rg.cp_report.m_R_gev[0] <= rep_rg.evaluation_scale_gev <= 5.0 * rep_rg.cp_report.m_R_gev[0]
    assert rep_rg.evaluation_scale_gev < 1e12

    # 5. N_2 matrix-exponential attenuation matches scipy.linalg.expm at moderate K_1 ~ O(1)
    Y_nu_mod = np.array(
        [
            [2.0e-4 * np.exp(0.7j), 0.012 * np.exp(-0.5j), 0.04],
            [3.0e-4 * np.exp(-1.1j), 0.025 * np.exp(0.9j), 0.12],
            [4.0e-4 * np.exp(0.4j), 0.035 * np.exp(-0.3j), 0.25],
        ],
        dtype=np.complex128,
    )
    b_n2 = dataclasses.replace(
        b_m3_gt_gut,
        Y_nu=Y_nu_mod,
        M_R_gev=np.diag([2.0e8, 5.0e8, 5.0e13]).astype(np.complex128),
    )
    rep_n2 = evaluate_flavored_leptogenesis(
        b_n2, regime_override="3_flavor", solver_mode="analytic_bdp", include_higgs_asymmetry=True
    )
    cp_n2 = rep_n2.cp_report
    # M_2 = 5e8 -> reg_2 == "3_flavor", sep_factor = (5e8 - 2e8)/(4e8) = 0.75
    sep = (cp_n2.m_R_gev[1] - cp_n2.m_R_gev[0]) / (2.0 * cp_n2.m_R_gev[0])
    k1_3 = np.array([cp_n2.K_1_by_flavor[f] for f in ("e", "mu", "tau")], dtype=np.float64)
    k2_3 = np.array([cp_n2.K_2_by_flavor[f] for f in ("e", "mu", "tau")], dtype=np.float64)
    eps2_3 = np.array([cp_n2.eps_2_by_flavor[f] for f in ("e", "mu", "tau")], dtype=np.float64)
    k2_eff = k2_3 + (1.0 - sep) * k1_3
    n2_raw = np.array([-eps2_3[a] * _bdp_efficiency_analytic(abs(c3[a, a]) * k2_eff[a]) for a in range(3)])
    expected_expm_eta = ETA_B_CONVERSION * float(np.sum(expm(-sep * (3.0 * math.pi / 8.0) * np.diag(k1_3) @ c3) @ n2_raw))
    assert rep_n2.eta_B_n2_est == pytest.approx(expected_expm_eta, rel=1e-11, abs=1e-30)


def test_leptogenesis_report_arithmetic_and_nonfinite_sanitize() -> None:
    import json

    from intertwiner._shared import sanitize_json

    eye3 = np.eye(3, dtype=np.complex128)
    boundary = GUTYukawaBoundaryExport(
        bridge_hash="0" * 64,
        config_label="reg_test",
        v_ew_gev=174.0,
        Y_u=0.01 * eye3,
        Y_d=0.02 * eye3,
        Y_e=0.03 * eye3,
        Y_nu=0.05 * eye3,
        M_R_gev=np.diag([1e10, 1e12, 1e14]).astype(np.complex128),
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=1e-2 * eye3,
    )
    lep = evaluate_flavored_leptogenesis(boundary, include_n2_contribution=True)
    assert math.isfinite(lep.eta_B_total)
    assert lep.eta_B_total == pytest.approx(lep.eta_B_n1 + lep.eta_B_n2_est, rel=1e-12, abs=1e-30)
    assert lep.eta_B_ratio == pytest.approx(lep.eta_B_total / lep.eta_B_obs, rel=1e-12, abs=1e-12)

    # Non-finite stall telemetry sanitization must never emit NaN/Infinity into JSON
    sanitized = sanitize_json({"chi2_gut": float("nan"), "chi2_mz": float("inf"), "step": 5})
    dumped = json.dumps(sanitized, allow_nan=False)
    assert json.loads(dumped) == {"chi2_gut": None, "chi2_mz": None, "step": 5}


def test_weinberg_hall_threshold_dynkin_completeness_and_fail_closed_validation() -> None:
    from fractions import Fraction

    from intertwiner.spin10_unification_proton import (
        HeavyThresholdSpec,
        ProductMultiplet,
        compute_weinberg_hall_shifts,
        list_heavy_gut_scalars,
        list_heavy_mi_scalars,
        su_irrep,
    )
    from intertwiner.spin10_unification_proton.thresholds import _multiplet_db1

    # Exact SO(10) -> PS_422 Dynkin-index completeness check for 10_C + 126_C + 120_C + 210_R:
    #   Delta b(complete SO(10) rep R) = kappa_R * T_SO10(R) is identical across (SU4_C, SU2_L, SU2_R):
    #     (1/3)*(1 + 35 + 28) + (1/6)*56 = 64/3 + 28/3 = 92/3
    heavy_ps = list_heavy_gut_scalars("PS_422", include_sigma_15_2_2=True, higgs_sector="minimal_210_126_10_120")
    light_and_goldstone_ps = (
        ProductMultiplet("Phi_122", "complex_scalar", (su_irrep(4, "singlet"), su_irrep(2, "fund"), su_irrep(2, "fund")), 1),
        ProductMultiplet("Delta_R", "complex_scalar", (su_irrep(4, "sym2"), su_irrep(2, "singlet"), su_irrep(2, "sym2")), 1),
        ProductMultiplet("Sigma_1522", "complex_scalar", (su_irrep(4, "adj"), su_irrep(2, "fund"), su_irrep(2, "fund")), 1),
        ProductMultiplet("Gold_622", "real_scalar", (su_irrep(4, "asym2"), su_irrep(2, "fund"), su_irrep(2, "fund")), 1),
    )
    tot_db_ps = [Fraction(0, 1)] * 3
    for m in heavy_ps + light_and_goldstone_ps:
        db = _multiplet_db1(m)
        for i in range(3):
            tot_db_ps[i] += db[i]
    assert tot_db_ps == [Fraction(92, 3), Fraction(92, 3), Fraction(92, 3)]

    # Same completeness check for 54_R sector: (1/3)*(1 + 35 + 28) + (1/6)*12 = 64/3 + 6/3 = 70/3
    heavy_ps54 = list_heavy_gut_scalars("PS_422", include_sigma_15_2_2=True, higgs_sector="minimal_54_126_10_120")
    tot_db_54 = [Fraction(0, 1)] * 3
    for m in heavy_ps54 + light_and_goldstone_ps:
        db = _multiplet_db1(m)
        for i in range(3):
            tot_db_54[i] += db[i]
    assert tot_db_54 == [Fraction(70, 3), Fraction(70, 3), Fraction(70, 3)]

    # Zero-threshold default returns exact zeros
    ts_g, ts_i = compute_weinberg_hall_shifts("PS_422", HeavyThresholdSpec(eta_budget=0.0), include_sigma_15_2_2=True)
    assert ts_g == (0.0, 0.0, 0.0)
    assert ts_i == (0.0, 0.0, 0.0)
    assert len(list_heavy_mi_scalars("PS_422", include_sigma_15_2_2=True)) >= 10
    assert len(list_heavy_mi_scalars("LR_3221", include_sigma_15_2_2=False)) == 2

    # Fail-closed validation: budget overshoot, NaN, negative budget, unknown multiplet
    with pytest.raises(ValueError, match="violates budget"):
        compute_weinberg_hall_shifts(
            "PS_422",
            HeavyThresholdSpec(eta_budget=0.5, eta_gut_by_multiplet=(("H210_1531", 0.6),)),
        )
    with pytest.raises(ValueError, match="violates budget"):
        compute_weinberg_hall_shifts(
            "PS_422",
            HeavyThresholdSpec(eta_budget=1.0, eta_gut_by_multiplet=(("H210_1531", float("nan")),)),
        )
    with pytest.raises(ValueError, match="Unknown M_GUT heavy scalar multiplet"):
        compute_weinberg_hall_shifts(
            "PS_422",
            HeavyThresholdSpec(eta_budget=1.0, eta_gut_by_multiplet=(("FAKE_SCALAR", 0.2),)),
        )


def test_weinberg_hall_envelope_lifts_mi_and_preserves_coupled_mz_gauge_matching() -> None:
    from intertwiner.spin10_unification_proton import (
        HYPER_K_10YR_TAU_E_PI0_YR,
        SUPER_K_TAU_E_PI0_YR,
        build_unification_proton_bridge_checks,
        run_two_stage_coupled_gut_to_ir_rg,
        solve_optimal_threshold_envelope,
    )

    for chain, sig15 in (("PS_422", True), ("LR_3221", False)):
        env0 = solve_optimal_threshold_envelope(chain, eta_budget=0.0, include_sigma_15_2_2=sig15)
        env05 = solve_optimal_threshold_envelope(
            chain, eta_budget=0.5, include_sigma_15_2_2=sig15, enforce_hyper_k_10yr=True
        )
        env16 = solve_optimal_threshold_envelope(chain, eta_budget=1.6, include_sigma_15_2_2=sig15)
        assert env0.spec.max_abs_eta_used() == pytest.approx(0.0)
        assert env05.spec.is_within_budget()
        assert env16.spec.is_within_budget()
        assert env05.unification.is_hierarchy_physical
        assert env16.unification.is_hierarchy_physical
        assert env05.stage1_mr3_cap_gev > 2.0e12
        assert env16.unification.log10_m_i_gev >= env05.unification.log10_m_i_gev
        assert env05.log10_tau_p_yr >= math.log10(HYPER_K_10YR_TAU_E_PI0_YR)
        assert env16.log10_tau_p_yr >= math.log10(SUPER_K_TAU_E_PI0_YR)

    # Coupled 2-loop RG with M_R3 = 3e12 GeV: fails at eta=0.0 on PS_422, passes at eta=0.5 with exact g_mz match
    eye3 = np.eye(3, dtype=np.complex128)
    boundary = GUTYukawaBoundaryExport(
        bridge_hash="a" * 64,
        config_label="threshold_test",
        v_ew_gev=174.104,
        Y_u=np.diag([2.8e-6, 1.4e-3, 0.405]).astype(np.complex128),
        Y_d=np.diag([6.5e-6, 1.3e-4, 5.7e-3]).astype(np.complex128),
        Y_e=np.diag([2.8e-6, 6.0e-4, 1.0e-2]).astype(np.complex128),
        Y_nu=np.diag([1e-4, 1e-3, 0.05]).astype(np.complex128),
        M_R_gev=np.diag([3e9, 3e10, 3e12]).astype(np.complex128),
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=0.01 * eye3,
    )
    g_mz_tgt = (0.461425, 0.65184, 1.2143)
    res_zero = run_two_stage_coupled_gut_to_ir_rg(
        boundary, chain="PS_422", include_sigma_15_2_2=True, g_mz=g_mz_tgt,
        loop_order=2, points_per_segment=12, threshold_eta_budget=0.0,
    )
    assert res_zero.stage1_fR_perturbative is False
    assert res_zero.stage1_violation == "NON_PERTURBATIVE_FR_ABOVE_MI"

    res_thr = run_two_stage_coupled_gut_to_ir_rg(
        boundary, chain="PS_422", include_sigma_15_2_2=True, g_mz=g_mz_tgt,
        loop_order=2, points_per_segment=12, threshold_eta_budget=0.5,
    )
    assert res_thr.stage1_fR_perturbative is True
    assert res_thr.coupled_rg.hit_landau_pole is False
    assert res_thr.stage1_violation is None
    assert res_thr.threshold_eta_budget == pytest.approx(0.5)
    assert 0.0 < res_thr.threshold_eta_max_used <= 0.5 + 1e-9
    st_ir = res_thr.coupled_rg.final_state
    np.testing.assert_allclose((st_ir.g1, st_ir.g2, st_ir.g3), g_mz_tgt, rtol=2e-4, atol=1e-4)

    # Bridge check fails closed when threshold_eta_max_used exceeds budget
    chks_ok, syms_ok = build_unification_proton_bridge_checks(
        res_thr.unification, res_thr.proton_decay,
        threshold_eta_budget=0.5, threshold_eta_max_used=res_thr.threshold_eta_max_used,
    )
    assert any(c.source_op == "unification_threshold_eta_budget_gate" and c.exact_symbolic_match for c in chks_ok)
    assert "Unification_Threshold_Eta_Budget" in syms_ok
    chks_bad, _ = build_unification_proton_bridge_checks(
        res_thr.unification, res_thr.proton_decay,
        threshold_eta_budget=0.5, threshold_eta_max_used=0.8,
    )
    assert any(
        c.source_op == "unification_threshold_eta_budget_gate" and not c.exact_symbolic_match
        for c in chks_bad
    )


def test_cli_threshold_eta_and_stale_flow_prior_mr3_gating(tmp_path: Path) -> None:
    import torch

    from intertwiner.cli.args import build_parser
    from intertwiner.clifford_yukawa_generator import (
        CONDITION_DIM,
        ConditionalYukawaFlowPrior,
        TextureParameterCodec,
    )
    from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
    from intertwiner.spin10_yukawa_blackboard.shooting_helpers import load_gated_flow_prior
    from intertwiner.spin10_yukawa_observables import DifferentiableSpin10MassExtractor
    from intertwiner.spin10_yukawa_optimizer import OptimizerConfig
    from intertwiner.training_generators_base import (
        ContentAddressedCheckpointStore,
        CurriculumState,
    )

    parser = build_parser()
    assert parser.parse_args(["search"]).threshold_eta == pytest.approx(0.0)
    assert parser.parse_args(["search", "--threshold-eta", "0.8"]).threshold_eta == pytest.approx(0.8)

    dev = torch.device("cpu")
    ex = DifferentiableSpin10MassExtractor(Spin10YukawaBasis(device=dev))
    cfg = OptimizerConfig(mode="M3_10_126_120_scpv", ordering="NO", include_type_ii=False)
    codec = TextureParameterCodec(ex, mode=cfg.mode, include_type_ii=cfg.include_type_ii)
    flow = ConditionalYukawaFlowPrior(theta_dim=codec.dim, cond_dim=CONDITION_DIM, hidden_dim=32, n_layers=2)
    store = ContentAddressedCheckpointStore(tmp_path)
    arch = {"theta_dim": codec.dim, "cond_dim": CONDITION_DIM, "hidden_dim": 32, "n_layers": 2}

    # 1. Legacy checkpoint without val_NO_median_log10_mr3 is skipped under tight cap (1.54e11)
    #    but still allowed when target_max_mr3_gev >= 1e14.
    store.save(
        flow,
        model_family="yukawa_flow_M3_10_126_120_scpv_t1",
        producer_module="bridge_opt",
        step=10,
        metrics={"num_positive_replays_NO": 20.0, "val_NO_best_chi2": 10.0, "val_NO_random_best_chi2": 100.0},
        curriculum=CurriculumState(stage=1, steps_completed=10),
        arch_config=arch,
    )
    loaded_tight, _ = load_gated_flow_prior(tmp_path, ex, cfg, dev, target_max_mr3_gev=1.54e11)
    loaded_wide, _ = load_gated_flow_prior(tmp_path, ex, cfg, dev, target_max_mr3_gev=1e15)
    assert loaded_tight is None
    assert loaded_wide is not None

    # 2. Fresh checkpoint trained inside the tight cap (median_log10_mr3 = 11.0 <= 11.19 + 0.15) loads cleanly
    store.save(
        flow,
        model_family="yukawa_flow_M3_10_126_120_scpv_t1",
        producer_module="bridge_opt",
        step=20,
        metrics={
            "num_positive_replays_NO": 20.0,
            "val_NO_best_chi2": 10.0,
            "val_NO_random_best_chi2": 100.0,
            "val_NO_median_log10_mr3": 11.0,
        },
        curriculum=CurriculumState(stage=1, steps_completed=20),
        arch_config=arch,
    )
    loaded_fresh, _ = load_gated_flow_prior(tmp_path, ex, cfg, dev, target_max_mr3_gev=1.54e11)
    assert loaded_fresh is not None
    loaded_lr_too_tight, _ = load_gated_flow_prior(tmp_path, ex, cfg, dev, target_max_mr3_gev=1.92e10)
    assert loaded_lr_too_tight is None


def test_safe_alpha_inv_preserves_sign_across_landau_pole() -> None:
    from intertwiner.spin10_unification_proton.models import _safe_alpha_inv

    out = _safe_alpha_inv(np.array([-1e-13, 1e-13, 40.0, -0.0]))
    # A negative alpha_inv (coupling past a Landau pole) must stay negative, never flip to +1e-6.
    assert out[0] == -1e-6
    assert out[1] == 1e-6
    assert out[2] == 40.0
    assert out[3] == -1e-6


def test_cp3_fail_closed_landau_cosmo_provenance_and_n2_ode_diagnostic(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import inspect
    from fractions import Fraction

    from intertwiner.blackboard_dashboard.offline_collector import collect_offline_blob_snapshot
    from intertwiner.off_blackboard_store import LocalArtifactStore
    from intertwiner.rg_gauge_yukawa import extract_low_energy_observables
    from intertwiner.rg_gauge_yukawa.models import CoupledRGResult, CoupledRGState
    from intertwiner.rg_gauge_yukawa_blackboard import (
        extract_ordered_observables,
        verify_gut_boundary_at_mz,
    )
    from intertwiner.spin10_leptogenesis_cosmo.cp_asymmetry import extract_rg_cp_report
    from intertwiner.spin10_unification_proton import (
        build_ps422_1loop_unification_bridge,
        run_two_stage_coupled_gut_to_ir_rg,
        solve_two_stage_unification,
    )
    from intertwiner.spin10_unification_proton.models import ProductMultiplet, su_irrep
    from intertwiner.spin10_unification_proton.stage1_rge import match_gut_boundary_to_stage1
    from intertwiner.spin10_unification_proton.thresholds import _multiplet_db1

    # RFR-1.3: un-evolved M_L_gev parameter removed from low-energy observable extractors
    assert "M_L_gev" not in inspect.signature(extract_low_energy_observables).parameters
    assert "M_L_gev" not in inspect.signature(extract_ordered_observables).parameters

    # MN-R1: solve_two_stage_unification validates tol and uses tol (not hardcoded 1e-6)
    with pytest.raises(ValueError, match="tolerance must be finite and positive"):
        solve_two_stage_unification("PS_422", tol=0.0)
    unif_zero_iters = solve_two_stage_unification("PS_422", max_newton_iters=0, tol=1e-11)
    assert unif_zero_iters.residual_norm > 1e-11
    assert unif_zero_iters.converged is False
    assert unif_zero_iters.is_hierarchy_physical is False

    # MN-R3: _multiplet_db1 assigns exact 2/3 for weyl_fermion and rejects unknown kinds
    m_weyl = ProductMultiplet("Q_L", "weyl_fermion", (su_irrep(3, "fund"), su_irrep(2, "fund")), 1)
    db_weyl = _multiplet_db1(m_weyl)
    assert db_weyl == (Fraction(2, 3), Fraction(1, 1))
    m_bad = ProductMultiplet("bad", "vector_boson", (su_irrep(3, "fund"),), 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported ProductMultiplet.field_kind"):
        _multiplet_db1(m_bad)

    # MN-R4: ps422 1-loop bridge checks verify exact symbolic substitution
    br_ps = build_ps422_1loop_unification_bridge("a" * 64, target_hash="b" * 64)
    assert all(c.exact_symbolic_match and c.discrepancy_norm == 0.0 for c in br_ps.commuting_checks)

    # Setup realistic boundary with distinct Y_u != Y_nu and Type-II M_L
    Y_e = np.diag([2.9e-6, 6.0e-4, 1.03e-2]).astype(np.complex128)
    Y_u = np.diag([1e-5, 5e-3, 0.55]).astype(np.complex128)
    Y_d = np.diag([2e-5, 4e-4, 1.2e-2]).astype(np.complex128)
    Y_nu = np.array(
        [
            [0.002 * np.exp(0.7j), 0.015 * np.exp(-0.5j), 0.04],
            [0.006 * np.exp(-1.1j), 0.030 * np.exp(0.9j), 0.18],
            [0.011 * np.exp(0.4j), 0.045 * np.exp(-0.3j), 0.42],
        ],
        dtype=np.complex128,
    )
    M_R = np.diag([2.0e8, 5.0e10, 5.0e13]).astype(np.complex128)
    M_L = np.diag([1e-12, 5e-12, 2e-11]).astype(np.complex128)
    boundary = GUTYukawaBoundaryExport(
        bridge_hash="c" * 64,
        config_label="M3|NO|TypeI+II",
        v_ew_gev=174.104,
        Y_u=Y_u,
        Y_d=Y_d,
        Y_e=Y_e,
        Y_nu=Y_nu,
        M_R_gev=M_R,
        M_L_gev=M_L,
        M_nu_light_ev=np.diag([0.001, 0.009, 0.050]).astype(np.complex128),
    )

    # MN-R5: Stage-1 matching without Sigma(15,2,2) records & warns on nonzero projection residual
    caplog.clear()
    with caplog.at_level("WARNING"):
        st1_no_sig, _, _ = match_gut_boundary_to_stage1(
            boundary, "PS_422", alpha_inv_int_gut=np.full(3, 40.0), t_gut=36.0,
            v_R_gev=1e14, complex_bidoublet=True, include_sigma_15_2_2=False,
        )
    assert st1_no_sig.gut_projection_residual > 0.1
    assert "projected away tree-level Yukawa splitting" in caplog.text
    st1_with_sig, _, _ = match_gut_boundary_to_stage1(
        boundary, "PS_422", alpha_inv_int_gut=np.full(3, 40.0), t_gut=36.0,
        v_R_gev=1e14, complex_bidoublet=True, include_sigma_15_2_2=True,
    )
    assert st1_with_sig.gut_projection_residual == pytest.approx(0.0, abs=1e-12)

    # MJ-2: N_2 ODE diagnostic populated under boltzmann_ode; analytic_bdp fails certification gate
    lepto_ode = evaluate_flavored_leptogenesis(boundary, solver_mode="boltzmann_ode")
    assert lepto_ode.eta_B_n2_ode_diagnostic is not None
    assert math.isfinite(lepto_ode.eta_B_n2_ode_diagnostic)
    lepto_bdp = evaluate_flavored_leptogenesis(boundary, solver_mode="analytic_bdp")
    assert lepto_bdp.eta_B_n2_ode_diagnostic is None

    cosmo_uv_t2 = evaluate_cosmology_and_0nubb(boundary, ordering="NO")
    assert cosmo_uv_t2.from_rg_evolution is False
    assert cosmo_uv_t2.has_unevolved_type_ii is True
    chks_bdp, _ = build_leptogenesis_cosmo_bridge_checks(lepto_bdp, cosmo_uv_t2)
    failed_bdp = {c.source_op for c in chks_bdp if not c.exact_symbolic_match}
    assert "leptogenesis_boltzmann_ode_solver_gate" in failed_bdp
    assert "cosmo_type_ii_rg_evolution_gate" in failed_bdp

    # MJ-3 & MJ-4: Landau-pole RG trajectory refused across leptogenesis, cp_asymmetry, cosmo, offline_collector
    st_uv = CoupledRGState(
        scale_log_mu=math.log(1e15), g1=0.5, g2=0.5, g3=0.5, lam=0.1,
        Y_u=Y_u, Y_d=Y_d, Y_e=Y_e, Y_nu=Y_nu, M_R=M_R, W_nu=-M_L / (174.104**2),
    )
    rg_landau = CoupledRGResult(
        loop_order=2, t_grid=np.array([math.log(1e15)]), states=(st_uv,),
        thresholds=(), final_state=st_uv, final_observables={}, hit_landau_pole=True,
    )
    with pytest.raises(ValueError, match="Landau pole"):
        evaluate_flavored_leptogenesis(boundary, rg_result=rg_landau)
    with pytest.raises(ValueError, match="Landau pole"):
        extract_rg_cp_report(boundary, rg_landau, m_nu_ev_ref=None, m_delta_l_gev=None)
    with pytest.raises(ValueError, match="Landau pole"):
        evaluate_cosmology_and_0nubb(boundary, rg_result=rg_landau)

    # MJ-4: incomplete rg_result (missing m_nu_ev) refuses silent UV fallback
    rg_incomplete = dataclasses.replace(rg_landau, hit_landau_pole=False, final_observables={})
    with pytest.raises(ValueError, match="missing required IR neutrino observables"):
        evaluate_cosmology_and_0nubb(boundary, rg_result=rg_incomplete)

    # MJ-3 in offline_collector: Landau RG blob does not crash or fabricate IR metrics
    blob_dir = tmp_path / "blobs"
    store = LocalArtifactStore(blob_dir)
    store.put_coupled_rg_result(rg_landau)
    snap = collect_offline_blob_snapshot(blob_dir)
    assert len(snap.no_fits) == 1
    assert snap.no_fits[0].epistemic_state == "OFFLINE_RG_LANDAU"
    assert snap.no_fits[0].chi2_mz is None
    assert snap.no_fits[0].eta_b_x1e10 is None

    # MJ-5: Aborted two-stage RG emits empty final_observables and verifier omits RG_IR_* symbols
    res_np = run_two_stage_coupled_gut_to_ir_rg(
        boundary, chain="PS_422", loop_order=2, points_per_segment=8
    )
    assert res_np.coupled_rg.hit_landau_pole is True
    assert res_np.coupled_rg.final_observables == {}
    rt_np = verify_gut_boundary_at_mz(
        boundary,
        intermediate_chain="PS_422",
        loop_order=2,
        points_per_segment=8,
    )
    assert rt_np.rg_result.hit_landau_pole is True
    assert math.isnan(rt_np.chi2_mz_total)
    assert rt_np.accepted is False
    assert not any(k.startswith("RG_IR_") for k in rt_np.bridge.symbol_dictionary)
    assert any(
        c.source_op == "coupled_rg_no_landau_pole" and not c.exact_symbolic_match
        for c in rt_np.bridge.commuting_checks
    )


def test_cp6_discrepancy_norm_unmasking_and_zero_on_fail_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    import dataclasses
    from types import SimpleNamespace

    import intertwiner.spin10_yukawa_blackboard.models as yk_models
    from intertwiner.rg_gauge_yukawa_blackboard.verifier import verify_gut_boundary_at_mz
    from intertwiner.spin10_leptogenesis_cosmo import (
        build_leptogenesis_cosmo_bridge_checks,
        evaluate_cosmology_and_0nubb,
        evaluate_flavored_leptogenesis,
    )
    from intertwiner.spin10_unification_proton import (
        build_unification_proton_bridge_checks,
        compute_proton_decay_e_pi0,
        solve_two_stage_unification,
    )
    from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport
    from intertwiner.spin10_yukawa_blackboard.models import (
        YukawaAcceptanceGates,
        package_yukawa_fit_as_bridge,
    )

    # 1. spin10_unification_proton: residual_norm unmasked even when converged=True
    unif = solve_two_stage_unification(chain="PS_422", loop_order=2)
    assert unif.converged and unif.residual_norm > 0.0
    pdecay = compute_proton_decay_e_pi0(unif)
    u_chks, _ = build_unification_proton_bridge_checks(unif, pdecay)
    conv_chk = next(c for c in u_chks if c.source_op == "unification_two_stage_convergence")
    assert conv_chk.exact_symbolic_match is True
    assert conv_chk.discrepancy_norm == unif.residual_norm

    # 2. cosmo.py: eta_B_total == 0.0 yields strictly positive sign-gate discrepancy_norm
    eye3 = np.eye(3, dtype=np.complex128)
    boundary = GUTYukawaBoundaryExport(
        bridge_hash="a" * 64, config_label="c", v_ew_gev=174.104,
        Y_u=0.5 * eye3, Y_d=0.1 * eye3, Y_e=0.1 * eye3, Y_nu=0.2 * eye3,
        M_R_gev=np.diag([1e10, 1e11, 1e12]).astype(np.complex128),
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.diag([0.001, 0.009, 0.050]).astype(np.complex128),
    )
    lepto_real = evaluate_flavored_leptogenesis(boundary, solver_mode="boltzmann_ode")
    lepto_zero = dataclasses.replace(
        lepto_real, eta_B_total=0.0, eta_B_ratio=0.0, has_correct_sign=False
    )
    cosmo_stub = dataclasses.replace(
        evaluate_cosmology_and_0nubb(boundary, ordering="NO"),
        from_rg_evolution=True,
        has_unevolved_type_ii=False,
    )
    l_chks, _ = build_leptogenesis_cosmo_bridge_checks(lepto_zero, cosmo_stub)
    sign_chk = next(c for c in l_chks if c.source_op == "leptogenesis_eta_b_sign_gate")
    assert sign_chk.exact_symbolic_match is False and sign_chk.discrepancy_norm > 0.0

    # 3. spin10_yukawa_blackboard: anomaly/chiral failure + NaN buffers + color unmask
    from intertwiner.clifford_bridge_proposer import BridgeMorphism

    fake_bridge = BridgeMorphism(
        source_hash="a" * 64, target_hash="b" * 64, morphism_kind="UV_TO_IR_SYMMETRY_BREAKING",
        symbol_dictionary={}, commuting_checks=[],
    )
    fake_higgs = SimpleNamespace(
        bridge=fake_bridge, unbroken_dim=9, u1_center_dim=1,
        is_anomaly_free=False, is_net_chiral=True,
    )
    fake_fit = SimpleNamespace(
        config=SimpleNamespace(
            label="nan_cfg", mode="real_symmetric_10_126", ordering="NO", seed=42, weight_pmns_J=0.0, include_type_ii=True
        ),
        viability=SimpleNamespace(
            color_universality_err=3e-12,
            is_perturbative=False, max_yukawa_abs=float("nan"), max_yukawa_spec=1.0,
            leptogenesis_ok=False, mr1_gev=float("nan"),
            sub_gut_mr_ok=False, mr3_gev=float("nan"),
            type_ii_fraction=0.0, sum_m_nu_ev=0.06,
        ),
        observables_summary={"m_betabeta_ev": 0.003, "pmns_delta_deg": 0.0, "ckm_J": 3e-5},
        chi2_total=5.0, n_free_params=10, n_effective_params=10, dof=1, n_observables=11,
        M_u=np.eye(3, dtype=np.complex128), M_d=np.eye(3, dtype=np.complex128),
        M_e=np.eye(3, dtype=np.complex128), M_nu_D=np.eye(3, dtype=np.complex128),
        M_R=np.eye(3, dtype=np.complex128) * 1e10, M_L=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.diag([0.001, 0.009, 0.050]).astype(np.complex128),
    )
    monkeypatch.setattr(yk_models, "_decompose_scale_separated_vev_matrices", lambda *_a, **_kw: [])
    monkeypatch.setattr(yk_models, "analyze_higgs_breaking_pattern", lambda *_a, **_kw: fake_higgs)
    pkg = package_yukawa_fit_as_bridge(
        SimpleNamespace(basis=None),
        fake_fit,
        gates=YukawaAcceptanceGates(),
        source_hash="a" * 64,
    )
    by_op = {c.source_op: c for c in pkg.bridge.commuting_checks}
    assert by_op["yukawa_unbroken_su3_u1em_gate"].discrepancy_norm >= 2.0
    assert by_op["yukawa_color_universality_gate"].discrepancy_norm == 3e-12
    assert by_op["yukawa_perturbativity_gate"].discrepancy_norm >= 1e9
    assert by_op["yukawa_leptogenesis_mr1_gate"].discrepancy_norm >= 1e9
    assert by_op["yukawa_sub_gut_mr3_gate"].discrepancy_norm >= 1e9

    # 4. rg_gauge_yukawa_blackboard/verifier.py: max_cont unmasked cleanly
    rt = verify_gut_boundary_at_mz(boundary, intermediate_chain=None, loop_order=2, points_per_segment=8)
    max_cont = max((ev.matching_continuity_err for ev in rt.rg_result.thresholds), default=0.0)
    cont_chk = next(c for c in rt.bridge.commuting_checks if c.source_op == "coupled_rg_rhn_threshold_continuity")
    assert cont_chk.discrepancy_norm == (max_cont if math.isfinite(max_cont) else 1e12)


def test_cp8_unification_hinge_and_singular_matrix_error() -> None:
    """Verify RFR-2.2 hierarchy hinge distance and RFR-1.4 SingularMatrixError subclassing."""
    from intertwiner.rg_beta_generator.solver import SingularMatrixError
    from intertwiner.spin10_unification_proton.bridge_checks import _hierarchy_hinge_distance
    from intertwiner.spin10_unification_proton.unification import solve_two_stage_unification

    assert issubclass(SingularMatrixError, ValueError)
    unif_ok = solve_two_stage_unification("PS_422", loop_order=2)
    assert unif_ok.is_hierarchy_physical is True
    assert _hierarchy_hinge_distance(unif_ok) == 0.0

    unif_bad = dataclasses.replace(
        unif_ok,
        is_hierarchy_physical=False,
        alpha_gut_inv=-0.5,
        log10_m_gut_gev=20.0,
    )
    hinge = _hierarchy_hinge_distance(unif_bad)
    assert math.isfinite(hinge) and hinge > 1.5

    unif_nan = dataclasses.replace(unif_ok, is_hierarchy_physical=False, alpha_gut_inv=float("nan"))
    assert _hierarchy_hinge_distance(unif_nan) == 1e12
