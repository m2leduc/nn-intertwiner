from __future__ import annotations

import dataclasses
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
import torch

# =============================================================================

@pytest.mark.parametrize("ordering", ["NO", "IO"])
def test_spin10_yukawa_no_io_observables_and_optimizer(ordering: str) -> None:
    from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
    from intertwiner.spin10_yukawa_observables import (
        DifferentiableSpin10MassExtractor,
        ExtractedMassMatrices,
        GUTTargetBenchmarks,
        compute_flavor_observables,
        compute_gut_chi2_loss,
    )
    from intertwiner.spin10_yukawa_optimizer import OptimizerConfig, optimize_spin10_yukawa_texture

    tgt = GUTTargetBenchmarks.nufit60(ordering)  # type: ignore[arg-type]

    # 1. Exact synthetic NO/IO PMNS + splitting recovery & autograd check
    s12, c12 = math.sqrt(tgt.pmns_sin2_12), math.sqrt(1.0 - tgt.pmns_sin2_12)
    s23, c23 = math.sqrt(tgt.pmns_sin2_23), math.sqrt(1.0 - tgt.pmns_sin2_23)
    s13, c13 = math.sqrt(tgt.pmns_sin2_13), math.sqrt(1.0 - tgt.pmns_sin2_13)
    emd, epd = np.exp(-1j * tgt.pmns_delta_cp_rad), np.exp(+1j * tgt.pmns_delta_cp_rad)
    U_pmns = np.array([
        [c12 * c13, s12 * c13, s13 * emd],
        [-s12 * c23 - c12 * s23 * s13 * epd, c12 * c23 - s12 * s23 * s13 * epd, s23 * c13],
        [s12 * s23 - c12 * c23 * s13 * epd, -c12 * s23 - s12 * c23 * s13 * epd, c23 * c13],
    ], dtype=np.complex128)
    if ordering == "NO":
        m_pdg = [0.004, math.sqrt(0.004**2 + tgt.dm21_sq_ev2), math.sqrt(0.004**2 + tgt.dm3l_sq_ev2)]
    else:
        dm_abs = abs(tgt.dm3l_sq_ev2)
        m_pdg = [math.sqrt(0.004**2 + dm_abs - tgt.dm21_sq_ev2), math.sqrt(0.004**2 + dm_abs), 0.004]
    M_nu_t = torch.tensor(U_pmns.conj() @ np.diag(m_pdg) @ U_pmns.conj().T, dtype=torch.complex128, requires_grad=True)

    masses = ExtractedMassMatrices(
        M_u=torch.diag(torch.tensor(tgt.m_u_gev, dtype=torch.complex128)),
        M_d=torch.diag(torch.tensor(tgt.m_d_gev, dtype=torch.complex128)),
        M_e=torch.diag(torch.tensor(tgt.m_e_gev, dtype=torch.complex128)),
        M_nu_D=torch.eye(3, dtype=torch.complex128),
        M_R=torch.diag(torch.tensor([1e10, 1e11, 1e12], dtype=torch.complex128)),
        M_L=torch.zeros((3, 3), dtype=torch.complex128),
        M_nu_light_ev=M_nu_t,
        color_universality_err=torch.tensor(0.0, dtype=torch.float64),
    )
    obs = compute_flavor_observables(masses, ordering=ordering)  # type: ignore[arg-type]
    loss, brk = compute_gut_chi2_loss(obs, tgt)
    assert brk["chi2_dm"].detach().item() < 1e-18 and brk["chi2_pmns"].detach().item() < 1e-18
    loss.backward()
    assert M_nu_t.grad is not None and torch.isfinite(M_nu_t.grad).all()

    # 2. Fast GPU/CPU optimizer smoke run (M3 preserves real Y10 & imaginary Y120)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = DifferentiableSpin10MassExtractor(Spin10YukawaBasis(device=dev)).to(dev)
    cfg = OptimizerConfig(
        mode="M3_10_126_120_scpv",
        ordering=ordering,  # type: ignore[arg-type]
        include_type_ii=(ordering == "IO"),
        batch_size=6, adam_steps=60, top_k_polish=1, lbfgs_steps=15, basin_hops=0, seed=17,
    )
    fit = optimize_spin10_yukawa_texture(extractor, cfg)
    assert math.isfinite(fit.chi2_total)
    assert fit.viability.color_universality_err < 1e-11
    np.testing.assert_allclose(fit.Y10.imag, 0.0, rtol=0.0, atol=1e-12)
    assert fit.Y120 is not None
    np.testing.assert_allclose(fit.Y120.real, 0.0, rtol=0.0, atol=1e-12)

# =============================================================================
# 7. rg_gauge_yukawa.py, rg_gauge_yukawa_blackboard.py & off_blackboard_store.py
# =============================================================================

def test_coupled_rg_takagi_sindy_shooting_and_blob_store(tmp_path: Path) -> None:
    from intertwiner.blackboard_ast import ast_to_sympy
    from intertwiner.jet_sindy_poincare import analyze_jet_trajectories
    from intertwiner.off_blackboard_store import BlobIntegrityError, LocalArtifactStore, _atomic_write_npz
    from intertwiner.rg_gauge_yukawa import (
        CoupledRGState,
        run_coupled_gut_to_ir_rg,
        takagi_factorization,
    )
    from intertwiner.rg_gauge_yukawa_blackboard import (
        build_coupled_sm_beta_asts,
        compute_state_invariants_and_derivatives,
        coupled_rg_to_jet_trajectories,
        refine_gut_targets_from_ir,
        verify_gut_boundary_at_mz,
    )
    from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport
    from intertwiner.spin10_yukawa_observables import GUTTargetBenchmarks

    # 1. Exact 1-loop/2-loop coupled ExprAST parity with compute_coupled_betas
    bundle = build_coupled_sm_beta_asts(include_neutrino_yukawa=True)
    st = CoupledRGState(
        scale_log_mu=math.log(1e10), g1=0.48, g2=0.62, g3=1.05, lam=0.08,
        Y_u=np.diag([0.0, 0.0, 0.85]).astype(np.complex128),
        Y_d=np.diag([0.0, 0.0, 0.025]).astype(np.complex128),
        Y_e=np.diag([0.0, 0.0, 0.015]).astype(np.complex128),
        Y_nu=np.diag([0.0, 0.0, 0.35]).astype(np.complex128),
        M_R=np.diag([1e9, 1e10, 1e11]).astype(np.complex128),
        W_nu=np.zeros((3, 3), dtype=np.complex128),
    )
    vals, derivs = compute_state_invariants_and_derivatives(st, loop_order=2, subset="loop_traces")
    subs = {sp.Symbol(k): vals[k] for k in bundle.symbol_names}
    for name in bundle.symbol_names:
        ast_v = float(ast_to_sympy(bundle.beta_asts_2loop[name]).evalf(subs=subs))
        assert ast_v == pytest.approx(derivs[name], rel=1e-12, abs=1e-12)

    # 2. Degenerate Takagi + 3-threshold UV->M_Z decoupling + IO shooting + BlobStore
    rng = np.random.default_rng(5)
    Q = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))[0]
    M_deg = Q @ np.diag([4e11, 4e11, 1e13]) @ Q.T
    U_t, s_t = takagi_factorization(M_deg)
    np.testing.assert_allclose(U_t @ np.diag(s_t) @ U_t.T, M_deg, rtol=1e-11, atol=1e-11 * float(np.max(np.abs(M_deg))))

    V_ckm = np.linalg.qr(np.array([
        [0.974, 0.225, 0.004 * np.exp(-1.1j)],
        [-0.225, 0.973, 0.042],
        [0.009, -0.041, 0.999],
    ], dtype=np.complex128))[0]
    boundary = GUTYukawaBoundaryExport(
        bridge_hash="test_bridge_rg",
        config_label="M1|IO|TypeI",
        v_ew_gev=174.104,
        Y_u=np.diag([4.5e-6, 2.2e-3, 0.42]).astype(np.complex128),
        Y_d=V_ckm @ np.diag([1.0e-5, 2.0e-4, 9.6e-3]).astype(np.complex128),
        Y_e=np.diag([2.9e-6, 6.0e-4, 1.03e-2]).astype(np.complex128),
        Y_nu=np.array([[1e-4, 4e-3, 1.2e-2], [3e-3, 2.5e-2, 0.14], [8e-3, 6e-2, 0.40]], dtype=np.complex128),
        M_R_gev=np.array([[3e10, 5e10, 1e11], [5e10, 6e11, 2e12], [1e11, 2e12, 4e13]], dtype=np.complex128),
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.zeros((3, 3), dtype=np.complex128),
    )

    rt_io = verify_gut_boundary_at_mz(
        boundary, ordering="IO", loop_order=2, points_per_segment=20,
        jet_subset="full_flavor_invariants", max_mz_chi2_accept=1e6,
    )
    assert len(rt_io.rg_result.thresholds) == 3
    assert rt_io.max_threshold_continuity_err < 1e-12
    assert rt_io.rg_result.final_observables["dm3l_sq_ev2"] < 0.0

    t_io0 = GUTTargetBenchmarks.nufit60("IO")
    t_io1 = refine_gut_targets_from_ir(t_io0, boundary, rt_io)
    assert t_io1.ordering == "IO" and t_io1.dm3l_sq_ev2 < 0.0

    # 3. LocalArtifactStore persistence, cross-format hash identity & tamper detection
    store = LocalArtifactStore(tmp_path / "blobs_main")
    rec_b = store.put_gut_boundary(boundary)
    rec_rg = store.put_coupled_rg_result(rt_io.rg_result)
    rec_j = store.put_jet_trajectories(list(rt_io.jet_samples), prefer_format="parquet")
    assert np.array_equal(store.load_gut_boundary(rec_b.blob_hash).Y_d, boundary.Y_d)
    assert len(store.load_coupled_rg_result(rec_rg.blob_hash).thresholds) == 3
    assert len(store.load_jet_trajectories(rec_j.blob_hash)[0]) == len(rt_io.jet_samples)

    store_npz = LocalArtifactStore(tmp_path / "blobs_npz")
    assert store_npz.put_jet_trajectories(list(rt_io.jet_samples), prefer_format="npz").blob_hash == rec_j.blob_hash

    assert store.verify_all()["corrupt_count"] == 0
    tamper_p = store.root / rec_b.rel_path
    with np.load(tamper_p, allow_pickle=False) as z:
        mod = {k: z[k].copy() for k in z.files}
    mod["Y_u"][2, 2] += 1e-5
    _atomic_write_npz(tamper_p, mod, compressed=True)
    with pytest.raises(BlobIntegrityError, match="mismatch|corrupt|hash"):
        store.load_gut_boundary(rec_b.blob_hash, verify_hash=True)

    # 4. Exact 7D SM 1-loop SINDy recovery from coupled RG trajectories
    bundle_sm = build_coupled_sm_beta_asts(include_neutrino_yukawa=False)
    sindy_trajs = []
    for _ in range(12):
        b_p = dataclasses.replace(
            boundary,
            Y_u=np.diag([0.0, 0.0, float(rng.uniform(0.35, 0.90))]).astype(np.complex128),
            Y_d=np.diag([0.0, 0.0, float(rng.uniform(0.15, 0.50))]).astype(np.complex128),
            Y_e=np.diag([0.0, 0.0, float(rng.uniform(0.10, 0.40))]).astype(np.complex128),
            Y_nu=np.zeros((3, 0), dtype=np.complex128),
            M_R_gev=np.zeros((0, 0), dtype=np.complex128),
        )
        res1 = run_coupled_gut_to_ir_rg(
            b_p, mu_gut_gev=1e6, mu_ir_gev=1e2,
            g_gut=(float(rng.uniform(0.4, 0.6)), float(rng.uniform(0.5, 0.7)), float(rng.uniform(0.7, 1.0))),
            lam_gut=float(rng.uniform(0.05, 0.2)), loop_order=1, points_per_segment=20, decouple_rhns=False,
        )
        _, j1 = coupled_rg_to_jet_trajectories(res1, subset="loop_traces", include_a_nu=False)
        sindy_trajs.append(j1)

    dyn_art = analyze_jet_trajectories(
        sindy_trajs, symbol_order=bundle_sm.symbol_names, manifold_traj_index=0,
        sindy_poly_degree=2, sindy_threshold=1e-4, ai_poincare_steps=150,
    )
    assert dyn_art.sindy_field.vector_field_hashes == bundle_sm.beta_hashes_1loop

# =============================================================================
# 11. spin10_unification_proton.py — 2-Stage Unification & Super-K / Hyper-K Gate
# =============================================================================

def test_two_stage_unification_proton_decay_and_coupled_flow() -> None:
    from intertwiner.spin10_unification_proton import (
        build_sm_gauge_beta_system,
        build_unification_proton_bridge_checks,
        compute_proton_decay_e_pi0,
        run_two_stage_coupled_gut_to_ir_rg,
        solve_two_stage_unification,
    )
    from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport

    F = Fraction

    # 1. Exact Fraction Machacek-Vaughn SM 1-loop / 2-loop verification
    sm = build_sm_gauge_beta_system()
    assert sm.b_1loop == (F(41, 10), F(-19, 6), F(-7, 1))
    assert sm.B_2loop == (
        (F(199, 50), F(27, 10), F(44, 5)),
        (F(9, 10), F(35, 6), F(12, 1)),
        (F(11, 10), F(9, 2), F(-26, 1)),
    )

    # 2. All 4 intermediate chains converge; PS_422 passes Super-K while PS_422D is excluded
    reports = {}
    for chain in ("PS_422", "PS_422D", "LR_3221", "LR_3221D"):
        u = solve_two_stage_unification(chain, complex_bidoublet=True, loop_order=2)  # type: ignore[arg-type]
        p = compute_proton_decay_e_pi0(u)
        assert u.converged and u.residual_norm < 1e-9
        assert u.is_hierarchy_physical
        assert p.A_SL > 1.0 and p.A_SR > 1.0
        reports[chain] = (u, p)

    assert reports["PS_422"][1].passes_super_k
    assert not reports["PS_422D"][1].passes_super_k
    assert reports["PS_422D"][1].hyper_k_status == "EXCLUDED_BY_SUPER_K"

    # 3. End-to-end two-stage coupled Yukawa/seesaw flow & BridgeMorphism check emission
    V_ckm = np.linalg.qr(np.array([
        [0.974, 0.225, 0.004 * np.exp(-1.1j)],
        [-0.225, 0.973, 0.042],
        [0.009, -0.041, 0.999],
    ], dtype=np.complex128))[0]
    boundary = GUTYukawaBoundaryExport(
        bridge_hash="pytest_ps422_boundary",
        config_label="M1_10_126|NO|TypeI|PS_422",
        v_ew_gev=174.104,
        Y_u=np.diag([4.5e-6, 2.2e-3, 0.42]).astype(np.complex128),
        Y_d=V_ckm @ np.diag([1.0e-5, 2.0e-4, 9.6e-3]).astype(np.complex128),
        Y_e=np.diag([2.9e-6, 6.0e-4, 1.03e-2]).astype(np.complex128),
        Y_nu=np.array([[1e-4, 4e-3, 1.2e-2], [3e-3, 2.5e-2, 0.14], [8e-3, 6e-2, 0.40]], dtype=np.complex128),
        # Perturbative sub-M_I RHN Majorana spectrum (M_I(PS_422) ~ 1.6e11 GeV => ||f_R||_2 < sqrt(4*pi))
        M_R_gev=np.array([[3e9, 5e9, 1e10], [5e9, 2e10, 4e10], [1e10, 4e10, 1e11]], dtype=np.complex128),
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.zeros((3, 3), dtype=np.complex128),
    )

    two_st = run_two_stage_coupled_gut_to_ir_rg(
        boundary, chain="PS_422", loop_order=2, points_per_segment=20
    )
    assert not two_st.coupled_rg.hit_landau_pole
    assert two_st.stage1_fR_perturbative
    assert len(two_st.coupled_rg.thresholds) == 3
    assert all(ev.threshold_mu_gev <= two_st.unification.m_i_gev * (1.0 + 1e-9) for ev in two_st.coupled_rg.thresholds)
    assert all(ev.matching_continuity_err < 1e-12 for ev in two_st.coupled_rg.thresholds)

    checks_ok, sym_ok = build_unification_proton_bridge_checks(two_st.unification, two_st.proton_decay)
    assert all(c.exact_symbolic_match for c in checks_ok)
    assert {"GUT_Log10_M_I_GeV", "GUT_Log10_M_GUT_GeV", "Proton_Log10_Tau_e_pi0_Yr"} <= set(sym_ok.keys())

    # PS_422D proton gate fails cleanly
    checks_bad, _ = build_unification_proton_bridge_checks(*reports["PS_422D"])
    sk_chk = next(c for c in checks_bad if c.source_op == "proton_decay_super_k_gate")
    assert not sk_chk.exact_symbolic_match and sk_chk.discrepancy_norm > 0.0

# =============================================================================
# 12. spin10_leptogenesis_cosmo.py — Flavored Boltzmann ODE, Resonant, DESI & KLZ
# =============================================================================

def test_flavored_leptogenesis_and_cosmo_0nubb_gates() -> None:
    from intertwiner.spin10_leptogenesis_cosmo import (
        compute_flavored_cp_asymmetries,
        evaluate_flavored_leptogenesis,
        evaluate_leptogenesis_and_cosmo,
    )
    from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport
    from intertwiner.spin10_yukawa_observables import GUTTargetBenchmarks

    Y_e = np.diag([2.9e-6, 6.0e-4, 1.03e-2]).astype(np.complex128)
    M_R_hier = np.diag([2.0e10, 1.0e12, 5.0e13]).astype(np.complex128)
    Y_nu = np.array([
        [0.002 * np.exp(0.7j), 0.015 * np.exp(-0.5j), 0.04],
        [0.006 * np.exp(-1.1j), 0.030 * np.exp(0.9j), 0.18],
        [0.011 * np.exp(0.4j), 0.045 * np.exp(-0.3j), 0.42],
    ], dtype=np.complex128)

    # 1. Flavor sum rule + hierarchical EFT cross-check
    cp = compute_flavored_cp_asymmetries(Y_e, Y_nu, M_R_hier)
    assert abs(sum(cp.eps_1_by_flavor.values()) - cp.eps_1_total) < 1e-18
    for fl in ("e", "mu", "tau"):
        rel = abs(cp.eps_1_by_flavor[fl] - cp.eps_1_eft_by_flavor[fl]) / max(1e-15, abs(cp.eps_1_by_flavor[fl]))
        assert rel < 0.05

    # 2. Resonant Breit-Wigner regulator stays finite & physical (|eps| <= 1)
    M_R_res = np.diag([1.0e10, 1.0e10 * (1.0 + 1e-5), 5.0e12]).astype(np.complex128)
    cp_res = compute_flavored_cp_asymmetries(Y_e, Y_nu, M_R_res)
    assert cp_res.is_resonant_regime
    assert math.isfinite(cp_res.eps_1_total) and abs(cp_res.eps_1_total) <= 1.0

    # 3. Coupled Boltzmann ODE vs analytic BDP cross-check & 2-flavor regime detection
    b_base = GUTYukawaBoundaryExport(
        bridge_hash="pytest_lepto",
        config_label="M1|NO|TypeI|PS_422",
        v_ew_gev=174.104,
        Y_u=np.diag([4.4e-6, 2.2e-3, 0.405]).astype(np.complex128),
        Y_d=np.diag([1.0e-5, 2.0e-4, 9.6e-3]).astype(np.complex128),
        Y_e=Y_e,
        Y_nu=Y_nu,
        M_R_gev=M_R_hier,
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.zeros((3, 3), dtype=np.complex128),
    )
    rep_1f = evaluate_flavored_leptogenesis(
        b_base, regime_override="1_flavor", solver_mode="boltzmann_ode", include_n2_contribution=False
    )
    rel_ode_bdp = abs(rep_1f.eta_B_n1 - rep_1f.eta_B_analytic_crosscheck) / max(
        1e-20, abs(rep_1f.eta_B_analytic_crosscheck)
    )
    assert rel_ode_bdp < 0.30

    rep_2f = evaluate_flavored_leptogenesis(b_base, solver_mode="boltzmann_ode")
    assert rep_2f.flavor_regime == "2_flavor" and set(rep_2f.active_flavor_labels) == {"e_mu", "tau"}

    # 4. NO vs IO DESI DR2 sum(m_nu) & KamLAND-Zen / LEGEND-1000 m_bb discrimination
    for ordering in ("NO", "IO"):
        tgt = GUTTargetBenchmarks.nufit60(ordering)  # type: ignore[arg-type]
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

        _, cosmo, checks, sym_dict = evaluate_leptogenesis_and_cosmo(
            dataclasses.replace(b_base, M_nu_light_ev=M_nu_ev), ordering=ordering  # type: ignore[arg-type]
        )
        assert {"Lepto_Eta_B_x1e10", "Cosmo_Sum_Mnu_meV", "Cosmo_M_BetaBeta_meV"} <= set(sym_dict.keys())
        desi_chk = next(c for c in checks if c.source_op == "cosmo_desi_sum_mnu_gate")
        if ordering == "NO":
            assert cosmo.passes_desi_dr2_lcdm and desi_chk.exact_symbolic_match
            assert cosmo.passes_kamland_zen_aggressive
        else:
            assert (not cosmo.passes_desi_dr2_lcdm) and (not desi_chk.exact_symbolic_match)
            assert cosmo.passes_planck_2018 and cosmo.testable_by_legend_1000

# =============================================================================
# 13. blackboard_dashboard.py — Offline Leaderboard & Gate Rollup Surfacing
# =============================================================================

def test_dashboard_surfaces_unification_proton_lepto_and_cosmo_offline(tmp_path: Path) -> None:
    from intertwiner.blackboard_dashboard import (
        collect_offline_blob_snapshot,
        render_dashboard_text,
    )
    from intertwiner.off_blackboard_store import LocalArtifactStore
    from intertwiner.rg_gauge_yukawa_blackboard import verify_gut_boundary_at_mz
    from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport
    from intertwiner.spin10_yukawa_observables import GUTTargetBenchmarks

    store = LocalArtifactStore(tmp_path / "dash_blobs")

    for ordering, label in [("NO", "M1|NO|TypeI|PS_422"), ("IO", "M3|IO|TypeI+II|PS_422D")]:
        tgt = GUTTargetBenchmarks.nufit60(ordering)  # type: ignore[arg-type]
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
            m_pdg = [0.002, math.sqrt(0.002**2 + tgt.dm21_sq_ev2), math.sqrt(0.002**2 + tgt.dm3l_sq_ev2)]
        else:
            dm_a = abs(tgt.dm3l_sq_ev2)
            m_pdg = [math.sqrt(0.002**2 + dm_a - tgt.dm21_sq_ev2), math.sqrt(0.002**2 + dm_a), 0.002]

        b = GUTYukawaBoundaryExport(
            bridge_hash=f"dash_{ordering}",
            config_label=label,
            v_ew_gev=tgt.v_ew_gev,
            Y_u=np.diag(tgt.y_u).astype(np.complex128),
            Y_d=np.diag(tgt.y_d).astype(np.complex128),
            Y_e=np.diag(tgt.y_e).astype(np.complex128),
            Y_nu=np.array([
                [2e-3 * np.exp(0.7j), 1.5e-2 * np.exp(-0.5j), 4e-2],
                [6e-3 * np.exp(-1.1j), 3e-2 * np.exp(0.9j), 0.18],
                [1.1e-2 * np.exp(0.4j), 4.5e-2 * np.exp(-0.3j), 0.42],
            ], dtype=np.complex128),
            M_R_gev=np.diag([2e10, 1e12, 5e13]).astype(np.complex128),
            M_L_gev=np.zeros((3, 3), dtype=np.complex128),
            M_nu_light_ev=U_p.conj() @ np.diag(m_pdg) @ U_p.conj().T,
        )
        store.put_gut_boundary(b)
        rt = verify_gut_boundary_at_mz(
            b, ordering=ordering, loop_order=2, points_per_segment=15, max_mz_chi2_accept=1e6  # type: ignore[arg-type]
        )
        store.put_coupled_rg_result(rt.rg_result)
        store.put_jet_trajectories(list(rt.jet_samples))

    snap = collect_offline_blob_snapshot(tmp_path / "dash_blobs", top_k=5, verify_blobs=True)
    assert snap.blob_summary["corrupt_count"] == 0
    assert len(snap.no_fits) >= 2 and len(snap.io_fits) >= 2
    assert snap.pheno_gate_rollup["NO"]["proton_evaluated"] == 1
    assert snap.pheno_gate_rollup["NO"]["super_k_pass"] == 1

    # Verify UV boundary rows carry populated M_I, M_GUT, tau_p, eta_B, DESI, and KLZ/LEG fields
    uv_no = next(r for r in snap.no_fits if r.epistemic_state == "OFFLINE_UV")
    uv_io = next(r for r in snap.io_fits if r.epistemic_state == "OFFLINE_UV")
    assert uv_no.log10_m_i_gev is not None and uv_no.log10_m_gut_gev is not None
    assert uv_no.log10_tau_p_yr is not None and uv_no.proton_status in ("HK10", "HK20", ">HK20")
    assert uv_no.eta_b_x1e10 is not None and uv_no.desi_status == "DESI"

    # PS_422D IO row must flag Super-K exclusion (SK-EX) and Planck-only (PLK18) + LEGEND-1000 reach
    assert uv_io.proton_status == "SK-EX"
    assert uv_io.desi_status == "PLK18"
    assert uv_io.mbb_status in ("KLZ-B", "LEG1k")

    text = render_dashboard_text(snap)
    for col in ("lgM_I", "lgMGUT", "lgTauP", "SK/HK", "etaB(e-10)", "DESI", "KLZ/LEG"):
        assert col in text
