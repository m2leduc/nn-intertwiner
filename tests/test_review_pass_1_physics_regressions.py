from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
import torch

# =============================================================================
# 1. AST & Off-Blackboard Store Regressions
# =============================================================================


def test_ast_scale_ncmul_wedge_monic_and_store_security(tmp_path: Path) -> None:
    from intertwiner.blackboard_ast import (
        Op,
        Rat,
        Sym,
        _scale_ast,
        canonicalize_ast,
        hash_expr_ast,
    )
    from intertwiner.off_blackboard_store import (
        LocalArtifactStore,
        _canonical_json_bytes,
    )

    # _scale_ast on mul(a, b) must not hit RecursionError
    scaled = _scale_ast(Fraction(3, 2), Op("mul", Sym("a"), Sym("b")))
    assert canonicalize_ast(scaled, make_monic=False) == Op("mul", Rat(3, 2), Sym("a"), Sym("b"))

    # Non-commutative products preserve argument order
    ab = canonicalize_ast(Op("ncmul", Sym("A"), Sym("B")))
    ba = canonicalize_ast(Op("ncmul", Sym("B"), Sym("A")))
    assert ab != ba
    assert ab == Op("ncmul", Sym("A"), Sym("B"))
    assert ba == Op("ncmul", Sym("B"), Sym("A"))

    # Even/unknown-grade forms do not collapse under wedge
    assert canonicalize_ast(Op("wedge", Sym("F"), Sym("F"))) == Op("wedge", Sym("F"), Sym("F"))

    # make_monic=True must not snap nonzero scalar constants to Rat(1)
    canon_const, h_41_10 = hash_expr_ast(Rat(41, 10), make_monic=True)
    _, h_1 = hash_expr_ast(Rat(1, 1), make_monic=True)
    assert canon_const == Rat(41, 10)
    assert h_41_10 != h_1

    # LocalArtifactStore rejects path traversal, malformed hashes, and NaN JSON
    store = LocalArtifactStore(tmp_path / "blobs")
    with pytest.raises(ValueError):
        store._resolve_rel_path("../etc/passwd")
    with pytest.raises(ValueError):
        store.get_record("not_a_valid_sha256_hash")
    with pytest.raises(ValueError):
        _canonical_json_bytes({"bad": float("nan")})


# =============================================================================
# 2. Clifford Algebra, Spin(10) Higgs & sl(2,R) Casimir Regressions
# =============================================================================


def test_clifford_spin10_higgs_and_sl2r_casimir_regressions() -> None:
    from intertwiner.blackboard_ast import ExactRational, sympy_to_ast
    from intertwiner.clifford_bridge_proposer import (
        CliffordBivectorAlgebra,
        CliffordEmbeddingResult,
        synthesize_clifford_casimirs,
    )
    from intertwiner.clifford_yukawa_higgs import Spin10SMMassAnalyzer, Spin10YukawaBasis
    from intertwiner.jet_sindy_poincare import (
        CandidateInvariant,
        DynamicalInvariantSpec,
        SymbolDecl,
        SymmetryGenerator,
    )
    from intertwiner.spin10_yukawa_observables import (
        BatchedSpin10YukawaTexture,
        DifferentiableSpin10MassExtractor,
    )

    basis = Spin10YukawaBasis(device=torch.device("cpu"))
    # vector_rotation_matrix: O(0) = I_10 and det(O(theta)) = +1
    O_zero = basis.vector_rotation_matrix(torch.zeros(45, dtype=torch.float64))
    torch.testing.assert_close(O_zero, torch.eye(10, dtype=torch.float64), rtol=0.0, atol=1e-13)

    rng = np.random.default_rng(123)
    theta = torch.tensor(rng.normal(scale=0.35, size=45), dtype=torch.float64)
    O_rot = basis.vector_rotation_matrix(theta)
    torch.testing.assert_close(O_rot.T @ O_rot, torch.eye(10, dtype=torch.float64), rtol=0.0, atol=1e-12)
    assert float(torch.linalg.det(O_rot).item()) == pytest.approx(1.0, rel=0.0, abs=1e-12)

    # 126bar_S SVD singlets must satisfy exact SU(3)_c x U(1)_em invariance (< 1e-12)
    from intertwiner.clifford_spinor_bridge import build_spin10_u5_or_sm_bivectors

    analyzer = Spin10SMMassAnalyzer(basis)
    subspaces = analyzer.find_su3_u1em_neutral_vev_subspaces()
    assert subspaces["126bar_S"].shape == (4, 126)
    _, sm_names, sm_W, _ = build_spin10_u5_or_sm_bivectors("sm_u1x")
    idx_map = {n: i for i, n in enumerate(sm_names)}
    su3_rows = [sm_W[idx_map[n]] for n in sm_names if n.startswith("SU3_")]
    q_em_row = [sm_W[idx_map["SU2_H0"]][k] + sm_W[idx_map["U1_Y"]][k] for k in range(analyzer.alg.m)]
    rho_unb = analyzer.rep.lift_bivectors(su3_rows + [q_em_row], sector="S+").to(torch.device("cpu"))
    rho_Y = analyzer.rep.lift_bivectors([sm_W[idx_map["U1_Y"]]], sector="S+").to(torch.device("cpu"))[0]

    for k in range(subspaces["126bar_S"].shape[0]):
        v_126 = torch.tensor(subspaces["126bar_S"][k], dtype=torch.complex128)
        M_126 = basis.contract_vev(v126=v_126)
        for gen in rho_unb:
            # Bilinear invariance under spinor action: G^T M + M G = 0
            defect = float(torch.linalg.norm(gen.T @ M_126 + M_126 @ gen).item())
            assert defect < 1e-12

    # 120_A neutral basis must be projected into definite Y = +/- 1/2 eigenstates
    assert subspaces["120_A"].shape == (4, 120)
    y_eigs_seen: set[float] = set()
    for k in range(subspaces["120_A"].shape[0]):
        v_120 = torch.tensor(subspaces["120_A"][k], dtype=torch.complex128)
        M_120 = basis.contract_vev(v120=v_120)
        delta_M = rho_Y.T @ M_120 + M_120 @ rho_Y
        denom = float(torch.linalg.norm(M_120).item())
        assert denom > 1e-10
        ratio = torch.vdot(M_120.reshape(-1), delta_M.reshape(-1)) / (denom**2)
        resid = float(torch.linalg.norm(delta_M - ratio * M_120).item()) / denom
        assert resid < 1e-12
        # rho_Y is anti-Hermitian (i * Y), so eigenvalue is +/- 0.5i (or +/- 0.5 depending on convention)
        eig_mag = abs(complex(ratio.item()))
        assert eig_mag == pytest.approx(0.5, rel=0.0, abs=1e-11)
        y_eigs_seen.add(round(float(ratio.imag if abs(ratio.imag) > abs(ratio.real) else ratio.real), 3))
    assert {-0.5, 0.5}.issubset(y_eigs_seen)

    # M3_10_126_120_scpv Hermiticity (< 1e-13): symmetric Y_10, Y_126 real; antisymmetric Y_120 purely imaginary
    extractor = DifferentiableSpin10MassExtractor(basis=basis)
    tex = BatchedSpin10YukawaTexture(extractor, batch_size=2, mode="M3_10_126_120_scpv", seed=7)
    yv = tex.build_yukawas_and_vevs()
    Y10 = yv["Y10"]
    Y126 = yv["Y126"]
    Y120 = yv["Y120"]
    assert Y10 is not None and Y126 is not None and Y120 is not None
    # Each Yukawa matrix is Hermitian (Y_10, Y_126 real symmetric; Y_120 purely imaginary antisymmetric)
    torch.testing.assert_close(Y10, Y10.conj().transpose(-1, -2), rtol=0.0, atol=1e-13)
    torch.testing.assert_close(Y126, Y126.conj().transpose(-1, -2), rtol=0.0, atol=1e-13)
    torch.testing.assert_close(Y120, Y120.conj().transpose(-1, -2), rtol=0.0, atol=1e-13)

    # sl(2,R) Casimir intertwining equation in Cl(2, 1)
    h, e, f = sp.symbols("h e f")
    # [H, E] = 2E, [H, F] = -2F, [E, F] = H; quadratic Casimir C2 = H^2 + 2*(E*F + F*E) = H^2 + 4*E*F
    sl2_tensor = {
        (1, 2, 2): Fraction(2),
        (2, 1, 2): Fraction(-2),
        (1, 3, 3): Fraction(-2),
        (3, 1, 3): Fraction(2),
        (2, 3, 1): Fraction(1),
        (3, 2, 1): Fraction(-1),
    }
    sl2_sc = {
        "H,E->E": ExactRational(p=2, q=1),
        "H,F->F": ExactRational(p=-2, q=1),
        "E,F->H": ExactRational(p=1, q=1),
    }
    alg = CliffordBivectorAlgebra(2, 1)
    # Exact rational sl(2,R) embedding in Cl(2, 1): H = 2*B1, E = B0 + B2, F = -B0 + B2
    W_rat = [
        [Fraction(0), Fraction(2), Fraction(0)],
        [Fraction(1), Fraction(0), Fraction(1)],
        [Fraction(-1), Fraction(0), Fraction(1)],
    ]
    W_flt = np.array([[float(x) for x in row] for row in W_rat], dtype=np.float64)
    emb = CliffordEmbeddingResult(
        signature=(2, 1, 0),
        generator_names=("H", "E", "F"),
        W_float=W_flt,
        W_rational=W_rat,
        homomorphism_loss_float=0.0,
        exact_symbolic_verified=True,
        bracket_checks=[],
        centralizer_dim=0,
        coset_complement_dim=0,
    )
    # Adjoint/coadjoint vector fields of sl(2,R) on (h, e, f) satisfying [L_H, L_E] = 2 L_E, [L_H, L_F] = -2 L_F, [L_E, L_F] = L_H
    spec = DynamicalInvariantSpec(
        source_complex_hash="sl2r_test",
        phase_symbols=[
            SymbolDecl(name="h"),
            SymbolDecl(name="e"),
            SymbolDecl(name="f"),
        ],
        jet_order=1,
        ambient_dim=3,
        intrinsic_dim_est=2.0,
        invariant_count_gap=1,
        noise_scale_plateau=(0.01, 0.1),
        conserved_invariants=[
            CandidateInvariant(
                expr=sympy_to_ast(h**2 + 4 * e * f),
                complexity_nodes=5,
                max_drift_dh_dt=0.0,
                is_hilbert_weyl_basis=True,
            ),
            CandidateInvariant(expr=sympy_to_ast(h), complexity_nodes=1, max_drift_dh_dt=0.0, is_hilbert_weyl_basis=False),
            CandidateInvariant(expr=sympy_to_ast(e), complexity_nodes=1, max_drift_dh_dt=0.0, is_hilbert_weyl_basis=False),
            CandidateInvariant(expr=sympy_to_ast(f), complexity_nodes=1, max_drift_dh_dt=0.0, is_hilbert_weyl_basis=False),
        ],
        symmetry_generators=[
            SymmetryGenerator(
                name="H",
                vector_field_ast={
                    "h": sympy_to_ast(sp.Integer(0)),
                    "e": sympy_to_ast(2 * e),
                    "f": sympy_to_ast(-2 * f),
                },
                commutator_residual_inf=0.0,
            ),
            SymmetryGenerator(
                name="E",
                vector_field_ast={
                    "h": sympy_to_ast(-2 * e),
                    "e": sympy_to_ast(sp.Integer(0)),
                    "f": sympy_to_ast(h),
                },
                commutator_residual_inf=0.0,
            ),
            SymmetryGenerator(
                name="F",
                vector_field_ast={
                    "h": sympy_to_ast(2 * f),
                    "e": sympy_to_ast(-h),
                    "f": sympy_to_ast(sp.Integer(0)),
                },
                commutator_residual_inf=0.0,
            ),
        ],
        structure_constants=sl2_sc,
    )
    synth = synthesize_clifford_casimirs(spec, alg, emb, sl2_tensor)
    assert synth.has_adjoint_multiplet
    assert synth.casimir_2_ast is not None
    assert synth.matched_scalar_invariant_index == 0
    assert any(c.exact_symbolic_match for c in synth.invariant_checks)


# =============================================================================
# 3. QFT RG, Takagi Factorization & Proton Decay Regressions
# =============================================================================


def test_qft_rg_covariance_2loop_order_type2_takagi_and_proton_decay() -> None:
    from intertwiner.rg_gauge_yukawa import (
        CoupledRGState,
        compute_coupled_betas,
        run_coupled_gut_to_ir_rg,
        takagi_factorization,
    )
    from intertwiner.spin10_unification_proton import (
        _short_distance_rg_factor,
        compute_proton_decay_e_pi0,
        solve_two_stage_unification,
    )
    from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport

    rng = np.random.default_rng(2026)

    def _rand_cmat(scale: float = 0.25) -> np.ndarray:
        return scale * (rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))

    def _rand_unitary() -> np.ndarray:
        Q, R = np.linalg.qr(_rand_cmat(1.0))
        d = np.diag(R)
        return Q * (d / np.abs(d))

    # 1. U(3)_L flavor covariance of 1-loop beta_{W_nu}:
    # Under L -> U L: Y_e -> U Y_e, Y_nu -> U Y_nu, W_nu -> U W_nu U^T
    # => beta_{W_nu}(U-rotated) == U @ beta_{W_nu} @ U^T
    Y_u = _rand_cmat(0.4)
    Y_d = _rand_cmat(0.15)
    Y_e = _rand_cmat(0.12)
    Y_nu = _rand_cmat(0.2)
    M_R_raw = _rand_cmat(1e12)
    M_R = 0.5 * (M_R_raw + M_R_raw.T)
    W_raw = _rand_cmat(1e-13)
    W_nu = 0.5 * (W_raw + W_raw.T)
    U_L = _rand_unitary()

    st = CoupledRGState(
        scale_log_mu=math.log(1e10),
        g1=0.48,
        g2=0.58,
        g3=0.72,
        lam=0.13,
        Y_u=Y_u,
        Y_d=Y_d,
        Y_e=Y_e,
        Y_nu=Y_nu,
        M_R=M_R,
        W_nu=W_nu,
    )
    st_rot = CoupledRGState(
        scale_log_mu=st.scale_log_mu,
        g1=st.g1,
        g2=st.g2,
        g3=st.g3,
        lam=st.lam,
        Y_u=Y_u,
        Y_d=Y_d,
        Y_e=U_L @ Y_e,
        Y_nu=U_L @ Y_nu,
        M_R=M_R,
        W_nu=U_L @ W_nu @ U_L.T,
    )
    beta_W = compute_coupled_betas(st, loop_order=1)[9]
    beta_W_rot = compute_coupled_betas(st_rot, loop_order=1)[9]
    expected_rot = U_L @ beta_W @ U_L.T
    rel_cov_err = float(np.linalg.norm(beta_W_rot - expected_rot) / np.linalg.norm(expected_rot))
    assert rel_cov_err < 1e-14

    # 2. Non-commuting 2-loop Yukawa order: H_u H_d != H_d H_u must break symmetry under swap
    # Check 2-loop beta_Yu transforms covariantly under U(3)_Q: Y_u -> U Y_u, Y_d -> U Y_d
    U_Q = _rand_unitary()
    st_q = CoupledRGState(
        scale_log_mu=st.scale_log_mu,
        g1=st.g1,
        g2=st.g2,
        g3=st.g3,
        lam=st.lam,
        Y_u=U_Q @ Y_u,
        Y_d=U_Q @ Y_d,
        Y_e=Y_e,
        Y_nu=Y_nu,
        M_R=M_R,
        W_nu=W_nu,
    )
    b_yu = compute_coupled_betas(st, loop_order=2)[4]
    b_yu_q = compute_coupled_betas(st_q, loop_order=2)[4]
    assert float(np.linalg.norm(b_yu_q - U_Q @ b_yu) / np.linalg.norm(b_yu)) < 1e-13
    # Verify non-commuting H_u H_d vs H_d H_u produces distinct 2-loop Yukawa beta when Y_u, Y_d don't commute
    Hu = Y_u @ Y_u.conj().T
    Hd = Y_d @ Y_d.conj().T
    assert float(np.linalg.norm(Hu @ Hd - Hd @ Hu)) > 1e-4
    # Flipping Y_d -> Y_d^T (same spectrum, different commutator with H_u) must change 2-loop beta_Yu
    st_t = CoupledRGState(
        scale_log_mu=st.scale_log_mu,
        g1=st.g1,
        g2=st.g2,
        g3=st.g3,
        lam=st.lam,
        Y_u=Y_u,
        Y_d=Y_d.T,
        Y_e=Y_e,
        Y_nu=Y_nu,
        M_R=M_R,
        W_nu=W_nu,
    )
    b_yu_1 = compute_coupled_betas(st, loop_order=1)[4]
    b_yu_t1 = compute_coupled_betas(st_t, loop_order=1)[4]
    b_yu_t2 = compute_coupled_betas(st_t, loop_order=2)[4]
    # Pure 2-loop contribution differs when H_d changes orientation relative to H_u
    assert float(np.linalg.norm((b_yu - b_yu_1) - (b_yu_t2 - b_yu_t1))) > 1e-7

    # 3. Type-II seesaw M_L must evolve via W_nu(M_GUT) = -M_L / v^2 (not static un-evolved at M_Z)
    v_ew = 174.104
    M_L_gut = np.diag([1e-11, 2e-11, 5e-11]).astype(np.complex128)  # GeV
    boundary = GUTYukawaBoundaryExport(
        bridge_hash="c" * 64,
        config_label="type2_rg_test",
        v_ew_gev=v_ew,
        Y_u=np.diag([1e-5, 3e-3, 0.55]).astype(np.complex128),
        Y_d=np.diag([2e-5, 5e-4, 1.5e-2]).astype(np.complex128),
        Y_e=np.diag([2e-6, 5e-4, 1.0e-2]).astype(np.complex128),
        Y_nu=np.zeros((3, 3), dtype=np.complex128),
        M_R_gev=np.diag([1e13, 2e13, 5e13]).astype(np.complex128),
        M_L_gev=M_L_gut,
        M_nu_light_ev=M_L_gut * 1e9,
    )
    rg_res = run_coupled_gut_to_ir_rg(boundary, loop_order=1, points_per_segment=20, decouple_rhns=False)
    M_nu_ir = -(v_ew**2) * rg_res.final_state.W_nu
    # Because W_nu runs with 3*lambda + 2*Tr(Y_u^dag Y_u) - 3*g2^2, IR neutrino mass must differ from M_L_gut
    rel_running = float(np.linalg.norm(M_nu_ir - M_L_gut) / np.linalg.norm(M_L_gut))
    assert rel_running > 0.05

    # 4. Takagi factorization scale-invariance at neutrino mass scale ~1e-11 GeV (< 1e-13 relative error)
    M_small_raw = 1e-11 * (rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    M_small = 0.5 * (M_small_raw + M_small_raw.T)
    U_tak, s_tak = takagi_factorization(M_small)
    recon = U_tak @ np.diag(s_tak) @ U_tak.T
    tak_rel_err = float(np.linalg.norm(M_small - recon) / np.linalg.norm(M_small))
    assert tak_rel_err < 1e-13
    assert np.all(s_tak >= 0.0)

    # 5. Proton decay PS_422 Fierz factor & Abbott-Wise 23/20 (SR) > 11/20 (SL)
    unif = solve_two_stage_unification("PS_422")
    pd_rep = compute_proton_decay_e_pi0(unif)
    assert abs(pd_rep.tau_e_pi0_yr - 7.02e34) / 6.85e34 < 0.02
    assert pd_rep.hyper_k_status == "TESTABLE_BY_HYPER_K_10YR"
    assert pd_rep.A_SR > pd_rep.A_SL

    # Direct check of Abbott-Wise U(1)_Y anomalous dimension ordering: gamma_1(SR)=23/20 > gamma_1(SL)=11/20
    a_hi = np.array([40.0, 40.0, 40.0])
    a_lo = np.array([59.0, 29.6, 8.5])
    b_sm = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0])
    dt = math.log(1e16 / 91.1876)
    f_sr = _short_distance_rg_factor(a_hi, a_lo, np.array([23.0 / 20.0, 9.0 / 4.0, 2.0]), b_sm, dt)
    f_sl = _short_distance_rg_factor(a_hi, a_lo, np.array([11.0 / 20.0, 9.0 / 4.0, 2.0]), b_sm, dt)
    assert f_sr > f_sl > 1.0


# =============================================================================
# 4. Leptogenesis Boltzmann & BDP Analytic Regressions
# =============================================================================


def test_leptogenesis_weak_washout_and_large_k_analytic() -> None:
    from intertwiner.spin10_leptogenesis_cosmo import (
        _bdp_efficiency_analytic,
        _solve_flavored_boltzmann_ode,
    )

    eps_v = np.array([1e-6], dtype=np.float64)
    K_v = np.array([1e-3], dtype=np.float64)
    C_mat = np.array([[1.0]], dtype=np.float64)

    # Weak-washout K=1e-3 must yield positive efficiency kappa = -N_{B-L}/(eps * N_eq(0)) for both thermal and zero
    n_th, n_n1_th = _solve_flavored_boltzmann_ode(eps_v, K_v, C_mat, initial_abundance="thermal")
    n_z0, n_n1_z0 = _solve_flavored_boltzmann_ode(eps_v, K_v, C_mat, initial_abundance="zero")
    kappa_th = -float(np.sum(n_th)) / float(eps_v[0])
    kappa_z0 = -float(np.sum(n_z0)) / float(eps_v[0])
    assert math.isfinite(kappa_th) and kappa_th > 0.5
    assert math.isfinite(kappa_z0) and kappa_z0 > 0.0
    assert math.isfinite(n_n1_th) and math.isfinite(n_n1_z0)

    # _bdp_efficiency_analytic must not overflow at K=5000 and must scale as O(K^2) for small K (zero init)
    kap_big_th = _bdp_efficiency_analytic(5000.0, initial_abundance="thermal")
    kap_big_z0 = _bdp_efficiency_analytic(5000.0, initial_abundance="zero")
    assert math.isfinite(kap_big_th) and 0.0 < kap_big_th < 1e-2
    assert math.isfinite(kap_big_z0) and 0.0 < kap_big_z0 < 1e-2

    k1, k2 = 1e-3, 2e-3
    kap1 = _bdp_efficiency_analytic(k1, initial_abundance="zero")
    kap2 = _bdp_efficiency_analytic(k2, initial_abundance="zero")
    # O(K^2) scaling => ratio kap(2K)/kap(K) ~ 4
    assert 3.5 < (kap2 / kap1) < 4.5


# =============================================================================
# 5. GAP/SLA Lie, Anomalies, Global U(1) Scaling & Injection Regressions
