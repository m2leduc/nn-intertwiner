from __future__ import annotations

import asyncio
import dataclasses
import math
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent

# =============================================================================
# 1. blackboard_ast.py — Canonical Grlex, Antisymmetry & CAS Round-Trips
# =============================================================================

def test_blackboard_ast_dedup_and_cas_roundtrips() -> None:
    from intertwiner.blackboard_ast import (
        ExactRational,
        Op,
        Rat,
        Sym,
        ast_to_gap,
        ast_to_sage,
        ast_to_sympy,
        canonicalize_ast,
        gap_to_ast,
        hash_expr_ast,
        sage_to_ast,
        sympy_to_ast,
    )

    x, y = sp.symbols("x y")
    ast_a = sympy_to_ast(2 * y**2 + 2 * x**2 + 4 * x * y)
    ast_b = sympy_to_ast(0.3333333333 * x**2 + 0.6666666667 * x * y + 0.3333333333 * y**2)
    c_a, h_a = hash_expr_ast(ast_a, make_monic=True)
    _, h_b = hash_expr_ast(ast_b, make_monic=True)
    assert h_a == h_b

    # Antisymmetry & collapse
    _, h_br1 = hash_expr_ast(Op("commutator", Op("mul", Rat(2), Sym("T2")), Sym("T1")), make_monic=True)
    _, h_br2 = hash_expr_ast(Op("commutator", Sym("T1"), Sym("T2")), make_monic=True)
    assert h_br1 == h_br2
    assert canonicalize_ast(Op("commutator", Sym("T1"), Sym("T1"))) == Rat(0)
    assert canonicalize_ast(Op("wedge", Sym("F"), Sym("F"))) == Op("wedge", Sym("F"), Sym("F"))

    # Bidirectional SymPy / GAP / SageMath hash preservation
    canon_eq, h_eq = hash_expr_ast(gap_to_ast("3*x^2 - 6*y = 3*x*y - 9"), make_monic=True)
    assert hash_expr_ast(sympy_to_ast(ast_to_sympy(canon_eq)))[1] == h_eq
    assert hash_expr_ast(gap_to_ast(ast_to_gap(canon_eq)))[1] == h_eq
    assert hash_expr_ast(sage_to_ast(ast_to_sage(canon_eq)))[1] == h_eq

    # Strict float rejection
    with pytest.raises(ValueError):
        ExactRational.from_float(math.pi, tol=1e-12, max_denominator=100)

# =============================================================================
# 2. gap_lie_verifier.py, gap_sla_branching.py, gap_sla_chain.py (Offline Exact)
# =============================================================================

def test_gap_lie_sla_branching_and_e6_chain_offline() -> None:
    from intertwiner.blackboard_ast import ExactRational
    from intertwiner.gap_lie_verifier import (
        canonicalize_cartan_spec,
        compute_jacobiator,
        exact_symmetric_inertia,
        normalize_structure_constants,
        so_killing_signature,
    )
    from intertwiner.gap_sla_branching import (
        BranchingTerm,
        ChiralMultiplet,
        CosetEmbeddingSpec,
        compute_reductive_anomalies,
        fundamental_weight_gram_matrix,
    )
    from intertwiner.gap_sla_chain import (
        ChainStepSpec,
        SymmetryBreakingChainSpec,
        _make_offline_e6_chain_steps,
        matmul_q,
        verify_symmetry_breaking_chain,
    )

    F = Fraction

    # Exact Killing inertia & Cartan low-rank isomorphisms
    assert exact_symmetric_inertia([
        [F(0), F(4), F(0)],
        [F(4), F(0), F(0)],
        [F(0), F(0), F(8)],
    ]) == (2, 1, 0)
    assert so_killing_signature(3, 1) == (3, 3, 0)
    assert canonicalize_cartan_spec("D2") == (("A1", "A1"), 0)
    assert canonicalize_cartan_spec("A2 + A1 + U1") == (("A1", "A2"), 1)

    # Jacobi defect witness
    bad_sc = {
        "T1,T2->T3": ExactRational(p=1, q=1),
        "T2,T3->T1": ExactRational(p=1, q=1),
        "T3,T1->T1": ExactRational(p=1, q=1),
    }
    _, tensor, antisym_w = normalize_structure_constants(bad_sc, ["T1", "T2", "T3"])
    assert antisym_w is None
    assert compute_jacobiator(tensor, 3, 1, 2, 3) != {}

    # 5-channel SM 1-generation anomaly cancellation
    b_a2 = [[F(2), F(-1)], [F(-1), F(2)]]
    b_a1 = [[F(2)]]
    sm_grams = [fundamental_weight_gram_matrix(b_a2), fundamental_weight_gram_matrix(b_a1)]
    sm_gen = [
        BranchingTerm(((1, 0), (1,)), (3, 2), (F(1, 6),), 1),
        BranchingTerm(((0, 1), (0,)), (3, 1), (F(-2, 3),), 1),
        BranchingTerm(((0, 1), (0,)), (3, 1), (F(1, 3),), 1),
        BranchingTerm(((0, 0), (1,)), (1, 2), (F(-1, 2),), 1),
        BranchingTerm(((0, 0), (0,)), (1, 1), (F(1, 1),), 1),
    ]
    anom = compute_reductive_anomalies([("A", 2), ("A", 1)], sm_grams, 1, sm_gen)
    assert anom.all_local_vanish and anom.all_global_vanish

    # Offline 3-step E6 -> SO(10)xU1 -> SU(5)xU1^2 -> SMxU1^2 chain verification
    e6_spec = SymmetryBreakingChainSpec(
        canonical_hash="test_e6_chain",
        uv_cartan_type="E6",
        steps=[
            ChainStepSpec(
                step_name="E6_to_SO10_x_U1psi",
                target_factor_index=0,
                target_subgroup_cartan="D5 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[6]),
                u1_labels=["U1_psi"],
            ),
            ChainStepSpec(
                step_name="SO10_to_SU5_x_U1chi",
                target_factor_index=0,
                target_subgroup_cartan="A4 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[5]),
                u1_labels=["U1_chi"],
            ),
            ChainStepSpec(
                step_name="SU5_to_SM",
                target_factor_index=0,
                target_subgroup_cartan="A2 + A1 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[3]),
                u1_labels=["U1_Y"],
            ),
        ],
        chiral_spectrum=[ChiralMultiplet(parent_irrep=[1, 0, 0, 0, 0, 0], multiplicity=1)],
    )
    offline_steps = _make_offline_e6_chain_steps()
    cert, analysis = verify_symmetry_breaking_chain(e6_spec, step_results_override=offline_steps)
    assert cert.verdict == "PASS" and analysis is not None
    assert analysis.final_u1_gut_normalizations == {
        "U1_psi": F(24, 1),
        "U1_chi": F(40, 1),
        "U1_Y": F(5, 3),
    }
    g_wt = fundamental_weight_gram_matrix(offline_steps[0].parent_bilinear_mat)
    assert matmul_q(analysis.uv_coroot_metric, g_wt) == [
        [F(1 if i == j else 0) for j in range(6)] for i in range(6)
    ]

# =============================================================================
# 3. rg_beta_generator.py + jet_sindy_poincare.py — Exact RG & AI Poincare SINDy
# =============================================================================

def test_rg_beta_generator_and_jet_sindy_recovery() -> None:
    from intertwiner.blackboard_ast import ExactRational
    from intertwiner.gap_sla_branching import BranchingTerm, ChiralMultiplet
    from intertwiner.gap_sla_chain import ChainStageReport
    from intertwiner.jet_sindy_poincare import analyze_jet_trajectories
    from intertwiner.rg_beta_generator import (
        MatterMultiplet,
        build_rg_system_from_stage,
        find_exact_2loop_fixed_points,
        simulate_rg_trajectories,
    )

    F = Fraction
    sm_stage = ChainStageReport(
        step_index=1,
        step_name="SM_exact",
        active_simple_factors=(("A", 2), ("A", 1)),
        u1_labels=("U1_Y",),
        step_lifted_matrix=[],
        composed_projection_matrix=[],
        u1_killing_gram=[[F(5, 6)]],
        u1_gut_normalizations={"U1_Y": F(5, 3)},
        u1_semisimple_cross_gram=[],
        is_u1_orthogonal=True,
        is_u1_centralizing=True,
        branching_by_uv_hw={
            (1,): [
                BranchingTerm(((1, 0), (1,)), (3, 2), (F(1, 6),), 1),
                BranchingTerm(((0, 1), (0,)), (3, 1), (F(-2, 3),), 1),
                BranchingTerm(((0, 1), (0,)), (3, 1), (F(1, 3),), 1),
                BranchingTerm(((0, 0), (1,)), (1, 2), (F(-1, 2),), 1),
                BranchingTerm(((0, 0), (0,)), (1, 1), (F(1, 1),), 1),
            ]
        },
        anomaly_report=None,
    )
    higgs = MatterMultiplet(
        field_kind="complex_scalar",
        factor_weights=((0, 0), (1,)),
        factor_dims=(1, 2),
        u1_charges=(ExactRational(p=1, q=2),),
        multiplicity=1,
    )
    sm_rg = build_rg_system_from_stage(
        sm_stage,
        uv_fermion_spectrum=[ChiralMultiplet(parent_irrep=[1], multiplicity=3)],
        extra_ir_matter=[higgs],
    )
    assert sm_rg.one_loop_b == {"a_A2_0": F(-7, 1), "a_A1_1": F(-19, 6), "a_U1_Y": F(41, 10)}
    assert sm_rg.two_loop_B["a_A2_0"]["a_A2_0"] == F(-26, 1)

    # Banks-Zaks exact 2-loop rational fixed point for SU(3), Nf=16
    bz_stage = ChainStageReport(
        step_index=1, step_name="BZ", active_simple_factors=(("A", 2),), u1_labels=(),
        step_lifted_matrix=[], composed_projection_matrix=[], u1_killing_gram=[],
        u1_gut_normalizations={}, u1_semisimple_cross_gram=[],
        is_u1_orthogonal=True, is_u1_centralizing=True,
        branching_by_uv_hw={(1, 0): [BranchingTerm(((1, 0),), (3,), (), 1), BranchingTerm(((0, 1),), (3,), (), 1)]},
        anomaly_report=None,
    )
    bz_rg = build_rg_system_from_stage(bz_stage, uv_fermion_spectrum=[ChiralMultiplet(parent_irrep=[1, 0], multiplicity=16)])
    fps = find_exact_2loop_fixed_points(bz_rg)
    assert len(fps) == 1 and fps[0].a_star["a_A2_0"] == ExactRational(p=1, q=302)

    # Jet-Space SINDy exact 1-loop AST recovery + AI Poincare dimension gap
    rng = np.random.default_rng(7)
    trajs = []
    for _ in range(8):
        init_a = {
            "a_A2_0": float(rng.uniform(0.0014, 0.0021)),
            "a_A1_1": float(rng.uniform(0.0025, 0.0045)),
            "a_U1_Y": float(rng.uniform(0.0025, 0.0045)),
        }
        _, jets = simulate_rg_trajectories(
            sm_rg, init_a, t_span=(math.log(1e16), math.log(1e3)), num_points=45, loop_order=1, jet_order=2
        )
        trajs.append(jets)

    art = analyze_jet_trajectories(
        trajs,
        source_complex_hash="sm_rg_test",
        symbol_order=sm_rg.coupling_names,
        manifold_traj_index=0,
        sindy_poly_degree=3,
        invariant_poly_degree=1,
        include_inverse_invariants=True,
        sym_poly_degree=2,
        ai_poincare_steps=350,
    )
    assert art.sindy_field.vector_field_hashes == sm_rg.beta_hashes_1loop
    assert len(art.spec.conserved_invariants) >= 1
    assert all(inv.max_drift_dh_dt < 1e-10 for inv in art.spec.conserved_invariants)

# =============================================================================
# 4. clifford_bridge_proposer.py, clifford_spinor_bridge.py, clifford_yukawa_higgs.py
# =============================================================================

def test_clifford_bivector_spinor_and_yukawa_higgs() -> None:
    from intertwiner.blackboard_ast import ExactRational
    from intertwiner.clifford_bridge_proposer import (
        CliffordBivectorAlgebra,
        SpinEquivariantBivectorLayer,
        propose_clifford_bridge_morphism,
    )
    from intertwiner.clifford_spinor_bridge import (
        CliffordSpinorRepresentation,
        SpinEquivariantSpinorBilinearLayer,
        analyze_spinor_embedding,
        build_spin10_u5_or_sm_bivectors,
    )
    from intertwiner.clifford_yukawa_higgs import (
        Spin10SMMassAnalyzer,
        Spin10YukawaBasis,
        analyze_higgs_breaking_pattern,
    )
    from intertwiner.jet_sindy_poincare import DynamicalInvariantSpec, SymbolDecl

    # 1. Exact Spin(3,1) bivector & spinor layer equivariance
    alg31 = CliffordBivectorAlgebra(3, 1)
    rep31 = CliffordSpinorRepresentation(alg31)
    assert max(rep31.verify_clifford_axioms().values()) < 1e-14

    biv_layer = SpinEquivariantBivectorLayer(alg31, c_in=3, c_out=2)
    sp_layer = SpinEquivariantSpinorBilinearLayer(rep31, c_spin_in=2, c_biv_in=2, c_spin_out=2, sector="Dirac")
    torch.manual_seed(0)
    x_b = torch.randn(2, 3, alg31.m, dtype=torch.float64, device=alg31.device)
    psi = torch.randn(2, 2, rep31.dirac_dim, dtype=torch.complex128, device=alg31.device)
    th = torch.randn(alg31.m, dtype=torch.float64, device=alg31.device) * 0.2
    Ad_R = alg31.spin_adjoint_matrix(th)
    R_sp = rep31.spin_rotor(th, sector="Dirac")
    with torch.no_grad():
        assert float(torch.max(torch.abs(biv_layer(x_b @ Ad_R.T) - biv_layer(x_b) @ Ad_R.T))) < 1e-12
        lhs_s = sp_layer.forward_spinor(torch.einsum("ij,...cj->...ci", R_sp, psi), x_b[:, :2] @ Ad_R.T)
        rhs_s = torch.einsum("ij,...cj->...ci", R_sp, sp_layer.forward_spinor(psi, x_b[:, :2]))
        assert float(torch.max(torch.abs(lhs_s - rhs_s))) < 1e-12

    # 2. Real-form obstruction: sl(2,R) rejected in Cl(3,0), accepted in Cl(2,1)
    sl2r = DynamicalInvariantSpec(
        source_complex_hash="sl2r",
        phase_symbols=[SymbolDecl(name="x")],
        jet_order=1, ambient_dim=1, intrinsic_dim_est=1.0, invariant_count_gap=0,
        noise_scale_plateau=(0.01, 0.1),
        structure_constants={
            "H,E->E": ExactRational(p=2, q=1),
            "H,F->F": ExactRational(p=-2, q=1),
            "E,F->H": ExactRational(p=1, q=1),
        },
    )
    assert not propose_clifford_bridge_morphism(sl2r, (3, 0, 0), num_restarts=6, seed=3).accepted
    assert propose_clifford_bridge_morphism(sl2r, (2, 1, 0), num_restarts=10, seed=3).accepted

    # 3. Spin(10) Weyl 16 chiral branching & Cl(10,0) Yukawa/Higgs breaking
    alg10, sm_names, sm_W, sm_sc = build_spin10_u5_or_sm_bivectors("sm_u1x")
    spin10 = CliffordSpinorRepresentation(alg10)
    rep_sm = analyze_spinor_embedding(spin10, sm_names, sm_W, sm_sc, sector="S+")
    assert rep_sm.irrep_dims_sorted == (6, 3, 3, 2, 1, 1)
    assert rep_sm.is_net_chiral and rep_sm.is_anomaly_free

    basis = Spin10YukawaBasis(spinor_rep=spin10)
    assert max(basis.cc.verify_axioms().values()) < 1e-14
    assert max(basis.verify_orthonormality_and_symmetry().values()) < 1e-13

    sm_ana = Spin10SMMassAnalyzer(basis)
    singlets = sm_ana.find_su3_u1em_neutral_vev_subspaces()
    assert (singlets["10_S"].shape[0], singlets["120_A"].shape[0], singlets["126bar_S"].shape[0]) == (2, 4, 4)

    # Exact Georgi-Jarlskog -3 relation on 126bar_S
    m_126 = sm_ana.extract_fermion_masses(10.0 * sm_ana.M_Sigma_u_126 + 2.0 * sm_ana.M_Sigma_d_126 + 1e14 * sm_ana.M_Delta_R_126)
    assert abs(m_126.ratio_e_over_d - (-3.0)) < 1e-12
    assert abs(m_126.ratio_nuD_over_u - (-3.0)) < 1e-12

    u1_y_45 = sm_W[sm_names.index("U1_Y")]
    rep_sm_higgs = analyze_higgs_breaking_pattern(
        basis, stage_name="SO10_to_SM", yukawa_vev_matrices=[sm_ana.M_Delta_R_126], adjoint_45_vevs=[u1_y_45]
    )
    assert rep_sm_higgs.accepted and rep_sm_higgs.unbroken_dim == 12 and rep_sm_higgs.u1_center_dim == 1

# =============================================================================
# 5. equivariant_simplicial_gnn.py — Exact Gauge/Permutation Equivariance & OOD
# =============================================================================

def test_equivariant_simplicial_gnn_and_qec_tanner() -> None:
    from intertwiner.equivariant_simplicial_gnn import (
        EquivariantTannerNeuralBP,
        GaugeEquivariantSimplicialLayer,
        TorusCellComplex2D,
        coarse_grain_su2_2x2,
        compute_plaquette_holonomies,
        gauge_transform_links,
        random_su2,
        run_qec_tanner_rg_experiment,
        run_su2_simplicial_rg_experiment,
    )
    from intertwiner.gap_lie_verifier import AlgebraicSpecRef

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cplx4 = TorusCellComplex2D(4, device=dev)
    assert cplx4.d1_z.matmul_is_zero(cplx4.d2_z)

    # Exact SU(2) gauge equivariance + 2x2 coarse-grained plaquette invariance
    gen = torch.Generator(device=dev).manual_seed(11)
    U = random_su2((2, cplx4.n1), dev, gen)
    omega = random_su2((2, cplx4.n0), dev, gen)
    layer = GaugeEquivariantSimplicialLayer().to(dev)
    with torch.no_grad():
        lhs = layer(cplx4, gauge_transform_links(cplx4, U, omega), dt=0.25)
        rhs = gauge_transform_links(cplx4, layer(cplx4, U, dt=0.25), omega)
        assert float(torch.max(torch.abs(lhs - rhs))) < 1e-13
        c2, U_c1 = coarse_grain_su2_2x2(cplx4, lhs)
        _, U_c2 = coarse_grain_su2_2x2(cplx4, rhs)
        _, tr1 = compute_plaquette_holonomies(c2, U_c1)
        _, tr2 = compute_plaquette_holonomies(c2, U_c2)
        assert float(torch.max(torch.abs(tr1 - tr2))) < 1e-13

    # SU(2) simplicial RG + zero-shot QEC Tanner transfer d=4 -> d=6
    su2_art = run_su2_simplicial_rg_experiment(
        AlgebraicSpecRef(canonical_hash="alg_a1", cartan_type="A1"),
        L=4, batch_size=6, flow_steps=16, layer=layer, device=dev,
    )
    assert len(su2_art.jet_samples) == 16

    bp = EquivariantTannerNeuralBP(n_iters=4).to(dev)
    qec_art = run_qec_tanner_rg_experiment(
        AlgebraicSpecRef(canonical_hash="alg_z2", cartan_type="U1"),
        L=6, p_grid=(0.03, 0.07, 0.11), n_shots=32, decoder=bp, device=dev,
    )
    assert qec_art.spec.code_params == {"n": 72, "k": 2, "d_bound": 6}

# =============================================================================
# 6. spin10_yukawa_observables.py & spin10_yukawa_optimizer.py (NO & IO)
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
    assert np.max(np.abs(fit.Y10.imag)) < 1e-12
    assert fit.Y120 is not None and np.max(np.abs(fit.Y120.real)) < 1e-12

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
        assert abs(ast_v - derivs[name]) / max(1e-15, abs(derivs[name])) < 1e-12

    # 2. Degenerate Takagi + 3-threshold UV->M_Z decoupling + IO shooting + BlobStore
    rng = np.random.default_rng(5)
    Q = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))[0]
    M_deg = Q @ np.diag([4e11, 4e11, 1e13]) @ Q.T
    U_t, s_t = takagi_factorization(M_deg)
    assert np.max(np.abs(U_t @ np.diag(s_t) @ U_t.T - M_deg)) < 1e-11 * np.max(np.abs(M_deg))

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
    with pytest.raises(BlobIntegrityError):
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
# 8. lean4_verifier_plugin.py, lean4_sindy_conservation.py, unified_blackboard_worker.py,
#    blackboard_worker.py, blackboard_controller.py & spin10_yukawa_blackboard.py
# =============================================================================

def test_unified_dispatcher_lean4_compilation_and_4arm_controller_offline(tmp_path: Path) -> None:
    from intertwiner.blackboard_ast import sympy_to_ast
    from intertwiner.blackboard_controller import InMemoryBlackboardStore
    from intertwiner.blackboard_worker import canonical_payload_hash
    from intertwiner.clifford_bridge_proposer import BridgeMorphism, CommutingCheck
    from intertwiner.equivariant_simplicial_gnn import DiscreteComplexSpec, TorusCellComplex2D
    from intertwiner.jet_sindy_poincare import (
        CandidateInvariant,
        DynamicalInvariantSpec,
        SymbolDecl,
    )
    from intertwiner.lean4_sindy_conservation import Lean4ConservationPlugin
    from intertwiner.off_blackboard_store import LocalArtifactStore
    from intertwiner.spin10_yukawa_blackboard import (
        YukawaAdaptiveHyperparams,
        YukawaOuterSearchController,
        _rat_ast,
    )
    from intertwiner.spin10_yukawa_optimizer import OptimizerConfig
    from intertwiner.unified_blackboard_worker import UnifiedGateDispatcher

    # 1. Verify UnifiedGateDispatcher MRO combines Lean 4 + Yukawa/RG violation mapping
    dispatcher = UnifiedGateDispatcher()
    assert isinstance(dispatcher.lean_plugin, Lean4ConservationPlugin)

    # Compile offline Lean 4 bundles across all 4 artifact kinds
    cplx = TorusCellComplex2D(4)
    disc_payload = DiscreteComplexSpec(
        complex_type="CELL_GAUGE_COMPLEX",
        canonical_graph_hash=cplx.canonical_graph_hash,
        max_dim=2,
        boundary_ops={1: cplx.d1_z, 2: cplx.d2_z},
    ).model_dump(mode="json")
    h_disc = canonical_payload_hash("DISCRETE_COMPLEX", disc_payload)
    assert dispatcher.evaluate(canonical_hash=h_disc, artifact_kind="DISCRETE_COMPLEX", payload=disc_payload).verdict == "PASS"
    disc_bundle = dispatcher.lean_plugin.compile_artifact_bundle("DISCRETE_COMPLEX", disc_payload)
    assert "boundary_sq_zero_d1_d2" in disc_bundle.theorem_names

    # SINDy Laurent RG conservation bundle compilation
    a1, a2 = sp.symbols("a1 a2")
    dyn_payload = DynamicalInvariantSpec(
        source_complex_hash=h_disc,
        phase_symbols=[SymbolDecl(name="a1"), SymbolDecl(name="a2")],
        jet_order=1, ambient_dim=2, intrinsic_dim_est=1.0, invariant_count_gap=1,
        noise_scale_plateau=(0.01, 0.1),
        conserved_invariants=[
            CandidateInvariant(expr=sympy_to_ast(a1**(-1) - sp.Rational(42, 19) * a2**(-1)), complexity_nodes=6, max_drift_dh_dt=0.0)
        ],
    ).model_dump(mode="json")
    dyn_payload["vector_field_ast"] = {
        "a1": sympy_to_ast(-14 * a1**2).model_dump(mode="json"),
        "a2": sympy_to_ast(sp.Rational(-19, 3) * a2**2).model_dump(mode="json"),
    }
    rg_lean_bundle = dispatcher.lean_plugin.compile_artifact_bundle("DYNAMICAL_INVARIANT", dyn_payload)
    assert "sindy_quot_conservation_inv_0" in rg_lean_bundle.theorem_names

    # 2. End-to-end 4-arm YukawaOuterSearchController with UnifiedGateDispatcher + BlobStore
    store = InMemoryBlackboardStore(dispatcher=dispatcher)
    blob_store = LocalArtifactStore(tmp_path / "ctrl_blobs")

    # Inject RG_HIGGS_INSTABILITY counterexample -> confirm UnifiedGateDispatcher maps it
    bad_bridge = BridgeMorphism(
        source_hash="uv_spin10_cl10_0",
        target_hash="ir_mz_IO_loop2_bad_lam",
        morphism_kind="RG_FLOW_LIFT",
        symbol_dictionary={"RG_Min_Higgs_Lambda": _rat_ast(-0.2)},
        commuting_checks=[
            CommutingCheck(
                source_op="coupled_rg_higgs_stability_bound",
                target_op="min_mu lambda(mu) >= -0.050",
                discrepancy_norm=0.15,
                exact_symbolic_match=False,
            )
        ],
    )

    async def _drive() -> None:
        bad_h = await store.submit(
            artifact_kind="BRIDGE_MORPHISM",
            payload=bad_bridge.model_dump(mode="json"),
            producer_module="rg_generator",
            model_version="test_bad_lam",
            precision_mode="fp64",
            ood_regime_tag="test_bad_lam",
            invariance_class="STRICT_INVARIANT",
        )
        assert store.artifacts[bad_h].epistemic_state == "REFUTED"
        assert store.feedback_rows[0][0].violation_code == "RG_HIGGS_INSTABILITY"

        hp = YukawaAdaptiveHyperparams(
            batch_size=6, adam_steps=60, top_k_polish=1, lbfgs_steps=15, basin_hops=0,
            shooting_rounds=2, rg_points_per_segment=15, lam_gut=0.04,
            max_chi2_accept=1e4, max_mz_chi2_accept=1e4,
        )
        ctrl = YukawaOuterSearchController(store, blob_store=blob_store, yukawa_hyperparams=hp, seed=7)
        ctrl.yukawa_addon.config_by_hash[bad_h] = OptimizerConfig(mode="M1_10_126", ordering="IO")

        summaries = await ctrl.run(max_rounds=2)
        assert summaries[0].was_repair and summaries[0].selected_arm == "yukawa_fit"
        assert ctrl.yukawa_addon.hp.lam_gut > 0.04
        assert blob_store.verify_all()["verified_count"] >= 3
        assert blob_store.verify_all()["corrupt_count"] == 0

    asyncio.run(_drive())

# =============================================================================
# 9. SQL DDL Static Structural Verification (blackboard_schema.sql & migration)
# =============================================================================

def test_sql_ddl_files_present_and_complete() -> None:
    sql_dir = ROOT_DIR / "src" / "intertwiner" / "sql"
    schema_sql = (sql_dir / "01_blackboard_schema.sql").read_text(encoding="utf-8")
    blob_sql = (sql_dir / "02_artifact_blobs_migration.sql").read_text(encoding="utf-8")

    for required in [
        "CREATE TABLE blackboard_artifacts",
        "CREATE TABLE verification_certificates",
        "CREATE TABLE verification_jobs",
        "CREATE TABLE counterexample_feedback",
        "CREATE TABLE expr_ast_index",
        "CREATE VIEW v_cross_module_invariant_matches",
        "t_guard_artifact_immutability",
        "t_apply_verification_certificate",
    ]:
        assert required in schema_sql, f"Missing {required} in 01_blackboard_schema.sql"

    for required in [
        "CREATE TABLE artifact_blobs",
        "CREATE TABLE artifact_blob_links",
        "blob_kind_enum",
    ]:
        assert required in blob_sql, f"Missing {required} in 02_artifact_blobs_migration.sql"

# =============================================================================
# 10. Optional Live External-Service Integration Tests (--run-live)
# =============================================================================

@pytest.mark.gap
def test_live_gap_lie_and_sla_e6_chain() -> None:
    from intertwiner.blackboard_ast import ExactRational
    from intertwiner.gap_lie_verifier import (
        AlgebraicSpecRef,
        DynamicalSpecRef,
        verify_structure_constants_against_algebraic_spec,
    )
    from intertwiner.gap_sla_branching import ChiralMultiplet, CosetEmbeddingSpec
    from intertwiner.gap_sla_chain import (
        ChainStepSpec,
        SymmetryBreakingChainSpec,
        verify_symmetry_breaking_chain,
    )

    su2_sc = {
        "T1,T2->T3": ExactRational(p=1, q=1),
        "T2,T3->T1": ExactRational(p=1, q=1),
        "T3,T1->T2": ExactRational(p=1, q=1),
    }
    cert, an = verify_structure_constants_against_algebraic_spec(
        DynamicalSpecRef(canonical_hash="live_su2", generator_names=["T1", "T2", "T3"], structure_constants=su2_sc),
        AlgebraicSpecRef(canonical_hash="live_a1", cartan_type="A1"),
        real_form_policy="compact",
    )
    assert cert.verdict == "PASS" and an is not None and an.killing_signature == (0, 3, 0)

    e6_spec = SymmetryBreakingChainSpec(
        canonical_hash="live_e6_chain",
        uv_cartan_type="E6",
        steps=[
            ChainStepSpec(
                step_name="E6_to_SO10_x_U1psi",
                target_factor_index=0,
                target_subgroup_cartan="D5 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[6]),
                u1_labels=["U1_psi"],
            ),
            ChainStepSpec(
                step_name="SO10_to_SU5_x_U1chi",
                target_factor_index=0,
                target_subgroup_cartan="A4 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[5]),
                u1_labels=["U1_chi"],
            ),
            ChainStepSpec(
                step_name="SU5_to_SM",
                target_factor_index=0,
                target_subgroup_cartan="A2 + A1 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[3]),
                u1_labels=["U1_Y"],
            ),
        ],
        chiral_spectrum=[ChiralMultiplet(parent_irrep=[1, 0, 0, 0, 0, 0], multiplicity=1)],
        normalize_u1_primitive=True,
    )
    c_cert, c_an = verify_symmetry_breaking_chain(e6_spec)
    assert c_cert.verdict == "PASS" and c_an is not None

@pytest.mark.lean4
def test_live_lean4_formal_proof_upgrades_and_rejection() -> None:
    from intertwiner.blackboard_ast import sympy_to_ast
    from intertwiner.blackboard_worker import canonical_payload_hash
    from intertwiner.equivariant_simplicial_gnn import DiscreteComplexSpec, TorusCellComplex2D
    from intertwiner.jet_sindy_poincare import CandidateInvariant, DynamicalInvariantSpec, SymbolDecl
    from intertwiner.lean4_sindy_conservation import compile_sindy_conservation_bundle
    from intertwiner.unified_blackboard_worker import UnifiedGateDispatcher

    dispatcher = UnifiedGateDispatcher()

    # 1. boundary_sq == 0 formal proof
    cplx = TorusCellComplex2D(4)
    disc_payload = DiscreteComplexSpec(
        complex_type="CELL_GAUGE_COMPLEX",
        canonical_graph_hash=cplx.canonical_graph_hash,
        max_dim=2,
        boundary_ops={1: cplx.d1_z, 2: cplx.d2_z},
    ).model_dump(mode="json")
    h_disc = canonical_payload_hash("DISCRETE_COMPLEX", disc_payload)
    r_lean = dispatcher.evaluate(
        canonical_hash=h_disc,
        artifact_kind="DISCRETE_COMPLEX",
        payload=disc_payload,
        requested_gate="LEAN4",
        current_epistemic_state="SYMBOLIC_PASS",
    )
    assert r_lean.verdict == "PASS" and r_lean.granted_state == "FORMALLY_PROVEN"

    # 2. Exact Laurent RG conservation dh/dt = 0 formal proof + false-claim rejection
    a1, a2 = sp.symbols("a1 a2")
    vf = {"a1": sympy_to_ast(-14 * a1**2), "a2": sympy_to_ast(sp.Rational(-19, 3) * a2**2)}
    dyn_payload = DynamicalInvariantSpec(
        source_complex_hash=h_disc,
        phase_symbols=[SymbolDecl(name="a1"), SymbolDecl(name="a2")],
        jet_order=1, ambient_dim=2, intrinsic_dim_est=1.0, invariant_count_gap=1,
        noise_scale_plateau=(0.01, 0.1),
        conserved_invariants=[
            CandidateInvariant(expr=sympy_to_ast(a1**(-1) - sp.Rational(42, 19) * a2**(-1)), complexity_nodes=6, max_drift_dh_dt=0.0)
        ],
    ).model_dump(mode="json")
    dyn_payload["vector_field_ast"] = {k: v.model_dump(mode="json") for k, v in vf.items()}
    h_dyn = canonical_payload_hash("DYNAMICAL_INVARIANT", dyn_payload)
    r_rg = dispatcher.evaluate(
        canonical_hash=h_dyn,
        artifact_kind="DYNAMICAL_INVARIANT",
        payload=dyn_payload,
        requested_gate="LEAN4",
        current_epistemic_state="SYMBOLIC_PASS",
    )
    assert r_rg.verdict == "PASS" and r_rg.granted_state == "FORMALLY_PROVEN"

    bad_bundle = compile_sindy_conservation_bundle(vf, [sympy_to_ast(a1 + a2)], phase_symbol_order=["a1", "a2"])
    assert not dispatcher.lean_plugin.run_lean_bundle(bad_bundle).ok

@pytest.mark.postgres
def test_live_postgres_two_stage_worker_and_blob_registration(tmp_path: Path) -> None:
    import psycopg

    from intertwiner.blackboard_worker import BlackboardGateway
    from intertwiner.equivariant_simplicial_gnn import DiscreteComplexSpec, TorusCellComplex2D
    from intertwiner.off_blackboard_store import LocalArtifactStore, register_blob_in_postgres
    from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport
    from intertwiner.unified_blackboard_worker import UnifiedAsyncBlackboardWorker, UnifiedGateDispatcher

    dsn = os.environ["BLACKBOARD_TEST_DSN"]

    async def _run_pg() -> None:
        # Submit a valid DISCRETE_COMPLEX, process Stage-1 AUTO (and optional Stage-2 LEAN4)
        gw = BlackboardGateway(dsn)
        cplx = TorusCellComplex2D(4)
        disc_spec = DiscreteComplexSpec(
            complex_type="CELL_GAUGE_COMPLEX",
            canonical_graph_hash=cplx.canonical_graph_hash,
            max_dim=2,
            boundary_ops={1: cplx.d1_z, 2: cplx.d2_z},
        )
        h_disc = await gw.submit_artifact(
            artifact_kind="DISCRETE_COMPLEX",
            payload_obj=disc_spec,
            producer_module="equivariant_gnn",
            model_version="pytest_pg_v1",
            precision_mode="fp64",
            ood_regime_tag="pytest_L4",
            invariance_class="STRICT_INVARIANT",
        )

        worker = UnifiedAsyncBlackboardWorker(
            dsn, dispatcher=UnifiedGateDispatcher(), auto_enqueue_lean4=True
        )
        async with await psycopg.AsyncConnection.connect(dsn) as conn:
            while await worker.process_one_job(conn):
                pass
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT epistemic_state FROM blackboard_artifacts WHERE canonical_hash = %s",
                    (h_disc,),
                )
                state = (await cur.fetchone())[0]
        assert state in ("SYMBOLIC_PASS", "FORMALLY_PROVEN")

        # Register a LocalArtifactStore blob linked to h_disc in PostgreSQL
        b_store = LocalArtifactStore(tmp_path / "pg_blobs")
        dummy_b = GUTYukawaBoundaryExport(
            bridge_hash=h_disc, config_label="pg_test", v_ew_gev=174.104,
            Y_u=np.eye(3, dtype=np.complex128), Y_d=np.eye(3, dtype=np.complex128),
            Y_e=np.eye(3, dtype=np.complex128), Y_nu=np.eye(3, dtype=np.complex128),
            M_R_gev=np.eye(3, dtype=np.complex128) * 1e12,
            M_L_gev=np.zeros((3, 3), dtype=np.complex128),
            M_nu_light_ev=np.zeros((3, 3), dtype=np.complex128),
        )
        rec = b_store.put_gut_boundary(dummy_b)
        await register_blob_in_postgres(dsn, rec, artifact_hash=h_disc, link_role="gut_boundary")

    asyncio.run(_run_pg())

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
        M_R_gev=np.array([[3e10, 5e10, 1e11], [5e10, 2e11, 4e11], [1e11, 4e11, 2e12]], dtype=np.complex128),
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.zeros((3, 3), dtype=np.complex128),
    )

    two_st = run_two_stage_coupled_gut_to_ir_rg(
        boundary, chain="PS_422", loop_order=2, points_per_segment=20
    )
    assert not two_st.coupled_rg.hit_landau_pole
    assert len(two_st.coupled_rg.thresholds) == 3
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

