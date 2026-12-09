from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
import torch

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
    gen = torch.Generator(device=alg31.device).manual_seed(0)
    x_b = torch.randn(2, 3, alg31.m, dtype=torch.float64, device=alg31.device, generator=gen)
    psi = torch.randn(2, 2, rep31.dirac_dim, dtype=torch.complex128, device=alg31.device, generator=gen)
    th = torch.randn(alg31.m, dtype=torch.float64, device=alg31.device, generator=gen) * 0.2
    Ad_R = alg31.spin_adjoint_matrix(th)
    R_sp = rep31.spin_rotor(th, sector="Dirac")
    with torch.no_grad():
        torch.testing.assert_close(biv_layer(x_b @ Ad_R.T), biv_layer(x_b) @ Ad_R.T, rtol=0.0, atol=1e-12)
        lhs_s = sp_layer.forward_spinor(torch.einsum("ij,...cj->...ci", R_sp, psi), x_b[:, :2] @ Ad_R.T)
        rhs_s = torch.einsum("ij,...cj->...ci", R_sp, sp_layer.forward_spinor(psi, x_b[:, :2]))
        torch.testing.assert_close(lhs_s, rhs_s, rtol=0.0, atol=1e-12)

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
    assert m_126.ratio_e_over_d == pytest.approx(-3.0, rel=0.0, abs=1e-12)
    assert m_126.ratio_nuD_over_u == pytest.approx(-3.0, rel=0.0, abs=1e-12)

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
        torch.testing.assert_close(lhs, rhs, rtol=0.0, atol=1e-13)
        c2, U_c1 = coarse_grain_su2_2x2(cplx4, lhs)
        _, U_c2 = coarse_grain_su2_2x2(cplx4, rhs)
        _, tr1 = compute_plaquette_holonomies(c2, U_c1)
        _, tr2 = compute_plaquette_holonomies(c2, U_c2)
        torch.testing.assert_close(tr1, tr2, rtol=0.0, atol=1e-13)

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
