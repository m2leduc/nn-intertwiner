from __future__ import annotations

from fractions import Fraction

import numpy as np
import sympy as sp
import torch

# =============================================================================
# 1. Formal & Epistemic Verification Gate Soundness (P2)
# =============================================================================


def test_pass3_epistemic_dispatcher_guards() -> None:
    from intertwiner.blackboard_ast import ExactRational, Op, Rat, Sym, sympy_to_ast
    from intertwiner.blackboard_worker import VerificationGateDispatcher
    from intertwiner.jet_sindy_poincare import (
        CandidateInvariant,
        DynamicalInvariantSpec,
        SymbolDecl,
        SymmetryGenerator,
    )

    disp = VerificationGateDispatcher()
    x, y = sp.symbols("x y")

    # 1. Zero vector field F == 0 fails Stage 1
    zero_vf = DynamicalInvariantSpec(
        phase_symbols=[SymbolDecl(name="x"), SymbolDecl(name="y")],
        jet_order=1,
        ambient_dim=2,
        intrinsic_dim_est=1.0,
        invariant_count_gap=1,
        noise_scale_plateau=(0.01, 0.1),
        vector_field_ast={"x": Rat(0), "y": Rat(0)},
        conserved_invariants=[
            CandidateInvariant(expr=sympy_to_ast(x**2 + y**2), complexity_nodes=5, max_drift_dh_dt=0.0)
        ],
    ).model_dump(mode="json")
    r_zero = disp.evaluate(canonical_hash="a" * 64, artifact_kind="DYNAMICAL_INVARIANT", payload=zero_vf)
    assert r_zero.verdict == "FAIL" and r_zero.counterexample_witness is not None
    assert r_zero.counterexample_witness["violation"] == "TRIVIAL_ZERO_VECTOR_FIELD"

    # 2. Bogus symmetry generator on valid invariant is caught in Stage 1
    bad_sym = DynamicalInvariantSpec(
        phase_symbols=[SymbolDecl(name="x"), SymbolDecl(name="y")],
        jet_order=1,
        ambient_dim=2,
        intrinsic_dim_est=1.0,
        invariant_count_gap=1,
        noise_scale_plateau=(0.01, 0.1),
        vector_field_ast={"x": Sym("y"), "y": Op("mul", Rat(-1), Sym("x"))},
        conserved_invariants=[
            CandidateInvariant(expr=sympy_to_ast(x**2 + y**2), complexity_nodes=5, max_drift_dh_dt=0.0)
        ],
        symmetry_generators=[
            SymmetryGenerator(name="L_fake", vector_field_ast={"x": Sym("x"), "y": Rat(0)}, commutator_residual_inf=0.0)
        ],
    ).model_dump(mode="json")
    assert disp.evaluate(canonical_hash="b" * 64, artifact_kind="DYNAMICAL_INVARIANT", payload=bad_sym).verdict == "FAIL"

    # 3. Missing GAP binary with ALGEBRAIC_SPEC parent returns UNDECIDED (never SYMBOLIC_PASS)
    disp_nogap = VerificationGateDispatcher(gap_binary="nonexistent_gap_bin_xyz")
    su2_dyn = DynamicalInvariantSpec(
        phase_symbols=[SymbolDecl(name="x")],
        jet_order=1,
        ambient_dim=1,
        intrinsic_dim_est=1.0,
        invariant_count_gap=0,
        noise_scale_plateau=(0.01, 0.1),
        structure_constants={
            "T1,T2->T3": ExactRational(p=1),
            "T2,T3->T1": ExactRational(p=1),
            "T3,T1->T2": ExactRational(p=1),
        },
    ).model_dump(mode="json")
    r_ng = disp_nogap.evaluate(
        canonical_hash="c" * 64,
        artifact_kind="DYNAMICAL_INVARIANT",
        payload=su2_dyn,
        parents=[{"canonical_hash": "d" * 64, "artifact_kind": "ALGEBRAIC_SPEC", "payload": {"cartan_type": "D5"}}],
    )
    assert r_ng.verdict == "UNDECIDED"

    # 4. Raw CosetAlgebraicSpec missing anomalies fails Stage 1
    r_coset = disp.evaluate(
        canonical_hash="2" * 64,
        artifact_kind="ALGEBRAIC_SPEC",
        payload={"cartan_type": "A4", "subgroup_cartan": "A2 + A1 + U1", "embedding": {"mode": "regular_levi", "omit_bourbaki_roots": [3]}},
    )
    assert r_coset.verdict == "FAIL" and r_coset.counterexample_witness is not None
    assert r_coset.counterexample_witness["violation"] == "MISSING_DECLARED_ANOMALY_FIELDS"


# =============================================================================
# 2. Clifford Algebra Parity (P3b)
# =============================================================================


def test_pass3_clifford_parity() -> None:
    from intertwiner.blackboard_ast import ExactRational
    from intertwiner.clifford_bridge_proposer import (
        CliffordBivectorAlgebra,
        find_clifford_bivector_embedding,
        propose_clifford_bridge_morphism,
    )
    from intertwiner.clifford_spinor_bridge import (
        CliffordSpinorRepresentation,
        _compute_witten_su2_parity,
        propose_chiral_clifford_bridge,
    )
    from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis, Spin10YukawaLayer
    from intertwiner.jet_sindy_poincare import DynamicalInvariantSpec, SymbolDecl

    # 1. d=1 U(1) emits non-empty commuting_checks & small scale f=1/20 embeds cleanly
    u1_spec = DynamicalInvariantSpec(
        phase_symbols=[SymbolDecl(name="x")],
        jet_order=1,
        ambient_dim=1,
        intrinsic_dim_est=1.0,
        invariant_count_gap=0,
        noise_scale_plateau=(0.01, 0.1),
        structure_constants={"Z,Z->Z": ExactRational(p=0)},
    )
    rep_u1 = propose_clifford_bridge_morphism(u1_spec, (3, 0, 0), num_restarts=4, seed=1)
    assert rep_u1.accepted and len(rep_u1.bridge.commuting_checks) == 1
    small_su2 = {
        (1, 2, 3): Fraction(1, 20), (2, 1, 3): Fraction(-1, 20),
        (2, 3, 1): Fraction(1, 20), (3, 2, 1): Fraction(-1, 20),
        (3, 1, 2): Fraction(1, 20), (1, 3, 2): Fraction(-1, 20),
    }
    emb_small = find_clifford_bivector_embedding(CliffordBivectorAlgebra(3, 0), ["T1", "T2", "T3"], small_su2, num_restarts=10, seed=7)
    assert emb_small.exact_symbolic_verified and emb_small.W_rational is not None

    # 5. Witten Z2 parity on Sp(4) = Spin(5) fundamental 4 & boosted SU(2) in Cl(3,1)
    alg5 = CliffordBivectorAlgebra(5, 0)
    rep5 = CliffordSpinorRepresentation(alg5)
    assert _compute_witten_su2_parity(rep5.sigmas_np, alg5.S_t.cpu().numpy(), True) == 1

    alg31 = CliffordBivectorAlgebra(3, 1)
    rep31 = CliffordSpinorRepresentation(alg31)
    su2_W = np.zeros((3, alg31.m), dtype=np.float64)
    for idx, pair in enumerate([(0, 1), (0, 2), (1, 2)]):
        su2_W[idx, alg31.pair_to_idx[pair]] = 1.0
    boost = alg31.spin_adjoint_matrix(torch.tensor([0.0, 0.0, 0.6, 0.0, -0.4, 0.3], dtype=torch.float64)).cpu().numpy()
    rho_boost = rep31.lift_bivectors(su2_W @ boost.T, sector="S+").cpu().numpy()
    f_su2 = np.zeros((3, 3, 3), dtype=np.float64)
    f_su2[0, 1, 2] = f_su2[1, 2, 0] = f_su2[2, 0, 1] = 1.0
    f_su2[1, 0, 2] = f_su2[2, 1, 0] = f_su2[0, 2, 1] = -1.0
    assert _compute_witten_su2_parity(rho_boost, f_su2, False) == 1

    # 6. Rejected d > m chiral bridge emits failing spinor check & Spin10YukawaLayer buffers are non-persistent
    so4_spec = DynamicalInvariantSpec(
        phase_symbols=[SymbolDecl(name="x")],
        jet_order=1,
        ambient_dim=1,
        intrinsic_dim_est=1.0,
        invariant_count_gap=0,
        noise_scale_plateau=(0.01, 0.1),
        structure_constants={
            "A1,A2->A3": ExactRational(p=1), "A2,A3->A1": ExactRational(p=1), "A3,A1->A2": ExactRational(p=1),
            "B1,B2->B3": ExactRational(p=1), "B2,B3->B1": ExactRational(p=1), "B3,B1->B2": ExactRational(p=1),
        },
    )
    bad_ch = propose_chiral_clifford_bridge(so4_spec, (3, 0, 0), sector="Dirac")
    assert (not bad_ch.accepted) and all(not c.exact_symbolic_match for c in bad_ch.spinor_report.checks)
    lay = Spin10YukawaLayer(Spin10YukawaBasis(device=torch.device("cpu")))
    assert "_E10_t" not in lay.state_dict()


# =============================================================================
# 4. Physics & Numerical Edge Regressions (P4a, P4b, P5)
