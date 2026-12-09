from __future__ import annotations

from fractions import Fraction

import numpy as np
import sympy as sp
import torch

from intertwiner.blackboard_ast import ExactRational, sympy_to_ast
from intertwiner.clifford_bridge_proposer import (
    CliffordBivectorAlgebra,
    CliffordEmbeddingResult,
    find_clifford_bivector_embedding,
    propose_clifford_bridge_morphism,
    synthesize_clifford_casimirs,
)
from intertwiner.clifford_spinor_bridge import (
    CliffordSpinorRepresentation,
    _compute_witten_su2_parity,
    analyze_spinor_embedding,
    propose_chiral_clifford_bridge,
)
from intertwiner.jet_sindy_poincare import (
    CandidateInvariant,
    DynamicalInvariantSpec,
    SymbolDecl,
    SymmetryGenerator,
)


def test_clifford_u1_embedding_and_small_scale_snapping() -> None:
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
        (1, 2, 3): Fraction(1, 20),
        (2, 1, 3): Fraction(-1, 20),
        (2, 3, 1): Fraction(1, 20),
        (3, 2, 1): Fraction(-1, 20),
        (3, 1, 2): Fraction(1, 20),
        (1, 3, 2): Fraction(-1, 20),
    }
    emb_small = find_clifford_bivector_embedding(
        CliffordBivectorAlgebra(3, 0), ["T1", "T2", "T3"], small_su2, num_restarts=10, seed=7
    )
    assert emb_small.exact_symbolic_verified and emb_small.W_rational is not None

    emb_u1 = find_clifford_bivector_embedding(
        CliffordBivectorAlgebra(3, 0), ["Z"], {}, num_restarts=4, seed=1
    )
    assert emb_u1.exact_symbolic_verified and emb_u1.W_rational is not None

    borel_t = {(1, 2, 2): Fraction(2), (2, 1, 2): Fraction(-2)}
    emb_b = find_clifford_bivector_embedding(
        CliffordBivectorAlgebra(2, 1), ["H", "E"], borel_t, num_restarts=8, seed=1
    )
    assert emb_b.exact_symbolic_verified and emb_b.W_rational is not None


def test_clifford_witten_su2_parity_and_boost_invariance() -> None:
    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    T = []
    for sk in (s1, s2, s3):
        m = np.zeros((4, 4), dtype=np.complex128)
        m[:2, :2] = -0.5j * sk
        T.append(m)
    Z = np.diag([0.5j, 0.5j, -0.5j, -0.5j])
    for c in (0.0, 1.0, 5.0):
        rho_anom = np.stack([T[0] + c * Z, T[1], T[2], Z], axis=0)
        f_c = np.zeros((4, 4, 4), dtype=np.float64)
        f_c[0, 1, 2] = f_c[1, 2, 0] = f_c[2, 0, 1] = 1.0
        f_c[1, 0, 2] = f_c[0, 2, 1] = f_c[2, 1, 0] = -1.0
        f_c[1, 2, 3], f_c[2, 1, 3] = -c, c
        assert _compute_witten_su2_parity(rho_anom, f_c, True) == 1

    alg5 = CliffordBivectorAlgebra(5, 0)
    rep5 = CliffordSpinorRepresentation(alg5)
    assert _compute_witten_su2_parity(rep5.sigmas_np, alg5.S_t.cpu().numpy(), True) == 1

    alg31 = CliffordBivectorAlgebra(3, 1)
    rep31 = CliffordSpinorRepresentation(alg31)
    su2_W = np.zeros((3, alg31.m), dtype=np.float64)
    for idx, pair in enumerate([(0, 1), (0, 2), (1, 2)]):
        su2_W[idx, alg31.pair_to_idx[pair]] = 1.0
    boost = alg31.spin_adjoint_matrix(
        torch.tensor([0.0, 0.0, 0.6, 0.0, -0.4, 0.3], dtype=torch.float64)
    ).cpu().numpy()
    rho_boost = rep31.lift_bivectors(su2_W @ boost.T, sector="S+").cpu().numpy()
    f_su2 = np.zeros((3, 3, 3), dtype=np.float64)
    f_su2[0, 1, 2] = f_su2[1, 2, 0] = f_su2[2, 0, 1] = 1.0
    f_su2[1, 0, 2] = f_su2[2, 1, 0] = f_su2[0, 2, 1] = -1.0
    assert _compute_witten_su2_parity(rho_boost, f_su2, False) == 1


def test_clifford_chiral_spinor_bridge_empty_and_so4_obstruction() -> None:
    rep4 = CliffordSpinorRepresentation(CliffordBivectorAlgebra(4, 0))
    r0 = analyze_spinor_embedding(rep4, [], [], {}, sector="S+")
    assert r0.sector_dim == 2 and r0.weyl_commutator_err == 0.0

    so4_spec = DynamicalInvariantSpec(
        phase_symbols=[SymbolDecl(name="x")],
        jet_order=1,
        ambient_dim=1,
        intrinsic_dim_est=1.0,
        invariant_count_gap=0,
        noise_scale_plateau=(0.01, 0.1),
        structure_constants={
            "A1,A2->A3": ExactRational(p=1),
            "A2,A3->A1": ExactRational(p=1),
            "A3,A1->A2": ExactRational(p=1),
            "B1,B2->B3": ExactRational(p=1),
            "B2,B3->B1": ExactRational(p=1),
            "B3,B1->B2": ExactRational(p=1),
        },
    )
    bad_ch = propose_chiral_clifford_bridge(so4_spec, (3, 0, 0), sector="Dirac")
    assert (not bad_ch.accepted) and all(not c.exact_symbolic_match for c in bad_ch.spinor_report.checks)


def test_clifford_sl2r_casimir_synthesis() -> None:
    h, e, f = sp.symbols("h e f")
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
    spec = DynamicalInvariantSpec(
        source_complex_hash="sl2r_test",
        phase_symbols=[SymbolDecl(name="h"), SymbolDecl(name="e"), SymbolDecl(name="f")],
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
