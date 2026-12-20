from __future__ import annotations

import time
from fractions import Fraction

import numpy as np
import pytest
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
from intertwiner.clifford_bridge_proposer.casimirs import _solve_intertwiner_nullspace_exact
from intertwiner.clifford_spinor_bridge import (
    CliffordSpinorRepresentation,
    _compute_witten_su2_parity,
    analyze_spinor_embedding,
    decompose_and_analyze_spinor_rep,
    propose_chiral_clifford_bridge,
)
from intertwiner.clifford_spinor_bridge.decomposition import _classify_irrep_reality
from intertwiner.clifford_spinor_bridge.witten import _decompose_compact_semisimple_ideals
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


def test_witten_fail_closed_on_cartan_failure_and_non_integer_dynkin() -> None:
    # 1. Failed Cartan decomposition on degenerate 4D structure constants raises ValueError
    with pytest.raises(ValueError, match="Failed to decompose compact semisimple algebra"):
        _decompose_compact_semisimple_ideals(np.zeros((4, 4, 4), dtype=np.float64))

    # 2. Non-integer Dynkin index and complex trace sum raise ValueError in _compute_witten_su2_parity
    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    rho_su2 = np.stack([-0.5j * s1, -0.5j * s2, -0.5j * s3], axis=0)
    f_su2 = np.zeros((3, 3, 3), dtype=np.float64)
    f_su2[0, 1, 2] = f_su2[1, 2, 0] = f_su2[2, 0, 1] = 1.0
    f_su2[1, 0, 2] = f_su2[2, 1, 0] = f_su2[0, 2, 1] = -1.0

    with pytest.raises(ValueError, match="Non-integer Dynkin index"):
        _compute_witten_su2_parity(np.sqrt(0.3) * rho_su2, f_su2, True)

    with pytest.raises(ValueError, match="Non-real quadratic trace sum"):
        _compute_witten_su2_parity((1.0 + 0.5j) * rho_su2, f_su2, False)

    # 3. decompose_and_analyze_spinor_rep fails closed (witten_su2_parity == -1, is_anomaly_free == False)
    decomp_bad = decompose_and_analyze_spinor_rep(
        torch.tensor(np.sqrt(0.3) * rho_su2, dtype=torch.complex128),
        ["T1", "T2", "T3"],
        f_su2,
    )
    assert decomp_bad.witten_su2_parity == -1
    assert not decomp_bad.is_anomaly_free
    # The internal Witten computation error is recorded, not silently dropped, so it
    # stays distinguishable from a genuine odd-parity (== 1) anomaly.
    assert decomp_bad.witten_parity_error is not None
    assert "Non-integer Dynkin index" in decomp_bad.witten_parity_error


def test_schur_reducible_reality_and_defective_non_unitary_span() -> None:
    # 1. Reducible direct sum (real + pseudoreal) is classified as "reducible", never "complex_chiral"
    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    # 3D real (adjoint so(3)) + 2D pseudoreal (fundamental su(2))
    L1 = np.array([[0, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.complex128)
    L2 = np.array([[0, 0, 1], [0, 0, 0], [-1, 0, 0]], dtype=np.complex128)
    L3 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0]], dtype=np.complex128)
    rho_red = np.zeros((3, 5, 5), dtype=np.complex128)
    for k, (rk, pk) in enumerate(zip((L1, L2, L3), (-0.5j * s1, -0.5j * s2, -0.5j * s3), strict=True)):
        rho_red[k, :3, :3] = rk
        rho_red[k, 3:, 3:] = pk
    assert _classify_irrep_reality(rho_red, is_irreducible=False) == "reducible"
    assert _classify_irrep_reality(rho_red, is_irreducible=True) == "reducible"

    # 2. Defective non-unitary representation (Jordan block) fails linear-independence span check
    jordan_rho = torch.tensor(
        [[[0.0, 1.0], [0.0, 0.0]]], dtype=torch.complex128
    )
    f_1 = np.zeros((1, 1, 1), dtype=np.float64)
    decomp_j = decompose_and_analyze_spinor_rep(jordan_rho, ["N"], f_1)
    assert not decomp_j.schur_completeness_ok
    assert decomp_j.irrep_components[0].reality == "reducible"


def test_casimirs_abelian_pfaffian_separator_sparse_nullspace_and_sheared_embedding() -> None:
    # 1. Closed abelian {} structure_constants accepted when symmetry_generators declared
    abelian_spec = DynamicalInvariantSpec(
        phase_symbols=[SymbolDecl(name="x")],
        jet_order=1,
        ambient_dim=1,
        intrinsic_dim_est=1.0,
        invariant_count_gap=0,
        noise_scale_plateau=(0.01, 0.1),
        symmetry_generators=[
            SymmetryGenerator(name="Z1", vector_field_ast={"x": sympy_to_ast(sp.Integer(1))}, commutator_residual_inf=0.0),
        ],
        structure_constants={},
    )
    rep_ab = propose_clifford_bridge_morphism(abelian_spec, (3, 0, 0), num_restarts=4, seed=2)
    assert rep_ab.accepted
    assert rep_ab.bridge.validity_constraints == []
    assert len(rep_ab.bridge.metric_axioms) == 3

    # Empty {} without symmetry_generators still rejected
    empty_spec = abelian_spec.model_copy(update={"symmetry_generators": []})
    with pytest.raises(ValueError, match="no symmetry_generators are declared"):
        propose_clifford_bridge_morphism(empty_spec, (3, 0, 0))

    # 2. Pfaffian label uses '_' separators (unambiguous for n >= 10)
    alg4 = CliffordBivectorAlgebra(4, 0)
    a1, a2, a3, b1, b2, b3 = sp.symbols("a1 a2 a3 b1 b2 b3")
    so4_sc_t = {
        (1, 2, 3): Fraction(1), (2, 1, 3): Fraction(-1),
        (2, 3, 1): Fraction(1), (3, 2, 1): Fraction(-1),
        (3, 1, 2): Fraction(1), (1, 3, 2): Fraction(-1),
        (4, 5, 6): Fraction(1), (5, 4, 6): Fraction(-1),
        (5, 6, 4): Fraction(1), (6, 5, 4): Fraction(-1),
        (6, 4, 5): Fraction(1), (4, 6, 5): Fraction(-1),
    }
    # Self-dual + anti-self-dual bivectors of Cl(4, 0)
    def _biv4(terms: dict[tuple[int, int], Fraction]) -> list[Fraction]:
        v = [Fraction(0)] * alg4.m
        for pair, val in terms.items():
            v[alg4.pair_to_idx[pair]] = val
        return v

    W_so4 = [
        _biv4({(0, 1): Fraction(1, 2), (2, 3): Fraction(1, 2)}),
        _biv4({(0, 2): Fraction(1, 2), (1, 3): Fraction(-1, 2)}),
        _biv4({(0, 3): Fraction(1, 2), (1, 2): Fraction(1, 2)}),
        _biv4({(0, 1): Fraction(1, 2), (2, 3): Fraction(-1, 2)}),
        _biv4({(0, 2): Fraction(1, 2), (1, 3): Fraction(1, 2)}),
        _biv4({(0, 3): Fraction(1, 2), (1, 2): Fraction(-1, 2)}),
    ]
    emb_so4 = CliffordEmbeddingResult(
        signature=(4, 0, 0),
        generator_names=("A1", "A2", "A3", "B1", "B2", "B3"),
        W_float=np.array([[float(v) for v in row] for row in W_so4], dtype=np.float64),
        W_rational=W_so4,
        homomorphism_loss_float=0.0,
        exact_symbolic_verified=True,
        bracket_checks=[],
        centralizer_dim=0,
        coset_complement_dim=0,
    )
    so4_spec = DynamicalInvariantSpec(
        phase_symbols=[SymbolDecl(name=nm) for nm in ("a1", "a2", "a3", "b1", "b2", "b3")],
        jet_order=1,
        ambient_dim=6,
        intrinsic_dim_est=4.0,
        invariant_count_gap=2,
        noise_scale_plateau=(0.01, 0.1),
        conserved_invariants=[
            CandidateInvariant(expr=sympy_to_ast(s), complexity_nodes=1, max_drift_dh_dt=0.0)
            for s in (a1, a2, a3, b1, b2, b3)
        ],
        symmetry_generators=[
            SymmetryGenerator(name="A1", vector_field_ast={"a2": sympy_to_ast(a3), "a3": sympy_to_ast(-a2)}, commutator_residual_inf=0.0),
            SymmetryGenerator(name="A2", vector_field_ast={"a3": sympy_to_ast(a1), "a1": sympy_to_ast(-a3)}, commutator_residual_inf=0.0),
            SymmetryGenerator(name="A3", vector_field_ast={"a1": sympy_to_ast(a2), "a2": sympy_to_ast(-a1)}, commutator_residual_inf=0.0),
            SymmetryGenerator(name="B1", vector_field_ast={"b2": sympy_to_ast(b3), "b3": sympy_to_ast(-b2)}, commutator_residual_inf=0.0),
            SymmetryGenerator(name="B2", vector_field_ast={"b3": sympy_to_ast(b1), "b1": sympy_to_ast(-b3)}, commutator_residual_inf=0.0),
            SymmetryGenerator(name="B3", vector_field_ast={"b1": sympy_to_ast(b2), "b2": sympy_to_ast(-b1)}, commutator_residual_inf=0.0),
        ],
    )
    synth4 = synthesize_clifford_casimirs(so4_spec, alg4, emb_so4, so4_sc_t)
    assert "Cl_Pf4_1_2_3_4" in synth4.pfaffian_4_asts

    # 3. Incremental sparse DomainMatrix intertwiner nullspace scales cleanly to d=8
    t0 = time.perf_counter()
    ad_8 = [sp.zeros(8, 8) for _ in range(8)]
    ad_8[0][1, 2] = 1
    ad_8[0][2, 1] = -1
    ns_8 = _solve_intertwiner_nullspace_exact(ad_8, ad_8, 8, 8)
    assert (time.perf_counter() - t0) < 1.0
    assert len(ns_8) > 0

    # 4. Ill-conditioned / sheared generator basis (natural min_sv < 0.3) converges cleanly
    # Basis: E1 = T1, E2 = T2, E3 = (1/5)*T3 + T1  =>  [E1,E2]=5*(E3-E1), [E2,E3]=(1/5)*E1+5*(E3-E1)...
    # Simpler orthogonal-sheared basis: E1 = T1, E2 = T2, E3 = (1/6)*T3 (min_sv = 1/6 < 0.3!)
    sheared_su2 = {
        (1, 2, 3): Fraction(6), (2, 1, 3): Fraction(-6),
        (2, 3, 1): Fraction(1, 6), (3, 2, 1): Fraction(-1, 6),
        (3, 1, 2): Fraction(1, 6), (1, 3, 2): Fraction(-1, 6),
    }
    emb_sh = find_clifford_bivector_embedding(
        CliffordBivectorAlgebra(3, 0), ["E1", "E2", "E3"], sheared_su2, num_restarts=10, seed=5
    )
    assert emb_sh.exact_symbolic_verified and emb_sh.W_rational is not None


def test_witten_basis_independent_sheared_noncompact_radical_and_c3_vs_b3() -> None:
    from intertwiner.clifford_spinor_bridge.witten import _compute_witten_su2_parity

    # 1. Sheared su(2) (+) sl(2, R) mixing compact and non-compact generators must detect parity == 1
    f = np.zeros((6, 6, 6), dtype=np.float64)
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        f[i, j, k] = 1.0
        f[j, i, k] = -1.0
    f[3, 4, 4] = 2.0
    f[4, 3, 4] = -2.0
    f[3, 5, 5] = -2.0
    f[5, 3, 5] = 2.0
    f[4, 5, 3] = 1.0
    f[5, 4, 3] = -1.0

    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    rho = np.zeros((6, 2, 2), dtype=np.complex128)
    rho[0], rho[1], rho[2] = -0.5j * s1, -0.5j * s2, -0.5j * s3
    assert _compute_witten_su2_parity(rho, f, False) == 1

    M = np.eye(6, dtype=np.float64)
    M[0, 4], M[1, 3], M[2, 5] = 2.0, -1.5, 3.0
    M_inv = np.linalg.inv(M)
    f_sh = np.einsum("pa,qb,abc,cr->pqr", M, M, f, M_inv, optimize=True)
    rho_sh = np.einsum("pa,aij->pij", M, rho, optimize=True)
    assert _compute_witten_su2_parity(rho_sh, f_sh, False) == 1

    # 2. Sheared su(2) (+) Heisenberg (nilpotent radical inside [g, g]) still detects parity == 1
    f_rad = np.zeros((6, 6, 6), dtype=np.float64)
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        f_rad[i, j, k] = 1.0
        f_rad[j, i, k] = -1.0
    f_rad[3, 4, 5] = 1.0
    f_rad[4, 3, 5] = -1.0
    M2 = np.eye(6, dtype=np.float64)
    M2[0, 5], M2[1, 3], M2[2, 4] = 2.5, -1.0, 0.7
    M2_inv = np.linalg.inv(M2)
    f_rad_sh = np.einsum("pa,qb,abc,cr->pqr", M2, M2, f_rad, M2_inv, optimize=True)
    rho_rad_sh = np.einsum("pa,aij->pij", M2, rho, optimize=True)
    assert _compute_witten_su2_parity(rho_rad_sh, f_rad_sh, False) == 1

    # 3. Compact C_3 = Sp(6) fundamental (2T = 1, anomalous) vs B_3 = SO(7) vector (anomaly-free)
    def _algebra_from_skew_mats(mats: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        d = len(mats)
        flat = np.column_stack([m.reshape(-1) for m in mats])
        f_out = np.zeros((d, d, d), dtype=np.float64)
        for a in range(d):
            for b in range(a + 1, d):
                comm = (mats[a] @ mats[b] - mats[b] @ mats[a]).reshape(-1)
                coef, _, _, _ = np.linalg.lstsq(flat, comm, rcond=None)
                assert float(np.linalg.norm(flat @ coef - comm)) < 1e-10
                f_out[a, b] = coef.real
                f_out[b, a] = -coef.real
        return np.stack(mats, axis=0), f_out

    # B_3 = so(7) (21 real antisymmetric 7x7 matrices)
    so7_mats: list[np.ndarray] = []
    for i in range(7):
        for j in range(i + 1, 7):
            m = np.zeros((7, 7), dtype=np.complex128)
            m[i, j] = 1.0
            m[j, i] = -1.0
            so7_mats.append(m)
    rho_b3, f_b3 = _algebra_from_skew_mats(so7_mats)
    assert _compute_witten_su2_parity(rho_b3, f_b3, True) == 0

    # C_3 = sp(6) compact form u(6) cap sp(6, C) (21 anti-Hermitian 6x6 matrices satisfying X^T J + J X = 0)
    J6 = np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])
    sp6_mats: list[np.ndarray] = []
    # Diagonal & off-diagonal A (skew-Hermitian 3x3) -> block diag(A, A.conj())
    for i in range(3):
        A = np.zeros((3, 3), dtype=np.complex128)
        A[i, i] = 1j
        sp6_mats.append(np.block([[A, np.zeros((3, 3))], [np.zeros((3, 3)), A.conj()]]))
    for i in range(3):
        for j in range(i + 1, 3):
            for val in (1.0, 1j):
                A = np.zeros((3, 3), dtype=np.complex128)
                A[i, j] = val
                A[j, i] = -val.conjugate()
                sp6_mats.append(np.block([[A, np.zeros((3, 3))], [np.zeros((3, 3)), A.conj()]]))
    # Symmetric complex B (6 real + 6 imag = 12 generators) -> [[0, B], [-B.conj(), 0]]
    for i in range(3):
        for j in range(i, 3):
            for val in (1.0, 1j):
                B = np.zeros((3, 3), dtype=np.complex128)
                B[i, j] = val
                B[j, i] = val
                M_sp = np.block([[np.zeros((3, 3)), B], [-B.conj(), np.zeros((3, 3))]])
                assert float(np.max(np.abs(M_sp.T @ J6 + J6 @ M_sp))) < 1e-12
                sp6_mats.append(M_sp)
    assert len(sp6_mats) == 21
    rho_c3, f_c3 = _algebra_from_skew_mats(sp6_mats)
    assert _compute_witten_su2_parity(rho_c3, f_c3, True) == 1


def test_chiral_bridge_structural_ok_is_not_vacuous(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    import intertwiner.clifford_spinor_bridge.bridge as bridge_mod
    from intertwiner.blackboard_ast import ExactRational, Rat
    from intertwiner.clifford_bridge_proposer import (
        BridgeMorphism,
        BridgeProposalReport,
        CliffordEmbeddingResult,
        InvariantBridgeSynthesis,
    )
    from intertwiner.clifford_spinor_bridge.decomposition import SpinorEmbeddingReport
    from intertwiner.jet_sindy_poincare import DynamicalInvariantSpec, SymbolDecl

    spec = DynamicalInvariantSpec(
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
        },
    )
    fake_emb = CliffordEmbeddingResult(
        signature=(3, 0, 0),
        generator_names=("A1", "A2", "A3"),
        W_float=np.ones((3, 1), dtype=np.float64),
        W_rational=None,
        homomorphism_loss_float=0.0,
        exact_symbolic_verified=True,
        bracket_checks=[],
        centralizer_dim=0,
        coset_complement_dim=0,
    )
    fake_bridge = BridgeMorphism(
        morphism_kind="RG_FLOW_LIFT",
        symbol_dictionary={"x": Rat(0)},
        commuting_checks=[],
    )
    fake_biv = BridgeProposalReport(
        bridge=fake_bridge,
        bridge_hash="b" * 64,
        embedding=fake_emb,
        invariants=InvariantBridgeSynthesis(
            strict_scalar_indices=(),
            has_adjoint_multiplet=False,
            casimir_2_ast=None,
            casimir_2_hash=None,
            matched_scalar_invariant_index=None,
            pfaffian_4_asts={},
            invariant_checks=[],
        ),
        accepted=True,
    )
    monkeypatch.setattr(bridge_mod, "propose_clifford_bridge_morphism", lambda *a, **k: fake_biv)
    # Spinor report with NO checks at all: the structural all() over an empty filtered
    # list would be vacuously True — the proposal must still be rejected.
    clean_report = SpinorEmbeddingReport(
        signature=(3, 0, 0),
        sector="Dirac",
        sector_dim=8,
        homomorphism_err=0.0,
        weyl_commutator_err=0.0,
        is_unitary_compact=True,
        irrep_components=(),
        irrep_dims_sorted=(),
        is_net_chiral=True,
        anomaly_grav_max=0.0,
        anomaly_cubic_max=0.0,
        is_anomaly_free=True,
        checks=(),
        witten_su2_parity=0,
        schur_completeness_ok=True,
    )
    monkeypatch.setattr(bridge_mod, "analyze_spinor_embedding", lambda *a, **k: clean_report)
    rep = bridge_mod.propose_chiral_clifford_bridge(spec, (3, 0, 0), sector="Dirac")
    assert rep.spinor_report.checks == ()
    assert not rep.accepted


def test_spinor_checks_keep_true_residual_not_masked_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    import intertwiner.clifford_spinor_bridge.embedding_analysis as ea_mod
    from intertwiner.clifford_spinor_bridge.decomposition import SpinorDecompositionResult

    rep4 = CliffordSpinorRepresentation(CliffordBivectorAlgebra(4, 0))

    fake_decomp = SpinorDecompositionResult(
        is_unitary_compact=True,
        irrep_components=(),
        irrep_dims_sorted=(),
        is_net_chiral=False,
        anomaly_grav_max=5e-8,
        anomaly_cubic_max=3e-8,
        witten_su2_parity=0,
        is_anomaly_free=True,
        grav_tol=1e-6,
        cubic_tol=1e-6,
        schur_completeness_ok=True,
        schur_invariance_err=0.0,
    )
    monkeypatch.setattr(ea_mod, "decompose_and_analyze_spinor_rep", lambda *a, **k: fake_decomp)
    rep = ea_mod.analyze_spinor_embedding(rep4, [], [], {}, sector="S+")
    by_op = {c.source_op: c for c in rep.checks}
    grav_chk = by_op["spinor_S+_grav_anomaly"]
    cubic_chk = by_op["spinor_S+_cubic_anomaly"]
    # Passing checks must still report the TRUE measured residual (diagnostics), not a
    # masked 0.0 — while the boolean exact_symbolic_match still reflects the pass.
    assert grav_chk.discrepancy_norm == 5e-8 and grav_chk.exact_symbolic_match is True
    assert cubic_chk.discrepancy_norm == 3e-8 and cubic_chk.exact_symbolic_match is True


def test_clifford_casimir_rational_proportionality_and_symbolic_pass() -> None:
    from intertwiner.blackboard_worker import VerificationGateDispatcher

    x, y, z = sp.symbols("x y z")
    # 2/5 * (x^2 + y^2 + z^2) is proportional (not equal) to monic Cl_Casimir_2
    scaled_inv = sp.Rational(2, 5) * (x**2 + y**2 + z**2)
    other_inv = (x**2 + y**2 + z**2) ** 2
    so3_sc = {
        "L1,L2->L3": ExactRational(p=1), "L2,L1->L3": ExactRational(p=-1),
        "L2,L3->L1": ExactRational(p=1), "L3,L2->L1": ExactRational(p=-1),
        "L3,L1->L2": ExactRational(p=1), "L1,L3->L2": ExactRational(p=-1),
    }
    spec = DynamicalInvariantSpec(
        phase_symbols=[SymbolDecl(name="x"), SymbolDecl(name="y"), SymbolDecl(name="z")],
        jet_order=1,
        ambient_dim=3,
        intrinsic_dim_est=2.0,
        invariant_count_gap=1,
        noise_scale_plateau=(0.01, 0.1),
        conserved_invariants=[
            CandidateInvariant(expr=sympy_to_ast(x), complexity_nodes=1, max_drift_dh_dt=0.0),
            CandidateInvariant(expr=sympy_to_ast(y), complexity_nodes=1, max_drift_dh_dt=0.0),
            CandidateInvariant(expr=sympy_to_ast(z), complexity_nodes=1, max_drift_dh_dt=0.0),
            CandidateInvariant(expr=sympy_to_ast(other_inv), complexity_nodes=5, max_drift_dh_dt=0.0),
            CandidateInvariant(expr=sympy_to_ast(scaled_inv), complexity_nodes=5, max_drift_dh_dt=0.0),
        ],
        symmetry_generators=[
            SymmetryGenerator(name="L1", vector_field_ast={"y": sympy_to_ast(z), "z": sympy_to_ast(-y)}, commutator_residual_inf=0.0),
            SymmetryGenerator(name="L2", vector_field_ast={"z": sympy_to_ast(x), "x": sympy_to_ast(-z)}, commutator_residual_inf=0.0),
            SymmetryGenerator(name="L3", vector_field_ast={"x": sympy_to_ast(y), "y": sympy_to_ast(-x)}, commutator_residual_inf=0.0),
        ],
        structure_constants=so3_sc,
    )
    rep = propose_clifford_bridge_morphism(spec, (3, 0, 0), num_restarts=8, seed=42)
    assert rep.accepted
    assert rep.invariants.matched_scalar_invariant_index == 4
    assert len(rep.bridge.validity_constraints) == 2
    assert all(c.formal_equation is not None for c in rep.bridge.commuting_checks)

    disp = VerificationGateDispatcher(gap_binary="nonexistent_gap_bin_xyz")
    gate_res = disp.evaluate(
        canonical_hash="e" * 64,
        artifact_kind="BRIDGE_MORPHISM",
        payload=rep.bridge.model_dump(mode="json"),
    )
    assert gate_res.verdict == "PASS"
    assert gate_res.verifier_engine == "SYMPY"
    assert gate_res.granted_state == "SYMBOLIC_PASS"
    assert "BRIDGE_VALIDITY_CONSTRAINTS_PROVEN" in gate_res.checked_axioms
