from __future__ import annotations

import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
import torch
from pydantic import ValidationError

ROOT_DIR = Path(__file__).resolve().parent.parent


# =============================================================================
# 1. Cold-Interpreter Import Isolation, AST Hardening & SQL DDL Checks (P1)
# =============================================================================


def test_pass3_cold_imports_ast_idempotence_and_sql_guards() -> None:
    from intertwiner.blackboard_ast import (
        ExactRational,
        ExprAST,
        Op,
        Rat,
        Sym,
        canonicalize_ast,
        gap_to_ast,
        hash_expr_ast,
        rat_ast_bounded,
    )

    # 1. Cold-interpreter import isolation (blocks circular ImportError regressions)
    for mod in (
        "blackboard_ast",
        "off_blackboard_store",
        "rg_gauge_yukawa",
        "rg_gauge_yukawa_blackboard",
        "spin10_yukawa_blackboard",
    ):
        subprocess.run([sys.executable, "-c", f"import intertwiner.{mod}"], check=True)

    # 2. Sym("I") hashing, x/2 dedup, le/lt & monic mul idempotence, repeated non-poly folding
    assert hash_expr_ast(Sym("I"))[0] == Sym("I")
    assert len(hash_expr_ast(Op("mul", Sym("I"), Sym("x")))[1]) == 64
    assert (
        hash_expr_ast(gap_to_ast("x/2 + y^2/2"))[1]
        == hash_expr_ast(gap_to_ast("(1/2)*x + (1/2)*y^2"))[1]
    )

    e_le = Op("le", Op("mul", Rat(2), Op("trace", Sym("A"))), Op("mul", Rat(-2), Op("trace", Sym("B"))))
    c_le = canonicalize_ast(e_le, make_monic=True)
    assert canonicalize_ast(c_le, make_monic=True) == c_le

    e_mul = Op("mul", Rat(2), Op("add", Op("mul", Rat(3), Op("trace", Sym("A"))), Op("mul", Rat(3), Sym("x"))))
    c_mul = canonicalize_ast(e_mul, make_monic=True)
    assert canonicalize_ast(c_mul, make_monic=True) == c_mul

    assert (
        hash_expr_ast(Op("mul", Op("trace", Sym("F")), Op("trace", Sym("F"))))[1]
        == hash_expr_ast(Op("pow", Op("trace", Sym("F")), Rat(2)))[1]
    )

    # 3. rat_ast_bounded smooth precision across [1e-12, 1e-4] including [5e-7, 1e-6)
    for val in (1.2e-11, 6.12e-10, 4.9e-7, 5.1e-7, 9.9e-7, 2.5e-5):
        node = rat_ast_bounded(val)
        assert isinstance(node.value, ExactRational)
        approx = node.value.p / node.value.q
        assert abs(approx - val) / val < 1e-3, (val, approx)

    # 4. Non-leaf ExprAST rejects literal value
    with pytest.raises(ValidationError):
        ExprAST(op="add", value="bogus", args=[Sym("x")])

    # 5. SQL DDL hardening checks
    schema_sql = (ROOT_DIR / "src" / "intertwiner" / "sql" / "01_blackboard_schema.sql").read_text(encoding="utf-8")
    blob_sql = (ROOT_DIR / "src" / "intertwiner" / "sql" / "02_artifact_blobs_migration.sql").read_text(encoding="utf-8")
    for token in (
        "residual_l2 <> 'NaN'::DOUBLE PRECISION",
        "pg_advisory_xact_lock",
        "t_forbid_provenance_mutation",
        "t_forbid_expr_ast_mutation",
        "chk_formally_proven_requires_lean4",
        "chk_symbolic_pass_requires_symbolic_engine",
        "a.invariance_class <> 'GAUGE_FIXED_REP'",
    ):
        assert token in schema_sql, f"Missing {token!r} in 01_blackboard_schema.sql"
    for token in ("chk_blob_kind_storage_format", "t_forbid_blob_link_update"):
        assert token in blob_sql, f"Missing {token!r} in 02_artifact_blobs_migration.sql"


# =============================================================================
# 2. Formal & Epistemic Verification Gate Soundness (P2)
# =============================================================================


def test_pass3_epistemic_and_lean4_vacuity_dos_guards() -> None:
    from intertwiner.blackboard_ast import ExactRational, Op, Rat, Sym, sympy_to_ast
    from intertwiner.blackboard_worker import VerificationGateDispatcher
    from intertwiner.clifford_bridge_proposer import BridgeMorphism, CommutingCheck
    from intertwiner.jet_sindy_poincare import (
        CandidateInvariant,
        DynamicalInvariantSpec,
        SymbolDecl,
        SymmetryGenerator,
    )
    from intertwiner.lean4_sindy_conservation import (
        Lean4ConservationPlugin,
        compile_sindy_conservation_bundle,
    )

    disp = VerificationGateDispatcher()
    plugin = Lean4ConservationPlugin()
    x, y = sp.symbols("x y")

    # 1. Zero vector field F == 0 fails Stage 1 and emits in-kernel non-zero obligation in Lean 4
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
    b_zero = compile_sindy_conservation_bundle({"x": Rat(0), "y": Rat(0)}, [sympy_to_ast(x**2 + y**2)])
    assert "sindy_vf_nonzero" in b_zero.theorem_names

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

    # 4. Pre-budget bq ** k exponentiation DoS rejected in < 100 ms
    t0 = time.perf_counter()
    with pytest.raises(ValueError):
        compile_sindy_conservation_bundle({"x": Sym("x")}, [Op("pow", Rat(1, 2), Rat(10**9))])
    with pytest.raises(ValueError):
        compile_sindy_conservation_bundle({"x": Sym("x")}, [Op("pow", Rat(1, 2), Rat(-(10**9)))])
    assert (time.perf_counter() - t0) < 0.2

    # 5. BRIDGE_MORPHISM cannot jump from NUMERICAL_PASS or decoupled validity_constraints to FORMALLY_PROVEN
    fake_bridge = BridgeMorphism(
        source_hash="e" * 64,
        target_hash="f" * 64,
        morphism_kind="DUALITY_INTERTWINER",
        symbol_dictionary={"k": Rat(1)},
        commuting_checks=[
            CommutingCheck(source_op="a", target_op="b", discrepancy_norm=0.0, exact_symbolic_match=True)
        ],
        validity_constraints=[Op("eq", sympy_to_ast((x + y) ** 2), sympy_to_ast(x**2 + 2 * x * y + y**2))],
    ).model_dump(mode="json")
    assert plugin.verify_artifact(
        canonical_hash="1" * 64, artifact_kind="BRIDGE_MORPHISM", payload=fake_bridge, current_epistemic_state="NUMERICAL_PASS"
    ).verdict == "UNDECIDED"
    assert plugin.verify_artifact(
        canonical_hash="1" * 64, artifact_kind="BRIDGE_MORPHISM", payload=fake_bridge, current_epistemic_state="SYMBOLIC_PASS"
    ).verdict == "UNDECIDED"

    # 6. Sym("I") refused by integer Lean 4 compiler & raw CosetAlgebraicSpec missing anomalies fails Stage 1
    with pytest.raises(ValueError, match="Imaginary unit"):
        compile_sindy_conservation_bundle({"x": Sym("x")}, [Op("mul", Sym("I"), Sym("x"))])
    r_coset = disp.evaluate(
        canonical_hash="2" * 64,
        artifact_kind="ALGEBRAIC_SPEC",
        payload={"cartan_type": "A4", "subgroup_cartan": "A2 + A1 + U1", "embedding": {"mode": "regular_levi", "omit_bourbaki_roots": [3]}},
    )
    assert r_coset.verdict == "FAIL" and r_coset.counterexample_witness is not None
    assert r_coset.counterexample_witness["violation"] == "MISSING_DECLARED_ANOMALY_FIELDS"


# =============================================================================
# 3. Lie / GAP / SLA & Clifford Algebra Parity (P3a + P3b)
# =============================================================================


def test_pass3_gap_sla_and_clifford_parity() -> None:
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
    from intertwiner.gap_lie_verifier import normalize_structure_constants
    from intertwiner.gap_sla_branching import (
        BranchingTerm,
        CosetAlgebraicSpec,
        CosetEmbeddingSpec,
        ReductiveBranchingRule,
        ReductiveIrrep,
        _canonical_factor_index_pairs,
        build_gap_sla_step_script,
        compare_branching_rules_global,
        verify_coset_branching_and_anomalies,
    )
    from intertwiner.gap_sla_chain import (
        ChainStepSpec,
        SymmetryBreakingChainSpec,
        verify_symmetry_breaking_chain,
    )
    from intertwiner.jet_sindy_poincare import DynamicalInvariantSpec, SymbolDecl

    # 1. Offset integer keys do not fabricate phantom central U(1)s
    names, _, w = normalize_structure_constants(
        {"10,11->12": ExactRational(p=1), "11,12->10": ExactRational(p=1), "12,10->11": ExactRational(p=1)}
    )
    assert w is None and names == ["10", "11", "12"]

    # 2. Order-independent Dynkin index comparison & full D4 S3 triality (8_v <-> 8_s)
    assert _canonical_factor_index_pairs((("A", 1), ("A", 1)), (Fraction(3), Fraction(1))) == (
        _canonical_factor_index_pairs((("A", 1), ("A", 1)), (Fraction(1), Fraction(3)))
    )
    rule_d4 = ReductiveBranchingRule(
        parent_irrep=[1, 0, 0, 0, 0],
        children=[(ReductiveIrrep(dynkin_labels=[1, 0, 0, 0]), 1)],
    )
    actual_d4 = {(1, 0, 0, 0, 0): [BranchingTerm(((0, 0, 1, 0),), (8,), (), 1)]}
    assert compare_branching_rules_global([rule_d4], actual_d4, simple_factors=(("D", 4),)) == []

    # 3. Non-canonical SLA alias guard & invalid specs return structured FAIL certificates
    with pytest.raises(ValueError, match="canonical SLA parent type"):
        build_gap_sla_step_script("D", 3, CosetEmbeddingSpec(mode="sla_database"), ("A2",), [[0, 1, 0]], "/tmp/d3.json")
    c_coset, _, _ = verify_coset_branching_and_anomalies(
        CosetAlgebraicSpec(
            canonical_hash="a" * 64,
            cartan_type="D2",
            subgroup_cartan="A1",
            embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[1]),
        )
    )
    assert c_coset.verdict == "FAIL" and c_coset.verifier_engine == "GAP_SLA"
    c_chain, _ = verify_symmetry_breaking_chain(
        SymmetryBreakingChainSpec(
            canonical_hash="b" * 64,
            uv_cartan_type="D2",
            steps=[ChainStepSpec(step_name="s1", target_subgroup_cartan="A1", embedding=CosetEmbeddingSpec(omit_bourbaki_roots=[1]))],
        )
    )
    assert c_chain.verdict == "FAIL" and c_chain.verifier_engine == "GAP_SLA_CHAIN"

    # 4. d=1 U(1) emits non-empty commuting_checks & small scale f=1/20 embeds cleanly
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
