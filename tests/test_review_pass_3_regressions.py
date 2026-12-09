from __future__ import annotations

import asyncio
import dataclasses
import math
import os
import subprocess
import sys
import threading
import time
import uuid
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
# =============================================================================


def test_pass3_physics_rg_yukawa_unification_lepto_and_cosmo() -> None:
    from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
    from intertwiner.gap_sla_branching import BranchingTerm, ChiralMultiplet
    from intertwiner.gap_sla_chain import ChainStageReport
    from intertwiner.rg_beta_generator import build_rg_system_from_stage, find_exact_2loop_fixed_points
    from intertwiner.rg_gauge_yukawa import (
        INV_16PI2_SQ,
        CoupledRGState,
        _decouple_heaviest_rhn,
        compute_coupled_betas,
    )
    from intertwiner.rg_gauge_yukawa_blackboard import refine_gut_targets_from_ir, verify_gut_boundary_at_mz
    from intertwiner.spin10_leptogenesis_cosmo import evaluate_cosmology_and_0nubb
    from intertwiner.spin10_unification_proton import (
        build_unification_proton_bridge_checks,
        compute_proton_decay_e_pi0,
        solve_two_stage_unification,
    )
    from intertwiner.spin10_yukawa_blackboard import (
        GUTYukawaBoundaryExport,
        YukawaAdaptiveHyperparams,
        package_yukawa_fit_as_bridge,
    )
    from intertwiner.spin10_yukawa_observables import (
        BatchedSpin10YukawaTexture,
        DifferentiableSpin10MassExtractor,
        GUTTargetBenchmarks,
    )
    from intertwiner.spin10_yukawa_optimizer import OptimizerConfig, optimize_spin10_yukawa_texture

    # 1. Independent 2-loop SM+nuSM beta_lambda^(2), beta_Ynu^(2), beta_MR^(2) analytic assertions
    yt, ytau, ynu, g1, g2, g3, lam, m3 = 0.935, 0.015, 0.30, 0.46, 0.65, 1.16, 0.126, 1e12
    st_lam = CoupledRGState(
        scale_log_mu=0.0, g1=0.0, g2=0.0, g3=g3, lam=lam,
        Y_u=np.diag([0.0, 0.0, yt]).astype(np.complex128),
        Y_d=np.zeros((3, 3), dtype=np.complex128),
        Y_e=np.zeros((3, 3), dtype=np.complex128),
        Y_nu=np.zeros((3, 0), dtype=np.complex128),
        M_R=np.zeros((0, 0), dtype=np.complex128),
        W_nu=np.zeros((3, 3), dtype=np.complex128),
    )
    blam2_num = (compute_coupled_betas(st_lam, loop_order=2)[3] - compute_coupled_betas(st_lam, loop_order=1)[3]) / INV_16PI2_SQ
    blam2_ref = (
        -312.0 * lam**3 - 144.0 * lam**2 * yt**2 - 3.0 * lam * yt**4
        + 80.0 * lam * g3**2 * yt**2 + 30.0 * yt**6 - 32.0 * g3**2 * yt**4
    )
    assert abs(blam2_num - blam2_ref) < 1e-11

    st_nu = CoupledRGState(
        scale_log_mu=0.0, g1=g1, g2=g2, g3=0.0, lam=lam,
        Y_u=np.zeros((3, 3), dtype=np.complex128),
        Y_d=np.zeros((3, 3), dtype=np.complex128),
        Y_e=np.diag([0.0, 0.0, ytau]).astype(np.complex128),
        Y_nu=np.diag([0.0, 0.0, ynu]).astype(np.complex128),
        M_R=np.diag([1e10, 1e11, m3]).astype(np.complex128),
        W_nu=np.zeros((3, 3), dtype=np.complex128),
    )
    b1_nu = compute_coupled_betas(st_nu, loop_order=1)
    b2_nu = compute_coupled_betas(st_nu, loop_order=2)
    bmr2_num = float(np.real((b2_nu[8][2, 2] - b1_nu[8][2, 2]) / INV_16PI2_SQ))
    bmr2_ref = (0.5 * ynu**4 - 3.5 * ytau**2 * ynu**2 + 1.5 * g1**2 * ynu**2 + 7.5 * g2**2 * ynu**2) * m3
    assert abs(bmr2_num - bmr2_ref) / abs(bmr2_ref) < 1e-12
    bynu2_num = float(np.real((b2_nu[7][2, 2] - b1_nu[7][2, 2]) / (INV_16PI2_SQ * ynu)))
    bynu2_ref = (
        -3.0 * ynu**4 - 1.75 * ynu**2 * ytau**2 + 1.75 * ytau**4
        + 6.0 * lam**2 - 12.0 * lam * ynu**2
        + (309.0 / 80.0) * g1**2 * ynu**2 + (165.0 / 16.0) * g2**2 * ynu**2
        - (93.0 / 80.0) * g1**2 * ytau**2 + (39.0 / 16.0) * g2**2 * ytau**2
        + (21.0 / 40.0) * g1**4 - (23.0 / 4.0) * g2**4 - (27.0 / 20.0) * g1**2 * g2**2
    )
    assert abs(bynu2_num - bynu2_ref) < 1e-12

    # 2. Non-unit Dynkin index j=3 & full-space saddle stability
    st_j = ChainStageReport(
        step_index=1, step_name="j_saddle", active_simple_factors=(("A", 2), ("A", 1)), u1_labels=(),
        step_lifted_matrix=[], composed_projection_matrix=[], u1_killing_gram=[], u1_gut_normalizations={},
        u1_semisimple_cross_gram=[], is_u1_orthogonal=True, is_u1_centralizing=True,
        branching_by_uv_hw={(1, 0): [BranchingTerm(((1, 0), (0,)), (3, 1), (), 1), BranchingTerm(((0, 1), (0,)), (3, 1), (), 1)]},
        anomaly_report=None, active_dynkin_embedding_indices=(Fraction(1), Fraction(3)),
    )
    rg_j = build_rg_system_from_stage(st_j, uv_fermion_spectrum=[ChiralMultiplet(parent_irrep=[1, 0], multiplicity=16)])
    a0 = rg_j.gut_boundary_a(1.0 / 25.0)
    assert abs(a0["a_A2_0"] / a0["a_A1_1"] - 3.0) < 1e-12
    bz_sub = next(fp for fp in find_exact_2loop_fixed_points(rg_j) if fp.active_couplings == ["a_A2_0"])
    assert bz_sub.stability == "SADDLE"

    # 3. Rank-2 seesaw M_{R1} == 0 decouples cleanly
    st_r2 = CoupledRGState(
        scale_log_mu=math.log(1e13), g1=0.5, g2=0.5, g3=0.5, lam=0.05,
        Y_u=np.eye(3, dtype=np.complex128) * 0.1, Y_d=np.eye(3, dtype=np.complex128) * 0.01,
        Y_e=np.eye(3, dtype=np.complex128) * 0.01, Y_nu=np.eye(3, dtype=np.complex128) * 0.2,
        M_R=np.diag([0.0, 1e11, 1e13]).astype(np.complex128), W_nu=np.zeros((3, 3), dtype=np.complex128),
    )
    next_st, ev = _decouple_heaviest_rhn(st_r2)
    assert next_st.n_active_rhn == 2 and ev.matching_continuity_err < 1e-13

    # 4. UV-IR shooting infers RG ratio instead of collapsing to unconverged UV fit
    tgt0 = GUTTargetBenchmarks.nufit60("NO")
    b_bad = GUTYukawaBoundaryExport(
        bridge_hash="x", config_label="M1|NO|TypeI", v_ew_gev=174.104,
        Y_u=np.diag([1e-6, 1e-4, 0.05]).astype(np.complex128),
        Y_d=np.diag([1e-6, 1e-5, 1e-3]).astype(np.complex128),
        Y_e=np.diag([1e-6, 1e-4, 2e-3]).astype(np.complex128),
        Y_nu=np.diag([1e-3, 1e-2, 0.05]).astype(np.complex128),
        M_R_gev=np.diag([1e10, 1e11, 1e12]).astype(np.complex128),
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.diag([0.005, 0.010, 0.020]).astype(np.complex128),
    )
    rt = verify_gut_boundary_at_mz(b_bad, ordering="NO", loop_order=1, points_per_segment=10, max_mz_chi2_accept=1e9)
    assert refine_gut_targets_from_ir(tgt0, b_bad, rt, damping=0.6).y_u[2] > 0.35

    # 5. Sub-floor sum(m_nu), signed-zero content_hash, non-finite unification checks, M3 signs & v126_ew stability
    cosmo_sub = evaluate_cosmology_and_0nubb(b_bad, ordering="NO")
    assert cosmo_sub.sum_mnu_status == "BELOW_OSCILLATION_FLOOR" and not cosmo_sub.passes_desi_dr2_lcdm
    b_neg0 = dataclasses.replace(b_bad, M_L_gev=np.full((3, 3), -0.0 + (-0.0j), dtype=np.complex128))
    assert b_bad.content_hash() == b_neg0.content_hash()
    assert YukawaAdaptiveHyperparams().sum_mnu_policy_io == "planck_2018"

    u_ok = solve_two_stage_unification("PS_422")
    p_ok = compute_proton_decay_e_pi0(u_ok)
    chks_nan, syms_nan = build_unification_proton_bridge_checks(
        dataclasses.replace(u_ok, converged=False, is_hierarchy_physical=False, residual_norm=float("nan"), log10_m_gut_gev=float("inf")),
        dataclasses.replace(p_ok, tau_e_pi0_yr=float("nan"), passes_super_k=False),
        enforce_hyper_k_10yr=True,
    )
    assert all(math.isfinite(c.discrepancy_norm) for c in chks_nan) and len(syms_nan) == 6

    ex = DifferentiableSpin10MassExtractor(Spin10YukawaBasis(device=torch.device("cpu")))
    m3 = BatchedSpin10YukawaTexture(ex, batch_size=16, mode="M3_10_126_120_scpv", include_type_ii=True, seed=7)
    y126_d = torch.diagonal(m3.build_yukawas_and_vevs()["Y126"].real, dim1=-2, dim2=-1)  # type: ignore[union-attr]
    assert bool((y126_d < 0).any()) and bool((m3.vL_sign < 0).any())
    fit = optimize_spin10_yukawa_texture(
        ex, OptimizerConfig(mode="M1_10_126", ordering="NO", batch_size=4, adam_steps=10, top_k_polish=1, lbfgs_steps=5, basin_hops=0)
    )
    assert package_yukawa_fit_as_bridge(ex, fit).higgs_report.unbroken_dim == 9


# =============================================================================
# 5. Producer -> Verifier -> Trainer Contracts (P6a + P6b)
# =============================================================================


def test_pass3_qec_verifier_and_live_witness_trainer_contracts(tmp_path: Path) -> None:
    from intertwiner.blackboard_controller import CounterexampleRow
    from intertwiner.blackboard_worker import VerificationGateDispatcher, canonical_payload_hash
    from intertwiner.clifford_yukawa_generator import (
        CliffordRealFormGenerator,
        Spin10YukawaForwardGenerator,
        encode_gut_target_condition,
    )
    from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
    from intertwiner.equivariant_simplicial_gnn import SparseMatrixCSR, run_qec_tanner_rg_experiment
    from intertwiner.gap_lie_verifier import AlgebraicSpecRef
    from intertwiner.jet_sindy_poincare import JetDataset, discover_unnamed_invariants, pack_jet_trajectories
    from intertwiner.off_blackboard_store import LocalArtifactStore
    from intertwiner.rg_beta_generator import JetSpaceSample
    from intertwiner.sindy_training_generator import SINDyTrajectoryGenerator
    from intertwiner.spin10_yukawa_observables import DifferentiableSpin10MassExtractor, GUTTargetBenchmarks
    from intertwiner.training_generators_base import hash_state_dict

    # 1. TANNER_QEC passes Gate 3 WL hash check & keeps only winning p_grid observables
    qec = run_qec_tanner_rg_experiment(
        AlgebraicSpecRef(canonical_hash="z2", cartan_type="U1"), L=4, p_grid=(0.02, 0.05), n_shots=32
    )
    qec_payload = qec.spec.model_dump(mode="json")
    res_qec = VerificationGateDispatcher().evaluate(
        canonical_hash=canonical_payload_hash("DISCRETE_COMPLEX", qec_payload),
        artifact_kind="DISCRETE_COMPLEX",
        payload=qec_payload,
    )
    assert res_qec.verdict == "PASS" and res_qec.granted_state == "SYMBOLIC_PASS"
    assert len(qec.spec.observables) == 2 * len(qec.spec.rg_trajectory)
    with pytest.raises(ValidationError):
        SparseMatrixCSR(shape=(1, 2), field="Z", row_ptr=[0, 1], col_idx=[0], vals=[0])

    # 2. pack_jet_trajectories NaN guard, multi-scale invariant & hash_state_dict finiteness/-0.0
    with pytest.raises(ValueError):
        pack_jet_trajectories([[JetSpaceSample(scale_log_mu=0.0, jet_order=1, jets={"x": [float("nan"), 0.0]})]])
    t = np.linspace(0.0, 5.0, 60)
    X_ms = np.column_stack([np.sin(t), -1e8 * np.sin(t)])
    dX_ms = np.column_stack([np.cos(t), -1e8 * np.cos(t)])
    invs_ms = discover_unnamed_invariants(
        JetDataset(("x1", "x2"), 1, (t,), (X_ms,), (dX_ms,), X_ms, dX_ms),
        max_poly_degree=1,
        include_inverse_couplings=False,
    )
    assert len(invs_ms) == 1 and invs_ms[0].max_drift_dh_dt < 1e-6

    assert hash_state_dict({"w": torch.tensor([0.0, 1.0], dtype=torch.float64)}, model_family="t") == (
        hash_state_dict({"w": torch.tensor([-0.0, 1.0], dtype=torch.float64)}, model_family="t")
    )
    with pytest.raises(ValueError):
        hash_state_dict({"w": torch.tensor([float("nan")], dtype=torch.float64)}, model_family="t")

    # 3. Live GAP & Yukawa witnesses ingested cleanly and conditioned on physical targets
    cl_gen = CliffordRealFormGenerator(device=torch.device("cpu"))
    fmt_cl = cl_gen.format_counterexample(
        CounterexampleRow(
            feedback_id=1, target_hash="a" * 64, target_producer="clifford_gatr",
            violation_code="NON_COMPACT_REAL_FORM",
            witness={"discovered_killing_signature": [2, 1, 0], "failures": [{"violation": "NON_COMPACT_REAL_FORM", "policy": "compact", "discovered_signature": [2, 1, 0]}]},
        )
    )
    assert fmt_cl is not None and fmt_cl["signature"] == [3, 0]

    ex = DifferentiableSpin10MassExtractor(Spin10YukawaBasis(device=torch.device("cpu")))
    yk_gen = Spin10YukawaForwardGenerator(ex, mode="M1_10_126", include_type_ii=False)
    fmt_yk = yk_gen.format_counterexample(
        CounterexampleRow(
            feedback_id=2, target_hash="b" * 64, target_producer="rg_generator",
            violation_code="RG_MZ_CHI2_TOO_HIGH", witness={"ordering": "NO"},
        )
    )
    assert fmt_yk is not None
    tgt_c = encode_gut_target_condition(GUTTargetBenchmarks.nufit60("NO"), include_type_ii=False).numpy()
    assert np.allclose(fmt_yk["condition"], tgt_c, atol=1e-12)

    # 4. 11-symbol multi-segment jet blob ingestion & degree-3 2-loop SINDy term supervision
    s_gen = SINDyTrajectoryGenerator(n_points=40, device=torch.device("cpu"))
    tr2 = s_gen.generate_family_sample("sm_rg_2loop_3d", noise_level=1e-4)
    assert len(tr2.term_items) > 0 and any(it.is_true_term for it in tr2.term_items)
    bs = LocalArtifactStore(tmp_path / "jets11")
    syms11 = ("a_1", "a_2", "a_3", "a_lam", "a_t", "a_b", "a_tau", "a_nu", "tr_HuHd", "jarlskog_det_im", "sum_mnu_sq_ev2")
    seg = [JetSpaceSample(scale_log_mu=float(i), jet_order=1, jets={k: [0.01, -0.001] for k in syms11}) for i in range(15)]
    bs.put_jet_trajectories([seg, seg])
    assert s_gen.ingest_verified_blobs(bs) == 2


# =============================================================================
# 6. Storage Concurrency, Controller Cursors, Dashboard & CLI Resilience (P1, P6c)
# =============================================================================


def test_pass3_storage_concurrency_controller_dashboard_and_cli(tmp_path: Path) -> None:
    from intertwiner.blackboard_controller import (
        CounterexampleRow,
        InMemoryBlackboardStore,
        OuterSearchController,
    )
    from intertwiner.blackboard_dashboard import _redact_dsn, collect_offline_blob_snapshot
    from intertwiner.cli import _load_feedback_cursors, _save_feedback_cursors, build_parser
    from intertwiner.off_blackboard_store import LocalArtifactStore, _le_bytes
    from intertwiner.rg_beta_generator import JetSpaceSample

    # 1. _le_bytes NaN guard & concurrent cross-format parquet/npz put_jet_trajectories race
    with pytest.raises(ValueError):
        _le_bytes(np.array([float("nan")]), "<f8")
    st = LocalArtifactStore(tmp_path / "race_blobs")
    traj = [JetSpaceSample(scale_log_mu=float(i), jet_order=1, jets={"a": [float(i + 1), 0.5]}) for i in range(5)]
    out = []
    threads = [
        threading.Thread(target=lambda f=fmt: out.append(st.put_jet_trajectories([traj], prefer_format=f)))
        for fmt in ("parquet", "npz", "parquet", "npz")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({r.blob_hash for r in out}) == 1
    assert len(st.load_jet_trajectories(out[0].blob_hash, verify_hash=True)[0]) == 5

    # 2. Offline dashboard survives corrupt sidecar JSON
    bs_bad = LocalArtifactStore(tmp_path / "corrupt_blobs")
    bad_meta = bs_bad.blobs_dir / "aa" / "aa" / ("a" * 64 + ".meta.json")
    bad_meta.parent.mkdir(parents=True, exist_ok=True)
    bad_meta.write_text("{corrupt json", encoding="utf-8")
    snap = collect_offline_blob_snapshot(tmp_path / "corrupt_blobs")
    assert snap.blob_summary["corrupt_count"] == 1

    # 3. Controller feedback cursor persists across restarts
    ctrl_dir = tmp_path / "ctrl_ckpt"
    mem_store = InMemoryBlackboardStore()
    mem_store.feedback_rows.append(
        (CounterexampleRow(7, "a" * 64, "jet_sindy", "INVARIANT_DRIFT_EXCEEDED", {}), False)
    )
    ctrl1 = OuterSearchController(mem_store, ckpt_root_dir=ctrl_dir, seed=1)
    asyncio.run(ctrl1.ingest_blackboard_signals())
    assert ctrl1.memory.last_seen_feedback_id == 7
    ctrl2 = OuterSearchController(mem_store, ckpt_root_dir=ctrl_dir, seed=1)
    assert ctrl2.memory.last_seen_feedback_id == 7
    _, new_fb, _ = asyncio.run(ctrl2.ingest_blackboard_signals())
    assert new_fb == 0

    # 4. Monotonic per-family CLI cursor merge, sslpassword/IPv6 redaction & new CLI flags
    cli_dir = tmp_path / "cli_ckpt"
    _save_feedback_cursors(cli_dir, {"yukawa_flow_M1_10_126_t1": 50, "sindy": 20})
    _save_feedback_cursors(cli_dir, {"yukawa_flow_M3_10_126_120_scpv_t2": 40, "sindy": 10})
    merged = _load_feedback_cursors(cli_dir)
    assert merged["yukawa_flow_M1_10_126_t1"] == 50
    assert merged["yukawa_flow_M3_10_126_120_scpv_t2"] == 40
    assert merged["sindy"] == 20

    assert "s3cr3t" not in _redact_dsn("host=localhost sslpassword=s3cr3t dbname=bb")
    assert "[::1]:5432" in _redact_dsn("postgresql://u:pw@[::1]:5432/bb")

    ns_s = build_parser().parse_args(
        ["search", "--device", "cpu", "--chain", "LR_3221", "--sum-mnu-policy-io", "desi_dr2_w0wa"]
    )
    assert ns_s.chain == "LR_3221" and ns_s.sum_mnu_policy_io == "desi_dr2_w0wa"
    ns_w = build_parser().parse_args(
        ["worker", "--dsn", "postgresql://localhost/bb", "--poll-interval", "1.5", "--stale-lock-timeout", "120"]
    )
    assert ns_w.poll_interval == 1.5 and ns_w.stale_lock_timeout == 120.0


# =============================================================================
# 7. Optional Live PostgreSQL Schema & Pagination Regressions (--run-live)
# =============================================================================


@pytest.mark.postgres
def test_pass3_live_postgres_nan_rejection_and_init_db_idempotence() -> None:
    import psycopg

    from intertwiner.cli import _cmd_init_db

    dsn = os.environ["BLACKBOARD_TEST_DSN"]
    _cmd_init_db(dsn)
    _cmd_init_db(dsn)

    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            with pytest.raises(psycopg.errors.CheckViolation):
                cur.execute(
                    """
                    INSERT INTO blackboard_artifacts (
                        artifact_id, canonical_hash, artifact_kind, producer_module,
                        model_version, precision_mode, ood_regime_tag, invariance_class,
                        epistemic_state, residual_l2, payload
                    ) VALUES (
                        %s, %s, 'ALGEBRAIC_SPEC', 'clifford_gatr',
                        'nan_test', 'fp64', 'nan_test', 'STRICT_INVARIANT',
                        'CONJECTURED', 'NaN'::DOUBLE PRECISION, '{}'::JSONB
                    )
                    """,
                    (str(uuid.uuid4()), uuid.uuid4().hex + uuid.uuid4().hex),
                )
            conn.rollback()
