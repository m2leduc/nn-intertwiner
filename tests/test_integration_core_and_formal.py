from __future__ import annotations

import asyncio
import math
from fractions import Fraction
from pathlib import Path

import pytest
import sympy as sp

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

    # Antisymmetry & collapse (Option A: preserve exact rational scalars & antisymmetric sign)
    c_br1, h_br1 = hash_expr_ast(Op("commutator", Op("mul", Rat(2), Sym("T2")), Sym("T1")), make_monic=True)
    c_br2, h_br2 = hash_expr_ast(Op("commutator", Sym("T1"), Sym("T2")), make_monic=True)
    assert c_br1 == Op("mul", Rat(-2), Op("commutator", Sym("T1"), Sym("T2")))
    assert c_br2 == Op("commutator", Sym("T1"), Sym("T2"))
    assert h_br1 != h_br2
    assert canonicalize_ast(Op("commutator", Sym("T1"), Sym("T1"))) == Rat(0)
    assert canonicalize_ast(Op("wedge", Sym("F"), Sym("F"))) == Op("wedge", Sym("F"), Sym("F"))

    # Bidirectional SymPy / GAP / SageMath hash preservation
    canon_eq, h_eq = hash_expr_ast(gap_to_ast("3*x^2 - 6*y = 3*x*y - 9"), make_monic=True)
    assert hash_expr_ast(sympy_to_ast(ast_to_sympy(canon_eq)))[1] == h_eq
    assert hash_expr_ast(gap_to_ast(ast_to_gap(canon_eq)))[1] == h_eq
    assert hash_expr_ast(sage_to_ast(ast_to_sage(canon_eq)))[1] == h_eq

    # Strict float rejection
    with pytest.raises(ValueError, match="failed exact rational snapping"):
        ExactRational.from_float(math.pi, tol=1e-12, max_denominator=100)

# =============================================================================
# 2. gap_lie_verifier.py, gap_sla_branching.py, gap_sla_chain.py (Offline Exact)
# =============================================================================

def test_gap_lie_inertia_jacobi_and_sm_anomalies_offline() -> None:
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
        compute_reductive_anomalies,
        fundamental_weight_gram_matrix,
    )

    F = Fraction
    assert exact_symmetric_inertia([
        [F(0), F(4), F(0)],
        [F(4), F(0), F(0)],
        [F(0), F(0), F(8)],
    ]) == (2, 1, 0)
    assert so_killing_signature(3, 1) == (3, 3, 0)
    assert canonicalize_cartan_spec("D2") == (("A1", "A1"), 0)
    assert canonicalize_cartan_spec("A2 + A1 + U1") == (("A1", "A2"), 1)

    bad_sc = {
        "T1,T2->T3": ExactRational(p=1, q=1),
        "T2,T3->T1": ExactRational(p=1, q=1),
        "T3,T1->T1": ExactRational(p=1, q=1),
    }
    _, tensor, antisym_w = normalize_structure_constants(bad_sc, ["T1", "T2", "T3"])
    assert antisym_w is None
    assert compute_jacobiator(tensor, 3, 1, 2, 3) != {}

    sm_grams = [
        fundamental_weight_gram_matrix([[F(2), F(-1)], [F(-1), F(2)]]),
        fundamental_weight_gram_matrix([[F(2)]]),
    ]
    sm_gen = [
        BranchingTerm(((1, 0), (1,)), (3, 2), (F(1, 6),), 1),
        BranchingTerm(((0, 1), (0,)), (3, 1), (F(-2, 3),), 1),
        BranchingTerm(((0, 1), (0,)), (3, 1), (F(1, 3),), 1),
        BranchingTerm(((0, 0), (1,)), (1, 2), (F(-1, 2),), 1),
        BranchingTerm(((0, 0), (0,)), (1, 1), (F(1, 1),), 1),
    ]
    anom = compute_reductive_anomalies([("A", 2), ("A", 1)], sm_grams, 1, sm_gen)
    assert anom.all_local_vanish and anom.all_global_vanish


def test_gap_sla_e6_chain_offline() -> None:
    from intertwiner.gap_sla_branching import (
        ChiralMultiplet,
        CosetEmbeddingSpec,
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
# 8. lean4_verifier_plugin.py, lean4_sindy_conservation.py, unified_blackboard_worker.py,
#    blackboard_worker.py, blackboard_controller.py & spin10_yukawa_blackboard.py
# =============================================================================

def test_unified_dispatcher_lean4_bundle_compilation_offline() -> None:
    from intertwiner.blackboard_ast import sympy_to_ast
    from intertwiner.blackboard_worker import canonical_payload_hash
    from intertwiner.equivariant_simplicial_gnn import DiscreteComplexSpec, TorusCellComplex2D
    from intertwiner.jet_sindy_poincare import (
        CandidateInvariant,
        DynamicalInvariantSpec,
        SymbolDecl,
    )
    from intertwiner.lean4_sindy_conservation import Lean4ConservationPlugin
    from intertwiner.unified_blackboard_worker import UnifiedGateDispatcher

    dispatcher = UnifiedGateDispatcher()
    assert isinstance(dispatcher.lean_plugin, Lean4ConservationPlugin)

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


def test_4arm_controller_repair_and_blob_store_offline(tmp_path: Path) -> None:
    from intertwiner.blackboard_controller import InMemoryBlackboardStore
    from intertwiner.clifford_bridge_proposer import BridgeMorphism, CommutingCheck
    from intertwiner.off_blackboard_store import LocalArtifactStore
    from intertwiner.spin10_yukawa_blackboard import (
        YukawaAdaptiveHyperparams,
        YukawaOuterSearchController,
        _rat_ast,
    )
    from intertwiner.spin10_yukawa_optimizer import OptimizerConfig
    from intertwiner.unified_blackboard_worker import UnifiedGateDispatcher

    store = InMemoryBlackboardStore(dispatcher=UnifiedGateDispatcher())
    blob_store = LocalArtifactStore(tmp_path / "ctrl_blobs")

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
        # fail-closed bridge endpoint references: non-null strings, 64-char => SHA-256 hex
        "jsonb_typeof(payload->'source_hash') = 'string'",
        "jsonb_typeof(payload->'target_hash') = 'string'",
        "payload->>'source_hash' ~ '^[0-9a-f]{64}$'",
        "payload->>'target_hash' ~ '^[0-9a-f]{64}$'",
    ]:
        assert required in schema_sql, f"Missing {required} in 01_blackboard_schema.sql"

    mig5_sql = (sql_dir / "05_bridge_endpoint_hash_format.sql").read_text(encoding="utf-8")
    for required in [
        "DROP CONSTRAINT IF EXISTS chk_bridge_requires_commuting_checks",
        "jsonb_typeof(payload->'source_hash') = 'string'",
        "payload->>'target_hash' ~ '^[0-9a-f]{64}$'",
    ]:
        assert required in mig5_sql, f"Missing {required!r} in 05_bridge_endpoint_hash_format.sql"

    mig7_sql = (sql_dir / "07_bridge_endpoint_contract.sql").read_text(encoding="utf-8")
    bridge_key = "CONSTRAINT chk_bridge_requires_commuting_checks"
    predicate = schema_sql.split(bridge_key, 1)[1].split("\n);", 1)[0]
    for migration in (mig5_sql, mig7_sql):
        assert f"ADD {bridge_key}{predicate} NOT VALID;" in migration

    # Bootstrap and upgrade must enforce the same complete predicate. A bare
    # IN check yields UNKNOWN for NULL, which PostgreSQL accepts in CHECK.
    grant_check = (
        "CONSTRAINT chk_pass_requires_granted_state CHECK ( verdict <> 'PASS' OR ( "
        "granted_state IS NOT NULL AND granted_state IN ('NUMERICAL_PASS', 'SYMBOLIC_PASS', 'FORMALLY_PROVEN') ) )"
    )
    mig6_sql = (sql_dir / "06_pass_requires_granted_state.sql").read_text(encoding="utf-8")
    for sql in (schema_sql, mig6_sql):
        assert grant_check in " ".join(sql.split())

    for required in [
        "CREATE TABLE artifact_blobs",
        "CREATE TABLE artifact_blob_links",
        "blob_kind_enum",
    ]:
        assert required in blob_sql, f"Missing {required} in 02_artifact_blobs_migration.sql"
