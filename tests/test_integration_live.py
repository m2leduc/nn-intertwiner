from __future__ import annotations

import asyncio
import os
import uuid
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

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

    # Live GAP verification of Pati-Salam chain ending in pure-Cartan SU(2)_R -> U(1)_R (A1 -> U1)
    from intertwiner.gap_sla_branching import CosetAlgebraicSpec, verify_coset_branching_and_anomalies

    ps_spec = SymmetryBreakingChainSpec(
        canonical_hash="live_ps_a1_u1_chain",
        uv_cartan_type="D5",
        steps=[
            ChainStepSpec(
                step_name="SO10_to_PS",
                target_factor_index=0,
                target_subgroup_cartan="A3 + A1 + A1",
                embedding=CosetEmbeddingSpec(mode="sla_database"),
            ),
            ChainStepSpec(
                step_name="SU4_to_SU3_x_U1BL",
                target_factor_index=0,
                target_subgroup_cartan="A2 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[3]),
                u1_labels=["U1_BL"],
            ),
            ChainStepSpec(
                step_name="SU2R_to_U1R",
                target_factor_index=2,
                target_subgroup_cartan="U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[1]),
                u1_labels=["U1_R"],
            ),
        ],
        chiral_spectrum=[ChiralMultiplet(parent_irrep=[0, 0, 0, 1, 0], multiplicity=1)],
    )
    ps_cert, ps_an = verify_symmetry_breaking_chain(ps_spec)
    assert ps_cert.verdict == "PASS" and ps_an is not None
    assert ps_an.stages[-1].active_simple_factors == (("A", 2), ("A", 1))
    assert ps_an.stages[-1].u1_labels == ("U1_BL", "U1_R")

    # Out-of-bounds sla_subalg_index produces deterministic FAIL (not UNDECIDED)
    oob_cert, _, _ = verify_coset_branching_and_anomalies(
        CosetAlgebraicSpec(
            canonical_hash="live_oob_idx",
            cartan_type="D5",
            subgroup_cartan="A3 + A1 + A1",
            embedding=CosetEmbeddingSpec(mode="sla_database", sla_subalg_index=9999),
        )
    )
    assert oob_cert.verdict == "FAIL"
    assert oob_cert.counterexample_witness is not None
    assert oob_cert.counterexample_witness["violation"] == "SUBALGEBRA_NOT_FOUND_IN_SLA_DB"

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

    # 3. False algebraic witten_su2_parity rejected by live Lean 4
    from intertwiner.blackboard_ast import Op

    x, y = sp.symbols("x y")
    eq_ok = Op("eq", sympy_to_ast((x + y) ** 2), sympy_to_ast(x**2 + 2 * x * y + y**2)).model_dump(mode="json")
    false_alg = {
        "clifford_signature": [3, 0, 0],
        "cartan_type": "A1",
        "subgroup_cartan": None,
        "symbols": [{"name": "x", "domain": "real"}, {"name": "y", "domain": "real"}],
        "anomaly_cubic_gauge": {"p": 0, "q": 1},
        "anomaly_mixed_grav": {"p": 0, "q": 1},
        "witten_su2_parity": -2,
        "chiral_anomaly_terms": [
            {"multiplicity": 1, "dim": 5, "cubic_gauge": {"p": 0, "q": 1}, "mixed_grav": {"p": 0, "q": 1}, "witten_2t": 0}
        ],
        "invariant_basis": [{"label": "id", "grade": 0, "degree": 2, "expr": eq_ok}],
    }
    r_false_alg = dispatcher.lean_plugin.verify_artifact(
        current_epistemic_state="SYMBOLIC_PASS",
        canonical_hash="d" * 64, artifact_kind="ALGEBRAIC_SPEC", payload=false_alg
    )
    assert r_false_alg.verdict == "FAIL"
    assert r_false_alg.counterexample_witness is not None
    assert r_false_alg.counterexample_witness["violation"] == "UNTRUSTED_AXIOM_DETECTED"

@pytest.mark.postgres
@pytest.mark.usefixtures("ensure_live_postgres_schema")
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


@pytest.mark.lean4
def test_live_lean4_rejects_vacuous_zero_denom_and_passes_harmonic_oscillator() -> None:
    from intertwiner.blackboard_ast import Op, Rat, Sym, sympy_to_ast
    from intertwiner.lean4_sindy_conservation import (
        Lean4ConservationPlugin,
        compile_sindy_conservation_bundle,
    )

    plugin = Lean4ConservationPlugin()

    x, p = sp.symbols("x p")
    valid_bundle = compile_sindy_conservation_bundle(
        vector_field_asts={"x": sympy_to_ast(p), "p": sympy_to_ast(-x)},
        conserved_invariants=[sympy_to_ast(x**2 + p**2)],
        phase_symbol_order=["x", "p"],
    )
    valid_rep = plugin.run_lean_bundle(valid_bundle)
    assert valid_rep.ok, f"Expected valid harmonic oscillator proof to pass: {valid_rep.stderr}"

    vacuous_inv = Op("pow", Op("add", Sym("x"), Op("mul", Rat(-1), Sym("x"))), Rat(-1))
    try:
        bad_bundle = compile_sindy_conservation_bundle(
            vector_field_asts={"x": sympy_to_ast(p), "p": sympy_to_ast(-x)},
            conserved_invariants=[vacuous_inv],
            phase_symbol_order=["x", "p"],
        )
    except ValueError:
        return
    bad_rep = plugin.run_lean_bundle(bad_bundle)
    assert not bad_rep.ok, "Lean 4 must reject vacuous (x - x)^-1 denominator conservation proof"


@pytest.mark.lean4
def test_live_lean4_soundness_theorems_independence_and_scoped_specs(tmp_path: Path) -> None:
    from intertwiner.blackboard_ast import ExactRational, Op, Rat, Sym, sympy_to_ast
    from intertwiner.clifford_bridge_proposer import BridgeMorphism, CommutingCheck
    from intertwiner.jet_sindy_poincare import DynamicalInvariantSpec, SymbolDecl
    from intertwiner.lean4_sindy_conservation import (
        Lean4ConservationPlugin,
        compile_sindy_conservation_bundle,
    )
    from intertwiner.lean4_verifier_plugin import (
        Lean4VerifierPlugin,
        compile_dynamical_invariant_obligations,
        prepare_cached_lean_source,
    )

    plugin = Lean4ConservationPlugin()

    # 1. Lie antisymmetry + full Jacobi identity soundness theorems on su(2)
    su2_payload = DynamicalInvariantSpec(
        source_complex_hash="b" * 64,
        phase_symbols=[SymbolDecl(name="x")],
        jet_order=1,
        ambient_dim=1,
        intrinsic_dim_est=1.0,
        invariant_count_gap=0,
        noise_scale_plateau=(0.01, 0.1),
        structure_constants={
            "T1,T2->T3": ExactRational(p=1, q=1),
            "T2,T3->T1": ExactRational(p=1, q=1),
            "T3,T1->T2": ExactRational(p=1, q=1),
        },
    ).model_dump(mode="json")
    lie_res = plugin.verify_artifact(
        current_epistemic_state="SYMBOLIC_PASS",
        canonical_hash="b" * 64, artifact_kind="DYNAMICAL_INVARIANT", payload=su2_payload
    )
    assert lie_res.verdict == "PASS" and lie_res.granted_state == "FORMALLY_PROVEN"

    # 2. Precompiled .olean prelude cache rewrites source cleanly
    su2_bundle = compile_dynamical_invariant_obligations(su2_payload)
    rewritten, cache_root = prepare_cached_lean_source(
        su2_bundle.lean_source, lean_exe="lean", cache_base_dir=tmp_path
    )
    assert cache_root is not None
    assert rewritten.startswith("import PhysicsBlackboard.Core\n")
    assert (cache_root / "PhysicsBlackboard" / "Core.olean").is_file()

    # 3. ALGEBRAIC_SPEC actual anomaly-cancellation sums + branching dim conservation
    x, y = sp.symbols("x y")
    sm_terms = [
        {"multiplicity": 1, "dim": 6, "cubic_gauge": {"p": 1, "q": 36}, "mixed_grav": {"p": 1, "q": 1}, "witten_2t": 3},
        {"multiplicity": 1, "dim": 3, "cubic_gauge": {"p": -8, "q": 9}, "mixed_grav": {"p": -2, "q": 1}, "witten_2t": 0},
        {"multiplicity": 1, "dim": 3, "cubic_gauge": {"p": 1, "q": 9}, "mixed_grav": {"p": 1, "q": 1}, "witten_2t": 0},
        {"multiplicity": 1, "dim": 2, "cubic_gauge": {"p": -1, "q": 4}, "mixed_grav": {"p": -1, "q": 1}, "witten_2t": 1},
        {"multiplicity": 1, "dim": 1, "cubic_gauge": {"p": 1, "q": 1}, "mixed_grav": {"p": 1, "q": 1}, "witten_2t": 0},
        {"multiplicity": 1, "dim": 1, "cubic_gauge": {"p": 0, "q": 1}, "mixed_grav": {"p": 0, "q": 1}, "witten_2t": 0},
    ]
    alg_ok = {
        "clifford_signature": [10, 0, 0],
        "cartan_type": "D5",
        "subgroup_cartan": "A2 + A1 + U1",
        "uv_dim": 16,
        "symbols": [{"name": "x", "domain": "real"}, {"name": "y", "domain": "real"}],
        "invariant_basis": [
            {
                "label": "sq_id",
                "grade": 0,
                "degree": 2,
                "expr": Op("eq", sympy_to_ast((x + y) ** 2), sympy_to_ast(x**2 + 2 * x * y + y**2)).model_dump(mode="json"),
            }
        ],
        "anomaly_cubic_gauge": {"p": 0, "q": 1},
        "anomaly_mixed_grav": {"p": 0, "q": 1},
        "witten_su2_parity": 0,
        "chiral_anomaly_terms": sm_terms,
    }
    res_alg = Lean4VerifierPlugin().verify_artifact(
        current_epistemic_state="SYMBOLIC_PASS",
        canonical_hash="c" * 64, artifact_kind="ALGEBRAIC_SPEC", payload=alg_ok
    )
    assert res_alg.verdict == "PASS" and res_alg.granted_state == "FORMALLY_PROVEN"

    # Tampered spectrum (sum != 0) rejected by Lean 4
    alg_bad = {**alg_ok, "chiral_anomaly_terms": sm_terms[:-2]}
    res_alg_bad = Lean4VerifierPlugin().verify_artifact(
        current_epistemic_state="SYMBOLIC_PASS",
        canonical_hash="d" * 64, artifact_kind="ALGEBRAIC_SPEC", payload=alg_bad
    )
    assert res_alg_bad.verdict == "FAIL"
    assert res_alg_bad.counterexample_witness is not None
    assert res_alg_bad.counterexample_witness["violation"] == "UNTRUSTED_AXIOM_DETECTED"

    # 4. BRIDGE_MORPHISM with bound symbol_dictionary and formal_equation passes; false binding fails
    ok_bridge = BridgeMorphism(
        source_hash="e" * 64,
        target_hash="f" * 64,
        morphism_kind="DUALITY_INTERTWINER",
        symbol_dictionary={"a": Op("add", Sym("t"), Rat(1)), "b": Op("add", Sym("t"), Rat(-1))},
        commuting_checks=[
            CommutingCheck(
                source_op="a*b",
                target_op="t^2 - 1",
                discrepancy_norm=0.0,
                exact_symbolic_match=True,
                formal_equation=Op("eq", Op("mul", Sym("a"), Sym("b")), Op("add", Op("pow", Sym("t"), Rat(2)), Rat(-1))),
            )
        ],
    ).model_dump(mode="json")
    res_br = plugin.verify_artifact(
        current_epistemic_state="SYMBOLIC_PASS",
        canonical_hash="e" * 64, artifact_kind="BRIDGE_MORPHISM", payload=ok_bridge
    )
    assert res_br.verdict == "PASS" and res_br.granted_state == "FORMALLY_PROVEN"

    bad_bridge = {**ok_bridge, "symbol_dictionary": {"a": Op("add", Sym("t"), Rat(2)), "b": Op("add", Sym("t"), Rat(-1))}}
    res_br_bad = plugin.verify_artifact(
        current_epistemic_state="SYMBOLIC_PASS",
        canonical_hash="f" * 64, artifact_kind="BRIDGE_MORPHISM", payload=bad_bridge
    )
    assert res_br_bad.verdict == "FAIL"
    assert res_br_bad.counterexample_witness is not None
    assert res_br_bad.counterexample_witness["violation"] == "UNTRUSTED_AXIOM_DETECTED"

    # 5. Functional independence: independent pair passes, redundant [H, H^2] fails Lean 4
    z = sp.Symbol("z")
    ind_bundle = compile_sindy_conservation_bundle(
        {"x": sympy_to_ast(y), "y": sympy_to_ast(-x), "z": Rat(0)},
        [sympy_to_ast(x**2 + y**2), sympy_to_ast(x**2 + y**2 + z**2)],
        phase_symbol_order=["x", "y", "z"],
    )
    assert plugin.run_lean_bundle(ind_bundle).ok

    with pytest.raises(ValueError, match="functional-independence witness"):
        compile_sindy_conservation_bundle(
            {"x": sympy_to_ast(y), "y": sympy_to_ast(-x)},
            [sympy_to_ast(x**2 + y**2), sympy_to_ast((x**2 + y**2) ** 2)],
            phase_symbol_order=["x", "y"],
        )


@pytest.mark.lean4
def test_live_lean4_hardening_warnings_auditor_and_pp_all_unmasking(tmp_path: Path) -> None:
    from intertwiner._shared import run_sandboxed_subprocess
    from intertwiner.blackboard_ast import sympy_to_ast
    from intertwiner.equivariant_simplicial_gnn import DiscreteComplexSpec, TorusCellComplex2D
    from intertwiner.lean4_sindy_conservation import (
        LEAN4_CONSERVATION_PRELUDE,
        Lean4ConservationPlugin,
        compile_sindy_conservation_bundle,
    )
    from intertwiner.lean4_verifier_plugin import (
        LEAN4_CORE_PRELUDE,
        LEAN4_PUBLICATION_AUDITOR_SOURCE,
        LEAN_TOOLCHAIN,
        STRICT_LEAN_CLI_FLAGS,
        LeanObligationBundle,
        compile_discrete_complex_obligations,
        render_lakefile_toml,
        verify_lake_project,
    )

    plugin = Lean4ConservationPlugin()

    # 1. Unused-variable warning is rejected under warnings-as-errors (LEAN4_WARNING_REJECTED)
    warn_bundle = LeanObligationBundle(
        lean_source=(
            "set_option autoImplicit false\n"
            "set_option linter.unusedVariables true\n"
            "theorem unused_var_thm (unused_x : Int) : 1 + 1 = 2 := by decide\n"
            "#print axioms unused_var_thm\n"
        ),
        theorem_names=("unused_var_thm",),
        checked_axioms=("TEST_WARN",),
    )
    warn_rep = plugin.run_lean_bundle(warn_bundle)
    assert warn_rep.ok is False

    # 2. Elaboration unmasking (pp.all) on polymorphic conservation + CSR theorems
    a1, a2 = sp.symbols("a1 a2")
    vf = {"a1": sympy_to_ast(-14 * a1**2), "a2": sympy_to_ast(sp.Rational(-19, 3) * a2**2)}
    rg_bundle = compile_sindy_conservation_bundle(
        vf,
        [sympy_to_ast(a1**(-1) - sp.Rational(42, 19) * a2**(-1))],
        phase_symbol_order=["a1", "a2"],
    )
    pp_file = tmp_path / "PPCheck.lean"
    pp_file.write_text(
        rg_bundle.lean_source + "\nset_option pp.all true in\n#check @sindy_quot_conservation_inv_0\n",
        encoding="utf-8",
    )
    pp_res = run_sandboxed_subprocess(["lean", *STRICT_LEAN_CLI_FLAGS, str(pp_file)], timeout_sec=60.0)
    assert pp_res.returncode == 0, pp_res.stderr or pp_res.stdout
    assert "CommRingLaw" in pp_res.stdout
    assert "Nat.sub" not in pp_res.stdout
    assert "HDiv.hDiv" not in pp_res.stdout

    # 3. Live Gates 1-3 via verify_lake_project (including out-of-process native publication_audit)
    proj = tmp_path / "live_lake_proj"
    (proj / "IntertwinerProofs").mkdir(parents=True)
    (proj / "Audit").mkdir(parents=True)
    (proj / "lean-toolchain").write_text(LEAN_TOOLCHAIN + "\n", encoding="utf-8")
    (proj / "lakefile.toml").write_text(render_lakefile_toml(include_auditor=True), encoding="utf-8")
    (proj / "Audit" / "PublicationAudit.lean").write_text(LEAN4_PUBLICATION_AUDITOR_SOURCE, encoding="utf-8")
    core_stripped = LEAN4_CORE_PRELUDE.strip()
    cons_stripped = LEAN4_CONSERVATION_PRELUDE.strip()
    (proj / "IntertwinerProofs" / "Prelude.lean").write_text(core_stripped + "\n", encoding="utf-8")
    (proj / "IntertwinerProofs" / "ConservationPrelude.lean").write_text(
        "import IntertwinerProofs.Prelude\n\n" + cons_stripped + "\n", encoding="utf-8"
    )

    cplx = TorusCellComplex2D(3)
    disc_b = compile_discrete_complex_obligations(
        DiscreteComplexSpec(
            complex_type="CELL_GAUGE_COMPLEX",
            canonical_graph_hash=cplx.canonical_graph_hash,
            max_dim=2,
            boundary_ops={1: cplx.d1_z, 2: cplx.d2_z},
        ).model_dump(mode="json")
    )
    disc_body = disc_b.lean_source.strip()[len(core_stripped) :].strip()
    rg_body = rg_bundle.lean_source.strip()[len(core_stripped) :].strip()[len(cons_stripped) :].strip()
    (proj / "IntertwinerProofs" / "Proof_disc.lean").write_text(
        f"import IntertwinerProofs.Prelude\nnamespace IntertwinerProof_disc\n{disc_body}\nend IntertwinerProof_disc\n",
        encoding="utf-8",
    )
    (proj / "IntertwinerProofs" / "Proof_rg.lean").write_text(
        "import IntertwinerProofs.Prelude\nimport IntertwinerProofs.ConservationPrelude\n"
        f"namespace IntertwinerProof_rg\n{rg_body}\nend IntertwinerProof_rg\n",
        encoding="utf-8",
    )
    (proj / "IntertwinerProofs.lean").write_text(
        "import IntertwinerProofs.Prelude\n"
        "import IntertwinerProofs.ConservationPrelude\n"
        "import IntertwinerProofs.Proof_disc\n"
        "import IntertwinerProofs.Proof_rg\n",
        encoding="utf-8",
    )
    expected_thms = [f"IntertwinerProof_disc.{t}" for t in disc_b.theorem_names] + [
        f"IntertwinerProof_rg.{t}" for t in rg_bundle.theorem_names
    ]
    (proj / "AuditAxioms.lean").write_text(
        "import IntertwinerProofs\n\n" + "\n".join(f"#print axioms {t}" for t in expected_thms) + "\n",
        encoding="utf-8",
    )

    rep = verify_lake_project(
        proj,
        paranoid=False,
        strict_guards=True,
        expected_theorems=expected_thms,
        timeout_sec=120.0,
    )
    assert rep["ok"] is True, rep
    assert rep["gates"]["gate1_static"]["ok"] is True
    assert rep["gates"]["gate2_build"]["ok"] is True
    assert rep["gates"]["gate3_audit"]["ok"] is True
    assert rep["gates"]["gate3_audit"]["native_audit"]["ok"] is True
    assert rep["gates"]["gate3_audit"]["native_audit"]["junk_value_findings"] == []
    assert rep["gates"]["gate3_audit"]["forbidden_axioms"] == {}
    assert rep["gates"]["gate3_audit"]["missing_theorems"] == []


@pytest.mark.postgres
@pytest.mark.usefixtures("ensure_live_postgres_schema")
@pytest.mark.parametrize("start, legacy", [(4, "null"), (5, "missing"), (6, "blank"), (4, "clean")])
def test_live_postgres_bridge_upgrade_preserves_history(start: int, legacy: str) -> None:
    import psycopg
    from psycopg.types.json import Jsonb

    sql_dir = Path(__file__).resolve().parents[1] / "src/intertwiner/sql"
    valid = {"source_hash": "UV label", "target_hash": "b" * 64, "commuting_checks": [{}]}
    cases = {
        "null": dict(valid, source_hash=None, target_hash=None, source_label="UV", target_label="IR"),
        "missing": {k: v for k, v in valid.items() if k != "source_hash"},
        "blank": dict(valid, target_hash=" "),
        "clean": valid,
    }
    insert = "INSERT INTO blackboard_artifacts VALUES ('BRIDGE_MORPHISM', %s)"
    constraint = "chk_bridge_requires_commuting_checks"
    with psycopg.connect(os.environ["BLACKBOARD_TEST_DSN"], autocommit=True) as conn:
        conn.execute("SET search_path TO pg_temp")
        conn.execute("""
            CREATE TEMP TABLE blackboard_artifacts (
                artifact_kind TEXT NOT NULL, payload JSONB NOT NULL,
                CONSTRAINT chk_bridge_requires_commuting_checks CHECK (payload ? 'commuting_checks')
            )
        """)
        conn.execute(insert, (Jsonb(cases[legacy]),))
        warnings: list[str] = []
        conn.add_notice_handler(lambda diag: warnings.append(diag.message_primary))
        if start < 5:
            conn.execute((sql_dir / "05_bridge_endpoint_hash_format.sql").read_text(encoding="utf-8"))
            with pytest.raises(psycopg.errors.CheckViolation, match=constraint):
                conn.execute(insert, (Jsonb(cases["null"]),))
        migration = (sql_dir / "07_bridge_endpoint_contract.sql").read_text(encoding="utf-8")
        for _ in range(2):
            warnings.clear()
            conn.execute(migration)
            assert conn.execute("""
                SELECT convalidated FROM pg_constraint
                WHERE conrelid = 'pg_temp.blackboard_artifacts'::regclass AND conname = %s
            """, (constraint,)).fetchone() == (legacy == "clean",)
            assert [msg.split(".")[0] for msg in warnings] == (
                [] if legacy == "clean" else [f"Historical bridges violate {constraint}"]
            )
            assert conn.execute("SELECT payload FROM blackboard_artifacts").fetchall() == [(cases[legacy],)]

        invalid = [None, "", "  ", "\t", "\u00a0", "\u3000IR", "IR ", "a" * 64 + "\n", "Z" * 64, 1, {}, []]
        for field in valid:
            missing = {k: v for k, v in valid.items() if k != field}
            for payload in [missing, *({**valid, field: v} for v in invalid)]:
                with pytest.raises(psycopg.errors.CheckViolation, match=constraint):
                    conn.execute(insert, (Jsonb(payload),))
        if legacy != "clean":
            with pytest.raises(psycopg.errors.CheckViolation, match=constraint):
                conn.execute("UPDATE blackboard_artifacts SET payload = payload")
        conn.execute(insert, (Jsonb(valid),))
        conn.execute(insert, (Jsonb(dict(valid, source_hash="a" * 64, target_hash="IR")),))
        conn.execute("INSERT INTO blackboard_artifacts VALUES ('DYNAMICAL_INVARIANT', '{}')")


@pytest.mark.postgres
@pytest.mark.usefixtures("ensure_live_postgres_schema")
@pytest.mark.parametrize(("engine", "grant"), [("SYMPY", "SYMBOLIC_PASS"), ("LEAN4", "FORMALLY_PROVEN")])
def test_live_postgres_anomaly_gate_matches_worker(engine: str, grant: str) -> None:
    import psycopg
    from psycopg.types.json import Jsonb

    from intertwiner.blackboard_worker import VerificationGateDispatcher

    insert = """
        INSERT INTO blackboard_artifacts (
            artifact_id, canonical_hash, artifact_kind, producer_module, model_version,
            precision_mode, ood_regime_tag, invariance_class, payload
        ) VALUES (gen_random_uuid(), %s, 'ALGEBRAIC_SPEC', 'clifford_gatr', 'gate_test',
                  'exact', 'pytest', 'STRICT_INVARIANT', %s)
        RETURNING payload
    """
    certify = """
        INSERT INTO verification_certificates (
            target_hash, verifier_engine, verdict, granted_state, checked_axioms, proof_or_log_hash
        ) VALUES (%s, %s, 'PASS', %s, ARRAY['test_axiom'], %s)
    """
    # Exercise the real promotion trigger. No test certificates survive this transaction.
    with psycopg.connect(os.environ["BLACKBOARD_TEST_DSN"]) as conn, conn.transaction(force_rollback=True):
        for field, key in (
            ("anomaly_cubic_gauge", "q"), ("anomaly_cubic_gauge", "p"),
            ("anomaly_mixed_grav", "q"), ("anomaly_mixed_grav", "p"), ("witten_su2_parity", None),
        ):
            valid = [1, -3, 10**40] if key == "q" else [0]
            missing = object()
            invalid = [
                str(valid[0]), float(valid[0]), None, missing, True, False, {}, [], "NaN", "Infinity",
                0.25, 0 if key == "q" else 1,
            ]
            for values, allowed in ((invalid, False), (valid, True)):
                for value in values:
                    payload = {
                        "anomaly_cubic_gauge": {"p": 0, "q": 1},
                        "anomaly_mixed_grav": {"p": 0, "q": 1},
                        "witten_su2_parity": 0,
                    }
                    container = payload if key is None else payload[field]
                    name = field if key is None else key
                    if value is missing:
                        del container[name]
                    else:
                        container[name] = value
                    target = uuid.uuid4().hex + uuid.uuid4().hex
                    stored = conn.execute(insert, (target, Jsonb(payload))).fetchone()[0]
                    failures = VerificationGateDispatcher._validate_declared_anomalies_and_invariants(stored)
                    assert (failures == []) is allowed, (field, key, value, failures)
                    params = (target, engine, grant, "0" * 64)
                    if allowed:
                        conn.execute(certify, params)
                    else:
                        with pytest.raises(psycopg.errors.CheckViolation, match="chk_algebraic_anomaly_free_on_pass"):
                            with conn.transaction():
                                conn.execute(certify, params)
                    assert conn.execute("""
                        SELECT epistemic_state, (SELECT count(*) FROM verification_certificates WHERE target_hash = %s)
                        FROM blackboard_artifacts WHERE canonical_hash = %s
                    """, (target, target)).fetchone() == ((grant, 1) if allowed else ("CONJECTURED", 0))


@pytest.mark.postgres
@pytest.mark.usefixtures("ensure_live_postgres_schema")
@pytest.mark.parametrize("legacy", [False, True])
def test_live_postgres_anomaly_upgrade_preserves_history(legacy: bool) -> None:
    import psycopg
    from psycopg.types.json import Jsonb

    migration = Path(__file__).resolve().parents[1] / "src/intertwiner/sql/08_exact_anomaly_declarations.sql"
    good = {"anomaly_cubic_gauge": {"p": 0, "q": 1}, "anomaly_mixed_grav": {"p": 0, "q": -2},
            "witten_su2_parity": 0}
    bad = dict(good, anomaly_cubic_gauge={"p": 0, "q": "NaN"})
    insert = "INSERT INTO blackboard_artifacts VALUES (%s, %s, %s)"
    with psycopg.connect(os.environ["BLACKBOARD_TEST_DSN"], autocommit=True) as conn:
        conn.execute("SET search_path TO pg_temp")
        conn.execute("""
            CREATE TEMP TABLE blackboard_artifacts (
                artifact_kind TEXT NOT NULL, epistemic_state TEXT NOT NULL, payload JSONB NOT NULL,
                CONSTRAINT chk_algebraic_anomaly_free_on_pass CHECK (
                    COALESCE((payload->'anomaly_cubic_gauge'->>'q')::NUMERIC, 0) <> 0
                )
            )
        """)
        original = ("ALGEBRAIC_SPEC", "SYMBOLIC_PASS", bad if legacy else good)
        conn.execute(insert, (*original[:2], Jsonb(original[2])))
        warnings: list[str] = []
        conn.add_notice_handler(lambda diag: warnings.append(diag.message_primary))
        for _ in range(2):
            warnings.clear()
            conn.execute(migration.read_text(encoding="utf-8"))
            assert conn.execute("""
                SELECT convalidated FROM pg_constraint
                WHERE conrelid = 'pg_temp.blackboard_artifacts'::regclass
                  AND conname = 'chk_algebraic_anomaly_free_on_pass'
            """).fetchone() == (not legacy,)
            assert [msg.split(".")[0] for msg in warnings] == (
                ["Historical algebraic promotions violate chk_algebraic_anomaly_free_on_pass"] if legacy else []
            )
            with pytest.raises(psycopg.errors.CheckViolation, match="chk_algebraic_anomaly_free_on_pass"):
                conn.execute(insert, ("ALGEBRAIC_SPEC", "FORMALLY_PROVEN", Jsonb(bad)))
            assert conn.execute("SELECT * FROM blackboard_artifacts").fetchall() == [original]
        conn.execute(insert, ("ALGEBRAIC_SPEC", "SYMBOLIC_PASS", Jsonb(good)))
        conn.execute(insert, ("ALGEBRAIC_SPEC", "CONJECTURED", Jsonb(bad)))
        conn.execute(insert, ("DYNAMICAL_INVARIANT", "FORMALLY_PROVEN", Jsonb({})))


@pytest.mark.postgres
@pytest.mark.usefixtures("ensure_live_postgres_schema")
def test_live_postgres_pass_requires_granted_state() -> None:
    import psycopg

    target = uuid.uuid4().hex + uuid.uuid4().hex
    insert = """
        INSERT INTO verification_certificates (
            target_hash, verifier_engine, verdict, granted_state, checked_axioms, proof_or_log_hash
        ) VALUES (%s, 'SYMPY', %s, %s, ARRAY['test_axiom'], %s)
    """
    with psycopg.connect(os.environ["BLACKBOARD_TEST_DSN"]) as conn, conn.transaction(force_rollback=True):
        conn.execute(
            """
            INSERT INTO blackboard_artifacts (
                artifact_id, canonical_hash, artifact_kind, producer_module, model_version,
                precision_mode, ood_regime_tag, invariance_class, payload
            ) VALUES (%s, %s, 'DYNAMICAL_INVARIANT', 'jet_sindy', 'grant_test',
                      'fp64', 'pytest', 'STRICT_INVARIANT', '{}'::jsonb)
            """,
            (uuid.uuid4(), target),
        )
        for invalid in (None, "CONJECTURED", "REFUTED"):
            with pytest.raises(psycopg.errors.CheckViolation, match="chk_pass_requires_granted_state"):
                with conn.transaction():
                    conn.execute(insert, (target, "PASS", invalid, "0" * 64))
        assert conn.execute(
            "SELECT count(*) FROM verification_certificates WHERE target_hash = %s", (target,)
        ).fetchone() == (0,)
        for verdict, grant, expected in (
            ("UNDECIDED", None, "CONJECTURED"),
            ("PASS", "NUMERICAL_PASS", "NUMERICAL_PASS"),
            ("PASS", "SYMBOLIC_PASS", "SYMBOLIC_PASS"),
        ):
            conn.execute(insert, (target, verdict, grant, "1" * 64))
            assert conn.execute(
                "SELECT epistemic_state FROM blackboard_artifacts WHERE canonical_hash = %s", (target,)
            ).fetchone() == (expected,)


@pytest.mark.postgres
@pytest.mark.usefixtures("ensure_live_postgres_schema")
@pytest.mark.parametrize("legacy_null", [False, True])
def test_live_postgres_grant_upgrade_preserves_history(legacy_null: bool) -> None:
    import psycopg

    migration = Path(__file__).resolve().parents[1] / "src/intertwiner/sql/06_pass_requires_granted_state.sql"
    with psycopg.connect(os.environ["BLACKBOARD_TEST_DSN"], autocommit=True) as conn:
        # Replay only the affected columns in a session-local table. The migration
        # commits its own transaction, so exclude public from name resolution.
        conn.execute("SET search_path TO pg_temp")
        conn.execute("""
            CREATE TEMP TABLE verification_certificates (
                verdict TEXT NOT NULL,
                granted_state TEXT,
                CONSTRAINT chk_pass_requires_granted_state CHECK (
                    verdict <> 'PASS'
                    OR granted_state IN ('NUMERICAL_PASS', 'SYMBOLIC_PASS', 'FORMALLY_PROVEN')
                )
            )
        """)
        conn.execute("INSERT INTO verification_certificates VALUES ('PASS', 'SYMBOLIC_PASS')")
        if legacy_null:
            conn.execute("INSERT INTO verification_certificates VALUES ('PASS', NULL)")
        rows = conn.execute("SELECT * FROM verification_certificates ORDER BY granted_state").fetchall()
        warnings: list[str] = []
        conn.add_notice_handler(lambda diag: warnings.append(diag.message_primary))
        for _ in range(2):
            warnings.clear()
            conn.execute(migration.read_text(encoding="utf-8"))
            assert conn.execute("""
                SELECT convalidated FROM pg_constraint
                WHERE conrelid = 'pg_temp.verification_certificates'::regclass
                  AND conname = 'chk_pass_requires_granted_state'
            """).fetchone() == (not legacy_null,)
            assert [msg.split(".")[0] for msg in warnings] == (
                ["Historical PASS certificates violate chk_pass_requires_granted_state"]
                if legacy_null
                else []
            )
            with pytest.raises(psycopg.errors.CheckViolation, match="chk_pass_requires_granted_state"):
                conn.execute("INSERT INTO verification_certificates VALUES ('PASS', NULL)")
            assert conn.execute("SELECT * FROM verification_certificates ORDER BY granted_state").fetchall() == rows


@pytest.mark.postgres
@pytest.mark.usefixtures("ensure_live_postgres_schema")
def test_live_postgres_nan_rejection_and_init_db_idempotence() -> None:
    import psycopg

    from intertwiner.cli import _cmd_init_db

    dsn = os.environ["BLACKBOARD_TEST_DSN"]
    _cmd_init_db(dsn)
    _cmd_init_db(dsn, strict=True)

    with psycopg.connect(dsn, autocommit=True) as conn_strict:
        conn_strict.execute(
            "ALTER TABLE verification_jobs ADD CONSTRAINT chk_tmp_strict_audit CHECK (priority >= -1000) NOT VALID"
        )
        try:
            _cmd_init_db(dsn, strict=False)
            with pytest.raises(RuntimeError, match="Strict init-db failed.*chk_tmp_strict_audit"):
                _cmd_init_db(dsn, strict=True)
        finally:
            conn_strict.execute("ALTER TABLE verification_jobs DROP CONSTRAINT IF EXISTS chk_tmp_strict_audit")

    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            with pytest.raises(psycopg.errors.CheckViolation, match="blackboard_artifacts"):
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


@pytest.mark.postgres
@pytest.mark.usefixtures("ensure_live_postgres_schema")
def test_live_postgres_claim_feedback_for_training() -> None:
    import psycopg

    from intertwiner.blackboard_worker import BlackboardGateway
    from intertwiner.clifford_bridge_proposer import BridgeMorphism, CommutingCheck
    from intertwiner.training_generators_base import claim_feedback_from_postgres
    from intertwiner.unified_blackboard_worker import UnifiedAsyncBlackboardWorker, UnifiedGateDispatcher

    dsn = os.environ["BLACKBOARD_TEST_DSN"]

    async def _run_pg_replay() -> None:
        gw = BlackboardGateway(dsn)
        bad_bridge = BridgeMorphism(
            source_hash="uv_spin10_cl10_0",
            target_hash=f"pg_train_replay_nonpert_{uuid.uuid4().hex}",
            morphism_kind="IR_SYMMETRY_ENHANCEMENT",
            symbol_dictionary={},
            commuting_checks=[
                CommutingCheck(
                    source_op="yukawa_perturbativity_gate",
                    target_op="max|Y_ij| <= 3.5449",
                    discrepancy_norm=4.2,
                    exact_symbolic_match=False,
                )
            ],
        )
        h_bad = await gw.submit_artifact(
            artifact_kind="BRIDGE_MORPHISM",
            payload_obj=bad_bridge,
            producer_module="bridge_opt",
            model_version="pytest_replay_seed",
            precision_mode="fp64",
            ood_regime_tag="pytest_nonpert_replay",
            invariance_class="STRICT_INVARIANT",
        )

        worker = UnifiedAsyncBlackboardWorker(dsn, dispatcher=UnifiedGateDispatcher(), auto_enqueue_lean4=False)
        async with await psycopg.AsyncConnection.connect(dsn) as conn:
            while await worker.process_one_job(conn):
                pass

        claimed = await claim_feedback_from_postgres(dsn, producers=("bridge_opt",), limit=32)
        matching = [r for r in claimed if r.target_hash == h_bad]
        assert matching and matching[0].violation_code == "NON_PERTURBATIVE_YUKAWA"

        claimed_again = await claim_feedback_from_postgres(dsn, producers=("bridge_opt",), limit=32)
        assert all(r.target_hash != h_bad for r in claimed_again)

    asyncio.run(_run_pg_replay())


@pytest.mark.lean4
def test_live_lean4_ps422_rg_and_iso_anharm_6d_families_and_lake_gates(tmp_path: Path) -> None:
    """
    Live Lean 4 verification of the 7th (PS_422 1-loop gauge RG + linear gauge-unification
    bridge) and 8th (6D SO(3) isotropic anharmonic oscillator L_x, L_y, L_z, H + so(3)
    symmetries) distinct formal proof families, including negative rejection tests and
    full Lake Gates 1-3 (`verify_lake_project`).
    """
    import torch

    from intertwiner.blackboard_ast import sympy_to_ast
    from intertwiner.jet_sindy_poincare import analyze_jet_trajectories
    from intertwiner.lean4_sindy_conservation import (
        LEAN4_CONSERVATION_PRELUDE,
        Lean4ConservationPlugin,
        attach_sindy_vector_field,
        compile_sindy_conservation_bundle,
    )
    from intertwiner.lean4_verifier_plugin import (
        LEAN4_CORE_PRELUDE,
        LEAN4_PUBLICATION_AUDITOR_SOURCE,
        LEAN_TOOLCHAIN,
        render_lakefile_toml,
        verify_lake_project,
    )
    from intertwiner.sindy_training_generator import SINDyTrajectoryGenerator
    from intertwiner.spin10_unification_proton import build_ps422_1loop_unification_bridge

    cpu = torch.device("cpu")
    plugin = Lean4ConservationPlugin()

    # 1. Family #7a: PS_422 1-loop gauge RG dynamical conservation -> FORMALLY_PROVEN
    gen_ps = SINDyTrajectoryGenerator(families=("ps422_rg_1loop_3d",), n_points=80, seed=42, device=cpu)
    trajs_ps = [
        gen_ps.generate_family_sample("ps422_rg_1loop_3d", noise_level=0.0).to_jet_samples(noisy=False)
        for _ in range(3)
    ]
    art_ps = analyze_jet_trajectories(
        trajs_ps,
        symbol_order=["a_4c", "a_2l", "a_2r"],
        manifold_traj_index=0,
        sindy_poly_degree=2,
        sindy_threshold=1e-3,
        invariant_poly_degree=2,
        include_inverse_invariants=True,
        min_invariants=2,
        sym_poly_degree=1,
        ai_poincare_steps=160,
        seed=42,
        device=cpu,
    )
    res_ps_dyn = plugin.verify_sindy_discovery(art_ps, require_symbolic_pass=False)
    assert res_ps_dyn.verdict == "PASS" and res_ps_dyn.granted_state == "FORMALLY_PROVEN", (
        res_ps_dyn.counterexample_witness
    )

    # 2. Family #7b: PS_422 linear gauge-unification BRIDGE_MORPHISM -> FORMALLY_PROVEN (and tampered -> FAIL)
    ps_bridge = build_ps422_1loop_unification_bridge(source_hash="a" * 64, target_hash="b" * 64)
    ps_br_payload = ps_bridge.model_dump(mode="json")
    res_ps_br = plugin.verify_artifact(
        canonical_hash="c" * 64,
        artifact_kind="BRIDGE_MORPHISM",
        payload=ps_br_payload,
        current_epistemic_state="SYMBOLIC_PASS",
        require_symbolic_pass=True,
    )
    assert res_ps_br.verdict == "PASS" and res_ps_br.granted_state == "FORMALLY_PROVEN", (
        res_ps_br.counterexample_witness
    )
    tampered_br = {
        **ps_br_payload,
        "symbol_dictionary": {
            **ps_br_payload["symbol_dictionary"],
            "alpha_4c_inv": sympy_to_ast(
                sp.Symbol("alpha_gut_inv") - 7 * sp.Symbol("delta_t_2pi")
            ).model_dump(mode="json"),
        },
    }
    res_ps_br_bad = plugin.verify_artifact(
        canonical_hash="d" * 64,
        artifact_kind="BRIDGE_MORPHISM",
        payload=tampered_br,
        current_epistemic_state="SYMBOLIC_PASS",
        require_symbolic_pass=True,
    )
    assert res_ps_br_bad.verdict == "FAIL"

    # 3. Family #8: 6D SO(3) isotropic anharmonic oscillator (L_x, L_y, L_z, H + so(3)) -> FORMALLY_PROVEN
    gen_iso = SINDyTrajectoryGenerator(families=("iso_anharm_6d",), n_points=80, seed=42, device=cpu)
    trajs_iso = [
        gen_iso.generate_family_sample("iso_anharm_6d", noise_level=0.0).to_jet_samples(noisy=False)
        for _ in range(12)
    ]
    art_iso = analyze_jet_trajectories(
        trajs_iso,
        symbol_order=["q1", "q2", "q3", "p1", "p2", "p3"],
        manifold_traj_index=0,
        sindy_poly_degree=3,
        sindy_threshold=1e-2,
        invariant_poly_degree=4,
        include_inverse_invariants=False,
        min_invariants=4,
        sym_poly_degree=1,
        ai_poincare_steps=160,
        seed=42,
        device=cpu,
    )
    res_iso = plugin.verify_sindy_discovery(art_iso, require_symbolic_pass=False)
    assert res_iso.verdict == "PASS" and res_iso.granted_state == "FORMALLY_PROVEN", (
        res_iso.counterexample_witness
    )

    # Negative check: harmonic approximation H_0 = q^2 + p^2 is NOT conserved on iso_anharm_6d
    q1, q2, q3, p1, p2, p3 = sp.symbols("q1 q2 q3 p1 p2 p3")
    bad_iso_bundle = compile_sindy_conservation_bundle(
        art_iso.sindy_field.vector_field_asts,
        [sympy_to_ast(q1**2 + q2**2 + q3**2 + p1**2 + p2**2 + p3**2)],
        phase_symbol_order=["q1", "q2", "q3", "p1", "p2", "p3"],
    )
    assert plugin.run_lean_bundle(bad_iso_bundle).ok is False

    # 4. Standalone Lake project Gates 1-3 covering all three new proof modules
    proj = tmp_path / "part5_lake_proj"
    (proj / "IntertwinerProofs").mkdir(parents=True)
    (proj / "Audit").mkdir(parents=True)
    (proj / "lean-toolchain").write_text(LEAN_TOOLCHAIN + "\n", encoding="utf-8")
    (proj / "lakefile.toml").write_text(render_lakefile_toml(include_auditor=True), encoding="utf-8")
    (proj / "Audit" / "PublicationAudit.lean").write_text(
        LEAN4_PUBLICATION_AUDITOR_SOURCE, encoding="utf-8"
    )
    core_stripped = LEAN4_CORE_PRELUDE.strip()
    cons_stripped = LEAN4_CONSERVATION_PRELUDE.strip()
    (proj / "IntertwinerProofs" / "Prelude.lean").write_text(core_stripped + "\n", encoding="utf-8")
    (proj / "IntertwinerProofs" / "ConservationPrelude.lean").write_text(
        "import IntertwinerProofs.Prelude\n\n" + cons_stripped + "\n", encoding="utf-8"
    )

    ps_dyn_b = plugin.compile_artifact_bundle("DYNAMICAL_INVARIANT", attach_sindy_vector_field(art_ps))
    ps_br_b = plugin.compile_artifact_bundle("BRIDGE_MORPHISM", ps_br_payload)
    iso_b = plugin.compile_artifact_bundle("DYNAMICAL_INVARIANT", attach_sindy_vector_field(art_iso))

    ps_dyn_body = ps_dyn_b.lean_source.strip()[len(core_stripped) :].strip()[len(cons_stripped) :].strip()
    ps_br_body = ps_br_b.lean_source.strip()[len(core_stripped) :].strip()
    iso_body = iso_b.lean_source.strip()[len(core_stripped) :].strip()[len(cons_stripped) :].strip()

    (proj / "IntertwinerProofs" / "Proof_ps422_rg.lean").write_text(
        "import IntertwinerProofs.Prelude\nimport IntertwinerProofs.ConservationPrelude\n"
        f"namespace IntertwinerProof_ps422_rg\n{ps_dyn_body}\nend IntertwinerProof_ps422_rg\n",
        encoding="utf-8",
    )
    (proj / "IntertwinerProofs" / "Proof_ps422_bridge.lean").write_text(
        "import IntertwinerProofs.Prelude\n"
        f"namespace IntertwinerProof_ps422_bridge\n{ps_br_body}\nend IntertwinerProof_ps422_bridge\n",
        encoding="utf-8",
    )
    (proj / "IntertwinerProofs" / "Proof_iso_anharm_6d.lean").write_text(
        "import IntertwinerProofs.Prelude\nimport IntertwinerProofs.ConservationPrelude\n"
        f"namespace IntertwinerProof_iso_anharm_6d\n{iso_body}\nend IntertwinerProof_iso_anharm_6d\n",
        encoding="utf-8",
    )
    (proj / "IntertwinerProofs.lean").write_text(
        "import IntertwinerProofs.Prelude\n"
        "import IntertwinerProofs.ConservationPrelude\n"
        "import IntertwinerProofs.Proof_ps422_rg\n"
        "import IntertwinerProofs.Proof_ps422_bridge\n"
        "import IntertwinerProofs.Proof_iso_anharm_6d\n",
        encoding="utf-8",
    )
    expected_thms = (
        [f"IntertwinerProof_ps422_rg.{t}" for t in ps_dyn_b.theorem_names]
        + [f"IntertwinerProof_ps422_bridge.{t}" for t in ps_br_b.theorem_names]
        + [f"IntertwinerProof_iso_anharm_6d.{t}" for t in iso_b.theorem_names]
    )
    (proj / "AuditAxioms.lean").write_text(
        "import IntertwinerProofs\n\n" + "\n".join(f"#print axioms {t}" for t in expected_thms) + "\n",
        encoding="utf-8",
    )

    rep = verify_lake_project(
        proj,
        paranoid=False,
        strict_guards=True,
        expected_theorems=expected_thms,
        timeout_sec=120.0,
    )
    assert rep["ok"] is True, rep
    assert rep["gates"]["gate1_static"]["ok"] is True
    assert rep["gates"]["gate2_build"]["ok"] is True
    assert rep["gates"]["gate3_audit"]["ok"] is True
    assert rep["gates"]["gate3_audit"]["native_audit"]["ok"] is True
    assert rep["gates"]["gate3_audit"]["native_audit"]["junk_value_findings"] == []
    assert rep["gates"]["gate3_audit"]["forbidden_axioms"] == {}
    assert rep["gates"]["gate3_audit"]["missing_theorems"] == []


@pytest.mark.lean4
def test_live_lean4_dynkin_label_sm_ps_su5_anomalies_and_negative_controls() -> None:
    """N2.3 live Lean 4.35.0 verification of SM, Pati-Salam, and SU(5)xU(1)_X directly from Dynkin labels."""
    from intertwiner.lean4_verifier_plugin import Lean4VerifierPlugin

    plugin = Lean4VerifierPlugin()

    sm_payload = {
        "cartan_type": "D5",
        "subgroup_cartan": "A2 + A1 + U1",
        "uv_dynkin_labels": [0, 0, 0, 0, 1],
        "chiral_anomaly_terms": [
            {"multiplicity": 1, "factor_weights": [[1, 0], [1]], "u1_charges": [{"p": 1, "q": 6}]},
            {"multiplicity": 1, "factor_weights": [[0, 1], [0]], "u1_charges": [{"p": -2, "q": 3}]},
            {"multiplicity": 1, "factor_weights": [[0, 1], [0]], "u1_charges": [{"p": 1, "q": 3}]},
            {"multiplicity": 1, "factor_weights": [[0, 0], [1]], "u1_charges": [{"p": -1, "q": 2}]},
            {"multiplicity": 1, "factor_weights": [[0, 0], [0]], "u1_charges": [{"p": 1, "q": 1}]},
            {"multiplicity": 1, "factor_weights": [[0, 0], [0]], "u1_charges": [{"p": 0, "q": 1}]},
        ],
    }
    ps_payload = {
        "cartan_type": "D5",
        "subgroup_cartan": "A3 + A1 + A1",
        "uv_dynkin_labels": [0, 0, 0, 0, 1],
        "chiral_anomaly_terms": [
            {"multiplicity": 1, "factor_weights": [[1, 0, 0], [1], [0]], "u1_charges": []},
            {"multiplicity": 1, "factor_weights": [[0, 0, 1], [0], [1]], "u1_charges": []},
        ],
    }
    su5x_payload = {
        "cartan_type": "D5",
        "subgroup_cartan": "A4 + U1",
        "uv_dynkin_labels": [0, 0, 0, 0, 1],
        "chiral_anomaly_terms": [
            {"multiplicity": 1, "factor_weights": [[0, 1, 0, 0]], "u1_charges": [{"p": -1, "q": 1}]},
            {"multiplicity": 1, "factor_weights": [[0, 0, 0, 1]], "u1_charges": [{"p": 3, "q": 1}]},
            {"multiplicity": 1, "factor_weights": [[0, 0, 0, 0]], "u1_charges": [{"p": -5, "q": 1}]},
        ],
    }
    for idx, payload in enumerate((sm_payload, ps_payload, su5x_payload)):
        res = plugin.verify_artifact(
        current_epistemic_state="SYMBOLIC_PASS",
            canonical_hash=f"{idx}" * 64,
            artifact_kind="ALGEBRAIC_SPEC",
            payload=payload,
            require_gap_provenance=True,
        )
        assert res.verdict == "PASS" and res.granted_state == "FORMALLY_PROVEN"

    # Negative 1: fake A1 + SM payload rejected at compile time
    fake_a1 = {**sm_payload, "cartan_type": "A1", "subgroup_cartan": None}
    r_fake = plugin.verify_artifact(
        current_epistemic_state="SYMBOLIC_PASS",
        canonical_hash="f" * 64, artifact_kind="ALGEBRAIC_SPEC", payload=fake_a1
    )
    assert r_fake.verdict == "UNDECIDED"
    assert r_fake.counterexample_witness is not None
    assert r_fake.counterexample_witness["violation"] == "LEAN4_UNFORMALIZABLE"

    # Negative 2: anomalous SM spectrum (dropping e_c) rejected by Lean 4 kernel
    bad_sm = {**sm_payload, "chiral_anomaly_terms": sm_payload["chiral_anomaly_terms"][:-2]}
    r_bad = plugin.verify_artifact(
        current_epistemic_state="SYMBOLIC_PASS",
        canonical_hash="e" * 64, artifact_kind="ALGEBRAIC_SPEC", payload=bad_sm
    )
    assert r_bad.verdict == "FAIL"


@pytest.mark.postgres
@pytest.mark.usefixtures("ensure_live_postgres_schema")
def test_live_postgres_negative_immutability_dag_and_constraints() -> None:
    import psycopg

    dsn = os.environ["BLACKBOARD_TEST_DSN"]
    h_a = uuid.uuid4().hex + uuid.uuid4().hex
    h_b = uuid.uuid4().hex + uuid.uuid4().hex
    h_bad_alg_q0 = uuid.uuid4().hex + uuid.uuid4().hex
    h_bad_alg_missing = uuid.uuid4().hex + uuid.uuid4().hex

    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            for h in (h_a, h_b):
                cur.execute(
                    """
                    INSERT INTO blackboard_artifacts (
                        artifact_id, canonical_hash, artifact_kind, producer_module, model_version,
                        precision_mode, ood_regime_tag, invariance_class, epistemic_state, payload
                    ) VALUES (
                        %s, %s, 'DYNAMICAL_INVARIANT', 'jet_sindy', 'pg_neg_v1',
                        'fp64', 'pytest_neg', 'STRICT_INVARIANT', 'CONJECTURED', '{"x": 1}'::jsonb
                    )
                    """,
                    (str(uuid.uuid4()), h),
                )
        conn.commit()

        # 1. t_guard_artifact_immutability rejects direct UPDATE and DELETE
        with pytest.raises(psycopg.errors.RaiseException, match="immutable|UPDATE|DELETE"):
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE blackboard_artifacts SET payload = '{\"x\": 2}'::jsonb WHERE canonical_hash = %s",
                    (h_a,),
                )
        conn.rollback()

        with pytest.raises(psycopg.errors.RaiseException, match="immutable|DELETE|append-only"):
            with conn.cursor() as cur:
                cur.execute("DELETE FROM blackboard_artifacts WHERE canonical_hash = %s", (h_a,))
        conn.rollback()

        # 2. t_enforce_provenance_dag rejects 2-cycles
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO artifact_provenance (child_hash, parent_hash) VALUES (%s, %s)",
                (h_b, h_a),
            )
        conn.commit()

        with pytest.raises(psycopg.errors.RaiseException, match="Provenance cycle detected"):
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO artifact_provenance (child_hash, parent_hash) VALUES (%s, %s)",
                    (h_a, h_b),
                )
        conn.rollback()

        # 3. chk_algebraic_anomaly_free_on_pass rejects q=0 and missing fields upon promotion
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO blackboard_artifacts (
                    artifact_id, canonical_hash, artifact_kind, producer_module, model_version,
                    precision_mode, ood_regime_tag, invariance_class, epistemic_state, payload
                ) VALUES (
                    %s, %s, 'ALGEBRAIC_SPEC', 'clifford_gatr', 'pg_neg_v1',
                    'exact', 'pytest_neg', 'STRICT_INVARIANT', 'CONJECTURED',
                    '{"anomaly_cubic_gauge": {"p": 0, "q": 0}, "anomaly_mixed_grav": {"p": 0, "q": 1}, "witten_su2_parity": 0}'::jsonb
                )
                """,
                (str(uuid.uuid4()), h_bad_alg_q0),
            )
            cur.execute(
                """
                INSERT INTO blackboard_artifacts (
                    artifact_id, canonical_hash, artifact_kind, producer_module, model_version,
                    precision_mode, ood_regime_tag, invariance_class, epistemic_state, payload
                ) VALUES (
                    %s, %s, 'ALGEBRAIC_SPEC', 'clifford_gatr', 'pg_neg_v1',
                    'exact', 'pytest_neg', 'STRICT_INVARIANT', 'CONJECTURED',
                    '{"witten_su2_parity": 0}'::jsonb
                )
                """,
                (str(uuid.uuid4()), h_bad_alg_missing),
            )
        conn.commit()

        for h_bad in (h_bad_alg_q0, h_bad_alg_missing):
            with pytest.raises(psycopg.errors.CheckViolation, match="chk_algebraic_anomaly_free_on_pass"):
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO verification_certificates (
                            target_hash, verifier_engine, verdict, granted_state,
                            checked_axioms, proof_or_log_hash, elapsed_ms
                        ) VALUES (
                            %s, 'SYMPY', 'PASS', 'SYMBOLIC_PASS',
                            ARRAY['test_axiom'], %s, 1
                        )
                        """,
                        (h_bad, "0" * 64),
                    )
            conn.rollback()

        # 4. chk_formally_proven_requires_lean4 rejects non-LEAN4 promotion
        with pytest.raises(psycopg.errors.CheckViolation, match="chk_formally_proven_requires_lean4"):
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO verification_certificates (
                        target_hash, verifier_engine, verdict, granted_state,
                        checked_axioms, proof_or_log_hash, elapsed_ms
                    ) VALUES (
                        %s, 'SYMPY', 'PASS', 'FORMALLY_PROVEN',
                        ARRAY['test_axiom'], %s, 1
                    )
                    """,
                    (h_a, "0" * 64),
                )
        conn.rollback()

        # 5. t_guard_counterexample_feedback_immutability blocks witness mutation and DELETE
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO verification_certificates (
                    target_hash, verifier_engine, verdict, granted_state,
                    checked_axioms, proof_or_log_hash, counterexample_witness, elapsed_ms
                ) VALUES (
                    %s, 'SYMPY', 'FAIL', NULL,
                    ARRAY['test_axiom'], %s, '{"violation": "TEST_FAIL"}'::jsonb, 1
                ) RETURNING cert_id
                """,
                (h_a, "0" * 64),
            )
            cert_id = int(cur.fetchone()[0])
            cur.execute(
                "SELECT feedback_id FROM counterexample_feedback WHERE cert_id = %s",
                (cert_id,),
            )
            fb_id = int(cur.fetchone()[0])
        conn.commit()

        with pytest.raises(psycopg.errors.RaiseException, match="immutable"):
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE counterexample_feedback SET violation_code = 'TAMPERED' WHERE feedback_id = %s",
                    (fb_id,),
                )
        conn.rollback()

        with pytest.raises(psycopg.errors.RaiseException, match="DELETE forbidden|append-only"):
            with conn.cursor() as cur:
                cur.execute("DELETE FROM counterexample_feedback WHERE feedback_id = %s", (fb_id,))
        conn.rollback()




@pytest.mark.gap
def test_review_levi_branching() -> None:
    from tools.physics_review_mcp import check_lie_branching

    terms = check_lie_branching("A2", "A1 + U1", 2, [1, 0])
    assert sorted(terms, key=lambda term: term["dimensions"]) == [
        {"weights": ((0,),), "dimensions": (1,), "charges": ["-2"], "multiplicity": 1},
        {"weights": ((1,),), "dimensions": (2,), "charges": ["1"], "multiplicity": 1},
    ]
    with pytest.raises(ValueError, match="deleted root yields a different subgroup"):
        check_lie_branching("A3", "A2 + U1", 2, [1, 0, 0])


@pytest.mark.lean4
def test_live_prelude_rep_exact_divisibility_soundness_and_lake_audit(tmp_path: Path) -> None:
    """MJ-16 live gate: exactDiv negative control (den ∤ num), _sound theorems & Gate 1-3 Lake audit."""
    import subprocess

    from intertwiner.lean4_verifier_plugin import (
        LEAN4_CORE_PRELUDE,
        LEAN4_PUBLICATION_AUDITOR_SOURCE,
        LEAN_TOOLCHAIN,
        STRICT_LEAN_CLI_FLAGS,
        Lean4VerifierPlugin,
        compile_algebraic_spec_obligations,
        render_lakefile_toml,
        verify_lake_project,
    )

    sm_payload = {
        "cartan_type": "D5",
        "subgroup_cartan": "A2 + A1 + U1",
        "uv_dynkin_labels": [0, 0, 0, 0, 1],
        "chiral_anomaly_terms": [
            {"multiplicity": 1, "factor_weights": [[1, 0], [1]], "u1_charges": [{"p": 1, "q": 6}]},
            {"multiplicity": 1, "factor_weights": [[0, 1], [0]], "u1_charges": [{"p": -2, "q": 3}]},
            {"multiplicity": 1, "factor_weights": [[0, 1], [0]], "u1_charges": [{"p": 1, "q": 3}]},
            {"multiplicity": 1, "factor_weights": [[0, 0], [1]], "u1_charges": [{"p": -1, "q": 2}]},
            {"multiplicity": 1, "factor_weights": [[0, 0], [0]], "u1_charges": [{"p": 1, "q": 1}]},
            {"multiplicity": 1, "factor_weights": [[0, 0], [0]], "u1_charges": [{"p": 0, "q": 1}]},
        ],
    }

    # 1. Per-artifact Lean 4 verification upgrades SM Dynkin-label _sound obligations to FORMALLY_PROVEN
    plugin = Lean4VerifierPlugin()
    res = plugin.verify_artifact(
        canonical_hash="f" * 64,
        artifact_kind="ALGEBRAIC_SPEC",
        payload=sm_payload,
        current_epistemic_state="SYMBOLIC_PASS",
    )
    assert res.verdict == "PASS", res.counterexample_witness
    assert res.granted_state == "FORMALLY_PROVEN"

    # 2. Negative control: den ∤ num (7 / 3 truncates to 2, but exactDiv 7 3 must reject some 2)
    neg_file = tmp_path / "NegExactDiv.lean"
    neg_file.write_text(
        LEAN4_CORE_PRELUDE
        + "\ntheorem forged_trunc_div : PhysicsBlackboard.exactDiv 7 3 = some 2 := by decide\n",
        encoding="utf-8",
    )
    neg_proc = subprocess.run(
        ["lean", *STRICT_LEAN_CLI_FLAGS, str(neg_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert neg_proc.returncode != 0

    # 3. Full Lake Gate 1-3 audit (including PublicationAudit strict_guards junk-value check)
    bundle = compile_algebraic_spec_obligations(sm_payload)
    lake_dir = tmp_path / "rep_sound_lake"
    lib_dir = lake_dir / "IntertwinerProofs"
    audit_dir = lake_dir / "Audit"
    lib_dir.mkdir(parents=True)
    audit_dir.mkdir(parents=True)
    (lake_dir / "lean-toolchain").write_text(f"{LEAN_TOOLCHAIN}\n", encoding="utf-8")
    (lake_dir / "lakefile.toml").write_text(
        render_lakefile_toml(lib_name="IntertwinerProofs", include_auditor=True),
        encoding="utf-8",
    )
    (lib_dir / "CorePrelude.lean").write_text(LEAN4_CORE_PRELUDE, encoding="utf-8")

    # Strip the embedded prelude and #print axioms from the standalone artifact source into a Lake module
    body_lines = [
        line
        for line in bundle.lean_source[len(LEAN4_CORE_PRELUDE) :].splitlines()
        if not line.strip().startswith("#print axioms")
    ]
    mod_src = (
        "import IntertwinerProofs.CorePrelude\n\n"
        "namespace IntertwinerProof_sm_dynkin\n\n"
        + "\n".join(body_lines)
        + "\n\nend IntertwinerProof_sm_dynkin\n"
    )
    (lib_dir / "SmDynkin.lean").write_text(mod_src, encoding="utf-8")
    (lake_dir / "IntertwinerProofs.lean").write_text(
        "import IntertwinerProofs.CorePrelude\nimport IntertwinerProofs.SmDynkin\n",
        encoding="utf-8",
    )
    (lake_dir / "AuditAxioms.lean").write_text(
        "import IntertwinerProofs\n"
        + "\n".join(f"#print axioms IntertwinerProof_sm_dynkin.{t}" for t in bundle.theorem_names)
        + "\n",
        encoding="utf-8",
    )
    (audit_dir / "PublicationAudit.lean").write_text(LEAN4_PUBLICATION_AUDITOR_SOURCE, encoding="utf-8")

    report = verify_lake_project(lake_dir, paranoid=False, strict_toolchain=True)
    assert report["ok"] is True, report
    assert report["gates"]["gate1_static"]["ok"] is True
    assert report["gates"]["gate2_build"]["ok"] is True
    gate3 = report["gates"]["gate3_audit"]
    assert gate3["ok"] is True
    assert gate3["native_audit"]["forbidden_axioms"] == {}
    assert gate3["native_audit"]["junk_value_findings"] == []

