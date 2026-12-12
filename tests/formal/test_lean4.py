from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest
import sympy as sp

import intertwiner.lean4_verifier_plugin.dispatcher as lean_disp_mod
from intertwiner.blackboard_ast import ExactRational, Op, Rat, Sym, sympy_to_ast
from intertwiner.blackboard_worker import GateEvaluationResult
from intertwiner.clifford_bridge_proposer import BridgeMorphism, CommutingCheck
from intertwiner.equivariant_simplicial_gnn import DiscreteComplexSpec, TorusCellComplex2D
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
from intertwiner.lean4_verifier_plugin import (
    Lean4EnabledGateDispatcher,
    Lean4VerifierPlugin,
    LeanRunReport,
    _sanitize_lean_ident,
    compile_discrete_complex_obligations,
    compile_dynamical_invariant_obligations,
    compile_expr_identities_bundle,
    emit_lean_expr_identity_obligation,
    enqueue_lean4_promotions,
)


def _make_gate_result(
    verdict: str,
    granted_state: str | None,
    verifier_engine: str,
    elapsed_ms: float,
    *,
    derived_exprs: dict[str, Any] | None = None,
    counterexample_witness: dict[str, Any] | None = None,
) -> GateEvaluationResult:
    return GateEvaluationResult(
        target_hash="a" * 64,
        verdict=verdict,
        granted_state=granted_state,
        verifier_engine=verifier_engine,
        checked_axioms=["AX1"] if verifier_engine == "SYMPY" else ["LEAN4_KERNEL"],
        proof_or_log_hash="0" * 64,
        counterexample_witness=counterexample_witness,
        derived_exprs=derived_exprs or {},
        elapsed_ms=elapsed_ms,
    )


def test_lean4_dispatcher_inline_promotion_verdicts(monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = Lean4VerifierPlugin()
    dispatcher = Lean4EnabledGateDispatcher(lean_plugin=plugin, auto_promote_to_lean4=True)
    sym_pass = _make_gate_result("PASS", "SYMBOLIC_PASS", "SYMPY", 2.0, derived_exprs={"k": "v"})

    monkeypatch.setattr(lean_disp_mod.VerificationGateDispatcher, "evaluate", lambda *_a, **_kw: sym_pass)
    monkeypatch.setattr(plugin, "is_available", lambda: True)

    lean_pass = _make_gate_result("PASS", "FORMALLY_PROVEN", "LEAN4", 5.0)
    monkeypatch.setattr(plugin, "verify_artifact", lambda **_kw: lean_pass)
    out_pass = dispatcher.evaluate(canonical_hash="a" * 64, artifact_kind="ALGEBRAIC_SPEC", payload={})
    assert out_pass.granted_state == "FORMALLY_PROVEN"
    assert out_pass.derived_exprs == {"k": "v"}
    assert out_pass.elapsed_ms == 7.0

    lean_fail = _make_gate_result("FAIL", "REFUTED", "LEAN4", 1.0, counterexample_witness={"reason": "bad"})
    monkeypatch.setattr(plugin, "verify_artifact", lambda **_kw: lean_fail)
    assert dispatcher.evaluate(canonical_hash="a" * 64, artifact_kind="ALGEBRAIC_SPEC", payload={}).verdict == "FAIL"

    lean_und = _make_gate_result("UNDECIDED", None, "LEAN4", 1.0, counterexample_witness={"reason": "timeout"})
    monkeypatch.setattr(plugin, "verify_artifact", lambda **_kw: lean_und)
    assert (
        dispatcher.evaluate(canonical_hash="a" * 64, artifact_kind="ALGEBRAIC_SPEC", payload={}).granted_state
        == "SYMBOLIC_PASS"
    )
    out_direct = dispatcher.evaluate(
        canonical_hash="a" * 64,
        artifact_kind="ALGEBRAIC_SPEC",
        payload={},
        requested_gate="LEAN4",
        current_epistemic_state="SYMBOLIC_PASS",
    )
    assert out_direct.verdict == "UNDECIDED"


def test_enqueue_lean4_promotions_missing_psycopg_and_mocked_pg(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lean_disp_mod, "psycopg", None)
    with pytest.raises(ImportError, match="Install psycopg v3"):
        asyncio.run(enqueue_lean4_promotions("postgresql://fake", limit=5))

    executed_sql: list[str] = []

    class _FakeCur:
        rowcount = 3

        async def __aenter__(self) -> _FakeCur:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def execute(self, sql: str, _params: Any = None) -> None:
            executed_sql.append(sql.strip())

    class _FakeTx:
        async def __aenter__(self) -> _FakeTx:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

    class _FakeConn:
        async def __aenter__(self) -> _FakeConn:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        def transaction(self) -> _FakeTx:
            return _FakeTx()

        def cursor(self) -> _FakeCur:
            return _FakeCur()

    class _FakePsycopg:
        class AsyncConnection:
            @staticmethod
            async def connect(_dsn: str) -> _FakeConn:
                return _FakeConn()

    monkeypatch.setattr(lean_disp_mod, "psycopg", _FakePsycopg)
    inserted = asyncio.run(enqueue_lean4_promotions("postgresql://fake", limit=10))
    assert inserted == 3
    assert len(executed_sql) == 2
    assert "pg_notify" in executed_sql[1]


def test_lean4_conservation_plugin_fallback_path(monkeypatch: pytest.MonkeyPatch) -> None:
    cons_plugin = Lean4ConservationPlugin()
    monkeypatch.setattr(
        Lean4VerifierPlugin,
        "compile_artifact_bundle",
        lambda *_a, **_kw: "DELEGATED_BUNDLE",
    )
    res_obj: Any = cons_plugin.compile_artifact_bundle("ALGEBRAIC_SPEC", {})
    assert res_obj == "DELEGATED_BUNDLE"


def _base_algebraic_payload() -> dict[str, Any]:
    x, y = sp.symbols("x y")
    eq_ok = Op("eq", sympy_to_ast((x + y) ** 2), sympy_to_ast(x**2 + 2 * x * y + y**2)).model_dump(
        mode="json"
    )
    return {
        "clifford_signature": [3, 0, 0],
        "cartan_type": "A1",
        "subgroup_cartan": None,
        "symbols": [{"name": "x", "domain": "real"}, {"name": "y", "domain": "real"}],
        "invariant_basis": [{"label": "id", "grade": 0, "degree": 2, "expr": eq_ok}],
        "anomaly_cubic_gauge": {"p": 0, "q": 1},
        "anomaly_mixed_grav": {"p": 0, "q": 1},
        "witten_su2_parity": 0,
        "chiral_anomaly_terms": [
            {
                "label": "Q_L",
                "multiplicity": 1,
                "dim": 6,
                "cubic_gauge": {"p": 1, "q": 36},
                "mixed_grav": {"p": 1, "q": 1},
                "witten_2t": 3,
            },
            {
                "label": "u_c",
                "multiplicity": 1,
                "dim": 3,
                "cubic_gauge": {"p": -8, "q": 9},
                "mixed_grav": {"p": -2, "q": 1},
                "witten_2t": 0,
            },
            {
                "label": "d_c",
                "multiplicity": 1,
                "dim": 3,
                "cubic_gauge": {"p": 1, "q": 9},
                "mixed_grav": {"p": 1, "q": 1},
                "witten_2t": 0,
            },
            {
                "label": "L_L",
                "multiplicity": 1,
                "dim": 2,
                "cubic_gauge": {"p": -1, "q": 4},
                "mixed_grav": {"p": -1, "q": 1},
                "witten_2t": 1,
            },
            {
                "label": "e_c",
                "multiplicity": 1,
                "dim": 1,
                "cubic_gauge": {"p": 1, "q": 1},
                "mixed_grav": {"p": 1, "q": 1},
                "witten_2t": 0,
            },
        ],
    }


def test_lean4_identifier_and_generator_sanitization() -> None:
    assert _sanitize_lean_ident("theorem") == "id_theorem"
    assert _sanitize_lean_ident("def") == "id_def"

    with pytest.raises(ValueError, match="empty expression-identities bundle"):
        compile_expr_identities_bundle([])

    x, y = sp.symbols("x y")
    malicious_gen = SymmetryGenerator(
        name="evil : True := trivial\naxiom backdoor : False\ndef _x",
        vector_field_ast={"x": sympy_to_ast(y), "y": sympy_to_ast(-x)},
        commutator_residual_inf=0.0,
    )
    bundle = compile_sindy_conservation_bundle(
        vector_field_asts={"x": sympy_to_ast(y), "y": sympy_to_ast(-x)},
        conserved_invariants=[sympy_to_ast(x**2 + y**2)],
        phase_symbol_order=["x", "y"],
        symmetry_generators=[malicious_gen],
        verify_symmetries=True,
    )
    assert "axiom backdoor" not in bundle.lean_source
    assert ": False" not in bundle.lean_source


@pytest.mark.parametrize(
    ("patch", "expected_verdict", "expected_violation"),
    [
        ({"anomaly_cubic_gauge": {"p": 0.9, "q": 1}}, "UNDECIDED", "LEAN4_UNFORMALIZABLE"),
        ({"anomaly_cubic_gauge": {"p": False, "q": 1}}, "UNDECIDED", "LEAN4_UNFORMALIZABLE"),
        (
            {
                "invariant_basis": [
                    {
                        "label": "id",
                        "grade": 0,
                        "degree": 1,
                        "expr": Op("eq", Op("add", Sym("x"), Rat(0)), Sym("x")).model_dump(mode="json"),
                    },
                    {
                        "label": "bad",
                        "grade": 0,
                        "degree": 0,
                        "expr": Op("lt", Rat(1), Rat(0)).model_dump(mode="json"),
                    },
                ]
            },
            "UNDECIDED",
            "LEAN4_UNFORMALIZABLE",
        ),
        ({"invariant_basis": [123]}, "UNDECIDED", "LEAN4_UNFORMALIZABLE"),
    ],
)
def test_lean4_rejects_malformed_or_false_algebraic_patches(
    patch: dict[str, Any], expected_verdict: str, expected_violation: str
) -> None:
    plugin = Lean4VerifierPlugin()
    res = plugin.verify_artifact(
        canonical_hash="a" * 64,
        artifact_kind="ALGEBRAIC_SPEC",
        payload={**_base_algebraic_payload(), **patch},
    )
    assert res.verdict == expected_verdict, (patch, res)
    assert res.counterexample_witness is not None
    assert res.counterexample_witness["violation"] == expected_violation


def test_lean4_false_witten_parity_offline_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = Lean4VerifierPlugin()
    false_payload = {**_base_algebraic_payload(), "witten_su2_parity": -2}
    bundle = plugin.compile_artifact_bundle("ALGEBRAIC_SPEC", false_payload)
    assert "algebraic_witten_su2_parity_zero" in bundle.theorem_names

    monkeypatch.setattr(plugin, "is_available", lambda: False)
    res_missing = plugin.verify_artifact(
        canonical_hash="a" * 64, artifact_kind="ALGEBRAIC_SPEC", payload=false_payload
    )
    assert res_missing.verdict == "UNDECIDED"
    assert res_missing.counterexample_witness is not None
    assert res_missing.counterexample_witness["violation"] == "LEAN4_BINARY_NOT_FOUND"

    monkeypatch.setattr(plugin, "is_available", lambda: True)
    fake_fail = LeanRunReport(
        ok=False,
        timed_out=False,
        returncode=1,
        theorem_axioms={"algebraic_witten_su2_parity_zero": frozenset({"sorryAx"})},
        forbidden_axioms_found={"algebraic_witten_su2_parity_zero": ["sorryAx"]},
        missing_theorems=(),
        diagnostics=[{"line": 1, "col": 1, "severity": "error", "message": "tactic 'decide' failed"}],
        stdout="",
        stderr="",
        proof_log_hash="1" * 64,
    )
    monkeypatch.setattr(plugin, "run_lean_bundle", lambda _b: fake_fail)
    res_fail = plugin.verify_artifact(
        canonical_hash="a" * 64, artifact_kind="ALGEBRAIC_SPEC", payload=false_payload
    )
    assert res_fail.verdict == "FAIL"
    assert res_fail.counterexample_witness is not None
    assert res_fail.counterexample_witness["violation"] == "UNTRUSTED_AXIOM_DETECTED"


def test_lean4_rejects_bad_jacobi_and_nested_pow_dos() -> None:
    plugin = Lean4VerifierPlugin()
    x = sp.Symbol("x")
    bad_dyn = DynamicalInvariantSpec(
        source_complex_hash="b" * 64,
        phase_symbols=[SymbolDecl(name="x")],
        jet_order=1,
        ambient_dim=1,
        intrinsic_dim_est=1.0,
        invariant_count_gap=1,
        noise_scale_plateau=(0.01, 0.1),
        structure_constants={
            "T1,T2->T3": ExactRational(p=1, q=1),
            "T2,T3->T1": ExactRational(p=1, q=1),
            "T3,T1->T2": ExactRational(p=1, q=1),
        },
        conserved_invariants=[
            CandidateInvariant(expr=sympy_to_ast(x**2), complexity_nodes=3, max_drift_dh_dt=0.0)
        ],
    ).model_dump(mode="json")
    assert plugin.verify_artifact(canonical_hash="b" * 64, artifact_kind="DYNAMICAL_INVARIANT", payload=bad_dyn).verdict == "UNDECIDED"

    nested = Op("add", Sym("x"), Rat(1))
    for _ in range(3):
        nested = Op("pow", nested, Rat(64))
    dos_alg = {
        **_base_algebraic_payload(),
        "invariant_basis": [{"label": "dos", "grade": 0, "degree": 1, "expr": Op("eq", nested, Rat(0)).model_dump(mode="json")}],
    }
    assert plugin.verify_artifact(canonical_hash="c" * 64, artifact_kind="ALGEBRAIC_SPEC", payload=dos_alg).verdict == "UNDECIDED"


def test_lean4_sindy_conservation_guards_and_bridge_promotion_gate() -> None:
    x, y = sp.symbols("x y")
    with pytest.raises(ValueError, match="undeclared"):
        compile_sindy_conservation_bundle({"x": Sym("typo_var")}, [sympy_to_ast(x**2)])

    with pytest.raises(ValueError, match="non-zero witness"):
        compile_sindy_conservation_bundle({"x": Rat(0), "y": Rat(0)}, [sympy_to_ast(x**2 + y**2)])

    t0 = time.perf_counter()
    with pytest.raises(ValueError, match="outside allowed Laurent PExpr range"):
        compile_sindy_conservation_bundle({"x": Sym("x")}, [Op("pow", Rat(1, 2), Rat(10**9))])
    with pytest.raises(ValueError, match="outside allowed Laurent PExpr range"):
        compile_sindy_conservation_bundle({"x": Sym("x")}, [Op("pow", Rat(1, 2), Rat(-(10**9)))])
    assert (time.perf_counter() - t0) < 0.2

    cons_plugin = Lean4ConservationPlugin()
    fake_bridge = BridgeMorphism(
        source_hash="e" * 64,
        target_hash="f" * 64,
        morphism_kind="DUALITY_INTERTWINER",
        symbol_dictionary={"k": Rat(1)},
        commuting_checks=[CommutingCheck(source_op="a", target_op="b", discrepancy_norm=0.0, exact_symbolic_match=True)],
        validity_constraints=[Op("eq", sympy_to_ast((x + y) ** 2), sympy_to_ast(x**2 + 2 * x * y + y**2))],
    ).model_dump(mode="json")
    for state in ("NUMERICAL_PASS", "SYMBOLIC_PASS"):
        assert (
            cons_plugin.verify_artifact(
                canonical_hash="1" * 64,
                artifact_kind="BRIDGE_MORPHISM",
                payload=fake_bridge,
                current_epistemic_state=state,
            ).verdict
            == "UNDECIDED"
        )

    with pytest.raises(ValueError, match="Imaginary unit"):
        compile_sindy_conservation_bundle({"x": Sym("x")}, [Op("mul", Sym("I"), Sym("x"))])


def test_lean4_resource_exhaustion_never_refutes(monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = Lean4VerifierPlugin()
    monkeypatch.setattr(plugin, "is_available", lambda: True)
    payload = _base_algebraic_payload()

    for diag_msg, rc, expected_verdict, expected_viol in [
        (
            "(deterministic) timeout at 'whnf', maximum number of heartbeats (200000) has been reached",
            1,
            "TIMEOUT",
            "LEAN4_HEARTBEAT_TIMEOUT",
        ),
        (
            "maximum recursion depth has been reached",
            1,
            "UNDECIDED",
            "LEAN4_RESOURCE_EXHAUSTED",
        ),
        (
            "out of memory",
            1,
            "UNDECIDED",
            "LEAN4_RESOURCE_EXHAUSTED",
        ),
        (
            "",
            -9,
            "UNDECIDED",
            "LEAN4_RESOURCE_EXHAUSTED",
        ),
    ]:
        fake_rep = LeanRunReport(
            ok=False,
            timed_out=False,
            returncode=rc,
            theorem_axioms={},
            forbidden_axioms_found={},
            missing_theorems=("algebraic_inv_eq_0",),
            diagnostics=[{"line": 1, "col": 1, "severity": "error", "message": diag_msg}] if diag_msg else [],
            stdout=diag_msg,
            stderr="",
            proof_log_hash="1" * 64,
        )
        monkeypatch.setattr(plugin, "run_lean_bundle", lambda _b, r=fake_rep: r)
        res = plugin.verify_artifact(
            canonical_hash="a" * 64,
            artifact_kind="ALGEBRAIC_SPEC",
            payload=payload,
        )
        assert res.verdict == expected_verdict
        assert res.granted_state is None
        assert res.counterexample_witness is not None
        assert res.counterexample_witness["violation"] == expected_viol

    # Forbidden axiom still yields FAIL even if stdout mentions heartbeats
    bad_ax_rep = LeanRunReport(
        ok=False,
        timed_out=False,
        returncode=1,
        theorem_axioms={"algebraic_inv_eq_0": frozenset({"sorryAx"})},
        forbidden_axioms_found={"algebraic_inv_eq_0": ["sorryAx"]},
        missing_theorems=(),
        diagnostics=[],
        stdout="maximum number of heartbeats",
        stderr="",
        proof_log_hash="2" * 64,
    )
    monkeypatch.setattr(plugin, "run_lean_bundle", lambda _b: bad_ax_rep)
    res_ax = plugin.verify_artifact(
        canonical_hash="a" * 64,
        artifact_kind="ALGEBRAIC_SPEC",
        payload=payload,
    )
    assert res_ax.verdict == "FAIL"
    assert res_ax.counterexample_witness is not None
    assert res_ax.counterexample_witness["violation"] == "UNTRUSTED_AXIOM_DETECTED"


def test_lean4_epistemic_scope_and_trivial_identity_guards(tmp_path: Path) -> None:
    plugin = Lean4VerifierPlugin()
    x, y = sp.symbols("x y")

    # 1. ALGEBRAIC_SPEC without chiral_anomaly_terms cannot earn FORMALLY_PROVEN
    no_terms = {k: v for k, v in _base_algebraic_payload().items() if k != "chiral_anomaly_terms"}
    res_no_terms = plugin.verify_artifact(
        canonical_hash="a" * 64, artifact_kind="ALGEBRAIC_SPEC", payload=no_terms
    )
    assert res_no_terms.verdict == "UNDECIDED"
    assert res_no_terms.counterexample_witness is not None
    assert res_no_terms.counterexample_witness["violation"] == "LEAN4_UNFORMALIZABLE"
    assert "chiral_anomaly_terms" in res_no_terms.counterexample_witness["detail"]

    # 2. ALGEBRAIC_SPEC with subgroup_cartan requires uv_dim
    sub_no_dim = {**_base_algebraic_payload(), "subgroup_cartan": "A2 + A1 + U1"}
    res_sub = plugin.verify_artifact(
        canonical_hash="a" * 64, artifact_kind="ALGEBRAIC_SPEC", payload=sub_no_dim
    )
    assert res_sub.verdict == "UNDECIDED"
    assert res_sub.counterexample_witness is not None
    assert "uv_dim" in res_sub.counterexample_witness["detail"]

    # 3. Trivial non-reflexive identities (x + 0 = x, 1 * x = x, x^1 = x) rejected
    for triv_lhs, triv_rhs in [
        (Op("add", Sym("x"), Rat(0)), Sym("x")),
        (Op("mul", Rat(1), Sym("x")), Sym("x")),
        (Op("pow", Sym("x"), Rat(1)), Sym("x")),
    ]:
        triv_payload = {
            **_base_algebraic_payload(),
            "invariant_basis": [
                {"label": "triv", "grade": 0, "degree": 1, "expr": Op("eq", triv_lhs, triv_rhs).model_dump(mode="json")}
            ],
        }
        res_triv = plugin.verify_artifact(
            canonical_hash="a" * 64, artifact_kind="ALGEBRAIC_SPEC", payload=triv_payload
        )
        assert res_triv.verdict == "UNDECIDED"
        assert res_triv.counterexample_witness is not None
        assert res_triv.counterexample_witness["violation"] == "LEAN4_UNFORMALIZABLE"

    # 4. BRIDGE_MORPHISM without formal_equation or with uncovered fabricated observables rejected
    bridge_no_eq = BridgeMorphism(
        source_hash="e" * 64,
        target_hash="f" * 64,
        morphism_kind="DUALITY_INTERTWINER",
        symbol_dictionary={"x": Sym("x"), "y": Sym("y")},
        commuting_checks=[
            CommutingCheck(source_op="a", target_op="b", discrepancy_norm=0.0, exact_symbolic_match=True)
        ],
        validity_constraints=[Op("eq", sympy_to_ast((x + y) ** 2), sympy_to_ast(x**2 + 2 * x * y + y**2))],
    ).model_dump(mode="json")
    res_bne = plugin.verify_artifact(
        canonical_hash="b" * 64, artifact_kind="BRIDGE_MORPHISM", payload=bridge_no_eq
    )
    assert res_bne.verdict == "UNDECIDED"
    assert res_bne.counterexample_witness is not None
    assert "formal_equation" in res_bne.counterexample_witness["detail"]

    bridge_uncovered = BridgeMorphism(
        source_hash="e" * 64,
        target_hash="f" * 64,
        morphism_kind="DUALITY_INTERTWINER",
        symbol_dictionary={"x": Sym("x"), "y": Sym("y"), "Fabricated_Mass": Rat(999)},
        commuting_checks=[
            CommutingCheck(
                source_op="a",
                target_op="b",
                discrepancy_norm=0.0,
                exact_symbolic_match=True,
                formal_equation=Op("eq", sympy_to_ast((x + y) ** 2), sympy_to_ast(x**2 + 2 * x * y + y**2)),
            )
        ],
    ).model_dump(mode="json")
    res_unc = plugin.verify_artifact(
        canonical_hash="c" * 64, artifact_kind="BRIDGE_MORPHISM", payload=bridge_uncovered
    )
    assert res_unc.verdict == "UNDECIDED"
    assert res_unc.counterexample_witness is not None
    assert "Fabricated_Mass" in res_unc.counterexample_witness["detail"]

    # 5. I^0 rejected (no bypass of imaginary unit check)
    with pytest.raises(ValueError, match="Imaginary unit"):
        emit_lean_expr_identity_obligation("thm_i0", Op("pow", Sym("I"), Rat(0)), Rat(1))

    # 6. Non-existent lake_project_dir returns is_available() == False
    assert not Lean4VerifierPlugin(lake_project_dir=tmp_path / "does_not_exist").is_available()

    # 7. PExpr.pow emitted instead of unary PExpr.mul chain
    pow_thm = emit_lean_expr_identity_obligation(
        "thm_pow5", Op("pow", Sym("x"), Rat(5)), Op("mul", Op("pow", Sym("x"), Rat(2)), Op("pow", Sym("x"), Rat(3)))
    )
    assert "PExpr.pow" in pow_thm


def test_lean4_soundness_theorem_emission_and_sindy_guards() -> None:
    # CSR & Lie bundles emit reflection soundness theorems rather than bare `= true`
    cplx = TorusCellComplex2D(4)
    disc_payload = DiscreteComplexSpec(
        complex_type="CELL_GAUGE_COMPLEX",
        canonical_graph_hash=cplx.canonical_graph_hash,
        max_dim=2,
        boundary_ops={1: cplx.d1_z, 2: cplx.d2_z},
    ).model_dump(mode="json")
    disc_bundle = compile_discrete_complex_obligations(disc_payload)
    assert "csrProductIsZeroChecked_sound" in disc_bundle.lean_source
    assert "matMulEntry" in disc_bundle.lean_source

    lie_payload = DynamicalInvariantSpec(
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
    lie_bundle = compile_dynamical_invariant_obligations(lie_payload)
    assert "checkLieAntisym_sound" in lie_bundle.lean_source
    assert "checkLieJacobi_sound" in lie_bundle.lean_source
    assert "jacobiSum" in lie_bundle.lean_source

    # verify_symmetries=False with non-empty symmetry_generators fails closed
    x, y = sp.symbols("x y")
    gen = SymmetryGenerator(
        name="J",
        vector_field_ast={"x": sympy_to_ast(y), "y": sympy_to_ast(-x)},
        commutator_residual_inf=0.0,
    )
    with pytest.raises(ValueError, match="verify_symmetries=False"):
        compile_sindy_conservation_bundle(
            {"x": sympy_to_ast(y), "y": sympy_to_ast(-x)},
            [sympy_to_ast(x**2 + y**2)],
            symmetry_generators=[gen],
            verify_symmetries=False,
        )

    # More invariants than phase dimensions rejected as functionally dependent
    with pytest.raises(ValueError, match="cannot be functionally independent"):
        compile_sindy_conservation_bundle(
            {"x": sympy_to_ast(y), "y": sympy_to_ast(-x)},
            [sympy_to_ast(x**2 + y**2), sympy_to_ast(2 * (x**2 + y**2)), sympy_to_ast((x**2 + y**2) ** 2)],
        )

    # Existential non-vacuity theorems + Jacobian independence emitted
    z = sp.Symbol("z")
    ind_bundle = compile_sindy_conservation_bundle(
        {"x": sympy_to_ast(y), "y": sympy_to_ast(-x), "z": Rat(0)},
        [sympy_to_ast(x**2 + y**2), sympy_to_ast(x**2 + y**2 + z**2)],
        phase_symbol_order=["x", "y", "z"],
    )
    assert "PExpr.vfExistsNonZero" in ind_bundle.lean_source
    assert "PExpr.existsNonConstant" in ind_bundle.lean_source
    assert "sindy_invariants_functionally_independent" in ind_bundle.theorem_names
    assert "LEAN4_ALGEBRAIC_Z_FUNCTIONAL_INDEPENDENCE" in ind_bundle.checked_axioms

    # Abelian structure_constants={} alongside symmetry_generators emits Lie closure & Jacobi Lean 4 blocks
    abelian_payload = DynamicalInvariantSpec(
        phase_symbols=[SymbolDecl(name="x"), SymbolDecl(name="y")],
        jet_order=1,
        ambient_dim=2,
        intrinsic_dim_est=1.0,
        invariant_count_gap=0,
        noise_scale_plateau=(0.01, 0.1),
        vector_field_ast={"x": sympy_to_ast(x), "y": sympy_to_ast(2 * y)},
        symmetry_generators=[
            SymmetryGenerator(
                name="L1",
                vector_field_ast={"x": sympy_to_ast(x), "y": sympy_to_ast(sp.Integer(0))},
                commutator_residual_inf=0.0,
            ),
            SymmetryGenerator(
                name="L2",
                vector_field_ast={"x": sympy_to_ast(sp.Integer(0)), "y": sympy_to_ast(y)},
                commutator_residual_inf=0.0,
            ),
        ],
        structure_constants={},
    ).model_dump(mode="json")
    ab_bundle = Lean4ConservationPlugin().compile_artifact_bundle("DYNAMICAL_INVARIANT", abelian_payload)
    assert "lie_antisymmetry" in ab_bundle.theorem_names
    assert "lie_jacobi_identity" in ab_bundle.theorem_names
    assert any(t.startswith("sindy_lie_closure_0_1_") for t in ab_bundle.theorem_names)

    # Unfound existential witness must map to UNDECIDED (via ValueError) instead of false FAIL
    zero_vf_payload = DynamicalInvariantSpec(
        phase_symbols=[SymbolDecl(name="x")],
        jet_order=1,
        ambient_dim=1,
        intrinsic_dim_est=1.0,
        invariant_count_gap=0,
        noise_scale_plateau=(0.01, 0.1),
        vector_field_ast={"x": sympy_to_ast(sp.Integer(0))},
        conserved_invariants=[CandidateInvariant(expr=sympy_to_ast(x), complexity_nodes=1, max_drift_dh_dt=0.0)],
    ).model_dump(mode="json")
    res_zero = Lean4ConservationPlugin().verify_artifact(
        canonical_hash="d" * 64, artifact_kind="DYNAMICAL_INVARIANT", payload=zero_vf_payload
    )
    assert res_zero.verdict == "UNDECIDED"
    assert res_zero.counterexample_witness is not None
    assert res_zero.counterexample_witness["violation"] == "LEAN4_UNFORMALIZABLE"

    # Lean resource exhaustion (maxRecDepth) with compiler-synthesized sorryAx -> UNDECIDED, not FAIL
    from intertwiner.lean4_verifier_plugin.olean_cache import classify_lean_resource_exhaustion

    assert classify_lean_resource_exhaustion(
        returncode=1,
        stdout="",
        stderr="",
        diagnostics=[{"severity": "error", "message": "maximum recursion depth has been reached"}],
        forbidden_axioms_found={"boundary_sq_zero_d1_d2": ["sorryAx"]},
    ) == ("UNDECIDED", "LEAN4_RESOURCE_EXHAUSTED", "maximum recursion depth")
    assert (
        classify_lean_resource_exhaustion(
            returncode=1,
            stdout="",
            stderr="",
            diagnostics=[{"severity": "error", "message": "maximum recursion depth has been reached"}],
            forbidden_axioms_found={"boundary_sq_zero_d1_d2": ["Lean.ofReduceBool"]},
        )
        is None
    )
