from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest
import sympy as sp

import intertwiner.lean4_verifier_plugin.dispatcher as lean_disp_mod
from intertwiner.blackboard_ast import ExactRational, Op, Rat, Sym, sympy_to_ast
from intertwiner.blackboard_worker import GateEvaluationResult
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
from intertwiner.lean4_verifier_plugin import (
    Lean4EnabledGateDispatcher,
    Lean4VerifierPlugin,
    _sanitize_lean_ident,
    compile_expr_identities_bundle,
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
    eq_ok = Op("eq", Op("add", Sym("x"), Rat(0)), Sym("x")).model_dump(mode="json")
    return {
        "clifford_signature": [3, 0, 0],
        "cartan_type": "A1",
        "subgroup_cartan": None,
        "symbols": [{"name": "x", "domain": "real"}],
        "invariant_basis": [{"label": "id", "grade": 0, "degree": 1, "expr": eq_ok}],
        "anomaly_cubic_gauge": {"p": 0, "q": 1},
        "anomaly_mixed_grav": {"p": 0, "q": 1},
        "witten_su2_parity": 0,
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
        ({"witten_su2_parity": -2}, "FAIL", "UNTRUSTED_AXIOM_DETECTED"),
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

    b_zero = compile_sindy_conservation_bundle({"x": Rat(0), "y": Rat(0)}, [sympy_to_ast(x**2 + y**2)])
    assert "sindy_vf_nonzero" in b_zero.theorem_names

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
