from __future__ import annotations

import asyncio
import json
import subprocess
from fractions import Fraction
from typing import Any

import pytest

import intertwiner.gap_sla_chain.step_fetch as step_fetch_mod
import intertwiner.lean4_verifier_plugin.dispatcher as lean_disp_mod
from intertwiner.blackboard_worker import GateEvaluationResult
from intertwiner.gap_sla_branching import (
    CosetEmbeddingSpec,
    GapSlaDefinitiveRejectionError,
)
from intertwiner.gap_sla_chain import (
    ChainStepSpec,
    SymmetryBreakingChainSpec,
    coroot_metric_matrix,
    matmul_q,
    matvec_q,
)
from intertwiner.lean4_sindy_conservation import Lean4ConservationPlugin
from intertwiner.lean4_verifier_plugin import (
    Lean4EnabledGateDispatcher,
    Lean4VerifierPlugin,
    enqueue_lean4_promotions,
)


def test_gap_sla_chain_linalg_and_step_fetch_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    # Exact rational linalg guards
    assert matmul_q([], []) == []
    with pytest.raises(ValueError, match="Matrix dimension mismatch"):
        matmul_q([[Fraction(1)]], [[Fraction(1)], [Fraction(2)]])
    with pytest.raises(ValueError, match="matvec_q row"):
        matvec_q([[Fraction(1), Fraction(2)]], [Fraction(1)])

    g_coroot = coroot_metric_matrix([[Fraction(2), Fraction(-1)], [Fraction(-1), Fraction(2)]])
    assert g_coroot[0][0] == Fraction(2)

    spec = SymmetryBreakingChainSpec(
        canonical_hash="f" * 64,
        uv_cartan_type="A2",
        steps=[
            ChainStepSpec(
                step_name="step1",
                parent_factor_index=0,
                target_subgroup_cartan="A1 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[2]),
            )
        ],
    )
    step = spec.steps[0]

    # Timeout
    def raise_to(*_a: Any, **_kw: Any) -> Any:
        raise subprocess.TimeoutExpired(["gap"], 1.0)

    monkeypatch.setattr(step_fetch_mod, "run_gap_sla_step", raise_to)
    failures: list[dict[str, Any]] = []
    res, cert, stop = step_fetch_mod._fetch_chain_step(
        spec, step, 1, "A", 2, [(1, 0)], None, "gap", 1.0, failures
    )
    assert res is None and cert is not None and cert.verdict == "TIMEOUT" and stop is True

    # Definitive rejection
    def raise_def(*_a: Any, **_kw: Any) -> Any:
        raise GapSlaDefinitiveRejectionError("SUBALGEBRA_NOT_FOUND_IN_SLA_DB", detail={"ok": False})

    monkeypatch.setattr(step_fetch_mod, "run_gap_sla_step", raise_def)
    failures.clear()
    res, cert, stop = step_fetch_mod._fetch_chain_step(
        spec, step, 1, "A", 2, [(1, 0)], None, "gap", 1.0, failures
    )
    assert cert is None and stop is True and failures[0]["violation"] == "SUBALGEBRA_NOT_FOUND_IN_SLA_DB"

    # ValueError -> INVALID_CHAIN_STEP_SPEC
    def raise_val(*_a: Any, **_kw: Any) -> Any:
        raise ValueError("bad rank")

    monkeypatch.setattr(step_fetch_mod, "run_gap_sla_step", raise_val)
    failures.clear()
    _, _, stop = step_fetch_mod._fetch_chain_step(
        spec, step, 1, "A", 2, [(1, 0)], None, "gap", 1.0, failures
    )
    assert stop is True and failures[0]["violation"] == "INVALID_CHAIN_STEP_SPEC"

    # RuntimeError / JSONDecodeError -> GAP_SLA_EXECUTION_OR_PARSE_ERROR
    def raise_json(*_a: Any, **_kw: Any) -> Any:
        raise json.JSONDecodeError("bad", "", 0)

    monkeypatch.setattr(step_fetch_mod, "run_gap_sla_step", raise_json)
    failures.clear()
    _, cert_err, stop = step_fetch_mod._fetch_chain_step(
        spec, step, 1, "A", 2, [(1, 0)], None, "gap", 1.0, failures
    )
    assert stop is True and cert_err is not None and cert_err.verdict == "UNDECIDED"


def test_lean4_dispatcher_inline_promotion_and_enqueue(monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = Lean4VerifierPlugin()
    dispatcher = Lean4EnabledGateDispatcher(lean_plugin=plugin, auto_promote_to_lean4=True)

    sym_pass = GateEvaluationResult(
        target_hash="a" * 64,
        verdict="PASS",
        granted_state="SYMBOLIC_PASS",
        verifier_engine="SYMPY",
        checked_axioms=["AX1"],
        proof_or_log_hash="0" * 64,
        counterexample_witness=None,
        derived_exprs={"k": "v"},
        elapsed_ms=2.0,
    )

    # Mock parent Stage-1 gate evaluation
    monkeypatch.setattr(
        lean_disp_mod.VerificationGateDispatcher,
        "evaluate",
        lambda *_a, **_kw: sym_pass,
    )
    monkeypatch.setattr(plugin, "is_available", lambda: True)

    # Inline promotion PASS merges derived_exprs & elapsed_ms
    lean_pass = GateEvaluationResult(
        target_hash="a" * 64,
        verdict="PASS",
        granted_state="FORMALLY_PROVEN",
        verifier_engine="LEAN4",
        checked_axioms=["LEAN4_KERNEL"],
        proof_or_log_hash="1" * 64,
        counterexample_witness=None,
        elapsed_ms=5.0,
    )
    monkeypatch.setattr(plugin, "verify_artifact", lambda **_kw: lean_pass)
    out_pass = dispatcher.evaluate(
        canonical_hash="a" * 64,
        artifact_kind="ALGEBRAIC_SPEC",
        payload={},
    )
    assert out_pass.granted_state == "FORMALLY_PROVEN"
    assert out_pass.derived_exprs == {"k": "v"}
    assert out_pass.elapsed_ms == 7.0

    # Inline promotion FAIL returns lean_res
    lean_fail = GateEvaluationResult(
        target_hash="a" * 64,
        verdict="FAIL",
        granted_state="REFUTED",
        verifier_engine="LEAN4",
        checked_axioms=["LEAN4_KERNEL"],
        proof_or_log_hash="2" * 64,
        counterexample_witness={"reason": "bad"},
        elapsed_ms=1.0,
    )
    monkeypatch.setattr(plugin, "verify_artifact", lambda **_kw: lean_fail)
    out_fail = dispatcher.evaluate(
        canonical_hash="a" * 64,
        artifact_kind="ALGEBRAIC_SPEC",
        payload={},
    )
    assert out_fail.verdict == "FAIL"

    # Inline promotion UNDECIDED keeps Stage-1 SYMBOLIC_PASS
    lean_undecided = GateEvaluationResult(
        target_hash="a" * 64,
        verdict="UNDECIDED",
        granted_state=None,
        verifier_engine="LEAN4",
        checked_axioms=[],
        proof_or_log_hash="3" * 64,
        counterexample_witness={"reason": "timeout"},
        elapsed_ms=1.0,
    )
    monkeypatch.setattr(plugin, "verify_artifact", lambda **_kw: lean_undecided)
    out_und = dispatcher.evaluate(
        canonical_hash="a" * 64,
        artifact_kind="ALGEBRAIC_SPEC",
        payload={},
    )
    assert out_und.granted_state == "SYMBOLIC_PASS"

    # requested_gate='LEAN4' calls verify_artifact directly
    out_direct = dispatcher.evaluate(
        canonical_hash="a" * 64,
        artifact_kind="ALGEBRAIC_SPEC",
        payload={},
        requested_gate="LEAN4",
        current_epistemic_state="SYMBOLIC_PASS",
    )
    assert out_direct.verdict == "UNDECIDED"

    # enqueue_lean4_promotions missing psycopg -> ImportError
    monkeypatch.setattr(lean_disp_mod, "psycopg", None)
    with pytest.raises(ImportError, match="Install psycopg v3"):
        asyncio.run(enqueue_lean4_promotions("postgresql://fake", limit=5))

    # enqueue_lean4_promotions mocked psycopg path with pg_notify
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
