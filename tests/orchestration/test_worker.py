from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

import intertwiner.blackboard_worker.gateway as gw_mod
import intertwiner.blackboard_worker.worker as worker_mod
from intertwiner.blackboard_worker import (
    AsyncBlackboardWorker,
    BlackboardGateway,
    GateEvaluationResult,
    VerificationGateDispatcher,
    canonical_payload_hash,
)


class _FakeTx:
    async def __aenter__(self) -> _FakeTx:
        return self

    async def __aexit__(self, *_a: Any) -> None:
        return None


class _FakeCursor:
    def __init__(self, script: list[Any], executed: list[tuple[str, Any]]) -> None:
        self._script = script
        self._executed = executed
        self.rowcount = 1

    async def __aenter__(self) -> _FakeCursor:
        return self

    async def __aexit__(self, *_a: Any) -> None:
        return None

    async def execute(self, sql: str, params: Any = None) -> None:
        self._executed.append((sql.strip(), params))

    async def fetchone(self) -> Any:
        return self._script.pop(0) if self._script else None

    async def fetchall(self) -> list[Any]:
        item = self._script.pop(0) if self._script else []
        return list(item)


class _FakeConn:
    def __init__(self, script: list[Any], executed: list[tuple[str, Any]]) -> None:
        self._script = script
        self._executed = executed

    async def __aenter__(self) -> _FakeConn:
        return self

    async def __aexit__(self, *_a: Any) -> None:
        return None

    def transaction(self) -> _FakeTx:
        return _FakeTx()

    def cursor(self, **_kw: Any) -> _FakeCursor:
        return _FakeCursor(self._script, self._executed)


def test_blackboard_gateway_validation_and_submit(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_pg = gw_mod.psycopg
    monkeypatch.setattr(gw_mod, "psycopg", None)
    with pytest.raises(ImportError, match="Install psycopg v3"):
        BlackboardGateway("postgresql://fake")
    monkeypatch.setattr(gw_mod, "psycopg", orig_pg)

    executed: list[tuple[str, Any]] = []
    script: list[Any] = [("uuid-new-1",)]

    class _FakePsycopg:
        class AsyncConnection:
            @staticmethod
            async def connect(_dsn: str) -> _FakeConn:
                return _FakeConn(script, executed)

    monkeypatch.setattr(gw_mod, "psycopg", _FakePsycopg)
    monkeypatch.setattr(gw_mod, "Jsonb", lambda x: {"jsonb": x})

    gw = BlackboardGateway("postgresql://fake")
    with pytest.raises(ValueError, match="residual_l2"):
        asyncio.run(
            gw.submit_artifact(
                artifact_kind="ALGEBRAIC_SPEC",
                payload_obj={},
                producer_module="CLIFFORD_GATR",
                model_version="v1",
                precision_mode="exact",
                ood_regime_tag="id",
                invariance_class="GAUGE_FIXED_REP",
                residual_l2=-0.5,
            )
        )

    # Malformed (non-hex) parent hashes must be rejected fail-closed before any insert.
    with pytest.raises(ValueError, match="Invalid parent_hash"):
        asyncio.run(
            gw.submit_artifact(
                artifact_kind="ALGEBRAIC_SPEC",
                payload_obj={"cartan_type": "A1"},
                producer_module="CLIFFORD_GATR",
                model_version="v1",
                precision_mode="exact",
                ood_regime_tag="id",
                invariance_class="GAUGE_FIXED_REP",
                parent_hashes=["p" * 64],
            )
        )

    c_hash = asyncio.run(
        gw.submit_artifact(
            artifact_kind="ALGEBRAIC_SPEC",
            payload_obj={"cartan_type": "A1"},
            producer_module="CLIFFORD_GATR",
            model_version="v1",
            precision_mode="exact",
            ood_regime_tag="id",
            invariance_class="GAUGE_FIXED_REP",
            parent_hashes=["a" * 64],
            residual_l2=0.0,
            precision_floor=1e-6,
        )
    )
    assert c_hash == canonical_payload_hash("ALGEBRAIC_SPEC", {"cartan_type": "A1"})
    assert [(sql.split()[0], sql.split()[2]) for sql, _ in executed] == [
        ("INSERT", "blackboard_artifacts"),
        ("INSERT", "artifact_provenance"),
    ]

    # Duplicate submission (ON CONFLICT DO NOTHING -> RETURNING None) must skip provenance & expr_ast_index
    executed.clear()
    script.append(None)
    c_dup = asyncio.run(
        gw.submit_artifact(
            artifact_kind="ALGEBRAIC_SPEC",
            payload_obj={"cartan_type": "A1"},
            producer_module="CLIFFORD_GATR",
            model_version="v1",
            precision_mode="exact",
            ood_regime_tag="id",
            invariance_class="STRICT_INVARIANT",
            parent_hashes=["a" * 64],
        )
    )
    assert c_dup == c_hash
    assert [(sql.split()[0], sql.split()[2]) for sql, _ in executed] == [
        ("INSERT", "blackboard_artifacts"),
    ]


def _install_fake_worker_psycopg(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[tuple[str, Any]], list[Any], VerificationGateDispatcher, AsyncBlackboardWorker, _FakeConn]:
    executed: list[tuple[str, Any]] = []
    script: list[Any] = []

    class _FakePsycopg:
        class AsyncConnection:
            @staticmethod
            async def connect(_dsn: str) -> _FakeConn:
                return _FakeConn(script, executed)

    monkeypatch.setattr(worker_mod, "psycopg", _FakePsycopg)
    monkeypatch.setattr(worker_mod, "dict_row", object())
    monkeypatch.setattr(worker_mod, "Jsonb", lambda x: {"jsonb": x})

    dispatcher = VerificationGateDispatcher()
    worker = AsyncBlackboardWorker("postgresql://fake", dispatcher=dispatcher, worker_id="w1")
    return executed, script, dispatcher, worker, _FakeConn(script, executed)


def test_async_worker_import_reclaim_and_claim_missing_artifact(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_pg = worker_mod.psycopg
    monkeypatch.setattr(worker_mod, "psycopg", None)
    with pytest.raises(ImportError, match="Install psycopg v3"):
        AsyncBlackboardWorker("postgresql://fake")
    monkeypatch.setattr(worker_mod, "psycopg", orig_pg)

    executed, script, _, worker, conn = _install_fake_worker_psycopg(monkeypatch)
    assert asyncio.run(worker._reclaim_stale_jobs(conn)) == 1

    script.clear()
    script.append(None)
    assert asyncio.run(worker._claim_job_and_parents(conn)) is False

    script.clear()
    script.extend([
        {"job_id": 7, "target_hash": "a" * 64, "requested_gate": "AUTO", "attempts": 1, "max_attempts": 3},
        None,
    ])
    assert asyncio.run(worker._claim_job_and_parents(conn)) is True
    assert any("UPDATE verification_jobs" in sql and "FAILED" in sql for sql, _ in executed)


def test_async_worker_load_job_parents_deduplicates_bridge_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    executed, script, _, worker, _ = _install_fake_worker_psycopg(monkeypatch)
    p_hash, ep_hash = "b" * 64, "c" * 64
    script.extend([
        [{"canonical_hash": p_hash, "artifact_kind": "ALGEBRAIC_SPEC", "epistemic_state": "SYMBOLIC_PASS", "payload": {}}],
        [
            {"canonical_hash": p_hash, "artifact_kind": "ALGEBRAIC_SPEC", "epistemic_state": "SYMBOLIC_PASS", "payload": {}},
            {"canonical_hash": ep_hash, "artifact_kind": "DYNAMICAL_INVARIANT", "epistemic_state": "SYMBOLIC_PASS", "payload": {}},
        ],
    ])
    parents = asyncio.run(
        worker._load_job_parents(
            _FakeCursor(script, executed),
            "a" * 64,
            {"artifact_kind": "BRIDGE_MORPHISM", "payload": {"source_hash": p_hash, "target_hash": ep_hash}},
        )
    )
    assert parents == [
        {"canonical_hash": p_hash, "artifact_kind": "ALGEBRAIC_SPEC", "epistemic_state": "SYMBOLIC_PASS", "payload": {}},
        {"canonical_hash": ep_hash, "artifact_kind": "DYNAMICAL_INVARIANT", "epistemic_state": "SYMBOLIC_PASS", "payload": {}},
    ]


def test_bridge_parent_lookups_and_refutation(monkeypatch: pytest.MonkeyPatch) -> None:
    executed, script, _, worker, _ = _install_fake_worker_psycopg(monkeypatch)
    digest = "a" * 64
    parent = {"canonical_hash": digest, "epistemic_state": "REFUTED"}
    script.extend([[], [parent]])
    payload = {
        "source_hash": "UV", "target_hash": digest, "morphism_kind": "DUALITY_INTERTWINER",
        "symbol_dictionary": {}, "commuting_checks": [
            {"source_op": "X", "target_op": "Y", "exact_symbolic_match": False, "discrepancy_norm": 0.0}
        ],
    }
    artifact = {"artifact_kind": "BRIDGE_MORPHISM", "payload": payload}
    parents = asyncio.run(worker._load_job_parents(_FakeCursor(script, executed), "b" * 64, artifact))
    assert [params for _, params in executed] == [("b" * 64,), ([digest],)]
    assert parents == [parent]
    gate = VerificationGateDispatcher(enable_spinor_screen=False)
    result = gate._verify_bridge_morphism("b" * 64, payload, parents=parents)
    assert result.verdict == "FAIL"
    assert result.counterexample_witness["violation"] == "REFUTED_ENDPOINT_DEPENDENCY"
    executed.clear()
    payload["target_hash"] = digest + " "
    assert asyncio.run(worker._load_job_parents(_FakeCursor(script, executed), "b" * 64, artifact)) == []
    assert [params for _, params in executed] == [("b" * 64,)]


def test_async_worker_process_one_job_pass_and_retry_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    executed, script, dispatcher, worker, conn = _install_fake_worker_psycopg(monkeypatch)
    art_row = {
        "canonical_hash": "a" * 64,
        "artifact_kind": "ALGEBRAIC_SPEC",
        "epistemic_state": "CONJECTURED",
        "invariance_class": "STRICT_INVARIANT",
        "precision_floor": None,
        "payload": {},
    }
    script.extend([{"job_id": 9, "target_hash": "a" * 64, "requested_gate": "AUTO", "attempts": 1, "max_attempts": 3}, art_row, []])
    monkeypatch.setattr(
        dispatcher,
        "evaluate",
        lambda **_kw: GateEvaluationResult(
            target_hash="a" * 64, verdict="PASS", granted_state="SYMBOLIC_PASS",
            verifier_engine="GAP", checked_axioms=["AX"], proof_or_log_hash="d" * 64,
            counterexample_witness=None, elapsed_ms=1.0,
        ),
    )
    assert asyncio.run(worker.process_one_job(conn)) is True
    assert [(sql.split()[0], sql.split()[1]) for sql, _ in executed] == [
        ("WITH", "next_job"), ("SELECT", "canonical_hash,"), ("SELECT", "a.canonical_hash,"),
        ("UPDATE", "verification_jobs"), ("INSERT", "INTO"),
    ]

    executed.clear()
    script.clear()
    script.extend([{"job_id": 10, "target_hash": "a" * 64, "requested_gate": "AUTO", "attempts": 1, "max_attempts": 3}, art_row, []])
    monkeypatch.setattr(dispatcher, "evaluate", lambda **_kw: (_ for _ in ()).throw(RuntimeError("gate boom")))
    assert asyncio.run(worker.process_one_job(conn)) is True
    # A dispatcher crash now persists an UNDECIDED VERIFIER_EXCEPTION certificate before
    # the job failure/retry mark (see the dedicated test below for witness contents).
    assert [(sql.split()[0], sql.split()[1]) for sql, _ in executed] == [
        ("WITH", "next_job"), ("SELECT", "canonical_hash,"), ("SELECT", "a.canonical_hash,"),
        ("INSERT", "INTO"),
        ("UPDATE", "verification_jobs"),
    ]
    cert_rows = [p for sql, p in executed if "INSERT INTO verification_certificates" in sql]
    assert len(cert_rows) == 1 and cert_rows[0][2] == "UNDECIDED"


@pytest.mark.parametrize(
    ("kind", "payload", "should_enqueue"),
    [
        (
            "BRIDGE_MORPHISM",
            {
                "validity_constraints": [{"op": "eq"}],
                "commuting_checks": [{"formal_equation": {"op": "eq"}}],
            },
            True,
        ),
        ("BRIDGE_MORPHISM", {"validity_constraints": [{"op": "eq"}]}, False),
        ("BRIDGE_MORPHISM", {"validity_constraints": [{"op": "le"}]}, False),
        (
            "ALGEBRAIC_SPEC",
            {
                "invariant_basis": [{"expr": {"op": "eq"}}],
                "chiral_anomaly_terms": [{"multiplicity": 1}],
            },
            True,
        ),
        ("ALGEBRAIC_SPEC", {"invariant_basis": [{"expr": {"op": "eq"}}]}, False),
        ("ALGEBRAIC_SPEC", {"invariant_basis": []}, False),
        ("DYNAMICAL_INVARIANT", {"vector_field_ast": {"x": {"op": "sym", "value": "x"}}}, True),
        ("DYNAMICAL_INVARIANT", {"structure_constants": {"J1,J2->J3": {"p": 1, "q": 1}}}, True),
        ("DISCRETE_COMPLEX", {}, True),
    ],
)
def test_unified_worker_lean4_promotion_eligibility(
    monkeypatch: pytest.MonkeyPatch, kind: str, payload: dict[str, Any], should_enqueue: bool
) -> None:
    import intertwiner.unified_blackboard_worker as ubw_mod

    monkeypatch.setattr(worker_mod, "psycopg", type("_FakePsycopg", (), {})())
    disp = ubw_mod.UnifiedGateDispatcher(auto_promote_to_lean4=True)
    monkeypatch.setattr(disp.lean_plugin, "is_available", lambda: True)
    worker = ubw_mod.UnifiedAsyncBlackboardWorker(
        "postgresql://fake", dispatcher=disp, worker_id="uw1", auto_enqueue_lean4=True
    )
    gate_pass = GateEvaluationResult(
        target_hash="a" * 64, verdict="PASS", granted_state="SYMBOLIC_PASS",
        verifier_engine="SYMPY", checked_axioms=["AX"], proof_or_log_hash="c" * 64,
        counterexample_witness=None, elapsed_ms=1.0,
    )

    class _Cur:
        rowcount = 1

        def __init__(self, out: list[str]) -> None:
            self._out = out

        async def execute(self, sql: str, _params: Any = None) -> None:
            self._out.append(sql.strip())

    executed: list[str] = []
    asyncio.run(
        worker._on_certificate_persisted(
            _Cur(executed),
            job={"requested_gate": "AUTO"},
            artifact={"canonical_hash": "a" * 64, "artifact_kind": kind, "payload": payload},
            gate_res=gate_pass,
        )
    )
    if should_enqueue:
        assert [sql.split()[0] for sql in executed] == ["INSERT", "SELECT"]
        assert executed[1] == "SELECT pg_notify('blackboard_jobs', %s);"
    else:
        assert executed == []


def test_unified_gate_rejects_nonzero_boundary_squared_and_symmetric_bracket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import intertwiner.unified_blackboard_worker as ubw_mod
    from intertwiner.equivariant_simplicial_gnn import DiscreteComplexSpec, SparseMatrixCSR

    monkeypatch.setattr(worker_mod, "psycopg", type("_FakePsycopg", (), {})())
    disp = ubw_mod.UnifiedGateDispatcher(auto_promote_to_lean4=True)

    bad_complex = DiscreteComplexSpec(
        complex_type="TANNER_QEC",
        canonical_graph_hash="g" * 64,
        max_dim=2,
        boundary_ops={
            1: SparseMatrixCSR(shape=(2, 1), field="Z", row_ptr=[0, 1, 2], col_idx=[0, 0], vals=[1, -1]),
            2: SparseMatrixCSR(shape=(1, 1), field="Z", row_ptr=[0, 1], col_idx=[0], vals=[1]),
        },
    ).model_dump(mode="json")
    res_cx = disp.evaluate(canonical_hash="e" * 64, artifact_kind="DISCRETE_COMPLEX", payload=bad_complex, parents=())
    assert res_cx.verdict == "FAIL" and res_cx.granted_state is None and res_cx.counterexample_witness is not None
    assert res_cx.counterexample_witness["violation"] == "BOUNDARY_SQUARED_NONZERO"

    res_dyn = disp.evaluate(
        canonical_hash="d" * 64,
        artifact_kind="DYNAMICAL_INVARIANT",
        payload={"phase_symbols": [], "conserved_invariants": [], "structure_constants": {"X,X->X": {"p": 1, "q": 1}}},
        parents=(),
    )
    assert res_dyn.verdict == "FAIL" and res_dyn.granted_state is None and res_dyn.counterexample_witness is not None
    assert res_dyn.counterexample_witness["violation"] == "INVALID_DYNAMICAL_INVARIANT_SPEC"


def test_dispatcher_rejects_forged_spec_and_nan_bridge() -> None:
    from intertwiner.blackboard_worker import VerificationGateDispatcher

    disp = VerificationGateDispatcher()
    alg_res = disp.evaluate(
        canonical_hash="a" * 64,
        artifact_kind="ALGEBRAIC_SPEC",
        payload={"algebra_name": "forged_spec", "symbolic_pass": True, "is_verified": True},
    )
    assert alg_res.verdict == "FAIL"
    assert alg_res.granted_state is None
    assert alg_res.counterexample_witness is not None
    assert alg_res.counterexample_witness["violation"] == "MISSING_ANOMALY_CUBIC_GAUGE"

    bridge_res = disp.evaluate(
        canonical_hash="b" * 64,
        artifact_kind="BRIDGE_MORPHISM",
        payload={
            "source_hash": "1" * 64,
            "target_hash": "2" * 64,
            "morphism_kind": "DUALITY_INTERTWINER",
            "symbol_dictionary": {"x": {"op": "sym", "value": "x", "args": []}},
            "commuting_checks": [
                {"source_op": "T1", "target_op": "B1", "discrepancy_norm": float("nan"), "exact_symbolic_match": True},
            ],
        },
    )
    assert bridge_res.verdict == "FAIL" and bridge_res.granted_state != "SYMBOLIC_PASS"
    assert bridge_res.counterexample_witness is not None
    assert bridge_res.counterexample_witness["violation"] == "COMMUTING_DIAGRAM_DISCREPANCY"


def test_dispatcher_rejects_trivial_zero_vf_and_fake_symmetry() -> None:
    import sympy as sp

    from intertwiner.blackboard_ast import Op, Rat, Sym, sympy_to_ast
    from intertwiner.blackboard_worker import VerificationGateDispatcher
    from intertwiner.jet_sindy_poincare import (
        CandidateInvariant,
        DynamicalInvariantSpec,
        SymbolDecl,
        SymmetryGenerator,
    )

    disp = VerificationGateDispatcher()
    x, y = sp.symbols("x y")
    zero_vf = DynamicalInvariantSpec(
        phase_symbols=[SymbolDecl(name="x"), SymbolDecl(name="y")],
        jet_order=1, ambient_dim=2, intrinsic_dim_est=1.0, invariant_count_gap=1,
        noise_scale_plateau=(0.01, 0.1), vector_field_ast={"x": Rat(0), "y": Rat(0)},
        conserved_invariants=[CandidateInvariant(expr=sympy_to_ast(x**2 + y**2), complexity_nodes=5, max_drift_dh_dt=0.0)],
    ).model_dump(mode="json")
    r_zero = disp.evaluate(canonical_hash="a" * 64, artifact_kind="DYNAMICAL_INVARIANT", payload=zero_vf)
    assert r_zero.verdict == "FAIL" and r_zero.counterexample_witness is not None
    assert r_zero.counterexample_witness["violation"] == "TRIVIAL_ZERO_VECTOR_FIELD"

    bad_sym = DynamicalInvariantSpec(
        phase_symbols=[SymbolDecl(name="x"), SymbolDecl(name="y")],
        jet_order=1, ambient_dim=2, intrinsic_dim_est=1.0, invariant_count_gap=1,
        noise_scale_plateau=(0.01, 0.1),
        vector_field_ast={"x": Sym("y"), "y": Op("mul", Rat(-1), Sym("x"))},
        conserved_invariants=[CandidateInvariant(expr=sympy_to_ast(x**2 + y**2), complexity_nodes=5, max_drift_dh_dt=0.0)],
        symmetry_generators=[
            SymmetryGenerator(name="L_fake", vector_field_ast={"x": Sym("x"), "y": Rat(0)}, commutator_residual_inf=0.0)
        ],
    ).model_dump(mode="json")
    r_sym = disp.evaluate(canonical_hash="b" * 64, artifact_kind="DYNAMICAL_INVARIANT", payload=bad_sym)
    assert r_sym.verdict == "FAIL" and r_sym.counterexample_witness is not None
    assert r_sym.counterexample_witness["violation"] == "SYMMETRY_COMMUTATOR_EXCEEDED"


def test_dynamical_gate_caps_producer_precision_floor() -> None:
    import sympy as sp

    from intertwiner.blackboard_ast import Op, Rat, Sym, sympy_to_ast
    from intertwiner.blackboard_worker import VerificationGateDispatcher
    from intertwiner.jet_sindy_poincare import CandidateInvariant, DynamicalInvariantSpec, SymbolDecl

    disp = VerificationGateDispatcher()  # default drift_tol = 1e-6
    x, y = sp.symbols("x y")
    drift_spec = DynamicalInvariantSpec(
        phase_symbols=[SymbolDecl(name="x"), SymbolDecl(name="y")],
        jet_order=1, ambient_dim=2, intrinsic_dim_est=1.0, invariant_count_gap=1,
        noise_scale_plateau=(0.01, 0.1),
        vector_field_ast={"x": Sym("y"), "y": Op("mul", Rat(-1), Sym("x"))},
        conserved_invariants=[
            CandidateInvariant(expr=sympy_to_ast(x**2 + y**2), complexity_nodes=5, max_drift_dh_dt=1e-4)
        ],
    ).model_dump(mode="json")

    # A producer-declared precision_floor of 1e300 must NOT loosen the worker's 1e-6 gate:
    # the declared drift 1e-4 exceeds drift_tol and must still fail (INVARIANT_DRIFT_EXCEEDED).
    r_capped = disp.evaluate(
        canonical_hash="c" * 64,
        artifact_kind="DYNAMICAL_INVARIANT",
        payload=drift_spec,
        precision_floor=1e300,
    )
    assert r_capped.verdict == "FAIL" and r_capped.counterexample_witness is not None
    assert r_capped.counterexample_witness["violation"] == "INVARIANT_DRIFT_EXCEEDED"

    # No declared floor behaves identically (fail closed at the worker tolerance).
    r_none = disp.evaluate(
        canonical_hash="d" * 64, artifact_kind="DYNAMICAL_INVARIANT", payload=drift_spec
    )
    assert r_none.verdict == "FAIL" and r_none.counterexample_witness is not None
    assert r_none.counterexample_witness["violation"] == "INVARIANT_DRIFT_EXCEEDED"


def test_dynamical_gate_internal_verifier_error_is_undecided_not_refuted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sympy as sp

    from intertwiner.blackboard_ast import Op, Rat, Sym, sympy_to_ast
    from intertwiner.blackboard_worker import VerificationGateDispatcher
    from intertwiner.blackboard_worker import dynamical_gates as dg_mod
    from intertwiner.jet_sindy_poincare import CandidateInvariant, DynamicalInvariantSpec, SymbolDecl

    def _boom(_node: Any) -> Any:
        try:
            raise KeyError("inner")
        except KeyError as ke:
            raise RuntimeError("sympy conversion exploded") from ke

    monkeypatch.setattr(dg_mod, "ast_to_sympy", _boom)

    disp = VerificationGateDispatcher(gap_binary="nonexistent_gap_bin_xyz")
    x, y = sp.symbols("x y")
    payload = DynamicalInvariantSpec(
        phase_symbols=[SymbolDecl(name="x"), SymbolDecl(name="y")],
        jet_order=1, ambient_dim=2, intrinsic_dim_est=1.0, invariant_count_gap=1,
        noise_scale_plateau=(0.01, 0.1),
        vector_field_ast={"x": Sym("y"), "y": Op("mul", Rat(-1), Sym("x"))},
        conserved_invariants=[
            CandidateInvariant(expr=sympy_to_ast(x**2 + y**2), complexity_nodes=5, max_drift_dh_dt=0.0)
        ],
    ).model_dump(mode="json")
    r = disp.evaluate(canonical_hash="5" * 64, artifact_kind="DYNAMICAL_INVARIANT", payload=payload)
    # An internal verifier crash must NOT refute the artifact: UNDECIDED, never FAIL.
    assert r.verdict == "UNDECIDED" and r.granted_state is None
    assert r.counterexample_witness is not None
    assert r.counterexample_witness["violation"] == "LIE_DERIVATIVE_VERIFICATION_ERROR"
    assert r.counterexample_witness["error_type"] == "RuntimeError"
    assert r.counterexample_witness["cause_chain"] == [
        "RuntimeError: sympy conversion exploded",
        "KeyError: 'inner'",
    ]


def test_worker_dispatcher_exception_writes_undecided_certificate_with_cause_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executed, script, dispatcher, worker, conn = _install_fake_worker_psycopg(monkeypatch)

    def _boom(*_a: Any, **_kw: Any) -> Any:
        try:
            raise ValueError("root cause")
        except ValueError as ve:
            raise RuntimeError("dispatcher exploded") from ve

    monkeypatch.setattr(dispatcher, "evaluate", _boom)

    job = {"job_id": 5, "target_hash": "a" * 64, "requested_gate": "AUTO", "attempts": 1, "max_attempts": 3}
    artifact = {
        "canonical_hash": "a" * 64,
        "artifact_kind": "DYNAMICAL_INVARIANT",
        "payload": {},
        "precision_floor": None,
        "epistemic_state": "CONJECTURED",
        "invariance_class": "STRICT_INVARIANT",
    }
    script.extend([job, artifact, []])
    assert asyncio.run(worker.process_one_job(conn)) is True

    # A dispatcher crash must leave an UNDECIDED VERIFIER_EXCEPTION certificate row
    # (artifact epistemic_state untouched), with the full cause chain in the witness.
    cert_inserts = [p for sql, p in executed if "INSERT INTO verification_certificates" in sql]
    assert len(cert_inserts) == 1
    cert = cert_inserts[0]
    assert cert[1] == "SYMPY" and cert[2] == "UNDECIDED" and cert[3] is None
    witness = cert[6]["jsonb"]
    assert witness["violation"] == "VERIFIER_EXCEPTION"
    assert witness["error_type"] == "RuntimeError"
    assert witness["error"] == "dispatcher exploded"
    assert witness["cause_chain"] == ["RuntimeError: dispatcher exploded", "ValueError: root cause"]

    # The job failure mark keeps the cause chain in error_text (not a bare str(exc)).
    job_updates = [p for sql, p in executed if sql.startswith("UPDATE verification_jobs")]
    assert len(job_updates) == 1
    assert job_updates[0][0] == "PENDING"  # retryable: attempts < max_attempts
    assert job_updates[0][3] == "RuntimeError: dispatcher exploded <- ValueError: root cause"


def test_dispatcher_undecided_without_gap_and_fails_missing_anomaly_fields() -> None:
    from intertwiner.blackboard_ast import ExactRational
    from intertwiner.blackboard_worker import VerificationGateDispatcher
    from intertwiner.jet_sindy_poincare import DynamicalInvariantSpec, SymbolDecl

    disp_nogap = VerificationGateDispatcher(gap_binary="nonexistent_gap_bin_xyz")
    su2_dyn = DynamicalInvariantSpec(
        phase_symbols=[SymbolDecl(name="x")],
        jet_order=1, ambient_dim=1, intrinsic_dim_est=1.0, invariant_count_gap=0,
        noise_scale_plateau=(0.01, 0.1),
        structure_constants={
            "T1,T2->T3": ExactRational(p=1), "T2,T3->T1": ExactRational(p=1), "T3,T1->T2": ExactRational(p=1),
        },
    ).model_dump(mode="json")
    r_ng = disp_nogap.evaluate(
        canonical_hash="c" * 64,
        artifact_kind="DYNAMICAL_INVARIANT",
        payload=su2_dyn,
        parents=[{"canonical_hash": "d" * 64, "artifact_kind": "ALGEBRAIC_SPEC", "payload": {"cartan_type": "D5"}}],
    )
    assert r_ng.verdict == "UNDECIDED"

    r_coset = VerificationGateDispatcher().evaluate(
        canonical_hash="2" * 64,
        artifact_kind="ALGEBRAIC_SPEC",
        payload={"cartan_type": "A4", "subgroup_cartan": "A2 + A1 + U1", "embedding": {"mode": "regular_levi", "omit_bourbaki_roots": [3]}},
    )
    assert r_coset.verdict == "FAIL" and r_coset.counterexample_witness is not None
    assert r_coset.counterexample_witness["violation"] == "MISSING_DECLARED_ANOMALY_FIELDS"


def test_dispatcher_verifies_abelian_empty_dict_structure_constants() -> None:
    import sympy as sp

    from intertwiner.blackboard_ast import sympy_to_ast
    from intertwiner.blackboard_worker import VerificationGateDispatcher
    from intertwiner.jet_sindy_poincare import DynamicalInvariantSpec, SymbolDecl, SymmetryGenerator

    x, y = sp.symbols("x y")
    disp = VerificationGateDispatcher(gap_binary="nonexistent_gap_bin_xyz")

    # Genuine 2D abelian symmetry algebra: L1 = x d/dx, L2 = y d/dy commute ([L1, L2] = 0)
    abelian_ok = DynamicalInvariantSpec(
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
    r_ok = disp.evaluate(canonical_hash="3" * 64, artifact_kind="DYNAMICAL_INVARIANT", payload=abelian_ok)
    assert r_ok.verdict == "PASS" and r_ok.granted_state == "SYMBOLIC_PASS"
    assert "LIE_ANTISYMMETRY" in r_ok.checked_axioms and "JACOBI_IDENTITY" in r_ok.checked_axioms

    # Non-commuting generators falsely declaring abelian structure_constants={} must FAIL closure
    # F = (0, y) commutes with both L1 = x d/dx and L2 = x^2 d/dx, while [L1, L2] = x^2 d/dx != 0
    abelian_false = DynamicalInvariantSpec(
        phase_symbols=[SymbolDecl(name="x"), SymbolDecl(name="y")],
        jet_order=1,
        ambient_dim=2,
        intrinsic_dim_est=1.0,
        invariant_count_gap=0,
        noise_scale_plateau=(0.01, 0.1),
        vector_field_ast={"x": sympy_to_ast(sp.Integer(0)), "y": sympy_to_ast(y)},
        symmetry_generators=[
            SymmetryGenerator(
                name="L1",
                vector_field_ast={"x": sympy_to_ast(x), "y": sympy_to_ast(sp.Integer(0))},
                commutator_residual_inf=0.0,
            ),
            SymmetryGenerator(
                name="L2",
                vector_field_ast={"x": sympy_to_ast(x**2), "y": sympy_to_ast(sp.Integer(0))},
                commutator_residual_inf=0.0,
            ),
        ],
        structure_constants={},
    ).model_dump(mode="json")
    r_bad = disp.evaluate(canonical_hash="4" * 64, artifact_kind="DYNAMICAL_INVARIANT", payload=abelian_false)
    assert r_bad.verdict == "FAIL" and r_bad.counterexample_witness is not None
    assert r_bad.counterexample_witness["violation"] == "LIE_CLOSURE_EXCEEDED"


def test_worker_id_strict_jsonb_and_p0002_terminal_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    from intertwiner._shared import default_worker_id, sanitize_json, strict_jsonb

    w1 = default_worker_id("gate-worker")
    w2 = default_worker_id("gate-worker")
    assert w1 != w2 and w1.startswith("gate-worker-")

    with pytest.raises(ValueError, match="Out of range float values"):
        strict_jsonb({"bad": float("nan")}, jsonb_cls=lambda x: x)
    assert strict_jsonb(sanitize_json({"bad": float("nan")}), jsonb_cls=lambda x: x) == {"bad": None}

    executed, _script, _disp, worker, conn = _install_fake_worker_psycopg(monkeypatch)
    gate_nan_witness = GateEvaluationResult(
        target_hash="a" * 64,
        verifier_engine="SYMPY",
        verdict="FAIL",
        granted_state=None,
        checked_axioms=["AX"],
        proof_or_log_hash="b" * 64,
        counterexample_witness={"violation": "ERR", "val": float("inf")},
        elapsed_ms=1,
    )
    asyncio.run(
        worker._persist_certificate_tx(
            conn,
            job={"job_id": 1, "requested_gate": "AUTO", "attempts": 1, "max_attempts": 3},
            artifact={"artifact_kind": "BRIDGE_MORPHISM", "invariance_class": "STRICT_INVARIANT"},
            gate_res=gate_nan_witness,
            violation_code="ERR",
        )
    )
    cert_inserts = [p for sql, p in executed if "INSERT INTO verification_certificates" in sql]
    assert len(cert_inserts) == 1
    # Non-finite witness values are stringified (sign-preserving tag), not collapsed to null.
    assert cert_inserts[0][6] == {"jsonb": {"violation": "ERR", "val": "nonfinite:inf"}}


def test_bridge_validity_dynamical_closure_and_coset_invariants() -> None:
    import sympy as sp

    from intertwiner.blackboard_ast import ExactRational, Op, Rat, Sym, sympy_to_ast
    from intertwiner.clifford_bridge_proposer import BridgeMorphism, CommutingCheck
    from intertwiner.jet_sindy_poincare import (
        CandidateInvariant,
        DynamicalInvariantSpec,
        SymbolDecl,
        SymmetryGenerator,
    )

    disp = VerificationGateDispatcher(gap_binary="nonexistent_gap_bin_xyz")

    # 1. BRIDGE_MORPHISM evaluates validity_constraints and fails closed on false eq/le
    bad_eq_bridge = BridgeMorphism(
        source_hash="a" * 64,
        target_hash="b" * 64,
        morphism_kind="DUALITY_INTERTWINER",
        symbol_dictionary={"x": Sym("x")},
        commuting_checks=[
            CommutingCheck(source_op="id", target_op="id", discrepancy_norm=0.0, exact_symbolic_match=True)
        ],
        validity_constraints=[Op("eq", Rat(1), Rat(0))],
    ).model_dump(mode="json")
    r_bad_eq = disp.evaluate(canonical_hash="5" * 64, artifact_kind="BRIDGE_MORPHISM", payload=bad_eq_bridge)
    assert r_bad_eq.verdict == "FAIL" and r_bad_eq.counterexample_witness is not None
    assert r_bad_eq.counterexample_witness["violation"] == "VALIDITY_CONSTRAINT_VIOLATED"

    bad_le_bridge = BridgeMorphism(
        source_hash="a" * 64,
        target_hash="b" * 64,
        morphism_kind="DUALITY_INTERTWINER",
        symbol_dictionary={"x": Sym("x")},
        commuting_checks=[
            CommutingCheck(source_op="id", target_op="id", discrepancy_norm=0.0, exact_symbolic_match=True)
        ],
        validity_constraints=[Op("le", Rat(100), Rat(0))],
    ).model_dump(mode="json")
    r_bad_le = disp.evaluate(canonical_hash="6" * 64, artifact_kind="BRIDGE_MORPHISM", payload=bad_le_bridge)
    assert r_bad_le.verdict == "FAIL" and r_bad_le.counterexample_witness is not None
    assert r_bad_le.counterexample_witness["violation"] == "VALIDITY_CONSTRAINT_VIOLATED"

    # 2. Pure algebraic identity bridge with gate-proven eq(...) formal_equation earns SYMBOLIC_PASS
    #    (unblocking Stage-2 Lean 4)
    good_alg_bridge = BridgeMorphism(
        source_hash="a" * 64,
        target_hash="b" * 64,
        morphism_kind="DUALITY_INTERTWINER",
        symbol_dictionary={"x": Sym("x"), "y": Sym("y")},
        commuting_checks=[
            CommutingCheck(
                source_op="comm",
                target_op="comm",
                discrepancy_norm=0.0,
                exact_symbolic_match=True,
                formal_equation=Op("eq", Op("add", Sym("x"), Sym("y")), Op("add", Sym("y"), Sym("x"))),
            )
        ],
        validity_constraints=[Op("eq", Op("add", Sym("x"), Sym("y")), Op("add", Sym("y"), Sym("x")))],
    ).model_dump(mode="json")
    r_good_alg = disp.evaluate(canonical_hash="7" * 64, artifact_kind="BRIDGE_MORPHISM", payload=good_alg_bridge)
    assert r_good_alg.verdict == "PASS" and r_good_alg.granted_state == "SYMBOLIC_PASS"

    # 2b. Same bridge but the exact check carries NO formal_equation: the self-declared
    #     exact_symbolic_match must NOT earn SYMBOLIC_PASS — degrade to NUMERICAL_PASS only.
    declared_only_bridge = BridgeMorphism(
        source_hash="a" * 64,
        target_hash="b" * 64,
        morphism_kind="DUALITY_INTERTWINER",
        symbol_dictionary={"x": Sym("x"), "y": Sym("y")},
        commuting_checks=[
            CommutingCheck(source_op="comm", target_op="comm", discrepancy_norm=0.0, exact_symbolic_match=True)
        ],
        validity_constraints=[Op("eq", Op("add", Sym("x"), Sym("y")), Op("add", Sym("y"), Sym("x")))],
    ).model_dump(mode="json")
    r_declared = disp.evaluate(
        canonical_hash="8" * 64, artifact_kind="BRIDGE_MORPHISM", payload=declared_only_bridge
    )
    assert r_declared.verdict == "PASS" and r_declared.granted_state == "NUMERICAL_PASS"
    assert r_declared.granted_state != "SYMBOLIC_PASS"

    # 3. DYNAMICAL_INVARIANT rejects functionally redundant conserved_invariants [H, 2*H, H^2]
    q, p = sp.symbols("q p")
    H = q**2 + p**2
    redundant_spec = DynamicalInvariantSpec(
        phase_symbols=[SymbolDecl(name="q"), SymbolDecl(name="p")],
        jet_order=1,
        ambient_dim=2,
        intrinsic_dim_est=1.0,
        invariant_count_gap=1,
        noise_scale_plateau=(0.01, 0.1),
        vector_field_ast={"q": sympy_to_ast(p), "p": sympy_to_ast(-q)},
        conserved_invariants=[
            CandidateInvariant(expr=sympy_to_ast(H), complexity_nodes=5, max_drift_dh_dt=0.0),
            CandidateInvariant(expr=sympy_to_ast(2 * H), complexity_nodes=6, max_drift_dh_dt=0.0),
            CandidateInvariant(expr=sympy_to_ast(H**2), complexity_nodes=7, max_drift_dh_dt=0.0),
        ],
    ).model_dump(mode="json")
    r_red = disp.evaluate(canonical_hash="8" * 64, artifact_kind="DYNAMICAL_INVARIANT", payload=redundant_spec)
    assert r_red.verdict == "FAIL" and r_red.counterexample_witness is not None
    assert r_red.counterexample_witness["violation"] == "REDUNDANT_CONSERVED_INVARIANTS"

    # 4. DYNAMICAL_INVARIANT fails closed when structure_constants generator count mismatches symmetry_generators
    x, y = sp.symbols("x y")
    mismatch_sc = DynamicalInvariantSpec(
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
        ],
        structure_constants={
            "L1,L2->L3": ExactRational(p=0, q=1),
            "L2,L1->L3": ExactRational(p=0, q=1),
        },
    ).model_dump(mode="json")
    r_mm = disp.evaluate(canonical_hash="9" * 64, artifact_kind="DYNAMICAL_INVARIANT", payload=mismatch_sc)
    assert r_mm.verdict == "FAIL" and r_mm.counterexample_witness is not None
    assert r_mm.counterexample_witness["violation"] == "INVALID_STRUCTURE_CONSTANTS"
    assert "undeclared generators" in r_mm.counterexample_witness["error"]

    # Direct subgate guard also fails closed with LIE_CLOSURE_GENERATOR_MISMATCH on count/name drift
    parsed_mm = DynamicalInvariantSpec.model_validate(
        {**mismatch_sc, "structure_constants": {}}
    )
    r_sub_mm = disp._verify_vector_field_invariants_subgate(
        "9" * 64, parsed_mm, 1e-6, ["INVARIANT_AST_CANONICAL"], True, "SYMPY", "h", ["L1", "L2"], {}
    )
    assert r_sub_mm is not None and r_sub_mm.verdict == "FAIL"
    assert r_sub_mm.counterexample_witness is not None
    assert r_sub_mm.counterexample_witness["violation"] == "LIE_CLOSURE_GENERATOR_MISMATCH"

    # 5. Coset ALGEBRAIC_SPEC validates declared anomaly values & invariant_basis ASTs before GAP
    bad_coset = {
        "cartan_type": "D5",
        "subgroup_cartan": "A4+U1",
        "embedding": {"mode": "regular_levi", "omit_bourbaki_roots": [5]},
        "anomaly_cubic_gauge": {"p": 1, "q": 1},
        "anomaly_mixed_grav": {"p": 0, "q": 1},
        "witten_su2_parity": 0,
        "invariant_basis": [{"label": "bad", "expr": {"op": "bogus_op"}}],
    }
    r_coset = disp.evaluate(canonical_hash="c" * 64, artifact_kind="ALGEBRAIC_SPEC", payload=bad_coset)
    assert r_coset.verdict == "FAIL" and r_coset.counterexample_witness is not None
    assert r_coset.counterexample_witness["violation"] == "NONZERO_ANOMALY_CUBIC_GAUGE"


def test_worker_sql_lock_fencing_and_sandboxed_lake_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextlib

    from intertwiner._shared import SubprocessExecutionResult
    from intertwiner.blackboard_worker import worker_sql
    from intertwiner.blackboard_worker.worker import AsyncBlackboardWorker
    from intertwiner.lean4_verifier_plugin import dispatcher as lean_disp

    # 1. Every post-claim UPDATE verification_jobs enforces worker_id + RUNNING fencing
    fenced_sqls = (
        worker_sql.SQL_MARK_JOB_FAILED_OR_RETRY,
        worker_sql.SQL_FAIL_MISSING_ARTIFACT_JOB,
        worker_sql.SQL_CLOSE_TERMINAL_ARTIFACT_JOB,
        worker_sql.SQL_CLOSE_JOB_BEFORE_CERT,
        worker_sql.SQL_CLOSE_TERMINAL_CONFLICT_JOB,
    )
    for sql in fenced_sqls:
        norm = " ".join(sql.split())
        assert "AND worker_id = %s" in norm
        assert "AND status = 'RUNNING'" in norm

    # Stale-lock reclamation clears worker_id & locked_at when returning to PENDING
    reclaim_norm = " ".join(worker_sql.SQL_RECLAIM_STALE_JOBS.split())
    assert "worker_id = CASE WHEN attempts < max_attempts THEN NULL ELSE worker_id END" in reclaim_norm
    assert "locked_at = CASE WHEN attempts < max_attempts THEN NULL ELSE locked_at END" in reclaim_norm

    # 2. _claim_job_and_parents passes (job_id, worker_id) on missing/terminal artifact paths
    executed: list[tuple[str, tuple[Any, ...]]] = []

    class _FakeCursor:
        def __init__(self, rows: list[dict[str, Any] | None]) -> None:
            self._rows = list(rows)

        async def __aenter__(self) -> _FakeCursor:
            return self

        async def __aexit__(self, *_exc: Any) -> None:
            return None

        async def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
            executed.append((sql, params))

        async def fetchone(self) -> dict[str, Any] | None:
            return self._rows.pop(0) if self._rows else None

    class _FakeConn:
        def __init__(self, rows: list[dict[str, Any] | None]) -> None:
            self._rows = rows

        @contextlib.asynccontextmanager
        async def transaction(self) -> Any:
            yield

        def cursor(self, **_kw: Any) -> _FakeCursor:
            return _FakeCursor(self._rows)

    # Stub the optional driver global so the constructor's fail-closed psycopg check
    # passes on hosts without psycopg installed (all connections here are faked).
    monkeypatch.setattr(worker_mod, "psycopg", object())
    worker = AsyncBlackboardWorker("postgresql://dummy/db", worker_id="w-fence-1")
    job_row = {
        "job_id": 77,
        "target_hash": "a" * 64,
        "requested_gate": "AUTO",
        "attempts": 1,
        "max_attempts": 3,
    }
    assert asyncio.run(worker._claim_job_and_parents(_FakeConn([job_row, None]))) is True
    assert executed[-1] == (worker_sql.SQL_FAIL_MISSING_ARTIFACT_JOB, (77, "w-fence-1"))

    term_art = {
        "canonical_hash": "a" * 64,
        "artifact_kind": "DISCRETE_COMPLEX",
        "epistemic_state": "FORMALLY_PROVEN",
        "invariance_class": "STRICT_INVARIANT",
        "precision_floor": None,
        "payload": {},
    }
    assert asyncio.run(worker._claim_job_and_parents(_FakeConn([job_row, term_art]))) is True
    assert executed[-1] == (worker_sql.SQL_CLOSE_TERMINAL_ARTIFACT_JOB, (77, "w-fence-1"))

    # 3. export_formally_proven_to_lake uses run_sandboxed_subprocess and atomic writes
    from intertwiner.equivariant_simplicial_gnn import DiscreteComplexSpec, TorusCellComplex2D

    cplx = TorusCellComplex2D(2)
    sample_hash = "a" * 64
    sample_payload = DiscreteComplexSpec(
        complex_type="CELL_GAUGE_COMPLEX",
        canonical_graph_hash=cplx.canonical_graph_hash,
        max_dim=2,
        boundary_ops={1: cplx.d1_z, 2: cplx.d2_z},
    ).model_dump(mode="json")
    expected_thm = f"IntertwinerProof_{sample_hash[:16]}.boundary_sq_zero_d1_d2"

    class _ExportCur:
        async def __aenter__(self) -> _ExportCur:
            return self

        async def __aexit__(self, *_exc: Any) -> None:
            return None

        async def execute(self, _sql: str, _params: tuple[Any, ...] = ()) -> None:
            return None

        async def fetchall(self) -> list[Any]:
            return [
                (sample_hash, "DISCRETE_COMPLEX", "equivariant_gnn", "torus_L2", sample_payload)
            ]

    class _ExportConn:
        async def __aenter__(self) -> _ExportConn:
            return self

        async def __aexit__(self, *_exc: Any) -> None:
            return None

        def cursor(self) -> _ExportCur:
            return _ExportCur()

    async def _fake_open(_pg: Any, _dsn: str) -> _ExportConn:
        return _ExportConn()

    import intertwiner.lean4_verifier_plugin.lake_verify as lake_verify_mod

    sandbox_calls: list[list[str]] = []

    def _fake_sandbox(cmd: list[str], **_kw: Any) -> SubprocessExecutionResult:
        sandbox_calls.append(list(cmd))
        if len(cmd) >= 3 and cmd[1] == "exe" and cmd[2] == "publication_audit":
            return SubprocessExecutionResult(
                returncode=0,
                stdout=(
                    '{"ok": true, "root": "IntertwinerProofs", "strict_guards": true, '
                    '"checked_declarations": 10, "checked_theorems": 5, '
                    '"axioms_used": ["propext"], "forbidden_axioms": {}, "junk_value_findings": []}\n'
                ),
                stderr="",
                timed_out=False,
            )
        if len(cmd) >= 3 and cmd[1] == "env" and cmd[2] == "lean":
            return SubprocessExecutionResult(
                returncode=0,
                stdout=f"'{expected_thm}' depends on axioms: [propext]\n",
                stderr="",
                timed_out=False,
            )
        if len(cmd) >= 2 and cmd[1] == "--version":
            return SubprocessExecutionResult(
                returncode=0,
                stdout="Lean (version 4.35.0, x86_64-unknown-linux-gnu)\n",
                stderr="",
                timed_out=False,
            )
        return SubprocessExecutionResult(returncode=0, stdout="", stderr="", timed_out=False)

    monkeypatch.setattr(lean_disp, "psycopg", object())
    monkeypatch.setattr(lean_disp, "open_async_pg_connection", _fake_open)
    monkeypatch.setattr(lake_verify_mod, "run_sandboxed_subprocess", _fake_sandbox)
    monkeypatch.setattr(lake_verify_mod.shutil, "which", lambda name: f"/usr/bin/{name}")

    out_dir = tmp_path / "lake_export_test"
    report = asyncio.run(
        lean_disp.export_formally_proven_to_lake(
            dsn="postgresql://dummy/db",
            out_dir=out_dir,
            toolchain="leanprover/lean4:v4.35.0",
            verify=True,
        )
    )
    assert report["lake_build_ok"] is True
    assert sandbox_calls == [
        ["/usr/bin/lean", "--version"],
        ["/usr/bin/lake", "--wfail", "build", "--no-ansi"],
        ["/usr/bin/lake", "--wfail", "build", "--no-ansi", "publication_audit"],
        ["/usr/bin/lake", "exe", "publication_audit", "--strict-guards", "IntertwinerProofs"],
        [
            "/usr/bin/lake",
            "env",
            "lean",
            "-DautoImplicit=false",
            "-DrelaxedAutoImplicit=false",
            "-Dlinter.unusedVariables=true",
            "-DwarningAsError=true",
            str((out_dir / "AuditAxioms.lean").resolve()),
        ],
        ["/usr/bin/lake", "check", "--paranoid"],
    ]
    assert (out_dir / "lakefile.toml").is_file()
    assert (out_dir / "Audit" / "PublicationAudit.lean").is_file()
    assert (out_dir / "manifest.json").is_file()
    assert list(out_dir.rglob(".tmp_*")) == []


def test_worker_exhausted_undecided_fencing_p0002_and_non_pg_persist_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from intertwiner.blackboard_worker.models import IndexedExpr

    executed, _script, _disp, worker, conn = _install_fake_worker_psycopg(monkeypatch)

    # 1. Exhausted NOT_AT_SYMBOLIC_PASS marks job FAILED with error_text (not DONE/NULL)
    res_undecided = GateEvaluationResult(
        target_hash="a" * 64,
        verifier_engine="LEAN4",
        verdict="UNDECIDED",
        granted_state=None,
        checked_axioms=[],
        proof_or_log_hash="b" * 64,
        counterexample_witness={"violation": "NOT_AT_SYMBOLIC_PASS"},
        elapsed_ms=1,
    )
    asyncio.run(
        worker._persist_certificate_tx(
            conn,
            job={"job_id": 10, "requested_gate": "LEAN4", "attempts": 3, "max_attempts": 3},
            artifact={"artifact_kind": "DISCRETE_COMPLEX", "invariance_class": "STRICT_INVARIANT"},
            gate_res=res_undecided,
            violation_code="NOT_AT_SYMBOLIC_PASS",
        )
    )
    close_calls = [p for sql, p in executed if "SET status = %s" in sql and "error_text = %s" in sql]
    assert close_calls[-1][:3] == ("FAILED", "NOT_AT_SYMBOLIC_PASS", 10)

    # 2. Non-PG ValueError in _persist_certificate_tx (e.g. NaN in derived_expr) marks job failed/retry cleanly
    bad_expr = IndexedExpr(
        expr_hash="c" * 64,
        role="CONSERVED_INVARIANT",
        label="bad",
        is_monic=True,
        canonical_ast={"op": "rat", "value": float("nan")},
    )
    res_bad_expr = GateEvaluationResult(
        target_hash="a" * 64,
        verifier_engine="SYMPY",
        verdict="PASS",
        granted_state="SYMBOLIC_PASS",
        checked_axioms=["AX"],
        proof_or_log_hash="b" * 64,
        counterexample_witness=None,
        elapsed_ms=1,
        derived_exprs=(bad_expr,),
    )
    asyncio.run(
        worker._persist_certificate_tx(
            conn,
            job={"job_id": 11, "requested_gate": "AUTO", "attempts": 3, "max_attempts": 3},
            artifact={"artifact_kind": "DYNAMICAL_INVARIANT", "invariance_class": "STRICT_INVARIANT"},
            gate_res=res_bad_expr,
            violation_code="",
        )
    )
    fail_calls = [p for sql, p in executed if "UPDATE verification_jobs" in sql and any("DB persistence error:" in str(x) for x in p)]
    assert any(11 in p for p in fail_calls)

    # 3. Lost lock fencing (rowcount == 0) skips certificate insertion
    executed2, _script2, _disp2, worker2, conn2 = _install_fake_worker_psycopg(monkeypatch)
    orig_cursor = conn2.cursor

    class _ZeroRowCursor:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.rowcount = 0

        async def __aenter__(self) -> _ZeroRowCursor:
            await self._inner.__aenter__()
            return self

        async def __aexit__(self, *a: Any) -> Any:
            return await self._inner.__aexit__(*a)

        async def execute(self, sql: str, params: Any = None) -> None:
            await self._inner.execute(sql, params)
            self.rowcount = 0

    monkeypatch.setattr(conn2, "cursor", lambda: _ZeroRowCursor(orig_cursor()))
    asyncio.run(
        worker2._persist_certificate_tx(
            conn2,
            job={"job_id": 12, "requested_gate": "AUTO", "attempts": 1, "max_attempts": 3},
            artifact={"artifact_kind": "BRIDGE_MORPHISM", "invariance_class": "STRICT_INVARIANT"},
            gate_res=res_undecided,
            violation_code="",
        )
    )
    assert not any("INSERT INTO verification_certificates" in sql for sql, _ in executed2)

    # 4. P0002 terminal-conflict closes job via SQL_CLOSE_TERMINAL_CONFLICT_JOB
    executed3, _script3, _disp3, worker3, conn3 = _install_fake_worker_psycopg(monkeypatch)
    pg_err_cls = type("_FakePGError", (Exception,), {"sqlstate": "P0002"})
    import intertwiner.blackboard_worker.worker as worker_mod

    monkeypatch.setattr(worker_mod, "PGError", pg_err_cls)
    orig_cur3 = conn3.cursor()

    class _ConflictCursor:
        def __init__(self) -> None:
            self.rowcount = 1

        async def __aenter__(self) -> _ConflictCursor:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def execute(self, sql: str, params: Any = None) -> None:
            if "INSERT INTO verification_certificates" in sql:
                raise pg_err_cls("Terminal epistemic_state")
            await orig_cur3.execute(sql, params)

    monkeypatch.setattr(conn3, "cursor", lambda: _ConflictCursor())
    asyncio.run(
        worker3._persist_certificate_tx(
            conn3,
            job={"job_id": 13, "requested_gate": "AUTO", "attempts": 1, "max_attempts": 3},
            artifact={"artifact_kind": "BRIDGE_MORPHISM", "invariance_class": "STRICT_INVARIANT"},
            gate_res=res_undecided,
            violation_code="",
        )
    )
    assert any(
        "SET status = 'DONE', finished_at = now(), error_text = NULL" in sql and p == (13, "w1")
        for sql, p in executed3
    )


def test_bridge_chained_symbol_dict_and_dynamical_violation_codes() -> None:
    from intertwiner.blackboard_ast import Op, Rat, Sym
    from intertwiner.blackboard_worker import VerificationGateDispatcher
    from intertwiner.clifford_bridge_proposer import BridgeMorphism, CommutingCheck
    from intertwiner.jet_sindy_poincare import (
        DynamicalInvariantSpec,
        SymbolDecl,
        SymmetryGenerator,
    )

    disp = VerificationGateDispatcher()
    # Chained symbol_dictionary: a -> b, b -> 1, so a - 1 == 0
    bm = BridgeMorphism(
        source_hash="a" * 64,
        target_hash="b" * 64,
        morphism_kind="DUALITY_INTERTWINER",
        symbol_dictionary={"a": Sym("b"), "b": Rat(1)},
        commuting_checks=[
            CommutingCheck(
                source_op="s",
                target_op="t",
                exact_symbolic_match=True,
                discrepancy_norm=0.0,
                formal_equation=Op("eq", Sym("a"), Rat(1)),
            )
        ],
        validity_constraints=[Op("eq", Sym("a"), Rat(1))],
    )
    res_bm = disp.evaluate(
        canonical_hash="c" * 64,
        artifact_kind="BRIDGE_MORPHISM",
        payload=bm.model_dump(mode="json"),
        parents=[],
    )
    assert res_bm.verdict == "PASS"
    assert res_bm.granted_state == "SYMBOLIC_PASS"

    # Symmetry commutator exceeding drift limit reports SYMMETRY_COMMUTATOR_EXCEEDED
    dyn = DynamicalInvariantSpec(
        phase_symbols=[SymbolDecl(name="x"), SymbolDecl(name="y")],
        jet_order=1,
        ambient_dim=2,
        intrinsic_dim_est=1.0,
        invariant_count_gap=0,
        noise_scale_plateau=(0.01, 0.1),
        vector_field_ast={"x": Sym("y"), "y": Op("mul", Rat(-1), Sym("x"))},
        conserved_invariants=[],
        symmetry_generators=[
            SymmetryGenerator(
                name="bad_sym",
                vector_field_ast={"x": Sym("x"), "y": Op("mul", Rat(2), Sym("y"))},
                commutator_residual_inf=0.0,
            )
        ],
        ode_residual_l2=0.0,
    )
    res_dyn = disp.evaluate(
        canonical_hash="d" * 64,
        artifact_kind="DYNAMICAL_INVARIANT",
        payload=dyn.model_dump(mode="json"),
        parents=[],
    )
    assert res_dyn.verdict == "FAIL"
    assert res_dyn.counterexample_witness is not None
    assert res_dyn.counterexample_witness["violation"] == "SYMMETRY_COMMUTATOR_EXCEEDED"


@pytest.mark.asyncio
async def test_inmemory_store_submit_rejects_unknown_parent_and_skips_gauge_fixed_derived() -> None:
    from intertwiner.blackboard_ast import ExprAST
    from intertwiner.blackboard_controller.stores import InMemoryBlackboardStore

    store = InMemoryBlackboardStore()
    unknown = "0" * 64
    with pytest.raises(ValueError, match="Unknown parent_hashes"):
        await store.submit(
            artifact_kind="ALGEBRAIC_SPEC",
            payload={"cartan_type": "A1"},
            producer_module="clifford_gatr",
            model_version="v1",
            precision_mode="exact",
            ood_regime_tag="test",
            invariance_class="STRICT_INVARIANT",
            parent_hashes=(unknown,),
        )
    assert store.artifacts == {}

    class _FakeDispatcher:
        def evaluate(self, **_kw: Any) -> Any:
            from intertwiner.blackboard_worker import GateEvaluationResult

            expr = ExprAST(op="sym", value="x")
            return GateEvaluationResult(
                target_hash=_kw["canonical_hash"],
                verifier_engine="SYMPY",
                verdict="PASS",
                granted_state="SYMBOLIC_PASS",
                checked_axioms=["TEST"],
                proof_or_log_hash="1" * 64,
                counterexample_witness=None,
                elapsed_ms=0,
                derived_exprs=[
                    type(
                        "_Idx",
                        (),
                        {"expr_hash": "a" * 64, "role": "TEST", "label": "x", "canonical_ast": expr},
                    )()
                ],
            )

    store_gf = InMemoryBlackboardStore(dispatcher=_FakeDispatcher())  # type: ignore[arg-type]
    await store_gf.submit(
        artifact_kind="ALGEBRAIC_SPEC",
        payload={
            "cartan_type": "A1",
            "anomaly_cubic_gauge": {"p": 0, "q": 1},
            "anomaly_mixed_grav": {"p": 0, "q": 1},
            "witten_su2_parity": 0,
        },
        producer_module="clifford_gatr",
        model_version="v1",
        precision_mode="exact",
        ood_regime_tag="test",
        invariance_class="GAUGE_FIXED_REP",
    )
    assert store_gf.expr_index == {}


def test_bridge_gate_verifies_formal_equation_and_fails_closed() -> None:
    from intertwiner.blackboard_ast import ExactRational, ExprAST
    from intertwiner.blackboard_worker.dispatcher import VerificationGateDispatcher

    dispatcher = VerificationGateDispatcher(enable_spinor_screen=False)
    bad_bridge = {
        "source_hash": "a" * 64,
        "target_hash": "b" * 64,
        "source_label": "src",
        "target_label": "tgt",
        "morphism_kind": "DUALITY_INTERTWINER",
        "symbol_dictionary": {"a": ExprAST(op="rat", value=ExactRational(p=2, q=1)).model_dump(mode="json")},
        "commuting_checks": [
            {
                "source_op": "X",
                "target_op": "Y",
                "discrepancy_norm": 0.0,
                "exact_symbolic_match": True,
                "formal_equation": ExprAST(
                    op="eq",
                    args=(
                        ExprAST(op="sym", value="a"),
                        ExprAST(op="rat", value=ExactRational(p=3, q=1)),
                    ),
                ).model_dump(mode="json"),
            }
        ],
        "validity_constraints": [],
        "metric_axioms": [],
    }
    res = dispatcher._verify_bridge_morphism("a" * 64, bad_bridge)
    assert res.verdict == "FAIL"
    assert res.counterexample_witness is not None
    assert res.counterexample_witness["violation"] == "COMMUTING_FORMAL_EQUATION_CONTRADICTION"

    good_bridge = {
        **bad_bridge,
        "commuting_checks": [
            {
                "source_op": "X",
                "target_op": "Y",
                "discrepancy_norm": 0.0,
                "exact_symbolic_match": True,
                "formal_equation": ExprAST(
                    op="eq",
                    args=(
                        ExprAST(op="sym", value="a"),
                        ExprAST(op="rat", value=ExactRational(p=2, q=1)),
                    ),
                ).model_dump(mode="json"),
            }
        ],
    }
    res_ok = dispatcher._verify_bridge_morphism("b" * 64, good_bridge)
    assert res_ok.verdict == "PASS"


def test_bridge_gate_rejects_null_and_malformed_endpoint_hashes() -> None:
    from intertwiner.blackboard_ast import ExprAST
    from intertwiner.blackboard_worker.dispatcher import VerificationGateDispatcher

    dispatcher = VerificationGateDispatcher(enable_spinor_screen=False)

    def _bridge_payload(source_hash: object, target_hash: object) -> dict[str, Any]:
        return {
            "source_hash": source_hash,
            "target_hash": target_hash,
            "morphism_kind": "DUALITY_INTERTWINER",
            "symbol_dictionary": {},
            "commuting_checks": [
                {
                    "source_op": "X",
                    "target_op": "Y",
                    "discrepancy_norm": 0.0,
                    "exact_symbolic_match": True,
                    "formal_equation": ExprAST(
                        op="eq",
                        args=(
                            ExprAST(op="rat", value={"p": 1, "q": 1}),
                            ExprAST(op="rat", value={"p": 1, "q": 1}),
                        ),
                    ).model_dump(mode="json"),
                }
            ],
            "validity_constraints": [
                {
                    "op": "eq",
                    "args": [
                        {"op": "rat", "value": {"p": 2, "q": 1}},
                        {"op": "rat", "value": {"p": 2, "q": 1}},
                    ],
                }
            ],
            "metric_axioms": [],
        }

    # 1. 64-char non-hex endpoint (hash-shaped but malformed) must FAIL fail-closed.
    res_bad_hex = dispatcher._verify_bridge_morphism(
        "c" * 64, _bridge_payload("z" * 64, "b" * 64)
    )
    assert res_bad_hex.verdict == "FAIL"
    assert res_bad_hex.counterexample_witness is not None
    assert res_bad_hex.counterexample_witness["violation"] == "INVALID_BRIDGE_ENDPOINT_HASH"
    assert res_bad_hex.counterexample_witness["failures"][0]["field"] == "source_hash"

    # 2. JSON null endpoint must FAIL (previously passed the SQL `?` presence check).
    res_null = dispatcher._verify_bridge_morphism(
        "d" * 64, _bridge_payload(None, "b" * 64)
    )
    assert res_null.verdict == "FAIL"
    assert res_null.counterexample_witness is not None
    assert res_null.counterexample_witness["violation"] == "INVALID_BRIDGE_ENDPOINT_HASH"

    for field in ("source_hash", "target_hash"):
        for invalid in (None, "", "  ", "\t", "\u00a0", " IR", "a" * 64 + "\n", "A" * 64):
            payload = _bridge_payload("UV", "IR")
            payload[field.replace("_hash", "_label")] = "legacy"
            if invalid is None:
                del payload[field]
            else:
                payload[field] = invalid
            result = dispatcher._verify_bridge_morphism("d" * 64, payload)
            assert result.verdict == "FAIL"
            assert result.counterexample_witness["violation"] == "INVALID_BRIDGE_ENDPOINT_HASH"
            assert result.counterexample_witness["failures"][0]["field"] == field

    # 3. Valid 64-char hex endpoints still PASS; a non-64-char label endpoint is allowed
    #    (labels are references, not content hashes).
    res_ok = dispatcher._verify_bridge_morphism(
        "e" * 64, _bridge_payload("a" * 64, "ir_mz_NO_loop2_demo")
    )
    assert res_ok.verdict == "PASS"
    assert res_ok.granted_state == "SYMBOLIC_PASS"


def test_symmetry_chain_beta_derivation_audit_status(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import intertwiner.blackboard_worker.dispatcher as disp_mod
    from intertwiner.blackboard_ast import Sym
    from intertwiner.gap_sla_chain import SymmetryBreakingChainSpec

    disp = VerificationGateDispatcher(gap_binary="gap")
    disp._has_gap = True
    fake_cert = SimpleNamespace(
        verdict="PASS",
        checked_axioms=["MULTI_STAGE_ANOMALY_CANCELLATION"],
        proof_or_log_hash="b" * 64,
        counterexample_witness=None,
    )
    fake_stage = SimpleNamespace(step_name="step_ir")
    fake_analysis = SimpleNamespace(stages=[fake_stage])
    monkeypatch.setattr(disp_mod, "verify_symmetry_breaking_chain", lambda *_a, **_kw: (fake_cert, fake_analysis))

    payload = SymmetryBreakingChainSpec(
        canonical_hash="a" * 64,
        chain_name="demo",
        uv_cartan_type="D5",
        steps=[],
        chiral_spectrum=[],
    ).model_dump(mode="json")

    fake_rg = SimpleNamespace(
        coupling_names=("g1",),
        beta_hashes_2loop={"g1": "c" * 64},
        beta_asts_2loop={"g1": Sym("g1")},
    )
    monkeypatch.setattr(disp_mod, "build_rg_system_from_stage", lambda *_a, **_kw: fake_rg)
    res_derived = disp.evaluate(canonical_hash="d" * 64, artifact_kind="SYMMETRY_CHAIN", payload=payload)
    assert res_derived.verdict == "PASS"
    assert "RG_BETA_2LOOP_DERIVED" in res_derived.checked_axioms
    assert "RG_BETA_2LOOP_DERIVATION_SKIPPED" not in res_derived.checked_axioms

    def _raise_rg(*_a: Any, **_kw: Any) -> Any:
        raise ValueError("synthetic rg failure")

    monkeypatch.setattr(disp_mod, "build_rg_system_from_stage", _raise_rg)
    res_skipped = disp.evaluate(canonical_hash="d" * 64, artifact_kind="SYMMETRY_CHAIN", payload=payload)
    assert res_skipped.verdict == "PASS"
    assert "RG_BETA_2LOOP_DERIVATION_SKIPPED" in res_skipped.checked_axioms
    assert "RG_BETA_2LOOP_DERIVED" not in res_skipped.checked_axioms
