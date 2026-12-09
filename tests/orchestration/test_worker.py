from __future__ import annotations

import asyncio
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

    class _FakePsycopg:
        class AsyncConnection:
            @staticmethod
            async def connect(_dsn: str) -> _FakeConn:
                return _FakeConn([], executed)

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

    c_hash = asyncio.run(
        gw.submit_artifact(
            artifact_kind="ALGEBRAIC_SPEC",
            payload_obj={"cartan_type": "A1"},
            producer_module="CLIFFORD_GATR",
            model_version="v1",
            precision_mode="exact",
            ood_regime_tag="id",
            invariance_class="GAUGE_FIXED_REP",
            parent_hashes=["p" * 64],
            residual_l2=0.0,
            precision_floor=1e-6,
        )
    )
    assert c_hash == canonical_payload_hash("ALGEBRAIC_SPEC", {"cartan_type": "A1"})
    assert [(sql.split()[0], sql.split()[2]) for sql, _ in executed] == [
        ("INSERT", "blackboard_artifacts"),
        ("INSERT", "artifact_provenance"),
    ]


def test_async_blackboard_worker_transactions(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_pg = worker_mod.psycopg
    monkeypatch.setattr(worker_mod, "psycopg", None)
    with pytest.raises(ImportError, match="Install psycopg v3"):
        AsyncBlackboardWorker("postgresql://fake")
    monkeypatch.setattr(worker_mod, "psycopg", orig_pg)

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
    conn = _FakeConn(script, executed)

    # 1. Reclaim stale jobs
    reclaimed = asyncio.run(worker._reclaim_stale_jobs(conn))
    assert reclaimed == 1

    # 2. Claim returns False when no pending job
    script.clear()
    script.append(None)
    assert asyncio.run(worker._claim_job_and_parents(conn)) is False

    # 3. Claim returns True and marks job FAILED when artifact missing
    script.clear()
    script.extend([
        {"job_id": 7, "target_hash": "a" * 64, "requested_gate": "AUTO", "attempts": 1, "max_attempts": 3},
        None,
    ])
    assert asyncio.run(worker._claim_job_and_parents(conn)) is True
    assert any("UPDATE verification_jobs" in sql and "FAILED" in sql for sql, _ in executed)

    # 4. _load_job_parents deduplicates BRIDGE_MORPHISM endpoints
    executed.clear()
    script.clear()
    p_hash = "b" * 64
    ep_hash = "c" * 64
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

    # 5. process_one_job end-to-end PASS path
    executed.clear()
    script.clear()
    script.extend([
        {"job_id": 9, "target_hash": "a" * 64, "requested_gate": "AUTO", "attempts": 1, "max_attempts": 3},
        {
            "canonical_hash": "a" * 64,
            "artifact_kind": "ALGEBRAIC_SPEC",
            "epistemic_state": "CONJECTURED",
            "invariance_class": "STRICT_INVARIANT",
            "precision_floor": None,
            "payload": {},
        },
        [],  # provenance parents
    ])
    monkeypatch.setattr(
        dispatcher,
        "evaluate",
        lambda **_kw: GateEvaluationResult(
            target_hash="a" * 64,
            verdict="PASS",
            granted_state="SYMBOLIC_PASS",
            verifier_engine="GAP",
            checked_axioms=["AX"],
            proof_or_log_hash="d" * 64,
            counterexample_witness=None,
            elapsed_ms=1.0,
        ),
    )
    did_work = asyncio.run(worker.process_one_job(conn))
    assert did_work is True
    assert [(sql.split()[0], sql.split()[1]) for sql, _ in executed] == [
        ("WITH", "next_job"),
        ("SELECT", "canonical_hash,"),
        ("SELECT", "a.canonical_hash,"),
        ("UPDATE", "verification_jobs"),
        ("INSERT", "INTO"),
    ]

    # 6. process_one_job failure path marks retryable job PENDING
    executed.clear()
    script.clear()
    script.extend([
        {"job_id": 10, "target_hash": "a" * 64, "requested_gate": "AUTO", "attempts": 1, "max_attempts": 3},
        {
            "canonical_hash": "a" * 64,
            "artifact_kind": "ALGEBRAIC_SPEC",
            "epistemic_state": "CONJECTURED",
            "invariance_class": "STRICT_INVARIANT",
            "precision_floor": None,
            "payload": {},
        },
        [],
    ])
    monkeypatch.setattr(
        dispatcher,
        "evaluate",
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("gate boom")),
    )
    did_work_err = asyncio.run(worker.process_one_job(conn))
    assert did_work_err is True
    assert [(sql.split()[0], sql.split()[1]) for sql, _ in executed] == [
        ("WITH", "next_job"),
        ("SELECT", "canonical_hash,"),
        ("SELECT", "a.canonical_hash,"),
        ("UPDATE", "verification_jobs"),
    ]


def test_unified_worker_lean4_eligibility_and_gate_rejections(monkeypatch: pytest.MonkeyPatch) -> None:
    import intertwiner.unified_blackboard_worker as ubw_mod

    class _FakePsycopg:
        pass

    monkeypatch.setattr(worker_mod, "psycopg", _FakePsycopg)
    disp = ubw_mod.UnifiedGateDispatcher(auto_promote_to_lean4=True)
    monkeypatch.setattr(disp.lean_plugin, "is_available", lambda: True)
    worker = ubw_mod.UnifiedAsyncBlackboardWorker(
        "postgresql://fake",
        dispatcher=disp,
        worker_id="uw1",
        auto_enqueue_lean4=True,
    )

    gate_pass = GateEvaluationResult(
        target_hash="a" * 64,
        verdict="PASS",
        granted_state="SYMBOLIC_PASS",
        verifier_engine="SYMPY",
        checked_axioms=["AX"],
        proof_or_log_hash="c" * 64,
        counterexample_witness=None,
        elapsed_ms=1.0,
    )

    # Verify exact LEAN4 promotion eligibility per artifact_kind & payload
    cases: list[tuple[str, dict[str, Any], bool]] = [
        ("BRIDGE_MORPHISM", {"validity_constraints": [{"op": "eq"}]}, True),
        ("BRIDGE_MORPHISM", {"validity_constraints": [{"op": "le"}]}, False),
        ("ALGEBRAIC_SPEC", {"invariant_basis": [{"expr": {"op": "eq"}}]}, True),
        ("ALGEBRAIC_SPEC", {"invariant_basis": []}, False),
        ("DYNAMICAL_INVARIANT", {"vector_field_ast": {"x": {"op": "sym", "value": "x"}}}, True),
        ("DYNAMICAL_INVARIANT", {"structure_constants": {"J1,J2->J3": {"p": 1, "q": 1}}}, True),
        ("DISCRETE_COMPLEX", {}, True),
    ]
    class _Cur:
        rowcount = 1

        def __init__(self, out: list[str]) -> None:
            self._out = out

        async def execute(self, sql: str, _params: Any = None) -> None:
            self._out.append(sql.strip())

    for kind, payload, should_enqueue in cases:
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
            assert [sql.split()[0] for sql in executed] == ["INSERT", "SELECT"], (
                f"Expected INSERT + SELECT pg_notify for {(kind, payload)}"
            )
            assert executed[1] == "SELECT pg_notify('blackboard_jobs', %s);"
        else:
            assert executed == [], f"Unexpected LEAN4 enqueue for ineligible {(kind, payload)}"

    # Gate rejection contracts: DISCRETE_COMPLEX with d1 @ d2 != 0 and DYNAMICAL_INVARIANT with non-antisymmetric bracket
    from intertwiner.equivariant_simplicial_gnn import DiscreteComplexSpec, SparseMatrixCSR

    bad_complex = DiscreteComplexSpec(
        complex_type="TANNER_QEC",
        canonical_graph_hash="g" * 64,
        max_dim=2,
        boundary_ops={
            1: SparseMatrixCSR(shape=(2, 1), field="Z", row_ptr=[0, 1, 2], col_idx=[0, 0], vals=[1, -1]),
            2: SparseMatrixCSR(shape=(1, 1), field="Z", row_ptr=[0, 1], col_idx=[0], vals=[1]),
        },
    ).model_dump(mode="json")
    res_cx = disp.evaluate(
        canonical_hash="e" * 64,
        artifact_kind="DISCRETE_COMPLEX",
        payload=bad_complex,
        parents=(),
    )
    assert res_cx.verdict == "FAIL"
    assert res_cx.granted_state is None
    assert res_cx.counterexample_witness is not None
    assert res_cx.counterexample_witness["violation"] == "BOUNDARY_SQUARED_NONZERO"

    res_dyn = disp.evaluate(
        canonical_hash="d" * 64,
        artifact_kind="DYNAMICAL_INVARIANT",
        payload={
            "phase_symbols": [],
            "conserved_invariants": [],
            "structure_constants": {"X,X->X": {"p": 1, "q": 1}},
        },
        parents=(),
    )
    assert res_dyn.verdict == "FAIL"
    assert res_dyn.granted_state is None
    assert res_dyn.counterexample_witness is not None


def test_epistemic_dispatcher_soundness_guards() -> None:
    import sympy as sp

    from intertwiner.blackboard_ast import ExactRational, Op, Rat, Sym, sympy_to_ast
    from intertwiner.blackboard_worker import VerificationGateDispatcher
    from intertwiner.jet_sindy_poincare import (
        CandidateInvariant,
        DynamicalInvariantSpec,
        SymbolDecl,
        SymmetryGenerator,
    )

    disp = VerificationGateDispatcher()
    x, y = sp.symbols("x y")

    alg_res = disp.evaluate(
        canonical_hash="a" * 64,
        artifact_kind="ALGEBRAIC_SPEC",
        payload={"algebra_name": "forged_spec", "symbolic_pass": True, "is_verified": True},
    )
    assert alg_res.granted_state != "SYMBOLIC_PASS"

    bridge_res = disp.evaluate(
        canonical_hash="b" * 64,
        artifact_kind="BRIDGE_MORPHISM",
        payload={
            "source_hash": "1" * 64,
            "target_hash": "2" * 64,
            "morphism_kind": "DUALITY_INTERTWINER",
            "symbol_dictionary": {"x": {"op": "sym", "value": "x", "args": []}},
            "commuting_checks": [
                {
                    "source_op": "T1",
                    "target_op": "B1",
                    "discrepancy_norm": float("nan"),
                    "exact_symbolic_match": True,
                },
            ],
        },
    )
    assert bridge_res.verdict == "FAIL"
    assert bridge_res.granted_state != "SYMBOLIC_PASS"
    assert bridge_res.counterexample_witness is not None
    assert bridge_res.counterexample_witness["violation"] == "COMMUTING_DIAGRAM_DISCREPANCY"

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

    r_coset = disp.evaluate(
        canonical_hash="2" * 64,
        artifact_kind="ALGEBRAIC_SPEC",
        payload={"cartan_type": "A4", "subgroup_cartan": "A2 + A1 + U1", "embedding": {"mode": "regular_levi", "omit_bourbaki_roots": [3]}},
    )
    assert r_coset.verdict == "FAIL" and r_coset.counterexample_witness is not None
    assert r_coset.counterexample_witness["violation"] == "MISSING_DECLARED_ANOMALY_FIELDS"
