from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace
from typing import Any

import pytest

import intertwiner.blackboard_dashboard.pg_collector as pg_coll
import intertwiner.cli.commands as cli_cmds


def test_cli_init_db_and_dispatch_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    executed: list[str] = []

    class _FakePgError(Exception):
        def __init__(self, sqlstate: str) -> None:
            super().__init__(sqlstate)
            self.sqlstate = sqlstate

    class _FakeCur:
        def __init__(self, *, already_applied: bool = False, fail_state: str | None = None, missing_sentinel: bool = False) -> None:
            self.already_applied = already_applied
            self.fail_state = fail_state
            self.missing_sentinel = missing_sentinel
            self.last_sql = ""

        def __enter__(self) -> _FakeCur:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            self.last_sql = sql.strip()
            executed.append(self.last_sql)
            if self.fail_state and ("BEGIN" in sql or "CREATE TABLE" in sql) and "intertwiner_schema_migrations" not in sql:
                raise _FakePgError(self.fail_state)

        def fetchall(self) -> list[tuple[str]]:
            if self.already_applied:
                return [("01_blackboard_schema.sql",), ("02_artifact_blobs_migration.sql",)]
            return []

        def fetchone(self) -> tuple[str | None]:
            return (None,) if self.missing_sentinel else ("ok",)

    def _install_fake_psycopg(cur: _FakeCur) -> None:
        class _FakeConn:
            def __enter__(self) -> _FakeConn:
                return self

            def __exit__(self, *_a: Any) -> None:
                return None

            def cursor(self) -> _FakeCur:
                return cur

        fake_mod = SimpleNamespace(Error=_FakePgError, connect=lambda _dsn, **_kw: _FakeConn())
        monkeypatch.setitem(sys.modules, "psycopg", fake_mod)

    # 1. Fresh migration application
    executed.clear()
    _install_fake_psycopg(_FakeCur())
    cli_cmds.main(["init-db", "--dsn", "postgresql://fake"])
    assert any("INSERT INTO intertwiner_schema_migrations" in s for s in executed)

    # 2. Already applied skips migrations
    executed.clear()
    _install_fake_psycopg(_FakeCur(already_applied=True))
    cli_cmds._cmd_init_db("postgresql://fake")
    assert not any("INSERT INTO intertwiner_schema_migrations" in s for s in executed)

    # 3. 42P07 with all sentinels present succeeds idempotently
    _install_fake_psycopg(_FakeCur(fail_state="42P07", missing_sentinel=False))
    cli_cmds._cmd_init_db("postgresql://fake")

    # 4. 42P07 with missing sentinel raises RuntimeError
    _install_fake_psycopg(_FakeCur(fail_state="42P07", missing_sentinel=True))
    with pytest.raises(RuntimeError, match="required objects are missing"):
        cli_cmds._cmd_init_db("postgresql://fake")

    # 5. Non-idempotent SQLSTATE re-raises
    _install_fake_psycopg(_FakeCur(fail_state="42000"))
    with pytest.raises(_FakePgError):
        cli_cmds._cmd_init_db("postgresql://fake")

    # 6. _cmd_worker calls UnifiedAsyncBlackboardWorker.run_forever via asyncio.run
    import intertwiner.unified_blackboard_worker as ubw

    monkeypatch.setattr(ubw, "UnifiedGateDispatcher", lambda **_kw: object())

    class _FakeWorker:
        def __init__(self, **_kw: Any) -> None:
            pass

        async def run_forever(self) -> None:
            return None

    monkeypatch.setattr(ubw, "UnifiedAsyncBlackboardWorker", _FakeWorker)
    cli_cmds.main(["worker", "--dsn", "postgresql://fake"])


def test_dashboard_pg_collector_import_guard_and_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_pg = pg_coll.psycopg
    monkeypatch.setattr(pg_coll, "psycopg", None)
    with pytest.raises(ImportError, match="Install psycopg v3"):
        asyncio.run(pg_coll.collect_postgres_snapshot("postgresql://fake"))
    monkeypatch.setattr(pg_coll, "psycopg", orig_pg)

    # Mocked async snapshot collection
    class _FakeCur:
        def __init__(self) -> None:
            self.last_sql = ""

        async def __aenter__(self) -> _FakeCur:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def execute(self, sql: str, _params: Any = None) -> None:
            self.last_sql = sql

        async def fetchone(self) -> dict[str, Any]:
            if "to_regclass" in self.last_sql:
                return {"has_blobs": False}
            return {"total": 0}

        async def fetchall(self) -> list[dict[str, Any]]:
            return []

    class _FakeConn:
        async def __aenter__(self) -> _FakeConn:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        def cursor(self, **_kw: Any) -> _FakeCur:
            return _FakeCur()

    class _FakePsycopg:
        class AsyncConnection:
            @staticmethod
            async def connect(_dsn: str) -> _FakeConn:
                return _FakeConn()

    from dataclasses import replace

    from intertwiner.blackboard_dashboard import DashboardSnapshot

    monkeypatch.setattr(pg_coll, "psycopg", _FakePsycopg)
    monkeypatch.setattr(pg_coll, "dict_row", object())
    snap = asyncio.run(pg_coll.collect_postgres_snapshot("postgresql://user:secret@localhost/db"))
    normalized = replace(snap, generated_at_utc="NORMALIZED")
    assert normalized == DashboardSnapshot(
        mode="postgres",
        source_label="postgresql://user:***@localhost/db",
        generated_at_utc="NORMALIZED",
        artifact_matrix={},
        job_queue_counts={},
        unconsumed_feedback_by_code={},
        no_fits=[],
        io_fits=[],
        no_vs_io_verdict={
            "no_count": 0,
            "io_count": 0,
            "comparison_scale": None,
            "best_no_hash": None,
            "best_no_chi2": None,
            "best_io_hash": None,
            "best_io_chi2": None,
            "delta_chi2_io_minus_no": None,
            "verdict": "INSUFFICIENT_DATA",
        },
        pheno_gate_rollup={
            "NO": {
                "total": 0,
                "proton_evaluated": 0,
                "super_k_pass": 0,
                "hyper_k_testable": 0,
                "eta_b_pos": 0,
                "eta_b_window": 0,
                "desi_dr2_pass": 0,
                "planck_pass": 0,
                "klz_pass": 0,
                "legend1k_testable": 0,
            },
            "IO": {
                "total": 0,
                "proton_evaluated": 0,
                "super_k_pass": 0,
                "hyper_k_testable": 0,
                "eta_b_pos": 0,
                "eta_b_window": 0,
                "desi_dr2_pass": 0,
                "planck_pass": 0,
                "klz_pass": 0,
                "legend1k_testable": 0,
            },
        },
        recent_certificates=[],
        cross_model_matches=[],
        blob_summary={"available": False, "by_kind": {}, "total_bytes": 0, "unlinked_blobs": 0},
    )


def test_dashboard_render_postgres_mode_and_self_demo(capsys: pytest.CaptureFixture[str]) -> None:
    import intertwiner.blackboard_dashboard.render as dash_render
    from intertwiner.blackboard_dashboard import DashboardSnapshot, render_dashboard_text

    snap = DashboardSnapshot(
        mode="postgres",
        source_label="postgresql://user@localhost/db",
        generated_at_utc="2026-12-09T00:00:00Z",
        artifact_matrix={"ALGEBRAIC_SPEC": {"SYMBOLIC_PASS": 2}},
        job_queue_counts={"DONE": 2},
        unconsumed_feedback_by_code={"ERR": 1},
        no_fits=[],
        io_fits=[],
        no_vs_io_verdict={
            "verdict": "NO_FAVORED",
            "best_no_chi2": 1.2,
            "best_io_chi2": 4.5,
            "no_count": 1,
            "io_count": 1,
        },
        pheno_gate_rollup={},
        recent_certificates=[],
        cross_model_matches=[
            {
                "expr_hash": "e" * 64,
                "artifact_count": 2,
                "producers": ["CLIFFORD_GATR", "JET_SINDY"],
                "artifact_kinds": ["ALGEBRAIC_SPEC", "DYNAMICAL_INVARIANT"],
                "expr_readable": "x = 0",
            }
        ],
        blob_summary={
            "available": True,
            "by_kind": {"COUPLED_RG_RESULT (npz)": {"count": 1, "bytes": 2048}},
            "total_bytes": 2048,
            "unlinked_blobs": 1,
            "verified_sha256": True,
            "corrupt_count": 0,
        },
    )
    txt = render_dashboard_text(snap)
    assert "CROSS-MODEL EXPRAST INVARIANT COLLISIONS" in txt
    assert "COUPLED_RG_RESULT (npz)" in txt
    assert "Unlinked orphans: 1" in txt
    assert "SHA-256 scrub corrupt: 0" in txt

    dash_render._run_self_demo()
    captured = capsys.readouterr().out
    assert "OFF-BLACKBOARD ARTIFACT BLOBS" in captured
