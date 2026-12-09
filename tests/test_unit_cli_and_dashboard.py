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

    monkeypatch.setattr(pg_coll, "psycopg", _FakePsycopg)
    monkeypatch.setattr(pg_coll, "dict_row", object())
    snap = asyncio.run(pg_coll.collect_postgres_snapshot("postgresql://user:secret@localhost/db"))
    assert "secret" not in snap.source_label
    assert snap.artifact_matrix == {}
