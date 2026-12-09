from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

import intertwiner.off_blackboard_store.postgres as pg_mod
from intertwiner.off_blackboard_store import (
    BlobIntegrityError,
    BlobRecord,
    LocalArtifactStore,
    register_blob_in_postgres,
)


def test_local_store_sidecar_integrity_and_gc(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    assert store.list_blob_hashes() == []
    assert store.exists("a" * 64) is False

    with pytest.raises(FileNotFoundError):
        store.get_record("a" * 64)

    for bad_rel in ["", "/etc/passwd", r"a\b", "../escape"]:
        with pytest.raises(ValueError, match="Unsafe or invalid rel_path"):
            store._resolve_rel_path(bad_rel)

    # Create a valid NEURAL_CHECKPOINT blob
    h = "b" * 64
    data_path = store._data_path(h, "pt")
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_bytes(b"weights")
    rec = store._write_sidecar(
        blob_hash=h,
        blob_kind="NEURAL_CHECKPOINT",
        storage_format="pt",
        data_path=data_path,
        metadata={"step": 1},
    )
    assert rec.already_existed is False
    # Idempotent _write_sidecar returns existing record
    rec2 = store._write_sidecar(
        blob_hash=h,
        blob_kind="NEURAL_CHECKPOINT",
        storage_format="pt",
        data_path=data_path,
        metadata={"step": 1},
    )
    assert rec2.already_existed is True
    assert store.verify_all() == {"verified_count": 1, "corrupt_count": 0, "corrupt": {}}

    # Corrupt byte_size -> verify_all catches size mismatch
    meta_path = store._meta_path(h)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["byte_size"] = 999
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    res_size = store.verify_all()
    assert res_size["corrupt_count"] == 1
    assert "byte_size mismatch" in res_size["corrupt"][h]

    # Missing data file -> verify_all catches missing file
    meta["byte_size"] = len(b"weights")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    data_path.unlink()
    res_missing = store.verify_all()
    assert res_missing["corrupt_count"] == 1
    assert "Missing NEURAL_CHECKPOINT" in res_missing["corrupt"][h]

    # Corrupt sidecar fields in get_record
    for field, bad_val, err_msg in [
        ("blob_kind", "UNKNOWN_KIND", "Unknown blob_kind"),
        ("rel_path", "blobs/wrong/path.pt", "Sidecar rel_path mismatch"),
        ("storage_format", "exe", "Unsupported storage_format"),
        ("blob_hash", "c" * 64, "Sidecar blob_hash mismatch"),
    ]:
        bad_meta = dict(meta)
        bad_meta[field] = bad_val
        meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
        if field == "blob_kind":
            data_path.write_bytes(b"weights")
            res_kind = store.verify_all()
            assert err_msg in res_kind["corrupt"][h]
        else:
            with pytest.raises(BlobIntegrityError, match=err_msg):
                store.get_record(h)

    # GC dry_run vs actual delete (even when sidecar is corrupt!)
    assert store.gc_unreferenced(set(), dry_run=True) == [h]
    assert store.exists(h) is True
    assert store.gc_unreferenced(set(), dry_run=False) == [h]
    assert store.exists(h) is False


class _FakeCursor:
    def __init__(self, calls: list[tuple[str, tuple[Any, ...]]]) -> None:
        self.calls = calls

    async def __aenter__(self) -> _FakeCursor:
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None

    async def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        self.calls.append((sql.strip(), params))


class _FakeTx:
    async def __aenter__(self) -> _FakeTx:
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None


class _FakeConn:
    def __init__(self, calls: list[tuple[str, tuple[Any, ...]]]) -> None:
        self.calls = calls

    async def __aenter__(self) -> _FakeConn:
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None

    def transaction(self) -> _FakeTx:
        return _FakeTx()

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self.calls)


def test_register_blob_in_postgres_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = BlobRecord(
        blob_hash="d" * 64,
        blob_kind="NEURAL_CHECKPOINT",
        storage_format="pt",
        rel_path=f"blobs/dd/dd/{'d' * 64}.pt",
        byte_size=128,
        metadata={"epoch": 2},
        already_existed=False,
    )

    # Missing psycopg raises ImportError
    monkeypatch.setattr(pg_mod, "psycopg", None)
    with pytest.raises(ImportError, match="Install psycopg v3"):
        asyncio.run(register_blob_in_postgres("postgresql://x", rec))

    calls: list[tuple[str, tuple[Any, ...]]] = []

    class _FakeAsyncConnection:
        @staticmethod
        async def connect(dsn: str) -> _FakeConn:
            assert dsn == "postgresql://fake"
            return _FakeConn(calls)

    class _FakePsycopg:
        AsyncConnection = _FakeAsyncConnection

    monkeypatch.setattr(pg_mod, "psycopg", _FakePsycopg)
    monkeypatch.setattr(pg_mod, "Jsonb", lambda obj: {"jsonb": obj})

    # Missing both dsn and conn
    with pytest.raises(ValueError, match="Either `dsn` or an existing `conn`"):
        asyncio.run(register_blob_in_postgres(None, rec))

    # Existing conn with artifact_hash link
    conn = _FakeConn(calls)
    asyncio.run(register_blob_in_postgres(None, rec, artifact_hash="e" * 64, conn=conn))
    assert [(sql.split()[0], sql.split()[2], params) for sql, params in calls] == [
        (
            "INSERT",
            "artifact_blobs",
            (
                "d" * 64,
                "NEURAL_CHECKPOINT",
                "pt",
                f"blobs/dd/dd/{'d' * 64}.pt",
                128,
                {"jsonb": {"epoch": 2}},
            ),
        ),
        (
            "INSERT",
            "artifact_blob_links",
            ("e" * 64, "d" * 64, "numerical_payload"),
        ),
    ]

    # DSN connect path without artifact_hash
    calls.clear()
    asyncio.run(register_blob_in_postgres("postgresql://fake", rec))
    assert [(sql.split()[0], sql.split()[2], params) for sql, params in calls] == [
        (
            "INSERT",
            "artifact_blobs",
            (
                "d" * 64,
                "NEURAL_CHECKPOINT",
                "pt",
                f"blobs/dd/dd/{'d' * 64}.pt",
                128,
                {"jsonb": {"epoch": 2}},
            ),
        ),
    ]
