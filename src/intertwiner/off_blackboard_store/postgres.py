from __future__ import annotations

from typing import Any

from intertwiner._shared import (
    canonical_json_bytes as _canonical_json_bytes,
)
from intertwiner._shared import (
    open_async_pg_connection,
    strict_jsonb,
)

from .models import _ALL_STORAGE_FORMATS, BlobRecord, _validate_blob_hash

# Optional PostgreSQL v3 driver for registering blobs alongside blackboard_artifacts
psycopg: Any = None
Jsonb: Any = None
try:
    import psycopg as _psycopg
    from psycopg.types.json import Jsonb as _Jsonb

    psycopg = _psycopg
    Jsonb = _Jsonb
except ImportError:
    pass

# =============================================================================
# 3. Optional PostgreSQL Bridge Helper (Registers Blobs Alongside Blackboard)
# =============================================================================

async def register_blob_in_postgres(
    dsn: str | None,
    record: BlobRecord,
    *,
    artifact_hash: str | None = None,
    link_role: str = "numerical_payload",
    conn: Any = None,
) -> None:
    """Upsert blob metadata into artifact_blobs and optionally link to blackboard_artifacts."""
    if psycopg is None or Jsonb is None:
        raise ImportError("Install psycopg v3 (`pip install 'psycopg[binary]'`) for PostgreSQL registration.")
    h = _validate_blob_hash(record.blob_hash)
    if record.storage_format not in _ALL_STORAGE_FORMATS:
        raise ValueError(f"Unsupported storage_format: {record.storage_format!r}")
    expected_rel_path = f"blobs/{h[:2]}/{h[2:4]}/{h}.{record.storage_format}"
    if record.rel_path != expected_rel_path:
        raise ValueError(
            f"Invalid rel_path for {h}: expected {expected_rel_path!r}, got {record.rel_path!r}"
        )
    _canonical_json_bytes(record.metadata)
    if artifact_hash is not None:
        _validate_blob_hash(artifact_hash)

    async def _execute_with_conn(active_conn: Any) -> None:
        async with active_conn.transaction():
            async with active_conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO artifact_blobs (
                        blob_hash, blob_kind, storage_format, rel_path, byte_size, metadata
                    ) VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (blob_hash) DO NOTHING
                    """,
                    (
                        record.blob_hash,
                        record.blob_kind,
                        record.storage_format,
                        record.rel_path,
                        record.byte_size,
                        strict_jsonb(record.metadata, jsonb_cls=Jsonb),
                    ),
                )
                if artifact_hash is not None:
                    await cur.execute(
                        """
                        INSERT INTO artifact_blob_links (artifact_hash, blob_hash, link_role)
                        VALUES (%s, %s, %s)
                        ON CONFLICT DO NOTHING
                        """,
                        (artifact_hash, record.blob_hash, link_role),
                    )

    if conn is not None:
        await _execute_with_conn(conn)
        return
    if not dsn:
        raise ValueError("Either `dsn` or an existing `conn` must be provided.")
    async with await open_async_pg_connection(psycopg, dsn) as new_conn:
        await _execute_with_conn(new_conn)
