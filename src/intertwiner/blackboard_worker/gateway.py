from __future__ import annotations

import math
import uuid
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel

from intertwiner._shared import open_async_pg_connection, strict_jsonb, validate_sha256_hex

from .models import ArtifactKind, canonical_payload_hash, extract_indexed_exprs

# Optional PostgreSQL driver (allows offline dry-run self-test without psycopg installed)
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
# 3. PostgreSQL Write-Gateway & Async Verification-Gate Worker (psycopg v3)
# =============================================================================

class BlackboardGateway:
    """Thin write-gateway used by Clifford/GATr, GNN, and Jet-Space SINDy producers."""

    def __init__(self, dsn: str) -> None:
        if psycopg is None:
            raise ImportError("Install psycopg v3 (`pip install 'psycopg[binary]'`) to connect to PostgreSQL.")
        self.dsn = dsn

    async def submit_artifact(
        self,
        *,
        artifact_kind: ArtifactKind,
        payload_obj: BaseModel | dict[str, Any],
        producer_module: str,
        model_version: str,
        precision_mode: Literal["bf16", "fp32", "fp64", "exact"],
        ood_regime_tag: str,
        invariance_class: Literal["STRICT_INVARIANT", "EQUIVARIANT_TENSOR", "GAUGE_FIXED_REP"],
        parent_hashes: Sequence[str] = (),
        residual_l2: float | None = None,
        precision_floor: float | None = None,
        conn: Any = None,
    ) -> str:
        for fname, fval in (("residual_l2", residual_l2), ("precision_floor", precision_floor)):
            if fval is not None and (not math.isfinite(fval) or fval < 0.0):
                raise ValueError(f"{fname} must be finite and >= 0.0 when provided, got {fval!r}.")
        # Fail closed: every provenance parent must be a well-formed content hash.
        for p_hash in parent_hashes:
            validate_sha256_hex(p_hash, label="parent_hash")
        payload = (
            payload_obj.model_dump(mode="json")
            if isinstance(payload_obj, BaseModel)
            else dict(payload_obj)
        )
        c_hash = canonical_payload_hash(artifact_kind, payload)
        indexed_exprs = (
            []
            if invariance_class == "GAUGE_FIXED_REP"
            else extract_indexed_exprs(artifact_kind, payload)
        )

        async def _execute(active_conn: Any) -> None:
            async with active_conn.transaction():
                async with active_conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO blackboard_artifacts (
                            artifact_id, canonical_hash, artifact_kind, producer_module,
                            model_version, precision_mode, ood_regime_tag, invariance_class,
                            epistemic_state, residual_l2, precision_floor, payload
                        ) VALUES (
                            %s, %s, %s, %s, %s, %s, %s, %s, 'CONJECTURED', %s, %s, %s
                        )
                        ON CONFLICT (canonical_hash) DO NOTHING
                        RETURNING artifact_id
                        """,
                        (
                            str(uuid.uuid4()),
                            c_hash,
                            artifact_kind,
                            producer_module,
                            model_version,
                            precision_mode,
                            ood_regime_tag,
                            invariance_class,
                            residual_l2,
                            precision_floor,
                            strict_jsonb(payload, jsonb_cls=Jsonb),
                        ),
                    )
                    inserted_row = await cur.fetchone()
                    if inserted_row is None:
                        return
                    for p_hash in parent_hashes:
                        await cur.execute(
                            """
                            INSERT INTO artifact_provenance (child_hash, parent_hash)
                            VALUES (%s, %s)
                            ON CONFLICT DO NOTHING
                            """,
                            (c_hash, p_hash),
                        )
                    for expr in indexed_exprs:
                        await cur.execute(
                            """
                            INSERT INTO expr_ast_index (
                                expr_hash, artifact_hash, role, label, is_monic, canonical_ast
                            ) VALUES (%s, %s, %s, %s, %s, %s)
                            ON CONFLICT DO NOTHING
                            """,
                            (
                                expr.expr_hash,
                                c_hash,
                                expr.role,
                                expr.label,
                                expr.is_monic,
                                strict_jsonb(expr.canonical_ast, jsonb_cls=Jsonb),
                            ),
                        )

        if conn is not None:
            await _execute(conn)
            return c_hash
        async with await open_async_pg_connection(psycopg, self.dsn) as new_conn:
            await _execute(new_conn)
        return c_hash
