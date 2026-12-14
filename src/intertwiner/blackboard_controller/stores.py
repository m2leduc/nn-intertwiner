from __future__ import annotations

import asyncio
import contextlib
import math
from collections.abc import AsyncIterator, Sequence
from typing import Any, Literal, Protocol

from intertwiner._contracts import CounterexampleRow, ProducerName
from intertwiner._shared import open_async_pg_connection
from intertwiner.blackboard_worker import (
    ArtifactKind,
    BlackboardGateway,
    EpistemicState,
    GateEvaluationResult,
    VerificationGateDispatcher,
    canonical_payload_hash,
    extract_indexed_exprs,
)

from .models import BlackboardArtifactRow, CrossModelMatchRow

psycopg: Any = None
dict_row: Any = None
try:
    import psycopg as _psycopg
    from psycopg.rows import dict_row as _dict_row

    psycopg = _psycopg
    dict_row = _dict_row
except ImportError:
    pass

# =============================================================================
# 2. Storage Backend Protocol (PostgreSQL v3 + Zero-Dependency In-Memory Mock)
# =============================================================================

class BlackboardStore(Protocol):
    async def fetch_artifacts(
        self,
        *,
        kinds: Sequence[ArtifactKind] | None = None,
        states: Sequence[EpistemicState] | None = None,
        limit: int = 100,
    ) -> list[BlackboardArtifactRow]: ...

    async def fetch_artifacts_by_hashes(
        self,
        hashes: Sequence[str],
    ) -> dict[str, BlackboardArtifactRow]: ...

    async def fetch_cross_model_matches(self, limit: int = 50) -> list[CrossModelMatchRow]: ...

    async def claim_counterexamples(
        self,
        *,
        producers: Sequence[ProducerName] | None = None,
        limit: int = 32,
        mark_consumed: bool = True,
        after_id: int = 0,
    ) -> list[CounterexampleRow]: ...

    async def submit(
        self,
        *,
        artifact_kind: ArtifactKind,
        payload: dict[str, Any],
        producer_module: ProducerName,
        model_version: str,
        precision_mode: Literal["bf16", "fp32", "fp64", "exact"],
        ood_regime_tag: str,
        invariance_class: Literal["STRICT_INVARIANT", "EQUIVARIANT_TENSOR", "GAUGE_FIXED_REP"],
        parent_hashes: Sequence[str] = (),
        residual_l2: float | None = None,
        precision_floor: float | None = None,
    ) -> str: ...

class PostgresBlackboardStore:
    """Production PostgreSQL store talking directly to blackboard_schema.sql."""

    def __init__(self, dsn: str, *, pool: Any = None) -> None:
        if psycopg is None:
            raise ImportError("Install psycopg v3 (`pip install 'psycopg[binary]'`) for PostgreSQL mode.")
        self.dsn = dsn
        self.pool = pool
        self.gateway = BlackboardGateway(dsn)

    @contextlib.asynccontextmanager
    async def _acquire_conn(self) -> AsyncIterator[Any]:
        if self.pool is not None:
            async with self.pool.connection() as conn:
                yield conn
            return
        async with await open_async_pg_connection(psycopg, self.dsn) as conn:
            yield conn

    async def fetch_artifacts(
        self,
        *,
        kinds: Sequence[ArtifactKind] | None = None,
        states: Sequence[EpistemicState] | None = None,
        limit: int = 100,
    ) -> list[BlackboardArtifactRow]:
        clauses: list[str] = []
        params: list[Any] = []
        if kinds:
            clauses.append("artifact_kind = ANY(%s::artifact_kind_enum[])")
            params.append(list(kinds))
        if states:
            clauses.append("epistemic_state = ANY(%s::epistemic_state_enum[])")
            params.append(list(states))
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(limit)

        async with self._acquire_conn() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    f"""
                    SELECT canonical_hash, artifact_kind, producer_module,
                           epistemic_state, ood_regime_tag, payload
                      FROM blackboard_artifacts
                      {where_sql}
                     ORDER BY updated_at DESC
                     LIMIT %s
                    """,
                    tuple(params),
                )
                rows = await cur.fetchall()
        return [
            BlackboardArtifactRow(
                canonical_hash=r["canonical_hash"].strip(),
                artifact_kind=r["artifact_kind"],
                producer_module=r["producer_module"],
                epistemic_state=r["epistemic_state"],
                ood_regime_tag=r["ood_regime_tag"],
                payload=r["payload"],
            )
            for r in rows
        ]

    async def fetch_artifacts_by_hashes(
        self,
        hashes: Sequence[str],
    ) -> dict[str, BlackboardArtifactRow]:
        unique_hashes = sorted({h.strip() for h in hashes if h})
        if not unique_hashes:
            return {}
        async with self._acquire_conn() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """
                    SELECT canonical_hash, artifact_kind, producer_module,
                           epistemic_state, ood_regime_tag, payload
                      FROM blackboard_artifacts
                     WHERE canonical_hash = ANY(%s)
                    """,
                    (unique_hashes,),
                )
                rows = await cur.fetchall()
        return {
            r["canonical_hash"].strip(): BlackboardArtifactRow(
                canonical_hash=r["canonical_hash"].strip(),
                artifact_kind=r["artifact_kind"],
                producer_module=r["producer_module"],
                epistemic_state=r["epistemic_state"],
                ood_regime_tag=r["ood_regime_tag"],
                payload=r["payload"],
            )
            for r in rows
        }

    async def fetch_cross_model_matches(self, limit: int = 50) -> list[CrossModelMatchRow]:
        async with self._acquire_conn() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """
                    SELECT expr_hash, artifact_count, producers, artifact_hashes
                      FROM v_cross_module_invariant_matches
                     ORDER BY artifact_count DESC
                     LIMIT %s
                    """,
                    (limit,),
                )
                rows = await cur.fetchall()
        return [
            CrossModelMatchRow(
                expr_hash=r["expr_hash"].strip(),
                artifact_count=int(r["artifact_count"]),
                producers=tuple(r["producers"]),
                artifact_hashes=tuple(h.strip() for h in r["artifact_hashes"]),
            )
            for r in rows
        ]

    async def claim_counterexamples(
        self,
        *,
        producers: Sequence[ProducerName] | None = None,
        limit: int = 32,
        mark_consumed: bool = True,
        after_id: int = 0,
    ) -> list[CounterexampleRow]:
        filter_sql = "AND target_producer = ANY(%s::producer_module_enum[])" if producers else ""
        if not mark_consumed:
            params_ro: list[Any] = [after_id]
            if producers:
                params_ro.append(list(producers))
            params_ro.append(limit)
            async with self._acquire_conn() as conn:
                async with conn.cursor(row_factory=dict_row) as cur:
                    await cur.execute(
                        f"""
                        SELECT feedback_id, target_hash, target_producer,
                               violation_code, witness
                          FROM counterexample_feedback
                         WHERE feedback_id > %s
                           {filter_sql}
                         ORDER BY feedback_id ASC
                         LIMIT %s
                        """,
                        tuple(params_ro),
                    )
                    rows = await cur.fetchall()
            return [
                CounterexampleRow(
                    feedback_id=int(r["feedback_id"]),
                    target_hash=r["target_hash"].strip(),
                    target_producer=r["target_producer"],
                    violation_code=r["violation_code"],
                    witness=r["witness"],
                )
                for r in rows
            ]

        params: list[Any] = [after_id]
        if producers:
            params.append(list(producers))
        params.append(limit)

        async with self._acquire_conn() as conn:
            async with conn.transaction():
                async with conn.cursor(row_factory=dict_row) as cur:
                    await cur.execute(
                        f"""
                        WITH batch AS (
                            SELECT feedback_id
                              FROM counterexample_feedback
                             WHERE NOT consumed_by_training
                               AND feedback_id > %s
                               {filter_sql}
                             ORDER BY feedback_id ASC
                             LIMIT %s
                               FOR UPDATE SKIP LOCKED
                        )
                        UPDATE counterexample_feedback f
                           SET consumed_by_training = TRUE,
                               consumed_at = now()
                          FROM batch
                         WHERE f.feedback_id = batch.feedback_id
                        RETURNING f.feedback_id, f.target_hash, f.target_producer,
                                  f.violation_code, f.witness
                        """,
                        tuple(params),
                    )
                    rows = await cur.fetchall()
        return [
            CounterexampleRow(
                feedback_id=int(r["feedback_id"]),
                target_hash=r["target_hash"].strip(),
                target_producer=r["target_producer"],
                violation_code=r["violation_code"],
                witness=r["witness"],
            )
            for r in rows
        ]

    async def submit(
        self,
        *,
        artifact_kind: ArtifactKind,
        payload: dict[str, Any],
        producer_module: ProducerName,
        model_version: str,
        precision_mode: Literal["bf16", "fp32", "fp64", "exact"],
        ood_regime_tag: str,
        invariance_class: Literal["STRICT_INVARIANT", "EQUIVARIANT_TENSOR", "GAUGE_FIXED_REP"],
        parent_hashes: Sequence[str] = (),
        residual_l2: float | None = None,
        precision_floor: float | None = None,
        conn: Any = None,
    ) -> str:
        sub_kw: dict[str, Any] = {
            "artifact_kind": artifact_kind,
            "payload_obj": payload,
            "producer_module": producer_module,
            "model_version": model_version,
            "precision_mode": precision_mode,
            "ood_regime_tag": ood_regime_tag,
            "invariance_class": invariance_class,
            "parent_hashes": parent_hashes,
            "residual_l2": residual_l2,
            "precision_floor": precision_floor,
        }
        if conn is not None or self.pool is None:
            return await self.gateway.submit_artifact(**sub_kw, conn=conn)
        async with self._acquire_conn() as pooled_conn:
            return await self.gateway.submit_artifact(**sub_kw, conn=pooled_conn)

class InMemoryBlackboardStore:
    """
    Zero-dependency in-memory blackboard mirroring blackboard_schema.sql triggers
    and invoking VerificationGateDispatcher synchronously on every submit().
    """

    def __init__(self, dispatcher: VerificationGateDispatcher | None = None) -> None:
        self.dispatcher = dispatcher or VerificationGateDispatcher()
        self.artifacts: dict[str, BlackboardArtifactRow] = {}
        self.parents: dict[str, list[str]] = {}
        self.expr_index: dict[str, list[tuple[str, ProducerName]]] = {}
        self.feedback_rows: list[tuple[CounterexampleRow, bool]] = []
        self._next_fb_id = 1

    async def fetch_artifacts(
        self,
        *,
        kinds: Sequence[ArtifactKind] | None = None,
        states: Sequence[EpistemicState] | None = None,
        limit: int = 100,
    ) -> list[BlackboardArtifactRow]:
        out = [
            row
            for row in reversed(list(self.artifacts.values()))
            if (not kinds or row.artifact_kind in kinds)
            and (not states or row.epistemic_state in states)
        ]
        return out[:limit]

    async def fetch_artifacts_by_hashes(
        self,
        hashes: Sequence[str],
    ) -> dict[str, BlackboardArtifactRow]:
        return {h: self.artifacts[h] for h in hashes if h in self.artifacts}

    async def fetch_cross_model_matches(self, limit: int = 50) -> list[CrossModelMatchRow]:
        matches: list[CrossModelMatchRow] = []
        for e_hash, refs in self.expr_index.items():
            valid_refs = [
                (ah, prod)
                for ah, prod in refs
                if self.artifacts[ah].epistemic_state
                in ("NUMERICAL_PASS", "SYMBOLIC_PASS", "FORMALLY_PROVEN")
            ]
            prods = sorted({p for _, p in valid_refs})
            if len(prods) >= 2:
                matches.append(
                    CrossModelMatchRow(
                        expr_hash=e_hash,
                        artifact_count=len({ah for ah, _ in valid_refs}),
                        producers=tuple(prods),
                        artifact_hashes=tuple(sorted({ah for ah, _ in valid_refs})),
                    )
                )
        return matches[:limit]

    async def claim_counterexamples(
        self,
        *,
        producers: Sequence[ProducerName] | None = None,
        limit: int = 32,
        mark_consumed: bool = True,
        after_id: int = 0,
    ) -> list[CounterexampleRow]:
        claimed: list[CounterexampleRow] = []
        for idx, (row, consumed) in enumerate(self.feedback_rows):
            if mark_consumed and consumed:
                continue
            if row.feedback_id <= after_id:
                continue
            if producers and row.target_producer not in producers:
                continue
            if mark_consumed:
                self.feedback_rows[idx] = (row, True)
            claimed.append(row)
            if len(claimed) >= limit:
                break
        return claimed

    async def submit(
        self,
        *,
        artifact_kind: ArtifactKind,
        payload: dict[str, Any],
        producer_module: ProducerName,
        model_version: str,
        precision_mode: Literal["bf16", "fp32", "fp64", "exact"],
        ood_regime_tag: str,
        invariance_class: Literal["STRICT_INVARIANT", "EQUIVARIANT_TENSOR", "GAUGE_FIXED_REP"],
        parent_hashes: Sequence[str] = (),
        residual_l2: float | None = None,
        precision_floor: float | None = None,
    ) -> str:
        if residual_l2 is not None and (not math.isfinite(residual_l2) or residual_l2 < 0.0):
            raise ValueError(f"residual_l2 must be finite and >= 0 (got {residual_l2!r})")
        if precision_floor is not None and (not math.isfinite(precision_floor) or precision_floor < 0.0):
            raise ValueError(f"precision_floor must be finite and >= 0 (got {precision_floor!r})")
        c_hash = canonical_payload_hash(artifact_kind, payload)
        if c_hash in self.artifacts:
            return c_hash

        unknown_parents = [p for p in parent_hashes if p not in self.artifacts]
        if unknown_parents:
            raise ValueError(f"Unknown parent_hashes: {unknown_parents!r}")

        row = BlackboardArtifactRow(
            canonical_hash=c_hash,
            artifact_kind=artifact_kind,
            producer_module=producer_module,
            epistemic_state="CONJECTURED",
            ood_regime_tag=ood_regime_tag,
            payload=payload,
        )
        self.artifacts[c_hash] = row
        self.parents[c_hash] = list(parent_hashes)

        if invariance_class != "GAUGE_FIXED_REP":
            for expr in extract_indexed_exprs(artifact_kind, payload):
                self.expr_index.setdefault(expr.expr_hash, []).append((c_hash, producer_module))

        parent_dicts = [
            {
                "canonical_hash": p_h,
                "artifact_kind": self.artifacts[p_h].artifact_kind,
                "epistemic_state": self.artifacts[p_h].epistemic_state,
                "payload": self.artifacts[p_h].payload,
            }
            for p_h in self.parents[c_hash]
        ]
        if artifact_kind == "BRIDGE_MORPHISM" and isinstance(payload, dict):
            seen_p = {p["canonical_hash"] for p in parent_dicts}
            for ep_key in ("source_hash", "target_hash"):
                ep_h = payload.get(ep_key)
                if isinstance(ep_h, str) and ep_h.strip() in self.artifacts and ep_h.strip() not in seen_p:
                    ep_row = self.artifacts[ep_h.strip()]
                    parent_dicts.append({
                        "canonical_hash": ep_row.canonical_hash,
                        "artifact_kind": ep_row.artifact_kind,
                        "epistemic_state": ep_row.epistemic_state,
                        "payload": ep_row.payload,
                    })
                    seen_p.add(ep_row.canonical_hash)

        gate_res: GateEvaluationResult = await asyncio.to_thread(
            self.dispatcher.evaluate,
            canonical_hash=c_hash,
            artifact_kind=artifact_kind,
            payload=payload,
            parents=parent_dicts,
            precision_floor=precision_floor,
        )

        # Mirror PostgreSQL verification_certificates trigger semantics
        if gate_res.verdict == "PASS" and gate_res.granted_state is not None:
            self.artifacts[c_hash] = BlackboardArtifactRow(
                canonical_hash=c_hash,
                artifact_kind=artifact_kind,
                producer_module=producer_module,
                epistemic_state=gate_res.granted_state,
                ood_regime_tag=ood_regime_tag,
                payload=payload,
            )
            # Attribute derived_exprs to the artifact's actual producer_module (matching Postgres view)
            if invariance_class != "GAUGE_FIXED_REP":
                for expr in gate_res.derived_exprs:
                    self.expr_index.setdefault(expr.expr_hash, []).append((c_hash, producer_module))
        elif gate_res.verdict == "FAIL" and gate_res.counterexample_witness is not None:
            self.artifacts[c_hash] = BlackboardArtifactRow(
                canonical_hash=c_hash,
                artifact_kind=artifact_kind,
                producer_module=producer_module,
                epistemic_state="REFUTED",
                ood_regime_tag=ood_regime_tag,
                payload=payload,
            )
            raw_viol = gate_res.counterexample_witness.get("violation")
            if not raw_viol:
                fails_list = gate_res.counterexample_witness.get("failures")
                if isinstance(fails_list, list) and fails_list and isinstance(fails_list[0], dict):
                    raw_viol = fails_list[0].get("violation")
            viol = str(raw_viol) if raw_viol else "VERIFICATION_FAILED"
            fb = CounterexampleRow(
                feedback_id=self._next_fb_id,
                target_hash=c_hash,
                target_producer=producer_module,
                violation_code=viol,
                witness=gate_res.counterexample_witness,
            )
            self._next_fb_id += 1
            self.feedback_rows.append((fb, False))

        return c_hash
