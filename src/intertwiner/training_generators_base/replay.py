from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any

from intertwiner.blackboard_controller import CounterexampleRow, ProducerName

from .models import DEFAULT_VIOLATION_PRIORITIES, ReplaySample

_psycopg: Any = None
_dict_row: Any = None
try:
    import psycopg as _psycopg_mod
    from psycopg.rows import dict_row as _dict_row_fn

    _psycopg = _psycopg_mod
    _dict_row = _dict_row_fn
except ImportError:
    pass

psycopg = _psycopg
dict_row = _dict_row

class CounterexampleReplayBuffer:
    """
    Deduplicated, priority-weighted replay buffer partitioned into:
      - `negatives`: Counterexample feedback witnesses (for contrastive/margin training)
      - `positives`: Verified blackboard/blob examples (for anchoring & distillation)
    """

    def __init__(
        self,
        *,
        max_negatives: int = 2048,
        max_positives: int = 2048,
        seed: int = 42,
    ) -> None:
        self.max_negatives = max_negatives
        self.max_positives = max_positives
        self.rng = random.Random(seed)
        self._negatives: dict[str, ReplaySample] = {}
        self._positives: dict[str, ReplaySample] = {}
        self._step_counter = 0

    def __len__(self) -> int:
        return len(self._negatives) + len(self._positives)

    @property
    def num_negatives(self) -> int:
        return len(self._negatives)

    @property
    def num_positives(self) -> int:
        return len(self._positives)

    def add_negative(
        self,
        sample_id: str,
        violation_code: str,
        payload: dict[str, Any],
        *,
        priority: float | None = None,
    ) -> None:
        self._step_counter += 1
        prio = float(priority if priority is not None else DEFAULT_VIOLATION_PRIORITIES.get(violation_code, 1.5))
        if not math.isfinite(prio):
            raise ValueError(f"Replay priority must be finite, got {prio!r}.")
        self._negatives[sample_id] = ReplaySample(
            sample_id=sample_id,
            source="counterexample",
            priority=max(1e-3, prio),
            violation_code=violation_code,
            payload=payload,
            created_step=self._step_counter,
        )
        self._evict_if_needed(self._negatives, self.max_negatives)

    def add_positive(
        self,
        sample_id: str,
        payload: dict[str, Any],
        *,
        priority: float = 1.0,
    ) -> None:
        self._step_counter += 1
        prio = float(priority)
        if not math.isfinite(prio):
            raise ValueError(f"Replay priority must be finite, got {prio!r}.")
        self._positives[sample_id] = ReplaySample(
            sample_id=sample_id,
            source="verified_blob",
            priority=max(1e-3, prio),
            violation_code=None,
            payload=payload,
            created_step=self._step_counter,
        )
        self._evict_if_needed(self._positives, self.max_positives)

    @staticmethod
    def _evict_if_needed(bucket: dict[str, ReplaySample], cap: int) -> None:
        while len(bucket) > cap:
            # Evict lowest-priority oldest entry
            victim = min(bucket.values(), key=lambda s: (s.priority, s.created_step))
            bucket.pop(victim.sample_id, None)

    def _sample_without_replacement(
        self, bucket: dict[str, ReplaySample], k: int
    ) -> list[ReplaySample]:
        """Exact Efraimidis-Spirakis weighted sampling without replacement."""
        if k <= 0 or not bucket:
            return []
        pool = list(bucket.values())
        n_take = min(k, len(pool))
        if n_take >= len(pool):
            self.rng.shuffle(pool)
            return pool
        keyed = [
            (math.log(max(self.rng.random(), 1e-300)) / max(s.priority, 1e-12), idx, s)
            for idx, s in enumerate(pool)
        ]
        keyed.sort(key=lambda t: t[0], reverse=True)
        return [s for _, _, s in keyed[:n_take]]

    def sample_negatives(self, k: int) -> list[ReplaySample]:
        return self._sample_without_replacement(self._negatives, k)

    def sample_positives(self, k: int) -> list[ReplaySample]:
        return self._sample_without_replacement(self._positives, k)

    def violation_histogram(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for s in self._negatives.values():
            code = s.violation_code or "UNKNOWN"
            counts[code] = counts.get(code, 0) + 1
        return counts

async def claim_feedback_from_postgres(
    dsn: str,
    *,
    producers: Sequence[ProducerName],
    limit: int = 64,
    after_id: int = 0,
    mark_consumed: bool = True,
    only_unconsumed: bool = True,
) -> list[CounterexampleRow]:
    """
    Fetch counterexample_feedback rows for background training.
      - When `mark_consumed=True` (default): atomically claims unconsumed rows with
        `FOR UPDATE SKIP LOCKED` and `feedback_id > after_id`.
      - When `mark_consumed=False`: non-destructive cursor scan (`feedback_id > after_id`)
        so multiple model families with overlapping `producers` do not starve each other
        (filtering `NOT consumed_by_training` by default so restarts never stall on old acked rows).
    """
    if psycopg is None or dict_row is None:
        raise ImportError("Install psycopg v3 (`pip install 'psycopg[binary]'`) for PostgreSQL replay.")

    async with await psycopg.AsyncConnection.connect(dsn) as conn:
        async with conn.transaction():
            async with conn.cursor(row_factory=dict_row) as cur:
                if mark_consumed:
                    await cur.execute(
                        """
                        WITH batch AS (
                            SELECT feedback_id
                              FROM counterexample_feedback
                             WHERE NOT consumed_by_training
                               AND feedback_id > %s
                               AND target_producer = ANY(%s::producer_module_enum[])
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
                        (int(after_id), list(producers), int(limit)),
                    )
                else:
                    unconsumed_sql = "AND NOT consumed_by_training" if only_unconsumed else ""
                    await cur.execute(
                        f"""
                        SELECT feedback_id, target_hash, target_producer,
                               violation_code, witness
                          FROM counterexample_feedback
                         WHERE feedback_id > %s
                           {unconsumed_sql}
                           AND target_producer = ANY(%s::producer_module_enum[])
                         ORDER BY feedback_id ASC
                         LIMIT %s
                        """,
                        (int(after_id), list(producers), int(limit)),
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


async def ack_feedback_in_postgres(dsn: str, feedback_ids: Sequence[int]) -> int:
    """Explicitly mark processed counterexample_feedback IDs as consumed after training."""
    ids = [int(fid) for fid in feedback_ids]
    if not ids:
        return 0
    if psycopg is None:
        raise ImportError("Install psycopg v3 (`pip install 'psycopg[binary]'`) for PostgreSQL replay.")
    async with await psycopg.AsyncConnection.connect(dsn) as conn:
        async with conn.transaction():
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE counterexample_feedback
                       SET consumed_by_training = TRUE,
                           consumed_at = now()
                     WHERE feedback_id = ANY(%s::bigint[])
                       AND NOT consumed_by_training
                    """,
                    (ids,),
                )
                return int(cur.rowcount or 0)

async def ack_feedback_watermark_in_postgres(
    dsn: str, producer_watermarks: dict[ProducerName, int]
) -> int:
    """
    Mark unconsumed counterexample_feedback rows at or below each producer's
    shared minimum watermark as consumed_by_training = TRUE via ack_feedback_in_postgres.
    """
    active = {prod: int(wm) for prod, wm in producer_watermarks.items() if int(wm) > 0}
    if not active:
        return 0
    if psycopg is None:
        raise ImportError("Install psycopg v3 (`pip install 'psycopg[binary]'`) for PostgreSQL replay.")

    ids_to_ack: list[int] = []
    async with await psycopg.AsyncConnection.connect(dsn) as conn:
        async with conn.cursor() as cur:
            for prod, wm in active.items():
                await cur.execute(
                    """
                    SELECT feedback_id
                      FROM counterexample_feedback
                     WHERE target_producer = %s::producer_module_enum
                       AND feedback_id <= %s
                       AND NOT consumed_by_training
                    """,
                    (prod, wm),
                )
                ids_to_ack.extend(int(r[0]) for r in await cur.fetchall())
    if not ids_to_ack:
        return 0
    return await ack_feedback_in_postgres(dsn, ids_to_ack)
