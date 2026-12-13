from __future__ import annotations

import contextlib
import json
import math
import random
from collections.abc import AsyncIterator, Callable, Hashable, Mapping, Sequence
from pathlib import Path
from typing import Any

from intertwiner._contracts import CounterexampleRow, ProducerName
from intertwiner._shared import atomic_write_text, load_json_file, open_async_pg_connection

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
        positive_stratify_key: Callable[[ReplaySample], Hashable] | None = None,
    ) -> None:
        self.max_negatives = max_negatives
        self.max_positives = max_positives
        self.rng = random.Random(seed)
        self.positive_stratify_key = positive_stratify_key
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

    def _sample_stratified(
        self,
        bucket: dict[str, ReplaySample],
        k: int,
        key_fn: Callable[[ReplaySample], Hashable],
    ) -> list[ReplaySample]:
        """Two-stage balanced sampling across strata (e.g., ordering x sign sector).

        Returns `min(k, len(bucket))` samples. Within each stratum samples are drawn
        without replacement in Efraimidis-Spirakis priority order, wrapping rare strata
        so every represented stratum gets equal draw budget when `len(strata) >= 2`.
        """
        if k <= 0 or not bucket:
            return []
        target_k = min(k, len(bucket))
        strata: dict[Hashable, list[ReplaySample]] = {}
        for sample in bucket.values():
            strata.setdefault(key_fn(sample), []).append(sample)
        if len(strata) <= 1:
            return self._sample_without_replacement(bucket, target_k)

        def _weighted_perm(items: list[ReplaySample]) -> list[ReplaySample]:
            keyed = [
                (math.log(max(self.rng.random(), 1e-300)) / max(s.priority, 1e-12), idx, s)
                for idx, s in enumerate(items)
            ]
            keyed.sort(key=lambda t: t[0], reverse=True)
            return [s for _, _, s in keyed]

        queues = {sk: _weighted_perm(items) for sk, items in strata.items()}
        cursors = {sk: 0 for sk in strata}
        stratum_keys = list(strata.keys())
        out: list[ReplaySample] = []
        while len(out) < target_k:
            self.rng.shuffle(stratum_keys)
            for sk in stratum_keys:
                q = queues[sk]
                pos = cursors[sk]
                if pos >= len(q):
                    q = _weighted_perm(strata[sk])
                    queues[sk] = q
                    pos = 0
                out.append(q[pos])
                cursors[sk] = pos + 1
                if len(out) >= target_k:
                    break
        return out

    def sample_positives(self, k: int) -> list[ReplaySample]:
        if self.positive_stratify_key is not None:
            return self._sample_stratified(self._positives, k, self.positive_stratify_key)
        return self._sample_without_replacement(self._positives, k)

    def violation_histogram(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for s in self._negatives.values():
            code = s.violation_code or "UNKNOWN"
            counts[code] = counts.get(code, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        """Serialize replay buffer state to a JSON-safe dictionary."""
        def _encode(sample: ReplaySample) -> dict[str, Any]:
            return {
                "sample_id": sample.sample_id,
                "source": sample.source,
                "priority": sample.priority,
                "violation_code": sample.violation_code,
                "payload": sample.payload,
                "created_step": sample.created_step,
            }

        negs = sorted(self._negatives.values(), key=lambda s: (s.created_step, s.sample_id))
        poss = sorted(self._positives.values(), key=lambda s: (s.created_step, s.sample_id))
        return {
            "schema_version": 1,
            "step_counter": int(self._step_counter),
            "negatives": [_encode(s) for s in negs],
            "positives": [_encode(s) for s in poss],
        }

    def load_from_dict(self, data: Mapping[str, Any]) -> dict[str, int]:
        """Merge serialized replay samples into this buffer, enforcing capacity caps."""
        if not isinstance(data, Mapping):
            return {"negatives_loaded": 0, "positives_loaded": 0}
        n_neg = 0
        n_pos = 0
        raw_step = data.get("step_counter", 0)
        if isinstance(raw_step, int) and not isinstance(raw_step, bool) and raw_step > self._step_counter:
            self._step_counter = raw_step

        raw_negs = data.get("negatives")
        if isinstance(raw_negs, list):
            for entry in raw_negs:
                if not isinstance(entry, Mapping):
                    continue
                sid = entry.get("sample_id")
                vcode = entry.get("violation_code")
                payload = entry.get("payload")
                prio = entry.get("priority", 1.5)
                if (
                    isinstance(sid, str)
                    and sid
                    and isinstance(vcode, str)
                    and isinstance(payload, dict)
                    and isinstance(prio, (int, float))
                    and not isinstance(prio, bool)
                    and math.isfinite(float(prio))
                ):
                    cstep = int(entry.get("created_step", self._step_counter + 1))
                    self._step_counter = max(self._step_counter, cstep)
                    self._negatives[sid] = ReplaySample(
                        sample_id=sid,
                        source="counterexample",
                        priority=max(1e-3, float(prio)),
                        violation_code=vcode,
                        payload=payload,
                        created_step=cstep,
                    )
                    n_neg += 1
            self._evict_if_needed(self._negatives, self.max_negatives)

        raw_poss = data.get("positives")
        if isinstance(raw_poss, list):
            for entry in raw_poss:
                if not isinstance(entry, Mapping):
                    continue
                sid = entry.get("sample_id")
                payload = entry.get("payload")
                prio = entry.get("priority", 1.0)
                if (
                    isinstance(sid, str)
                    and sid
                    and isinstance(payload, dict)
                    and isinstance(prio, (int, float))
                    and not isinstance(prio, bool)
                    and math.isfinite(float(prio))
                ):
                    cstep = int(entry.get("created_step", self._step_counter + 1))
                    self._step_counter = max(self._step_counter, cstep)
                    self._positives[sid] = ReplaySample(
                        sample_id=sid,
                        source="verified_blob",
                        priority=max(1e-3, float(prio)),
                        violation_code=None,
                        payload=payload,
                        created_step=cstep,
                    )
                    n_pos += 1
            self._evict_if_needed(self._positives, self.max_positives)

        return {"negatives_loaded": n_neg, "positives_loaded": n_pos}

    def save_json(self, path: str | Path) -> None:
        """Atomically persist the replay buffer as strict JSON (no NaN/Infinity)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(
            target,
            json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n",
        )

    def load_json(self, path: str | Path) -> dict[str, int]:
        """Load persisted replay samples from JSON if the file exists."""
        target = Path(path)
        if not target.is_file():
            return {"negatives_loaded": 0, "positives_loaded": 0}
        raw = load_json_file(target)
        if not isinstance(raw, dict):
            return {"negatives_loaded": 0, "positives_loaded": 0}
        return self.load_from_dict(raw)

@contextlib.asynccontextmanager
async def _acquire_replay_conn(
    dsn: str,
    *,
    conn: Any = None,
    pool: Any = None,
) -> AsyncIterator[Any]:
    if conn is not None:
        yield conn
        return
    if pool is not None:
        async with pool.connection() as pooled_conn:
            yield pooled_conn
        return
    if psycopg is None or dict_row is None:
        raise ImportError("Install psycopg v3 (`pip install 'psycopg[binary]'`) for PostgreSQL replay.")
    async with await open_async_pg_connection(psycopg, dsn) as new_conn:
        yield new_conn


async def claim_feedback_from_postgres(
    dsn: str,
    *,
    producers: Sequence[ProducerName],
    limit: int = 64,
    after_id: int = 0,
    mark_consumed: bool = True,
    only_unconsumed: bool = True,
    conn: Any = None,
    pool: Any = None,
) -> list[CounterexampleRow]:
    """
    Fetch counterexample_feedback rows for background training.
      - When `mark_consumed=True` (default): atomically claims unconsumed rows with
        `FOR UPDATE SKIP LOCKED` and `feedback_id > after_id`.
      - When `mark_consumed=False`: non-destructive cursor scan (`feedback_id > after_id`)
        so multiple model families with overlapping `producers` do not starve each other
        (filtering `NOT consumed_by_training` by default so restarts never stall on old acked rows).
    """
    if conn is None and pool is None and (psycopg is None or dict_row is None):
        raise ImportError("Install psycopg v3 (`pip install 'psycopg[binary]'`) for PostgreSQL replay.")

    async with _acquire_replay_conn(dsn, conn=conn, pool=pool) as active_conn:
        async with active_conn.transaction():
            async with active_conn.cursor(row_factory=dict_row) as cur:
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


async def ack_feedback_in_postgres(
    dsn: str,
    feedback_ids: Sequence[int],
    *,
    conn: Any = None,
    pool: Any = None,
) -> int:
    """Explicitly mark processed counterexample_feedback IDs as consumed after training."""
    ids = [int(fid) for fid in feedback_ids]
    if not ids:
        return 0
    async with _acquire_replay_conn(dsn, conn=conn, pool=pool) as active_conn:
        async with active_conn.transaction():
            async with active_conn.cursor() as cur:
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
    dsn: str,
    producer_watermarks: dict[ProducerName, int],
    *,
    conn: Any = None,
    pool: Any = None,
) -> int:
    """
    Mark unconsumed counterexample_feedback rows at or below each producer's
    shared minimum watermark as consumed_by_training = TRUE in a single UPDATE statement.
    """
    active = {prod: int(wm) for prod, wm in producer_watermarks.items() if int(wm) > 0}
    if not active:
        return 0

    prods = list(active.keys())
    wms = [active[p] for p in prods]
    async with _acquire_replay_conn(dsn, conn=conn, pool=pool) as active_conn:
        async with active_conn.transaction():
            async with active_conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE counterexample_feedback f
                       SET consumed_by_training = TRUE,
                           consumed_at = now()
                      FROM unnest(%s::producer_module_enum[], %s::bigint[]) AS wm(prod, max_id)
                     WHERE f.target_producer = wm.prod
                       AND f.feedback_id <= wm.max_id
                       AND NOT f.consumed_by_training
                    """,
                    (prods, wms),
                )
                return int(cur.rowcount or 0)
