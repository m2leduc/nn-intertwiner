from __future__ import annotations

import asyncio
from typing import Any

import pytest

import intertwiner.training_generators_base.replay as replay_mod
from intertwiner._contracts import CounterexampleRow
from intertwiner.training_generators_base import (
    CounterexampleReplayBuffer,
    ack_feedback_in_postgres,
    ack_feedback_watermark_in_postgres,
    claim_feedback_from_postgres,
)


def test_replay_buffer_eviction_sampling_and_postgres_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    buf = CounterexampleReplayBuffer(max_negatives=2, max_positives=2, seed=7)
    assert len(buf) == 0
    assert buf.sample_negatives(2) == []

    with pytest.raises(ValueError, match="must be finite"):
        buf.add_negative("n0", "BAD", {}, priority=float("nan"))
    with pytest.raises(ValueError, match="must be finite"):
        buf.add_positive("p0", {}, priority=float("inf"))

    buf.add_negative("n1", "ERR_A", {"a": 1}, priority=1.0)
    buf.add_negative("n2", "ERR_B", {"a": 2}, priority=5.0)
    buf.add_negative("n3", "ERR_A", {"a": 3}, priority=3.0)
    assert buf.num_negatives == 2
    assert buf.violation_histogram() == {"ERR_B": 1, "ERR_A": 1}

    buf.add_positive("p1", {"x": 1}, priority=0.5)
    buf.add_positive("p2", {"x": 2}, priority=2.0)
    buf.add_positive("p3", {"x": 3}, priority=4.0)
    assert buf.num_positives == 2
    assert {s.sample_id for s in buf.sample_positives(5)} == {"p2", "p3"}
    neg_sample = buf.sample_negatives(1)
    assert len(neg_sample) == 1 and neg_sample[0].sample_id in {"n2", "n3"}

    # Missing psycopg raises ImportError
    monkeypatch.setattr(replay_mod, "psycopg", None)
    with pytest.raises(ImportError, match="Install psycopg v3"):
        asyncio.run(claim_feedback_from_postgres("postgresql://x", producers=["RG_SOLVER"]))
    with pytest.raises(ImportError, match="Install psycopg v3"):
        asyncio.run(ack_feedback_in_postgres("postgresql://x", [1]))
    with pytest.raises(ImportError, match="Install psycopg v3"):
        asyncio.run(ack_feedback_watermark_in_postgres("postgresql://x", {"RG_SOLVER": 10}))

    # Empty ack short-circuits cleanly
    assert asyncio.run(ack_feedback_in_postgres("postgresql://x", [])) == 0
    assert asyncio.run(ack_feedback_watermark_in_postgres("postgresql://x", {"RG_SOLVER": 0})) == 0

    executed: list[tuple[str, Any]] = []

    class _FakeCur:
        rowcount = 2

        async def __aenter__(self) -> _FakeCur:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def execute(self, sql: str, params: Any = None) -> None:
            executed.append((sql.strip(), params))

        async def fetchall(self) -> list[Any]:
            last_sql = executed[-1][0]
            if "AND feedback_id <=" in last_sql:
                return [(11,), (12,)]
            return [
                {
                    "feedback_id": 11,
                    "target_hash": " " + "a" * 64 + " ",
                    "target_producer": "RG_SOLVER",
                    "violation_code": "V1",
                    "witness": {"w": 1},
                }
            ]

    class _FakeTx:
        async def __aenter__(self) -> _FakeTx:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

    class _FakeConn:
        async def __aenter__(self) -> _FakeConn:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        def transaction(self) -> _FakeTx:
            return _FakeTx()

        def cursor(self, **_kw: Any) -> _FakeCur:
            return _FakeCur()

    class _FakePsycopg:
        class AsyncConnection:
            @staticmethod
            async def connect(_dsn: str) -> _FakeConn:
                return _FakeConn()

    monkeypatch.setattr(replay_mod, "psycopg", _FakePsycopg)
    monkeypatch.setattr(replay_mod, "dict_row", object())

    expected_row = CounterexampleRow(
        feedback_id=11,
        target_hash="a" * 64,
        target_producer="RG_SOLVER",
        violation_code="V1",
        witness={"w": 1},
    )
    rows_claimed = asyncio.run(
        claim_feedback_from_postgres("postgresql://fake", producers=["RG_SOLVER"], mark_consumed=True)
    )
    assert rows_claimed == [expected_row]

    rows_peek = asyncio.run(
        claim_feedback_from_postgres(
            "postgresql://fake", producers=["RG_SOLVER"], mark_consumed=False, only_unconsumed=False
        )
    )
    assert rows_peek == [expected_row]

    acked = asyncio.run(ack_feedback_watermark_in_postgres("postgresql://fake", {"RG_SOLVER": 12}))
    assert acked == 2
