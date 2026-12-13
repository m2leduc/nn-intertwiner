from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

import intertwiner.training_generators_base.replay as replay_mod
from intertwiner.blackboard_controller import CounterexampleRow
from intertwiner.clifford_yukawa_generator import (
    CliffordRealFormGenerator,
    Spin10YukawaForwardGenerator,
    encode_gut_target_condition,
)
from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
from intertwiner.spin10_yukawa_observables import DifferentiableSpin10MassExtractor, GUTTargetBenchmarks
from intertwiner.training_generators_base import (
    BaseTrainingGenerator,
    CheckpointIntegrityError,
    ContentAddressedCheckpointStore,
    CounterexampleReplayBuffer,
    CurriculumState,
    ack_feedback_in_postgres,
    ack_feedback_watermark_in_postgres,
    claim_feedback_from_postgres,
    hash_state_dict,
)


def test_replay_buffer_eviction_and_sampling() -> None:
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


def test_replay_postgres_import_guard_and_empty_ack(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(replay_mod, "psycopg", None)
    with pytest.raises(ImportError, match="Install psycopg v3"):
        asyncio.run(claim_feedback_from_postgres("postgresql://x", producers=["RG_SOLVER"]))
    with pytest.raises(ImportError, match="Install psycopg v3"):
        asyncio.run(ack_feedback_in_postgres("postgresql://x", [1]))
    with pytest.raises(ImportError, match="Install psycopg v3"):
        asyncio.run(ack_feedback_watermark_in_postgres("postgresql://x", {"RG_SOLVER": 10}))

    assert asyncio.run(ack_feedback_in_postgres("postgresql://x", [])) == 0
    assert asyncio.run(ack_feedback_watermark_in_postgres("postgresql://x", {"RG_SOLVER": 0})) == 0


def test_replay_postgres_claim_and_ack_mocked(monkeypatch: pytest.MonkeyPatch) -> None:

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
        feedback_id=11, target_hash="a" * 64, target_producer="RG_SOLVER", violation_code="V1", witness={"w": 1}
    )
    assert asyncio.run(
        claim_feedback_from_postgres("postgresql://fake", producers=["RG_SOLVER"], mark_consumed=True)
    ) == [expected_row]
    assert asyncio.run(
        claim_feedback_from_postgres(
            "postgresql://fake", producers=["RG_SOLVER"], mark_consumed=False, only_unconsumed=False
        )
    ) == [expected_row]
    assert asyncio.run(ack_feedback_watermark_in_postgres("postgresql://fake", {"RG_SOLVER": 12})) == 2


def test_replay_buffer_priority_eviction_and_curriculum() -> None:
    buf = CounterexampleReplayBuffer(max_negatives=4, max_positives=3, seed=7)
    for idx in range(6):
        buf.add_negative(
            f"neg_{idx}",
            "NON_PERTURBATIVE_YUKAWA" if idx % 2 == 0 else "LEAN4_PROOF_REJECTED",
            {"idx": idx},
            priority=float(idx + 1),
        )
    assert buf.num_negatives == 4
    assert {s.payload["idx"] for s in buf.sample_negatives(4)} == {2, 3, 4, 5}
    assert sum(buf.violation_histogram().values()) == 4
    assert len(buf.sample_negatives(2)) == 2

    cur = CurriculumState(stage=0, max_stage=3)
    promoted = False
    for _ in range(15):
        promoted = cur.update(loss=0.2, pass_rate=0.95) or promoted
    assert promoted and cur.stage >= 1 and cur.difficulty > 0.0


def test_checkpoint_store_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    cur = CurriculumState(stage=1, max_stage=3)
    cstore = ContentAddressedCheckpointStore(tmp_path)
    m1 = nn.Sequential(nn.Linear(4, 8, dtype=torch.float64), nn.SiLU(), nn.Linear(8, 2, dtype=torch.float64))
    man1 = cstore.save(
        m1, model_family="unit_net", producer_module="bridge_opt", step=5,
        metrics={"loss": 0.12}, curriculum=cur, arch_config={"hidden": 8},
    )
    man2 = cstore.save(
        m1, model_family="unit_net", producer_module="bridge_opt", step=5,
        metrics={"loss": 0.12}, curriculum=cur, arch_config={"hidden": 8},
    )
    assert (not man1.already_existed) and man2.already_existed
    assert man1.checkpoint_hash == man2.checkpoint_hash
    assert man1.model_version_tag == f"unit_net@{man1.checkpoint_hash[:8]}"
    assert cstore.get_latest_hash("unit_net") == man1.checkpoint_hash

    m2 = nn.Sequential(nn.Linear(4, 8, dtype=torch.float64), nn.SiLU(), nn.Linear(8, 2, dtype=torch.float64))
    cstore.load_into(m2, man1.checkpoint_hash, verify_hash=True)
    for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
        assert torch.equal(p1, p2)

    pt_path = cstore.root / man1.rel_path
    bundle = torch.load(pt_path, map_location="cpu", weights_only=True)
    bundle["state_dict"]["0.weight"][0, 0] += 1e-4
    torch.save(bundle, pt_path)
    with pytest.raises(CheckpointIntegrityError, match="hash mismatch"):
        cstore.load_into(m2, man1.checkpoint_hash, verify_hash=True)


def test_checkpoint_metadata_tamper_and_state_dict_hashing(tmp_path: Path) -> None:
    buf = CounterexampleReplayBuffer(seed=42)
    for i in range(10):
        buf.add_negative(f"n{i}", "HIGH_CHI2_FIT", {"i": i}, priority=float(i + 1))
    draw = buf.sample_negatives(6)
    assert len(draw) == 6 and len({s.sample_id for s in draw}) == 6

    cs = ContentAddressedCheckpointStore(tmp_path / "ckpts")
    man = cs.save(nn.Linear(2, 2), model_family="valid_net", producer_module="bridge_opt", step=1)
    mp = cs.root / Path(man.rel_path).with_suffix(".meta.json")
    mp.write_text(mp.read_text().replace(man.model_version_tag, "forged@00000000"), encoding="utf-8")
    with pytest.raises(CheckpointIntegrityError, match="metadata|version|hash|tamper|corrupt"):
        cs.load_into(nn.Linear(2, 2), man.checkpoint_hash)

    assert hash_state_dict({"w": torch.tensor([0.0, 1.0], dtype=torch.float64)}, model_family="t") == (
        hash_state_dict({"w": torch.tensor([-0.0, 1.0], dtype=torch.float64)}, model_family="t")
    )
    with pytest.raises(ValueError, match="Non-finite values in checkpoint tensor"):
        hash_state_dict({"w": torch.tensor([float("nan")], dtype=torch.float64)}, model_family="t")


def test_base_training_generator_and_witness_formatting() -> None:
    class _DummyGen(BaseTrainingGenerator[int]):
        def sample_synthetic(self, batch_size: int, *, difficulty: float | None = None) -> list[int]:
            return list(range(batch_size))

        def ingest_verified_blobs(self, blob_store: Any, *, limit: int = 64) -> int:
            return 0

        def format_counterexample(self, row: CounterexampleRow) -> dict[str, Any] | None:
            return None

        def decode_positive_replay(self, sample: Any) -> int:
            return 0

    with pytest.raises(ValueError, match="Invalid"):
        _DummyGen(model_family="../escape", producer_modules=("bridge_opt",))
    dg = _DummyGen(model_family="ok_gen", producer_modules=("bridge_opt",))
    dg.replay.add_negative("x", "HIGH_CHI2_FIT", {})
    mb0 = dg.mix_batch(0)
    assert mb0.synthetic == [] and mb0.counterexamples == []

    cl_gen = CliffordRealFormGenerator(device=torch.device("cpu"))
    fmt_cl = cl_gen.format_counterexample(
        CounterexampleRow(
            feedback_id=1, target_hash="a" * 64, target_producer="clifford_gatr",
            violation_code="NON_COMPACT_REAL_FORM",
            witness={
                "discovered_killing_signature": [2, 1, 0],
                "failures": [{"violation": "NON_COMPACT_REAL_FORM", "policy": "compact", "discovered_signature": [2, 1, 0]}],
            },
        )
    )
    assert fmt_cl is not None and fmt_cl["signature"] == [3, 0]

    ex = DifferentiableSpin10MassExtractor(Spin10YukawaBasis(device=torch.device("cpu")))
    yk_gen = Spin10YukawaForwardGenerator(ex, mode="M1_10_126", include_type_ii=False)
    fmt_yk = yk_gen.format_counterexample(
        CounterexampleRow(
            feedback_id=2, target_hash="b" * 64, target_producer="rg_generator",
            violation_code="RG_MZ_CHI2_TOO_HIGH", witness={"ordering": "NO"},
        )
    )
    assert fmt_yk is not None
    tgt_c = encode_gut_target_condition(GUTTargetBenchmarks.nufit60("NO"), include_type_ii=False).numpy()
    np.testing.assert_allclose(fmt_yk["condition"], tgt_c, rtol=0.0, atol=1e-12)


def test_replay_buffer_json_roundtrip_and_sindy_unlabeled_blob(tmp_path: Path) -> None:
    from intertwiner.off_blackboard_store import LocalArtifactStore
    from intertwiner.rg_beta_generator import JetSpaceSample
    from intertwiner.sindy_training_generator import SINDyTrajectoryGenerator

    buf = CounterexampleReplayBuffer(max_negatives=4, max_positives=4, seed=11)
    buf.add_negative("fb:1:aaaa", "HIGH_CHI2_FIT", {"v": [1.0, 2.0]}, priority=2.5)
    buf.add_negative("fb:2:bbbb", "INVARIANT_DRIFT_EXCEEDED", {"v": [3.0, 4.0]}, priority=3.0)
    buf.add_positive("blob:cccc", {"x": 42}, priority=1.5)

    replay_path = tmp_path / "replay" / "unit.json"
    buf.save_json(replay_path)

    restored = CounterexampleReplayBuffer(max_negatives=4, max_positives=4, seed=11)
    loaded = restored.load_json(replay_path)
    assert loaded == {"negatives_loaded": 2, "positives_loaded": 1}
    assert restored.num_negatives == 2 and restored.num_positives == 1
    assert restored.violation_histogram() == {"HIGH_CHI2_FIT": 1, "INVARIANT_DRIFT_EXCEEDED": 1}
    assert {s.sample_id for s in restored.sample_negatives(4)} == {"fb:1:aaaa", "fb:2:bbbb"}
    assert [s.sample_id for s in restored.sample_positives(4)] == ["blob:cccc"]

    # Non-finite payload values must fail strict JSON serialization
    bad_buf = CounterexampleReplayBuffer(seed=3)
    bad_buf.add_negative("bad", "ERR", {"val": float("nan")}, priority=1.0)
    with pytest.raises(ValueError, match="Out of range float values"):
        bad_buf.save_json(tmp_path / "replay" / "bad.json")

    # SINDy blob ingestion without true_intrinsic_dim metadata must mark dim=0 (unlabeled), not 1
    bstore = LocalArtifactStore(tmp_path / "jet_blobs")
    ts = np.linspace(0.0, 1.0, 32)
    traj = [
        JetSpaceSample(
            scale_log_mu=float(t),
            jet_order=1,
            jets={"x": (float(np.cos(t)), float(-np.sin(t))), "y": (float(np.sin(t)), float(np.cos(t)))},
        )
        for t in ts
    ]
    bstore.put_jet_trajectories([traj])
    s_gen = SINDyTrajectoryGenerator(seed=5, device=torch.device("cpu"))
    assert s_gen.ingest_verified_blobs(bstore) == 1
    decoded = s_gen.decode_positive_replay(s_gen.replay.sample_positives(1)[0])
    assert decoded.true_intrinsic_dim == 0


def test_replay_buffer_stratified_positive_sampling() -> None:
    buf = CounterexampleReplayBuffer(
        max_positives=128,
        seed=13,
        positive_stratify_key=lambda s: str(s.payload["stratum"]),
    )
    # Skewed pool: 1 rare sample in stratum A, 20 samples in stratum B
    buf.add_positive("rare_a", {"stratum": "A"}, priority=1.0)
    for idx in range(20):
        buf.add_positive(f"dom_b_{idx}", {"stratum": "B"}, priority=1.0)

    drawn = buf.sample_positives(10)
    assert len(drawn) == 10
    n_a = sum(1 for s in drawn if s.payload["stratum"] == "A")
    n_b = sum(1 for s in drawn if s.payload["stratum"] == "B")
    assert n_a == 5 and n_b == 5

    # Must respect min(k, num_positives) even when k > num_positives across >=2 strata
    tiny = CounterexampleReplayBuffer(
        max_positives=16,
        seed=7,
        positive_stratify_key=lambda s: str(s.payload["stratum"]),
    )
    tiny.add_positive("a1", {"stratum": "A"}, priority=1.0)
    tiny.add_positive("b1", {"stratum": "B"}, priority=1.0)
    assert len(tiny.sample_positives(10)) == 2

    # Single-stratum fallback behaves identically to without-replacement sampling
    single = CounterexampleReplayBuffer(
        max_positives=16,
        seed=7,
        positive_stratify_key=lambda s: str(s.payload["stratum"]),
    )
    single.add_positive("s1", {"stratum": "ONLY"}, priority=1.0)
    single.add_positive("s2", {"stratum": "ONLY"}, priority=2.0)
    out_single = single.sample_positives(5)
    assert {s.sample_id for s in out_single} == {"s1", "s2"}
