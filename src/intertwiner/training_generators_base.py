from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Generic, Literal, Optional, Sequence, TypeVar

import numpy as np
import torch
import torch.nn as nn

from intertwiner.blackboard_controller import CounterexampleRow, ProducerName
from intertwiner.off_blackboard_store import LocalArtifactStore

try:
    import psycopg  # type: ignore[import-untyped]
    from psycopg.rows import dict_row  # type: ignore[import-untyped]
except ImportError:
    psycopg = None
    dict_row = None

SampleT = TypeVar("SampleT")

# =============================================================================
# 1. Core Replay, Curriculum & Checkpoint Dataclasses
# =============================================================================

class CheckpointIntegrityError(RuntimeError):
    """Raised when a loaded model checkpoint fails SHA-256 verification."""

@dataclass(frozen=True)
class ReplaySample:
    sample_id: str
    source: Literal["synthetic", "verified_blob", "counterexample"]
    priority: float
    violation_code: Optional[str]
    payload: dict[str, Any]
    created_step: int = 0

@dataclass
class CurriculumState:
    stage: int = 0
    max_stage: int = 4
    difficulty: float = 0.0
    steps_completed: int = 0
    ema_loss: Optional[float] = None
    ema_pass_rate: float = 0.0

    def update(
        self,
        *,
        loss: float,
        pass_rate: Optional[float] = None,
        promote_pass_threshold: float = 0.80,
        ema_alpha: float = 0.15,
    ) -> bool:
        """Update EMA stats and advance curriculum stage when pass rate crosses threshold."""
        self.steps_completed += 1
        if math.isfinite(loss):
            self.ema_loss = loss if self.ema_loss is None else (
                (1.0 - ema_alpha) * self.ema_loss + ema_alpha * loss
            )
        if pass_rate is not None and math.isfinite(pass_rate):
            self.ema_pass_rate = (1.0 - ema_alpha) * self.ema_pass_rate + ema_alpha * pass_rate

        promoted = False
        if (
            self.stage < self.max_stage
            and self.steps_completed >= 10 * (self.stage + 1)
            and self.ema_pass_rate >= promote_pass_threshold
        ):
            self.stage += 1
            self.difficulty = self.stage / max(1, self.max_stage)
            promoted = True
        else:
            self.difficulty = min(1.0, self.stage / max(1, self.max_stage))
        return promoted

    def restore_from_dict(self, data: Optional[dict[str, Any]]) -> None:
        """Restore curriculum state from a CheckpointManifest.curriculum dictionary."""
        if not data:
            return
        self.stage = int(data.get("stage", self.stage))
        self.max_stage = int(data.get("max_stage", self.max_stage))
        self.difficulty = float(data.get("difficulty", self.stage / max(1, self.max_stage)))
        self.steps_completed = int(data.get("steps_completed", self.steps_completed))
        ema_loss = data.get("ema_loss")
        self.ema_loss = None if ema_loss is None else float(ema_loss)
        self.ema_pass_rate = float(data.get("ema_pass_rate", self.ema_pass_rate))

@dataclass(frozen=True)
class MixedBatch(Generic[SampleT]):
    synthetic: list[SampleT]
    verified_positives: list[SampleT]
    counterexamples: list[ReplaySample]
    curriculum_stage: int
    curriculum_difficulty: float

    @property
    def total_positive_count(self) -> int:
        return len(self.synthetic) + len(self.verified_positives)

@dataclass(frozen=True)
class CheckpointManifest:
    checkpoint_hash: str
    model_family: str
    producer_module: ProducerName
    model_version_tag: str
    step: int
    metrics: dict[str, float]
    curriculum: dict[str, Any]
    rel_path: str
    byte_size: int
    already_existed: bool

# =============================================================================
# 2. Prioritized Counterexample & Verified-Blob Replay Buffer
# =============================================================================

DEFAULT_VIOLATION_PRIORITIES: dict[str, float] = {
    "NON_COMPACT_REAL_FORM": 3.0,
    "JACOBI_IDENTITY_FAILED": 3.0,
    "BOUNDARY_SQUARED_NONZERO": 3.0,
    "LEAN4_PROOF_REJECTED": 3.0,
    "NON_PERTURBATIVE_YUKAWA": 2.5,
    "PROTON_DECAY_SUPER_K_EXCLUDED": 2.5,
    "LEPTOGENESIS_WRONG_BARYON_SIGN": 2.5,
    "LEPTOGENESIS_INSUFFICIENT_ETA_B": 2.0,
    "COSMO_DESI_SUM_MNU_EXCEEDED": 2.0,
    "COSMO_KAMLAND_ZEN_MBB_EXCLUDED": 2.0,
    "INVARIANT_DRIFT_EXCEEDED": 2.0,
    "RG_HIGGS_INSTABILITY": 1.8,
    "RG_LANDAU_POLE_HIT": 2.2,
    "HIGH_CHI2_FIT": 1.5,
}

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
        priority: Optional[float] = None,
    ) -> None:
        self._step_counter += 1
        prio = float(priority if priority is not None else DEFAULT_VIOLATION_PRIORITIES.get(violation_code, 1.5))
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
        self._positives[sample_id] = ReplaySample(
            sample_id=sample_id,
            source="verified_blob",
            priority=max(1e-3, float(priority)),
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

    def sample_negatives(self, k: int) -> list[ReplaySample]:
        if k <= 0 or not self._negatives:
            return []
        pool = list(self._negatives.values())
        weights = [s.priority for s in pool]
        return self.rng.choices(pool, weights=weights, k=min(k, len(pool)))

    def sample_positives(self, k: int) -> list[ReplaySample]:
        if k <= 0 or not self._positives:
            return []
        pool = list(self._positives.values())
        weights = [s.priority for s in pool]
        return self.rng.choices(pool, weights=weights, k=min(k, len(pool)))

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
) -> list[CounterexampleRow]:
    """Atomically claim unconsumed counterexample_feedback rows for background training."""
    if psycopg is None or dict_row is None:
        raise ImportError("Install psycopg v3 (`pip install 'psycopg[binary]'`) for PostgreSQL replay.")

    async with await psycopg.AsyncConnection.connect(dsn) as conn:
        async with conn.transaction():
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """
                    WITH batch AS (
                        SELECT feedback_id
                          FROM counterexample_feedback
                         WHERE NOT consumed_by_training
                           AND target_producer = ANY(%s::producer_module_enum[])
                         ORDER BY created_at ASC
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
                    (list(producers), limit),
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

# =============================================================================
# 3. Content-Addressed Model Checkpoint Store (Outside PostgreSQL)
# =============================================================================

def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")

def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".tmp_{uuid.uuid4().hex}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

def hash_state_dict(
    state_dict: dict[str, torch.Tensor],
    *,
    model_family: str,
    arch_config: Optional[dict[str, Any]] = None,
) -> str:
    """
    Deterministic SHA-256 over canonical little-endian tensor bytes + architecture
    metadata (immune to PyTorch ZIP container timestamps or GPU/CPU device tags).
    """
    h = hashlib.sha256()
    h.update(f"ckpt:v1:{model_family}:".encode("ascii"))
    cfg_b = _canonical_json_bytes(arch_config or {})
    h.update(len(cfg_b).to_bytes(8, "little"))
    h.update(cfg_b)

    for key in sorted(state_dict.keys()):
        t = state_dict[key].detach().cpu().contiguous()
        arr = t.numpy()
        # Normalize endianness to explicit little-endian for cross-host hash stability
        if arr.dtype.byteorder == ">":
            arr = arr.byteswap().view(arr.dtype.newbyteorder("<"))
        key_b = key.encode("utf-8")
        dtype_b = str(arr.dtype).encode("ascii")
        shape_b = _canonical_json_bytes(list(arr.shape))
        raw_b = arr.tobytes()
        for part in (key_b, dtype_b, shape_b, raw_b):
            h.update(len(part).to_bytes(8, "little"))
            h.update(part)
    return h.hexdigest()

class ContentAddressedCheckpointStore:
    """
    Sharded SHA-256 checkpoint store keeping neural weights off PostgreSQL while
    exposing compact `model_version_tag = "@"` strings
    for `blackboard_artifacts.model_version` provenance.
    """

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir).resolve()
        self.ckpt_dir = self.root / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _shard(self, h: str) -> Path:
        return self.ckpt_dir / h[:2] / h[2:4]

    def _pt_path(self, h: str) -> Path:
        return self._shard(h) / f"{h}.pt"

    def _meta_path(self, h: str) -> Path:
        return self._shard(h) / f"{h}.meta.json"

    def _latest_path(self, model_family: str) -> Path:
        return self.ckpt_dir / f"latest_{model_family}.json"

    def save(
        self,
        model: nn.Module,
        *,
        model_family: str,
        producer_module: ProducerName,
        step: int,
        metrics: Optional[dict[str, float]] = None,
        curriculum: Optional[CurriculumState] = None,
        arch_config: Optional[dict[str, Any]] = None,
        update_latest: bool = True,
    ) -> CheckpointManifest:
        sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        c_hash = hash_state_dict(sd_cpu, model_family=model_family, arch_config=arch_config)
        tag = f"{model_family}@{c_hash[:8]}"
        pt_path = self._pt_path(c_hash)
        meta_path = self._meta_path(c_hash)
        already = pt_path.is_file() and meta_path.is_file()

        if not already:
            pt_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = pt_path.parent / f".tmp_{uuid.uuid4().hex}.pt"
            try:
                with open(tmp, "wb") as fh:
                    torch.save(
                        {
                            "state_dict": sd_cpu,
                            "model_family": model_family,
                            "arch_config": arch_config or {},
                        },
                        fh,
                    )
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, pt_path)
            except Exception:
                tmp.unlink(missing_ok=True)
                raise

        rel_path = pt_path.relative_to(self.root).as_posix()
        byte_size = pt_path.stat().st_size
        manifest = CheckpointManifest(
            checkpoint_hash=c_hash,
            model_family=model_family,
            producer_module=producer_module,
            model_version_tag=tag,
            step=int(step),
            metrics={k: float(v) for k, v in (metrics or {}).items()},
            curriculum=asdict(curriculum) if curriculum is not None else {},
            rel_path=rel_path,
            byte_size=byte_size,
            already_existed=already,
        )

        if not already:
            meta_payload = {
                **asdict(manifest),
                "arch_config": arch_config or {},
                "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            _atomic_write_bytes(meta_path, _canonical_json_bytes(meta_payload))

        if update_latest:
            _atomic_write_bytes(
                self._latest_path(model_family),
                _canonical_json_bytes({"checkpoint_hash": c_hash, "model_version_tag": tag, "step": int(step)}),
            )

        return manifest

    def load_into(
        self,
        model: nn.Module,
        checkpoint_hash: str,
        *,
        device: Optional[torch.device] = None,
        verify_hash: bool = True,
    ) -> CheckpointManifest:
        meta_path = self._meta_path(checkpoint_hash)
        pt_path = self._pt_path(checkpoint_hash)
        if not meta_path.is_file() or not pt_path.is_file():
            raise FileNotFoundError(f"Checkpoint {checkpoint_hash} not found in {self.ckpt_dir}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        bundle = torch.load(pt_path, map_location="cpu", weights_only=True)
        sd = bundle["state_dict"]

        if verify_hash:
            recomputed = hash_state_dict(
                sd,
                model_family=meta["model_family"],
                arch_config=meta.get("arch_config", {}),
            )
            if recomputed != checkpoint_hash:
                raise CheckpointIntegrityError(
                    f"Checkpoint hash mismatch: expected {checkpoint_hash}, got {recomputed}"
                )

        model.load_state_dict(sd, strict=True)
        if device is not None:
            model.to(device)

        return CheckpointManifest(
            checkpoint_hash=meta["checkpoint_hash"],
            model_family=meta["model_family"],
            producer_module=meta["producer_module"],
            model_version_tag=meta["model_version_tag"],
            step=int(meta["step"]),
            metrics=dict(meta.get("metrics", {})),
            curriculum=dict(meta.get("curriculum", {})),
            rel_path=meta["rel_path"],
            byte_size=int(meta["byte_size"]),
            already_existed=True,
        )

    def get_latest_hash(self, model_family: str) -> Optional[str]:
        lp = self._latest_path(model_family)
        if not lp.is_file():
            return None
        return str(json.loads(lp.read_text(encoding="utf-8"))["checkpoint_hash"])

# =============================================================================
# 4. Shared BaseTrainingGenerator ABC
# =============================================================================

class BaseTrainingGenerator(ABC, Generic[SampleT]):
    """
    Unified contract shared by all three model-family training generators:
      1. Clifford / Spin(10) Yukawa (`clifford_gatr`, `bridge_opt`)
      2. Equivariant Simplicial / QEC Tanner GNN (`equivariant_gnn`)
      3. Jet-Space SINDy / AI Poincare (`jet_sindy`)
    """

    def __init__(
        self,
        *,
        model_family: str,
        producer_modules: Sequence[ProducerName],
        replay_buffer: Optional[CounterexampleReplayBuffer] = None,
        curriculum: Optional[CurriculumState] = None,
        seed: int = 42,
    ) -> None:
        self.model_family = model_family
        self.producer_modules = tuple(producer_modules)
        self.replay = replay_buffer or CounterexampleReplayBuffer(seed=seed)
        self.curriculum = curriculum or CurriculumState()
        self.seed = seed

    @abstractmethod
    def sample_synthetic(
        self, batch_size: int, *, difficulty: Optional[float] = None
    ) -> list[SampleT]:
        """Generate a batch of fresh exact-physics synthetic training samples."""

    @abstractmethod
    def ingest_verified_blobs(
        self, blob_store: LocalArtifactStore, *, limit: int = 64
    ) -> int:
        """Load verified off-blackboard blobs from LocalArtifactStore into positive replay."""

    @abstractmethod
    def format_counterexample(self, row: CounterexampleRow) -> Optional[dict[str, Any]]:
        """Translate a blackboard CounterexampleRow into a trainer-ready hard-negative payload."""

    @abstractmethod
    def decode_positive_replay(self, sample: ReplaySample) -> SampleT:
        """Convert a positive ReplaySample back into a typed SampleT item."""

    def ingest_feedback(
        self,
        counterexamples: Sequence[CounterexampleRow] = (),
        *,
        blob_store: Optional[LocalArtifactStore] = None,
        blob_limit: int = 64,
    ) -> dict[str, int]:
        """Ingest counterexample witnesses and optional verified blobs into replay memory."""
        n_neg = 0
        for row in counterexamples:
            formatted = self.format_counterexample(row)
            if formatted is None:
                continue
            self.replay.add_negative(
                sample_id=f"fb:{row.feedback_id}:{row.target_hash[:12]}",
                violation_code=row.violation_code,
                payload=formatted,
            )
            n_neg += 1

        n_pos = self.ingest_verified_blobs(blob_store, limit=blob_limit) if blob_store is not None else 0
        return {"negatives_ingested": n_neg, "positives_ingested": n_pos}

    async def ingest_postgres_feedback(
        self,
        dsn: str,
        *,
        blob_store: Optional[LocalArtifactStore] = None,
        limit: int = 64,
    ) -> dict[str, int]:
        rows = await claim_feedback_from_postgres(dsn, producers=self.producer_modules, limit=limit)
        return self.ingest_feedback(rows, blob_store=blob_store, blob_limit=limit)

    def mix_batch(
        self,
        batch_size: int,
        *,
        negative_replay_ratio: float = 0.25,
        positive_replay_ratio: float = 0.15,
    ) -> MixedBatch[SampleT]:
        """
        Assemble a mixed training batch combining fresh synthetic physics curricula,
        verified positive replay blobs, and prioritized counterexample hard negatives.
        """
        n_pos_replay = min(
            int(round(batch_size * positive_replay_ratio)),
            self.replay.num_positives,
        )
        n_synth = max(1, batch_size - n_pos_replay)
        n_neg = min(
            max(1 if (negative_replay_ratio > 0 and self.replay.num_negatives > 0) else 0,
                int(round(batch_size * negative_replay_ratio))),
            self.replay.num_negatives,
        )

        synth_items = self.sample_synthetic(n_synth, difficulty=self.curriculum.difficulty)
        pos_items = [self.decode_positive_replay(s) for s in self.replay.sample_positives(n_pos_replay)]
        neg_items = self.replay.sample_negatives(n_neg)

        return MixedBatch(
            synthetic=synth_items,
            verified_positives=pos_items,
            counterexamples=neg_items,
            curriculum_stage=self.curriculum.stage,
            curriculum_difficulty=self.curriculum.difficulty,
        )

# =============================================================================
# 5. Self-Test: Replay Buffer, Curriculum Promotion & Content-Addressed Checkpoints
# =============================================================================

if __name__ == "__main__":
    import tempfile

    # 1. Replay buffer priority & deduplication
    buf = CounterexampleReplayBuffer(max_negatives=4, seed=7)
    for i in range(6):
        buf.add_negative(f"n{i}", "NON_PERTURBATIVE_YUKAWA", {"idx": i}, priority=float(i + 1))
    assert buf.num_negatives == 4
    assert {s.payload["idx"] for s in buf._negatives.values()} == {2, 3, 4, 5}

    # 2. Content-addressed checkpointing determinism & tamper detection
    with tempfile.TemporaryDirectory(prefix="intertwiner_ckpt_test_") as tmpdir:
        cstore = ContentAddressedCheckpointStore(tmpdir)
        m1 = nn.Sequential(nn.Linear(4, 8, dtype=torch.float64), nn.SiLU(), nn.Linear(8, 2, dtype=torch.float64))
        cur = CurriculumState(stage=1, difficulty=0.25, steps_completed=12, ema_loss=0.42, ema_pass_rate=0.85)

        man1 = cstore.save(
            m1, model_family="test_net", producer_module="bridge_opt",
            step=10, metrics={"loss": 0.42}, curriculum=cur, arch_config={"h": 8},
        )
        man2 = cstore.save(
            m1, model_family="test_net", producer_module="bridge_opt",
            step=10, metrics={"loss": 0.42}, curriculum=cur, arch_config={"h": 8},
        )
        assert (not man1.already_existed) and man2.already_existed
        assert man1.checkpoint_hash == man2.checkpoint_hash
        assert cstore.get_latest_hash("test_net") == man1.checkpoint_hash

        m2 = nn.Sequential(nn.Linear(4, 8, dtype=torch.float64), nn.SiLU(), nn.Linear(8, 2, dtype=torch.float64))
        cstore.load_into(m2, man1.checkpoint_hash, verify_hash=True)
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            assert torch.equal(p1, p2)

        # Tamper with saved tensor and verify CheckpointIntegrityError fires
        pt_file = cstore.root / man1.rel_path
        raw = torch.load(pt_file, map_location="cpu", weights_only=True)
        raw["state_dict"]["0.weight"][0, 0] += 1e-4
        torch.save(raw, pt_file)
        caught = False
        try:
            cstore.load_into(m2, man1.checkpoint_hash, verify_hash=True)
        except CheckpointIntegrityError:
            caught = True
        assert caught
        print(f"[PASS] Base replay buffer & SHA-256 checkpoint store verified ({man1.model_version_tag}).")

