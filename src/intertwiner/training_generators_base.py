from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Generic, Literal, TypeVar

import torch
import torch.nn as nn

from intertwiner.blackboard_controller import CounterexampleRow, ProducerName
from intertwiner.off_blackboard_store import LocalArtifactStore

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

SampleT = TypeVar("SampleT")

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MODEL_FAMILY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _validate_sha256_hex(h: str, label: str = "checkpoint_hash") -> str:
    if not isinstance(h, str) or not _SHA256_RE.match(h):
        raise ValueError(f"Invalid {label}: expected 64 lowercase hex chars, got {h!r}.")
    return h


def _validate_model_family(name: str) -> str:
    if not isinstance(name, str) or not _MODEL_FAMILY_RE.match(name) or ".." in name:
        raise ValueError(
            f"Invalid model_family {name!r}: must match ^[A-Za-z0-9][A-Za-z0-9_.-]{{0,127}}$ without '..'."
        )
    return name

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
    violation_code: str | None
    payload: dict[str, Any]
    created_step: int = 0

@dataclass
class CurriculumState:
    stage: int = 0
    max_stage: int = 4
    difficulty: float = 0.0
    steps_completed: int = 0
    steps_in_stage: int = 0
    ema_loss: float | None = None
    ema_pass_rate: float = 0.0
    last_feedback_id: int = 0

    def update(
        self,
        *,
        loss: float,
        pass_rate: float | None = None,
        promote_pass_threshold: float = 0.80,
        min_steps_per_stage: int = 10,
        ema_alpha: float = 0.15,
    ) -> bool:
        """Update EMA stats and advance curriculum stage when pass rate crosses threshold."""
        self.steps_completed += 1
        self.steps_in_stage += 1
        if math.isfinite(loss):
            self.ema_loss = loss if self.ema_loss is None else (
                (1.0 - ema_alpha) * self.ema_loss + ema_alpha * loss
            )
        if pass_rate is not None and math.isfinite(pass_rate):
            self.ema_pass_rate = (1.0 - ema_alpha) * self.ema_pass_rate + ema_alpha * pass_rate

        promoted = False
        if (
            self.stage < self.max_stage
            and self.steps_in_stage >= max(1, int(min_steps_per_stage))
            and self.ema_pass_rate >= promote_pass_threshold
        ):
            self.stage += 1
            self.steps_in_stage = 0
            self.ema_pass_rate = 0.0
            self.difficulty = self.stage / max(1, self.max_stage)
            promoted = True
        else:
            self.difficulty = min(1.0, self.stage / max(1, self.max_stage))
        return promoted

    def restore_from_dict(self, data: dict[str, Any] | None) -> None:
        """Restore curriculum state from a CheckpointManifest.curriculum dictionary."""
        if not data:
            return
        self.stage = int(data.get("stage", self.stage))
        self.max_stage = int(data.get("max_stage", self.max_stage))
        self.difficulty = float(data.get("difficulty", self.stage / max(1, self.max_stage)))
        self.steps_completed = int(data.get("steps_completed", self.steps_completed))
        self.steps_in_stage = int(data.get("steps_in_stage", self.steps_in_stage))
        ema_loss = data.get("ema_loss")
        self.ema_loss = None if ema_loss is None else float(ema_loss)
        self.ema_pass_rate = float(data.get("ema_pass_rate", self.ema_pass_rate))
        self.last_feedback_id = int(data.get("last_feedback_id", self.last_feedback_id))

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

# =============================================================================
# 3. Content-Addressed Model Checkpoint Store (Outside PostgreSQL)
# =============================================================================

def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")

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
    arch_config: dict[str, Any] | None = None,
) -> str:
    """
    Deterministic SHA-256 over canonical little-endian tensor bytes + architecture
    metadata (immune to PyTorch ZIP container timestamps or GPU/CPU device tags).
    Supports all standard dtypes including bfloat16.
    """
    h = hashlib.sha256()
    h.update(f"ckpt:v1:{model_family}:".encode("ascii"))
    cfg_b = _canonical_json_bytes(arch_config or {})
    h.update(len(cfg_b).to_bytes(8, "little"))
    h.update(cfg_b)

    for key in sorted(state_dict.keys()):
        t = state_dict[key].detach().cpu().contiguous()
        if t.is_floating_point():
            if not torch.isfinite(t).all():
                raise ValueError(
                    f"Non-finite values in checkpoint tensor {key!r} cannot be hashed or saved."
                )
            if bool((t == 0).any()):
                t = torch.where(t == 0, torch.zeros_like(t), t)
        elif t.is_complex():
            if not (torch.isfinite(t.real).all() and torch.isfinite(t.imag).all()):
                raise ValueError(
                    f"Non-finite complex values in checkpoint tensor {key!r} cannot be hashed or saved."
                )
            re_t = torch.where(t.real == 0, torch.zeros_like(t.real), t.real)
            im_t = torch.where(t.imag == 0, torch.zeros_like(t.imag), t.imag)
            t = torch.complex(re_t, im_t)
        if t.dtype == torch.bfloat16:
            arr = t.view(torch.uint16).numpy()
            dtype_str = "bfloat16"
        else:
            arr = t.numpy()
            dtype_str = str(arr.dtype)
        # Normalize endianness to explicit little-endian for cross-host hash stability
        if arr.dtype.byteorder == ">" or (arr.dtype.byteorder == "=" and sys.byteorder == "big"):
            arr = arr.byteswap().view(arr.dtype.newbyteorder("<"))
        key_b = key.encode("utf-8")
        dtype_b = dtype_str.encode("ascii")
        shape_b = _canonical_json_bytes(list(arr.shape))
        raw_b = arr.tobytes()
        for part in (key_b, dtype_b, shape_b, raw_b):
            h.update(len(part).to_bytes(8, "little"))
            h.update(part)
    return h.hexdigest()

class ContentAddressedCheckpointStore:
    """
    Sharded SHA-256 checkpoint store keeping neural weights off PostgreSQL while
    exposing compact `model_version_tag = "<model_family>@<hash[:8]>"` strings
    for `blackboard_artifacts.model_version` provenance.
    """

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir).resolve()
        self.ckpt_dir = (self.root / "checkpoints").resolve()
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _ensure_within_root(self, path: Path) -> Path:
        resolved = path.resolve()
        if not resolved.is_relative_to(self.root):
            raise ValueError(f"Path {path} escapes checkpoint store root {self.root}.")
        return resolved

    def _shard(self, h: str) -> Path:
        h = _validate_sha256_hex(h)
        return self._ensure_within_root(self.ckpt_dir / h[:2] / h[2:4])

    def _pt_path(self, h: str) -> Path:
        h = _validate_sha256_hex(h)
        return self._ensure_within_root(self._shard(h) / f"{h}.pt")

    def _meta_path(self, h: str) -> Path:
        h = _validate_sha256_hex(h)
        return self._ensure_within_root(self._shard(h) / f"{h}.meta.json")

    def _latest_path(self, model_family: str) -> Path:
        model_family = _validate_model_family(model_family)
        return self._ensure_within_root(self.ckpt_dir / f"latest_{model_family}.json")

    def load_metadata(self, checkpoint_hash: str) -> dict[str, Any]:
        """Load the JSON metadata sidecar for `checkpoint_hash`."""
        meta_path = self._meta_path(checkpoint_hash)
        if not meta_path.is_file():
            raise FileNotFoundError(f"Checkpoint metadata {checkpoint_hash} not found in {self.ckpt_dir}")
        data: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        return data

    def save(
        self,
        model: nn.Module,
        *,
        model_family: str,
        producer_module: ProducerName,
        step: int,
        metrics: dict[str, float] | None = None,
        curriculum: CurriculumState | None = None,
        arch_config: dict[str, Any] | None = None,
        update_latest: bool = True,
    ) -> CheckpointManifest:
        model_family = _validate_model_family(model_family)
        sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        c_hash = hash_state_dict(sd_cpu, model_family=model_family, arch_config=arch_config)
        tag = f"{model_family}@{c_hash[:8]}"
        pt_path = self._pt_path(c_hash)
        meta_path = self._meta_path(c_hash)
        already = pt_path.is_file() and meta_path.is_file()

        if not pt_path.is_file():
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
        clean_metrics: dict[str, float] = {}
        for k, v in (metrics or {}).items():
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Checkpoint metric {k!r} must be finite, got {fv!r}.")
            clean_metrics[k] = fv

        manifest = CheckpointManifest(
            checkpoint_hash=c_hash,
            model_family=model_family,
            producer_module=producer_module,
            model_version_tag=tag,
            step=int(step),
            metrics=clean_metrics,
            curriculum=asdict(curriculum) if curriculum is not None else {},
            rel_path=rel_path,
            byte_size=byte_size,
            already_existed=already,
        )

        # Always keep meta.json in sync with latest step/metrics/curriculum metadata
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
        device: torch.device | None = None,
        verify_hash: bool = True,
    ) -> CheckpointManifest:
        checkpoint_hash = _validate_sha256_hex(checkpoint_hash)
        meta_path = self._meta_path(checkpoint_hash)
        pt_path = self._pt_path(checkpoint_hash)
        if not meta_path.is_file() or not pt_path.is_file():
            raise FileNotFoundError(f"Checkpoint {checkpoint_hash} not found in {self.ckpt_dir}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        bundle = torch.load(pt_path, map_location="cpu", weights_only=True)
        if not isinstance(bundle, dict) or not isinstance(bundle.get("state_dict"), dict):
            raise CheckpointIntegrityError(
                f"Checkpoint bundle {checkpoint_hash} is missing a valid 'state_dict' mapping."
            )
        sd = bundle["state_dict"]

        # Cross-check metadata sidecar against serialized bundle fields
        if meta.get("checkpoint_hash") != checkpoint_hash:
            raise CheckpointIntegrityError(
                f"Metadata hash mismatch: expected {checkpoint_hash}, got {meta.get('checkpoint_hash')!r}"
            )
        expected_tag = f"{meta.get('model_family')}@{checkpoint_hash[:8]}"
        if meta.get("model_version_tag") != expected_tag:
            raise CheckpointIntegrityError(
                f"model_version_tag mismatch: expected {expected_tag!r}, got {meta.get('model_version_tag')!r}"
            )
        if bundle.get("model_family") != meta.get("model_family"):
            raise CheckpointIntegrityError(
                f"Model family mismatch between bundle ({bundle.get('model_family')!r}) "
                f"and meta ({meta.get('model_family')!r})"
            )
        if bundle.get("arch_config", {}) != meta.get("arch_config", {}):
            raise CheckpointIntegrityError("arch_config mismatch between checkpoint bundle and meta.json")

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

    def get_latest_hash(self, model_family: str) -> str | None:
        lp = self._latest_path(model_family)
        if not lp.is_file():
            return None
        return _validate_sha256_hex(str(json.loads(lp.read_text(encoding="utf-8"))["checkpoint_hash"]))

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
        replay_buffer: CounterexampleReplayBuffer | None = None,
        curriculum: CurriculumState | None = None,
        seed: int = 42,
    ) -> None:
        self.model_family = _validate_model_family(model_family)
        self.producer_modules = tuple(producer_modules)
        self.replay = replay_buffer or CounterexampleReplayBuffer(seed=seed)
        self.curriculum = curriculum or CurriculumState()
        self.seed = seed
        self._last_feedback_id: int = 0

    @abstractmethod
    def sample_synthetic(
        self, batch_size: int, *, difficulty: float | None = None
    ) -> list[SampleT]:
        """Generate a batch of fresh exact-physics synthetic training samples."""

    @abstractmethod
    def ingest_verified_blobs(
        self, blob_store: LocalArtifactStore, *, limit: int = 64
    ) -> int:
        """Load verified off-blackboard blobs from LocalArtifactStore into positive replay."""

    @abstractmethod
    def format_counterexample(self, row: CounterexampleRow) -> dict[str, Any] | None:
        """Translate a blackboard CounterexampleRow into a trainer-ready hard-negative payload."""

    @abstractmethod
    def decode_positive_replay(self, sample: ReplaySample) -> SampleT:
        """Convert a positive ReplaySample back into a typed SampleT item."""

    def ingest_feedback(
        self,
        counterexamples: Sequence[CounterexampleRow] = (),
        *,
        blob_store: LocalArtifactStore | None = None,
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
        blob_store: LocalArtifactStore | None = None,
        limit: int = 64,
        after_id: int | None = None,
        mark_consumed: bool = False,
    ) -> dict[str, int]:
        cursor = max(self._last_feedback_id, self.curriculum.last_feedback_id) if after_id is None else int(after_id)
        rows = await claim_feedback_from_postgres(
            dsn,
            producers=self.producer_modules,
            limit=limit,
            after_id=cursor,
            mark_consumed=mark_consumed,
        )
        if rows:
            self._last_feedback_id = max(self._last_feedback_id, *(r.feedback_id for r in rows))
            self.curriculum.last_feedback_id = max(self.curriculum.last_feedback_id, self._last_feedback_id)
        return await asyncio.to_thread(
            self.ingest_feedback, rows, blob_store=blob_store, blob_limit=limit
        )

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
        if batch_size <= 0:
            return MixedBatch(
                synthetic=[],
                verified_positives=[],
                counterexamples=[],
                curriculum_stage=self.curriculum.stage,
                curriculum_difficulty=self.curriculum.difficulty,
            )
        n_pos_replay = min(
            max(0, int(round(batch_size * positive_replay_ratio))),
            self.replay.num_positives,
            max(0, batch_size),
        )
        n_synth = max(0, batch_size - n_pos_replay)
        n_neg = min(
            max(1 if (negative_replay_ratio > 0 and self.replay.num_negatives > 0) else 0,
                int(round(batch_size * negative_replay_ratio))),
            self.replay.num_negatives,
        )

        synth_items = self.sample_synthetic(n_synth, difficulty=self.curriculum.difficulty) if n_synth > 0 else []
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
        for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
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

