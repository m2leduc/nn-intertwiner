from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import sys
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Generic

import torch
import torch.nn as nn

from intertwiner.blackboard_controller import CounterexampleRow, ProducerName
from intertwiner.off_blackboard_store import LocalArtifactStore

try:
    import psycopg as _psycopg_mod
    from psycopg.rows import dict_row as _dict_row_fn

    _psycopg = _psycopg_mod
    _dict_row = _dict_row_fn
except ImportError:
    pass
from .models import (
    CheckpointIntegrityError,
    CheckpointManifest,
    CurriculumState,
    MixedBatch,
    ReplaySample,
    SampleT,
    _validate_model_family,
    _validate_sha256_hex,
)
from .replay import CounterexampleReplayBuffer, claim_feedback_from_postgres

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
