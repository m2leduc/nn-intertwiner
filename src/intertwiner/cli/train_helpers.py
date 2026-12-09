from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

    from intertwiner.off_blackboard_store import LocalArtifactStore
    from intertwiner.training_generators_base import (
        BaseTrainingGenerator,
        CheckpointManifest,
        ContentAddressedCheckpointStore,
        CurriculumState,
    )

ModuleT = TypeVar("ModuleT", bound="nn.Module")

_fcntl: Any = None
try:
    import fcntl as _fcntl_mod

    _fcntl = _fcntl_mod
except ImportError:
    pass

logger = logging.getLogger(__name__)

_FEEDBACK_CURSORS_FILENAME = "feedback_cursors.json"

def _load_feedback_cursors(ckpt_dir: str | Path) -> dict[str, int]:
    path = Path(ckpt_dir) / _FEEDBACK_CURSORS_FILENAME
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to load persisted feedback cursors from %s: %s", path, exc)
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, int] = {}
    for k, v in raw.items():
        if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            out[k] = v
    return out

def _save_feedback_cursors(ckpt_dir: str | Path, cursors: dict[str, int]) -> None:
    root = Path(ckpt_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / _FEEDBACK_CURSORS_FILENAME
    lock_path = root / f".{_FEEDBACK_CURSORS_FILENAME}.lock"
    with open(lock_path, "a+", encoding="utf-8") as lock_fh:
        if _fcntl is not None:
            _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_EX)
        try:
            # Merge monotonically with on-disk cursors so concurrent trainers never clobber each other
            merged = _load_feedback_cursors(root)
            for k, v in cursors.items():
                merged[k] = max(merged.get(k, 0), int(v))
            tmp_path = root / f".{_FEEDBACK_CURSORS_FILENAME}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
            try:
                with open(tmp_path, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(merged, indent=2, sort_keys=True, allow_nan=False) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_path, path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
            cursors.update(merged)
        finally:
            if _fcntl is not None:
                _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_UN)

async def _ingest_replay_sources(
    gen: BaseTrainingGenerator[Any],
    *,
    dsn: str | None,
    blob_store: LocalArtifactStore | None,
    limit: int,
    after_id: int = 0,
    mark_consumed: bool = False,
) -> tuple[dict[str, int], int]:
    """
    Ingest counterexample feedback and verified blobs without stealing rows from
    other model families (defaults to non-destructive per-family cursor replay).
    """
    if dsn is not None:
        # Keep disk blob I/O off the asyncio event loop by passing blob_store=None here
        # and running sync blob ingestion separately via asyncio.to_thread.
        stats = await gen.ingest_postgres_feedback(
            dsn,
            blob_store=None,
            limit=limit,
            after_id=after_id,
            mark_consumed=mark_consumed,
        )
        new_cursor = max(after_id, int(getattr(gen, "_last_feedback_id", after_id)))
        if blob_store is not None:
            blob_stats = await asyncio.to_thread(
                gen.ingest_feedback, (), blob_store=blob_store, blob_limit=limit
            )
            stats = {
                "negatives_ingested": int(stats.get("negatives_ingested", 0))
                + int(blob_stats.get("negatives_ingested", 0)),
                "positives_ingested": int(stats.get("positives_ingested", 0))
                + int(blob_stats.get("positives_ingested", 0)),
            }
        return stats, new_cursor
    if blob_store is not None:
        stats = await asyncio.to_thread(gen.ingest_feedback, (), blob_store=blob_store, blob_limit=limit)
        return stats, after_id
    return {"negatives_ingested": 0, "positives_ingested": 0}, after_id

def _restore_best_curriculum(curriculum: CurriculumState, dicts: Sequence[dict[str, Any]]) -> None:
    """Restore the most advanced curriculum state across dual-model checkpoints without clobbering."""
    valid = [d for d in dicts if isinstance(d, dict) and d]
    if not valid:
        return
    best = max(
        valid,
        key=lambda d: (int(d.get("stage", 0)), float(d.get("difficulty", 0.0)), int(d.get("steps_in_stage", 0))),
    )
    curriculum.restore_from_dict(best)

def _try_load_resume_checkpoint(
    ckpt_store: ContentAddressedCheckpointStore,
    model_family: str,
    build_model: Callable[[dict[str, Any]], ModuleT | None],
    *,
    device: torch.device | None,
) -> tuple[ModuleT | None, CheckpointManifest | None]:
    """
    Attempt to resume the latest checkpoint for `model_family`.
    `build_model(arch_config)` returns an instantiated `nn.Module` or `None` if incompatible.
    Re-raises `CheckpointIntegrityError` on tampered/corrupted checkpoints, and falls back
    to `(None, None)` on `RuntimeError` from legacy `state_dict` shape/key mismatches.
    """
    from intertwiner.training_generators_base import CheckpointIntegrityError

    ckpt_hash = ckpt_store.get_latest_hash(model_family)
    if ckpt_hash is None:
        return None, None
    meta = ckpt_store.load_metadata(ckpt_hash)
    arch = meta.get("arch_config", {})
    model = build_model(arch)
    if model is None:
        return None, None
    try:
        manifest = ckpt_store.load_into(model, ckpt_hash, device=device, verify_hash=True)
        return model, manifest
    except CheckpointIntegrityError:
        raise
    except RuntimeError as exc:
        logger.warning(
            "Skipping incompatible %s checkpoint %s (%s); re-initializing.",
            model_family,
            ckpt_hash[:12],
            exc,
        )
        return None, None


async def _ack_feedback_watermarks(
    dsn: str,
    cursors: dict[str, int],
    yukawa_cursor_key: str,
) -> None:
    from intertwiner.blackboard_controller import ProducerName
    from intertwiner.training_generators_base import ack_feedback_watermark_in_postgres

    yukawa_keys = tuple(sorted(k for k in cursors if k.startswith("yukawa_flow_"))) or (
        yukawa_cursor_key,
    )
    producer_families: dict[ProducerName, tuple[str, ...]] = {
        "clifford_gatr": ("clifford",),
        "bridge_opt": ("clifford", *yukawa_keys),
        "rg_generator": (*yukawa_keys, "sindy"),
        "equivariant_gnn": ("su2_gnn", "qec_bp"),
        "jet_sindy": ("su2_gnn", "sindy"),
    }
    watermarks: dict[ProducerName, int] = {}
    for prod, sharing_fams in producer_families.items():
        if all(cursors.get(sf, 0) > 0 for sf in sharing_fams):
            watermarks[prod] = min(cursors[sf] for sf in sharing_fams)
    if watermarks:
        try:
            await ack_feedback_watermark_in_postgres(dsn, watermarks)
        except Exception as exc:
            logger.warning("Failed to acknowledge counterexample feedback watermarks: %s", exc)

