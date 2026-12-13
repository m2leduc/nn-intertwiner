from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from intertwiner._contracts import ProducerName
from intertwiner._shared import atomic_write_text, get_pg_error_cls, load_json_file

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
_FEEDBACK_CURSOR_TS_FILENAME = "feedback_cursor_timestamps.json"
_REPLAY_DIRNAME = "replay"
_SAFE_REPLAY_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
DEFAULT_STALE_CURSOR_TTL_SEC = 86400.0


def _load_feedback_cursors(ckpt_dir: str | Path) -> dict[str, int]:
    path = Path(ckpt_dir) / _FEEDBACK_CURSORS_FILENAME
    if not path.exists():
        return {}
    try:
        raw = load_json_file(path)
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


def _load_feedback_cursor_timestamps(ckpt_dir: str | Path) -> dict[str, float]:
    path = Path(ckpt_dir) / _FEEDBACK_CURSOR_TS_FILENAME
    if not path.exists():
        return {}
    try:
        raw = load_json_file(path)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to load cursor timestamps from %s: %s", path, exc)
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, float] = {}
    for k, v in raw.items():
        if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = float(v)
    return out


@contextlib.contextmanager
def _feedback_cursor_lock(ckpt_dir: str | Path) -> Iterator[Path]:
    root = Path(ckpt_dir)
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / f".{_FEEDBACK_CURSORS_FILENAME}.lock"
    with open(lock_path, "a+", encoding="utf-8") as lock_fh:
        if _fcntl is not None:
            _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_EX)
        try:
            yield root
        finally:
            if _fcntl is not None:
                _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_UN)


def _save_feedback_cursors(
    ckpt_dir: str | Path,
    cursors: dict[str, int],
    *,
    active_keys: Sequence[str] | None = None,
    now: float | None = None,
) -> None:
    ts_now = time.time() if now is None else float(now)
    with _feedback_cursor_lock(ckpt_dir) as root:
        path = root / _FEEDBACK_CURSORS_FILENAME
        ts_path = root / _FEEDBACK_CURSOR_TS_FILENAME
        # Merge monotonically with on-disk cursors so concurrent trainers never clobber each other
        merged = _load_feedback_cursors(root)
        for k, v in cursors.items():
            merged[k] = max(merged.get(k, 0), int(v))
        atomic_write_text(path, json.dumps(merged, indent=2, sort_keys=True, allow_nan=False) + "\n")
        timestamps = _load_feedback_cursor_timestamps(root)
        touched = list(active_keys) if active_keys is not None else list(cursors.keys())
        for k in touched:
            if k in merged:
                timestamps[k] = ts_now
        atomic_write_text(
            ts_path, json.dumps(timestamps, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        cursors.update(merged)


def _replay_buffer_path(ckpt_dir: str | Path, family_key: str) -> Path:
    if not _SAFE_REPLAY_KEY_RE.match(family_key) or ".." in family_key:
        raise ValueError(f"Invalid replay family key: {family_key!r}")
    root = Path(ckpt_dir).resolve()
    target = (root / _REPLAY_DIRNAME / f"{family_key}.json").resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Replay path {target} escapes checkpoint root {root}.")
    return target


def _load_persisted_replay(
    gen: BaseTrainingGenerator[Any], ckpt_dir: str | Path, family_key: str
) -> dict[str, int]:
    path = _replay_buffer_path(ckpt_dir, family_key)
    if not path.is_file():
        return {"negatives_loaded": 0, "positives_loaded": 0}
    try:
        return gen.replay.load_json(path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.warning("Failed to reload persisted replay buffer from %s: %s", path, exc)
        return {"negatives_loaded": 0, "positives_loaded": 0}


def _save_persisted_replay(
    gen: BaseTrainingGenerator[Any], ckpt_dir: str | Path, family_key: str
) -> None:
    if len(gen.replay) == 0:
        return
    path = _replay_buffer_path(ckpt_dir, family_key)
    try:
        gen.replay.save_json(path)
    except (OSError, ValueError) as exc:
        logger.warning("Failed to persist replay buffer to %s: %s", path, exc)


async def _ingest_replay_sources(
    gen: BaseTrainingGenerator[Any],
    *,
    dsn: str | None,
    blob_store: LocalArtifactStore | None,
    limit: int,
    blob_limit: int | None = None,
    after_id: int = 0,
    mark_consumed: bool = False,
) -> tuple[dict[str, int], int]:
    """
    Ingest counterexample feedback and verified blobs without stealing rows from
    other model families (defaults to non-destructive per-family cursor replay).
    """
    eff_blob_limit = limit if blob_limit is None else int(blob_limit)
    if dsn is not None:
        # ingest_postgres_feedback runs sync ingest_feedback (including blob lookup
        # and verified blob ingestion) inside asyncio.to_thread, keeping disk I/O off the loop.
        stats = await gen.ingest_postgres_feedback(
            dsn,
            blob_store=blob_store,
            limit=limit,
            blob_limit=eff_blob_limit,
            after_id=after_id,
            mark_consumed=mark_consumed,
        )
        new_cursor = max(after_id, int(getattr(gen, "_last_feedback_id", after_id)))
        return stats, new_cursor
    if blob_store is not None:
        stats = await asyncio.to_thread(
            gen.ingest_feedback, (), blob_store=blob_store, blob_limit=eff_blob_limit
        )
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
    *,
    ckpt_dir: str | Path | None = None,
    active_families: Sequence[str] | None = None,
    stale_ttl_sec: float = DEFAULT_STALE_CURSOR_TTL_SEC,
    now: float | None = None,
) -> None:
    from intertwiner.training_generators_base import ack_feedback_watermark_in_postgres

    active_set = set(active_families) if active_families is not None else None
    now_ts = time.time() if now is None else float(now)
    effective_cursors = dict(cursors)
    if ckpt_dir is not None:
        try:
            with _feedback_cursor_lock(ckpt_dir) as root:
                disk_cursors = _load_feedback_cursors(root)
                for k, v in disk_cursors.items():
                    effective_cursors[k] = max(effective_cursors.get(k, 0), v)
                timestamps = _load_feedback_cursor_timestamps(root)
                # Seed legacy cursor keys missing from timestamps under the same flock
                missing_keys = [k for k in effective_cursors if k not in timestamps]
                if missing_keys:
                    for k in missing_keys:
                        timestamps[k] = now_ts
                    ts_path = root / _FEEDBACK_CURSOR_TS_FILENAME
                    atomic_write_text(
                        ts_path, json.dumps(timestamps, indent=2, sort_keys=True, allow_nan=False) + "\n"
                    )
        except OSError as exc:
            logger.warning("Failed to synchronize cursor timestamps in %s: %s", ckpt_dir, exc)
            timestamps = _load_feedback_cursor_timestamps(ckpt_dir)
    else:
        timestamps = {}

    def _is_stale(key: str) -> bool:
        if active_set is not None and key in active_set:
            return False
        ts = timestamps.get(key)
        return ts is not None and (now_ts - ts) > stale_ttl_sec

    fresh_yukawa = sorted(
        k
        for k, v in effective_cursors.items()
        if k.startswith("yukawa_flow_") and v > 0 and not _is_stale(k)
    )
    include_default_yukawa = (
        active_set is None
        or yukawa_cursor_key in active_set
        or not fresh_yukawa
    )
    yukawa_keys = (
        tuple(dict.fromkeys([yukawa_cursor_key, *fresh_yukawa]))
        if include_default_yukawa
        else tuple(fresh_yukawa)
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
        non_stale = [sf for sf in sharing_fams if not _is_stale(sf)]
        if non_stale and all(effective_cursors.get(sf, 0) > 0 for sf in non_stale):
            watermarks[prod] = min(effective_cursors[sf] for sf in non_stale)
    if watermarks:
        try:
            await ack_feedback_watermark_in_postgres(dsn, watermarks)
        except (get_pg_error_cls(), ImportError, OSError, RuntimeError, ValueError) as exc:
            logger.warning("Failed to acknowledge counterexample feedback watermarks: %s", exc)

