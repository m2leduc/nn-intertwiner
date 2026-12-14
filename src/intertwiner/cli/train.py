from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from intertwiner._contracts import TrainReportDict, TrainTargetResultDict
from intertwiner._shared import (
    install_shutdown_signal_handlers,
)
from intertwiner._shared import (
    sanitize_json as _sanitize_json,
)

from .args import ALL_TRAIN_TARGETS, SingleTrainTarget, TrainTarget, _resolve_device
from .train_clifford import _train_clifford_target
from .train_helpers import (
    _ack_feedback_watermarks,
    _load_feedback_cursors,
    _save_feedback_cursors,
)
from .train_targets import (
    _train_qec_bp_target,
    _train_sindy_target,
    _train_su2_gnn_target,
    _train_yukawa_target,
)

logger = logging.getLogger(__name__)

async def run_training_targets(
    target: TrainTarget,
    *,
    ckpt_dir: str | Path = "./blackboard_checkpoints",
    blob_dir: str | Path | None = None,
    dsn: str | None = None,
    steps: int | None = None,
    batch_size: int | None = None,
    seed: int = 42,
    device_arg: str = "auto",
    yukawa_mode: Literal["M1_10_126", "M3_10_126_120_scpv", "full_10_126_120"] = "M1_10_126",
    include_type_ii: bool = False,
    feedback_limit: int = 64,
    resume: bool = False,
    qec_iters: int | None = None,
    clifford_sig: str | Sequence[str] | None = None,
    clifford_subalgebra: str | None = None,
    feedback_cursors: dict[str, int] | None = None,
    stop_event: asyncio.Event | None = None,
) -> TrainReportDict:
    """
    Execute one training + checkpointing pass for a single model family or `all`.
    Uses non-destructive per-family feedback cursors (`mark_consumed=False`, `after_id`)
    when `dsn` is provided so overlapping producer_module partitions never starve
    downstream trainers, and loads verified LocalArtifactStore blobs when `blob_dir` exists.
    """
    from intertwiner.off_blackboard_store import LocalArtifactStore
    from intertwiner.training_generators_base import ContentAddressedCheckpointStore

    device = _resolve_device(device_arg)
    ckpt_store = ContentAddressedCheckpointStore(ckpt_dir)
    blob_store = None
    if blob_dir is not None:
        if Path(blob_dir).exists():
            blob_store = LocalArtifactStore(blob_dir)
        else:
            logger.warning("Requested --blob-dir %s does not exist; skipping blob replay.", blob_dir)

    if feedback_cursors is not None:
        cursors = feedback_cursors
    elif dsn is not None:
        cursors = _load_feedback_cursors(ckpt_dir)
    else:
        cursors = {}
    targets: tuple[SingleTrainTarget, ...] = ALL_TRAIN_TARGETS if target == "all" else (target,)
    results: dict[str, TrainTargetResultDict] = {}
    t_start = time.perf_counter()
    yukawa_cursor_key = f"yukawa_flow_{yukawa_mode}_{'t2' if include_type_ii else 't1'}"

    completed_active_fams: list[str] = []
    for idx, fam in enumerate(targets):
        if stop_event is not None and stop_event.is_set():
            logger.info("Shutdown requested; stopping training before family %s.", fam)
            break
        fam_seed = seed + 101 * idx
        fam_cursor = cursors.get(fam, 0)
        if fam == "clifford":
            results["clifford"], cursors[fam] = await _train_clifford_target(
                ckpt_store=ckpt_store, blob_store=blob_store, dsn=dsn, steps=steps,
                batch_size=batch_size, fam_seed=fam_seed, device=device,
                feedback_limit=feedback_limit, resume=resume, fam_cursor=fam_cursor,
                clifford_sig=clifford_sig, clifford_subalgebra=clifford_subalgebra,
            )
        elif fam == "yukawa":
            yk_after = cursors.get(yukawa_cursor_key, cursors.get("yukawa", 0))
            results["yukawa"], cursors[yukawa_cursor_key] = await _train_yukawa_target(
                ckpt_store=ckpt_store, blob_store=blob_store, dsn=dsn, steps=steps,
                batch_size=batch_size, fam_seed=fam_seed, device=device,
                yukawa_mode=yukawa_mode, include_type_ii=include_type_ii,
                feedback_limit=feedback_limit, resume=resume, yk_after=yk_after,
            )
        elif fam == "su2_gnn":
            results["su2_gnn"], cursors[fam] = await _train_su2_gnn_target(
                ckpt_store=ckpt_store, blob_store=blob_store, dsn=dsn, steps=steps,
                batch_size=batch_size, fam_seed=fam_seed, device=device,
                feedback_limit=feedback_limit, resume=resume, fam_cursor=fam_cursor,
            )
        elif fam == "qec_bp":
            results["qec_bp"], cursors[fam] = await _train_qec_bp_target(
                ckpt_store=ckpt_store, blob_store=blob_store, dsn=dsn, steps=steps,
                batch_size=batch_size, fam_seed=fam_seed, device=device,
                feedback_limit=feedback_limit, resume=resume, qec_iters=qec_iters,
                fam_cursor=fam_cursor,
            )
        elif fam == "sindy":
            results["sindy"], cursors[fam] = await _train_sindy_target(
                ckpt_store=ckpt_store, blob_store=blob_store, dsn=dsn, steps=steps,
                batch_size=batch_size, fam_seed=fam_seed, device=device,
                feedback_limit=feedback_limit, resume=resume, fam_cursor=fam_cursor,
            )
        active_k = yukawa_cursor_key if fam == "yukawa" else fam
        completed_active_fams.append(active_k)
        if dsn is not None and cursors:
            _save_feedback_cursors(ckpt_dir, cursors, active_keys=(active_k,))

    if dsn is not None and cursors and completed_active_fams:
        active_fams = tuple(completed_active_fams)
        _save_feedback_cursors(ckpt_dir, cursors, active_keys=active_fams)
        await _ack_feedback_watermarks(
            dsn, cursors, yukawa_cursor_key, ckpt_dir=ckpt_dir, active_families=active_fams
        )

    return {
        "target": target,
        "device": str(device),
        "ckpt_dir": str(Path(ckpt_dir).resolve()),
        "blob_dir": str(Path(blob_dir).resolve()) if blob_dir is not None else None,
        "total_elapsed_sec": round(time.perf_counter() - t_start, 3),
        "results": results,
    }

def _render_train_summary(report: TrainReportDict) -> str:
    lines = [
        "=" * 92,
        f" INTERTWINER TRAINING REPORT  |  target={report['target']}  |  device={report['device']}",
        f" checkpoints: {report['ckpt_dir']}",
        "=" * 92,
    ]
    for fam, info in report["results"].items():
        ing = info["ingested"]
        tags = ", ".join(m["model_version_tag"] for m in info["manifests"].values())
        buf = info.get("buffer_sizes", {})
        buf_pos = buf.get("positives", 0)
        buf_neg = buf.get("negatives", 0)
        lines.append(
            f"  [{fam:8s}] time={info['elapsed_sec']:.2f}s | "
            f"replay(new=+{ing['positives_ingested']}/-{ing['negatives_ingested']}, "
            f"buf={buf_pos}/{buf_neg}) | ckpt={tags}"
        )
        m_items = [
            f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in info["metrics"].items()
            if not isinstance(v, dict)
        ]
        if m_items:
            lines.append("             " + "  ".join(m_items))
    lines.append("=" * 92)
    return "\n".join(lines)

async def _cmd_train_async(args: argparse.Namespace) -> None:
    stop_event = asyncio.Event()
    feedback_cursors: dict[str, int] = _load_feedback_cursors(args.ckpt_dir) if args.dsn is not None else {}
    cycle = 0
    with install_shutdown_signal_handlers(stop_event):
        while not stop_event.is_set():
            cycle += 1
            try:
                report = await run_training_targets(
                    args.target,
                    ckpt_dir=args.ckpt_dir,
                    blob_dir=args.blob_dir,
                    dsn=args.dsn,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    seed=args.seed + (cycle - 1) * 997,
                    device_arg=args.device,
                    yukawa_mode=args.mode,
                    include_type_ii=args.type_ii,
                    feedback_limit=args.feedback_limit,
                    resume=(args.resume or cycle > 1),
                    qec_iters=args.qec_iters,
                    clifford_sig=args.clifford_sig,
                    clifford_subalgebra=args.clifford_subalgebra,
                    feedback_cursors=feedback_cursors,
                    stop_event=stop_event,
                )
                if args.json:
                    print(json.dumps(_sanitize_json(report), indent=2, default=str, allow_nan=False))
                else:
                    print(_render_train_summary(report))
                sys.stdout.flush()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                if args.loop_interval <= 0.0:
                    raise
                logger.exception(
                    "Training cycle %d failed: %s; retrying after %.1fs.", cycle, exc, args.loop_interval
                )

            if args.loop_interval <= 0.0 or stop_event.is_set():
                break
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=args.loop_interval)
            except TimeoutError:
                pass

def _cmd_train(args: argparse.Namespace) -> None:
    asyncio.run(_cmd_train_async(args))
