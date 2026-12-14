"""Persistent spawn-based CPU worker pool for parallel Stage-2 L-BFGS-B polishing."""
from __future__ import annotations

import atexit
import logging
import multiprocessing as mp
import os
import sys
import threading
from collections.abc import Sequence
from multiprocessing.pool import Pool as MPProcessPool

import numpy as np
import torch

from intertwiner.spin10_yukawa_observables import (
    BatchedSpin10YukawaTexture,
    DifferentiableSpin10MassExtractor,
    GUTTargetBenchmarks,
    NeutrinoOrdering,
    TextureMode,
)

logger = logging.getLogger(__name__)

_WORKER_EXTRACTOR: DifferentiableSpin10MassExtractor | None = None
_POOL_LOCK = threading.Lock()
_POOL: MPProcessPool | None = None
_POOL_WORKERS: int = 0
_THREAD_ENV_KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")

_WorkerPayload = tuple[
    dict[str, np.ndarray],
    TextureMode,
    NeutrinoOrdering,
    bool,
    float,
    GUTTargetBenchmarks,
    int,
    float,
]


def _worker_init(extractor_snapshot: dict[str, object]) -> None:
    """Initialize one spawned worker process with single-threaded BLAS/Torch and cached buffers."""
    global _WORKER_EXTRACTOR
    torch.set_num_threads(1)
    _WORKER_EXTRACTOR = DifferentiableSpin10MassExtractor.from_cpu_snapshot(extractor_snapshot)


def _worker_polish_one(payload: _WorkerPayload) -> tuple[float, dict[str, np.ndarray]]:
    """Polish a single batch_size=1 candidate inside a spawned CPU worker process."""
    from .helpers import _polish_lbfgs

    assert _WORKER_EXTRACTOR is not None
    sd_np, mode, ordering, include_type_ii, v_ew_gev, target, max_iter, reg_weight = payload
    cand = BatchedSpin10YukawaTexture(
        _WORKER_EXTRACTOR,
        batch_size=1,
        mode=mode,
        ordering=ordering,
        include_type_ii=include_type_ii,
        v_ew_gev=v_ew_gev,
    )
    cand.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in sd_np.items()}, strict=True)
    val = _polish_lbfgs(cand, target, max_iter=max_iter, reg_weight=reg_weight)
    out_sd = {k: v.detach().numpy().copy() for k, v in cand.state_dict().items()}
    return val, out_sd


def shutdown_cpu_lbfgs_pool() -> None:
    """Shut down the persistent CPU L-BFGS worker pool cleanly if running."""
    global _POOL, _POOL_WORKERS
    with _POOL_LOCK:
        if _POOL is not None:
            try:
                _POOL.terminate()
                _POOL.join()
            except (OSError, RuntimeError):
                pass
            _POOL = None
            _POOL_WORKERS = 0


atexit.register(shutdown_cpu_lbfgs_pool)


def _get_or_create_pool(
    extractor: DifferentiableSpin10MassExtractor,
    max_workers: int,
) -> MPProcessPool:
    global _POOL, _POOL_WORKERS
    with _POOL_LOCK:
        if _POOL is not None and _POOL_WORKERS >= max_workers:
            return _POOL
        if _POOL is not None:
            try:
                _POOL.terminate()
                _POOL.join()
            except (OSError, RuntimeError):
                pass
            _POOL = None
            _POOL_WORKERS = 0

        snapshot = extractor.export_cpu_snapshot()
        saved_env = {k: os.environ.get(k) for k in _THREAD_ENV_KEYS}
        for k in _THREAD_ENV_KEYS:
            os.environ[k] = "1"
        try:
            ctx = mp.get_context("spawn")
            # multiprocessing.Pool spawns all `max_workers` eagerly inside __init__,
            # guaranteeing every worker inherits OMP/OPENBLAS/MKL=1 before BLAS init.
            pool = ctx.Pool(
                processes=max_workers,
                initializer=_worker_init,
                initargs=(snapshot,),
            )
        finally:
            for k, prev in saved_env.items():
                if prev is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = prev
        _POOL = pool
        _POOL_WORKERS = max_workers
        return pool


def polish_candidates_in_cpu_pool(
    candidates: Sequence[BatchedSpin10YukawaTexture],
    target: GUTTargetBenchmarks,
    *,
    max_iter: int,
    reg_weight: float,
) -> list[tuple[float, BatchedSpin10YukawaTexture]] | None:
    """
    Run Stage-2 L-BFGS-B in parallel across spawned single-threaded CPU worker processes,
    updating `candidates` in place in exact slot order. Returns None if pool creation fails
    so caller falls back cleanly to serial 1-thread CPU execution.
    """
    n_cands = len(candidates)
    if n_cands < 2 or max_iter <= 0:
        return None
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    if not isinstance(main_file, str) or main_file in ("", "<stdin>", "<string>"):
        return None
    target_workers = min(8, max(2, (os.cpu_count() or 4) // 2))
    payloads: list[_WorkerPayload] = [
        (
            {k: v.detach().cpu().numpy().copy() for k, v in cand.state_dict().items()},
            cand.mode,
            cand.ordering,
            bool(cand.include_type_ii),
            float(cand.v_ew_gev),
            target,
            max_iter,
            reg_weight,
        )
        for cand in candidates
    ]
    try:
        pool = _get_or_create_pool(candidates[0].extractor, target_workers)
        results = pool.map(_worker_polish_one, payloads)
    except (OSError, PermissionError, RuntimeError, EOFError) as exc:
        logger.warning("CPU L-BFGS process pool unavailable (%s); falling back to serial CPU.", exc)
        shutdown_cpu_lbfgs_pool()
        return None

    out: list[tuple[float, BatchedSpin10YukawaTexture]] = []
    for (val, sd_np), cand in zip(results, candidates, strict=True):
        cand.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in sd_np.items()}, strict=True)
        out.append((val, cand))
    return out


__all__ = ["polish_candidates_in_cpu_pool", "shutdown_cpu_lbfgs_pool"]
