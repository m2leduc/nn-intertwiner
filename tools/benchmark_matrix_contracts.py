"""Paired, single-process Takagi contract benchmark. Run with python -m tools.benchmark_matrix_contracts."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from importlib.metadata import version
from time import perf_counter_ns
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from jaxtyping import TypeCheckError

from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
from intertwiner.rg_gauge_yukawa import takagi_factorization
from intertwiner.spin10_yukawa_observables import (
    DifferentiableSpin10MassExtractor,
    NeutrinoOrdering,
    TextureMode,
    observables,
    takagi_torch,
)
from intertwiner.spin10_yukawa_optimizer import OptimizerConfig, optimize_spin10_yukawa_texture
from intertwiner.spin10_yukawa_optimizer.optimizer import STAGE1_CPU_MAX_BATCH_SIZE

from .matrix_contracts import checked_neutrino_takagi, checked_takagi

_MODES: tuple[TextureMode, ...] = ("M1_10_126", "M3_10_126_120_scpv")


@dataclass(frozen=True)
class Sample:
    wall_ms: float
    calls: dict[str, int]
    chi2: float
    loss: float
    viable: bool


def _verify_contracts_active() -> None:
    """The solvers can promote FP32. Both checked entries must reject it before timing."""
    try:
        probe: np.ndarray = np.eye(3, dtype=np.float32)
        checked_takagi(probe)
    except TypeCheckError:
        pass
    else:
        raise RuntimeError("NumPy contract inactive")
    try:
        checked_neutrino_takagi(torch.eye(3, dtype=torch.float32), "NO")
    except TypeCheckError:
        pass
    else:
        raise RuntimeError("PyTorch contract inactive")


def _fit(
    extractor: DifferentiableSpin10MassExtractor, config: OptimizerConfig, checked: bool
) -> Sample:
    """Count both paths equally. Keep patching and synchronization setup outside the timer."""
    device = extractor.device
    calls: Counter[str] = Counter()
    numpy_solver = checked_takagi if checked else takagi_factorization
    torch_solver = checked_neutrino_takagi if checked else observables._takagi_neutrino_ordered

    def numpy_call(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        calls["numpy"] += 1
        return numpy_solver(matrix)

    def torch_call(matrix: torch.Tensor, ordering: NeutrinoOrdering) -> tuple[torch.Tensor, torch.Tensor]:
        mode = "grad" if torch.is_grad_enabled() and matrix.requires_grad else "eval"
        calls[f"{matrix.device.type}_{mode}_batch_{matrix.shape[0]}"] += 1
        return torch_solver(matrix, ordering)

    with (
        patch.object(takagi_torch, "takagi_factorization", numpy_call),
        patch.object(observables, "_takagi_neutrino_ordered", torch_call),
    ):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter_ns()
        fit = optimize_spin10_yukawa_texture(extractor, config)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_ms = (perf_counter_ns() - start) / 1_000_000

    expected = f"{device.type}_grad_batch_{config.batch_size}"
    if calls[expected] != config.adam_steps or calls["numpy"] == 0:
        raise RuntimeError(f"Expected {config.adam_steps} {expected} calls and NumPy evaluation, got {calls}")
    if not math.isfinite(fit.chi2_total) or not math.isfinite(fit.loss_total):
        raise RuntimeError("Non-finite fit objective")
    return Sample(wall_ms, dict(calls), fit.chi2_total, fit.loss_total, fit.viability.all_gates_passed)


def _overhead(direct: Sample, checked: Sample) -> float:
    if direct.calls != checked.calls:
        raise RuntimeError(f"Different workloads: {direct.calls} vs {checked.calls}")
    if (
        direct.viable != checked.viable
        or not math.isclose(direct.chi2, checked.chi2, rel_tol=1e-9, abs_tol=1e-10)
        or not math.isclose(direct.loss, checked.loss, rel_tol=1e-9, abs_tol=1e-10)
    ):
        raise RuntimeError(f"Fit parity failed: {direct} vs {checked}")
    return 100.0 * (checked.wall_ms / direct.wall_ms - 1.0)


def benchmark(
    extractor: DifferentiableSpin10MassExtractor, config: OptimizerConfig, pairs: int
) -> dict[str, Any]:
    """Discard one warm-up pair, then alternate the leading variant to balance drift."""
    if config.top_k_polish != 1:
        raise ValueError("Only top_k_polish=1 keeps all measured calls in this process")
    if pairs < 1 or config.adam_steps < 1 or config.batch_size < 2:
        raise ValueError("Need at least one pair, one Adam step and a batch of at least two")
    _overhead(_fit(extractor, config, False), _fit(extractor, config, True))
    rows: list[dict[str, Any]] = []
    deltas = []
    for index in range(pairs):
        order = (False, True) if index % 2 == 0 else (True, False)
        samples = {checked: _fit(extractor, config, checked) for checked in order}
        delta = _overhead(samples[False], samples[True])
        deltas.append(delta)
        rows.append({
            "first": "checked" if order[0] else "direct",
            "direct": asdict(samples[False]),
            "checked": asdict(samples[True]),
            "overhead_pct": delta,
        })
        print(f"{config.mode} pair {index + 1}/{pairs}  {delta:+.2f}%", file=sys.stderr, flush=True)
    return {
        "config": asdict(config),
        "pairs": rows,
        "median_direct_ms": statistics.median(row["direct"]["wall_ms"] for row in rows),
        "median_checked_ms": statistics.median(row["checked"]["wall_ms"] for row in rows),
        "median_overhead_pct": statistics.median(deltas),
        "min_overhead_pct": min(deltas),
        "max_overhead_pct": max(deltas),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--adam-steps", type=int, default=64)
    parser.add_argument("--lbfgs-steps", type=int, default=10)
    parser.add_argument("--basin-hops", type=int, default=1)
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=657)
    parser.add_argument("--ordering", choices=("NO", "IO"), default="NO")
    args = parser.parse_args()
    if args.pairs < 1 or args.adam_steps < 1 or args.batch_size < 2:
        parser.error("Need at least one pair, one Adam step and a batch of at least two")
    if min(args.lbfgs_steps, args.basin_hops, args.seed) < 0:
        parser.error("Polish steps, basin hops and seed must be nonnegative")
    device = torch.device(args.device)
    gpu = None
    if device.type == "cuda":
        if args.batch_size <= STAGE1_CPU_MAX_BATCH_SIZE:
            parser.error(f"Stage 1 routes batches up to {STAGE1_CPU_MAX_BATCH_SIZE} to CPU")
        if not torch.cuda.is_available():
            parser.error("CUDA unavailable. Use --device cpu only for a CPU comparison.")
        gpu = torch.cuda.get_device_name(device)
    _verify_contracts_active()
    extractor = DifferentiableSpin10MassExtractor(Spin10YukawaBasis(device=device))
    if extractor.device.type != device.type:
        raise RuntimeError(f"Requested {device}, got {extractor.device}")
    results = []
    for mode in _MODES:
        config = OptimizerConfig(
            mode=mode, ordering=args.ordering, batch_size=args.batch_size, seed=args.seed,
            top_k_polish=1, adam_steps=args.adam_steps, lbfgs_steps=args.lbfgs_steps,
            basin_hops=args.basin_hops,
        )
        results.append(benchmark(extractor, config, args.pairs))
    report = {
        "device": str(extractor.device), "gpu": gpu, "torch_cuda": torch.version.cuda,
        "torch_threads": torch.get_num_threads(),
        "versions": {p: version(p) for p in ("numpy", "scipy", "torch", "beartype", "jaxtyping")},
        "results": results,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
