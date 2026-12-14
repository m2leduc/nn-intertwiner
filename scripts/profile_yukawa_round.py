#!/usr/bin/env python3
"""Step-0 / Post-OPT CPU/GPU profiling & numerical-parity harness for Spin(10) Yukawa rounds.

Measures undistorted stage-level wall-clock breakdowns (Pass A) with CUDA syncs
strictly at stage boundaries, plus an isolated 10-step Stage-1 CUDA H2D/D2H sync
probe (Pass B), and archives both a Markdown report and a strict allow_nan=False
JSON golden snapshot for automated before/after parity diffs (--compare-json).
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import json
import math
import os
import subprocess
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from intertwiner.spin10_unification_proton import coupled_rg as _coupled_rg_mod
from intertwiner.spin10_yukawa_blackboard import proposal as _proposal_mod
from intertwiner.spin10_yukawa_blackboard import proposal_policy as _policy_mod
from intertwiner.spin10_yukawa_blackboard.shooting_helpers import (
    YukawaAdaptiveHyperparams,
    extract_fit_sign_sector,
    load_gated_flow_prior,
)
from intertwiner.spin10_yukawa_observables import (
    BatchedSpin10YukawaTexture,
    DifferentiableSpin10MassExtractor,
    GUTTargetBenchmarks,
    NeutrinoOrdering,
    TextureMode,
    compute_flavor_observables,
    compute_gut_chi2_loss,
)
from intertwiner.spin10_yukawa_observables import takagi_torch as _takagi_mod
from intertwiner.spin10_yukawa_optimizer import helpers as _opt_helpers_mod
from intertwiner.spin10_yukawa_optimizer import optimizer as _opt_mod
from intertwiner.spin10_yukawa_optimizer.models import OptimizerConfig


@dataclass(frozen=True)
class WorkloadSpec:
    name: str
    mode: TextureMode
    ordering: NeutrinoOrdering
    include_type_ii: bool
    weight_pmns_J: float
    seed: int
    use_flow: bool
    batch_size: int = 96
    adam_steps: int = 800
    shooting_rounds: int = 8
    intermediate_chain: str = "PS_422"

    @property
    def config_label(self) -> str:
        t_str = "TypeI+II" if self.include_type_ii else "TypeI"
        return f"{self.mode}|{self.ordering}|{t_str}"


DEFAULT_WORKLOADS: tuple[WorkloadSpec, ...] = (
    WorkloadSpec("m3_no_t2_flow", "M3_10_126_120_scpv", "NO", True, 0.0, 808, True),
    WorkloadSpec("m3_no_t2_rand", "M3_10_126_120_scpv", "NO", True, 0.0, 808, False),
    WorkloadSpec("m3_no_t1_flow", "M3_10_126_120_scpv", "NO", False, 0.0, 707, True),
    WorkloadSpec("m3_no_t1_rand", "M3_10_126_120_scpv", "NO", False, 0.0, 707, False),
    WorkloadSpec("m1_io_t1_rand", "M1_10_126", "IO", False, 0.0, 1101, False),
)


@dataclass
class _StageTimers:
    device: torch.device
    t_stage1_init_s: float = 0.0
    t_stage1_adam_s: float = 0.0
    t_stage2_lbfgs_s: float = 0.0
    t_stage3_hop_s: float = 0.0
    t_package_s: float = 0.0
    t_lepto_ranker_s: float = 0.0
    t_rg_verify_s: float = 0.0
    t_rg_unification_s: float = 0.0
    t_rg_rk4_s: float = 0.0
    t_rg_lepto_ode_s: float = 0.0
    t_secondary_sector_s: float = 0.0
    adam_steps_total: int = 0
    global_shots: int = 0
    local_shots: int = 0
    stage2_candidates: int = 0
    stage2_lbfgs_nfev: int = 0
    stage3_hops: int = 0
    stage3_lbfgs_nfev: int = 0
    lepto_ranker_calls: int = 0
    rg_unification_calls: int = 0
    takagi_exact_fallback_calls: int = 0
    takagi_exact_fallback_slices: int = 0
    # Internal state machine
    _phase: str = field(default="idle", repr=False)
    _opt_start: float = field(default=0.0, repr=False)
    _adam_start: float = field(default=0.0, repr=False)
    _cur_adam_steps: int = field(default=0, repr=False)
    _in_stage1_loop: bool = field(default=False, repr=False)
    _in_secondary: bool = field(default=False, repr=False)
    _stage3_start: float | None = field(default=None, repr=False)
    _stage3_ranker_s: float = field(default=0.0, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)


@contextlib.contextmanager
def _patch_stage_hooks(timers: _StageTimers) -> Iterator[None]:
    """Attach coarse stage-boundary timing hooks with zero inner-loop syncs."""
    orig_opt = _proposal_mod.optimize_spin10_yukawa_texture
    orig_adam_cls = _opt_mod._ScaledBatchAdam
    orig_polish_s2 = _opt_mod._polish_stage2_candidates
    orig_perturb = _opt_mod._perturb_single_model
    orig_pkg = _opt_mod._package_fit_result
    orig_scipy_min = _opt_helpers_mod.scipy_minimize
    orig_rank = _proposal_mod.rank_lepto_candidate
    orig_rg_step = _proposal_mod.evaluate_rg_and_lepto_step
    orig_sec = _proposal_mod.evaluate_secondary_sector_fits
    orig_lepto_ode = _policy_mod.evaluate_leptogenesis_and_cosmo
    orig_unif = _coupled_rg_mod.solve_two_stage_unification
    orig_rk4_int = _coupled_rg_mod._intermediate_yukawa_step_rk4
    orig_rk4_sm = _coupled_rg_mod._integrate_segment_fp64
    orig_tak_exact = _takagi_mod._takagi_exact_batch

    class _TrackedAdam(orig_adam_cls):  # type: ignore[misc,valid-type]
        def __init__(self, model: BatchedSpin10YukawaTexture) -> None:
            timers.sync()
            now = time.perf_counter()
            if timers._cur_adam_steps > 0:
                timers.t_stage1_init_s += now - timers._opt_start
            super().__init__(model)
            timers.sync()
            timers._adam_start = time.perf_counter()
            timers._in_stage1_loop = timers._cur_adam_steps > 0

        def step(self, lr: float) -> None:
            super().step(lr)
            timers.adam_steps_total += 1

    def _wrapped_opt(*args: Any, **kwargs: Any) -> Any:
        cfg = args[1] if len(args) > 1 else kwargs["config"]
        timers.sync()
        timers._cur_adam_steps = int(cfg.adam_steps)
        if timers._cur_adam_steps > 0:
            timers.global_shots += 1
        else:
            timers.local_shots += 1
        timers._phase = "stage1"
        timers._opt_start = time.perf_counter()
        timers._adam_start = timers._opt_start
        timers._in_stage1_loop = False
        timers._stage3_start = None
        timers._stage3_ranker_s = 0.0
        try:
            return orig_opt(*args, **kwargs)
        finally:
            timers._phase = "idle"
            timers._in_stage1_loop = False
            timers._stage3_start = None

    def _wrapped_polish_s2(*args: Any, **kwargs: Any) -> Any:
        timers.sync()
        now = time.perf_counter()
        if timers._phase == "stage1":
            if timers._cur_adam_steps > 0:
                timers.t_stage1_adam_s += now - timers._adam_start
            timers._in_stage1_loop = False
            timers._phase = "stage2"
        t0 = time.perf_counter()
        out = orig_polish_s2(*args, **kwargs)
        timers.sync()
        timers.t_stage2_lbfgs_s += time.perf_counter() - t0
        timers.stage2_candidates += len(out)
        return out

    def _wrapped_perturb(*args: Any, **kwargs: Any) -> Any:
        if timers._stage3_start is None:
            timers._stage3_start = time.perf_counter()
            timers._stage3_ranker_s = 0.0
        timers._phase = "stage3"
        timers.stage3_hops += 1
        return orig_perturb(*args, **kwargs)

    def _wrapped_scipy_min(*args: Any, **kwargs: Any) -> Any:
        res = orig_scipy_min(*args, **kwargs)
        nfev = int(getattr(res, "nfev", 0))
        with timers._lock:
            if timers._phase == "stage2":
                timers.stage2_lbfgs_nfev += nfev
            elif timers._phase == "stage3":
                timers.stage3_lbfgs_nfev += nfev
        return res

    def _wrapped_pkg(*args: Any, **kwargs: Any) -> Any:
        timers.sync()
        now = time.perf_counter()
        if timers._stage3_start is not None:
            timers.t_stage3_hop_s += max(0.0, (now - timers._stage3_start) - timers._stage3_ranker_s)
            timers._stage3_start = None
            timers._stage3_ranker_s = 0.0
        timers._phase = "package"
        t0 = time.perf_counter()
        out = orig_pkg(*args, **kwargs)
        timers.sync()
        timers.t_package_s += time.perf_counter() - t0
        return out

    def _wrapped_rank(*args: Any, **kwargs: Any) -> tuple[int, float]:
        t0 = time.perf_counter()
        out = orig_rank(*args, **kwargs)
        dt_r = time.perf_counter() - t0
        timers.t_lepto_ranker_s += dt_r
        if timers._stage3_start is not None:
            timers._stage3_ranker_s += dt_r
        timers.lepto_ranker_calls += 1
        return out

    def _wrapped_rg_step(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_rg_step(*args, **kwargs)
        timers.t_rg_verify_s += time.perf_counter() - t0
        return out

    def _wrapped_sec(*args: Any, **kwargs: Any) -> Any:
        timers._in_secondary = True
        t0 = time.perf_counter()
        try:
            return orig_sec(*args, **kwargs)
        finally:
            timers.t_secondary_sector_s += time.perf_counter() - t0
            timers._in_secondary = False

    def _wrapped_lepto_ode(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_lepto_ode(*args, **kwargs)
        if not timers._in_secondary:
            timers.t_rg_lepto_ode_s += time.perf_counter() - t0
        return out

    def _wrapped_unif(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_unif(*args, **kwargs)
        if not timers._in_secondary:
            timers.t_rg_unification_s += time.perf_counter() - t0
            timers.rg_unification_calls += 1
        return out

    def _wrapped_rk4_int(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_rk4_int(*args, **kwargs)
        if not timers._in_secondary:
            timers.t_rg_rk4_s += time.perf_counter() - t0
        return out

    def _wrapped_rk4_sm(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = orig_rk4_sm(*args, **kwargs)
        if not timers._in_secondary:
            timers.t_rg_rk4_s += time.perf_counter() - t0
        return out

    def _wrapped_tak_exact(M_sym: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if timers._in_stage1_loop and torch.is_grad_enabled():
            timers.takagi_exact_fallback_calls += 1
            n_slices = int(M_sym.reshape(-1, M_sym.shape[-1], M_sym.shape[-1]).shape[0])
            timers.takagi_exact_fallback_slices += n_slices
        return orig_tak_exact(M_sym)

    _proposal_mod.optimize_spin10_yukawa_texture = _wrapped_opt  # type: ignore[assignment]
    _opt_mod._ScaledBatchAdam = _TrackedAdam  # type: ignore[misc,assignment]
    _opt_mod._polish_stage2_candidates = _wrapped_polish_s2  # type: ignore[assignment]
    _opt_mod._perturb_single_model = _wrapped_perturb  # type: ignore[assignment]
    _opt_mod._package_fit_result = _wrapped_pkg  # type: ignore[assignment]
    _opt_helpers_mod.scipy_minimize = _wrapped_scipy_min  # type: ignore[assignment]
    _proposal_mod.rank_lepto_candidate = _wrapped_rank  # type: ignore[assignment]
    _proposal_mod.evaluate_rg_and_lepto_step = _wrapped_rg_step  # type: ignore[assignment]
    _proposal_mod.evaluate_secondary_sector_fits = _wrapped_sec  # type: ignore[assignment]
    _policy_mod.evaluate_leptogenesis_and_cosmo = _wrapped_lepto_ode  # type: ignore[assignment]
    _coupled_rg_mod.solve_two_stage_unification = _wrapped_unif  # type: ignore[assignment]
    _coupled_rg_mod._intermediate_yukawa_step_rk4 = _wrapped_rk4_int  # type: ignore[assignment]
    _coupled_rg_mod._integrate_segment_fp64 = _wrapped_rk4_sm  # type: ignore[assignment]
    _takagi_mod._takagi_exact_batch = _wrapped_tak_exact  # type: ignore[assignment]
    try:
        yield
    finally:
        _proposal_mod.optimize_spin10_yukawa_texture = orig_opt
        _opt_mod._ScaledBatchAdam = orig_adam_cls
        _opt_mod._polish_stage2_candidates = orig_polish_s2
        _opt_mod._perturb_single_model = orig_perturb
        _opt_mod._package_fit_result = orig_pkg
        _opt_helpers_mod.scipy_minimize = orig_scipy_min
        _proposal_mod.rank_lepto_candidate = orig_rank
        _proposal_mod.evaluate_rg_and_lepto_step = orig_rg_step
        _proposal_mod.evaluate_secondary_sector_fits = orig_sec
        _policy_mod.evaluate_leptogenesis_and_cosmo = orig_lepto_ode
        _coupled_rg_mod.solve_two_stage_unification = orig_unif
        _coupled_rg_mod._intermediate_yukawa_step_rk4 = orig_rk4_int
        _coupled_rg_mod._integrate_segment_fp64 = orig_rk4_sm
        _takagi_mod._takagi_exact_batch = orig_tak_exact


def _probe_stage1_cuda_transfers(
    extractor: DifferentiableSpin10MassExtractor,
    spec: WorkloadSpec,
    *,
    probe_steps: int = 10,
) -> dict[str, float]:
    """Pass B: isolate exact Stage-1 H2D torch.tensor allocations & D2H .item() syncs."""
    dev = extractor.device
    if dev.type != "cuda":
        return {
            "probe_steps": float(probe_steps),
            "h2d_allocs_per_step": 0.0,
            "d2h_item_syncs_per_step": 0.0,
            "takagi_exact_calls_in_probe": 0.0,
        }

    target = GUTTargetBenchmarks.nufit60(spec.ordering, weight_pmns_J=spec.weight_pmns_J)
    batched = BatchedSpin10YukawaTexture(
        extractor,
        batch_size=spec.batch_size,
        mode=spec.mode,
        ordering=spec.ordering,
        include_type_ii=spec.include_type_ii,
        v_ew_gev=target.v_ew_gev,
        seed=spec.seed + 53,
    ).to(dev)
    opt = _opt_helpers_mod._ScaledBatchAdam(batched)

    def _one_step(step_i: int) -> None:
        opt.zero_grad()
        masses, d = batched.forward_with_yukawas()
        obs = compute_flavor_observables(masses, ordering=target.ordering)
        loss_vec, _ = compute_gut_chi2_loss(obs, target, yukawas=d, reg_weight=10.0)
        safe = torch.where(torch.isfinite(loss_vec), loss_vec, torch.zeros_like(loss_vec))
        safe.sum().backward()
        _opt_helpers_mod._clip_grad_per_candidate(batched, 50.0, scales=opt.scales)
        opt.step(2.5e-2)

    # 1 warmup step (not counted)
    _one_step(0)
    torch.cuda.synchronize(dev)

    h2d_allocs = 0
    d2h_item_syncs = 0
    takagi_exact_calls = 0

    orig_torch_tensor = torch.tensor
    orig_tensor_item = torch.Tensor.item
    orig_tak_exact = _takagi_mod._takagi_exact_batch

    def _counted_tensor(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal h2d_allocs
        out = orig_torch_tensor(*args, **kwargs)
        if out.device.type == "cuda":
            h2d_allocs += 1
        return out

    def _counted_item(self: torch.Tensor) -> int | float | bool:
        nonlocal d2h_item_syncs
        if self.device.type == "cuda":
            d2h_item_syncs += 1
        return orig_tensor_item(self)

    def _counted_tak_exact(M_sym: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal takagi_exact_calls
        takagi_exact_calls += 1
        return orig_tak_exact(M_sym)

    torch.tensor = _counted_tensor  # type: ignore[assignment]
    torch.Tensor.item = _counted_item  # type: ignore[method-assign,assignment]
    _takagi_mod._takagi_exact_batch = _counted_tak_exact  # type: ignore[assignment]
    try:
        for step_i in range(1, probe_steps + 1):
            _one_step(step_i)
        torch.cuda.synchronize(dev)
    finally:
        torch.tensor = orig_torch_tensor
        torch.Tensor.item = orig_tensor_item  # type: ignore[method-assign]
        _takagi_mod._takagi_exact_batch = orig_tak_exact

    return {
        "probe_steps": float(probe_steps),
        "h2d_allocs_per_step": h2d_allocs / max(1, probe_steps),
        "d2h_item_syncs_per_step": d2h_item_syncs / max(1, probe_steps),
        "takagi_exact_calls_in_probe": float(takagi_exact_calls),
    }


def _decode_ast_float(sym_dict: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        entry = sym_dict.get(key)
        if entry is None:
            continue
        if hasattr(entry, "model_dump"):
            entry = entry.model_dump()
        if isinstance(entry, dict):
            op = entry.get("op")
            val = entry.get("value")
            if op == "rat" and isinstance(val, dict):
                p, q = val.get("p"), val.get("q", 1)
                if p is not None and q:
                    fv = float(p) / float(q)
                    if math.isfinite(fv):
                        return fv
            if op in {"int", "float"} and isinstance(val, (int, float)):
                fv = float(val)
                if math.isfinite(fv):
                    return fv
    return None


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _extract_physics_snapshot(res: Any, flow_tag: str | None) -> dict[str, Any]:
    rt = res.round_trip
    rg_sym = getattr(rt.bridge, "symbol_dictionary", None) or {}
    uv_sym = getattr(res.uv_package.bridge, "symbol_dictionary", None) or {}
    rg_obs = getattr(getattr(rt, "rg_result", None), "final_observables", None) or {}

    eta_x1e10 = _decode_ast_float(rg_sym, "Lepto_Eta_B_x1e10")
    eta_b = eta_x1e10 * 1e-10 if eta_x1e10 is not None else _decode_ast_float(rg_sym, "RG_Leptogenesis_Eta_B")
    sum_mnu_mev = _decode_ast_float(rg_sym, "Cosmo_Sum_Mnu_meV", "RG_IR_Sum_Mnu_meV")
    m_bb_mev = _decode_ast_float(rg_sym, "RG_IR_M_BetaBeta_meV", "Cosmo_M_BetaBeta_meV")
    log10_tau_p = _decode_ast_float(rg_sym, "Proton_Log10_Tau_e_pi0_Yr", "Proton_Log10_Tau_Yr")
    log10_m_gut = _decode_ast_float(rg_sym, "GUT_Log10_M_GUT_GeV")
    log10_m_i = _decode_ast_float(rg_sym, "GUT_Log10_M_I_GeV")
    min_lam = _decode_ast_float(rg_sym, "RG_Min_Higgs_Lambda")
    delta_cp_deg = _decode_ast_float(uv_sym, "Yukawa_PMNS_DeltaCP_Deg") or _safe_float(
        rg_obs.get("pmns_delta_deg")
    )

    failing = [
        {"op": c.source_op, "disc": _safe_float(c.discrepancy_norm)}
        for c in rt.bridge.commuting_checks
        if not c.exact_symbolic_match
    ]
    mz_brk = {k: _safe_float(v) for k, v in (getattr(rt, "chi2_mz_breakdown", None) or {}).items()}
    return {
        "shooting_iters": int(res.shooting_iterations_run),
        "chi2_mz_history": [_safe_float(x) for x in res.chi2_mz_history],
        "chi2_gut": _safe_float(res.fit.chi2_total),
        "chi2_mz": _safe_float(rt.chi2_mz_total),
        "chi2_mz_breakdown": mz_brk,
        "eta_B_total": _safe_float(eta_b),
        "sum_mnu_mev": _safe_float(sum_mnu_mev),
        "m_betabeta_mev": _safe_float(m_bb_mev),
        "log10_tau_p_yr": _safe_float(log10_tau_p),
        "log10_m_gut": _safe_float(log10_m_gut),
        "log10_m_i": _safe_float(log10_m_i),
        "min_higgs_lambda": _safe_float(min_lam),
        "pmns_delta_deg": _safe_float(delta_cp_deg),
        "sign_sector": list(extract_fit_sign_sector(res.fit)),
        "uv_ok": bool(res.uv_package.accepted),
        "rt_ok": bool(rt.accepted),
        "failing_checks": failing,
        "bridge_hash": str(rt.bridge_hash),
        "boundary_hash": str(res.uv_package.boundary_export.content_hash()),
        "flow_prior_tag": flow_tag,
    }


def _profile_one_workload(
    spec: WorkloadSpec,
    *,
    ckpt_dir: Path | None,
    device: torch.device,
    shared_basis: Any,
    shared_extractor: DifferentiableSpin10MassExtractor,
    probe_steps: int,
) -> dict[str, Any]:
    hp = YukawaAdaptiveHyperparams(
        batch_size=spec.batch_size,
        adam_steps=spec.adam_steps,
        shooting_rounds=spec.shooting_rounds,
        intermediate_chain=spec.intermediate_chain,  # type: ignore[arg-type]
    )
    addon = _proposal_mod.YukawaProposalAddon(
        hyperparams=hp,
        ckpt_root_dir=ckpt_dir if spec.use_flow else None,
        seed=spec.seed,
        device=device,
    )
    # Inject shared pre-built engine so one-time Cl(10,0) init is excluded from round time
    addon._basis = shared_basis
    addon._extractor = shared_extractor

    grid_key = (spec.mode, spec.ordering, spec.include_type_ii, spec.weight_pmns_J)
    addon._cursor = addon._grid.index(grid_key)

    timers = _StageTimers(device=device)
    timers.sync()
    t0 = time.perf_counter()
    with _patch_stage_hooks(timers):
        res = addon.propose_with_shooting([], set())
    timers.sync()
    t_total = time.perf_counter() - t0

    probe = _probe_stage1_cuda_transfers(shared_extractor, spec, probe_steps=probe_steps)
    physics = _extract_physics_snapshot(res, addon._last_flow_version_tag)

    accounted = (
        timers.t_stage1_init_s
        + timers.t_stage1_adam_s
        + timers.t_stage2_lbfgs_s
        + timers.t_stage3_hop_s
        + timers.t_package_s
        + timers.t_lepto_ranker_s
        + timers.t_rg_verify_s
        + timers.t_secondary_sector_s
    )
    t_other = max(0.0, t_total - accounted)
    ms_per_adam = (1e3 * timers.t_stage1_adam_s / timers.adam_steps_total) if timers.adam_steps_total > 0 else 0.0
    ms_per_s2_cand = (
        1e3 * timers.t_stage2_lbfgs_s / timers.stage2_candidates if timers.stage2_candidates > 0 else 0.0
    )
    proj_h2d = probe["h2d_allocs_per_step"] * timers.adam_steps_total
    proj_d2h = probe["d2h_item_syncs_per_step"] * timers.adam_steps_total

    return {
        "name": spec.name,
        "config_label": spec.config_label,
        "seed": spec.seed,
        "init_mode": "flow" if spec.use_flow else "random",
        "hyperparams": {
            "batch_size": spec.batch_size,
            "adam_steps": spec.adam_steps,
            "shooting_rounds": spec.shooting_rounds,
            "intermediate_chain": spec.intermediate_chain,
        },
        "timings": {
            "t_total_s": round(t_total, 4),
            "t_stage1_init_s": round(timers.t_stage1_init_s, 4),
            "t_stage1_adam_s": round(timers.t_stage1_adam_s, 4),
            "ms_per_adam_step": round(ms_per_adam, 4),
            "t_stage2_lbfgs_s": round(timers.t_stage2_lbfgs_s, 4),
            "ms_per_stage2_cand": round(ms_per_s2_cand, 2),
            "t_stage3_hop_s": round(timers.t_stage3_hop_s, 4),
            "t_package_s": round(timers.t_package_s, 4),
            "t_lepto_ranker_s": round(timers.t_lepto_ranker_s, 4),
            "t_rg_verify_s": round(timers.t_rg_verify_s, 4),
            "t_rg_unification_s": round(timers.t_rg_unification_s, 4),
            "t_rg_rk4_s": round(timers.t_rg_rk4_s, 4),
            "t_rg_lepto_ode_s": round(timers.t_rg_lepto_ode_s, 4),
            "t_secondary_sector_s": round(timers.t_secondary_sector_s, 4),
            "t_other_s": round(t_other, 4),
        },
        "counts": {
            "adam_steps_total": timers.adam_steps_total,
            "global_shots": timers.global_shots,
            "local_shots": timers.local_shots,
            "stage2_candidates": timers.stage2_candidates,
            "stage2_lbfgs_nfev": timers.stage2_lbfgs_nfev,
            "stage3_hops": timers.stage3_hops,
            "stage3_lbfgs_nfev": timers.stage3_lbfgs_nfev,
            "lepto_ranker_calls": timers.lepto_ranker_calls,
            "rg_unification_calls": timers.rg_unification_calls,
            "takagi_exact_fallback_calls": timers.takagi_exact_fallback_calls,
            "takagi_exact_fallback_slices": timers.takagi_exact_fallback_slices,
        },
        "cuda_probe": {
            "probe_steps": int(probe["probe_steps"]),
            "h2d_allocs_per_step": round(probe["h2d_allocs_per_step"], 2),
            "d2h_item_syncs_per_step": round(probe["d2h_item_syncs_per_step"], 2),
            "projected_stage1_h2d_allocs": int(round(proj_h2d)),
            "projected_stage1_d2h_syncs": int(round(proj_d2h)),
            "takagi_exact_calls_in_probe": int(probe["takagi_exact_calls_in_probe"]),
        },
        "physics": physics,
    }


def _git_head() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _fmt_opt(val: float | None, fmt: str = ".2f") -> str:
    if val is None or not math.isfinite(val):
        return "nan"
    return format(val, fmt)


def _render_markdown(
    report: dict[str, Any],
    baseline: dict[str, Any] | None = None,
) -> str:
    meta = report["meta"]
    lines = [
        f"# Spin(10) Yukawa Round Performance Report — `{meta['label']}`",
        "",
        f"- **Timestamp (UTC):** {meta['timestamp_utc']}",
        f"- **Git HEAD:** `{meta['git_head']}`",
        f"- **Device:** `{meta['device_name']}` (`{meta['device']}`, PyTorch `{meta['torch_version']}`)",
        f"- **CPUs:** {meta['cpu_count']}",
        f"- **TF32 Disabled:** `matmul={not meta['allow_tf32_matmul']}`, `cudnn={not meta['allow_tf32_cudnn']}`",
        f"- **One-Time Engine Init (`Spin10YukawaBasis`):** `{meta['t_engine_init_s']:.3f} s`",
        f"- **M1|IO|TypeI Flow Gate Status:** `{meta['m1_io_flow_status']}`",
        "",
        "## 1. Wall-Clock Stage Breakdown (Pass A)",
        "",
        "| Workload | Init | Total (s) | Stage1 Init (s) | Stage1 Adam (s / ms·step) | Stage2 L-BFGS (s / ms·cand) | Stage3 Hop (s) | RG Total (s) | RG Unif / RK4 / LeptoODE (s) | Ranker (s) | SecRG (s) |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for w in report["workloads"]:
        t = w["timings"]
        lines.append(
            f"| `{w['name']}` | {w['init_mode']} | **{t['t_total_s']:.2f}** | {t['t_stage1_init_s']:.2f} "
            f"| {t['t_stage1_adam_s']:.2f} ({t['ms_per_adam_step']:.2f}) "
            f"| {t['t_stage2_lbfgs_s']:.2f} ({t['ms_per_stage2_cand']:.0f}) "
            f"| {t['t_stage3_hop_s']:.2f} | {t['t_rg_verify_s']:.2f} "
            f"| {t['t_rg_unification_s']:.2f} / {t['t_rg_rk4_s']:.2f} / {t['t_rg_lepto_ode_s']:.2f} "
            f"| {t['t_lepto_ranker_s']:.3f} | {t['t_secondary_sector_s']:.2f} |"
        )

    lines += [
        "",
        "## 2. Stage-1 CUDA Syncs, H2D Allocations & L-BFGS Evaluation Counts",
        "",
        "| Workload | Shots (G/L) | Adam Steps | S2 Cands (nfev) | S3 Hops (nfev) | RG Unif Calls | Stage1 H2D/step (proj) | Stage1 D2H `.item()`/step (proj) | Takagi Exact Fallbacks (slices) |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for w in report["workloads"]:
        c = w["counts"]
        p = w["cuda_probe"]
        lines.append(
            f"| `{w['name']}` | {c['global_shots']}/{c['local_shots']} | {c['adam_steps_total']} "
            f"| {c['stage2_candidates']} ({c['stage2_lbfgs_nfev']}) "
            f"| {c['stage3_hops']} ({c['stage3_lbfgs_nfev']}) "
            f"| {c['rg_unification_calls']} "
            f"| {p['h2d_allocs_per_step']:.1f} ({p['projected_stage1_h2d_allocs']}) "
            f"| {p['d2h_item_syncs_per_step']:.1f} ({p['projected_stage1_d2h_syncs']}) "
            f"| {c['takagi_exact_fallback_calls']} ({c['takagi_exact_fallback_slices']}) |"
        )

    lines += [
        "",
        "## 3. Physics & Numerical Parity Snapshot",
        "",
        "| Workload | Flow Tag | Iters | `chi2_gut` | `chi2_mz` | `eta_B` | `uv_ok` | `rt_ok` | Sign Sector | Failing Checks |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :--- |",
    ]
    for w in report["workloads"]:
        ph = w["physics"]
        fail_s = ", ".join(f"{f['op']}={_fmt_opt(f['disc'], '.2e')}" for f in ph["failing_checks"]) or "none"
        lines.append(
            f"| `{w['name']}` | `{ph['flow_prior_tag'] or 'none'}` | {ph['shooting_iters']} "
            f"| {_fmt_opt(ph['chi2_gut'])} | {_fmt_opt(ph['chi2_mz'])} "
            f"| {_fmt_opt(ph['eta_B_total'], '.2e')} | {ph['uv_ok']} | {ph['rt_ok']} "
            f"| `{ph['sign_sector']}` | {fail_s} |"
        )

    if baseline is not None:
        base_map = {w["name"]: w for w in baseline.get("workloads", [])}
        lines += [
            "",
            f"## 4. Comparison vs Baseline (`{baseline.get('meta', {}).get('label', 'baseline')}`)",
            "",
            "| Workload | Base (s) | New (s) | Speedup | `Δchi2_gut` | `Δchi2_mz` | `uv/rt` Parity | Hash Match |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
        ]
        for w in report["workloads"]:
            bw = base_map.get(w["name"])
            if bw is None:
                continue
            bt = bw["timings"]["t_total_s"]
            nt = w["timings"]["t_total_s"]
            spd = bt / nt if nt > 0 else float("inf")
            bp, np_ = bw["physics"], w["physics"]
            dg = (
                np_["chi2_gut"] - bp["chi2_gut"]
                if (np_["chi2_gut"] is not None and bp["chi2_gut"] is not None)
                else None
            )
            dm = (
                np_["chi2_mz"] - bp["chi2_mz"]
                if (np_["chi2_mz"] is not None and bp["chi2_mz"] is not None)
                else None
            )
            gate_eq = (np_["uv_ok"] == bp["uv_ok"]) and (np_["rt_ok"] == bp["rt_ok"])
            hash_eq = np_["bridge_hash"] == bp["bridge_hash"]
            lines.append(
                f"| `{w['name']}` | {bt:.2f} | {nt:.2f} | **{spd:.2f}x** "
                f"| {_fmt_opt(dg, '+.3e')} | {_fmt_opt(dm, '+.3e')} | {gate_eq} | {hash_eq} |"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile Spin(10) Yukawa shooting rounds.")
    parser.add_argument("--workloads", nargs="+", choices=[w.name for w in DEFAULT_WORKLOADS], default=None)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--ckpt-dir", type=Path, default=Path("./blackboard_checkpoints"))
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--adam-steps", type=int, default=None)
    parser.add_argument("--shooting-rounds", type=int, default=None)
    parser.add_argument("--probe-steps", type=int, default=10)
    parser.add_argument("--label", type=str, default="baseline")
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--compare-json", type=Path, default=None)
    args = parser.parse_args()

    # Enforce Hard Invariant 1: strictly disable TF32 on CUDA
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    dev_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"

    selected = [
        dataclasses.replace(
            w,
            batch_size=args.batch_size if args.batch_size is not None else w.batch_size,
            adam_steps=args.adam_steps if args.adam_steps is not None else w.adam_steps,
            shooting_rounds=(
                args.shooting_rounds if args.shooting_rounds is not None else w.shooting_rounds
            ),
        )
        for w in DEFAULT_WORKLOADS
        if args.workloads is None or w.name in args.workloads
    ]

    from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_init0 = time.perf_counter()
    shared_basis = Spin10YukawaBasis(device=dev)
    shared_extractor = DifferentiableSpin10MassExtractor(shared_basis).to(dev)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_engine_init = time.perf_counter() - t_init0

    # Check whether M1|IO|TypeI flow prior is gated off (informational)
    m1_io_cfg = OptimizerConfig(mode="M1_10_126", ordering="IO", include_type_ii=False)
    m1_io_flow, m1_io_tag = load_gated_flow_prior(args.ckpt_dir, shared_extractor, m1_io_cfg, dev)
    m1_io_status = f"loaded:{m1_io_tag}" if m1_io_flow is not None else "skipped_by_validation_gate"

    print(
        f"[profile] device={dev_name} ({dev}) cpus={os.cpu_count()} "
        f"engine_init={t_engine_init:.3f}s workloads={[w.name for w in selected]}",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    for spec in selected:
        print(f"[profile] running {spec.name} ({spec.config_label}, seed={spec.seed}) ...", flush=True)
        row = _profile_one_workload(
            spec,
            ckpt_dir=args.ckpt_dir,
            device=dev,
            shared_basis=shared_basis,
            shared_extractor=shared_extractor,
            probe_steps=args.probe_steps,
        )
        t = row["timings"]
        ph = row["physics"]
        print(
            f"[profile] done {spec.name}: total={t['t_total_s']:.2f}s | "
            f"s1_adam={t['t_stage1_adam_s']:.2f}s ({t['ms_per_adam_step']:.2f}ms/st) | "
            f"s2_lbfgs={t['t_stage2_lbfgs_s']:.2f}s | s3_hop={t['t_stage3_hop_s']:.2f}s | "
            f"rg={t['t_rg_verify_s']:.2f}s | c2_gut={_fmt_opt(ph['chi2_gut'])} "
            f"c2_mz={_fmt_opt(ph['chi2_mz'])} uv={ph['uv_ok']} rt={ph['rt_ok']}",
            flush=True,
        )
        results.append(row)

    report: dict[str, Any] = {
        "meta": {
            "label": args.label,
            "timestamp_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_head": _git_head(),
            "device": str(dev),
            "device_name": dev_name,
            "cpu_count": os.cpu_count() or 1,
            "torch_version": torch.__version__,
            "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
            "t_engine_init_s": round(t_engine_init, 4),
            "m1_io_flow_status": m1_io_status,
        },
        "workloads": results,
    }

    baseline: dict[str, Any] | None = None
    if args.compare_json is not None and args.compare_json.exists():
        baseline = json.loads(args.compare_json.read_text(encoding="utf-8"))

    md = _render_markdown(report, baseline=baseline)
    print("\n" + md, flush=True)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
