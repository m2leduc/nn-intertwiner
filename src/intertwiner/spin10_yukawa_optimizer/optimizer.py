from __future__ import annotations

import dataclasses
import itertools
import math
import os
import time
from collections.abc import Callable, Sequence
from typing import Any

import torch

from intertwiner.clifford_yukawa_generator import TextureParameterCodec, warm_start_batched_texture
from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
from intertwiner.spin10_yukawa_observables import (
    BatchedSpin10YukawaTexture,
    DifferentiableSpin10MassExtractor,
    GUTTargetBenchmarks,
    NeutrinoOrdering,
    TextureMode,
    compute_flavor_observables,
    compute_gut_chi2_loss,
)

from .helpers import (
    _clip_grad_per_candidate,
    _extract_single_candidate,
    _perturb_single_model,
    _polish_lbfgs,
    _polish_stage2_candidates,
    _reseed_stalled_candidates,
    _ScaledBatchAdam,
    _seed_warm_slots,
)
from .models import OptimizerConfig, YukawaFitResult
from .packaging import _package_fit_result
from .survivors import harvest_distinct_survivors

# =============================================================================
# 5. Main 3-Stage Single-GPU Optimizer & Multi-Config Sweep Driver
# =============================================================================

# For small/medium FP64 batches (3x3 / 16x16 complex128), multicore AVX LAPACK
# outperforms cuSOLVER batched SVD on consumer GPUs; larger batches stay on CUDA
# so datacenter FP64 GPUs (A100/H100) scale naturally.
STAGE1_CPU_MAX_BATCH_SIZE: int = 256


def _apply_m3_sign_sector_policy(
    batched: BatchedSpin10YukawaTexture,
    config: OptimizerConfig,
    stage1_dev: torch.device,
) -> None:
    """Apply either diagnostic `locked_sign_sector` or soft `priority_sign_sectors` enrichment."""
    if config.locked_sign_sector is not None:
        s0, s1, s2, svl = config.locked_sign_sector
        y_vec = [1.0 if s >= 0 else -1.0 for s in (s0, s1, s2)]
        vl_val = (1.0 if svl >= 0 else -1.0) if config.include_type_ii else 1.0
        with torch.no_grad():
            batched.y126_diag_signs.copy_(
                torch.tensor([y_vec], dtype=torch.float64, device=stage1_dev).expand(config.batch_size, 3)
            )
            batched.vL_sign.fill_(vl_val)
        return

    if not config.priority_sign_sectors:
        return

    # Preserve uniform coverage of all 8 y126 sectors (x both vL=+-1 for Type-I+II)
    # in leading slots; enrich only the remaining tail slots evenly across priority sectors & vL=+-1.
    n_full = 16 if config.include_type_ii else 8
    n_uniform = min(
        config.batch_size,
        max(n_full, (config.batch_size // 2 // n_full) * n_full),
    )
    n_extra = config.batch_size - n_uniform
    if n_extra <= 0:
        return

    prio = tuple(
        (1.0 if s0 >= 0 else -1.0, 1.0 if s1 >= 0 else -1.0, 1.0 if s2 >= 0 else -1.0)
        for s0, s1, s2 in config.priority_sign_sectors
    )
    n_prio = len(prio)
    tail_y: list[list[float]] = []
    tail_vl: list[float] = []
    for i in range(n_extra):
        s_vec = prio[i % n_prio]
        vl_s = (1.0 if ((i // n_prio) % 2 == 0) else -1.0) if config.include_type_ii else 1.0
        tail_y.append(list(s_vec))
        tail_vl.append(vl_s)
    with torch.no_grad():
        batched.y126_diag_signs[n_uniform:].copy_(
            torch.tensor(tail_y, dtype=torch.float64, device=stage1_dev)
        )
        batched.vL_sign[n_uniform:].copy_(
            torch.tensor(tail_vl, dtype=torch.float64, device=stage1_dev)
        )


def optimize_spin10_yukawa_texture(
    extractor: DifferentiableSpin10MassExtractor,
    config: OptimizerConfig,
    *,
    base_target: GUTTargetBenchmarks | None = None,
    flow_prior: Any | None = None,
    init_state_dict: dict[str, torch.Tensor] | None = None,
    candidate_ranker: Callable[[BatchedSpin10YukawaTexture, float], tuple[Any, ...]] | None = None,
) -> YukawaFitResult:
    """
    Fit one Spin(10) Yukawa configuration in 3 stages on GPU/CPU:
      Stage 1: Batched parallel AdamW (B candidates) + cosine LR + elitist reseeding.
      Stage 2: Top-K candidate extraction & FP64 strong-Wolfe L-BFGS polish.
      Stage 3: Controlled basin-hopping around the best minimum + L-BFGS re-polish.
    """
    t0 = time.perf_counter()
    dev = extractor.device
    cpu_extractor = extractor.to_cpu_clone()
    use_cpu_stage1 = dev.type == "cuda" and config.batch_size <= STAGE1_CPU_MAX_BATCH_SIZE
    stage1_extractor = cpu_extractor if use_cpu_stage1 else extractor
    stage1_dev = stage1_extractor.device
    base = (
        base_target.with_ordering(config.ordering)
        if base_target is not None
        else GUTTargetBenchmarks.nufit60(config.ordering)
    )
    target = dataclasses.replace(base, weight_pmns_J=config.weight_pmns_J)
    gen = torch.Generator(device=stage1_dev).manual_seed(config.seed + 1009)

    # --- Stage 1: Batched Multi-Start AdamW (Hybrid Top-B when flow_prior provided) ---
    n_flow_keep = 0
    if flow_prior is not None:
        m_flow = warm_start_batched_texture(
            flow_prior,
            extractor,
            target,
            batch_size=config.batch_size,
            mode=config.mode,
            include_type_ii=config.include_type_ii,
            flow_fraction=1.0,
            seed=config.seed,
        )
        m_rand = BatchedSpin10YukawaTexture(
            extractor,
            batch_size=config.batch_size,
            mode=config.mode,
            ordering=config.ordering,
            include_type_ii=config.include_type_ii,
            v_ew_gev=target.v_ew_gev,
            seed=config.seed + 313,
        ).to(dev)
        # Apply M3 sign-sector policy to fresh random candidates BEFORE scoring;
        # never overwrite conditioned sign buffers of flow_prior slots unless locked_sign_sector is set.
        if config.mode == "M3_10_126_120_scpv":
            _apply_m3_sign_sector_policy(m_rand, config, dev)
            if config.locked_sign_sector is not None:
                _apply_m3_sign_sector_policy(m_flow, config, dev)
        with torch.no_grad():
            masses_f, d_f = m_flow.forward_with_yukawas()
            c_f, _ = compute_gut_chi2_loss(
                compute_flavor_observables(masses_f, ordering=target.ordering),
                target,
                yukawas=d_f,
                reg_weight=config.reg_weight,
            )
            masses_r, d_r = m_rand.forward_with_yukawas()
            c_r, _ = compute_gut_chi2_loss(
                compute_flavor_observables(masses_r, ordering=target.ordering),
                target,
                yukawas=d_r,
                reg_weight=config.reg_weight,
            )
            codec = TextureParameterCodec(
                extractor, mode=config.mode, include_type_ii=config.include_type_ii
            )
            # Reserve >=50% (75% on M3 to preserve Sylvester sign sectors) for top fresh random seeds
            max_flow_frac = 0.25 if config.mode == "M3_10_126_120_scpv" else 0.50
            n_flow_keep = min(config.batch_size, int(round(config.batch_size * max_flow_frac)))
            n_rand_keep = config.batch_size - n_flow_keep
            if n_flow_keep > 0:
                c_f_safe = torch.where(torch.isfinite(c_f), c_f, torch.full_like(c_f, 1e30))
                c_r_safe = torch.where(torch.isfinite(c_r), c_r, torch.full_like(c_r, 1e30))

                def _select_indices(
                    scores: torch.Tensor, mdl: BatchedSpin10YukawaTexture, k: int
                ) -> torch.Tensor:
                    if config.mode != "M3_10_126_120_scpv" or k >= scores.numel():
                        return torch.topk(scores, k=k, largest=False).indices
                    order_s = torch.argsort(scores).tolist()
                    ys = mdl.y126_diag_signs.detach().cpu().tolist()
                    vs = mdl.vL_sign.detach().cpu().tolist()
                    buckets: dict[tuple[int, int, int, int], list[int]] = {}
                    for i_s in order_s:
                        sec = (
                            1 if ys[i_s][0] >= 0.0 else -1,
                            1 if ys[i_s][1] >= 0.0 else -1,
                            1 if ys[i_s][2] >= 0.0 else -1,
                            1 if vs[i_s] >= 0.0 else -1,
                        )
                        buckets.setdefault(sec, []).append(int(i_s))
                    picked: list[int] = []
                    sec_keys = list(buckets.keys())
                    depth = 0
                    while len(picked) < k:
                        progressed = False
                        for sk in sec_keys:
                            if depth < len(buckets[sk]):
                                picked.append(buckets[sk][depth])
                                progressed = True
                                if len(picked) >= k:
                                    break
                        if not progressed:
                            break
                        depth += 1
                    return torch.tensor(picked, dtype=torch.long, device=scores.device)

                f_idx = _select_indices(c_f_safe, m_flow, n_flow_keep)
                r_idx = _select_indices(c_r_safe, m_rand, n_rand_keep)
                theta_keep = torch.cat(
                    [codec.pack(m_rand)[r_idx], codec.pack(m_flow)[f_idx]], dim=0
                )
                y126_keep = torch.cat(
                    [m_rand.y126_diag_signs[r_idx], m_flow.y126_diag_signs[f_idx]], dim=0
                )
                vl_keep = torch.cat([m_rand.vL_sign[r_idx], m_flow.vL_sign[f_idx]], dim=0)
                codec.unpack_into(m_rand, theta_keep)
                m_rand.y126_diag_signs.copy_(y126_keep)
                m_rand.vL_sign.copy_(vl_keep)
        batched = m_rand
        if use_cpu_stage1:
            object.__setattr__(batched, "extractor", stage1_extractor)
            batched = batched.to(stage1_dev)
    else:
        batched = BatchedSpin10YukawaTexture(
            stage1_extractor,
            batch_size=config.batch_size,
            mode=config.mode,
            ordering=config.ordering,
            include_type_ii=config.include_type_ii,
            v_ew_gev=target.v_ew_gev,
            seed=config.seed,
        ).to(stage1_dev)
        if config.mode == "M3_10_126_120_scpv":
            _apply_m3_sign_sector_policy(batched, config, stage1_dev)

    single_warm: BatchedSpin10YukawaTexture | None = None
    if init_state_dict is not None:
        single_warm = BatchedSpin10YukawaTexture(
            stage1_extractor,
            batch_size=1,
            mode=config.mode,
            ordering=config.ordering,
            include_type_ii=config.include_type_ii,
            v_ew_gev=target.v_ew_gev,
            seed=config.seed,
        ).to(stage1_dev)
        single_warm.load_state_dict(init_state_dict, strict=True)
        if config.mode == "M3_10_126_120_scpv" and config.locked_sign_sector is not None:
            _apply_m3_sign_sector_policy(single_warm, config, stage1_dev)
        n_full = 16 if config.include_type_ii else 8
        if (
            config.mode == "M3_10_126_120_scpv"
            and config.locked_sign_sector is None
            and config.batch_size > n_full
        ):
            # Preserve the full all-8 (or all-16) Sylvester coverage floor in [0:n_full]
            # and keep conditioned flow_prior slots in [B - n_flow_keep : B] untouched.
            avail_warm = max(1, config.batch_size - n_full - n_flow_keep)
            n_warm = min(max(1, config.batch_size // 2), avail_warm)
            warm_start = min(n_full, max(0, config.batch_size - n_warm - n_flow_keep))
            _seed_warm_slots(batched, single_warm, n_warm, gen, start_slot=warm_start)
        else:
            max_warm = max(1, config.batch_size - n_flow_keep) if config.batch_size > 1 else 1
            n_warm = min(max(1, config.batch_size // 2), max_warm)
            _seed_warm_slots(batched, single_warm, n_warm, gen, start_slot=0)

    opt = _ScaledBatchAdam(batched)
    eta_min = config.adam_lr * 1e-3
    last_loss_vec = torch.full((config.batch_size,), float("inf"), dtype=torch.float64, device=stage1_dev)
    allow_global_reseed = config.mode != "M3_10_126_120_scpv"

    s1_orig_threads: int | None = None
    if stage1_dev.type == "cpu" and config.adam_steps > 0:
        s1_threads = min(8, max(1, (os.cpu_count() or 4) // 2))
        s1_orig_threads = torch.get_num_threads()
        if s1_orig_threads != s1_threads:
            torch.set_num_threads(s1_threads)
    try:
        for step in range(1, config.adam_steps + 1):
            opt.zero_grad()
            masses, d = batched.forward_with_yukawas()
            obs = compute_flavor_observables(masses, ordering=target.ordering)
            # Mild regularizer ramp during first 20% of Adam lets hierarchy align first
            ramp = min(1.0, step / max(1.0, 0.2 * config.adam_steps))
            loss_vec, _ = compute_gut_chi2_loss(
                obs, target, yukawas=d, reg_weight=config.reg_weight * ramp
            )
            last_loss_vec = loss_vec.detach()

            safe_loss = torch.where(torch.isfinite(loss_vec), loss_vec, torch.zeros_like(loss_vec))
            safe_loss.sum().backward()
            _clip_grad_per_candidate(batched, config.max_grad_norm, scales=opt.scales)
            lr_t = eta_min + 0.5 * (config.adam_lr - eta_min) * (
                1.0 + math.cos(math.pi * (step - 1) / max(1, config.adam_steps))
            )
            opt.step(lr_t)

            if (
                allow_global_reseed
                and config.reseed_every > 0
                and (step % config.reseed_every == 0)
                and step < config.adam_steps
            ):
                _reseed_stalled_candidates(
                    batched, opt, last_loss_vec, noise_scale=config.reseed_noise_scale, gen=gen
                )
    finally:
        if s1_orig_threads is not None and torch.get_num_threads() != s1_orig_threads:
            torch.set_num_threads(s1_orig_threads)

    # Rank final Adam candidates with full regularizer weight
    with torch.no_grad():
        masses_fin, d_fin = batched.forward_with_yukawas()
        obs_fin = compute_flavor_observables(masses_fin, ordering=target.ordering)
        final_vec, _ = compute_gut_chi2_loss(
            obs_fin, target, yukawas=d_fin, reg_weight=config.reg_weight
        )
        ranking_vals = torch.where(torch.isfinite(final_vec), final_vec, torch.full_like(final_vec, 1e30))
        order = torch.argsort(ranking_vals).tolist()
        k_polish = max(1, min(config.top_k_polish, config.batch_size))
        if config.mode == "M3_10_126_120_scpv" and config.batch_size > 1:
            k_target = (
                max(k_polish, min(8, config.batch_size))
                if (candidate_ranker is not None and init_state_dict is None)
                else k_polish
            )
            y126_s = batched.y126_diag_signs.detach().cpu().tolist()
            vl_s = batched.vL_sign.detach().cpu().tolist()
            seen_sectors: set[tuple[int, int, int, int]] = set()
            top_indices: list[int] = []
            for idx_i in order:
                sec = (
                    1 if y126_s[idx_i][0] >= 0.0 else -1,
                    1 if y126_s[idx_i][1] >= 0.0 else -1,
                    1 if y126_s[idx_i][2] >= 0.0 else -1,
                    (1 if vl_s[idx_i] >= 0.0 else -1) if config.include_type_ii else 1,
                )
                if sec not in seen_sectors:
                    seen_sectors.add(sec)
                    top_indices.append(int(idx_i))
                    if len(top_indices) >= k_target:
                        break
            for idx_i in order:
                if len(top_indices) >= k_target:
                    break
                if int(idx_i) not in top_indices:
                    top_indices.append(int(idx_i))
        else:
            top_indices = [int(i) for i in order[:k_polish]]

    # --- Stage 2: Top-K High-Precision L-BFGS Polish (Offloaded & Parallelized on CPU) ---
    stage2_candidates: list[BatchedSpin10YukawaTexture] = [
        _extract_single_candidate(batched, int(idx), target_extractor=cpu_extractor)
        for idx in top_indices
    ]
    if single_warm is not None and (config.adam_steps > 0 or config.batch_size > 1):
        stage2_candidates.append(
            _extract_single_candidate(single_warm, 0, target_extractor=cpu_extractor)
        )

    polished_survivors = _polish_stage2_candidates(
        stage2_candidates,
        target,
        max_iter=config.lbfgs_steps,
        reg_weight=config.reg_weight,
        polish_fn=_polish_lbfgs,
    )
    assert polished_survivors

    survivor_records: list[tuple[tuple[Any, ...], int, float, BatchedSpin10YukawaTexture]]
    if candidate_ranker is not None:
        survivor_records = [
            (candidate_ranker(cand, val), slot_idx, val, cand)
            for slot_idx, (val, cand) in enumerate(polished_survivors)
        ]
    else:
        survivor_records = [
            ((0, val if math.isfinite(val) else float("inf")), slot_idx, val, cand)
            for slot_idx, (val, cand) in enumerate(polished_survivors)
        ]
    best_rank, _, _, best_model = min(survivor_records, key=lambda item: (item[0], item[1]))

    # --- Stage 3: Basin-Hopping Perturbation + L-BFGS Re-Polish (on CPU) ---
    hop_lbfgs_steps = 0 if config.lbfgs_steps <= 0 else max(20, config.lbfgs_steps // 2)
    hop_gen = torch.Generator(device="cpu").manual_seed(config.seed + 2027)
    orig_threads = torch.get_num_threads() if config.basin_hops > 0 else None
    if orig_threads is not None and orig_threads != 1:
        torch.set_num_threads(1)
    try:
        for hop in range(config.basin_hops):
            hop_scale = config.hop_noise_scale * (0.7 ** hop)
            hopped = _perturb_single_model(best_model, hop_scale, hop_gen)
            val = _polish_lbfgs(
                hopped, target, max_iter=hop_lbfgs_steps, reg_weight=config.reg_weight
            )
            hop_rank: tuple[Any, ...] = (
                candidate_ranker(hopped, val)
                if candidate_ranker is not None
                else (0, val if math.isfinite(val) else float("inf"))
            )
            survivor_records.append((hop_rank, len(survivor_records), val, hopped))
            if hop_rank < best_rank:
                best_rank = hop_rank
                best_model = hopped
    finally:
        if orig_threads is not None and orig_threads != 1:
            torch.set_num_threads(orig_threads)

    elapsed = time.perf_counter() - t0
    primary_fit = _package_fit_result(best_model, config, target, elapsed)

    # Harvest up to 3 distinct non-winning Stage-2/3 polished basins
    sec_fits = harvest_distinct_survivors(
        survivor_records,
        best_model=best_model,
        config=config,
        target=target,
        max_secondary=3,
    )
    if sec_fits:
        return dataclasses.replace(primary_fit, secondary_fits=sec_fits)

    return primary_fit

def run_spin10_texture_sweep(
    *,
    modes: Sequence[TextureMode] = ("M1_10_126", "M3_10_126_120_scpv"),
    orderings: Sequence[NeutrinoOrdering] = ("NO", "IO"),
    seesaw_type_ii_flags: Sequence[bool] = (False, True),
    pmns_cp_weights: Sequence[float] = (0.0, 1.0),
    batch_size: int = 64,
    adam_steps: int = 600,
    top_k_polish: int = 4,
    lbfgs_steps: int = 80,
    basin_hops: int = 3,
    base_target: GUTTargetBenchmarks | None = None,
    seed: int = 42,
    device: torch.device | None = None,
) -> list[YukawaFitResult]:
    """
    Sweep all requested combinations of (TextureMode, NeutrinoOrdering, Type-I vs
    Type-I+II, free vs constrained delta_CP) on a single shared Cl(10,0)
    Spin10YukawaBasis, returning results ranked by physical viability first, then
    lowest chi2_total.
    """
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    basis = Spin10YukawaBasis(device=dev)
    extractor = DifferentiableSpin10MassExtractor(basis).to(dev)

    results: list[YukawaFitResult] = []
    for run_idx, (mode, ordering, use_t2, w_cp) in enumerate(
        itertools.product(modes, orderings, seesaw_type_ii_flags, pmns_cp_weights)
    ):
        cfg = OptimizerConfig(
            mode=mode,
            ordering=ordering,
            include_type_ii=use_t2,
            weight_pmns_J=w_cp,
            batch_size=batch_size,
            adam_steps=adam_steps,
            top_k_polish=top_k_polish,
            lbfgs_steps=lbfgs_steps,
            basin_hops=basin_hops,
            seed=seed + 37 * run_idx,
        )
        results.append(optimize_spin10_yukawa_texture(extractor, cfg, base_target=base_target))

    results.sort(
        key=lambda r: (
            0 if r.viability.all_gates_passed else 1,
            r.chi2_total if math.isfinite(r.chi2_total) else float("inf"),
        )
    )
    return results

def format_sweep_table(results: Sequence[YukawaFitResult]) -> str:
    header = (
        f"{'Configuration':42s} | {'chi2':>8s} | {'dof':>4s} | {'viable':>6s} | "
        f"{'max|Y|':>6s} | {'sum_mnu':>10s} | {'dCP_l(deg)':>10s} | {'m_bb(meV)':>9s} | {'t(s)':>5s}"
    )
    lines = [header, "-" * len(header)]
    for r in results:
        v, obs = r.viability, r.observables_summary
        chi2_str = f"{r.chi2_total:8.2f}" if math.isfinite(r.chi2_total) else f"{'NaN':>8s}"
        lines.append(
            f"{r.config.label:42s} | {chi2_str} | {r.dof:4d} | {str(v.all_gates_passed):>6s} | "
            f"{v.max_yukawa_abs:6.2f} | {1e3 * v.sum_m_nu_ev:7.1f}meV | "
            f"{obs['pmns_delta_deg']:10.1f} | {1e3 * obs['m_betabeta_ev']:9.2f} | {r.elapsed_sec:5.1f}"
        )
    return "\n".join(lines)
