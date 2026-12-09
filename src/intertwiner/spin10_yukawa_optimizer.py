from __future__ import annotations

import dataclasses
import itertools
import logging
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
from intertwiner.spin10_yukawa_observables import (
    BatchedSpin10YukawaTexture,
    DifferentiableSpin10MassExtractor,
    ExtractedMassMatrices,
    FlavorObservables,
    GUTTargetBenchmarks,
    NeutrinoOrdering,
    TextureMode,
    compute_flavor_observables,
    compute_gut_chi2_loss,
)

logger = logging.getLogger(__name__)

class _NonFiniteLossError(Exception):
    """Internal sentinel raised inside L-BFGS closure on non-finite loss."""

# =============================================================================
# 1. Optimizer Configuration, Viability Gate & Result Dataclasses
# =============================================================================

@dataclass(frozen=True)
class OptimizerConfig:
    mode: TextureMode = "M1_10_126"
    ordering: NeutrinoOrdering = "NO"
    include_type_ii: bool = False
    weight_pmns_J: float = 0.0
    batch_size: int = 64
    adam_steps: int = 600
    adam_lr: float = 2.5e-2
    max_grad_norm: float = 15.0
    reseed_every: int = 150
    reseed_noise_scale: float = 0.12
    top_k_polish: int = 4
    lbfgs_steps: int = 80
    basin_hops: int = 3
    hop_noise_scale: float = 0.08
    reg_weight: float = 10.0
    seed: int = 42

    @property
    def label(self) -> str:
        ss = "TypeI+II" if self.include_type_ii else "TypeI"
        cp = f"Jcp={self.weight_pmns_J:g}" if self.weight_pmns_J > 0 else "delta_pred"
        return f"{self.mode}|{self.ordering}|{ss}|{cp}"

@dataclass(frozen=True)
class ViabilityReport:
    max_yukawa_abs: float
    is_perturbative: bool
    color_universality_err: float
    mr1_gev: float
    mr3_gev: float
    leptogenesis_ok: bool
    sub_gut_mr_ok: bool
    type_ii_fraction: float
    sum_m_nu_ev: float
    all_gates_passed: bool
    max_yukawa_spec: float = 0.0

@dataclass(frozen=True)
class YukawaFitResult:
    config: OptimizerConfig
    chi2_total: float
    loss_total: float
    n_observables: int
    n_free_params: int
    chi2_breakdown: dict[str, float]
    viability: ViabilityReport
    # Extracted best-fit complex/real numpy arrays (ready for BridgeMorphism in Iteration 3)
    Y10: np.ndarray
    Y126: np.ndarray
    Y120: np.ndarray | None
    v10: np.ndarray
    v126: np.ndarray
    v120: np.ndarray | None
    M_u: np.ndarray
    M_d: np.ndarray
    M_e: np.ndarray
    M_nu_D: np.ndarray
    M_R: np.ndarray
    M_L: np.ndarray
    M_nu_light_ev: np.ndarray
    observables_summary: dict[str, Any]
    state_dict: dict[str, torch.Tensor]
    elapsed_sec: float
    n_effective_params: int = 0
    dof: int = 0
    is_underconstrained: bool = False
    v126_ew: np.ndarray | None = None
    v126_dr: np.ndarray | None = None
    v126_dl: np.ndarray | None = None

# =============================================================================
# 2. Per-Candidate Gradient Clipping, Reseeding & State Utilities
# =============================================================================

def _clip_grad_per_candidate(
    model: BatchedSpin10YukawaTexture, max_norm: float
) -> None:
    """Sanitize NaNs and clip L2 grad norm independently for each batch candidate."""
    B = model.batch_size
    active_params = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
    if not active_params:
        return

    dev = active_params[0].device
    norm_sq = torch.zeros(B, dtype=torch.float64, device=dev)
    for p in active_params:
        grad = p.grad
        assert grad is not None
        grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        flat = grad.reshape(B, -1)
        norm_sq = norm_sq + torch.sum(flat * flat, dim=-1)

    norms = torch.sqrt(norm_sq + 1e-30)
    scales = torch.clamp(max_norm / norms, max=1.0)
    for p in active_params:
        grad = p.grad
        assert grad is not None
        view_shape = (B,) + (1,) * (grad.ndim - 1)
        grad.mul_(scales.view(view_shape))

def _reseed_stalled_candidates(
    model: BatchedSpin10YukawaTexture,
    opt: torch.optim.AdamW,
    loss_vec: torch.Tensor,
    *,
    noise_scale: float,
    gen: torch.Generator,
) -> int:
    """
    Replace NaN and worst-quartile candidates with perturbed clones of top elites,
    resetting Adam moments strictly on replaced batch indices.
    """
    B = model.batch_size
    if B < 4:
        return 0

    with torch.no_grad():
        finite_mask = torch.isfinite(loss_vec)
        finite_idx = torch.nonzero(finite_mask, as_tuple=False).squeeze(-1)
        if finite_idx.numel() == 0:
            # Recover from an all-NaN batch via fresh reinitialization and full Adam moment reset
            fresh_seed = int(torch.randint(1, 1_000_000, (1,), device=loss_vec.device, generator=gen).item())
            fresh = BatchedSpin10YukawaTexture(
                model.extractor,
                batch_size=B,
                mode=model.mode,
                include_type_ii=model.include_type_ii,
                v_ew_gev=model.v_ew_gev,
                seed=fresh_seed,
            ).to(model.extractor.device)
            model.y126_diag_signs.copy_(fresh.y126_diag_signs)
            model.vL_sign.copy_(fresh.vL_sign)
            for p_dst, p_src in zip(model.parameters(), fresh.parameters(), strict=True):
                if p_dst.requires_grad:
                    p_dst.data.copy_(p_src.data)
                    st = opt.state.get(p_dst)
                    if st is not None:
                        if "exp_avg" in st:
                            st["exp_avg"].zero_()
                        if "exp_avg_sq" in st:
                            st["exp_avg_sq"].zero_()
            return B

        finite_losses = loss_vec[finite_idx]
        sorted_order = torch.argsort(finite_losses)
        n_elites = max(1, min(finite_idx.numel(), B // 8))
        elites = finite_idx[sorted_order[:n_elites]]

        # Identify candidates to replace: all non-finite + worst remaining up to B // 4
        bad_idx = torch.nonzero(~finite_mask, as_tuple=False).squeeze(-1)
        n_target = max(bad_idx.numel(), B // 4)
        n_extra = max(0, n_target - bad_idx.numel())
        if n_extra > 0 and finite_idx.numel() > n_elites:
            worst_finite = finite_idx[sorted_order[-min(n_extra, finite_idx.numel() - n_elites) :]]
            replace_idx = torch.cat([bad_idx, worst_finite], dim=0)
        else:
            replace_idx = bad_idx

        if replace_idx.numel() == 0:
            return 0

        dev = loss_vec.device
        src_choices = elites[
            torch.randint(0, elites.numel(), (replace_idx.numel(),), device=dev, generator=gen)
        ]

        model.y126_diag_signs[replace_idx] = model.y126_diag_signs[src_choices]
        model.vL_sign[replace_idx] = model.vL_sign[src_choices]

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            cloned = p.data[src_choices].clone()
            if "phase" in name:
                jitter = noise_scale * math.pi * torch.randn(
                    cloned.shape, dtype=p.dtype, device=dev, generator=gen
                )
            elif "log" in name:
                # Additive jitter on log-scale parameters (e.g. log10_vR, log_y126_diag)
                # avoids catastrophic multi-decade multiplicative jumps.
                jitter = noise_scale * torch.randn(
                    cloned.shape, dtype=p.dtype, device=dev, generator=gen
                )
            else:
                scale = torch.clamp(torch.abs(cloned), min=1e-3)
                jitter = noise_scale * scale * torch.randn(
                    cloned.shape, dtype=p.dtype, device=dev, generator=gen
                )
            p.data[replace_idx] = cloned + jitter

            # Reset AdamW moment estimates on replaced slots so stale gradients don't destabilize
            st = opt.state.get(p)
            if st is not None:
                if "exp_avg" in st:
                    st["exp_avg"][replace_idx] = 0.0
                if "exp_avg_sq" in st:
                    st["exp_avg_sq"][replace_idx] = 0.0

        return int(replace_idx.numel())

def _extract_single_candidate(
    batched: BatchedSpin10YukawaTexture, idx: int
) -> BatchedSpin10YukawaTexture:
    """Slice candidate `idx` from a batched texture into a batch_size=1 model."""
    single = BatchedSpin10YukawaTexture(
        batched.extractor,
        batch_size=1,
        mode=batched.mode,
        include_type_ii=batched.include_type_ii,
        v_ew_gev=batched.v_ew_gev,
    ).to(batched.extractor.device)
    with torch.no_grad():
        single.y126_diag_signs.copy_(batched.y126_diag_signs[idx : idx + 1])
        single.vL_sign.copy_(batched.vL_sign[idx : idx + 1])
        for p_dst, p_src in zip(single.parameters(), batched.parameters(), strict=True):
            p_dst.data.copy_(p_src.data[idx : idx + 1])
            p_dst.requires_grad_(p_src.requires_grad)
    return single

def _perturb_single_model(
    src: BatchedSpin10YukawaTexture, noise_scale: float, gen: torch.Generator
) -> BatchedSpin10YukawaTexture:
    """Clone a batch_size=1 model and jitter only active (requires_grad=True) parameters."""
    dst = _extract_single_candidate(src, 0)
    dev = dst.extractor.device
    with torch.no_grad():
        for name, p in dst.named_parameters():
            if not p.requires_grad:
                continue
            if "phase" in name:
                p.data.add_(noise_scale * math.pi * torch.randn(p.shape, dtype=p.dtype, device=dev, generator=gen))
            elif "log" in name:
                p.data.add_(noise_scale * torch.randn(p.shape, dtype=p.dtype, device=dev, generator=gen))
            else:
                scale = torch.clamp(torch.abs(p.data), min=1e-4)
                p.data.add_(noise_scale * scale * torch.randn(p.shape, dtype=p.dtype, device=dev, generator=gen))
    return dst

# =============================================================================
# 3. Single-Candidate L-BFGS Polish (With NaN-Safe Rollback)
# =============================================================================

def _polish_lbfgs(
    single: BatchedSpin10YukawaTexture,
    target: GUTTargetBenchmarks,
    *,
    max_iter: int = 80,
    reg_weight: float = 10.0,
) -> float:
    """Polish a batch_size=1 texture via strong-Wolfe L-BFGS in FP64 with best-state retention."""
    active_params = [p for p in single.parameters() if p.requires_grad]
    best_state = {k: v.detach().clone() for k, v in single.state_dict().items()}

    with torch.no_grad():
        m_init, d_init = single.forward_with_yukawas()
        init_loss, _ = compute_gut_chi2_loss(
            compute_flavor_observables(m_init, ordering=target.ordering),
            target,
            yukawas=d_init,
            reg_weight=reg_weight,
        )
        best_val = float(init_loss[0].item()) if torch.isfinite(init_loss[0]) else float("inf")

    if max_iter <= 0 or not active_params:
        return best_val

    opt = torch.optim.LBFGS(
        active_params,
        lr=1.0,
        max_iter=max_iter,
        history_size=30,
        tolerance_grad=1e-11,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def _closure() -> torch.Tensor:
        nonlocal best_val, best_state
        opt.zero_grad(set_to_none=True)
        masses, d = single.forward_with_yukawas()
        obs = compute_flavor_observables(masses, ordering=target.ordering)
        loss_vec, _ = compute_gut_chi2_loss(obs, target, yukawas=d, reg_weight=reg_weight)
        loss = loss_vec[0]

        if not torch.isfinite(loss):
            # Abort L-BFGS immediately rather than returning a detached constant
            # without backward(), which would leave zero grads and corrupt curvature pairs.
            raise _NonFiniteLossError("Non-finite loss encountered during L-BFGS line search.")

        loss.backward()
        for p in active_params:
            if p.grad is not None:
                p.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)

        val = float(loss.item())
        if val < best_val:
            best_val = val
            best_state = {k: v.detach().clone() for k, v in single.state_dict().items()}
        return loss

    try:
        opt.step(_closure)
    except _NonFiniteLossError:
        pass
    except RuntimeError as exc:
        # Never swallow CUDA OOM or device memory exhaustion
        if "out of memory" in str(exc).lower():
            raise
        logger.debug("L-BFGS aborted with numerical RuntimeError: %s", exc)

    single.load_state_dict(best_state)
    return best_val

# =============================================================================
# 4. Physical Viability Gate & Fit-Result Packaging
# =============================================================================

def evaluate_viability(
    masses: ExtractedMassMatrices,
    obs: FlavorObservables,
    yukawas: dict[str, torch.Tensor | None],
    target: GUTTargetBenchmarks,
) -> ViabilityReport:
    """
    Evaluate perturbativity (entrywise + spectral), Davidson-Ibarra leptogenesis
    proxy (full flavored Boltzmann eta_B is computed in spin10_leptogenesis_cosmo),
    seesaw composition, and color exactness on index 0.
    """
    max_y = 0.0
    max_y_spec = 0.0
    for key in ("Y10", "Y126", "Y120"):
        Y = yukawas.get(key)
        if Y is not None:
            max_y = max(max_y, float(torch.max(torch.abs(Y[0])).item()))
            max_y_spec = max(max_y_spec, float(torch.linalg.svdvals(Y[0])[0].item()))

    color_err = float(masses.color_universality_err[0].item())
    mr1 = float(obs.m_R_gev[0, 0].item())
    mr3 = float(obs.m_R_gev[0, 2].item())
    sum_mnu = float(torch.sum(obs.m_nu_ev[0]).item())

    # Exact Type-II fraction: ||M_L||_F / (||M_L||_F + ||M_TypeI||_F)
    m_l_ev = masses.M_L[0] * 1e9
    m_type1_ev = masses.M_nu_light_ev[0] - m_l_ev
    norm_l = float(torch.linalg.norm(m_l_ev).item())
    norm_1 = float(torch.linalg.norm(m_type1_ev).item())
    type_ii_frac = norm_l / (norm_l + norm_1 + 1e-30)

    # Quick Davidson-Ibarra & washout proxy: M_{R1} >= min_mr1_gev and non-vanishing ||Y_nu||_F
    y_nu_norm = float(torch.linalg.norm(masses.M_nu_D[0] / target.v_ew_gev).item())
    is_pert = (max_y <= target.max_yukawa_entry) and (max_y_spec <= target.max_yukawa_entry)
    lepto_ok = (mr1 >= target.min_mr1_gev) and (mr1 <= target.max_mr3_gev) and (y_nu_norm > 1e-6)
    sub_gut_ok = mr3 <= target.max_mr3_gev
    color_ok = color_err < 1e-11

    return ViabilityReport(
        max_yukawa_abs=max_y,
        is_perturbative=is_pert,
        color_universality_err=color_err,
        mr1_gev=mr1,
        mr3_gev=mr3,
        leptogenesis_ok=lepto_ok,
        sub_gut_mr_ok=sub_gut_ok,
        type_ii_fraction=type_ii_frac,
        sum_m_nu_ev=sum_mnu,
        all_gates_passed=(is_pert and lepto_ok and sub_gut_ok and color_ok),
        max_yukawa_spec=max_y_spec,
    )

def _package_fit_result(
    single: BatchedSpin10YukawaTexture,
    config: OptimizerConfig,
    target: GUTTargetBenchmarks,
    elapsed_sec: float,
) -> YukawaFitResult:
    with torch.no_grad():
        masses, d = single.forward_with_yukawas()
        obs = compute_flavor_observables(masses, ordering=target.ordering)
        loss_vec, brk = compute_gut_chi2_loss(obs, target, yukawas=d, reg_weight=config.reg_weight)
        viab = evaluate_viability(masses, obs, d, target)

    n_free, n_eff = single.effective_physical_param_count()
    n_obs = 19 if config.weight_pmns_J > 0.0 else 18
    dof = n_obs - n_eff
    is_underconstrained = dof <= 0
    if is_underconstrained:
        logger.debug(
            "Model %s is underconstrained/saturated: n_obs=%d, n_eff_params=%d (raw=%d, dof=%d).",
            config.label,
            n_obs,
            n_eff,
            n_free,
            dof,
        )

    obs_summary = {
        "ordering": target.ordering,
        "m_u_gev": obs.m_u_gev[0].cpu().tolist(),
        "m_d_gev": obs.m_d_gev[0].cpu().tolist(),
        "m_e_gev": obs.m_e_gev[0].cpu().tolist(),
        "m_nu_ev": obs.m_nu_ev[0].cpu().tolist(),
        "m_R_gev": obs.m_R_gev[0].cpu().tolist(),
        "dm21_sq_ev2": float(obs.dm21_sq_ev2[0].item()),
        "dm31_sq_ev2": float(obs.dm31_sq_ev2[0].item()),
        "dm32_sq_ev2": float(obs.dm32_sq_ev2[0].item()),
        "dm3l_sq_ev2": float(obs.dm3l_sq_ev2[0].item()),
        "ckm_s12": float(obs.ckm_s12[0].item()),
        "ckm_s23": float(obs.ckm_s23[0].item()),
        "ckm_s13": float(obs.ckm_s13[0].item()),
        "ckm_J": float(obs.ckm_J[0].item()),
        "ckm_delta_deg": math.degrees(float(obs.ckm_delta_rad[0].item())),
        "pmns_sin2_12": float(obs.pmns_sin2_12[0].item()),
        "pmns_sin2_23": float(obs.pmns_sin2_23[0].item()),
        "pmns_sin2_13": float(obs.pmns_sin2_13[0].item()),
        "pmns_J": float(obs.pmns_J[0].item()),
        "pmns_delta_deg": math.degrees(float(obs.pmns_delta_rad[0].item())),
        "majorana_alpha21_deg": math.degrees(float(obs.majorana_alpha21_rad[0].item())),
        "majorana_alpha31_deg": math.degrees(float(obs.majorana_alpha31_rad[0].item())),
        "m_betabeta_ev": float(obs.m_betabeta_ev[0].item()),
        "n_effective_params": n_eff,
        "dof": dof,
        "is_underconstrained": is_underconstrained,
    }

    Y10_t, Y126_t, v10_t, v126_t = d["Y10"], d["Y126"], d["v10"], d["v126"]
    assert Y10_t is not None and Y126_t is not None and v10_t is not None and v126_t is not None
    return YukawaFitResult(
        config=config,
        chi2_total=float(brk["chi2_total"][0].item()),
        loss_total=float(loss_vec[0].item()),
        n_observables=n_obs,
        n_free_params=n_free,
        chi2_breakdown={k: float(v[0].item()) for k, v in brk.items()},
        viability=viab,
        Y10=Y10_t[0].cpu().numpy(),
        Y126=Y126_t[0].cpu().numpy(),
        Y120=d["Y120"][0].cpu().numpy() if d["Y120"] is not None else None,
        v10=v10_t[0].cpu().numpy(),
        v126=v126_t[0].cpu().numpy(),
        v120=d["v120"][0].cpu().numpy() if d["v120"] is not None else None,
        M_u=masses.M_u[0].cpu().numpy(),
        M_d=masses.M_d[0].cpu().numpy(),
        M_e=masses.M_e[0].cpu().numpy(),
        M_nu_D=masses.M_nu_D[0].cpu().numpy(),
        M_R=masses.M_R[0].cpu().numpy(),
        M_L=masses.M_L[0].cpu().numpy(),
        M_nu_light_ev=masses.M_nu_light_ev[0].cpu().numpy(),
        observables_summary=obs_summary,
        state_dict={k: v.detach().cpu().clone() for k, v in single.state_dict().items()},
        elapsed_sec=elapsed_sec,
        n_effective_params=n_eff,
        dof=dof,
        is_underconstrained=is_underconstrained,
        v126_ew=d["v126_ew"][0].cpu().numpy() if d["v126_ew"] is not None else None,
        v126_dr=d["v126_dr"][0].cpu().numpy() if d["v126_dr"] is not None else None,
        v126_dl=d["v126_dl"][0].cpu().numpy() if d["v126_dl"] is not None else None,
    )

# =============================================================================
# 5. Main 3-Stage Single-GPU Optimizer & Multi-Config Sweep Driver
# =============================================================================

def optimize_spin10_yukawa_texture(
    extractor: DifferentiableSpin10MassExtractor,
    config: OptimizerConfig,
    *,
    base_target: GUTTargetBenchmarks | None = None,
    flow_prior: Any | None = None,
) -> YukawaFitResult:
    """
    Fit one Spin(10) Yukawa configuration in 3 stages on GPU/CPU:
      Stage 1: Batched parallel AdamW (B candidates) + cosine LR + elitist reseeding.
      Stage 2: Top-K candidate extraction & FP64 strong-Wolfe L-BFGS polish.
      Stage 3: Controlled basin-hopping around the best minimum + L-BFGS re-polish.
    """
    t0 = time.perf_counter()
    dev = extractor.device
    base = (
        base_target.with_ordering(config.ordering)
        if base_target is not None
        else GUTTargetBenchmarks.nufit60(config.ordering)
    )
    target = dataclasses.replace(base, weight_pmns_J=config.weight_pmns_J)
    gen = torch.Generator(device=dev).manual_seed(config.seed + 1009)

    # --- Stage 1: Batched Multi-Start AdamW (Hybrid Top-B when flow_prior provided) ---
    if flow_prior is not None:
        from intertwiner.clifford_yukawa_generator import TextureParameterCodec, warm_start_batched_texture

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
            include_type_ii=config.include_type_ii,
            v_ew_gev=target.v_ew_gev,
            seed=config.seed + 313,
        ).to(dev)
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
            all_theta = torch.cat([codec.pack(m_flow), codec.pack(m_rand)], dim=0)
            all_chi2 = torch.cat([c_f, c_r], dim=0)
            all_chi2 = torch.where(torch.isfinite(all_chi2), all_chi2, torch.full_like(all_chi2, 1e30))
            _, top_idx = torch.topk(all_chi2, k=config.batch_size, largest=False)
            codec.unpack_into(m_flow, all_theta[top_idx])
        batched = m_flow
    else:
        batched = BatchedSpin10YukawaTexture(
            extractor,
            batch_size=config.batch_size,
            mode=config.mode,
            include_type_ii=config.include_type_ii,
            v_ew_gev=target.v_ew_gev,
            seed=config.seed,
        ).to(dev)

    active_params = [p for p in batched.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(active_params, lr=config.adam_lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, config.adam_steps), eta_min=config.adam_lr * 0.05
    )

    last_loss_vec = torch.full((config.batch_size,), float("inf"), dtype=torch.float64, device=dev)

    for step in range(1, config.adam_steps + 1):
        opt.zero_grad(set_to_none=True)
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
        _clip_grad_per_candidate(batched, config.max_grad_norm)
        opt.step()
        sched.step()

        if config.reseed_every > 0 and (step % config.reseed_every == 0) and step < config.adam_steps:
            _reseed_stalled_candidates(
                batched, opt, last_loss_vec, noise_scale=config.reseed_noise_scale, gen=gen
            )

    # Rank final Adam candidates with full regularizer weight
    with torch.no_grad():
        masses_fin, d_fin = batched.forward_with_yukawas()
        obs_fin = compute_flavor_observables(masses_fin, ordering=target.ordering)
        final_vec, _ = compute_gut_chi2_loss(
            obs_fin, target, yukawas=d_fin, reg_weight=config.reg_weight
        )
        ranking_vals = torch.where(torch.isfinite(final_vec), final_vec, torch.full_like(final_vec, 1e30))
        top_indices = torch.argsort(ranking_vals)[: max(1, min(config.top_k_polish, config.batch_size))].tolist()

    # --- Stage 2: Top-K High-Precision L-BFGS Polish ---
    best_model: BatchedSpin10YukawaTexture | None = None
    best_loss = float("inf")

    for idx in top_indices:
        cand = _extract_single_candidate(batched, int(idx))
        val = _polish_lbfgs(cand, target, max_iter=config.lbfgs_steps, reg_weight=config.reg_weight)
        if val < best_loss or best_model is None:
            best_loss = val
            best_model = cand

    assert best_model is not None

    # --- Stage 3: Basin-Hopping Perturbation + L-BFGS Re-Polish ---
    for hop in range(config.basin_hops):
        hop_scale = config.hop_noise_scale * (0.7 ** hop)
        hopped = _perturb_single_model(best_model, hop_scale, gen)
        val = _polish_lbfgs(
            hopped, target, max_iter=max(20, config.lbfgs_steps // 2), reg_weight=config.reg_weight
        )
        if val < best_loss:
            best_loss = val
            best_model = hopped

    elapsed = time.perf_counter() - t0
    return _package_fit_result(best_model, config, target, elapsed)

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

# =============================================================================
# 6. Iteration-2 Verification Suite (All 16 NO/IO Sweep Configurations, Fast Budget)
# =============================================================================

if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Running 16-configuration Spin(10) Yukawa NO/IO sweep on {dev}...")

    sweep_results = run_spin10_texture_sweep(
        modes=("M1_10_126", "M3_10_126_120_scpv"),
        orderings=("NO", "IO"),
        seesaw_type_ii_flags=(False, True),
        pmns_cp_weights=(0.0, 1.0),
        batch_size=16,
        adam_steps=250,
        top_k_polish=2,
        lbfgs_steps=40,
        basin_hops=1,
        seed=42,
        device=dev,
    )

    assert len(sweep_results) == 16
    for r in sweep_results:
        assert math.isfinite(r.chi2_total), f"Non-finite chi2 in {r.config.label}"
        assert r.viability.color_universality_err < 1e-11
        # Verify M3 spontaneous CP symmetries stayed strictly intact after Adam + L-BFGS + basin-hop
        if r.config.mode == "M3_10_126_120_scpv":
            assert np.max(np.abs(r.Y10.imag)) < 1e-12, "M3 Y10 lost real symmetry!"
            assert r.Y120 is not None and np.max(np.abs(r.Y120.real)) < 1e-12, "M3 Y120 lost purely imaginary antisymmetry!"
        if not r.config.include_type_ii:
            assert r.viability.type_ii_fraction < 1e-12, "Type-I-only config leaked M_L!"
        else:
            assert float(np.linalg.norm(r.M_L)) > 0.0, "Type-I+II config annihilated M_L to zero!"

    print("\n" + format_sweep_table(sweep_results))
    best = sweep_results[0]
    print(f"\n[PASS] Best configuration: {best.config.label}")
    print(f"       chi2 breakdown: { {k: round(v, 3) for k, v in best.chi2_breakdown.items()} }")
    print(f"       m_R (GeV)     : {[f'{x:.2e}' for x in best.observables_summary['m_R_gev']]}")
    print(f"       sum(m_nu)     : {best.viability.sum_m_nu_ev:.4f} eV")

