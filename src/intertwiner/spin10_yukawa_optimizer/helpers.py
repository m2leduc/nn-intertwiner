from __future__ import annotations

import logging
import math

import numpy as np
import torch
from scipy.optimize import minimize as scipy_minimize

from intertwiner.spin10_yukawa_observables import (
    BatchedSpin10YukawaTexture,
    ExtractedMassMatrices,
    FlavorObservables,
    GUTTargetBenchmarks,
    compute_flavor_observables,
    compute_gut_chi2_loss,
)

from .models import OptimizerConfig, ViabilityReport, YukawaFitResult, _NonFiniteLossError

logger = logging.getLogger(__name__)

# =============================================================================
# 2. Per-Candidate Gradient Clipping, Reseeding & State Utilities
# =============================================================================

def _param_step_scales(model: BatchedSpin10YukawaTexture) -> dict[str, torch.Tensor]:
    """Per-coordinate physical step scales so Stage-1 Adam resolves 5-decade Yukawa hierarchies."""
    dev = model.extractor.device
    dt = torch.float64
    y10_s = torch.tensor([1e-3, 1e-2, 0.35, 3e-3, 1e-2, 5e-2], dtype=dt, device=dev).unsqueeze(0)
    off3_s = torch.tensor([2e-3, 5e-3, 3e-2], dtype=dt, device=dev).unsqueeze(0)
    table: dict[str, torch.Tensor] = {
        "y10_re": y10_s,
        "y10_im": y10_s,
        "y120_re": off3_s,
        "y120_im": off3_s,
        "y126_off_re": off3_s,
        "y126_off_im": off3_s,
        "v10_u_scale": torch.tensor(1.0, dtype=dt, device=dev),
        "v126_u_scale": torch.tensor(0.25, dtype=dt, device=dev),
        "v10_d_scale": torch.tensor(0.05, dtype=dt, device=dev),
        "v126_d_scale": torch.tensor(0.05, dtype=dt, device=dev),
        "v120_re": torch.tensor(0.05, dtype=dt, device=dev),
        "v120_im": torch.tensor(0.05, dtype=dt, device=dev),
        "log_y126_diag": torch.tensor(1.0, dtype=dt, device=dev),
        "log10_vR": torch.tensor(0.5, dtype=dt, device=dev),
        "log10_vL": torch.tensor(0.5, dtype=dt, device=dev),
        "v126_d_phase": torch.tensor(1.0, dtype=dt, device=dev),
        "vL_phase": torch.tensor(1.0, dtype=dt, device=dev),
    }
    return {
        name: table.get(name, torch.tensor(1.0, dtype=dt, device=dev))
        for name, _ in model.named_parameters()
    }

class _ScaledBatchAdam:
    """Coordinate-preconditioned Adam in dimensionless z = p / scale space (state_dict-preserving)."""

    def __init__(self, model: BatchedSpin10YukawaTexture) -> None:
        self.params: list[tuple[str, torch.nn.Parameter]] = [
            (n, p) for n, p in model.named_parameters() if p.requires_grad
        ]
        self.scales = _param_step_scales(model)
        self.step_num = 0
        self.state: dict[torch.nn.Parameter, dict[str, torch.Tensor]] = {
            p: {"exp_avg": torch.zeros_like(p.data), "exp_avg_sq": torch.zeros_like(p.data)}
            for _, p in self.params
        }

    def zero_grad(self) -> None:
        for _, p in self.params:
            p.grad = None

    def step(self, lr: float) -> None:
        self.step_num += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - (b1 ** self.step_num)
        bc2 = 1.0 - (b2 ** self.step_num)
        with torch.no_grad():
            for name, p in self.params:
                if p.grad is None:
                    continue
                sc = self.scales[name]
                g_z = p.grad * sc
                st = self.state[p]
                m = st["exp_avg"]
                v = st["exp_avg_sq"]
                m.mul_(b1).add_(g_z, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(g_z, g_z, value=1.0 - b2)
                denom = (v / bc2).sqrt_().add_(eps)
                p.data.add_(sc * ((m / bc1) / denom), alpha=-lr)

def _clip_grad_per_candidate(
    model: BatchedSpin10YukawaTexture,
    max_norm: float,
    scales: dict[str, torch.Tensor] | None = None,
) -> None:
    """Sanitize NaNs and clip L2 grad norm independently for each batch candidate."""
    B = model.batch_size
    active_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad and p.grad is not None]
    if not active_params:
        return

    dev = active_params[0][1].device
    norm_sq = torch.zeros(B, dtype=torch.float64, device=dev)
    for name, p in active_params:
        grad = p.grad
        assert grad is not None
        grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        eff = grad * scales[name] if scales is not None and name in scales else grad
        flat = eff.reshape(B, -1)
        norm_sq = norm_sq + torch.sum(flat * flat, dim=-1)

    norms = torch.sqrt(norm_sq + 1e-30)
    clip_scales = torch.clamp(max_norm / norms, max=1.0)
    for _, p in active_params:
        grad = p.grad
        assert grad is not None
        view_shape = (B,) + (1,) * (grad.ndim - 1)
        grad.mul_(clip_scales.view(view_shape))

def _reseed_stalled_candidates(
    model: BatchedSpin10YukawaTexture,
    opt: torch.optim.AdamW | _ScaledBatchAdam,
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
                ordering=model.ordering,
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
        ordering=batched.ordering,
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

def _seed_warm_slots(
    batched: BatchedSpin10YukawaTexture,
    single_warm: BatchedSpin10YukawaTexture,
    n_warm: int,
    gen: torch.Generator,
    *,
    noise_scale: float = 0.08,
) -> None:
    """Inject `single_warm` into slot 0 and local perturbations into slots 1..n_warm-1."""
    k = max(1, min(n_warm, batched.batch_size))
    dev = batched.extractor.device
    with torch.no_grad():
        batched.y126_diag_signs[:k] = single_warm.y126_diag_signs[0:1].expand(k, -1)
        batched.vL_sign[:k] = single_warm.vL_sign[0:1].expand(k)
        for name, p_dst in batched.named_parameters():
            p_src = dict(single_warm.named_parameters())[name]
            base = p_src.data[0:1].expand((k,) + p_dst.shape[1:]).clone()
            if k > 1 and p_dst.requires_grad:
                if "phase" in name:
                    base[1:].add_(noise_scale * math.pi * torch.randn(base[1:].shape, dtype=p_dst.dtype, device=dev, generator=gen))
                elif "log" in name:
                    base[1:].add_(noise_scale * torch.randn(base[1:].shape, dtype=p_dst.dtype, device=dev, generator=gen))
                else:
                    sc = torch.clamp(torch.abs(base[1:]), min=1e-4)
                    base[1:].add_(noise_scale * sc * torch.randn(base[1:].shape, dtype=p_dst.dtype, device=dev, generator=gen))
            p_dst.data[:k].copy_(base)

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
    """Polish a batch_size=1 texture via 2-pass locally preconditioned L-BFGS-B in FP64."""
    active_named = [(n, p) for n, p in single.named_parameters() if p.requires_grad]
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

    if max_iter <= 0 or not active_named:
        return best_val

    dev = single.extractor.device
    pass_plan = [(max_iter // 2, 1e-4), (max_iter - max_iter // 2, 1e-6)] if max_iter >= 20 else [(max_iter, 1e-5)]
    total_dim = sum(p.numel() for _, p in active_named)

    for n_it, min_lin in pass_plan:
        single.load_state_dict(best_state)
        p0_list = [p.detach().clone() for _, p in active_named]
        scale_list = [
            torch.full_like(p0, 0.5)
            if ("phase" in name or "log" in name)
            else torch.clamp(torch.abs(p0), min=min_lin, max=1.0)
            for (name, _), p0 in zip(active_named, p0_list, strict=True)
        ]
        z0 = np.zeros(total_dim, dtype=np.float64)

        def _fun_and_grad(
            z_np: np.ndarray,
            _p0: list[torch.Tensor] = p0_list,
            _sc: list[torch.Tensor] = scale_list,
        ) -> tuple[float, np.ndarray]:
            nonlocal best_val, best_state
            with torch.no_grad():
                offset = 0
                for (_, p), p0, sc in zip(active_named, _p0, _sc, strict=True):
                    n_el = p.numel()
                    z_t = torch.tensor(z_np[offset : offset + n_el], dtype=p.dtype, device=dev).reshape(p.shape)
                    p.data.copy_(p0 + sc * z_t)
                    offset += n_el
            for _, p in active_named:
                p.grad = None
            masses, d = single.forward_with_yukawas()
            obs = compute_flavor_observables(masses, ordering=target.ordering)
            loss_vec, _ = compute_gut_chi2_loss(obs, target, yukawas=d, reg_weight=reg_weight)
            loss = loss_vec[0]
            if not torch.isfinite(loss):
                return 1e30, np.zeros_like(z_np)
            loss.backward()
            g_parts = [
                np.zeros(p.numel(), dtype=np.float64)
                if p.grad is None
                else (p.grad.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0) * sc).detach().cpu().numpy().reshape(-1)
                for (_, p), sc in zip(active_named, _sc, strict=True)
            ]
            grad_np = np.concatenate(g_parts).astype(np.float64, copy=False)
            if not np.all(np.isfinite(grad_np)):
                return 1e30, np.zeros_like(z_np)
            val = float(loss.item())
            if val < best_val:
                best_val = val
                best_state = {k: v.detach().clone() for k, v in single.state_dict().items()}
            return val, grad_np

        try:
            scipy_minimize(
                _fun_and_grad,
                z0,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": n_it, "maxfun": max(4 * n_it, 60), "maxcor": 30, "ftol": 1e-13, "gtol": 1e-9},
            )
        except (_NonFiniteLossError, ValueError):
            pass
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise
            logger.debug("L-BFGS-B aborted with numerical RuntimeError: %s", exc)

    single.load_state_dict(best_state)
    return best_val

# =============================================================================
# 4. Physical Viability Gate & Fit-Result Packaging
# =============================================================================

def _max_propagating_nonfinite(current: float, value: float) -> float:
    """Return max(current, value) while propagating NaN/Inf instead of silently keeping current."""
    if math.isnan(current) or math.isnan(value):
        return float("nan")
    if not math.isfinite(current) or not math.isfinite(value):
        return float("inf")
    return max(current, value)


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
        if Y is None:
            continue
        y0 = Y[0]
        if not bool(torch.isfinite(y0).all().item()):
            has_nan = bool(torch.isnan(y0.real).any().item()) or (
                y0.is_complex() and bool(torch.isnan(y0.imag).any().item())
            )
            bad_val = float("nan") if has_nan else float("inf")
            max_y = _max_propagating_nonfinite(max_y, bad_val)
            max_y_spec = _max_propagating_nonfinite(max_y_spec, bad_val)
            continue
        val_y = float(torch.max(torch.abs(y0)).item())
        val_spec = float(torch.linalg.svdvals(y0)[0].item())
        max_y = _max_propagating_nonfinite(max_y, val_y)
        max_y_spec = _max_propagating_nonfinite(max_y_spec, val_spec)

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
    is_pert = (
        math.isfinite(max_y)
        and math.isfinite(max_y_spec)
        and (max_y <= target.max_yukawa_entry)
        and (max_y_spec <= target.max_yukawa_entry)
    )
    lepto_ok = (
        math.isfinite(mr1)
        and math.isfinite(y_nu_norm)
        and (mr1 >= target.min_mr1_gev)
        and (mr1 <= target.max_mr3_gev)
        and (y_nu_norm > 1e-6)
    )
    sub_gut_ok = math.isfinite(mr3) and (mr3 <= target.max_mr3_gev)
    color_ok = math.isfinite(color_err) and (color_err < 1e-11)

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
