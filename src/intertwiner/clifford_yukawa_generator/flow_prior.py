from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_nn

from intertwiner.spin10_yukawa_observables import (
    BatchedSpin10YukawaTexture,
    DifferentiableSpin10MassExtractor,
    GUTTargetBenchmarks,
    NeutrinoOrdering,
    TextureMode,
    compute_flavor_observables,
    compute_gut_chi2_loss,
)
from intertwiner.training_generators_base import (
    CheckpointManifest,
    ContentAddressedCheckpointStore,
)

from .codec import BINARY_CONDITION_INDICES, CONDITION_DIM, TextureParameterCodec, encode_gut_target_condition
from .forward import Spin10YukawaForwardGenerator

# =============================================================================
# PART C: Exact-Invertible Conditional RealNVP Flow Prior & Warm-Start Hook
# =============================================================================

class _AffineCouplingBlock(nn.Module):
    mask: torch.Tensor

    def __init__(
        self, dim: int, cond_dim: int, hidden_dim: int, mask: torch.Tensor, scale_cap: float = 1.5
    ) -> None:
        super().__init__()
        self.register_buffer("mask", mask.to(torch.float64))
        self.scale_cap = scale_cap
        out_linear = nn.Linear(hidden_dim, 2 * dim, dtype=torch.float64)
        # Identity initialization prevents large initial log-det explosions
        nn.init.zeros_(out_linear.weight)
        nn.init.zeros_(out_linear.bias)
        self.net = nn.Sequential(
            nn.Linear(dim + cond_dim, hidden_dim, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, dtype=torch.float64),
            nn.SiLU(),
            out_linear,
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_m = x * self.mask
        st = self.net(torch.cat([x_m, cond], dim=-1))
        s_raw, t_raw = torch.chunk(st, 2, dim=-1)
        inv_m = 1.0 - self.mask
        s = self.scale_cap * torch.tanh(s_raw) * inv_m
        t = t_raw * inv_m
        z = x_m + inv_m * (x * torch.exp(s) + t)
        log_det = torch.sum(s, dim=-1)
        return z, log_det

    def inverse(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        z_m = z * self.mask
        st = self.net(torch.cat([z_m, cond], dim=-1))
        s_raw, t_raw = torch.chunk(st, 2, dim=-1)
        inv_m = 1.0 - self.mask
        s = self.scale_cap * torch.tanh(s_raw) * inv_m
        t = t_raw * inv_m
        return z_m + inv_m * ((z - t) * torch.exp(-s))

class ConditionalYukawaFlowPrior(nn.Module):
    """
    Exact-invertible FP64 conditional RealNVP normalizing flow p_phi(theta | c)
    generating Spin(10) Yukawa warm-start vectors conditioned on 20-D flavor
    observables and NO/IO ordering.
    """

    theta_mean: torch.Tensor
    theta_std: torch.Tensor
    cond_mean: torch.Tensor
    cond_std: torch.Tensor

    def __init__(
        self,
        theta_dim: int,
        cond_dim: int = CONDITION_DIM,
        hidden_dim: int = 96,
        n_layers: int = 6,
    ) -> None:
        super().__init__()
        self.theta_dim = theta_dim
        self.cond_dim = cond_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        self.register_buffer("theta_mean", torch.zeros(theta_dim, dtype=torch.float64))
        self.register_buffer("theta_std", torch.ones(theta_dim, dtype=torch.float64))
        self.register_buffer("cond_mean", torch.zeros(cond_dim, dtype=torch.float64))
        self.register_buffer("cond_std", torch.ones(cond_dim, dtype=torch.float64))

        blocks: list[_AffineCouplingBlock] = []
        for idx in range(n_layers):
            mask = torch.tensor([(i + idx) % 2 for i in range(theta_dim)], dtype=torch.float64)
            blocks.append(_AffineCouplingBlock(theta_dim, cond_dim, hidden_dim, mask))
        self.blocks = nn.ModuleList(blocks)

    @torch.no_grad()
    def fit_normalizers(
        self,
        theta: torch.Tensor,
        cond: torch.Tensor,
        *,
        binary_cond_indices: Sequence[int] = BINARY_CONDITION_INDICES,
    ) -> None:
        t_mean = theta.mean(dim=0)
        t_std = theta.std(dim=0, correction=0)
        # Never z-score constant columns with a tiny floor (avoids OOD blowup)
        t_std = torch.where(t_std < 1e-6, torch.ones_like(t_std), t_std)
        self.theta_mean.copy_(t_mean)
        self.theta_std.copy_(t_std)

        c_mean = cond.mean(dim=0)
        c_std = cond.std(dim=0, correction=0)
        c_std = torch.where(c_std < 1e-6, torch.ones_like(c_std), c_std)
        # Keep discrete/binary indicator columns (NO/IO ordering, Type-II flag) un-normalized
        for idx in binary_cond_indices:
            if 0 <= idx < self.cond_dim:
                c_mean[idx] = 0.0
                c_std[idx] = 1.0
        self.cond_mean.copy_(c_mean)
        self.cond_std.copy_(c_std)

    def forward_to_latent(self, theta: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (theta - self.theta_mean) / self.theta_std
        c = (cond - self.cond_mean) / self.cond_std
        log_det = torch.zeros(x.shape[0], dtype=torch.float64, device=x.device)
        z = x
        for blk in self.blocks:
            z, ld = blk(z, c)
            log_det = log_det + ld
        # Account for linear standardization Jacobian
        log_det = log_det - torch.sum(torch.log(self.theta_std))
        return z, log_det

    def log_prob(self, theta: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        z, log_det = self.forward_to_latent(theta, cond)
        log_base = -0.5 * torch.sum(z * z + math.log(2.0 * math.pi), dim=-1)
        return log_base + log_det

    @torch.no_grad()
    def inverse_from_latent(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        c = (cond - self.cond_mean) / self.cond_std
        x = z
        for blk in reversed(list(self.blocks)):
            assert isinstance(blk, _AffineCouplingBlock)
            x = blk.inverse(x, c)
        return x * self.theta_std + self.theta_mean

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        n_samples: int,
        *,
        temperature: float = 0.85,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw `n_samples` warm-start texture vectors conditioned on `cond` (C,) or (n, C)."""
        dev = self.theta_mean.device
        c = cond.to(device=dev, dtype=torch.float64)
        if c.ndim == 1:
            c = c.unsqueeze(0).expand(n_samples, -1)
        z = temperature * torch.randn(
            (n_samples, self.theta_dim), dtype=torch.float64, device=dev, generator=generator
        )
        return self.inverse_from_latent(z, c)

def _validate_yukawa_flow_warm_starts(
    flow: ConditionalYukawaFlowPrior,
    generator: Spin10YukawaForwardGenerator,
    dev: torch.device,
    n_val_samples: int,
) -> dict[str, dict[str, float]]:
    warm_val: dict[str, dict[str, float]] = {}
    pert_limit = math.sqrt(4.0 * math.pi)
    val_orderings: tuple[NeutrinoOrdering, ...] = generator.orderings or ("NO", "IO")
    with torch.no_grad():
        for ord_name in val_orderings:
            tgt = GUTTargetBenchmarks.nufit60(ord_name)
            m_flow = warm_start_batched_texture(
                flow,
                generator.extractor,
                tgt,
                batch_size=n_val_samples,
                mode=generator.mode,
                include_type_ii=generator.include_type_ii,
                flow_fraction=1.0,
                temperature=0.85,
                seed=generator.seed + (17 if ord_name == "NO" else 31),
            )
            masses_f, d_f = m_flow.forward_with_yukawas()
            y10_f = d_f["Y10"]
            y126_f = d_f["Y126"]
            assert y10_f is not None and y126_f is not None
            obs_f = compute_flavor_observables(masses_f, ordering=ord_name)
            chi2_f, _ = compute_gut_chi2_loss(obs_f, tgt, yukawas=d_f, reg_weight=0.0)
            finite_f = chi2_f[torch.isfinite(chi2_f)]
            max_y_f = torch.maximum(
                torch.amax(torch.abs(y10_f), dim=(-2, -1)),
                torch.amax(torch.abs(y126_f), dim=(-2, -1)),
            )
            y120_f = d_f["Y120"]
            if y120_f is not None:
                max_y_f = torch.maximum(max_y_f, torch.amax(torch.abs(y120_f), dim=(-2, -1)))
            theta_f = generator.codec.pack(m_flow)
            pdist = torch.pdist(theta_f)
            # Random baseline with identical batch size and matching neutrino ordering
            m_rand = BatchedSpin10YukawaTexture(
                generator.extractor,
                batch_size=n_val_samples,
                mode=generator.mode,
                ordering=ord_name,
                include_type_ii=generator.include_type_ii,
                v_ew_gev=tgt.v_ew_gev,
                seed=generator.seed + (71 if ord_name == "NO" else 89),
            ).to(dev)
            masses_r, d_r = m_rand.forward_with_yukawas()
            obs_r = compute_flavor_observables(masses_r, ordering=ord_name)
            chi2_r, _ = compute_gut_chi2_loss(obs_r, tgt, yukawas=d_r, reg_weight=0.0)
            finite_r = chi2_r[torch.isfinite(chi2_r)]

            # Fair equal-budget 50/50 hybrid draw (B/2 flow + B/2 random = B total candidates)
            n_half = n_val_samples // 2
            hybrid_chi2 = torch.cat([chi2_f[:n_half], chi2_r[: n_val_samples - n_half]], dim=0)
            finite_h = hybrid_chi2[torch.isfinite(hybrid_chi2)]

            warm_val[ord_name] = {
                "median_chi2_gut": float(torch.median(finite_f).item()) if finite_f.numel() else float("inf"),
                "best_chi2_gut": float(torch.min(finite_f).item()) if finite_f.numel() else float("inf"),
                "hybrid_median_chi2_gut": (
                    float(torch.median(finite_h).item()) if finite_h.numel() else float("inf")
                ),
                "hybrid_best_chi2_gut": (
                    float(torch.min(finite_h).item()) if finite_h.numel() else float("inf")
                ),
                "random_median_chi2_gut": (
                    float(torch.median(finite_r).item()) if finite_r.numel() else float("inf")
                ),
                "random_best_chi2_gut": (
                    float(torch.min(finite_r).item()) if finite_r.numel() else float("inf")
                ),
                "perturbative_frac": float((max_y_f < pert_limit).to(torch.float64).mean().item()),
                "sample_pairwise_l2_std": float(pdist.std().item()) if pdist.numel() > 1 else 0.0,
            }
    return warm_val


def train_yukawa_flow_prior(
    generator: Spin10YukawaForwardGenerator,
    *,
    flow: ConditionalYukawaFlowPrior | None = None,
    steps: int = 120,
    batch_size: int = 64,
    lr: float = 3e-3,
    neg_margin_weight: float = 0.25,
    neg_logp_margin: float | None = None,
    replay_jitter_std: float = 5e-3,
    hidden_dim: int = 96,
    n_layers: int = 6,
    validate_warm_starts: bool = True,
    n_val_samples: int = 64,
    checkpoint_store: ContentAddressedCheckpointStore | None = None,
) -> tuple[ConditionalYukawaFlowPrior, dict[str, Any]]:
    """
    Train ConditionalYukawaFlowPrior via:
      L = -E_{(theta,c) ~ pos}[log p(theta | c)]
          + neg_margin_weight * E_{(theta_bad, c_bad) ~ counterexamples}[
                ReLU(log p(theta_bad | c_bad) - margin)
            ]
    where `margin` defaults to `-1.0 * theta_dim` (dimension-normalized per-DOF margin).
    Applies Gaussian dequantization jitter (`replay_jitter_std`) to replayed positive blobs
    to prevent RealNVP collapse onto repeated discrete blob modes.
    """
    dev = generator.device
    resumed = flow is not None
    if flow is None:
        flow = ConditionalYukawaFlowPrior(
            theta_dim=generator.codec.dim,
            cond_dim=CONDITION_DIM,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
        ).to(dev)

        # Fit standardization buffers on balanced NO/IO warm-up + any verified positive blobs
        init_pairs = generator.sample_synthetic(max(128, batch_size * 2), difficulty=0.25)
        if not init_pairs:
            init_pairs = generator.sample_synthetic(max(128, batch_size * 2), difficulty=0.0)
        if generator.replay.num_positives > 0:
            init_pairs.extend(
                generator.decode_positive_replay(s)
                for s in generator.replay.sample_positives(min(64, generator.replay.num_positives))
            )
        if not init_pairs:
            raise ValueError("Cannot fit Yukawa flow normalizers on empty synthetic warm-up batch.")
        t_init = torch.tensor(np.stack([p.theta for p in init_pairs]), dtype=torch.float64, device=dev)
        c_init = torch.tensor(np.stack([p.condition for p in init_pairs]), dtype=torch.float64, device=dev)
        flow.fit_normalizers(t_init, c_init)
    else:
        flow = flow.to(dev)

    effective_lr = lr * 0.25 if resumed else lr
    opt = torch.optim.AdamW(flow.parameters(), lr=effective_lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, steps), eta_min=effective_lr * 0.05
    )
    t_gen = torch.Generator(device=dev).manual_seed(generator.seed + 505)
    nll_history: list[float] = []
    neg_pen_history: list[float] = []
    last_neg_pen = 0.0

    flow.train()
    for _step in range(1, steps + 1):
        mb = generator.mix_batch(batch_size, negative_replay_ratio=0.25, positive_replay_ratio=0.15)
        n_syn = len(mb.synthetic)
        pos_all = mb.synthetic + mb.verified_positives
        if not pos_all:
            continue
        t_pos = torch.tensor(np.stack([p.theta for p in pos_all], axis=0), dtype=torch.float64, device=dev)
        c_pos = torch.tensor(
            np.stack([p.condition for p in pos_all], axis=0), dtype=torch.float64, device=dev
        )

        # Gaussian dequantization jitter on replayed positive blobs prevents RealNVP delta collapse
        if replay_jitter_std > 0.0 and mb.verified_positives:
            eps = torch.randn(
                (len(mb.verified_positives), flow.theta_dim), dtype=torch.float64, device=dev, generator=t_gen
            )
            t_pos = t_pos.clone()
            t_pos[n_syn:] += replay_jitter_std * flow.theta_std.unsqueeze(0) * eps

        opt.zero_grad(set_to_none=True)
        logp_pos = flow.log_prob(t_pos, c_pos)
        loss_nll = -torch.mean(logp_pos)

        loss_neg = torch.tensor(0.0, dtype=torch.float64, device=dev)
        if mb.counterexamples:
            t_neg = torch.tensor(
                np.stack([np.asarray(n.payload["theta"], dtype=np.float64) for n in mb.counterexamples]),
                dtype=torch.float64, device=dev,
            )
            c_neg = torch.tensor(
                np.stack([np.asarray(n.payload["condition"], dtype=np.float64) for n in mb.counterexamples]),
                dtype=torch.float64, device=dev,
            )
            effective_neg_margin = (
                float(logp_pos.detach().mean().item()) - 0.75 * float(flow.theta_dim)
                if neg_logp_margin is None
                else float(neg_logp_margin)
            )
            logp_neg = flow.log_prob(t_neg, c_neg)
            loss_neg = torch.mean(F_nn.relu(logp_neg - effective_neg_margin))
            neg_pen_history.append(float(loss_neg.item()))

        loss = loss_nll + neg_margin_weight * loss_neg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(flow.parameters(), max_norm=5.0)
        opt.step()
        sched.step()

        nll_val = float(loss_nll.item())
        last_neg_pen = float(loss_neg.item())
        nll_history.append(nll_val)
        generator.curriculum.update(loss=nll_val, pass_rate=1.0 if last_neg_pen < 1.0 else 0.5)

    initial_nll = float(np.mean(nll_history[: min(5, len(nll_history))])) if nll_history else 0.0
    final_nll = float(np.mean(nll_history[-min(10, len(nll_history)) :])) if nll_history else 0.0
    mean_neg_pen = float(np.mean(neg_pen_history[-10:])) if neg_pen_history else last_neg_pen

    # Post-training warm-start validation across NO & IO targets vs random initialization
    flow.eval()
    warm_val: dict[str, dict[str, float]] = {}
    if validate_warm_starts and n_val_samples >= 4:
        warm_val = _validate_yukawa_flow_warm_starts(flow, generator, dev, n_val_samples)
    skipped_mode_blobs = int(getattr(generator, "last_skipped_mode_blobs", 0))
    skipped_high_chi2_blobs = int(getattr(generator, "last_skipped_high_chi2_blobs", 0))
    manifest: CheckpointManifest | None = None
    if checkpoint_store is not None and steps > 0:
        pos_by_ord = generator.positive_replay_counts_by_ordering()
        save_metrics: dict[str, float] = {
            "initial_nll": initial_nll,
            "final_nll": final_nll,
            "neg_margin_loss": mean_neg_pen,
            "num_positive_replays": float(generator.replay.num_positives),
            "num_positive_replays_NO": float(pos_by_ord.get("NO", 0)),
            "num_positive_replays_IO": float(pos_by_ord.get("IO", 0)),
            "skipped_mode_blobs": float(skipped_mode_blobs),
            "skipped_high_chi2_blobs": float(skipped_high_chi2_blobs),
        }
        for ord_key, vm in warm_val.items():
            for suffix, key in (
                ("best_chi2", "best_chi2_gut"),
                ("median_chi2", "median_chi2_gut"),
                ("random_best_chi2", "random_best_chi2_gut"),
                ("random_median_chi2", "random_median_chi2_gut"),
                ("hybrid_best_chi2", "hybrid_best_chi2_gut"),
                ("hybrid_median_chi2", "hybrid_median_chi2_gut"),
                ("pert_frac", "perturbative_frac"),
                ("l2_std", "sample_pairwise_l2_std"),
            ):
                val_f = vm[key]
                if math.isfinite(val_f):
                    save_metrics[f"val_{ord_key}_{suffix}"] = val_f
        manifest = checkpoint_store.save(
            flow,
            model_family=generator.model_family,
            producer_module="bridge_opt",
            step=generator.curriculum.steps_completed,
            metrics=save_metrics,
            curriculum=generator.curriculum,
            arch_config={
                "theta_dim": flow.theta_dim,
                "cond_dim": flow.cond_dim,
                "hidden_dim": flow.hidden_dim,
                "n_layers": flow.n_layers,
                "mode": generator.mode,
                "include_type_ii": generator.include_type_ii,
            },
        )

    return flow, {
        "initial_nll": initial_nll,
        "final_nll": final_nll,
        "neg_margin_loss": mean_neg_pen,
        "skipped_mode_blobs": skipped_mode_blobs,
        "skipped_high_chi2_blobs": skipped_high_chi2_blobs,
        "warm_start_validation": warm_val,
        "manifest": manifest,
    }

def warm_start_batched_texture(
    flow: ConditionalYukawaFlowPrior,
    extractor: DifferentiableSpin10MassExtractor,
    target: GUTTargetBenchmarks,
    *,
    batch_size: int = 64,
    mode: TextureMode = "M1_10_126",
    include_type_ii: bool = False,
    flow_fraction: float = 0.75,
    temperature: float = 0.85,
    seed: int = 42,
) -> BatchedSpin10YukawaTexture:
    """
    Create a BatchedSpin10YukawaTexture warm-started with `flow_fraction` draws
    from ConditionalYukawaFlowPrior conditioned on `target` (NO or IO), keeping
    `1 - flow_fraction` random exploratory seeds to prevent mode collapse.
    """
    dev = extractor.basis.device
    codec = TextureParameterCodec(extractor, mode=mode, include_type_ii=include_type_ii)
    if flow.theta_dim != codec.dim:
        raise ValueError(
            f"ConditionalYukawaFlowPrior theta_dim={flow.theta_dim} does not match "
            f"{mode} (include_type_ii={include_type_ii}) codec.dim={codec.dim}."
        )
    model = BatchedSpin10YukawaTexture(
        extractor,
        batch_size=batch_size,
        mode=mode,
        ordering=target.ordering,
        include_type_ii=include_type_ii,
        v_ew_gev=target.v_ew_gev,
        seed=seed,
    ).to(dev)

    n_flow = max(0, min(batch_size, int(round(batch_size * flow_fraction))))
    if n_flow == 0:
        return model
    cond = encode_gut_target_condition(target, include_type_ii=include_type_ii, device=dev)
    gen = torch.Generator(device=dev).manual_seed(seed + 77)

    was_training = flow.training
    flow.eval()
    try:
        with torch.no_grad():
            theta_base = codec.pack(model)
            theta_flow = flow.sample(cond, n_samples=n_flow, temperature=temperature, generator=gen)
            # Keep flow draws finite and bounded before unpacking (guard extreme OOD draws)
            finite_mask = (
                torch.isfinite(theta_flow).all(dim=-1)
                & (torch.amax(torch.abs(theta_flow), dim=-1) <= 25.0)
            )
            merged = theta_base.clone()
            merged[:n_flow] = torch.where(finite_mask.unsqueeze(-1), theta_flow, theta_base[:n_flow])
            codec.unpack_into(model, merged)
    finally:
        if was_training:
            flow.train()

    return model
