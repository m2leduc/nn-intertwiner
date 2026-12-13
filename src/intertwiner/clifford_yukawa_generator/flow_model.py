from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn

from .codec import BINARY_CONDITION_INDICES, CONDITION_DIM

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
    generating Spin(10) Yukawa warm-start vectors conditioned on 24-D flavor
    observables, NO/IO & Type-II flags, and Sylvester sign sector (backward
    compatible with legacy 20-D checkpoints).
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
