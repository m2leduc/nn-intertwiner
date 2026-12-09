from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

# =============================================================================
# 3. AI Poincare: FP64 PyTorch Noise-Conditioned Denoiser & Dimension Sweep
# =============================================================================

class NoiseConditionedDenoiser(nn.Module):
    """Residual FP64 denoiser pulling perturbed phase points back onto the manifold."""

    def __init__(self, dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x_noisy: torch.Tensor, log10_L: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([x_noisy, log10_L], dim=-1)
        out: torch.Tensor = x_noisy + self.net(inp)
        return out

@dataclass(frozen=True)
class AIPoincareResult:
    ambient_dim: int
    intrinsic_dim_est: float
    invariant_count_gap: int
    noise_scale_plateau: tuple[float, float]
    sweep_L: list[float]
    sweep_dim_soft: list[float]
    sweep_dim_hard: list[int]

def estimate_intrinsic_dimension_ai_poincare(
    X_manifold: np.ndarray,
    *,
    train_steps: int = 1500,
    batch_size: int = 256,
    hidden_dim: int = 128,
    lr: float = 3e-3,
    log10_L_range: tuple[float, float] = (-2.2, -0.1),
    n_sweep: int = 14,
    n_anchors: int = 32,
    n_probes: int = 128,
    seed: int = 42,
    device: torch.device | None = None,
) -> AIPoincareResult:
    """
    AI Poincare (Liu & Tegmark) intrinsic manifold dimension estimator in FP64:
      1. Standardizes active coordinates of X_manifold.
      2. Trains a noise-conditioned residual denoiser over log-uniform L.
      3. Evaluates pulled-back probe covariance eigenvalues (eig / L^2) across L.
      4. Finds the widest stable integer plateau to emit (d_est, gap, plateau).
    """
    rng = np.random.default_rng(seed)

    M, N = X_manifold.shape
    train_steps = max(0, int(train_steps))
    n_sweep = max(1, int(n_sweep))
    n_probes = max(2, int(n_probes))
    n_anchors = max(1, int(n_anchors))
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Standardize active coordinates; constant coordinates stay 0
    mean = np.mean(X_manifold, axis=0)
    std = np.std(X_manifold, axis=0)
    active_mask = std > 1e-10
    n_active = int(np.sum(active_mask))

    if M == 0 or n_active == 0:
        return AIPoincareResult(
            ambient_dim=N,
            intrinsic_dim_est=0.0,
            invariant_count_gap=N,
            noise_scale_plateau=(10.0 ** log10_L_range[0], 10.0 ** log10_L_range[1]),
            sweep_L=[],
            sweep_dim_soft=[],
            sweep_dim_hard=[],
        )

    Z_act = (X_manifold[:, active_mask] - mean[active_mask]) / std[active_mask]
    Z_t = torch.tensor(Z_act, dtype=torch.float64, device=dev)

    fork_devices = [dev] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(seed)
        model = NoiseConditionedDenoiser(n_active, hidden_dim=hidden_dim).to(
            device=dev, dtype=torch.float64
        )
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, train_steps))

        lo_log, hi_log = log10_L_range
        model.train()
        for _ in range(train_steps):
            idx = torch.randint(0, M, (batch_size,), device=dev)
            z_clean = Z_t[idx]
            logL = torch.empty((batch_size, 1), dtype=torch.float64, device=dev).uniform_(lo_log, hi_log)
            L = torch.pow(10.0, logL)
            z_noisy = z_clean + L * torch.randn_like(z_clean)

            z_pred = model(z_noisy, logL)
            # Scale-invariant MSE so small-L and large-L regimes train with equal weight
            loss = torch.mean(((z_pred - z_clean) / L) ** 2)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

        # Sweep noise scales and measure pulled-back local covariance eigenvalues / L^2
        model.eval()
        anchor_indices = rng.choice(M, size=min(n_anchors, M), replace=False)
        anchors = Z_t[anchor_indices]  # (A, n_active)
        A = anchors.shape[0]

        log_grid = np.linspace(lo_log + 0.15, hi_log - 0.05, n_sweep)
        sweep_L: list[float] = []
        sweep_soft: list[float] = []
        sweep_hard: list[int] = []

        with torch.no_grad():
            for log_l_val in log_grid:
                L_val = float(10.0 ** log_l_val)
                eps = torch.randn((A, n_probes, n_active), dtype=torch.float64, device=dev)
                z_probe = anchors.unsqueeze(1) + L_val * eps  # (A, P, n_active)
                logL_in = torch.full((A * n_probes, 1), log_l_val, dtype=torch.float64, device=dev)

                z_pulled = model(z_probe.reshape(A * n_probes, n_active), logL_in).reshape(A, n_probes, n_active)
                z_centered = z_pulled - z_pulled.mean(dim=1, keepdim=True)
                cov = torch.matmul(z_centered.transpose(1, 2), z_centered) / float(n_probes - 1)
                eigvals = torch.linalg.eigvalsh(cov) / (L_val ** 2)  # (A, n_active)
                eigvals_clipped = torch.clamp(eigvals, min=0.0, max=1.0)

                d_soft_per_anchor = eigvals_clipped.sum(dim=-1).cpu().numpy()
                d_hard_per_anchor = (eigvals > 0.25).sum(dim=-1).cpu().numpy()

                sweep_L.append(L_val)
                sweep_soft.append(float(np.median(d_soft_per_anchor)))
                sweep_hard.append(int(np.round(np.median(d_hard_per_anchor))))

    # Identify widest stable integer plateau (breaking ties by minimum soft-dim variance)
    best_run: tuple[int, int] = (0, len(sweep_hard) - 1)
    best_score: tuple[int, float] = (-1, -1e9)
    start = 0
    while start < len(sweep_hard):
        end = start
        while end + 1 < len(sweep_hard) and sweep_hard[end + 1] == sweep_hard[start]:
            end += 1
        run_len = end - start + 1
        run_var = float(np.var(sweep_soft[start : end + 1]))
        score = (run_len, -run_var)
        if score > best_score:
            best_score = score
            best_run = (start, end)
        start = end + 1

    i0, i1 = best_run
    d_est = float(np.median(sweep_soft[i0 : i1 + 1]))
    d_round = int(np.clip(round(d_est), 0, N))
    gap = N - d_round

    return AIPoincareResult(
        ambient_dim=N,
        intrinsic_dim_est=d_est,
        invariant_count_gap=gap,
        noise_scale_plateau=(sweep_L[i0], sweep_L[i1]),
        sweep_L=sweep_L,
        sweep_dim_soft=sweep_soft,
        sweep_dim_hard=sweep_hard,
    )
