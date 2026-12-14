from __future__ import annotations

import math
from collections.abc import Callable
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
        L = torch.pow(10.0, log10_L)
        out: torch.Tensor = x_noisy + L * self.net(inp)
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
    lo_log, hi_log = float(log10_L_range[0]), float(log10_L_range[1])
    if (not math.isfinite(lo_log)) or (not math.isfinite(hi_log)) or lo_log >= hi_log:
        raise ValueError(
            f"log10_L_range must be finite with lo < hi, got {log10_L_range!r}."
        )
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Scale-invariant PCA whitening (Liu & Tegmark, PRL 2021): drop only directions
    # with relative variance < 1e-12 * lambda_max so correlated full-rank manifolds
    # keep isotropic unit variance across all active principal axes.
    if M == 0:
        return AIPoincareResult(
            ambient_dim=N,
            intrinsic_dim_est=0.0,
            invariant_count_gap=N,
            noise_scale_plateau=(10.0 ** lo_log, 10.0 ** hi_log),
            sweep_L=[],
            sweep_dim_soft=[],
            sweep_dim_hard=[],
        )
    X_centered = X_manifold - np.mean(X_manifold, axis=0, keepdims=True)
    _, s_pca, Vt_pca = np.linalg.svd(X_centered, full_matrices=False)
    s_max = float(s_pca[0]) if s_pca.size else 0.0
    active_pca = s_pca > 1e-6 * s_max if s_max > 0.0 else np.zeros_like(s_pca, dtype=bool)
    n_active = int(np.sum(active_pca))

    if n_active == 0:
        return AIPoincareResult(
            ambient_dim=N,
            intrinsic_dim_est=0.0,
            invariant_count_gap=N,
            noise_scale_plateau=(10.0 ** lo_log, 10.0 ** hi_log),
            sweep_L=[],
            sweep_dim_soft=[],
            sweep_dim_hard=[],
        )

    pca_stds = s_pca[active_pca] / math.sqrt(float(M))
    Z_act = (X_centered @ Vt_pca[active_pca].T) / pca_stds[None, :]
    Z_t = torch.tensor(Z_act, dtype=torch.float64, device=dev)

    # Bound network capacity and training budget on small-M trajectories to prevent
    # discrete-point memorization while keeping full Monte Carlo noise batching.
    eff_hidden = min(hidden_dim, max(32, 2 * M))
    eff_steps = min(train_steps, max(600, 15 * M)) if train_steps > 0 else 0

    fork_devices = [dev] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(seed)
        model = NoiseConditionedDenoiser(n_active, hidden_dim=eff_hidden).to(
            device=dev, dtype=torch.float64
        )
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_steps))

        model.train()
        for _ in range(eff_steps):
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

        span = hi_log - lo_log
        grid_lo = lo_log + min(0.15, 0.10 * span)
        grid_hi = hi_log - min(0.05, 0.05 * span)
        log_grid = np.linspace(grid_lo, grid_hi, n_sweep)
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

    # Identify widest stable integer plateau, excluding trivial d=0 saturation and
    # preferring genuine interior plateaus (0 < d < n_active, len >= 2) over saturated
    # boundary regimes (d = n_active at tiny L).
    runs: list[tuple[int, int, int, int, float]] = []
    start = 0
    while start < len(sweep_hard):
        end = start
        while end + 1 < len(sweep_hard) and sweep_hard[end + 1] == sweep_hard[start]:
            end += 1
        run_len = end - start + 1
        run_var = float(np.var(sweep_soft[start : end + 1]))
        runs.append((start, end, sweep_hard[start], run_len, run_var))
        start = end + 1

    positive_runs = [r for r in runs if r[2] > 0]
    pool = positive_runs if positive_runs else runs
    interior_runs = [r for r in pool if 0 < r[2] < n_active and r[3] >= 2]
    # A full-dimensional (d = n_active) run is genuine only when soft dimension actually
    # plateaus flatly near n_active across at least half the noise sweep (after PCA whitening,
    # a true full-rank distribution satisfies d_soft ~ n_active / (1 + L^2)^2); otherwise a
    # decaying small-L d=n_active transient is excluded in favor of genuine interior plateaus.
    genuine_full_runs = [
        r
        for r in pool
        if r[2] == n_active
        and r[3] >= max(3, len(sweep_hard) // 2)
        and float(np.median(sweep_soft[r[0] : r[1] + 1])) >= (n_active - 0.20)
        and r[4] <= 0.025
    ]
    if genuine_full_runs:
        candidates = genuine_full_runs
    elif interior_runs:
        candidates = interior_runs
    else:
        candidates = pool

    best = max(
        candidates,
        key=lambda r: (
            r[3],
            int(not (r[0] == 0 and r[2] == n_active)),
            -r[4],
        ),
    )
    i0, i1 = best[0], best[1]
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


def estimate_intrinsic_dimension_with_warm_start(
    X_manifold: np.ndarray,
    *,
    train_steps: int = 1500,
    amortized_dim_hint: float | None = None,
    cross_check_tol: float = 0.75,
    seed: int = 42,
    device: torch.device | None = None,
    estimator_fn: Callable[..., AIPoincareResult] = estimate_intrinsic_dimension_ai_poincare,
) -> tuple[AIPoincareResult, float | None]:
    """
    Run AI Poincare with an optional amortized intrinsic-dimension warm-start and
    cross-check. When a finite ``amortized_dim_hint`` is provided, a faster
    per-trajectory pass is run first; if it disagrees with the amortized hint by
    more than ``cross_check_tol``, a full ``train_steps`` pass confirms the
    dimension estimate. Returns ``(result, clamped_hint)``.
    """
    N = X_manifold.shape[1]
    if amortized_dim_hint is None or not math.isfinite(float(amortized_dim_hint)):
        res = estimator_fn(
            X_manifold,
            train_steps=train_steps,
            seed=seed,
            device=device,
        )
        return res, None

    d_hint = float(np.clip(float(amortized_dim_hint), 0.0, float(N)))
    fast_steps = min(train_steps, max(150, train_steps // 3)) if train_steps > 0 else 0
    fast_res = estimator_fn(
        X_manifold,
        train_steps=fast_steps,
        seed=seed,
        device=device,
    )
    if fast_steps >= train_steps or abs(fast_res.intrinsic_dim_est - d_hint) <= cross_check_tol:
        return fast_res, d_hint

    full_res = estimator_fn(
        X_manifold,
        train_steps=train_steps,
        seed=seed,
        device=device,
    )
    return full_res, d_hint
