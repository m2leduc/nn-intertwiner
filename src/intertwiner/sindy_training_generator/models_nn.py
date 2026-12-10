from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_nn

from .models import INVARIANT_FEATURE_DIM, MAX_AMBIENT_DIM, TERM_FEATURE_DIM

# =============================================================================
# 4. Amortized AI Poincare Score & Intrinsic-Dimension Estimator
# =============================================================================

LOCAL_PCA_SCALES = (6, 12, 24)
# For each scale (global + 3 local kNN):
#   variance ratios (MAX_AMBIENT_DIM) + singular-value ratios (MAX_AMBIENT_DIM)
#   + participation ratio (1) + effective Shannon-rank exp(H) (1).
# Strictly O(D)-rotation-invariant; trailing zeros beyond D reflect the ambient subspace embedding.
_PER_SCALE_DIM = 2 * MAX_AMBIENT_DIM + 2
TRAJ_GEOM_FEATURE_DIM = (1 + len(LOCAL_PCA_SCALES)) * _PER_SCALE_DIM

def standardize_and_pad_trajectory(
    X: np.ndarray, *, max_dim: int = MAX_AMBIENT_DIM
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Standardize each active coordinate of X (T, D) to zero mean & unit std,
    and zero-pad to (T, max_dim). Returns (X_pad, mask, mean, std).
    """
    T, D = X.shape
    if D > max_dim:
        raise ValueError(f"Ambient dim {D} exceeds MAX_AMBIENT_DIM={max_dim}.")
    mean = np.mean(X, axis=0)
    std = np.maximum(np.std(X, axis=0), 1e-8)
    X_std = (X - mean) / std

    X_pad = np.zeros((T, max_dim), dtype=np.float64)
    X_pad[:, :D] = X_std
    mask = np.zeros(max_dim, dtype=np.float64)
    mask[:D] = 1.0
    return X_pad, mask, mean, std

def compute_multiscale_pca_spectrum(
    X: np.ndarray, *, max_dim: int = MAX_AMBIENT_DIM
) -> np.ndarray:
    """
    Strictly O(D)-rotation-invariant multi-scale local-PCA singular-value spectrum
    used to condition AmortizedAIPoincareEstimator across unseen systems.
    Uses isotropic scalar RMS normalization (preserving exact orthogonal invariance);
    note that spectra for D < max_dim are zero-padded in entries [D:max_dim].
    """
    T, D = X.shape
    if D > max_dim:
        raise ValueError(f"Ambient dim {D} exceeds MAX_AMBIENT_DIM={max_dim}.")
    X_c = X - np.mean(X, axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(np.sum(X_c * X_c, axis=-1)) / max(1, D)))
    X_iso = X_c / max(rms, 1e-12)

    def _spectrum_block(pts: np.ndarray) -> np.ndarray:
        c = pts - np.mean(pts, axis=0, keepdims=True)
        s = np.linalg.svd(c, compute_uv=False)
        ev = s * s
        tot_ev = float(np.sum(ev)) + 1e-18
        p_ev = ev / tot_ev
        tot_s = float(np.sum(s)) + 1e-18
        p_s = s / tot_s
        # Participation ratio (sum ev)^2 / sum(ev^2) and spectral entropy effective rank
        pr = 1.0 / max(float(np.sum(p_ev * p_ev)), 1e-12)
        p_pos = p_ev[p_ev > 1e-15]
        ent_rank = float(math.exp(-float(np.sum(p_pos * np.log(p_pos))))) if p_pos.size > 0 else 1.0
        out = np.zeros(2 * max_dim + 2, dtype=np.float64)
        out[: len(ev)] = p_ev
        out[max_dim : max_dim + len(s)] = p_s
        out[2 * max_dim] = pr / float(max_dim)
        out[2 * max_dim + 1] = ent_rank / float(max_dim)
        return out

    # 1. Global explained-variance, singular-value & effective-rank block
    feats = [_spectrum_block(X_iso)]

    # 2. Local k-NN tangent-space spectra across 3 neighborhood scales (averaged over anchors)
    sq = np.sum(X_iso * X_iso, axis=-1, keepdims=True)
    d2 = np.maximum(sq + sq.T - 2.0 * (X_iso @ X_iso.T), 0.0)
    n_anchors = min(24, T)
    anchor_idxs = np.linspace(0, T - 1, n_anchors, dtype=int)

    for k_req in LOCAL_PCA_SCALES:
        k = min(max(3, k_req), T)
        acc = np.zeros(2 * max_dim + 2, dtype=np.float64)
        for a in anchor_idxs:
            nbrs = np.argpartition(d2[a], k - 1)[:k]
            acc += _spectrum_block(X_iso[nbrs])
        feats.append(acc / n_anchors)

    return np.concatenate(feats, axis=0)  # (TRAJ_GEOM_FEATURE_DIM,)

class AmortizedAIPoincareEstimator(nn.Module):
    """
    Amortized AI Poincare architecture combining:
      1. Geometric trajectory encoder (`geom_encoder`) mapping multi-scale local-PCA
         spectra into a latent manifold context c_traj.
      2. Conditional multi-scale denoising score network (`denoiser`):
           x_hat = x_tilde + mask * net([x_tilde, mask, log_sigma, c_traj])
         trained across log-spaced noise scales sigma in [1e-3, 0.35].
      3. Direct intrinsic-dimension estimator (`dim_head`) predicting d_int in [1, D].
    """

    def __init__(
        self,
        max_dim: int = MAX_AMBIENT_DIM,
        geom_dim: int = TRAJ_GEOM_FEATURE_DIM,
        ctx_dim: int = 32,
        hidden_dim: int = 96,
    ) -> None:
        super().__init__()
        self.max_dim = max_dim
        self.geom_dim = geom_dim
        self.ctx_dim = ctx_dim
        self.hidden_dim = hidden_dim

        self.geom_encoder = nn.Sequential(
            nn.LayerNorm(geom_dim, dtype=torch.float64),
            nn.Linear(geom_dim, hidden_dim, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim, ctx_dim, dtype=torch.float64),
            nn.SiLU(),
        )
        self.dim_head = nn.Sequential(
            nn.Linear(ctx_dim + geom_dim, hidden_dim, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1, dtype=torch.float64),
        )
        self.denoiser = nn.Sequential(
            nn.Linear(4 * max_dim + 1 + ctx_dim, hidden_dim, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim, max_dim, dtype=torch.float64),
        )
        self.nbr_gate = nn.Sequential(
            nn.Linear(1 + ctx_dim, hidden_dim // 2, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1, dtype=torch.float64),
        )
        # Small output init keeps initial denoiser close to identity so score training converges smoothly
        with torch.no_grad():
            last_lin = self.denoiser[-1]
            if isinstance(last_lin, nn.Linear):
                last_lin.weight.mul_(0.1)
                last_lin.bias.zero_()
            gate_lin = self.nbr_gate[-1]
            if isinstance(gate_lin, nn.Linear):
                gate_lin.bias.fill_(2.0)

    def encode_context(self, geom_feats: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.geom_encoder(geom_feats)
        return out

    def predict_intrinsic_dim(
        self,
        geom_feats: torch.Tensor,
        ambient_dim: torch.Tensor,
        *,
        ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Predict continuous intrinsic dimension directly via non-saturating softplus
        (independent of ambient_dim so dim_head has a canonical scale across D=2..7),
        upper-bounded by ambient_dim.
        """
        c = self.encode_context(geom_feats) if ctx is None else ctx
        raw = self.dim_head(torch.cat([c, geom_feats], dim=-1)).squeeze(-1)
        d_pred = 0.5 + F_nn.softplus(raw + 1.0)
        return torch.minimum(d_pred, ambient_dim)

    def denoise(
        self,
        x_tilde: torch.Tensor,
        mask: torch.Tensor,
        log_sigma: torch.Tensor,
        ctx: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict clean manifold projection x_hat for noisy trajectory points x_tilde (P, max_dim).
        Combines an O(D)-equivariant Wiener-weighted local secant pullback (using only
        x_tilde itself, zero clean-target leakage) with a learned residual score network.
        """
        log_sig_norm = (log_sigma + 3.0) / 2.0
        sigma = torch.exp(log_sigma)
        P = x_tilde.shape[0]
        if P >= 8 and x_tilde.ndim == 2:
            # O(D)-equivariant local Wiener-PCA tangent-plane projection on x_tilde itself:
            # preserves tangent directions (S_j^2 >> k*sigma^2) while shrinking normal noise!
            # Detach inside no_grad() so zero-padded columns never cause 0/0 SVD backward NaNs.
            with torch.no_grad():
                x_det = x_tilde.detach()
                sig_det = sigma.detach()
                sq = torch.sum(x_det * x_det, dim=-1, keepdim=True)
                d2 = torch.clamp(sq + sq.T - 2.0 * (x_det @ x_det.T), min=0.0)
                k_nbr = min(6, P)
                _, top_idx = torch.topk(d2, k=k_nbr, dim=-1, largest=False)
                nbrs = x_det[top_idx]                                        # (P, k, max_dim)
                mu = nbrs.mean(dim=1, keepdim=True)                          # (P, 1, max_dim)
                centered = nbrs - mu                                         # (P, k, max_dim)
                _, S, Vh = torch.linalg.svd(centered, full_matrices=False)   # S: (P, k_min), Vh: (P, k_min, max_dim)
                ev = S * S
                noise_floor = float(k_nbr - 1) * (sig_det * sig_det)         # (P, 1)
                shrink_w = torch.clamp(ev - noise_floor, min=0.0) / torch.clamp(ev, min=1e-12)
                dx = (x_det - mu.squeeze(1)).unsqueeze(1)                    # (P, 1, max_dim)
                proj_coeff = torch.bmm(dx, Vh.transpose(1, 2)).squeeze(1)    # (P, k_min)
                x_pca = mu.squeeze(1) + torch.bmm((shrink_w * proj_coeff).unsqueeze(1), Vh).squeeze(1)
                delta_nbr = (x_pca - x_det) * mask.detach()
        else:
            delta_nbr = torch.zeros_like(x_tilde)

        gate = torch.sigmoid(self.nbr_gate(torch.cat([log_sig_norm, ctx], dim=-1)))
        inp = torch.cat([x_tilde, x_tilde * x_tilde, delta_nbr, mask, log_sig_norm, ctx], dim=-1)
        delta = gate * delta_nbr + sigma * self.denoiser(inp)
        out: torch.Tensor = (x_tilde + delta * mask) * mask
        return out

    @torch.no_grad()
    def estimate_trajectory_manifold(
        self, X: np.ndarray, *, device: torch.device | None = None
    ) -> dict[str, Any]:
        """Single-pass amortized intrinsic-dimension & invariant-count gap estimate."""
        was_training = self.training
        self.eval()
        try:
            dev = device or next(self.parameters()).device
            D = X.shape[1]
            X_pad, mask_np, _, _ = standardize_and_pad_trajectory(X, max_dim=self.max_dim)
            geom_np = compute_multiscale_pca_spectrum(X, max_dim=self.max_dim)

            geom_t = torch.tensor(geom_np, dtype=torch.float64, device=dev).unsqueeze(0)
            amb_t = torch.tensor([float(D)], dtype=torch.float64, device=dev)
            ctx = self.encode_context(geom_t)
            d_est = float(self.predict_intrinsic_dim(geom_t, amb_t)[0].item())

            # Also audit score-denoising pullback quality at probe sigma = 0.08
            x_t = torch.tensor(X_pad, dtype=torch.float64, device=dev)
            m_t = torch.tensor(mask_np, dtype=torch.float64, device=dev).unsqueeze(0).expand_as(x_t)
            sigma = 0.08
            gen = torch.Generator(device=dev).manual_seed(0)
            eps_n = torch.randn(x_t.shape, dtype=torch.float64, device=dev, generator=gen) * m_t
            x_noisy = x_t + sigma * eps_n
            ls_t = torch.full((x_t.shape[0], 1), math.log(sigma), dtype=torch.float64, device=dev)
            x_hat = self.denoise(x_noisy, m_t, ls_t, ctx.expand(x_t.shape[0], -1))
            mse_noisy = float(torch.mean((x_noisy - x_t) ** 2).item())
            mse_denoised = float(torch.mean((x_hat - x_t) ** 2).item())

            d_round = max(1, min(D, int(round(d_est))))
            return {
                "ambient_dim": D,
                "intrinsic_dim_est": d_est,
                "intrinsic_dim_rounded": d_round,
                "invariant_count_gap": max(0, D - d_round),
                "denoise_mse_ratio": mse_denoised / max(mse_noisy, 1e-18),
            }
        finally:
            if was_training:
                self.train()

# =============================================================================
# 5. Dual-Head SINDy Invariant & Term Pruner (CEGAR Exact vs. Approximate)
# =============================================================================

class SINDyPrunerNet(nn.Module):
    """
    Dual-head FP64 pruner trained with CEGAR hard negatives:
      - `score_invariant(feats_16d)`: probability that a candidate invariant h(x)
        is an exact algebraic invariant (passes Lean 4) vs. an approximate/spurious drift.
      - `score_term(feats_8d)`: probability that a candidate SINDy library term belongs
        in the sparse symbolic vector field F(x).
    """

    def __init__(
        self,
        inv_in_dim: int = INVARIANT_FEATURE_DIM,
        term_in_dim: int = TERM_FEATURE_DIM,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.inv_in_dim = inv_in_dim
        self.term_in_dim = term_in_dim
        self.hidden_dim = hidden_dim

        self.inv_head = nn.Sequential(
            nn.LayerNorm(inv_in_dim, dtype=torch.float64),
            nn.Linear(inv_in_dim, hidden_dim, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, dtype=torch.float64),
        )
        self.term_head = nn.Sequential(
            nn.LayerNorm(term_in_dim, dtype=torch.float64),
            nn.Linear(term_in_dim, hidden_dim // 2, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1, dtype=torch.float64),
        )

    def invariant_logits(self, feats: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.inv_head(feats).squeeze(-1)
        return out

    def term_logits(self, feats: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.term_head(feats).squeeze(-1)
        return out

    @torch.no_grad()
    def predict_invariant_exact_prob(self, feats: np.ndarray | torch.Tensor) -> np.ndarray:
        was_training = self.training
        self.eval()
        try:
            dev = next(self.parameters()).device
            t = (
                feats.to(device=dev, dtype=torch.float64)
                if isinstance(feats, torch.Tensor)
                else torch.tensor(feats, dtype=torch.float64, device=dev)
            )
            if t.ndim == 1:
                t = t.unsqueeze(0)
            return torch.sigmoid(self.invariant_logits(t)).cpu().numpy()
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def predict_term_keep_prob(self, feats: np.ndarray | torch.Tensor) -> np.ndarray:
        was_training = self.training
        self.eval()
        try:
            dev = next(self.parameters()).device
            t = (
                feats.to(device=dev, dtype=torch.float64)
                if isinstance(feats, torch.Tensor)
                else torch.tensor(feats, dtype=torch.float64, device=dev)
            )
            if t.ndim == 1:
                t = t.unsqueeze(0)
            return torch.sigmoid(self.term_logits(t)).cpu().numpy()
        finally:
            if was_training:
                self.train()
