from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_nn

from .models import INVARIANT_FEATURE_DIM, MAX_AMBIENT_DIM, TERM_FEATURE_DIM
from .spectral_tokens import (
    LOCAL_PCA_SCALES,
    NUM_PCA_SCALES,
    POINCARE_ENCODER_TYPE,
    SCALE_SUMMARY_DIM,
    SPECTRAL_TOKEN_DIM,
    TRAJ_GEOM_FEATURE_DIM,
    MultiscalePCASpectrum,
    compute_multiscale_pca_spectrum,
    standardize_and_pad_trajectory,
)

# =============================================================================
# 4. Dimension-Agnostic Amortized AI Poincare Score & Intrinsic-Dim Estimator
# =============================================================================

__all__ = [
    "LOCAL_PCA_SCALES",
    "NUM_PCA_SCALES",
    "POINCARE_ENCODER_TYPE",
    "SCALE_SUMMARY_DIM",
    "SPECTRAL_TOKEN_DIM",
    "TRAJ_GEOM_FEATURE_DIM",
    "AmortizedAIPoincareEstimator",
    "MultiscalePCASpectrum",
    "SINDyPrunerNet",
    "SpectralSetAttentionEncoder",
    "compute_multiscale_pca_spectrum",
    "standardize_and_pad_trajectory",
]


class SpectralSetAttentionEncoder(nn.Module):
    """
    Dimension-agnostic masked set/attention encoder over active singular-value tokens.
    Produces identical embeddings regardless of `K >= D` padding length and exact O(D)
    rotation invariance across arbitrary ambient dimensions `D`.
    """

    def __init__(
        self,
        tok_dim: int = SPECTRAL_TOKEN_DIM,
        summary_dim: int = SCALE_SUMMARY_DIM,
        n_scales: int = NUM_PCA_SCALES,
        embed_dim: int = 32,
        ctx_dim: int = 32,
    ) -> None:
        super().__init__()
        self.tok_dim = tok_dim
        self.summary_dim = summary_dim
        self.n_scales = n_scales
        self.embed_dim = embed_dim
        self.ctx_dim = ctx_dim

        self.tok_mlp = nn.Sequential(
            nn.Linear(tok_dim, embed_dim, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim, dtype=torch.float64),
        )
        self.q_proj = nn.Linear(embed_dim, embed_dim, dtype=torch.float64)
        self.k_proj = nn.Linear(embed_dim, embed_dim, dtype=torch.float64)
        self.v_proj = nn.Linear(embed_dim, embed_dim, dtype=torch.float64)
        self.attn_norm = nn.LayerNorm(embed_dim, dtype=torch.float64)

        self.pool_score = nn.Linear(embed_dim, 1, dtype=torch.float64)
        self.count_gate = nn.Linear(embed_dim, 1, dtype=torch.float64)

        self.scale_mlp = nn.Sequential(
            nn.Linear(2 * embed_dim + summary_dim, embed_dim, dtype=torch.float64),
            nn.SiLU(),
        )
        self.ctx_proj = nn.Sequential(
            nn.Linear(n_scales * (embed_dim + summary_dim), ctx_dim, dtype=torch.float64),
            nn.SiLU(),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        summaries: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            tokens: (B, S, K, tok_dim)
            token_mask: (B, S, K) with 1.0 for active modes and 0.0 for padded slots
            summaries: (B, S, summary_dim)
        Returns:
            ctx: (B, ctx_dim)
        """
        B, S, K, _ = tokens.shape
        bs = B * S
        tok_flat = tokens.reshape(bs, K, self.tok_dim)
        mask_flat = token_mask.reshape(bs, K)
        # Spectral-energy gate g_zero = p_ev / (p_ev + 1e-4) vanishes identically for
        # zero singular values, guaranteeing exact invariance under isometric embeddings R^D -> R^(D+k).
        p_ev_flat = torch.clamp(tok_flat[..., 0], min=0.0)
        energy_gate = (p_ev_flat / (p_ev_flat + 1e-4)) * mask_flat
        eff_mask_u = energy_gate.unsqueeze(-1)
        inactive = (mask_flat < 0.5) | (p_ev_flat <= 1e-12)
        # Guarantee at least slot 0 remains active in degenerate all-zero inputs
        all_inactive = inactive.all(dim=-1, keepdim=True)
        inactive = torch.where(all_inactive, torch.arange(K, device=tokens.device).unsqueeze(0) > 0, inactive)

        h0 = self.tok_mlp(tok_flat) * eff_mask_u
        q = self.q_proj(h0)
        k = self.k_proj(h0)
        v = self.v_proj(h0)
        scale_inv = 1.0 / math.sqrt(float(self.embed_dim))
        attn_logits = torch.bmm(q, k.transpose(1, 2)) * scale_inv
        attn_logits = attn_logits.masked_fill(inactive.unsqueeze(1), -1e9)
        attn_w = torch.softmax(attn_logits, dim=-1)
        h = self.attn_norm(h0 + torch.bmm(attn_w, v)) * eff_mask_u

        # Masked attention pooling (spectral shape/gaps) + energy-gated sum pooling (active mode counts)
        pool_logits = self.pool_score(h).squeeze(-1).masked_fill(inactive, -1e9)
        pool_w = torch.softmax(pool_logits, dim=-1).unsqueeze(-1)
        pooled_attn = torch.sum(pool_w * h, dim=1)
        cnt_gate = torch.sigmoid(self.count_gate(h)) * eff_mask_u
        pooled_cnt = torch.sum(cnt_gate * h, dim=1)

        sum_flat = summaries.reshape(bs, self.summary_dim)
        scale_emb = self.scale_mlp(torch.cat([pooled_attn, pooled_cnt, sum_flat], dim=-1))
        scale_cat = torch.cat([scale_emb, sum_flat], dim=-1).reshape(B, S * (self.embed_dim + self.summary_dim))
        out: torch.Tensor = self.ctx_proj(scale_cat)
        return out


class AmortizedAIPoincareEstimator(nn.Module):
    """
    Dimension-agnostic Amortized AI Poincare architecture combining:
      1. `SpectralSetAttentionEncoder` (`geom_encoder`) mapping active-mode multi-scale
         local-PCA spectral tokens into a latent manifold context `c_traj` without any
         ambient-dimension zero-padding leakage.
      2. Conditional multi-scale denoising score network (`denoiser`):
           x_hat = x_tilde + mask * net([x_tilde, mask, log_sigma, c_traj])
         trained across log-spaced noise scales sigma in [1e-3, 0.35].
      3. Direct intrinsic-dimension estimator (`dim_head`) predicting d_int in [1, D].
    """

    def __init__(
        self,
        max_dim: int = MAX_AMBIENT_DIM,
        tok_dim: int = SPECTRAL_TOKEN_DIM,
        summary_dim: int = SCALE_SUMMARY_DIM,
        ctx_dim: int = 32,
        hidden_dim: int = 96,
    ) -> None:
        super().__init__()
        self.max_dim = max_dim
        self.tok_dim = tok_dim
        self.summary_dim = summary_dim
        self.ctx_dim = ctx_dim
        self.hidden_dim = hidden_dim
        self.encoder_type = POINCARE_ENCODER_TYPE

        self.geom_encoder = SpectralSetAttentionEncoder(
            tok_dim=tok_dim,
            summary_dim=summary_dim,
            n_scales=NUM_PCA_SCALES,
            embed_dim=ctx_dim,
            ctx_dim=ctx_dim,
        )
        dim_in = ctx_dim + NUM_PCA_SCALES * summary_dim
        self.dim_head = nn.Sequential(
            nn.Linear(dim_in, hidden_dim, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1, dtype=torch.float64),
        )
        # O(D)-equivariant scalar-coefficient score network: consumes strictly O(D)-invariant
        # scalars [||x||, ||delta_nbr||, ||x_rel||, <x, delta_nbr>, <x_rel, delta_nbr>, log_sigma, ctx]
        # and outputs scalar weights (c_rel, c_rad) for equivariant basis vectors (x_rel, x_tilde).
        self.denoiser = nn.Sequential(
            nn.Linear(6 + ctx_dim, hidden_dim, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 2, dtype=torch.float64),
        )
        self.nbr_gate = nn.Sequential(
            nn.Linear(2 + ctx_dim, hidden_dim // 2, dtype=torch.float64),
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
                gate_lin.bias.zero_()

    def encode_context(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        summaries: torch.Tensor,
    ) -> torch.Tensor:
        out: torch.Tensor = self.geom_encoder(tokens, token_mask, summaries)
        return out

    def predict_intrinsic_dim(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        summaries: torch.Tensor,
        ambient_dim: torch.Tensor,
        *,
        ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Predict continuous intrinsic dimension directly from dimension-agnostic
        set-attention context + scale summaries, upper-bounded by `ambient_dim`.
        """
        c = self.encode_context(tokens, token_mask, summaries) if ctx is None else ctx
        sum_flat = summaries.reshape(summaries.shape[0], -1)
        raw = self.dim_head(torch.cat([c, sum_flat], dim=-1)).squeeze(-1)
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
        Exact O(D)-equivariant manifold projection x_hat for noisy trajectory points x_tilde (P, D_pad).
        Scope note: for P >= 8, uses transductive batch-coupled local Wiener-PCA secant pullback
        (zero clean-target leakage; O(D)-equivariant & permutation-equivariant) combined with
        scalar-invariant learned weights on the O(D)-equivariant basis (delta_nbr, x_rel, x_tilde).
        For P < 8, falls back to purely point-wise O(D)-equivariant radial shrinkage.
        """
        log_sig_norm = (log_sigma + 3.0) / 2.0
        sigma = torch.exp(log_sigma)
        x_m = x_tilde * mask
        P = x_m.shape[0]
        if P >= 8 and x_m.ndim == 2:
            with torch.no_grad():
                x_det = x_m.detach()
                sig_det = sigma.detach()
                sq = torch.sum(x_det * x_det, dim=-1, keepdim=True)
                d2 = torch.clamp(sq + sq.T - 2.0 * (x_det @ x_det.T), min=0.0)
                k_nbr = min(6, P)
                _, top_idx = torch.topk(d2, k=k_nbr, dim=-1, largest=False)
                nbrs = x_det[top_idx]                                        # (P, k, D_pad)
                mu = nbrs.mean(dim=1, keepdim=True)                          # (P, 1, D_pad)
                centered = nbrs - mu                                         # (P, k, D_pad)
                _, S, Vh = torch.linalg.svd(centered, full_matrices=False)   # S: (P, k_min), Vh: (P, k_min, D_pad)
                ev = S * S
                noise_floor = float(k_nbr - 1) * (sig_det * sig_det)         # (P, 1)
                shrink_w = torch.clamp(ev - noise_floor, min=0.0) / torch.clamp(ev, min=1e-12)
                x_rel_det = x_det - mu.squeeze(1)                            # (P, D_pad)
                proj_coeff = torch.bmm(x_rel_det.unsqueeze(1), Vh.transpose(1, 2)).squeeze(1)
                x_pca = mu.squeeze(1) + torch.bmm((shrink_w * proj_coeff).unsqueeze(1), Vh).squeeze(1)
                delta_nbr = (x_pca - x_det) * mask.detach()
                x_rel = x_rel_det * mask.detach()
        else:
            delta_nbr = torch.zeros_like(x_m)
            x_rel = torch.zeros_like(x_m)

        # Strictly O(D)-invariant scalar features (exact under any orthogonal rotation on active dims)
        n_x = torch.sqrt(torch.sum(x_m * x_m, dim=-1, keepdim=True) + 1e-18)
        n_nbr = torch.sqrt(torch.sum(delta_nbr * delta_nbr, dim=-1, keepdim=True) + 1e-18)
        n_rel = torch.sqrt(torch.sum(x_rel * x_rel, dim=-1, keepdim=True) + 1e-18)
        ip_x_nbr = torch.sum(x_m * delta_nbr, dim=-1, keepdim=True) / (n_x * n_nbr + 1e-12)
        ip_rel_nbr = torch.sum(x_rel * delta_nbr, dim=-1, keepdim=True) / (n_rel * n_nbr + 1e-12)

        nbr_rel = torch.log1p(n_nbr / torch.clamp(sigma, min=1e-6))
        gate = torch.sigmoid(self.nbr_gate(torch.cat([log_sig_norm, nbr_rel, ctx], dim=-1)))
        inv_feats = torch.cat(
            [torch.log1p(n_x), nbr_rel, torch.log1p(n_rel), ip_x_nbr, ip_rel_nbr, log_sig_norm, ctx],
            dim=-1,
        )
        coeffs = self.denoiser(inv_feats)  # (P, 2)
        c_rel = coeffs[:, 0:1]
        c_rad = coeffs[:, 1:2]
        delta = gate * delta_nbr + sigma * (c_rel * x_rel + c_rad * x_m)
        out: torch.Tensor = (x_m + delta * mask) * mask
        return out

    @torch.no_grad()
    def estimate_trajectory_manifold(
        self,
        X: np.ndarray,
        *,
        device: torch.device | None = None,
        is_dissipative: bool = False,
    ) -> dict[str, Any]:
        """
        Single-pass dimension-agnostic intrinsic-dimension, manifold codimension,
        and conservative invariant-count gap estimate (returns invariant_count_gap=0
        when is_dissipative=True so strange-attractor codimension is not conflated
        with conserved first integrals).
        """
        was_training = self.training
        self.eval()
        try:
            dev = device or next(self.parameters()).device
            D = X.shape[1]
            # Unpadded exact active-D spectral tokens (works for arbitrary ambient dim D)
            spec = compute_multiscale_pca_spectrum(X, pad_to=None)
            tok_t = torch.tensor(spec.tokens, dtype=torch.float64, device=dev).unsqueeze(0)
            msk_t = torch.tensor(spec.token_mask, dtype=torch.float64, device=dev).unsqueeze(0)
            sum_t = torch.tensor(spec.summaries, dtype=torch.float64, device=dev).unsqueeze(0)
            amb_t = torch.tensor([float(D)], dtype=torch.float64, device=dev)

            ctx = self.encode_context(tok_t, msk_t, sum_t)
            d_est = float(self.predict_intrinsic_dim(tok_t, msk_t, sum_t, amb_t, ctx=ctx)[0].item())

            denoise_ratio: float | None = None
            if D <= self.max_dim:
                X_pad, mask_np, _, _ = standardize_and_pad_trajectory(X, max_dim=self.max_dim)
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
                denoise_ratio = mse_denoised / max(mse_noisy, 1e-18)

            d_round = max(1, min(D, int(round(d_est))))
            codim = max(0, D - d_round)
            return {
                "ambient_dim": D,
                "intrinsic_dim_est": d_est,
                "intrinsic_dim_rounded": d_round,
                "manifold_codimension": codim,
                "invariant_count_gap": 0 if is_dissipative else codim,
                "is_dissipative": is_dissipative,
                "denoise_mse_ratio": denoise_ratio,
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
