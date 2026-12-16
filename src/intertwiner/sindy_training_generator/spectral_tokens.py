"""Dimension-agnostic multi-scale local-PCA spectral tokenization for AI Poincare."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .models import MAX_AMBIENT_DIM

if TYPE_CHECKING:
    from .models import SINDyTrajectorySample

LOCAL_PCA_SCALES: tuple[int, ...] = (6, 12, 24)
NUM_PCA_SCALES: int = 1 + len(LOCAL_PCA_SCALES)
SPECTRAL_TOKEN_DIM: int = 6
SCALE_SUMMARY_DIM: int = 4
POINCARE_ENCODER_TYPE: str = "set_attention"
TRAJ_GEOM_FEATURE_DIM: int = NUM_PCA_SCALES * (SPECTRAL_TOKEN_DIM + SCALE_SUMMARY_DIM)


@dataclass(frozen=True)
class MultiscalePCASpectrum:
    """
    Strictly O(D)-rotation-invariant, dimension-agnostic multi-scale local-PCA
    token set over the active `D` singular values (never zero-padding fixed slots
    into dense linear weights).
    """

    tokens: np.ndarray       # (S, K, SPECTRAL_TOKEN_DIM) float64
    token_mask: np.ndarray   # (S, K) float64 in {0.0, 1.0}
    summaries: np.ndarray    # (S, SCALE_SUMMARY_DIM) float64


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


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -40.0, 40.0)
    return np.asarray(1.0 / (1.0 + np.exp(-x_c)), dtype=np.float64)


def compute_multiscale_pca_spectrum(
    X: np.ndarray,
    *,
    pad_to: int | None = None,
) -> MultiscalePCASpectrum:
    """
    Compute strictly O(D)-invariant multi-scale local-PCA spectral tokens over the
    active `D` modes across global + local kNN scales.

    When `pad_to` is None (default for inference), returns exact unpadded arrays
    with `K = D` supporting arbitrary ambient dimension `D`. When `pad_to` is set
    (for mini-batch stacking across heterogeneous `D`), slots `[D:pad_to]` are
    explicitly masked out (`token_mask[:, D:] = 0.0`) so masked attention produces
    identical outputs regardless of `pad_to`.
    """
    T, D = X.shape
    if D < 1:
        raise ValueError(f"Trajectory ambient dim must be >= 1, got {D}.")
    if pad_to is not None and D > pad_to:
        raise ValueError(f"Ambient dim {D} exceeds pad_to={pad_to}.")

    X_c = X - np.mean(X, axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(np.sum(X_c * X_c, axis=-1)) / max(1, D)))
    X_iso = X_c / max(rms, 1e-12)

    log_hi = math.log10(0.02)
    log_lo = math.log10(0.003)

    def _active_block(pts: np.ndarray, scale_idx: int) -> tuple[np.ndarray, np.ndarray]:
        c = pts - np.mean(pts, axis=0, keepdims=True)
        s_raw = np.linalg.svd(c, compute_uv=False)
        s = np.zeros(D, dtype=np.float64)
        s[: min(D, len(s_raw))] = s_raw[: min(D, len(s_raw))]
        ev = s * s
        tot_ev = float(np.sum(ev)) + 1e-18
        p_ev = ev / tot_ev
        tot_s = float(np.sum(s)) + 1e-18
        p_s = s / tot_s
        cum_ev = np.cumsum(p_ev)
        rel_s = s / max(float(s[0]), 1e-18)
        log_p_ev = np.log10(np.maximum(p_ev, 1e-12))

        tok = np.empty((D, SPECTRAL_TOKEN_DIM), dtype=np.float64)
        tok[:, 0] = p_ev
        tok[:, 1] = log_p_ev / 12.0
        tok[:, 2] = p_s
        tok[:, 3] = cum_ev
        tok[:, 4] = rel_s
        tok[:, 5] = float(scale_idx) / float(max(1, NUM_PCA_SCALES - 1))

        pr = 1.0 / max(float(np.sum(p_ev * p_ev)), 1e-12)
        p_pos = p_ev[p_ev > 1e-15]
        ent_rank = float(math.exp(-float(np.sum(p_pos * np.log(p_pos))))) if p_pos.size > 0 else 1.0
        eff_hi = float(np.sum(_sigmoid_np(10.0 * (log_p_ev - log_hi))))
        eff_lo = float(np.sum(_sigmoid_np(10.0 * (log_p_ev - log_lo))))
        summary = np.array([pr, ent_rank, eff_hi, eff_lo], dtype=np.float64)
        return tok, summary

    scale_toks: list[np.ndarray] = []
    scale_sums: list[np.ndarray] = []

    t0, s0 = _active_block(X_iso, 0)
    scale_toks.append(t0)
    scale_sums.append(s0)

    sq = np.sum(X_iso * X_iso, axis=-1, keepdims=True)
    d2 = np.maximum(sq + sq.T - 2.0 * (X_iso @ X_iso.T), 0.0)
    n_anchors = min(24, T)
    anchor_idxs = np.linspace(0, T - 1, n_anchors, dtype=int)

    for s_idx, k_req in enumerate(LOCAL_PCA_SCALES, start=1):
        k = min(max(3, k_req), T)
        acc_t = np.zeros((D, SPECTRAL_TOKEN_DIM), dtype=np.float64)
        acc_s = np.zeros(SCALE_SUMMARY_DIM, dtype=np.float64)
        for a in anchor_idxs:
            nbrs = np.argpartition(d2[a], k - 1)[:k]
            tk, sk = _active_block(X_iso[nbrs], s_idx)
            acc_t += tk
            acc_s += sk
        scale_toks.append(acc_t / n_anchors)
        scale_sums.append(acc_s / n_anchors)

    tok_active = np.stack(scale_toks, axis=0)
    sum_arr = np.stack(scale_sums, axis=0)

    if pad_to is None:
        return MultiscalePCASpectrum(
            tokens=tok_active,
            token_mask=np.ones((NUM_PCA_SCALES, D), dtype=np.float64),
            summaries=sum_arr,
        )

    tok_pad = np.zeros((NUM_PCA_SCALES, pad_to, SPECTRAL_TOKEN_DIM), dtype=np.float64)
    tok_pad[:, :D, :] = tok_active
    mask_pad = np.zeros((NUM_PCA_SCALES, pad_to), dtype=np.float64)
    mask_pad[:, :D] = 1.0
    return MultiscalePCASpectrum(tokens=tok_pad, token_mask=mask_pad, summaries=sum_arr)


def pack_poincare_step_batch(
    p_trajs: list[SINDyTrajectorySample],
    *,
    max_dim: int,
    rng: np.random.Generator,
    window_len: int = 48,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[np.ndarray],
    list[np.ndarray],
]:
    """Pack balanced Step-A trajectories into padded spectral token & clean window arrays."""
    tok_list: list[np.ndarray] = []
    tok_mask_list: list[np.ndarray] = []
    sum_list: list[np.ndarray] = []
    amb_list: list[float] = []
    d_true_list: list[float] = []
    x_clean_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    for tr in p_trajs:
        x_clean_pad, mask_np, _, _ = standardize_and_pad_trajectory(tr.X_clean, max_dim=max_dim)
        spec = compute_multiscale_pca_spectrum(tr.X_noisy, pad_to=max_dim)
        tok_list.append(spec.tokens)
        tok_mask_list.append(spec.token_mask)
        sum_list.append(spec.summaries)
        amb_list.append(float(tr.ambient_dim))
        d_true_list.append(float(tr.true_intrinsic_dim))
        wl = min(window_len, len(x_clean_pad))
        sw = int(rng.integers(0, len(x_clean_pad) - wl + 1)) if len(x_clean_pad) > wl else 0
        x_clean_list.append(x_clean_pad[sw : sw + wl])
        mask_list.append(mask_np)
    return (
        np.stack(tok_list, axis=0),
        np.stack(tok_mask_list, axis=0),
        np.stack(sum_list, axis=0),
        np.asarray(amb_list, dtype=np.float64),
        np.asarray(d_true_list, dtype=np.float64),
        x_clean_list,
        mask_list,
    )


__all__ = [
    "LOCAL_PCA_SCALES",
    "NUM_PCA_SCALES",
    "POINCARE_ENCODER_TYPE",
    "SCALE_SUMMARY_DIM",
    "SPECTRAL_TOKEN_DIM",
    "TRAJ_GEOM_FEATURE_DIM",
    "MultiscalePCASpectrum",
    "compute_multiscale_pca_spectrum",
    "pack_poincare_step_batch",
    "standardize_and_pad_trajectory",
]
