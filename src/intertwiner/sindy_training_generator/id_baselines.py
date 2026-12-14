"""Classical intrinsic-dimension baselines: Levina-Bickel (MLE) and TwoNN."""

from __future__ import annotations

import math

import numpy as np


def _pairwise_sorted_nonzero_dists(X: np.ndarray, *, max_points: int = 256) -> np.ndarray:
    """Standardize active columns and return sorted pairwise Euclidean distances (excluding self)."""
    pts = np.asarray(X, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 4:
        return np.empty((0, 0), dtype=np.float64)
    if pts.shape[0] > max_points:
        idx = np.linspace(0, pts.shape[0] - 1, max_points, dtype=int)
        pts = pts[idx]
    std = np.std(pts, axis=0)
    active = std > 1e-12
    if not np.any(active):
        return np.empty((0, 0), dtype=np.float64)
    Z = (pts[:, active] - np.mean(pts[:, active], axis=0)) / std[active]
    sq = np.sum(Z * Z, axis=1, keepdims=True)
    d2 = np.maximum(sq + sq.T - 2.0 * (Z @ Z.T), 0.0)
    dists = np.sqrt(d2)
    np.fill_diagonal(dists, np.inf)
    return np.sort(dists, axis=1)[:, :-1]


def estimate_id_levina_bickel(
    X: np.ndarray,
    *,
    k: int = 12,
    max_points: int = 256,
    mackay_ghahramani: bool = True,
) -> float:
    """
    Levina & Bickel (2004, NeurIPS) MLE intrinsic-dimension estimator (with optional
    MacKay & Ghahramani 2005 harmonic-mean de-biasing).
    """
    D = int(X.shape[1]) if X.ndim == 2 else 1
    sorted_d = _pairwise_sorted_nonzero_dists(X, max_points=max_points)
    if sorted_d.size == 0 or sorted_d.shape[1] < 3:
        return 1.0
    k_eff = min(max(3, int(k)), sorted_d.shape[1])
    tk = sorted_d[:, k_eff - 1]
    tj = sorted_d[:, : k_eff - 1]
    valid = (tk > 1e-12) & np.all(tj > 1e-12, axis=1)
    if not np.any(valid):
        return 1.0
    log_ratios = np.log(tk[valid, None] / tj[valid, :])
    inv_m_i = np.mean(log_ratios, axis=1)
    pos = inv_m_i > 1e-12
    if not np.any(pos):
        return float(D)
    if mackay_ghahramani:
        est = 1.0 / float(np.mean(inv_m_i[pos]))
    else:
        est = float(np.mean(1.0 / inv_m_i[pos]))
    return float(np.clip(est, 0.5, float(D)))


def estimate_id_twonn(
    X: np.ndarray,
    *,
    discard_top_frac: float = 0.10,
    max_points: int = 256,
) -> float:
    """
    Facco, d'Errico, Rodriguez & Laio (2017, Sci. Rep. 7, 12140) TwoNN
    intrinsic-dimension estimator using 1st and 2nd nearest-neighbor distance ratios.
    """
    D = int(X.shape[1]) if X.ndim == 2 else 1
    sorted_d = _pairwise_sorted_nonzero_dists(X, max_points=max_points)
    if sorted_d.size == 0 or sorted_d.shape[1] < 2:
        return 1.0
    r1 = sorted_d[:, 0]
    r2 = sorted_d[:, 1]
    valid = (r1 > 1e-12) & (r2 > r1 * (1.0 + 1e-12))
    if int(np.sum(valid)) < 4:
        return 1.0
    mu = np.sort(r2[valid] / r1[valid])
    n_tot = len(mu)
    n_keep = max(3, int(math.floor((1.0 - max(0.0, min(0.5, discard_top_frac))) * n_tot)))
    mu_use = mu[:n_keep]
    emp_f = np.arange(1, n_keep + 1, dtype=np.float64) / float(n_tot + 1)
    x_log = np.log(mu_use)
    y_log = -np.log(np.maximum(1.0 - emp_f, 1e-12))
    denom = float(np.dot(x_log, x_log))
    if denom <= 1e-18:
        return 1.0
    est = float(np.dot(x_log, y_log) / denom)
    return float(np.clip(est, 0.5, float(D)))
