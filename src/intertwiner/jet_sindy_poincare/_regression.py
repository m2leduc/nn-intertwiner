"""Column-normalized sequential thresholded least squares for jet data."""

from __future__ import annotations

import logging
import math

import numpy as np

from .models import JetDataset

logger = logging.getLogger(__name__)


def _solve_ridge_lstsq(a: np.ndarray, b: np.ndarray, ridge_alpha: float) -> np.ndarray:
    """Solve the augmented system directly without forming normal equations."""
    if ridge_alpha > 0.0:
        n_cols = a.shape[1]
        a = np.vstack([a, math.sqrt(ridge_alpha) * np.eye(n_cols)])
        b = np.concatenate([b, np.zeros(n_cols)])
    weights = np.asarray(np.linalg.lstsq(a, b, rcond=None)[0], dtype=np.float64)
    if not np.isfinite(weights).all():
        raise ValueError("Non-finite SINDy least-squares weights.")
    return weights


def fit_stlsq(
    dataset: JetDataset, phi: np.ndarray, threshold: float, ridge_alpha: float, max_iter: int
) -> np.ndarray:
    """Normalize each column and output separately, even across disparate physical scales."""
    if not all(np.isfinite(t).all() for t in dataset.t_list):
        raise ValueError("SINDy fitting requires finite times.")
    span = max((float(np.ptp(t)) for t in dataset.t_list if t.size > 1), default=1.0)
    # hypot avoids squaring unscaled entries. A zero column has no contribution.
    norms = np.hypot.reduce(phi, axis=0)
    norms[norms == 0.0] = 1.0
    design = phi / norms
    speeds = np.hypot.reduce(dataset.xdot_all, axis=0)
    global_speed = np.hypot.reduce(speeds)
    amplitudes = np.hypot.reduce(dataset.x_all, axis=0)
    coeffs = np.zeros((dataset.ambient_dim, phi.shape[1]), dtype=np.float64)
    for i, speed in enumerate(speeds):
        # Preserve the stationary-coordinate test relative to BOTH global
        # velocity and the coordinate's own amplitude.
        if speed == 0 or (
            amplitudes[i] > 0 and speed <= 1e-15 * global_speed
            and speed <= (1e-14 * amplitudes[i]) / max(span, 1.0)
        ):
            continue
        target = dataset.xdot_all[:, i] / speed
        weights = _solve_ridge_lstsq(design, target, ridge_alpha)
        active = np.ones(phi.shape[1], dtype=bool)
        converged = False
        for _ in range(max_iter):
            keep = np.abs(weights) >= threshold
            if np.array_equal(keep, active):
                converged = True
                break
            weights.fill(0.0)
            if not np.any(keep):
                converged = True
                logger.warning(
                    "STLSQ zeroed all active weights for coordinate %d (%s).",
                    i,
                    dataset.symbol_names[i],
                )
                break
            active = keep
            weights[active] = _solve_ridge_lstsq(design[:, active], target, ridge_alpha)
        if not converged:
            logger.warning(
                "STLSQ reached max_iter=%d without converging for coordinate %d (%s).",
                max_iter,
                i,
                dataset.symbol_names[i],
            )

        # Combine exponents before rescaling. Either intermediate product or
        # quotient alone can overflow even when the physical coefficient fits.
        mantissa, exponent = np.frexp(weights)
        scale, power = np.frexp(speed)
        columns, offsets = np.frexp(norms)
        coeffs[i] = np.ldexp(mantissa * scale / columns, exponent + power - offsets)
        if not np.isfinite(coeffs[i]).all():
            raise ValueError(f"Non-finite rescaled SINDy coefficient for coordinate {dataset.symbol_names[i]}.")
        if np.any((weights != 0) & (coeffs[i] == 0)):
            raise ValueError("Underflow in active SINDy coefficient.")
    return coeffs
