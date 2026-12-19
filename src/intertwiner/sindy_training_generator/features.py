from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from fractions import Fraction

import numpy as np

from .models import CandidateInvariantTrainingItem, SINDyTermTrainingItem


def _estimate_fd_derivatives(t_grid: np.ndarray, X: np.ndarray) -> np.ndarray:
    """
    Fourth-order central finite differences on uniform grids (falling back to
    2nd-order `np.gradient` on non-uniform or very short grids), faithfully
    capturing O(sigma / dt) noise amplification without O(dt^2) truncation bias.
    """
    T = len(t_grid)
    if T < 5:
        if T >= 3:
            return np.asarray(np.gradient(X, t_grid, axis=0, edge_order=2), dtype=np.float64)
        return np.asarray(np.gradient(X, t_grid, axis=0, edge_order=1), dtype=np.float64)
    dts = np.diff(t_grid)
    h = float(np.mean(dts))
    if abs(h) < 1e-15 or float(np.max(np.abs(dts - h))) > 1e-6 * abs(h):
        return np.asarray(np.gradient(X, t_grid, axis=0, edge_order=2), dtype=np.float64)

    dX = np.empty_like(X, dtype=np.float64)
    # 4th-order central interior stencil
    dX[2:-2] = (-X[4:] + 8.0 * X[3:-1] - 8.0 * X[1:-3] + X[:-4]) / (12.0 * h)
    # 4th-order one-sided boundary stencils
    dX[0] = (-25.0 * X[0] + 48.0 * X[1] - 36.0 * X[2] + 16.0 * X[3] - 3.0 * X[4]) / (12.0 * h)
    dX[1] = (-3.0 * X[0] - 10.0 * X[1] + 18.0 * X[2] - 6.0 * X[3] + X[4]) / (12.0 * h)
    dX[-2] = (-X[-5] + 6.0 * X[-4] - 18.0 * X[-3] + 10.0 * X[-2] + 3.0 * X[-1]) / (12.0 * h)
    dX[-1] = (3.0 * X[-5] - 16.0 * X[-4] + 36.0 * X[-3] - 48.0 * X[-2] + 25.0 * X[-1]) / (12.0 * h)
    return dX

def extract_invariant_pruner_features(
    h_vals: np.ndarray,
    dh_dt_vals: np.ndarray,
    grad_h_norms: np.ndarray,
    vf_norms: np.ndarray,
    t_grid: np.ndarray,
    *,
    complexity_nodes: int = 8,
    is_laurent: bool = False,
) -> tuple[np.ndarray, float]:
    """
    Compute 16 scale-invariant diagnostic features distinguishing exact algebraic
    invariants (even under measurement noise) from CEGAR hard-negative approximate
    invariants (such as 1-loop invariants on 2-loop RG flows where dh/dt = O(a^3)).
    """
    eps = 1e-18
    h = np.asarray(h_vals, dtype=np.float64)
    dh = np.asarray(dh_dt_vals, dtype=np.float64)
    gn = np.asarray(grad_h_norms, dtype=np.float64)
    fn = np.asarray(vf_norms, dtype=np.float64)
    t = np.asarray(t_grid, dtype=np.float64)

    dt_span = max(abs(float(t[-1] - t[0])), 1e-12)
    h_scale = max(float(np.mean(np.abs(h))), float(np.std(h)), 1e-12)
    rate_ref = 1.0 / dt_span

    # Trim the 2 one-sided 4th-order boundary FD points on each end (5.9x noise gain)
    # when evaluating FD-derived drift and Lie-orthogonality magnitudes.
    sl = slice(2, -2) if len(dh) >= 8 else slice(None)
    dh_int = dh[sl]
    gn_int = gn[sl]
    fn_int = fn[sl]

    # Normalized Lie-derivative orthogonality cosine: |grad h . F| / (||grad h|| ||F||)
    gf_scale = gn_int * fn_int + eps
    orth = np.abs(dh_int) / gf_scale
    rms_orth = float(np.sqrt(np.mean(orth * orth)))
    max_orth = float(np.max(orth))

    # Relative temporal drifts (interior FD + window-averaged endpoint change)
    rel_dh = np.abs(dh_int) / (h_scale * rate_ref + eps)
    max_rel_drift = float(np.max(rel_dh))
    rms_rel_drift = float(np.sqrt(np.mean(rel_dh * rel_dh)))
    win = max(1, len(h) // 8)
    cum_delta = abs(float(np.mean(h[-win:]) - np.mean(h[:win])))
    cum_rel_change = cum_delta / (h_scale + eps)
    range_rel_change = float(np.max(h) - np.min(h)) / (h_scale + eps)

    # Temporal coherence separates systematic physics mismatch from zero-mean noise
    rms_dh = float(np.sqrt(np.mean(dh_int * dh_int))) + eps
    signed_coherence = abs(float(np.mean(dh_int))) / rms_dh

    if len(dh_int) >= 4:
        dh_c = dh_int - float(np.mean(dh_int))
        denom_ac = float(np.sum(dh_c[:-1] ** 2)) + eps
        autocorr_lag1 = float(np.clip(np.sum(dh_c[:-1] * dh_c[1:]) / denom_ac, -1.0, 1.0))
        # High-frequency roughness ratio (large for white noise, small for smooth 2-loop drift)
        d2_dh = np.diff(dh_int, n=2)
        roughness = float(np.sqrt(np.mean(d2_dh * d2_dh))) / (2.0 * rms_dh)
    else:
        autocorr_lag1 = 0.0
        roughness = 0.0

    deltas_h = np.diff(h)
    monotonicity = abs(float(np.sum(deltas_h))) / (float(np.sum(np.abs(deltas_h))) + eps)

    # Correlation & log-log power slope of |dh/dt| against flow speed ||F||
    abs_dh = np.abs(dh_int)
    if float(np.std(abs_dh)) > 1e-15 and float(np.std(fn_int)) > 1e-15:
        corr_df = abs(float(np.corrcoef(abs_dh, fn_int)[0, 1]))
        lx = np.log(fn_int + 1e-15)
        ly = np.log(abs_dh + 1e-15)
        lx_c = lx - float(np.mean(lx))
        slope = float(np.clip(np.sum(lx_c * (ly - float(np.mean(ly)))) / (np.sum(lx_c * lx_c) + 1e-12), -6.0, 6.0))
    else:
        corr_df = 0.0
        slope = 0.0

    # Zero-differentiation lag-1 autocorrelation of h(t) - mean(h):
    # ~0 for exact invariants under white noise vs ~+0.95..1.0 for smooth drift/oscillation.
    if len(h) >= 4:
        h_c = h - float(np.mean(h))
        h_var_sum = float(np.sum(h_c[:-1] ** 2))
        if h_var_sum > 1e-24 * (h_scale ** 2) * len(h):
            h_autocorr_lag1 = float(np.clip(np.sum(h_c[:-1] * h_c[1:]) / (h_var_sum + eps), -1.0, 1.0))
        else:
            h_autocorr_lag1 = 0.0
        sigma_h_noise = float(np.std(deltas_h)) / math.sqrt(2.0)
    else:
        h_autocorr_lag1 = 0.0
        sigma_h_noise = float(np.std(h))

    # Windowed secular-drift SNR using first-difference noise estimator (no FD noise blow-up):
    # O(1) for exact invariants vs >> 10 for smooth O(a^3) 2-loop drift.
    secular_drift_snr = cum_delta / (sigma_h_noise * math.sqrt(2.0 / win) + eps)

    def _sl10(val: float) -> float:
        return float(np.clip(math.log10(max(val, 1e-16)), -16.0, 6.0))

    feats = np.array(
        [
            _sl10(max_rel_drift),
            _sl10(rms_rel_drift),
            _sl10(cum_rel_change),
            _sl10(range_rel_change),
            _sl10(rms_orth),
            _sl10(max_orth),
            signed_coherence,
            autocorr_lag1,
            monotonicity,
            corr_df,
            slope / 6.0,
            h_autocorr_lag1,
            math.log10(max(1, complexity_nodes)),
            1.0 if is_laurent else 0.0,
            _sl10(secular_drift_snr) / 4.0,
            float(np.clip(roughness, 0.0, 4.0)),
        ],
        dtype=np.float64,
    )
    return feats, max_rel_drift

def _eval_invariant_item(
    label: str,
    is_exact: bool,
    cegar_tag: str,
    h_fn: Callable[[np.ndarray], np.ndarray],
    grad_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    dX: np.ndarray,
    t_grid: np.ndarray,
    *,
    complexity_nodes: int = 8,
    is_laurent: bool = False,
) -> CandidateInvariantTrainingItem:
    h_vals = h_fn(X)
    grads = grad_fn(X)                           # (T, D)
    dh_dt = np.sum(grads * dX, axis=-1)          # Exact chain-rule Lie derivative L_F(h)
    g_norms = np.linalg.norm(grads, axis=-1)
    f_norms = np.linalg.norm(dX, axis=-1)
    feats, max_rel = extract_invariant_pruner_features(
        h_vals, dh_dt, g_norms, f_norms, t_grid,
        complexity_nodes=complexity_nodes, is_laurent=is_laurent,
    )
    return CandidateInvariantTrainingItem(
        label=label,
        is_exact=is_exact,
        cegar_tag=cegar_tag,
        features=feats,
        max_rel_drift=max_rel,
    )


def _rational_snap_distance(val: float, max_den: int = 60) -> float:
    """Distance from `val` to nearest small-denominator rational (strong cue for exact physics)."""
    if not math.isfinite(val):
        raise ValueError("Cannot quantize a non-finite SINDy coefficient.")
    frac = Fraction(float(val)).limit_denominator(max_den)
    return abs(val - float(frac)) / max(1.0, abs(val))


def _term_library(X: np.ndarray, eff_deg: int) -> tuple[np.ndarray, list[int]]:
    T, D = X.shape
    # Build monomial library [1, x_i, x_i x_j, (x_i x_j x_k)]
    cols = [np.ones(T, dtype=np.float64)]
    degs = [0]
    for i in range(D):
        cols.append(X[:, i])
        degs.append(1)
    if eff_deg >= 2:
        for i in range(D):
            for j in range(i, D):
                cols.append(X[:, i] * X[:, j])
                degs.append(2)
    if eff_deg >= 3:
        for i in range(D):
            for j in range(i, D):
                for k in range(j, D):
                    cols.append(X[:, i] * X[:, j] * X[:, k])
                    degs.append(3)
    return np.column_stack(cols), degs


def _col_norm_ridge(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ridge coefficients and the original library column norms."""
    # Accumulate without squaring unscaled entries such as x**2 = 1e200.
    try:
        with np.errstate(over="raise"):
            norms: np.ndarray = np.hypot.reduce(A, axis=0)
    except FloatingPointError as exc:
        raise ValueError("Non-finite SINDy library column norm.") from exc
    scales = np.maximum(norms, 1e-12)
    A_n = A / scales[None, :]
    reg_diag = math.sqrt(1e-10) * np.eye(A.shape[1], dtype=np.float64)
    A_aug = np.vstack([A_n, reg_diag])
    B_aug = np.vstack([B, np.zeros((A.shape[1], B.shape[1]), dtype=np.float64)])
    Xi_n, _, _, _ = np.linalg.lstsq(A_aug, B_aug, rcond=None)
    coefficients = Xi_n / scales[:, None]
    if not np.isfinite(coefficients).all():
        raise ValueError("Non-finite SINDy ridge coefficients.")
    return np.asarray(coefficients, dtype=np.float64), norms


def build_sindy_term_items(
    X: np.ndarray,
    dX: np.ndarray,
    true_support_pairs: Sequence[tuple[int, int]],
    *,
    max_degree: int = 2,
    rng: np.random.Generator | None = None,
) -> tuple[SINDyTermTrainingItem, ...]:
    """
    Fit column-normalized degree-<=max_degree (up to 3) SINDy least-squares on (X, dX) across 2
    trajectory halves and extract 8-D term features for training SINDyTermPrunerHead.
    Column normalization before ridge ensures `1e-10 * I` never swamps small-coupling
    RG libraries (e.g. a_1^4 ~ 5e-10).
    """
    T, D = X.shape
    eff_deg = max_degree if D <= 3 else min(max_degree, 2)
    if D > 7 or T < 16:
        return ()

    X = np.asarray(X, dtype=np.float64)
    dX = np.asarray(dX, dtype=np.float64)
    if dX.shape != X.shape:
        raise ValueError("SINDy states and derivatives must have matching shapes.")
    if not (np.isfinite(X).all() and np.isfinite(dX).all()):
        raise ValueError("SINDy term features require finite states and derivatives.")
    try:
        with np.errstate(over="raise", invalid="raise"):
            Theta, degs = _term_library(X, eff_deg)
    except FloatingPointError as exc:
        raise ValueError("Non-finite SINDy monomial library.") from exc

    # Ridge is linear in each target. Use the same units for both halves,
    # scaling additive floors too. Only coefficient features need physical units.
    output_scales = np.maximum(1.0, np.max(np.abs(dX), axis=0))
    targets = dX / output_scales
    # Column-normalized ridge-stabilized full & split-half least squares
    Xi_full, norms = _col_norm_ridge(Theta, targets)
    half = T // 2
    Xi_h1, _ = _col_norm_ridge(Theta[:half], targets[:half])
    Xi_h2, _ = _col_norm_ridge(Theta[half:], targets[half:])

    col_norms = norms + 1e-12
    true_set = set(true_support_pairs)
    items: list[SINDyTermTrainingItem] = []

    for out_d in range(D):
        scale = float(output_scales[out_d])
        y = targets[:, out_d]
        y_norm = float(np.linalg.norm(y)) + 1e-12 / scale
        pred_all = Theta @ Xi_full[:, out_d]
        base_res = float(np.linalg.norm(y - pred_all)) / y_norm
        contrib = np.abs(Xi_full[:, out_d]) * col_norms / y_norm
        max_c = float(np.max(contrib)) + 1e-12

        for lib_k in range(Theta.shape[1]):
            scaled_c = float(Xi_full[lib_k, out_d])
            c_val = scaled_c * scale
            rel_contrib = float(contrib[lib_k])
            rel_to_dom = rel_contrib / max_c

            # Drop-one residual jump when removing term lib_k
            pred_drop = pred_all - scaled_c * Theta[:, lib_k]
            drop_res = float(np.linalg.norm(y - pred_drop)) / y_norm
            delta_res = max(0.0, drop_res - base_res)

            # Split-half coefficient stability (CV)
            c1, c2 = float(Xi_h1[lib_k, out_d]), float(Xi_h2[lib_k, out_d])
            split_cv = abs(c1 - c2) / (abs(c1) + abs(c2) + 1e-10 / scale)
            rat_dist = _rational_snap_distance(c_val)

            feat = np.array(
                [
                    float(np.clip(math.log10(max(abs(c_val), 1e-14)), -14.0, 4.0)) / 6.0,
                    float(np.clip(math.log10(max(rel_contrib, 1e-14)), -14.0, 2.0)) / 6.0,
                    float(np.clip(math.log10(max(rel_to_dom, 1e-14)), -14.0, 0.0)) / 6.0,
                    float(np.clip(math.log10(max(delta_res, 1e-14)), -14.0, 2.0)) / 6.0,
                    float(np.clip(split_cv, 0.0, 2.0)),
                    float(np.clip(math.log10(max(rat_dist, 1e-12)), -12.0, 0.0)) / 6.0,
                    degs[lib_k] / 2.0,
                    float(np.clip(math.log10(max(base_res, 1e-14)), -14.0, 2.0)) / 6.0,
                ],
                dtype=np.float64,
            )
            if not np.isfinite(feat).all():
                raise ValueError(f"Non-finite SINDy features for output {out_d}, term {lib_k}.")
            items.append(SINDyTermTrainingItem(is_true_term=((out_d, lib_k) in true_set), features=feat))

    # Balance true and spurious terms if a generator rng is supplied
    if rng is not None:
        trues = [it for it in items if it.is_true_term]
        falses = [it for it in items if not it.is_true_term]
        if len(falses) > max(4, 2 * len(trues)):
            pick = rng.choice(len(falses), size=max(4, 2 * len(trues)), replace=False)
            falses = [falses[int(i)] for i in pick]
        return tuple(trues + falses)
    return tuple(items)
