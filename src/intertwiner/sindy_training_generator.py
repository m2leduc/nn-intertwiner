from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_nn

from intertwiner.blackboard_controller import CounterexampleRow
from intertwiner.off_blackboard_store import LocalArtifactStore
from intertwiner.rg_beta_generator import JetSpaceSample
from intertwiner.rg_gauge_yukawa import CoupledRGState, compute_coupled_betas
from intertwiner.training_generators_base import (
    BaseTrainingGenerator,
    CheckpointManifest,
    ContentAddressedCheckpointStore,
    ReplaySample,
)

SystemFamily = Literal[
    "duffing_2d",
    "lotka_volterra_2d",
    "euler_rigid_3d",
    "rossler_3d",
    "lorenz_3d",
    "sm_rg_1loop_3d",
    "sm_rg_2loop_3d",
    "osc_incomm_4d",
    "henon_heiles_4d",
    "iso_anharm_6d",
    "osc_incomm_6d",
    "coupled_sm_rg_1loop_7d",
    "coupled_sm_rg_2loop_7d",
]

# Genuinely held-out unseen dynamical families (never included in default training families)
HELD_OUT_FAMILIES: tuple[SystemFamily, ...] = (
    "lotka_volterra_2d",
    "lorenz_3d",
    "osc_incomm_6d",
)

MAX_AMBIENT_DIM = 8
INVARIANT_FEATURE_DIM = 16
TERM_FEATURE_DIM = 8

# =============================================================================
# 1. Exact Dynamical-System Integrators (Symplectic Verlet, RK4 & Canonical SM RG)
# =============================================================================

# Exact SM Machacek-Vaughn gauge coefficients (U1_Y_GUT, SU2_L, SU3_C)
_SM_B1 = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0], dtype=np.float64)
_SM_B2 = np.array(
    [
        [199.0 / 50.0, 27.0 / 10.0, 44.0 / 5.0],
        [9.0 / 10.0, 35.0 / 6.0, 12.0],
        [11.0 / 10.0, 9.0 / 2.0, -26.0],
    ],
    dtype=np.float64,
)

_LOOP_NORM = 16.0 * (math.pi ** 2)
_SQRT_LOOP_NORM = 4.0 * math.pi


def _rk4_integrate(
    rhs: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    t_span: tuple[float, float],
    n_points: int,
    *,
    substeps: int = 8,
    max_norm: float = 1e6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FP64 RK4 integrator returning (t_grid, X (T, D), dX_dt (T, D))."""
    t_grid = np.linspace(t_span[0], t_span[1], n_points, dtype=np.float64)
    D = len(x0)
    X = np.empty((n_points, D), dtype=np.float64)
    dX = np.empty((n_points, D), dtype=np.float64)
    y = x0.astype(np.float64).copy()
    X[0] = y
    dX[0] = rhs(y)

    for idx in range(n_points - 1):
        h = float(t_grid[idx + 1] - t_grid[idx]) / substeps
        for _ in range(substeps):
            k1 = rhs(y)
            k2 = rhs(y + 0.5 * h * k1)
            k3 = rhs(y + 0.5 * h * k2)
            k4 = rhs(y + h * k3)
            y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not np.all(np.isfinite(y)) or float(np.linalg.norm(y)) > max_norm:
                raise RuntimeError("Trajectory diverged during RK4 integration.")
        X[idx + 1] = y
        dX[idx + 1] = rhs(y)
    return t_grid, X, dX


def _verlet_integrate(
    grad_v: Callable[[np.ndarray], np.ndarray],
    q0: np.ndarray,
    p0: np.ndarray,
    t_span: tuple[float, float],
    n_points: int,
    *,
    substeps: int = 12,
    max_norm: float = 1e6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Symplectic Velocity-Verlet (Stormer-Verlet) integrator for separable
    Hamiltonians H(q, p) = 1/2 ||p||^2 + V(q). Eliminates secular energy drift.
    Returns (t_grid, X = [q, p] (T, 2d), dX_dt = [p, -grad V(q)] (T, 2d)).
    """
    t_grid = np.linspace(t_span[0], t_span[1], n_points, dtype=np.float64)
    q = np.asarray(q0, dtype=np.float64).copy()
    p = np.asarray(p0, dtype=np.float64).copy()
    d = len(q)
    X = np.empty((n_points, 2 * d), dtype=np.float64)
    dX = np.empty((n_points, 2 * d), dtype=np.float64)

    a = -grad_v(q)
    X[0, :d] = q
    X[0, d:] = p
    dX[0, :d] = p
    dX[0, d:] = a

    for idx in range(n_points - 1):
        h = float(t_grid[idx + 1] - t_grid[idx]) / substeps
        for _ in range(substeps):
            p = p + 0.5 * h * a
            q = q + h * p
            a = -grad_v(q)
            p = p + 0.5 * h * a
            if not (np.all(np.isfinite(q)) and np.all(np.isfinite(p))):
                raise RuntimeError("Non-finite state during symplectic Verlet integration.")
            if float(np.linalg.norm(q)) + float(np.linalg.norm(p)) > max_norm:
                raise RuntimeError("Trajectory diverged during symplectic Verlet integration.")
        X[idx + 1, :d] = q
        X[idx + 1, d:] = p
        dX[idx + 1, :d] = p
        dX[idx + 1, d:] = a
    return t_grid, X, dX


def _coupled_sm_7d_rhs(x: np.ndarray, *, loop_order: Literal[1, 2]) -> np.ndarray:
    """
    Exact 7D coupled SM gauge-Yukawa-quartic beta functions in loop couplings
    x = [a_1, a_2, a_3, a_lam, a_t, a_b, a_tau], delegated directly to the
    canonical `rg_gauge_yukawa.compute_coupled_betas` single source of truth.
    """
    a1, a2, a3, alam, at, ab, atau = (float(v) for v in x)
    g1 = _SQRT_LOOP_NORM * math.sqrt(max(a1, 1e-18))
    g2 = _SQRT_LOOP_NORM * math.sqrt(max(a2, 1e-18))
    g3 = _SQRT_LOOP_NORM * math.sqrt(max(a3, 1e-18))
    lam = _LOOP_NORM * alam
    yt = _SQRT_LOOP_NORM * math.sqrt(max(at, 1e-18))
    yb = _SQRT_LOOP_NORM * math.sqrt(max(ab, 1e-18))
    ytau = _SQRT_LOOP_NORM * math.sqrt(max(atau, 1e-18))

    Yu = np.zeros((3, 3), dtype=np.complex128)
    Yd = np.zeros((3, 3), dtype=np.complex128)
    Ye = np.zeros((3, 3), dtype=np.complex128)
    Yu[2, 2] = yt
    Yd[2, 2] = yb
    Ye[2, 2] = ytau

    state = CoupledRGState(
        scale_log_mu=0.0,
        g1=g1,
        g2=g2,
        g3=g3,
        lam=lam,
        Y_u=Yu,
        Y_d=Yd,
        Y_e=Ye,
        Y_nu=np.zeros((3, 0), dtype=np.complex128),
        M_R=np.zeros((0, 0), dtype=np.complex128),
        W_nu=np.zeros((3, 3), dtype=np.complex128),
    )
    dg1, dg2, dg3, dlam, dYu, dYd, dYe, _, _, _ = compute_coupled_betas(
        state, loop_order=loop_order
    )
    return np.array(
        [
            2.0 * g1 * dg1 / _LOOP_NORM,
            2.0 * g2 * dg2 / _LOOP_NORM,
            2.0 * g3 * dg3 / _LOOP_NORM,
            dlam / _LOOP_NORM,
            2.0 * yt * float(np.real(dYu[2, 2])) / _LOOP_NORM,
            2.0 * yb * float(np.real(dYd[2, 2])) / _LOOP_NORM,
            2.0 * ytau * float(np.real(dYe[2, 2])) / _LOOP_NORM,
        ],
        dtype=np.float64,
    )

# =============================================================================
# 2. Coordinate-Free Invariant & SINDy Term Feature Extractors
# =============================================================================

@dataclass(frozen=True)
class CandidateInvariantTrainingItem:
    label: str
    is_exact: bool                   # True iff exact algebraic invariant (passes Lean 4)
    cegar_tag: str                   # e.g. 'exact_laurent', 'cegar_1loop_on_2loop', 'cegar_harmonic_approx'
    features: np.ndarray             # (INVARIANT_FEATURE_DIM,) float64
    max_rel_drift: float

@dataclass(frozen=True)
class SINDyTermTrainingItem:
    is_true_term: bool
    features: np.ndarray             # (TERM_FEATURE_DIM,) float64

@dataclass(frozen=True)
class SINDyTrajectorySample:
    system_family: str
    ambient_dim: int
    true_intrinsic_dim: int
    symbol_names: tuple[str, ...]
    t_grid: np.ndarray               # (T,)
    X_clean: np.ndarray              # (T, D)
    dX_clean: np.ndarray             # (T, D)
    X_noisy: np.ndarray              # (T, D)
    dX_noisy: np.ndarray             # (T, D)
    noise_level: float
    invariant_items: tuple[CandidateInvariantTrainingItem, ...]
    term_items: tuple[SINDyTermTrainingItem, ...]

    def to_jet_samples(self, *, noisy: bool = False) -> list[JetSpaceSample]:
        X_use = self.X_noisy if noisy else self.X_clean
        dX_use = self.dX_noisy if noisy else self.dX_clean
        return [
            JetSpaceSample(
                scale_log_mu=float(self.t_grid[k]),
                jet_order=1,
                jets={
                    sym: [float(X_use[k, j]), float(dX_use[k, j])]
                    for j, sym in enumerate(self.symbol_names)
                },
            )
            for k in range(len(self.t_grid))
        ]

def _estimate_fd_derivatives(t_grid: np.ndarray, X: np.ndarray) -> np.ndarray:
    """
    Fourth-order central finite differences on uniform grids (falling back to
    2nd-order `np.gradient` on non-uniform or very short grids), faithfully
    capturing O(sigma / dt) noise amplification without O(dt^2) truncation bias.
    """
    T = len(t_grid)
    if T < 5:
        if T >= 3:
            return np.gradient(X, t_grid, axis=0, edge_order=2)
        return np.gradient(X, t_grid, axis=0, edge_order=1)
    dts = np.diff(t_grid)
    h = float(np.mean(dts))
    if abs(h) < 1e-15 or float(np.max(np.abs(dts - h))) > 1e-6 * abs(h):
        return np.gradient(X, t_grid, axis=0, edge_order=2)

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
    from fractions import Fraction

    frac = Fraction(float(val)).limit_denominator(max_den)
    return abs(float(val) - float(frac)) / max(1.0, abs(float(val)))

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
    Theta = np.column_stack(cols)
    n_lib = Theta.shape[1]

    def _col_norm_ridge(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        scales = np.maximum(np.linalg.norm(A, axis=0), 1e-12)
        A_n = A / scales[None, :]
        reg = 1e-10 * np.eye(A.shape[1], dtype=np.float64)
        Xi_n = np.linalg.solve(A_n.T @ A_n + reg, A_n.T @ B)
        return Xi_n / scales[:, None]

    # Column-normalized ridge-stabilized full & split-half least squares
    Xi_full = _col_norm_ridge(Theta, dX)
    half = T // 2
    Xi_h1 = _col_norm_ridge(Theta[:half], dX[:half])
    Xi_h2 = _col_norm_ridge(Theta[half:], dX[half:])

    col_norms = np.linalg.norm(Theta, axis=0) + 1e-12
    true_set = set(true_support_pairs)
    items: list[SINDyTermTrainingItem] = []

    for out_d in range(D):
        y = dX[:, out_d]
        y_norm = float(np.linalg.norm(y)) + 1e-12
        pred_all = Theta @ Xi_full[:, out_d]
        base_res = float(np.linalg.norm(y - pred_all)) / y_norm
        contrib = np.abs(Xi_full[:, out_d]) * col_norms / y_norm
        max_c = float(np.max(contrib)) + 1e-12

        for lib_k in range(n_lib):
            c_val = float(Xi_full[lib_k, out_d])
            rel_contrib = float(contrib[lib_k])
            rel_to_dom = rel_contrib / max_c

            # Drop-one residual jump when removing term lib_k
            pred_drop = pred_all - c_val * Theta[:, lib_k]
            drop_res = float(np.linalg.norm(y - pred_drop)) / y_norm
            delta_res = max(0.0, drop_res - base_res)

            # Split-half coefficient stability (CV)
            c1, c2 = float(Xi_h1[lib_k, out_d]), float(Xi_h2[lib_k, out_d])
            split_cv = abs(c1 - c2) / (abs(c1) + abs(c2) + 1e-10)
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

# =============================================================================
# 3. SINDyTrajectoryGenerator (Multi-Noise Physics + CEGAR Hard Negatives)
# =============================================================================

class SINDyTrajectoryGenerator(BaseTrainingGenerator[SINDyTrajectorySample]):
    """
    Generates multi-noise dynamical jet ensembles with exact ground-truth
    intrinsic dimension, exact invariants, and CEGAR hard negatives (including
    1-loop RG invariants evaluated on 2-loop gauge & coupled gauge-Yukawa flows).
    """

    def __init__(
        self,
        *,
        families: Sequence[SystemFamily] = (
            "duffing_2d",
            "euler_rigid_3d",
            "rossler_3d",
            "sm_rg_1loop_3d",
            "sm_rg_2loop_3d",
            "osc_incomm_4d",
            "henon_heiles_4d",
            "iso_anharm_6d",
            "coupled_sm_rg_1loop_7d",
            "coupled_sm_rg_2loop_7d",
        ),
        n_points: int = 96,
        noise_log_range: tuple[float, float] = (-4.5, -1.8),
        seed: int = 42,
        device: torch.device | None = None,
    ) -> None:
        super().__init__(
            model_family="jet_sindy_poincare",
            producer_modules=("jet_sindy", "rg_generator"),
            seed=seed,
        )
        self.families = tuple(families)
        self.n_points = n_points
        self.noise_log_range = noise_log_range
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _henon_heiles_ftle(
        q0: np.ndarray,
        p0: np.ndarray,
        t_burn: float = 40.0,
        t_meas: float = 60.0,
        dt: float = 0.05,
    ) -> float:
        """Fast post-transient finite-time maximal Lyapunov exponent via symplectic tangent propagation."""
        q = q0.copy()
        p = p0.copy()
        dq = np.array([1.0, 0.0], dtype=np.float64)
        dp = np.array([0.0, 0.0], dtype=np.float64)
        norm0 = math.sqrt(float(np.dot(dq, dq) + np.dot(dp, dp)))
        dq /= norm0
        dp /= norm0
        log_sum = 0.0
        n_burn = max(0, int(t_burn / dt))
        n_meas = max(1, int(t_meas / dt))
        renorm_every = 20

        def _grad_v(qv: np.ndarray) -> np.ndarray:
            return np.array([qv[0] + 2.0 * qv[0] * qv[1], qv[1] + qv[0] ** 2 - qv[1] ** 2], dtype=np.float64)

        def _hess_v_dot(qv: np.ndarray, dqv: np.ndarray) -> np.ndarray:
            h00 = 1.0 + 2.0 * qv[1]
            h01 = 2.0 * qv[0]
            h11 = 1.0 - 2.0 * qv[1]
            return np.array([h00 * dqv[0] + h01 * dqv[1], h01 * dqv[0] + h11 * dqv[1]], dtype=np.float64)

        a = -_grad_v(q)
        da = -_hess_v_dot(q, dq)
        for s in range(1, n_burn + n_meas + 1):
            p = p + 0.5 * dt * a
            dp = dp + 0.5 * dt * da
            q = q + dt * p
            dq = dq + dt * dp
            a = -_grad_v(q)
            da = -_hess_v_dot(q, dq)
            p = p + 0.5 * dt * a
            dp = dp + 0.5 * dt * da
            if s % renorm_every == 0:
                nrm = math.sqrt(float(np.dot(dq, dq) + np.dot(dp, dp)))
                if not math.isfinite(nrm) or nrm <= 1e-30:
                    return 0.0
                if s > n_burn:
                    log_sum += math.log(nrm)
                dq /= nrm
                dp /= nrm
        return log_sum / (n_meas * dt)

    def generate_family_sample(
        self,
        family: SystemFamily,
        *,
        noise_level: float | None = None,
    ) -> SINDyTrajectorySample:
        rng = self.rng
        n_pts = self.n_points
        if noise_level is None:
            nl = 10.0 ** float(rng.uniform(*self.noise_log_range))
        else:
            nl = float(noise_level)

        inv_items: list[CandidateInvariantTrainingItem] = []
        term_items: tuple[SINDyTermTrainingItem, ...] = ()
        syms: tuple[str, ...]

        if family == "duffing_2d":
            eps_d = float(rng.uniform(0.15, 0.8))
            q0 = np.array([float(rng.uniform(0.6, 1.4))], dtype=np.float64)
            p0 = np.array([float(rng.uniform(-0.8, 0.8))], dtype=np.float64)
            t, X, dX = _verlet_integrate(
                lambda q: np.array([q[0] + eps_d * (q[0] ** 3)], dtype=np.float64),
                q0,
                p0,
                (0.0, 14.0),
                n_pts,
            )
            syms = ("q", "p")
            d_int = 1
            X_n, dX_n = self._add_noise(t, X, dX, nl)
            # Exact Duffing Hamiltonian (balanced complexity_nodes so it cannot leak exactness)
            inv_items.append(_eval_invariant_item(
                "H_duffing", True, "exact_hamiltonian",
                lambda A: 0.5 * A[:, 1] ** 2 + 0.5 * A[:, 0] ** 2 + 0.25 * eps_d * A[:, 0] ** 4,
                lambda A: np.column_stack([A[:, 0] + eps_d * A[:, 0] ** 3, A[:, 1]]),
                X_n, dX_n, t, complexity_nodes=10,
            ))
            # CEGAR hard negative: harmonic truncation H_harm (missing quartic term)
            inv_items.append(_eval_invariant_item(
                "H_harm_approx", False, "cegar_harmonic_approx",
                lambda A: 0.5 * A[:, 1] ** 2 + 0.5 * A[:, 0] ** 2,
                lambda A: np.column_stack([A[:, 0], A[:, 1]]),
                X_n, dX_n, t, complexity_nodes=10,
            ))

        elif family == "lotka_volterra_2d":
            # Held-out unseen 2D conservative system with degree-1 & degree-2 terms
            alpha_lv, beta_lv, delta_lv, gamma_lv = 1.1, 0.4, 0.2, 0.8
            x0 = np.array([float(rng.uniform(1.2, 3.0)), float(rng.uniform(1.2, 3.0))], dtype=np.float64)
            t, X, dX = _rk4_integrate(
                lambda x: np.array(
                    [alpha_lv * x[0] - beta_lv * x[0] * x[1], delta_lv * x[0] * x[1] - gamma_lv * x[1]],
                    dtype=np.float64,
                ),
                x0,
                (0.0, 20.0),
                n_pts,
            )
            syms = ("u", "v")
            d_int = 1
            X_n, dX_n = self._add_noise(t, X, dX, nl, relative=True)
            inv_items.append(_eval_invariant_item(
                "H_lotka_volterra", True, "exact_first_integral",
                lambda A: delta_lv * A[:, 0] - gamma_lv * np.log(np.maximum(A[:, 0], 1e-12))
                          + beta_lv * A[:, 1] - alpha_lv * np.log(np.maximum(A[:, 1], 1e-12)),
                lambda A: np.column_stack([
                    delta_lv - gamma_lv / np.maximum(A[:, 0], 1e-12),
                    beta_lv - alpha_lv / np.maximum(A[:, 1], 1e-12),
                ]),
                X_n, dX_n, t, complexity_nodes=10,
            ))
            inv_items.append(_eval_invariant_item(
                "H_lv_quadratic_neg", False, "cegar_approx_integral",
                lambda A: 0.5 * (A[:, 0] ** 2 + A[:, 1] ** 2),
                lambda A: A,
                X_n, dX_n, t, complexity_nodes=10,
            ))
            # Lib for D=2: 0:1, 1:u, 2:v, 3:u^2, 4:uv, 5:v^2 -> u'=a*u-b*uv, v'=d*uv-g*v
            term_items = build_sindy_term_items(X_n, dX_n, [(0, 1), (0, 4), (1, 2), (1, 4)], rng=rng)

        elif family == "euler_rigid_3d":
            I1, I2, I3 = 1.0, 2.0, 3.5
            invI = np.array([1.0 / I1, 1.0 / I2, 1.0 / I3], dtype=np.float64)
            x0 = rng.uniform(0.4, 1.3, size=3) * rng.choice([-1.0, 1.0], size=3)
            t, X, dX = _rk4_integrate(lambda x: np.cross(x, invI * x), x0, (0.0, 18.0), n_pts)
            syms = ("L1", "L2", "L3")
            d_int = 1
            X_n, dX_n = self._add_noise(t, X, dX, nl)
            # Exact Casimir & energy
            inv_items.append(_eval_invariant_item(
                "C_casimir", True, "exact_casimir",
                lambda A: np.sum(A * A, axis=-1),
                lambda A: 2.0 * A,
                X_n, dX_n, t, complexity_nodes=10,
            ))
            inv_items.append(_eval_invariant_item(
                "H_euler", True, "exact_hamiltonian",
                lambda A: 0.5 * np.sum(invI * A * A, axis=-1),
                lambda A: invI * A,
                X_n, dX_n, t, complexity_nodes=10,
            ))
            # CEGAR negative: misweighted inertia quadratic (non-conserved)
            bad_w = np.array([1.0 / I1, 1.15 / I2, 0.90 / I3], dtype=np.float64)
            inv_items.append(_eval_invariant_item(
                "H_perturbed_inertia", False, "cegar_perturbed_metric",
                lambda A: 0.5 * np.sum(bad_w * A * A, axis=-1),
                lambda A: bad_w * A,
                X_n, dX_n, t, complexity_nodes=10,
            ))
            # True SINDy degree-2 terms: L1'=c*L2*L3 (lib idx 8), L2'=c*L1*L3 (idx 6), L3'=c*L1*L2 (idx 5)
            # Lib for D=3: 0:1, 1:L1, 2:L2, 3:L3, 4:L1^2, 5:L1L2, 6:L1L3, 7:L2^2, 8:L2L3, 9:L3^2
            term_items = build_sindy_term_items(X_n, dX_n, [(0, 8), (1, 6), (2, 5)], rng=rng)

        elif family == "rossler_3d":
            # Chaotic 3D Rossler attractor (d_int = 2 at D = 3, breaking D->d_int shortcut!)
            # Contains true degree-0 (b), degree-1 (-y, -z, x, a*y, -c*z), AND degree-2 (x*z) terms!
            a_r, b_r, c_r = 0.2, 0.2, 5.7
            x0 = np.array(
                [float(rng.uniform(-2.0, 2.0)), float(rng.uniform(-2.0, 2.0)), float(rng.uniform(0.1, 1.0))],
                dtype=np.float64,
            )
            def _rossler_rhs(x: np.ndarray) -> np.ndarray:
                return np.array([-x[1] - x[2], x[0] + a_r * x[1], b_r + x[2] * (x[0] - c_r)], dtype=np.float64)

            # Burn-in onto attractor before sampling
            _, X_burn, _ = _rk4_integrate(_rossler_rhs, x0, (0.0, 40.0), 64, substeps=8)
            t, X, dX = _rk4_integrate(_rossler_rhs, X_burn[-1], (0.0, 26.0), n_pts, substeps=12)
            syms = ("x", "y", "z")
            d_int = 2
            X_n, dX_n = self._add_noise(t, X, dX, nl)
            # Dissipative attractor: quadratic energy is NOT conserved
            inv_items.append(_eval_invariant_item(
                "E_rossler_nonconserved", False, "cegar_dissipative",
                lambda A: 0.5 * np.sum(A * A, axis=-1),
                lambda A: A,
                X_n, dX_n, t, complexity_nodes=10,
            ))
            # Lib for D=3: 0:1, 1:x, 2:y, 3:z, 4:x^2, 5:xy, 6:xz, 7:y^2, 8:yz, 9:z^2
            # x' = -y - z -> (0,2), (0,3); y' = x + a*y -> (1,1), (1,2); z' = b - c*z + xz -> (2,0), (2,3), (2,6)
            term_items = build_sindy_term_items(
                X_n, dX_n, [(0, 2), (0, 3), (1, 1), (1, 2), (2, 0), (2, 3), (2, 6)], rng=rng
            )

        elif family == "lorenz_3d":
            # Held-out unseen 3D Lorenz attractor (d_int = 2 at D = 3, degree-1 & degree-2 terms)
            sigma_l, rho_l, beta_l = 10.0, 28.0, 8.0 / 3.0
            x0 = np.array(
                [float(rng.uniform(-5.0, 5.0)), float(rng.uniform(-5.0, 5.0)), float(rng.uniform(15.0, 30.0))],
                dtype=np.float64,
            )
            def _lorenz_rhs(x: np.ndarray) -> np.ndarray:
                return np.array(
                    [sigma_l * (x[1] - x[0]), x[0] * (rho_l - x[2]) - x[1], x[0] * x[1] - beta_l * x[2]],
                    dtype=np.float64,
                )

            _, X_burn, _ = _rk4_integrate(_lorenz_rhs, x0, (0.0, 10.0), 64, substeps=12)
            t, X, dX = _rk4_integrate(_lorenz_rhs, X_burn[-1], (0.0, 25.0), n_pts, substeps=16)
            syms = ("x", "y", "z")
            d_int = 2
            X_n, dX_n = self._add_noise(t, X, dX, nl)
            inv_items.append(_eval_invariant_item(
                "E_lorenz_nonconserved", False, "cegar_dissipative",
                lambda A: 0.5 * np.sum(A * A, axis=-1),
                lambda A: A,
                X_n, dX_n, t, complexity_nodes=10,
            ))
            # Lib for D=3: x'=s(y-x)->(0,1),(0,2); y'=rho*x-y-xz->(1,1),(1,2),(1,6); z'=xy-b*z->(2,3),(2,5)
            term_items = build_sindy_term_items(
                X_n, dX_n, [(0, 1), (0, 2), (1, 1), (1, 2), (1, 6), (2, 3), (2, 5)], rng=rng
            )

        elif family in ("sm_rg_1loop_3d", "sm_rg_2loop_3d"):
            is_2l = (family == "sm_rg_2loop_3d")
            x0 = np.array([
                rng.uniform(0.0012, 0.0022),
                rng.uniform(0.0020, 0.0036),
                rng.uniform(0.0030, 0.0075),
            ], dtype=np.float64)
            def _rhs_rg(x: np.ndarray) -> np.ndarray:
                if not is_2l:
                    return 2.0 * _SM_B1 * (x * x)
                return 2.0 * (x * x) * (_SM_B1 + _SM_B2 @ x)

            # Integrate across 10 decades in mu (t = ln(mu))
            t, X, dX = _rk4_integrate(_rhs_rg, x0, (math.log(1e3), math.log(1e15)), n_pts)
            syms = ("a_1", "a_2", "a_3")
            d_int = 1
            X_n, dX_n = self._add_noise(t, X, dX, nl, relative=True)

            # 1-loop Laurent invariants: EXACT on 1-loop flow, CEGAR HARD NEGATIVES on 2-loop flow!
            r32 = _SM_B1[2] / _SM_B1[1]  # 42 / 19
            r31 = _SM_B1[2] / _SM_B1[0]  # -70 / 41
            tag = "cegar_1loop_on_2loop" if is_2l else "exact_laurent_1loop"
            inv_items.append(_eval_invariant_item(
                "rg_inv_32", (not is_2l), tag,
                lambda A: (1.0 / A[:, 2]) - r32 * (1.0 / A[:, 1]),
                lambda A: np.column_stack([np.zeros(len(A)), r32 / (A[:, 1] ** 2), -1.0 / (A[:, 2] ** 2)]),
                X_n, dX_n, t, complexity_nodes=7, is_laurent=True,
            ))
            inv_items.append(_eval_invariant_item(
                "rg_inv_31", (not is_2l), tag,
                lambda A: (1.0 / A[:, 2]) - r31 * (1.0 / A[:, 0]),
                lambda A: np.column_stack([r31 / (A[:, 0] ** 2), np.zeros(len(A)), -1.0 / (A[:, 2] ** 2)]),
                X_n, dX_n, t, complexity_nodes=7, is_laurent=True,
            ))
            if not is_2l:
                # Spurious linear combination negative on 1-loop
                inv_items.append(_eval_invariant_item(
                    "rg_spurious_sum", False, "cegar_spurious_rg",
                    lambda A: (1.0 / A[:, 2]) + (1.0 / A[:, 1]),
                    lambda A: np.column_stack([np.zeros(len(A)), -1.0 / (A[:, 1] ** 2), -1.0 / (A[:, 2] ** 2)]),
                    X_n, dX_n, t, complexity_nodes=7, is_laurent=True,
                ))
                # Lib for D=3: a1^2=4, a2^2=7, a3^2=9
                term_items = build_sindy_term_items(X_n, dX_n, [(0, 4), (1, 7), (2, 9)], rng=rng)
            else:
                # Degree-3 2-loop SM gauge terms for D=3 (12 nonzero monomials: a_i^2 and a_i^2 a_j)
                term_items = build_sindy_term_items(
                    X_n,
                    dX_n,
                    [(0, 4), (0, 10), (0, 11), (0, 12), (1, 7), (1, 13), (1, 16), (1, 17), (2, 9), (2, 15), (2, 18), (2, 19)],
                    max_degree=3,
                    rng=rng,
                )

        elif family == "osc_incomm_4d":
            w1, w2 = 1.0, math.sqrt(2.0)
            q0 = rng.uniform(0.5, 1.3, size=2) * rng.choice([-1.0, 1.0], size=2)
            p0 = rng.uniform(0.5, 1.3, size=2) * rng.choice([-1.0, 1.0], size=2)
            t, X, dX = _verlet_integrate(
                lambda q: np.array([(w1 ** 2) * q[0], (w2 ** 2) * q[1]], dtype=np.float64),
                q0,
                p0,
                (0.0, 35.0),
                n_pts,
            )
            syms = ("q1", "q2", "p1", "p2")
            d_int = 2
            X_n, dX_n = self._add_noise(t, X, dX, nl)
            inv_items.append(_eval_invariant_item(
                "H1_osc", True, "exact_hamiltonian",
                lambda A: 0.5 * (A[:, 2] ** 2 + (w1 ** 2) * A[:, 0] ** 2),
                lambda A: np.column_stack([(w1 ** 2) * A[:, 0], np.zeros(len(A)), A[:, 2], np.zeros(len(A))]),
                X_n, dX_n, t, complexity_nodes=8,
            ))
            inv_items.append(_eval_invariant_item(
                "H2_osc", True, "exact_hamiltonian",
                lambda A: 0.5 * (A[:, 3] ** 2 + (w2 ** 2) * A[:, 1] ** 2),
                lambda A: np.column_stack([np.zeros(len(A)), (w2 ** 2) * A[:, 1], np.zeros(len(A)), A[:, 3]]),
                X_n, dX_n, t, complexity_nodes=8,
            ))
            # Negative: cross-axis angular momentum is NOT conserved when w1 != w2
            inv_items.append(_eval_invariant_item(
                "J_broken_aniso", False, "cegar_broken_symmetry",
                lambda A: A[:, 0] * A[:, 3] - A[:, 1] * A[:, 2],
                lambda A: np.column_stack([A[:, 3], -A[:, 2], -A[:, 1], A[:, 0]]),
                X_n, dX_n, t, complexity_nodes=8,
            ))
            # Pure degree-1 SINDy support for D=4 (lib: 0:1, 1:q1, 2:q2, 3:p1, 4:p2, ...)
            term_items = build_sindy_term_items(X_n, dX_n, [(0, 3), (1, 4), (2, 1), (3, 2)], rng=rng)

        elif family == "henon_heiles_4d":
            # Verified chaotic regime near escape energy E in [0.145, 0.162] < 1/6:
            # confirm positive finite-time Lyapunov exponent (rejecting regular 2D KAM tori)
            # and integrate with symplectic Verlet over T=120 so the 3D energy shell is sampled.
            def _hh_grad_v(q: np.ndarray) -> np.ndarray:
                return np.array([q[0] + 2.0 * q[0] * q[1], q[1] + q[0] ** 2 - q[1] ** 2], dtype=np.float64)

            best_ic: tuple[np.ndarray, np.ndarray] | None = None
            best_ftle = -1.0
            for _attempt in range(16):
                q1 = float(rng.uniform(-0.25, 0.25))
                q2 = float(rng.uniform(-0.25, 0.35))
                V = 0.5 * (q1 * q1 + q2 * q2) + q1 * q1 * q2 - (q2 ** 3) / 3.0
                if V >= 0.140:
                    continue
                E_tgt = float(rng.uniform(max(V + 0.02, 0.148), 0.163))
                p_mag = math.sqrt(max(2.0 * (E_tgt - V), 1e-4))
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                q_cand = np.array([q1, q2], dtype=np.float64)
                p_cand = np.array([p_mag * math.cos(ang), p_mag * math.sin(ang)], dtype=np.float64)
                ftle = self._henon_heiles_ftle(q_cand, p_cand, t_burn=40.0, t_meas=60.0, dt=0.05)
                if ftle > best_ftle:
                    best_ftle = ftle
                    best_ic = (q_cand, p_cand)
                if ftle >= 0.045:
                    break
            assert best_ic is not None
            q0_hh, p0_hh = best_ic
            # Dense sampling on (0, 80) resolves the 3D chaotic energy shell for local kNN PCA
            n_pts_hh = max(192, n_pts)
            t, X, dX = _verlet_integrate(_hh_grad_v, q0_hh, p0_hh, (0.0, 80.0), n_pts_hh, substeps=12)
            syms = ("q1", "q2", "p1", "p2")
            d_int = 3
            X_n, dX_n = self._add_noise(t, X, dX, nl)

            # Use FD-resolved (0, 18) window for BOTH invariant_items and term_items
            n_pts_short = max(96, n_pts)
            t_s, X_s, dX_s = _verlet_integrate(_hh_grad_v, q0_hh, p0_hh, (0.0, 18.0), n_pts_short, substeps=12)
            X_sn, dX_sn = self._add_noise(t_s, X_s, dX_s, nl)
            inv_items.append(_eval_invariant_item(
                "H_henon_heiles", True, "exact_hamiltonian",
                lambda A: 0.5 * (A[:, 2] ** 2 + A[:, 3] ** 2 + A[:, 0] ** 2 + A[:, 1] ** 2)
                          + A[:, 0] ** 2 * A[:, 1] - (A[:, 1] ** 3) / 3.0,
                lambda A: np.column_stack([
                    A[:, 0] + 2.0 * A[:, 0] * A[:, 1],
                    A[:, 1] + A[:, 0] ** 2 - A[:, 1] ** 2,
                    A[:, 2],
                    A[:, 3],
                ]),
                X_sn, dX_sn, t_s, complexity_nodes=12,
            ))
            # CEGAR hard negative: uncoupled H_1
            inv_items.append(_eval_invariant_item(
                "H1_adiabatic_hh", False, "cegar_adiabatic_hh",
                lambda A: 0.5 * (A[:, 2] ** 2 + A[:, 0] ** 2),
                lambda A: np.column_stack([A[:, 0], np.zeros(len(A)), A[:, 2], np.zeros(len(A))]),
                X_sn, dX_sn, t_s, complexity_nodes=12,
            ))
            # Degree-1 + degree-2 SINDy support for D=4:
            # Lib: 0:1, 1:q1, 2:q2, 3:p1, 4:p2, 5:q1^2, 6:q1q2, 7:q1p1, 8:q1p2, 9:q2^2, ...
            # q1'=p1 (0,3); q2'=p2 (1,4); p1'=-q1-2q1q2 (2,1),(2,6); p2'=-q2-q1^2+q2^2 (3,2),(3,5),(3,9)
            term_items = build_sindy_term_items(
                X_sn, dX_sn, [(0, 3), (1, 4), (2, 1), (2, 6), (3, 2), (3, 5), (3, 9)], rng=rng
            )

        elif family == "iso_anharm_6d":
            # 6D isotropic anharmonic oscillator: H, J1, J2, J3 conserved => true d_int = 2
            q0 = rng.uniform(0.4, 1.0, size=3) * rng.choice([-1.0, 1.0], size=3)
            p0 = rng.uniform(0.4, 1.0, size=3) * rng.choice([-1.0, 1.0], size=3)
            t, X, dX = _verlet_integrate(
                lambda q: (1.0 + float(np.dot(q, q))) * q,
                q0,
                p0,
                (0.0, 18.0),
                n_pts,
            )
            syms = ("q1", "q2", "q3", "p1", "p2", "p3")
            d_int = 2
            X_n, dX_n = self._add_noise(t, X, dX, nl)
            inv_items.append(_eval_invariant_item(
                "J1_so3", True, "exact_so3_angular_momentum",
                lambda A: A[:, 1] * A[:, 5] - A[:, 2] * A[:, 4],
                lambda A: np.column_stack([np.zeros(len(A)), A[:, 5], -A[:, 4], np.zeros(len(A)), -A[:, 2], A[:, 1]]),
                X_n, dX_n, t, complexity_nodes=12,
            ))
            inv_items.append(_eval_invariant_item(
                "H_iso_quartic", True, "exact_hamiltonian",
                lambda A: 0.5 * np.sum(A[:, 3:] ** 2, axis=-1)
                          + 0.5 * np.sum(A[:, :3] ** 2, axis=-1)
                          + 0.25 * (np.sum(A[:, :3] ** 2, axis=-1) ** 2),
                lambda A: np.column_stack([
                    (1.0 + np.sum(A[:, :3] ** 2, axis=-1))[:, None] * A[:, :3],
                    A[:, 3:],
                ]),
                X_n, dX_n, t, complexity_nodes=12,
            ))
            inv_items.append(_eval_invariant_item(
                "H_iso_harmonic_approx", False, "cegar_harmonic_approx",
                lambda A: 0.5 * np.sum(A * A, axis=-1),
                lambda A: A,
                X_n, dX_n, t, complexity_nodes=12,
            ))

        elif family == "osc_incomm_6d":
            # Held-out unseen 6D system with d_int = 3 (same D=6 as iso_anharm_6d which has d_int=2!)
            ws = np.array([1.0, math.sqrt(2.0), math.sqrt(3.0)], dtype=np.float64)
            w2_vec = ws * ws
            q0 = rng.uniform(0.5, 1.2, size=3) * rng.choice([-1.0, 1.0], size=3)
            p0 = rng.uniform(0.5, 1.2, size=3) * rng.choice([-1.0, 1.0], size=3)
            # Dense sampling on (0, 50) resolves both the 3-torus manifold and 4th-order FD (dt <= 0.21)
            n_pts_osc6 = max(240, n_pts)
            t, X, dX = _verlet_integrate(lambda q: w2_vec * q, q0, p0, (0.0, 50.0), n_pts_osc6, substeps=12)
            syms = ("q1", "q2", "q3", "p1", "p2", "p3")
            d_int = 3
            X_n, dX_n = self._add_noise(t, X, dX, nl)
            inv_items.append(_eval_invariant_item(
                "H1_osc6", True, "exact_hamiltonian",
                lambda A: 0.5 * (A[:, 3] ** 2 + w2_vec[0] * A[:, 0] ** 2),
                lambda A: np.column_stack([
                    w2_vec[0] * A[:, 0], np.zeros(len(A)), np.zeros(len(A)),
                    A[:, 3], np.zeros(len(A)), np.zeros(len(A)),
                ]),
                X_n, dX_n, t, complexity_nodes=10,
            ))
            inv_items.append(_eval_invariant_item(
                "J12_broken_6d", False, "cegar_broken_symmetry",
                lambda A: A[:, 0] * A[:, 4] - A[:, 1] * A[:, 3],
                lambda A: np.column_stack([
                    A[:, 4], -A[:, 3], np.zeros(len(A)),
                    -A[:, 1], A[:, 0], np.zeros(len(A)),
                ]),
                X_n, dX_n, t, complexity_nodes=10,
            ))

        else:  # coupled_sm_rg_1loop_7d or coupled_sm_rg_2loop_7d
            loop_ord: Literal[1, 2] = 2 if family == "coupled_sm_rg_2loop_7d" else 1
            x0 = np.array([
                rng.uniform(0.0012, 0.0018),  # a_1
                rng.uniform(0.0022, 0.0032),  # a_2
                rng.uniform(0.0040, 0.0075),  # a_3
                rng.uniform(0.0004, 0.0010),  # a_lam
                rng.uniform(0.0025, 0.0050),  # a_t
                rng.uniform(0.0001, 0.0006),  # a_b
                rng.uniform(0.0001, 0.0005),  # a_tau
            ], dtype=np.float64)
            t, X, dX = _rk4_integrate(
                lambda x: _coupled_sm_7d_rhs(x, loop_order=loop_ord),
                x0,
                (math.log(1e3), math.log(1e12)),
                n_pts,
            )
            syms = ("a_1", "a_2", "a_3", "a_lam", "a_t", "a_b", "a_tau")
            d_int = 1
            X_n, dX_n = self._add_noise(t, X, dX, nl, relative=True)

            r32 = _SM_B1[2] / _SM_B1[1]
            r31 = _SM_B1[2] / _SM_B1[0]
            is_2l = (loop_ord == 2)
            tag = "cegar_1loop_on_2loop_coupled" if is_2l else "exact_laurent_1loop_coupled"
            inv_items.append(_eval_invariant_item(
                "coupled_rg_inv_32", (not is_2l), tag,
                lambda A: (1.0 / A[:, 2]) - r32 * (1.0 / A[:, 1]),
                lambda A: np.column_stack([
                    np.zeros(len(A)), r32 / (A[:, 1] ** 2), -1.0 / (A[:, 2] ** 2),
                    np.zeros((len(A), 4)),
                ]),
                X_n, dX_n, t, complexity_nodes=7, is_laurent=True,
            ))
            inv_items.append(_eval_invariant_item(
                "coupled_rg_inv_31", (not is_2l), tag,
                lambda A: (1.0 / A[:, 2]) - r31 * (1.0 / A[:, 0]),
                lambda A: np.column_stack([
                    r31 / (A[:, 0] ** 2), np.zeros(len(A)), -1.0 / (A[:, 2] ** 2),
                    np.zeros((len(A), 4)),
                ]),
                X_n, dX_n, t, complexity_nodes=7, is_laurent=True,
            ))
            if not is_2l:
                # Exact degree-2 1-loop 7D coupled SM support (a1=0, a2=1, a3=2, alam=3, at=4, ab=5, atau=6)
                pair_idx: dict[tuple[int, int], int] = {}
                p_cur = 1 + 7
                for i_m in range(7):
                    for j_m in range(i_m, 7):
                        pair_idx[(i_m, j_m)] = p_cur
                        p_cur += 1
                supp_7d = [
                    (0, pair_idx[(0, 0)]),
                    (1, pair_idx[(1, 1)]),
                    (2, pair_idx[(2, 2)]),
                    (3, pair_idx[(3, 3)]), (3, pair_idx[(0, 3)]), (3, pair_idx[(1, 3)]),
                    (3, pair_idx[(0, 0)]), (3, pair_idx[(0, 1)]), (3, pair_idx[(1, 1)]),
                    (3, pair_idx[(3, 4)]), (3, pair_idx[(3, 5)]), (3, pair_idx[(3, 6)]),
                    (3, pair_idx[(4, 4)]), (3, pair_idx[(5, 5)]), (3, pair_idx[(6, 6)]),
                    (4, pair_idx[(4, 4)]), (4, pair_idx[(4, 5)]), (4, pair_idx[(4, 6)]),
                    (4, pair_idx[(0, 4)]), (4, pair_idx[(1, 4)]), (4, pair_idx[(2, 4)]),
                    (5, pair_idx[(5, 5)]), (5, pair_idx[(4, 5)]), (5, pair_idx[(5, 6)]),
                    (5, pair_idx[(0, 5)]), (5, pair_idx[(1, 5)]), (5, pair_idx[(2, 5)]),
                    (6, pair_idx[(6, 6)]), (6, pair_idx[(4, 6)]), (6, pair_idx[(5, 6)]),
                    (6, pair_idx[(0, 6)]), (6, pair_idx[(1, 6)]),
                ]
                term_items = build_sindy_term_items(X_n, dX_n, supp_7d, max_degree=2, rng=rng)

        return SINDyTrajectorySample(
            system_family=family,
            ambient_dim=len(syms),
            true_intrinsic_dim=d_int,
            symbol_names=syms,
            t_grid=t,
            X_clean=X,
            dX_clean=dX,
            X_noisy=X_n,
            dX_noisy=dX_n,
            noise_level=nl,
            invariant_items=tuple(inv_items),
            term_items=term_items,
        )

    def _add_noise(
        self,
        t: np.ndarray,
        X: np.ndarray,
        dX: np.ndarray,
        noise_level: float,
        *,
        relative: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Add measurement noise to X and estimate noisy time derivatives via 4th-order
        central finite differences (`_estimate_fd_derivatives`), faithfully capturing
        O(sigma / dt) derivative noise amplification rather than perturbing oracle dX.
        """
        if noise_level <= 0.0:
            return X.copy(), dX.copy()
        if relative:
            # Multiplicative heteroscedastic noise for strictly positive RG couplings
            scale_x = np.abs(X)
            X_n = np.maximum(X + noise_level * scale_x * self.rng.normal(size=X.shape), 1e-12)
        else:
            col_std = np.maximum(np.std(X, axis=0, keepdims=True), 1e-6)
            X_n = X + noise_level * col_std * self.rng.normal(size=X.shape)
        dX_n = _estimate_fd_derivatives(t, X_n)
        return X_n, dX_n

    def sample_synthetic(
        self, batch_size: int, *, difficulty: float | None = None
    ) -> list[SINDyTrajectorySample]:
        diff = self.curriculum.difficulty if difficulty is None else float(difficulty)
        lo_log, hi_log = self.noise_log_range
        # Ramp noise range upward with curriculum difficulty
        eff_hi = lo_log + (hi_log - lo_log) * (0.4 + 0.6 * diff)
        out: list[SINDyTrajectorySample] = []

        # Stratify batch across:
        #   - 1-loop exact RG & 2-loop CEGAR hard-negative RG (balanced 1:1 so is_laurent is unbiased)
        #   - d_int=2 and d_int=3 families (preventing d_int=1 class collapse)
        one_loop_fams = [f for f in self.families if "1loop" in f]
        two_loop_fams = [f for f in self.families if "2loop" in f]
        dim2_fams = [f for f in self.families if f in {"rossler_3d", "lorenz_3d", "osc_incomm_4d", "iso_anharm_6d"}]
        dim3_fams = [f for f in self.families if f in {"henon_heiles_4d", "osc_incomm_6d"}]

        chosen: list[SystemFamily] = []
        n_rg_each = max(1, int(round(0.18 * batch_size)))
        if two_loop_fams:
            for i in range(min(n_rg_each, batch_size)):
                chosen.append(two_loop_fams[(i + int(self.rng.integers(0, len(two_loop_fams)))) % len(two_loop_fams)])
        if one_loop_fams and len(chosen) < batch_size:
            for i in range(min(n_rg_each, batch_size - len(chosen))):
                chosen.append(one_loop_fams[(i + int(self.rng.integers(0, len(one_loop_fams)))) % len(one_loop_fams)])
        if dim3_fams and len(chosen) < batch_size:
            n_d3 = max(1, int(round(0.20 * batch_size)))
            for i in range(min(n_d3, batch_size - len(chosen))):
                chosen.append(dim3_fams[(i + int(self.rng.integers(0, len(dim3_fams)))) % len(dim3_fams)])
        if dim2_fams and len(chosen) < batch_size:
            n_d2 = max(1, int(round(0.25 * batch_size)))
            for i in range(min(n_d2, batch_size - len(chosen))):
                chosen.append(dim2_fams[(i + int(self.rng.integers(0, len(dim2_fams)))) % len(dim2_fams)])
        while len(chosen) < batch_size:
            chosen.append(self.families[int(self.rng.integers(0, len(self.families)))])

        for fam in chosen:
            nl = 10.0 ** float(self.rng.uniform(lo_log, eff_hi))
            out.append(self.generate_family_sample(fam, noise_level=nl))
        return out

    def ingest_verified_blobs(self, blob_store: LocalArtifactStore, *, limit: int = 32) -> int:
        """Load stored JET_TRAJECTORY_ENSEMBLE Parquet/NPZ blobs into positive replay."""
        preferred_sm_syms = ("a_1", "a_2", "a_3", "a_lam", "a_t", "a_b", "a_tau", "a_nu")
        ingested = 0
        for h in blob_store.list_blob_hashes():
            if ingested >= limit:
                break
            rec = blob_store.get_record(h)
            if rec.blob_kind != "JET_TRAJECTORY_ENSEMBLE":
                continue
            trajs = blob_store.load_jet_trajectories(h, verify_hash=True)
            if not trajs:
                continue
            for seg_idx, traj in enumerate(trajs):
                if ingested >= limit:
                    break
                if len(traj) < 12:
                    continue
                all_syms = sorted(traj[0].jets.keys())
                if len(all_syms) > MAX_AMBIENT_DIM:
                    proj = [k for k in preferred_sm_syms if k in all_syms]
                    if len(proj) < 2 or len(proj) > MAX_AMBIENT_DIM:
                        continue
                    syms = proj
                else:
                    syms = all_syms
                t = np.array([s.scale_log_mu for s in traj], dtype=np.float64)
                X = np.array([[s.jets[k][0] for k in syms] for s in traj], dtype=np.float64)
                dX = np.array(
                    [[s.jets[k][1] if len(s.jets[k]) > 1 else 0.0 for k in syms] for s in traj],
                    dtype=np.float64,
                )
                if not (np.all(np.isfinite(X)) and np.all(np.isfinite(dX))):
                    continue
                raw_dim = int(rec.metadata.get("true_intrinsic_dim", 1))
                true_dim = max(1, min(len(syms), raw_dim))
                self.replay.add_positive(
                    sample_id=f"jet_blob:{h}:s{seg_idx}" if len(trajs) > 1 else f"jet_blob:{h}",
                    payload={
                        "system_family": "blob_rg_replay",
                        "symbol_names": syms,
                        "true_intrinsic_dim": true_dim,
                        "t_grid": t.tolist(),
                        "X": X.tolist(),
                        "dX": dX.tolist(),
                    },
                    priority=1.5,
                )
                ingested += 1
        return ingested

    def format_counterexample(self, row: CounterexampleRow) -> dict[str, Any] | None:
        """
        Translate PostgreSQL counterexample_feedback witnesses (INVARIANT_DRIFT_EXCEEDED,
        LEAN4_PROOF_REJECTED, JACOBI_IDENTITY_FAILED) into concrete CEGAR hard negatives.
        """
        if row.violation_code not in {
            "INVARIANT_DRIFT_EXCEEDED",
            "LEAN4_PROOF_REJECTED",
            "JACOBI_IDENTITY_FAILED",
            "SINDY_SPURIOUS_TERM",
        }:
            return None

        # If caller attached explicit precomputed invariant features, preserve them verbatim
        if "invariant_features" in row.witness:
            try:
                feat_arr = np.asarray(row.witness["invariant_features"], dtype=np.float64)
            except (TypeError, ValueError):
                return None
            if feat_arr.ndim != 1 or feat_arr.shape[0] != INVARIANT_FEATURE_DIM:
                return None
            if not np.all(np.isfinite(feat_arr)):
                return None
            return {
                "violation_code": row.violation_code,
                "invariant_features": feat_arr.tolist(),
                "cegar_tag": f"pg_{row.violation_code.lower()}",
            }

        # Do not poison inv_head with unrelated Lie-bracket JACOBI_IDENTITY_FAILED rows
        if row.violation_code == "JACOBI_IDENTITY_FAILED":
            return None

        # Otherwise synthesize the canonical CEGAR hard negative matching the violation family
        fam: SystemFamily = "coupled_sm_rg_2loop_7d"
        s = self.generate_family_sample(fam, noise_level=1e-4)
        neg_item = next((it for it in s.invariant_items if not it.is_exact), s.invariant_items[0])
        return {
            "violation_code": row.violation_code,
            "invariant_features": neg_item.features.tolist(),
            "cegar_tag": f"pg_{row.violation_code.lower()}",
        }

    def decode_positive_replay(self, sample: ReplaySample) -> SINDyTrajectorySample:
        p = sample.payload
        t = np.asarray(p["t_grid"], dtype=np.float64)
        X = np.asarray(p["X"], dtype=np.float64)
        dX = np.asarray(p["dX"], dtype=np.float64)
        return SINDyTrajectorySample(
            system_family=str(p["system_family"]),
            ambient_dim=X.shape[1],
            true_intrinsic_dim=int(p.get("true_intrinsic_dim", 1)),
            symbol_names=tuple(p["symbol_names"]),
            t_grid=t,
            X_clean=X,
            dX_clean=dX,
            X_noisy=X,
            dX_noisy=dX,
            noise_level=0.0,
            invariant_items=(),
            term_items=(),
        )

# =============================================================================
# 4. Amortized AI Poincare Score & Intrinsic-Dimension Estimator
# =============================================================================

LOCAL_PCA_SCALES = (6, 12, 24)
# For each scale (global + 3 local kNN):
#   variance ratios (MAX_AMBIENT_DIM) + singular-value ratios (MAX_AMBIENT_DIM)
#   + participation ratio (1) + effective Shannon-rank exp(H) (1).
# Strictly O(D)-rotation-invariant with ZERO raw ambient_dim shortcut feature!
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
    Uses isotropic scalar RMS normalization (preserving exact orthogonal invariance)
    and omits any raw ambient-dimension shortcut feature.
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
        return self.geom_encoder(geom_feats)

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
        return (x_tilde + delta * mask) * mask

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
        return self.inv_head(feats).squeeze(-1)

    def term_logits(self, feats: torch.Tensor) -> torch.Tensor:
        return self.term_head(feats).squeeze(-1)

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

# =============================================================================
# 6. Joint Training Loop (Amortized AI Poincare + CEGAR SINDy Pruner)
# =============================================================================

def train_sindy_and_amortized_poincare(
    generator: SINDyTrajectoryGenerator,
    *,
    poincare_net: AmortizedAIPoincareEstimator | None = None,
    pruner_net: SINDyPrunerNet | None = None,
    steps: int = 80,
    batch_size: int = 10,
    lr_poincare: float = 5e-3,
    lr_pruner: float = 8e-3,
    cegar_neg_weight: float = 4.0,
    term_loss_weight: float = 1.5,
    checkpoint_store: ContentAddressedCheckpointStore | None = None,
) -> tuple[AmortizedAIPoincareEstimator, SINDyPrunerNet, dict[str, Any]]:
    """
    Jointly train:
      1. AmortizedAIPoincareEstimator via multi-scale denoising score matching (supervised
         on X_clean) + exact intrinsic-dimension supervision across D in {2..7}, d_int in {1..3}.
      2. SINDyPrunerNet via CEGAR-weighted BCE distinguishing exact invariants from
         1-loop-on-2-loop RG and adiabatic hard negatives, plus sparse term pruning
         across degree-0, degree-1, and degree-2 polynomial vector fields.
    Evaluates held-out validation metrics including genuinely unseen dynamical families.
    """
    dev = generator.device
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        torch.manual_seed(generator.seed)
        p_net = (poincare_net or AmortizedAIPoincareEstimator()).to(dev)
        s_net = (pruner_net or SINDyPrunerNet()).to(dev)
    p_net.train()
    s_net.train()

    opt_p = torch.optim.AdamW(p_net.parameters(), lr=lr_poincare * 1.6, weight_decay=1e-5)
    opt_s = torch.optim.AdamW(s_net.parameters(), lr=lr_pruner * 1.5, weight_decay=1e-5)
    sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=max(1, steps), eta_min=lr_poincare * 0.05)
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=max(1, steps), eta_min=lr_pruner * 0.05)
    t_gen = torch.Generator(device=dev).manual_seed(generator.seed + 303)

    dim_mae_hist: list[float] = []
    denoise_hist: list[float] = []
    inv_acc_hist: list[float] = []
    term_acc_hist: list[float] = []
    term_prec_hist: list[float] = []
    term_rec_hist: list[float] = []
    cegar_2l_fp_hist: list[float] = []

    for _step in range(1, steps + 1):
        mb = generator.mix_batch(batch_size, negative_replay_ratio=0.30, positive_replay_ratio=0.15)
        trajs = list(mb.synthetic) + list(mb.verified_positives)

        # --- Step A: Amortized AI Poincare (Denoising Score on X_clean + Intrinsic Dim) ---
        geom_list = []
        amb_list = []
        d_true_list = []
        x_clean_list = []
        mask_list = []

        for tr in trajs:
            # Supervise denoiser strictly on clean manifold coordinates X_clean
            X_clean_pad, mask_np, _, _ = standardize_and_pad_trajectory(tr.X_clean, max_dim=p_net.max_dim)
            geom_list.append(compute_multiscale_pca_spectrum(tr.X_noisy, max_dim=p_net.max_dim))
            amb_list.append(float(tr.ambient_dim))
            d_true_list.append(float(tr.true_intrinsic_dim))
            # Sample a random contiguous window across long trajectories (full phase coverage)
            win_len = min(48, len(X_clean_pad))
            start_w = int(generator.rng.integers(0, len(X_clean_pad) - win_len + 1)) if len(X_clean_pad) > win_len else 0
            x_clean_list.append(X_clean_pad[start_w : start_w + win_len])
            mask_list.append(mask_np)

        geom_t = torch.tensor(np.stack(geom_list, axis=0), dtype=torch.float64, device=dev)      # (B, G)
        amb_t = torch.tensor(amb_list, dtype=torch.float64, device=dev)                          # (B,)
        d_true_t = torch.tensor(d_true_list, dtype=torch.float64, device=dev)                    # (B,)

        opt_p.zero_grad(set_to_none=True)
        ctx = p_net.encode_context(geom_t)                                                       # (B, C)
        d_pred_t = p_net.predict_intrinsic_dim(geom_t, amb_t, ctx=ctx)
        loss_dim = F_nn.smooth_l1_loss(d_pred_t, d_true_t, beta=0.25)

        # Multi-scale denoising loss across log-uniform sigma in [0.005, 0.30]
        loss_denoise = torch.tensor(0.0, dtype=torch.float64, device=dev)
        for b_idx in range(len(trajs)):
            x_c = torch.tensor(x_clean_list[b_idx], dtype=torch.float64, device=dev)             # (P, max_dim)
            m_b = torch.tensor(mask_list[b_idx], dtype=torch.float64, device=dev).unsqueeze(0).expand_as(x_c)
            P = x_c.shape[0]
            # Shared noise scale per trajectory (matching inference on noisy trajectories)
            log_sig_scalar = (
                math.log(0.01)
                + (math.log(0.25) - math.log(0.01))
                * torch.rand((1, 1), dtype=torch.float64, device=dev, generator=t_gen)
            )
            log_sig = log_sig_scalar.expand(P, 1)
            sig = torch.exp(log_sig)
            eps_n = torch.randn(x_c.shape, dtype=torch.float64, device=dev, generator=t_gen) * m_b
            x_tilde = x_c + sig * eps_n
            x_hat = p_net.denoise(x_tilde, m_b, log_sig, ctx[b_idx : b_idx + 1].detach().expand(P, -1))
            # Scale-normalized denoising score objective: E[ ||(x_hat - x_c)/sigma||^2 ]
            denom = torch.clamp(m_b.sum(dim=-1), min=1.0)
            per_pt = torch.sum(((x_hat - x_c) / sig) ** 2, dim=-1) / denom
            loss_denoise = loss_denoise + torch.mean(per_pt)
        loss_denoise = loss_denoise / max(1, len(trajs))

        loss_p = 3.5 * loss_dim + 1.0 * loss_denoise
        loss_p.backward()
        torch.nn.utils.clip_grad_norm_(p_net.parameters(), max_norm=5.0)
        opt_p.step()
        sched_p.step()

        dim_mae = float(torch.mean(torch.abs(d_pred_t - d_true_t)).item())
        dim_mae_hist.append(dim_mae)
        denoise_hist.append(float(loss_denoise.item()))

        # --- Step B: SINDy Invariant & Term Pruner (CEGAR Hard-Negative Weighted) ---
        inv_feats: list[np.ndarray] = []
        inv_labels: list[float] = []
        inv_weights: list[float] = []
        inv_is_2loop_cegar: list[bool] = []
        term_feats: list[np.ndarray] = []
        term_labels: list[float] = []

        for tr in trajs:
            for item in tr.invariant_items:
                inv_feats.append(item.features)
                inv_labels.append(1.0 if item.is_exact else 0.0)
                is_2l_neg = (not item.is_exact) and ("2loop" in item.cegar_tag)
                inv_is_2loop_cegar.append(is_2l_neg)
                if item.is_exact and "laurent" in item.cegar_tag:
                    inv_weights.append(1.15 * cegar_neg_weight)
                elif item.is_exact:
                    inv_weights.append(1.8)
                elif is_2l_neg:
                    inv_weights.append(cegar_neg_weight)
                else:
                    inv_weights.append(1.0)
            for t_it in tr.term_items:
                term_feats.append(t_it.features)
                term_labels.append(1.0 if t_it.is_true_term else 0.0)

        # Inject PostgreSQL / offline CEGAR counterexamples directly as weighted negatives
        for neg in mb.counterexamples:
            if "invariant_features" in neg.payload:
                inv_feats.append(np.asarray(neg.payload["invariant_features"], dtype=np.float64))
                inv_labels.append(0.0)
                inv_is_2loop_cegar.append(False)
                inv_weights.append(cegar_neg_weight)

        opt_s.zero_grad(set_to_none=True)
        loss_s = torch.tensor(0.0, dtype=torch.float64, device=dev)
        inv_acc = 0.0
        term_acc = 0.0

        if inv_feats:
            f_i = torch.tensor(np.stack(inv_feats, axis=0), dtype=torch.float64, device=dev)
            y_i = torch.tensor(inv_labels, dtype=torch.float64, device=dev)
            w_i = torch.tensor(inv_weights, dtype=torch.float64, device=dev)
            logits_i = s_net.invariant_logits(f_i)
            bce_i = F_nn.binary_cross_entropy_with_logits(logits_i, y_i, reduction="none")
            loss_s = loss_s + torch.mean(w_i * bce_i)
            preds_i = (torch.sigmoid(logits_i) > 0.5).to(torch.float64)
            inv_acc = float((preds_i == y_i).float().mean().item())
            inv_acc_hist.append(inv_acc)
            mask_2l = torch.tensor(inv_is_2loop_cegar, dtype=torch.bool, device=dev)
            if mask_2l.any():
                cegar_2l_fp_hist.append(float((preds_i[mask_2l] > 0.5).float().mean().item()))

        if term_feats:
            f_t = torch.tensor(np.stack(term_feats, axis=0), dtype=torch.float64, device=dev)
            y_t = torch.tensor(term_labels, dtype=torch.float64, device=dev)
            logits_t = s_net.term_logits(f_t)
            pos_w = torch.tensor(2.0, dtype=torch.float64, device=dev)
            loss_s = loss_s + term_loss_weight * F_nn.binary_cross_entropy_with_logits(
                logits_t, y_t, pos_weight=pos_w
            )
            preds_t = (torch.sigmoid(logits_t) > 0.5).to(torch.float64)
            term_acc = float((preds_t == y_t).float().mean().item())
            tp = float(((preds_t == 1.0) & (y_t == 1.0)).sum().item())
            fp = float(((preds_t == 1.0) & (y_t == 0.0)).sum().item())
            fn = float(((preds_t == 0.0) & (y_t == 1.0)).sum().item())
            term_acc_hist.append(term_acc)
            term_prec_hist.append(tp / max(1.0, tp + fp))
            term_rec_hist.append(tp / max(1.0, tp + fn))

        if inv_feats or term_feats:
            loss_s.backward()
            torch.nn.utils.clip_grad_norm_(s_net.parameters(), max_norm=5.0)
            opt_s.step()
            sched_s.step()

        generator.curriculum.update(
            loss=dim_mae + float(loss_s.item()),
            pass_rate=0.5 * (inv_acc + (1.0 if dim_mae < 0.25 else 0.0)),
        )

    # Evaluate held-out validation metrics (fresh seeds on training families + unseen families)
    p_net.eval()
    s_net.eval()
    val_gen = SINDyTrajectoryGenerator(
        families=generator.families, n_points=generator.n_points, seed=generator.seed + 7919, device=dev
    )
    val_draws = 3
    val_dim_errs: list[float] = []
    val_denoise_losses: list[float] = []
    val_inv_correct: list[float] = []
    val_cegar_2l_fps: list[float] = []
    val_term_correct: list[float] = []
    val_tp = 0.0
    val_fp = 0.0
    val_fn = 0.0
    val_t_gen = torch.Generator(device=dev).manual_seed(generator.seed + 9187)

    def _eval_val_denoise(tr_s: SINDyTrajectorySample) -> float:
        with torch.no_grad():
            X_c_pad, m_np, _, _ = standardize_and_pad_trajectory(tr_s.X_clean, max_dim=p_net.max_dim)
            geom_np = compute_multiscale_pca_spectrum(tr_s.X_noisy, max_dim=p_net.max_dim)
            geom_v = torch.tensor(geom_np, dtype=torch.float64, device=dev).unsqueeze(0)
            ctx_v = p_net.encode_context(geom_v)
            x_c = torch.tensor(X_c_pad[: min(48, len(X_c_pad))], dtype=torch.float64, device=dev)
            m_b = torch.tensor(m_np, dtype=torch.float64, device=dev).unsqueeze(0).expand_as(x_c)
            P = x_c.shape[0]
            sig_v = 0.08
            ls_v = torch.full((P, 1), math.log(sig_v), dtype=torch.float64, device=dev)
            eps_v = torch.randn(x_c.shape, dtype=torch.float64, device=dev, generator=val_t_gen) * m_b
            x_hat_v = p_net.denoise(x_c + sig_v * eps_v, m_b, ls_v, ctx_v.expand(P, -1))
            denom = torch.clamp(m_b.sum(dim=-1), min=1.0)
            return float(torch.mean(torch.sum(((x_hat_v - x_c) / sig_v) ** 2, dim=-1) / denom).item())

    for fam in generator.families:
        val_nl = 2e-4 if "rg" in fam else 1e-3
        for _ in range(val_draws):
            tr_v = val_gen.generate_family_sample(fam, noise_level=val_nl)
            est_v = p_net.estimate_trajectory_manifold(tr_v.X_noisy, device=dev)
            val_dim_errs.append(abs(float(est_v["intrinsic_dim_est"]) - float(tr_v.true_intrinsic_dim)))
            val_denoise_losses.append(_eval_val_denoise(tr_v))
            for item in tr_v.invariant_items:
                prob_i = float(s_net.predict_invariant_exact_prob(item.features)[0])
                pred_i = prob_i > 0.5
                val_inv_correct.append(1.0 if pred_i == item.is_exact else 0.0)
                if (not item.is_exact) and ("2loop" in item.cegar_tag):
                    val_cegar_2l_fps.append(1.0 if pred_i else 0.0)
            for t_it in tr_v.term_items:
                prob_t = float(s_net.predict_term_keep_prob(t_it.features)[0])
                pred_t = prob_t > 0.5
                val_term_correct.append(1.0 if pred_t == t_it.is_true_term else 0.0)
                if pred_t and t_it.is_true_term:
                    val_tp += 1.0
                elif pred_t and not t_it.is_true_term:
                    val_fp += 1.0
                elif (not pred_t) and t_it.is_true_term:
                    val_fn += 1.0

    # Audit high-noise CEGAR 2-loop FP rate at upper noise regime (5e-3)
    hi_noise_2l_fps: list[float] = []
    for _ in range(val_draws):
        tr_hi = val_gen.generate_family_sample("sm_rg_2loop_3d", noise_level=5e-3)
        for item in tr_hi.invariant_items:
            if (not item.is_exact) and ("2loop" in item.cegar_tag):
                hi_noise_2l_fps.append(1.0 if float(s_net.predict_invariant_exact_prob(item.features)[0]) > 0.5 else 0.0)

    unseen_dim_errs: list[float] = []
    unseen_inv_correct: list[float] = []
    unseen_term_correct: list[float] = []
    unseen_fams = [f for f in HELD_OUT_FAMILIES if f not in generator.families]
    for fam in unseen_fams:
        for _ in range(val_draws):
            tr_u = val_gen.generate_family_sample(fam, noise_level=1e-3)
            est_u = p_net.estimate_trajectory_manifold(tr_u.X_noisy, device=dev)
            unseen_dim_errs.append(abs(float(est_u["intrinsic_dim_est"]) - float(tr_u.true_intrinsic_dim)))
            for item in tr_u.invariant_items:
                prob_i = float(s_net.predict_invariant_exact_prob(item.features)[0])
                unseen_inv_correct.append(1.0 if (prob_i > 0.5) == item.is_exact else 0.0)
            for t_it in tr_u.term_items:
                prob_t = float(s_net.predict_term_keep_prob(t_it.features)[0])
                unseen_term_correct.append(1.0 if (prob_t > 0.5) == t_it.is_true_term else 0.0)

    val_dim_mae = float(np.mean(val_dim_errs)) if val_dim_errs else (float(np.mean(dim_mae_hist[-10:])) if dim_mae_hist else 0.0)
    val_inv_acc = float(np.mean(val_inv_correct)) if val_inv_correct else 0.0
    val_term_acc = float(np.mean(val_term_correct)) if val_term_correct else 0.0
    unseen_family_dim_mae = float(np.mean(unseen_dim_errs)) if unseen_dim_errs else val_dim_mae
    unseen_family_inv_acc = float(np.mean(unseen_inv_correct)) if unseen_inv_correct else val_inv_acc
    unseen_family_term_acc = float(np.mean(unseen_term_correct)) if unseen_term_correct else val_term_acc

    final_dim_mae = val_dim_mae
    final_denoise_loss = float(np.mean(val_denoise_losses)) if val_denoise_losses else (
        float(np.mean(denoise_hist[-10:])) if denoise_hist else 0.0
    )
    final_inv_acc = val_inv_acc
    final_term_acc = val_term_acc
    term_precision = (val_tp / max(1.0, val_tp + val_fp)) if (val_tp + val_fp) > 0.0 else 0.0
    term_recall = (val_tp / max(1.0, val_tp + val_fn)) if (val_tp + val_fn) > 0.0 else 0.0
    cegar_2loop_fp_rate = float(np.mean(val_cegar_2l_fps)) if val_cegar_2l_fps else 0.0
    high_noise_cegar_2loop_fp_rate = float(np.mean(hi_noise_2l_fps)) if hi_noise_2l_fps else 0.0
    initial_dim_mae = dim_mae_hist[0] if dim_mae_hist else final_dim_mae

    manifests: dict[str, CheckpointManifest] = {}
    if checkpoint_store is not None:
        manifests["amortized_poincare"] = checkpoint_store.save(
            p_net,
            model_family="amortized_ai_poincare",
            producer_module="jet_sindy",
            step=steps,
            metrics={
                "final_dim_mae": final_dim_mae,
                "unseen_family_dim_mae": unseen_family_dim_mae,
                "final_denoise_loss": final_denoise_loss,
            },
            curriculum=generator.curriculum,
            arch_config={
                "max_dim": p_net.max_dim,
                "geom_dim": p_net.geom_dim,
                "ctx_dim": p_net.ctx_dim,
                "hidden_dim": p_net.hidden_dim,
            },
        )
        manifests["sindy_pruner"] = checkpoint_store.save(
            s_net,
            model_family="sindy_cegar_pruner",
            producer_module="jet_sindy",
            step=steps,
            metrics={
                "final_inv_acc": final_inv_acc,
                "final_term_acc": final_term_acc,
                "term_precision": term_precision,
                "term_recall": term_recall,
                "cegar_2loop_fp_rate": cegar_2loop_fp_rate,
                "high_noise_cegar_2loop_fp_rate": high_noise_cegar_2loop_fp_rate,
                "unseen_family_inv_acc": unseen_family_inv_acc,
                "unseen_family_term_acc": unseen_family_term_acc,
            },
            curriculum=generator.curriculum,
            arch_config={
                "inv_in_dim": s_net.inv_in_dim,
                "term_in_dim": s_net.term_in_dim,
                "hidden_dim": s_net.hidden_dim,
            },
        )

    return p_net, s_net, {
        "initial_dim_mae": initial_dim_mae,
        "final_dim_mae": final_dim_mae,
        "unseen_family_dim_mae": unseen_family_dim_mae,
        "unseen_family_inv_acc": unseen_family_inv_acc,
        "unseen_family_term_acc": unseen_family_term_acc,
        "final_denoise_loss": final_denoise_loss,
        "final_inv_acc": final_inv_acc,
        "final_term_acc": final_term_acc,
        "term_precision": term_precision,
        "term_recall": term_recall,
        "cegar_2loop_fp_rate": cegar_2loop_fp_rate,
        "high_noise_cegar_2loop_fp_rate": high_noise_cegar_2loop_fp_rate,
        "manifests": manifests,
    }

# =============================================================================
# 7. Self-Test: Multi-System Training, CEGAR 1L-on-2L Discrimination & Checkpoints
# =============================================================================

if __name__ == "__main__":
    import tempfile

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with tempfile.TemporaryDirectory(prefix="sindy_train_gen_test_") as tmpdir:
        ckpt_store = ContentAddressedCheckpointStore(tmpdir)
        blob_store = LocalArtifactStore(tmpdir)

        gen = SINDyTrajectoryGenerator(n_points=80, seed=42, device=dev)

        # 1. Populate LocalArtifactStore with a JET_TRAJECTORY_ENSEMBLE & inject CEGAR feedback
        s_blob = gen.generate_family_sample("coupled_sm_rg_2loop_7d", noise_level=1e-4)
        blob_store.put_jet_trajectories(s_blob.to_jet_samples(noisy=False))
        ing = gen.ingest_feedback(
            counterexamples=[
                CounterexampleRow(
                    feedback_id=1,
                    target_hash="f" * 64,
                    target_producer="jet_sindy",
                    violation_code="LEAN4_PROOF_REJECTED",
                    witness={},
                ),
                CounterexampleRow(
                    feedback_id=2,
                    target_hash="1" * 64,
                    target_producer="jet_sindy",
                    violation_code="INVARIANT_DRIFT_EXCEEDED",
                    witness={},
                ),
            ],
            blob_store=blob_store,
        )
        assert ing["negatives_ingested"] == 2 and ing["positives_ingested"] == 1

        # 2. Train AmortizedAIPoincareEstimator & SINDyPrunerNet jointly
        p_net, s_net, stats = train_sindy_and_amortized_poincare(
            gen, steps=70, batch_size=9, checkpoint_store=ckpt_store
        )
        assert stats["final_dim_mae"] < 0.25, stats
        assert stats["final_inv_acc"] >= 0.90, stats
        assert stats["final_term_acc"] >= 0.85, stats

        # 3. Verify SHA-256 checkpoint reload
        man_p = stats["manifests"]["amortized_poincare"]
        man_s = stats["manifests"]["sindy_pruner"]
        p_reloaded = AmortizedAIPoincareEstimator()
        s_reloaded = SINDyPrunerNet()
        ckpt_store.load_into(p_reloaded, man_p.checkpoint_hash, device=dev, verify_hash=True)
        ckpt_store.load_into(s_reloaded, man_s.checkpoint_hash, device=dev, verify_hash=True)

        # 4. Held-out amortized intrinsic-dimension evaluation (including genuinely unseen families!)
        eval_gen = SINDyTrajectoryGenerator(n_points=80, seed=999, device=dev)
        print("[PASS] Held-out Amortized AI Poincare intrinsic-dimension audit (incl. unseen families):")
        for fam, expected_d in [
            ("euler_rigid_3d", 1),
            ("sm_rg_1loop_3d", 1),
            ("iso_anharm_6d", 2),
            ("henon_heiles_4d", 3),
            ("coupled_sm_rg_2loop_7d", 1),
            ("lotka_volterra_2d", 1),
            ("lorenz_3d", 2),
            ("osc_incomm_6d", 3),
        ]:
            tr = eval_gen.generate_family_sample(fam, noise_level=1e-3)  # type: ignore[arg-type]
            est = p_reloaded.estimate_trajectory_manifold(tr.X_noisy, device=dev)
            assert est["intrinsic_dim_rounded"] == expected_d, (fam, expected_d, est)
            assert est["denoise_mse_ratio"] < 0.95, (fam, est)
            print(
                f"       {fam:23s} | D={tr.ambient_dim} | true d_int={expected_d} | "
                f"pred={est['intrinsic_dim_est']:.2f} (gap={est['invariant_count_gap']}) | "
                f"denoise_ratio={est['denoise_mse_ratio']:.3f}"
            )

        # 5. Sharp CEGAR test: 1-loop RG invariant on 1-loop (EXACT) vs 2-loop (APPROXIMATE)
        tr_1l = eval_gen.generate_family_sample("sm_rg_1loop_3d", noise_level=3e-4)
        tr_2l = eval_gen.generate_family_sample("sm_rg_2loop_3d", noise_level=1e-4)
        p_exact = float(s_reloaded.predict_invariant_exact_prob(tr_1l.invariant_items[0].features)[0])
        p_cegar = float(s_reloaded.predict_invariant_exact_prob(tr_2l.invariant_items[0].features)[0])
        assert p_exact > 0.75 and p_cegar < 0.25, (p_exact, p_cegar)

        print(
            f"[PASS] CEGAR SINDy Pruner separated exact 1L RG invariant (p={p_exact:.3f}) "
            f"from 1L-on-2L approximate invariant (p={p_cegar:.3f}); "
            f"ckpts={man_p.model_version_tag}, {man_s.model_version_tag}"
        )

