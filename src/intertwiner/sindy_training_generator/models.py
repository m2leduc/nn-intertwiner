from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from intertwiner.rg_beta_generator import JetSpaceSample
from intertwiner.rg_gauge_yukawa import CoupledRGState, compute_coupled_betas

SystemFamily = Literal[
    "duffing_2d",
    "lotka_volterra_2d",
    "euler_rigid_3d",
    "rossler_3d",
    "lorenz_3d",
    "sm_rg_1loop_3d",
    "sm_rg_2loop_3d",
    "ps422_rg_1loop_3d",
    "osc_incomm_4d",
    "henon_heiles_4d",
    "rigid_osc_5d",
    "iso_anharm_6d",
    "osc_incomm_6d",
    "coupled_sm_rg_1loop_7d",
    "coupled_sm_rg_2loop_7d",
    "iso_osc_8d",
]

# Held-out families with genuinely unseen ambient dimensions (D=5, D=8; training uses D in {2,3,4,6,7})
UNSEEN_DIM_FAMILIES: tuple[SystemFamily, ...] = (
    "rigid_osc_5d",
    "iso_osc_8d",
)

# Genuinely held-out unseen dynamical families (never included in default training families)
HELD_OUT_FAMILIES: tuple[SystemFamily, ...] = (
    "lotka_volterra_2d",
    "lorenz_3d",
    "osc_incomm_6d",
    *UNSEEN_DIM_FAMILIES,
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
    is_dissipative: bool = False
    true_invariant_count: int | None = None

    @property
    def attractor_codimension(self) -> int:
        """Geometric codimension D - d_int (applies to both conservative manifolds and strange attractors)."""
        return max(0, self.ambient_dim - self.true_intrinsic_dim)

    @property
    def expected_invariant_count(self) -> int:
        """
        Number of independent conserved first integrals. Strictly 0 for dissipative
        strange attractors (e.g. Rossler, Lorenz), separating attractor codimension
        from conservative invariant_count_gap.
        """
        if self.true_invariant_count is not None:
            return max(0, int(self.true_invariant_count))
        if self.is_dissipative:
            return 0
        return self.attractor_codimension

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
