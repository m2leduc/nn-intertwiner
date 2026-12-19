"""Thermal and zero-abundance evolution through N1 decay and late washout."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

try:
    from scipy.linalg import expm as _scipy_expm
    from scipy.special import kn as _scipy_kn
except ImportError:
    _scipy_expm = None
    _scipy_kn = None

from .constants import InitialAbundance, equilibrium_neutrino_mass_ev

# Precomputed quadrature grid for pure-NumPy K_1(z), K_2(z) fallback (accuracy < 1e-13 for z >= 0.05)
_BESSEL_T_GRID = np.linspace(0.0, 9.0, 145, dtype=np.float64)
_BESSEL_COSH_T = np.cosh(_BESSEL_T_GRID)
_BESSEL_COSH_2T = np.cosh(2.0 * _BESSEL_T_GRID)
_BESSEL_DT = float(_BESSEL_T_GRID[1] - _BESSEL_T_GRID[0])
_BDP_OMEGA = 0.186  # Buchmuller-Di Bari-Plumacher (2005) Eq. (2.11) Delta L = 2 washout constant
_LATE_Z = 85.0  # Beyond this point the rate model neglects equilibrium and inverse decays.


def _bessel_k1_k2(z: float) -> tuple[float, float]:
    """Evaluate modified Bessel functions K_1(z), K_2(z) using SciPy or super-exponential trapezoid."""
    if _scipy_kn is not None:
        return float(_scipy_kn(1, z)), float(_scipy_kn(2, z))
    w = np.exp(-z * _BESSEL_COSH_T)
    f1 = w * _BESSEL_COSH_T
    f2 = w * _BESSEL_COSH_2T
    k1 = _BESSEL_DT * (0.5 * f1[0] + float(np.sum(f1[1:-1])) + 0.5 * f1[-1])
    k2 = _BESSEL_DT * (0.5 * f2[0] + float(np.sum(f2[1:-1])) + 0.5 * f2[-1])
    return k1, k2


def _matrix_expm(mat: np.ndarray) -> np.ndarray:
    if _scipy_expm is not None:
        return np.asarray(_scipy_expm(mat), dtype=np.float64)
    norm = float(np.linalg.norm(mat, ord=np.inf))
    s = max(0, int(math.ceil(math.log2(max(norm, 1e-12)))) + 2)
    A = mat / (2.0 ** s)
    n = A.shape[0]
    I_n = np.eye(n, dtype=np.float64)
    A2 = A @ A
    A3 = A2 @ A
    A4 = A2 @ A2
    U = A + (1.0 / 6.0) * A3
    V = I_n + 0.5 * A2 + (1.0 / 24.0) * A4
    R = np.linalg.solve(V - U, V + U)
    for _ in range(s):
        R = R @ R
    return np.asarray(R, dtype=np.float64)


def _washout_amplitude(
    mass_gev: float | None, light_ev: Sequence[float] | None, v_ew_gev: float
) -> float:
    if mass_gev is None or light_ev is None or len(light_ev) == 0:
        return 0.0
    if not math.isfinite(mass_gev) or mass_gev <= 0 or not math.isfinite(v_ew_gev) or v_ew_gev <= 0:
        raise ValueError("Delta L = 2 washout requires finite positive M_1 and electroweak scale.")
    if any(not math.isfinite(m) or m < 0 for m in light_ev):
        raise ValueError("Light neutrino masses must be finite and nonnegative.")
    try:
        m_bar_sq_gev2 = sum((float(m) * 1e-9) ** 2 for m in light_ev)
        m_star_gev = equilibrium_neutrino_mass_ev(v_ew_gev=v_ew_gev) * 1e-9
        amplitude = _BDP_OMEGA * mass_gev * m_bar_sq_gev2 / (v_ew_gev**2 * m_star_gev)
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError("Unrepresentable Delta L = 2 washout amplitude.") from exc
    if not math.isfinite(amplitude):
        raise ValueError("Non-finite Delta L = 2 washout amplitude.")
    return amplitude


def _rates(z: float, k: float, c_scatt: float, dl2_amp: float) -> tuple[float, float, float, float]:
    # Reciprocal forms keep z**2 and z**4 out of the large-z limit.
    denom = z + 1.0 / z
    dl2_rate = (dl2_amp / denom) / denom
    if z > _LATE_Z:
        s_rate = 4.0 * c_scatt * k / z / (z + 4.0 / z)
        return 0.0, k * (z - 1.5) + s_rate, 0.0, dl2_rate
    s_rate = c_scatt * k / (1.0 + 0.25 * z * z)
    k1, k2 = _bessel_k1_k2(z)
    n_eq = 0.5 * z * z * k2
    decay = k * z * (k1 / k2)
    w_id = 0.25 * k * z**3 * k1
    return n_eq, decay + s_rate, w_id + 0.5 * n_eq * s_rate, dl2_rate


def _integrate_decays(
    grid: np.ndarray, eps: np.ndarray, k: float, w_id_base: np.ndarray, w_dl2_base: np.ndarray,
    c_scatt: float, dl2_amp: float, initial_eq: float, zero_initial: bool,
) -> tuple[np.ndarray, float]:
    n = 0.0 if zero_initial else initial_eq
    asymmetry = np.zeros_like(eps, dtype=np.float64)
    identity = np.eye(len(eps))
    n_eq_a = initial_eq
    for ua, ub in zip(grid[:-1], grid[1:], strict=True):
        z_a = math.exp(ua)
        z_m = math.exp(0.5 * (ua + ub))
        z_b = math.exp(ub)
        dz = z_b - z_a
        n_eq_m, decay, w_id, w_dl2 = _rates(z_m, k, c_scatt, dl2_amp)
        n_eq_b = _rates(z_b, k, c_scatt, dl2_amp)[0]
        depth = decay * dz
        if not math.isfinite(depth):
            raise ValueError("Non-finite Boltzmann decay depth.")
        if depth > 1e-6:
            # Exact step for a linearly interpolated equilibrium abundance.
            fraction = -math.expm1(-depth)
            n_next = n_eq_b + (n - n_eq_a) * math.exp(-depth) - (n_eq_b - n_eq_a) * (fraction / depth)
        else:
            n_next = n - depth * (n - n_eq_m)

        washout = (w_id * dz) * w_id_base + (w_dl2 * dz) * w_dl2_base
        # Crank-Nicolson at small optical depth, backward Euler for stiff washout.
        theta = 1.0 if np.linalg.norm(washout, ord=2) > 2.0 else 0.5
        if zero_initial:
            # Evolve Q = Delta - eps N, so Q' = -W (Q + eps N). This avoids
            # cancelling O(K) production and decay to recover an O(K^2) signal.
            n_sample = theta * n_next + (1.0 - theta) * n
            source = -(washout @ eps) * n_sample
        else:
            source = eps * (n_next - n)
        rhs = (identity - (1.0 - theta) * washout) @ asymmetry + source
        asymmetry = np.linalg.solve(identity + theta * washout, rhs)
        n, n_eq_a = n_next, n_eq_b
    return asymmetry, n


def _solve_flavored_boltzmann_ode(
    eps_v: np.ndarray,
    K_v: np.ndarray,
    C_mat: np.ndarray,
    *,
    initial_abundance: InitialAbundance = "thermal",
    z_min: float = 0.05,
    n_steps: int = 320,
    M_1_gev: float | None = None,
    m_nu_light_ev: Sequence[float] | None = None,
    v_ew_gev: float = 174.104,
    include_scatterings: bool = True,
    c_scattering_dl1: float = 0.20,
) -> tuple[np.ndarray, float]:
    """
    Integrate the coupled flavored leptogenesis Boltzmann equations in log-z:
      dN_N1 / dz        = -(D(z) + S(z)) * (N_N1 - N_N1^eq(z))
      dN_{Delta_a} / dz = -eps_a * (D(z) + S(z)) * (N_N1 - N_N1^eq(z))
                          - sum_b [P_a * (W_ID(z) + W_S(z)) + Delta_W_a(z)] * C_{ab} * N_{Delta_b}
    Includes Giudice et al. (2004) Delta L = 1 top/gauge scatterings (S, W_S) and
    Buchmuller-Di Bari-Plumacher (2005) RIS-subtracted Delta L = 2 washout Delta_W(z).
    """
    if initial_abundance not in ("thermal", "zero"):
        raise ValueError("Expected thermal or zero initial abundance.")
    if not math.isfinite(z_min) or z_min <= 0 or not isinstance(n_steps, (int, np.integer)) or n_steps < 1:
        raise ValueError("Boltzmann grid requires finite positive z_min and positive n_steps.")
    n_f = eps_v.size
    if not n_f or eps_v.shape != (n_f,) or K_v.shape != (n_f,) or C_mat.shape != (n_f, n_f):
        raise ValueError("Inconsistent Boltzmann flavor dimensions.")
    if not np.isfinite(eps_v).all() or not np.isfinite(C_mat).all():
        raise ValueError("Non-finite CP asymmetry or spectator matrix.")
    k = float(np.sum(K_v))
    if not math.isfinite(k) or np.any(K_v < 0):
        raise ValueError("Washout parameters must be finite and nonnegative.")
    c_scatt = float(c_scattering_dl1) if include_scatterings else 0.0
    if not math.isfinite(c_scatt) or c_scatt < 0:
        raise ValueError("Scattering coefficient must be finite and nonnegative.")
    dl2_amp = _washout_amplitude(M_1_gev, m_nu_light_ev, v_ew_gev)
    zero_initial = initial_abundance == "zero"
    initial_eq = 0.5 * z_min * z_min * _bessel_k1_k2(z_min)[1] if z_min <= _LATE_Z else 0.0
    if not math.isfinite(initial_eq):
        raise ValueError("Non-finite equilibrium abundance at z_min.")
    if k == 0.0:
        # Exactly decoupled N1 never decays or sources an asymmetry.
        return np.zeros(n_f), 0.0 if zero_initial else initial_eq

    # D ~ K z, so z = 12 / sqrt(K) spans about 72 decay optical depths.
    # A fixed upper cutoff leaves most of a thermal population at small K.
    z_max = max(55.0, 20.0 + 6.0 * math.log1p(k), 12.0 / math.sqrt(k))
    if z_min >= z_max:
        raise ValueError("Boltzmann grid requires z_min below the decay endpoint.")
    if dl2_amp > 0.0:
        z_max = max(z_max, _LATE_Z)
    lo, hi = math.log(z_min), math.log(z_max)
    # Preserve resolution per log interval even for very long decay times.
    steps = max(80, min(n_steps, 2400), 1 + math.ceil(80.0 * (hi - lo)))
    grid = np.linspace(lo, hi, steps)
    w_id_base = np.diag(K_v / k) @ C_mat
    w_dl2_base = C_mat / n_f
    asymmetry, remaining = _integrate_decays(
        grid, eps_v, k, w_id_base, w_dl2_base, c_scatt, dl2_amp, initial_eq, zero_initial
    )
    # Bound the unintegrated source per flavor by |eps_a| times this abundance.
    if not 0.0 <= remaining <= 1e-18:
        raise ValueError(f"Boltzmann decay did not converge: remaining N1 = {remaining!r}.")

    # With N1 exhausted, Q = Delta. Only Delta L = 2 washout remains.
    # Its matrix is constant times z^2/(1+z^2)^2, so integrate to infinity exactly.
    if dl2_amp > 0.0:
        tail = 0.5 * (math.atan(1.0 / z_max) + 1.0 / (z_max + 1.0 / z_max))
        asymmetry = _matrix_expm(-dl2_amp * tail * w_dl2_base) @ asymmetry
    if not np.isfinite(asymmetry).all():
        raise ValueError("Non-finite final Boltzmann asymmetry.")
    return asymmetry, remaining
