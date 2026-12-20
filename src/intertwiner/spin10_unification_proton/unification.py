from __future__ import annotations

import functools
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .models import (
    M_PLANCK_RED_GEV,
    M_Z_GEV,
    GaugeGroupBetaSystem,
    IntermediateChain,
    ProductMultiplet,
    _safe_alpha_inv,
    build_intermediate_beta_system,
    build_sm_gauge_beta_system,
)

logger = logging.getLogger(__name__)

# =============================================================================
# 2. Exact 2-Loop Two-Stage Unification Solver (MS-bar Matching + 3x3 Newton)
# =============================================================================

@dataclass(frozen=True)
class TwoStageUnificationResult:
    chain: IntermediateChain
    complex_bidoublet: bool
    loop_order: Literal[1, 2]
    include_msbar_matching: bool
    converged: bool
    residual_norm: float
    log10_m_i_gev: float
    log10_m_gut_gev: float
    m_i_gev: float
    m_gut_gev: float
    alpha_gut_inv: float
    alpha_gut: float
    g_gut: float
    # Intermediate gauge couplings at M_I^+ and matched SM couplings at M_I^- and M_Z
    alpha_inv_at_mi_above: dict[str, float]
    alpha_inv_at_mi_below_sm: tuple[float, float, float]
    alpha_inv_at_mz_pred: tuple[float, float, float]
    g_sm_at_mi: tuple[float, float, float]
    intermediate_beta_system: GaugeGroupBetaSystem
    is_hierarchy_physical: bool  # M_Z < M_I < M_GUT < M_Pl_red and alpha_GUT_inv > 1
    threshold_shifts_gut: tuple[float, ...] | None = None
    threshold_shifts_mi: tuple[float, ...] | None = None

def _integrate_alpha_inv_2loop(
    alpha_inv_0: np.ndarray,
    t0: float,
    t1: float,
    b: np.ndarray,
    B: np.ndarray,
    *,
    loop_order: Literal[1, 2] = 2,
    n_steps: int = 80,
) -> np.ndarray:
    """
    Integrate d(alpha_a^-1)/dt = -b_a/(2*pi) - sum_k B_{ak}/(8*pi^2 * alpha_k^-1)
    from t0 = ln(mu0) to t1 = ln(mu1) in FP64 via classic RK4.
    """
    if loop_order == 1:
        one_loop: np.ndarray = alpha_inv_0 - (b / (2.0 * math.pi)) * (t1 - t0)
        return one_loop

    c1 = -b / (2.0 * math.pi)
    c2 = -B / (8.0 * (math.pi ** 2))
    h = (t1 - t0) / max(1, n_steps)
    y: np.ndarray = alpha_inv_0.astype(np.float64).copy()

    def _rhs(vec: np.ndarray) -> np.ndarray:
        # Sign-preserving floor: a Landau-pole crossing (alpha_inv < 0) must not flip sign.
        safe = _safe_alpha_inv(vec)
        # Explicit annotation: mypy >= 2.5 infers Any for scalar/ndarray division and @ on
        # unparameterized ndarray; the annotation restores the declared return type.
        result: np.ndarray = c1 + c2 @ (1.0 / safe)
        return result

    for _ in range(max(1, n_steps)):
        k1 = _rhs(y)
        k2 = _rhs(y + 0.5 * h * k1)
        k3 = _rhs(y + 0.5 * h * k2)
        k4 = _rhs(y + h * k3)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y

def _match_gut_to_intermediate(
    chain: IntermediateChain,
    alpha_gut_inv: float,
    *,
    include_msbar_matching: bool = True,
    threshold_shifts_gut: Sequence[float] | None = None,
) -> np.ndarray:
    """SO(10) -> G_int exact 1-loop MS-bar matching: alpha_a^-1 = alpha_U^-1 - (8 - C2_a)/(12*pi)."""
    c_ms = 1.0 / (12.0 * math.pi) if include_msbar_matching else 0.0
    if chain in ("PS_422", "PS_422D"):
        # (SU4_C, SU2_L, SU2_R): 8 - (4, 2, 2) = (4, 6, 6)
        out = alpha_gut_inv - c_ms * np.array([4.0, 6.0, 6.0], dtype=np.float64)
    else:
        # (SU3_C, SU2_L, SU2_R, U1_BL): 8 - (3, 2, 2, 0) = (5, 6, 6, 8)
        out = alpha_gut_inv - c_ms * np.array([5.0, 6.0, 6.0, 8.0], dtype=np.float64)

    if threshold_shifts_gut is not None:
        out = out + np.asarray(threshold_shifts_gut, dtype=np.float64)
    return out

def _match_intermediate_to_sm(
    chain: IntermediateChain,
    alpha_inv_int: np.ndarray,
    *,
    include_msbar_matching: bool = True,
    threshold_shifts_mi: Sequence[float] | None = None,
) -> np.ndarray:
    """
    G_int -> SM (U1_Y_GUT, SU2_L, SU3_C) exact 1-loop MS-bar matching:
      - PS_422 / PS_422D:
          a1^-1 = (3/5) a2R^-1 + (2/5) a4C^-1 - (14/5)/(12*pi)
          a2^-1 = a2L^-1
          a3^-1 = a4C^-1 - 1/(12*pi)
      - LR_3221 / LR_3221D:
          a1^-1 = (3/5) a2R^-1 + (2/5) aBL^-1 - (6/5)/(12*pi)
          a2^-1 = a2L^-1
          a3^-1 = a3^-1
    """
    c_ms = 1.0 / (12.0 * math.pi) if include_msbar_matching else 0.0
    if chain in ("PS_422", "PS_422D"):
        a4, a2L, a2R = float(alpha_inv_int[0]), float(alpha_inv_int[1]), float(alpha_inv_int[2])
        sm = np.array([
            0.6 * a2R + 0.4 * a4 - (14.0 / 5.0) * c_ms,
            a2L,
            a4 - 1.0 * c_ms,
        ], dtype=np.float64)
    else:
        a3, a2L, a2R, aBL = (
            float(alpha_inv_int[0]),
            float(alpha_inv_int[1]),
            float(alpha_inv_int[2]),
            float(alpha_inv_int[3]),
        )
        sm = np.array([
            0.6 * a2R + 0.4 * aBL - (6.0 / 5.0) * c_ms,
            a2L,
            a3,
        ], dtype=np.float64)

    if threshold_shifts_mi is not None:
        sm = sm + np.asarray(threshold_shifts_mi, dtype=np.float64)
    return sm

def _solve_1loop_analytic_seed(
    chain: IntermediateChain,
    b_sm: np.ndarray,
    b_int: np.ndarray,
    alpha_inv_mz_target: np.ndarray,
) -> np.ndarray:
    """Exact closed-form 1-loop solution for (log10_MI, log10_MGUT, alpha_GUT_inv)."""
    ln10_2pi = math.log(10.0) / (2.0 * math.pi)
    # Effective intermediate slopes projected onto SM (a1, a2, a3)
    if chain in ("PS_422", "PS_422D"):
        b_eff = np.array([0.6 * b_int[2] + 0.4 * b_int[0], b_int[1], b_int[0]], dtype=np.float64)
    else:
        b_eff = np.array([0.6 * b_int[2] + 0.4 * b_int[3], b_int[1], b_int[0]], dtype=np.float64)

    # alpha_inv_mz = alpha_U_inv + ln10_2pi * [ b_sm * d_I + b_eff * d_U ]
    # where d_I = log10(M_I / M_Z), d_U = log10(M_GUT / M_I)
    A = np.column_stack([ln10_2pi * b_sm, ln10_2pi * b_eff, np.ones(3, dtype=np.float64)])
    try:
        sol = np.linalg.solve(A, alpha_inv_mz_target)
        d_I, d_U, aU_inv = float(sol[0]), float(sol[1]), float(sol[2])
        log10_mz = math.log10(M_Z_GEV)
        return np.array([log10_mz + d_I, log10_mz + d_I + d_U, aU_inv], dtype=np.float64)
    except np.linalg.LinAlgError as exc:
        logger.debug("1-loop analytic unification seed failed (%s); using fallback seed.", exc)
        return np.array([11.0, 16.0, 44.0], dtype=np.float64)

@functools.lru_cache(maxsize=1)
def _cached_sm_beta_system() -> GaugeGroupBetaSystem:
    return build_sm_gauge_beta_system()


@functools.lru_cache(maxsize=32)
def _cached_intermediate_beta_system(
    chain: IntermediateChain,
    complex_bidoublet: bool,
    include_sigma_15_2_2: bool,
    extra_scalars: tuple[ProductMultiplet, ...],
) -> GaugeGroupBetaSystem:
    return build_intermediate_beta_system(
        chain,
        complex_bidoublet=complex_bidoublet,
        include_sigma_15_2_2=include_sigma_15_2_2,
        extra_scalars=extra_scalars,
    )


def _solve_two_stage_unification_impl(
    chain: IntermediateChain,
    *,
    complex_bidoublet: bool,
    include_sigma_15_2_2: bool,
    g_mz: tuple[float, float, float],
    loop_order: Literal[1, 2],
    include_msbar_matching: bool,
    threshold_shifts_gut: tuple[float, ...] | None,
    threshold_shifts_mi: tuple[float, ...] | None,
    yuk_shift: np.ndarray | None,
    extra_scalars: tuple[ProductMultiplet, ...],
    initial_guess: tuple[float, float, float] | None,
    max_newton_iters: int,
    tol: float,
) -> TwoStageUnificationResult:
    if (not math.isfinite(tol)) or tol <= 0.0:
        raise ValueError(f"Unification tolerance must be finite and positive, got {tol!r}.")
    sm_sys = _cached_sm_beta_system()
    int_sys = _cached_intermediate_beta_system(
        chain,
        complex_bidoublet,
        include_sigma_15_2_2,
        extra_scalars,
    )
    b_sm, B_sm = sm_sys.b_np, sm_sys.B_np
    b_int, B_int = int_sys.b_np, int_sys.B_np

    alpha_inv_mz_tgt = np.array(
        [(4.0 * math.pi) / (g * g) for g in g_mz], dtype=np.float64
    )
    t_mz = math.log(M_Z_GEV)

    def _forward(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t_i = float(x[0]) * math.log(10.0)
        t_gut = float(x[1]) * math.log(10.0)
        a_gut_inv = float(x[2])

        a_int_gut = _match_gut_to_intermediate(
            chain,
            a_gut_inv,
            include_msbar_matching=include_msbar_matching,
            threshold_shifts_gut=threshold_shifts_gut,
        )
        a_int_mi = _integrate_alpha_inv_2loop(
            a_int_gut, t_gut, t_i, b_int, B_int, loop_order=loop_order, n_steps=64
        )
        a_sm_mi = _match_intermediate_to_sm(
            chain,
            a_int_mi,
            include_msbar_matching=include_msbar_matching,
            threshold_shifts_mi=threshold_shifts_mi,
        )
        a_sm_mz = _integrate_alpha_inv_2loop(
            a_sm_mi, t_i, t_mz, b_sm, B_sm, loop_order=loop_order, n_steps=64
        )
        if yuk_shift is not None:
            a_sm_mz = a_sm_mz + yuk_shift
        return a_sm_mz, a_int_mi, a_sm_mi

    if (
        initial_guess is not None
        and len(initial_guess) == 3
        and all(math.isfinite(v) for v in initial_guess)
        and initial_guess[2] > 2.0
        and -2.0 < initial_guess[0] < 22.0
        and 2.0 < initial_guess[1] < 24.0
    ):
        x = np.array(initial_guess, dtype=np.float64)
    else:
        x = _solve_1loop_analytic_seed(chain, b_sm, b_int, alpha_inv_mz_tgt)
    eps_jac = 1e-6
    res_norm = float("inf")

    for _ in range(max_newton_iters):
        pred, _, _ = _forward(x)
        r = pred - alpha_inv_mz_tgt
        res_norm = float(np.linalg.norm(r))
        if res_norm < tol:
            break

        J = np.empty((3, 3), dtype=np.float64)
        for col in range(3):
            dx = np.zeros(3, dtype=np.float64)
            dx[col] = eps_jac
            p_plus, _, _ = _forward(x + dx)
            p_minus, _, _ = _forward(x - dx)
            J[:, col] = (p_plus - p_minus) / (2.0 * eps_jac)

        try:
            step = np.linalg.solve(J, -r)
        except np.linalg.LinAlgError:
            break

        # Backtracking line search for global Newton stability
        lam = 1.0
        accepted = False
        while lam >= 1.0 / 64.0:
            x_try = x + lam * step
            if x_try[2] > 2.0 and -2.0 < x_try[0] < 22.0 and 2.0 < x_try[1] < 24.0:
                p_try, _, _ = _forward(x_try)
                if float(np.linalg.norm(p_try - alpha_inv_mz_tgt)) < res_norm:
                    x = x_try
                    accepted = True
                    break
            lam *= 0.5
        if not accepted:
            break

    a_sm_mz, a_int_mi, a_sm_mi = _forward(x)
    res_norm = float(np.linalg.norm(a_sm_mz - alpha_inv_mz_tgt))
    log10_mi, log10_mgut, alpha_gut_inv = float(x[0]), float(x[1]), float(x[2])
    m_i = 10.0 ** log10_mi
    m_gut = 10.0 ** log10_mgut
    alpha_gut = 1.0 / max(alpha_gut_inv, 1e-12)
    g_gut = math.sqrt(4.0 * math.pi * alpha_gut)

    g_sm_mi = tuple(
        math.sqrt(4.0 * math.pi / max(float(a), 1e-12)) for a in a_sm_mi
    )
    couplings_pos = bool(
        np.all(np.isfinite(a_int_mi))
        and np.all(a_int_mi > 0.0)
        and np.all(np.isfinite(a_sm_mi))
        and np.all(a_sm_mi > 0.0)
        and np.all(np.isfinite(a_sm_mz))
        and np.all(a_sm_mz > 0.0)
    )
    converged = math.isfinite(res_norm) and (res_norm < tol)
    is_phys = (
        math.isfinite(m_i)
        and math.isfinite(m_gut)
        and M_Z_GEV < m_i < m_gut < M_PLANCK_RED_GEV
        and alpha_gut_inv > 1.0
        and couplings_pos
        and converged
    )

    return TwoStageUnificationResult(
        chain=chain,
        complex_bidoublet=complex_bidoublet,
        loop_order=loop_order,
        include_msbar_matching=include_msbar_matching,
        converged=converged,
        residual_norm=res_norm,
        log10_m_i_gev=log10_mi,
        log10_m_gut_gev=log10_mgut,
        m_i_gev=m_i,
        m_gut_gev=m_gut,
        alpha_gut_inv=alpha_gut_inv,
        alpha_gut=alpha_gut,
        g_gut=g_gut,
        alpha_inv_at_mi_above={
            fac.name: float(a_int_mi[idx]) for idx, fac in enumerate(int_sys.factors)
        },
        alpha_inv_at_mi_below_sm=(float(a_sm_mi[0]), float(a_sm_mi[1]), float(a_sm_mi[2])),
        alpha_inv_at_mz_pred=(float(a_sm_mz[0]), float(a_sm_mz[1]), float(a_sm_mz[2])),
        g_sm_at_mi=(g_sm_mi[0], g_sm_mi[1], g_sm_mi[2]),
        intermediate_beta_system=int_sys,
        is_hierarchy_physical=is_phys,
        threshold_shifts_gut=threshold_shifts_gut,
        threshold_shifts_mi=threshold_shifts_mi,
    )


@functools.lru_cache(maxsize=64)
def _cached_pure_gauge_unification(
    chain: IntermediateChain,
    complex_bidoublet: bool,
    include_sigma_15_2_2: bool,
    g_mz: tuple[float, float, float],
    loop_order: Literal[1, 2],
    include_msbar_matching: bool,
    threshold_shifts_gut: tuple[float, ...] | None,
    threshold_shifts_mi: tuple[float, ...] | None,
    extra_scalars: tuple[ProductMultiplet, ...],
    max_newton_iters: int,
    tol: float,
) -> TwoStageUnificationResult:
    return _solve_two_stage_unification_impl(
        chain,
        complex_bidoublet=complex_bidoublet,
        include_sigma_15_2_2=include_sigma_15_2_2,
        g_mz=g_mz,
        loop_order=loop_order,
        include_msbar_matching=include_msbar_matching,
        threshold_shifts_gut=threshold_shifts_gut,
        threshold_shifts_mi=threshold_shifts_mi,
        yuk_shift=None,
        extra_scalars=extra_scalars,
        initial_guess=None,
        max_newton_iters=max_newton_iters,
        tol=tol,
    )


def solve_two_stage_unification(
    chain: IntermediateChain = "PS_422",
    *,
    complex_bidoublet: bool = True,
    include_sigma_15_2_2: bool = False,
    g_mz: tuple[float, float, float] = (0.461425, 0.65184, 1.2143),
    loop_order: Literal[1, 2] = 2,
    include_msbar_matching: bool = True,
    threshold_shifts_gut: Sequence[float] | None = None,
    threshold_shifts_mi: Sequence[float] | None = None,
    sm_yukawa_alpha_inv_shift: Sequence[float] | None = None,
    extra_scalars: Sequence[ProductMultiplet] = (),
    initial_guess: tuple[float, float, float] | None = None,
    max_newton_iters: int = 25,
    tol: float = 1e-11,
) -> TwoStageUnificationResult:
    """
    Solve exact 1-loop or 2-loop two-stage Spin(10) gauge unification:
        Spin(10) --(M_GUT)--> G_int --(M_I)--> SM --(M_Z)--> g_mz
    via damped 3x3 Newton-Raphson in (log10 M_I, log10 M_GUT, alpha_GUT^-1).

    Pure-gauge solves (``sm_yukawa_alpha_inv_shift is None`` and ``initial_guess is None``)
    are memoized via a bounded LRU cache; Yukawa-coupled solves accept ``initial_guess``
    for warm-starting while enforcing the exact Newton residual ``tol``.
    """
    if any((not math.isfinite(g)) or g <= 0.0 for g in g_mz):
        raise ValueError(f"g_mz entries must be finite and positive, got {g_mz!r}.")
    g_mz_t = (float(g_mz[0]), float(g_mz[1]), float(g_mz[2]))
    ts_gut = tuple(float(v) for v in threshold_shifts_gut) if threshold_shifts_gut is not None else None
    ts_mi = tuple(float(v) for v in threshold_shifts_mi) if threshold_shifts_mi is not None else None
    extra_t = tuple(extra_scalars)

    if sm_yukawa_alpha_inv_shift is None and initial_guess is None:
        return _cached_pure_gauge_unification(
            chain,
            complex_bidoublet,
            include_sigma_15_2_2,
            g_mz_t,
            loop_order,
            include_msbar_matching,
            ts_gut,
            ts_mi,
            extra_t,
            max_newton_iters,
            tol,
        )

    yuk_shift: np.ndarray | None = None
    if sm_yukawa_alpha_inv_shift is not None:
        yuk_shift = np.asarray(sm_yukawa_alpha_inv_shift, dtype=np.float64)
        if yuk_shift.shape != (3,) or not np.all(np.isfinite(yuk_shift)):
            raise ValueError(
                f"sm_yukawa_alpha_inv_shift must be 3 finite floats, got {sm_yukawa_alpha_inv_shift!r}."
            )
    return _solve_two_stage_unification_impl(
        chain,
        complex_bidoublet=complex_bidoublet,
        include_sigma_15_2_2=include_sigma_15_2_2,
        g_mz=g_mz_t,
        loop_order=loop_order,
        include_msbar_matching=include_msbar_matching,
        threshold_shifts_gut=ts_gut,
        threshold_shifts_mi=ts_mi,
        yuk_shift=yuk_shift,
        extra_scalars=extra_t,
        initial_guess=initial_guess,
        max_newton_iters=max_newton_iters,
        tol=tol,
    )
