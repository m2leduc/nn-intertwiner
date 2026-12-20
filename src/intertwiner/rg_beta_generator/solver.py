from __future__ import annotations

import itertools
import logging
import math
import warnings
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any, Literal

from intertwiner._shared import attach_ivp_event_attrs
from intertwiner.blackboard_ast import (
    ExactRational,
)
from intertwiner.gap_sla_branching import (
    invert_rational_matrix,
)
from intertwiner.gap_sla_chain import (
    matvec_q,
)

from .kinetic_mixing import simulate_rg_trajectories_kinetic_mixing
from .models import FixedPointCandidate, JetSpaceSample, RGFlowSample, RGSystemSpec

logger = logging.getLogger(__name__)


class SingularMatrixError(ValueError):
    """Raised when an exact rational beta submatrix is singular / degenerate."""

# =============================================================================
# 4. Exact Rational 2-Loop Fixed-Point Solver (Banks-Zaks / IR Attractors)
# =============================================================================

def _classify_fixed_point_stability(
    subset: Sequence[str],
    sol: Sequence[Fraction],
    sub_B: Sequence[Sequence[Fraction]],
    all_pos: bool,
    *,
    inactive_b_eff: Sequence[Fraction] = (),
) -> tuple[
    list[float],
    Literal["IR_ATTRACTIVE", "UV_ATTRACTIVE", "SADDLE", "MARGINAL", "UNPHYSICAL"],
]:
    """
    Compute real parts of eigenvalues of the active-subspace 2-loop Jacobian
    J_ij = d(beta_i)/d(a_j)|_{a*} = 2 (a_i*)^2 B_ij and classify full-space stability
    including inactive couplings' effective 1-loop slopes b_k^eff = b_k + sum_j B_kj a_j*
    (for t = ln(mu): Re(lambda), b_k^eff > 0 => IR-attractive; < 0 => UV-attractive).
    """
    m = len(subset)
    J = [
        [2.0 * (float(sol[i]) ** 2) * float(sub_B[i][j]) for j in range(m)]
        for i in range(m)
    ]
    if m == 1:
        eig_reals = [J[0][0]]
        if not all_pos:
            return eig_reals, "UNPHYSICAL"
        exact_j = Fraction(2, 1) * (sol[0] ** 2) * sub_B[0][0]
        has_ir = exact_j > 0
        has_uv = exact_j < 0
        has_zero = exact_j == 0
    else:
        import numpy as np

        eigs = np.linalg.eigvals(np.array(J, dtype=np.float64))
        eig_reals = sorted(float(ev.real) for ev in eigs)
        if not all_pos:
            return eig_reals, "UNPHYSICAL"
        max_eig = max(abs(x) for x in eig_reals)
        tol = 1e-12 * max_eig if max_eig > 0.0 else 0.0
        has_ir = any(x > tol for x in eig_reals)
        has_uv = any(x < -tol for x in eig_reals)
        has_zero = any(abs(x) <= tol for x in eig_reals)

    for b_k in inactive_b_eff:
        if b_k > 0:
            has_ir = True
        elif b_k < 0:
            has_uv = True
        else:
            has_zero = True

    if has_ir and has_uv:
        return eig_reals, "SADDLE"
    if has_zero:
        return eig_reals, "MARGINAL"
    if has_ir:
        return eig_reals, "IR_ATTRACTIVE"
    if has_uv:
        return eig_reals, "UV_ATTRACTIVE"
    return eig_reals, "MARGINAL"


def find_exact_2loop_fixed_points(
    rg: RGSystemSpec,
    *,
    allow_diagonal_approximation: bool = False,
    perturbative_alpha_max: float = 1.0,
) -> list[FixedPointCandidate]:
    """
    Enumerate all non-trivial pure-gauge / zero-Yukawa 2-loop fixed points solving
    B_S a_S^* = -b_S over every non-empty active coupling subset S (setting couplings
    outside S to 0), including physical U(1) 1/sqrt(k_alpha) rescaling, perturbativity
    screening (alpha_i^* = 4*pi*a_i^* < perturbative_alpha_max and g_i^* < sqrt(4*pi*alpha_max)),
    and active-subspace Jacobian eigenvalue stability classification.
    """
    if rg.has_kinetic_mixing and not allow_diagonal_approximation:
        raise NotImplementedError(
            f"Stage '{rg.stage_name}' has nonzero 1-loop U(1) kinetic mixing "
            f"({rg.kinetic_mixing_1loop}); solving diagonal 2-loop fixed-point equations "
            "is invalid without the full matrix-coupling beta system. "
            "Pass allow_diagonal_approximation=True to explicitly force the diagonal approximation."
        )
    if (not math.isfinite(perturbative_alpha_max)) or perturbative_alpha_max <= 0.0:
        raise ValueError(
            f"perturbative_alpha_max must be finite and positive, got {perturbative_alpha_max!r}."
        )
    names = rg.coupling_names
    if len(names) > 12:
        raise ValueError(
            f"find_exact_2loop_fixed_points refuses 2^{len(names)} subset enumeration (max 12 couplings)."
        )
    coupling_by_name = {c.name: c for c in rg.couplings}
    a_pert_max = perturbative_alpha_max / (4.0 * math.pi)
    g_pert_max = math.sqrt(4.0 * math.pi * perturbative_alpha_max)
    results: list[FixedPointCandidate] = []

    for r in range(1, len(names) + 1):
        for subset in itertools.combinations(names, r):
            sub_B = [[rg.two_loop_B[i][j] for j in subset] for i in subset]
            neg_b = [-rg.one_loop_b[i] for i in subset]
            try:
                inv_B = invert_rational_matrix(sub_B)
            except (SingularMatrixError, ValueError) as exc:
                logger.debug(
                    "Degenerate 2-loop beta submatrix for stage '%s' subset %s: %s",
                    rg.stage_name,
                    subset,
                    exc,
                )
                continue
            sol = matvec_q(inv_B, neg_b)
            a_star_map = {n: ExactRational(p=0, q=1) for n in names}
            g_star_map: dict[str, float | None] = {n: 0.0 for n in names}
            all_pos = True
            is_pert = True
            for n, val in zip(subset, sol, strict=True):
                if val <= 0:
                    all_pos = False
                    is_pert = False
                a_star_map[n] = ExactRational.from_fraction(val)
                if val > 0:
                    a_flt = float(val)
                    g_gut = math.sqrt(16.0 * (math.pi**2) * a_flt)
                    c_decl = coupling_by_name[n]
                    if c_decl.factor_kind == "u1" and c_decl.gut_normalization_k is not None:
                        k_val = float(c_decl.gut_normalization_k.to_fraction())
                        g_phys = g_gut / math.sqrt(k_val)
                    else:
                        g_phys = g_gut
                    g_star_map[n] = g_phys
                    if a_flt >= a_pert_max or g_phys >= g_pert_max:
                        is_pert = False
                else:
                    g_star_map[n] = None
            active_set = set(subset)
            inactive_b_eff = [
                rg.one_loop_b[k]
                + sum(
                    (rg.two_loop_B[k][j] * val for j, val in zip(subset, sol, strict=True)),
                    Fraction(0),
                )
                for k in names
                if k not in active_set
            ]
            eig_reals, stability = _classify_fixed_point_stability(
                subset, sol, sub_B, all_pos, inactive_b_eff=inactive_b_eff
            )
            results.append(
                FixedPointCandidate(
                    active_couplings=list(subset),
                    a_star=a_star_map,
                    g_star_approx=g_star_map,
                    is_physical_positive=all_pos,
                    is_perturbative=is_pert,
                    jacobian_eigenvalues_real=eig_reals,
                    stability=stability,
                )
            )
    return results

# =============================================================================
# 5. FP64 Trajectory Integrator + Exact Analytical Jet-Space Prolongation
# =============================================================================

def evaluate_beta_fp64(
    a_vec: Sequence[float],
    b_fp64: Sequence[float],
    B_fp64: Sequence[Sequence[float]],
    loop_order: Literal[1, 2],
) -> list[float]:
    n = len(a_vec)
    out = [0.0] * n
    for i in range(n):
        ai_sq = a_vec[i] * a_vec[i]
        val = 2.0 * b_fp64[i] * ai_sq
        if loop_order == 2:
            row = B_fp64[i]
            dot = 0.0
            for j in range(n):
                dot += row[j] * a_vec[j]
            val += 2.0 * ai_sq * dot
        out[i] = val
    return out

def compute_exact_jet_prolongation(
    a_vec: Sequence[float],
    b_fp64: Sequence[float],
    B_fp64: Sequence[Sequence[float]],
    *,
    jet_order: int = 3,
    loop_order: Literal[1, 2] = 2,
) -> list[list[float]]:
    """
    Compute exact FP64 jet derivatives d^r a_i / dt^r for r = 0..jet_order
    via recursive binomial Leibniz differentiation of the polynomial beta vector field.
    Zero finite-difference truncation error.
    """
    if jet_order < 0:
        raise ValueError(f"jet_order must be >= 0, got {jet_order}.")
    n = len(a_vec)
    jets: list[list[float]] = [[float(a_vec[i])] for i in range(n)]
    if jet_order == 0:
        return jets

    # Cache derivatives of a_i^2 at order m: sq_deriv[i][m] == d^m(a_i^2)/dt^m
    sq_deriv: list[list[float]] = [[] for _ in range(n)]

    for m in range(jet_order):
        # Compute d^m(a_i^2)/dt^m from jets[i][0..m]
        for i in range(n):
            acc = 0.0
            for r in range(m + 1):
                acc += math.comb(m, r) * jets[i][r] * jets[i][m - r]
            sq_deriv[i].append(acc)

        # Compute jets[i][m + 1] = d^m(da_i/dt)/dt^m
        for i in range(n):
            next_d = 2.0 * b_fp64[i] * sq_deriv[i][m]
            if loop_order == 2:
                row = B_fp64[i]
                for j in range(n):
                    coeff = row[j]
                    if coeff == 0.0:
                        continue
                    prod_m = 0.0
                    for r in range(m + 1):
                        prod_m += math.comb(m, r) * sq_deriv[i][r] * jets[j][m - r]
                    next_d += 2.0 * coeff * prod_m
            jets[i].append(next_d)

    return jets

def _rk4_integrate_fp64(
    y0: list[float],
    t_grid: Sequence[float],
    rhs: Callable[[list[float]], list[float]],
    substeps_per_interval: int = 16,
    blowup_cap: float = 1e2,
) -> tuple[list[tuple[float, list[float]]], bool]:
    """Dependency-free FP64 classical RK4 integrator with Landau-pole guard."""
    if substeps_per_interval <= 0:
        raise ValueError(f"substeps_per_interval must be >= 1, got {substeps_per_interval}.")
    y = list(y0)
    out: list[tuple[float, list[float]]] = [(float(t_grid[0]), list(y))]
    if any((not math.isfinite(v)) or abs(v) >= blowup_cap for v in y):
        return out, True
    hit_landau = False

    for idx in range(len(t_grid) - 1):
        t0, t1 = float(t_grid[idx]), float(t_grid[idx + 1])
        h = (t1 - t0) / substeps_per_interval
        diverged = False
        for _ in range(substeps_per_interval):
            k1 = rhs(y)
            k2 = rhs([y[i] + 0.5 * h * k1[i] for i in range(len(y))])
            k3 = rhs([y[i] + 0.5 * h * k2[i] for i in range(len(y))])
            k4 = rhs([y[i] + h * k3[i] for i in range(len(y))])
            y = [
                y[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
                for i in range(len(y))
            ]
            if any((not math.isfinite(v)) or abs(v) > blowup_cap for v in y):
                diverged = True
                break
        if diverged:
            hit_landau = True
            break
        out.append((t1, list(y)))
    return out, hit_landau

def simulate_rg_trajectories(
    rg: RGSystemSpec,
    initial_a: dict[str, float],
    t_span: tuple[float, float],
    *,
    num_points: int = 200,
    loop_order: Literal[1, 2] = 2,
    jet_order: int = 3,
    substeps_per_interval: int = 16,
    blowup_cap: float = 1e2,
    allow_diagonal_approximation: bool = False,
    raise_on_landau_pole: bool = True,  # fail closed by default: never silently truncate at a pole
) -> tuple[list[RGFlowSample], list[JetSpaceSample]]:
    """
    Integrate the 1-loop or pure-gauge 2-loop gauge RG system in FP64 (supports both
    UV->IR when t_span[1] < t_span[0] and IR->UV when t_span[1] > t_span[0]) and return:
      1. RGFlowSample list for DiscreteComplexSpec.rg_trajectory
      2. Exact analytical JetSpaceSample list for Jet-Space SINDy / AI Poincare

    Raises NotImplementedError if ``rg.has_kinetic_mixing`` is True unless
    ``allow_diagonal_approximation=True`` is explicitly passed.
    """
    if rg.has_kinetic_mixing and not allow_diagonal_approximation:
        if rg.u1_kinetic_mixing_tensors is not None and len(rg.u1_kinetic_mixing_tensors.u1_names) == 2:
            rg_km_samples, jet_km_samples, _ = simulate_rg_trajectories_kinetic_mixing(
                rg,
                initial_a,
                t_span,
                num_points=num_points,
                loop_order=loop_order,
                jet_order=jet_order,
                substeps_per_interval=substeps_per_interval,
                blowup_cap=blowup_cap,
                raise_on_landau_pole=raise_on_landau_pole,
            )
            return rg_km_samples, jet_km_samples
        raise NotImplementedError(
            f"Stage '{rg.stage_name}' has nonzero 1-loop U(1) kinetic mixing "
            f"({rg.kinetic_mixing_1loop}); integrating diagonal gauge beta equations "
            "is invalid without evolving the upper-triangular gauge-coupling matrix G "
            "(2x2 U1KineticMixingTensors required). "
            "Pass allow_diagonal_approximation=True to explicitly force the diagonal approximation."
        )
    if jet_order < 0:
        raise ValueError(f"jet_order must be >= 0, got {jet_order}.")
    if substeps_per_interval <= 0:
        raise ValueError(f"substeps_per_interval must be >= 1, got {substeps_per_interval}.")

    names = rg.coupling_names
    b_fp64 = [float(rg.one_loop_b[n]) for n in names]
    B_fp64 = [[float(rg.two_loop_B[i][j]) for j in names] for i in names]
    y0 = [float(initial_a[n]) for n in names]

    t_start, t_end = float(t_span[0]), float(t_span[1])
    if num_points < 2:
        raise ValueError("num_points must be >= 2.")
    dt = (t_end - t_start) / (num_points - 1)
    t_grid = [t_start + k * dt for k in range(num_points)]

    def rhs(y: list[float]) -> list[float]:
        return evaluate_beta_fp64(y, b_fp64, B_fp64, loop_order)

    # Prefer SciPy DOP853 if available; fall back to pure-Python FP64 RK4
    states: list[tuple[float, list[float]]]
    hit_landau = False
    landau_t: float | None = None
    if any((not math.isfinite(v)) or abs(v) >= blowup_cap for v in y0):
        states = [(t_start, list(y0))]
        hit_landau = True
        landau_t = t_start
    else:
        try:
            from scipy.integrate import solve_ivp

            def landau_event(_t: float, y: Any) -> float:
                return blowup_cap - max(abs(float(v)) for v in y)

            attach_ivp_event_attrs(landau_event, terminal=True, direction=-1)

            sol = solve_ivp(
                lambda _t, y: rhs([float(v) for v in y]),
                (t_start, t_end),
                y0,
                method="DOP853",
                t_eval=t_grid,
                rtol=1e-12,
                atol=1e-14,
                events=landau_event,
            )
            hit_landau = bool(sol.t_events and len(sol.t_events[0]) > 0)
            if hit_landau:
                landau_t = float(sol.t_events[0][0])
            if (not sol.success) and (not hit_landau):
                raise RuntimeError(f"RG trajectory integration failed: {sol.message}")
            states = [
                (float(sol.t[col]), [float(sol.y[row, col]) for row in range(len(names))])
                for col in range(len(sol.t))
            ]
        except ImportError:
            states, hit_landau = _rk4_integrate_fp64(
                y0, t_grid, rhs, substeps_per_interval=substeps_per_interval, blowup_cap=blowup_cap
            )
            if hit_landau and states:
                landau_t = states[-1][0]

    if hit_landau:
        msg = (
            f"RG integration for stage '{rg.stage_name}' hit Landau pole "
            f"(|a| >= {blowup_cap}) near t={landau_t:.4f}."
            if landau_t is not None
            else f"RG integration for stage '{rg.stage_name}' hit Landau pole (|a| >= {blowup_cap})."
        )
        if raise_on_landau_pole:
            raise RuntimeError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)

    rg_samples: list[RGFlowSample] = []
    jet_samples: list[JetSpaceSample] = []

    for t_val, y_vec in states:
        jets_raw = compute_exact_jet_prolongation(
            y_vec, b_fp64, B_fp64, jet_order=max(1, jet_order), loop_order=loop_order
        )
        rg_samples.append(
            RGFlowSample(
                scale_log_mu=t_val,
                couplings={names[i]: y_vec[i] for i in range(len(names))},
                beta_estimates={names[i]: jets_raw[i][1] for i in range(len(names))},
            )
        )
        jet_samples.append(
            JetSpaceSample(
                scale_log_mu=t_val,
                jet_order=jet_order,
                jets={names[i]: jets_raw[i][: jet_order + 1] for i in range(len(names))},
            )
        )

    return rg_samples, jet_samples
