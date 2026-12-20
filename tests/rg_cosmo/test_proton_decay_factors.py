"""Proton-decay current normalization and short-distance running."""

from __future__ import annotations

import math
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest
import sympy as sp
from sympy.physics.matrices import msigma

from intertwiner.spin10_unification_proton import (
    _short_distance_rg_factor,
    compute_proton_decay_e_pi0,
    solve_two_stage_unification,
)
from intertwiner.spin10_unification_proton.models import M_PI0_GEV, M_PROTON_GEV
from intertwiner.spin10_unification_proton.proton_decay import _wilson_square


def _single_factor(hi: float, lo: float, gamma: float, beta: float, dt: float) -> float:
    return _short_distance_rg_factor(np.array([hi]), np.array([lo]), np.array([gamma]), np.array([beta]), dt)


@pytest.mark.parametrize("beta", [0.0, -1e-14, 1e-14, -1e-12, 1e-12, -1e-8, 1e-8, -3.0, 4.1])
def test_one_loop_running_is_continuous_at_zero_beta(beta: float) -> None:
    with localcontext() as ctx:
        ctx.prec = 70
        b = Decimal.from_float(beta)
        span = Decimal(30) / Decimal.from_float(math.tau)
        lo = Decimal(40) + b * span
        log_factor = 2 * (lo / 40).ln() / b if b else 2 * span / 40
        expected = float(log_factor.exp())
    assert _single_factor(40.0, float(lo), 2.0, beta, 30.0) == pytest.approx(expected, rel=2e-14, abs=0)


def test_shifted_endpoints_and_cancelling_log_factors() -> None:
    # Matched endpoints need not satisfy the pure one-loop trajectory.
    assert _single_factor(40.0, 50.0, 3.0, 1.5, 5.0) == pytest.approx(1.25**2, rel=1e-14)
    # Neither exp(+800) nor exp(-800) is a positive representable float.
    endpoints = np.ones(2)
    factor = _short_distance_rg_factor(endpoints, endpoints, np.array([800.0, -800.0]), np.zeros(2), math.tau)
    assert factor == pytest.approx(1.0, rel=1e-14)


@pytest.mark.parametrize("exponent", [800.0, -800.0])
def test_unrepresentable_factor_fails_closed(exponent: float) -> None:
    with pytest.raises(ValueError, match="short-distance RG factor"):
        _single_factor(1.0, 1.0, exponent, 0.0, math.tau)


def test_invalid_running_parameters_and_squared_amplitudes() -> None:
    with pytest.raises(ValueError, match="interval must be finite"):
        _single_factor(40, 40, 2, 0, math.inf)
    with pytest.raises(ValueError, match="coefficients must be finite"):
        _single_factor(40, 40, math.nan, 0, 20)
    with pytest.raises(ValueError, match="coefficients must be finite"):
        _single_factor(40, 40, 2, math.inf, 20)
    with pytest.raises(ValueError, match="Non-finite logarithm"):
        _single_factor(1e-308, 1e-308, 2, 0, 30)
    assert _wilson_square(0.0) == 0.0
    for amplitude in (1e-200, 1e200):
        with pytest.raises(ValueError, match="squared proton-decay Wilson coefficient"):
            _wilson_square(amplitude)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_invalid_inverse_couplings_are_not_floored(bad: float) -> None:
    for hi, lo in [(40.0, bad), (bad, 40.0)]:
        with pytest.raises(ValueError, match="inverse couplings"):
            _single_factor(hi, lo, 1.0, 0.0, 1.0)


def test_custom_zero_beta_does_not_overflow_in_wilson_squares() -> None:
    unif = solve_two_stage_unification("PS_422")
    system = unif.intermediate_beta_system
    zero_beta = replace(system, b_1loop=(Fraction(0), *system.b_1loop[1:]))
    span = math.log(unif.m_gut_gev / unif.m_i_gev)
    # Choose a synthetic GUT threshold with a representable enhancement exp(380).
    # Squaring it before applying the dimensionful prefactor overflows.
    target = 3.75 * span / (math.tau * 380)
    shifted = replace(
        unif,
        intermediate_beta_system=zero_beta,
        include_msbar_matching=False,
        threshold_shifts_gut=(target - unif.alpha_gut_inv, 0.0, 0.0),
    )
    report = compute_proton_decay_e_pi0(shifted)
    assert math.isfinite(report.gamma_e_pi0_gev) and report.gamma_e_pi0_gev > 0
    assert math.isfinite(report.tau_e_pi0_yr) and 0 < report.tau_e_pi0_yr < report.super_k_bound_yr
    assert report.hyper_k_status == "EXCLUDED_BY_SUPER_K"
    assert not report.passes_super_k


def _weyl_current_contraction() -> sp.Matrix:
    """Group the two dotted indices as rows and the two undotted indices as columns."""
    # bar-sigma^mu = (I, -sigma^i), Minkowski metric (+---).
    current = sp.eye(4)
    for index in (1, 2, 3):
        spatial = -msigma(index)
        current -= sp.kronecker_product(spatial, spatial)
    return current


def test_fierz_all_weyl_components() -> None:
    # Row-major flattening of epsilon with epsilon_12 = +1, epsilon_21 = -1.
    epsilon = sp.Matrix([0, 1, -1, 0])
    current = _weyl_current_contraction()
    assert current == 2 * epsilon * epsilon.T
    # Exchanging just the two undotted spinors must reverse the antisymmetric contraction.
    assert current[1, 2] == -2


def test_fierz_normalization_enters_proton_amplitude_once() -> None:
    unif = solve_two_stage_unification("PS_422")
    x, xp = 1.25, 1.75
    report = compute_proton_decay_e_pi0(unif, m_x_ratio=x, m_xprime_ratio=xp)
    # Independent scalar-current matching. Unequal masses distinguish the two chiralities.
    vertex = math.sqrt(4 * math.pi * unif.alpha_gut) / math.sqrt(2)
    fierz = int(_weyl_current_contraction()[1, 1])
    gx = fierz * (vertex / (x * unif.m_gut_gev)) ** 2
    gxp = fierz * (vertex / (xp * unif.m_gut_gev)) ** 2
    v2 = 0.9742**2
    amp_r = report.A_SR * (1 + v2) * gx
    amp_l = report.A_SL * (gx + v2 * gxp)
    momentum = (M_PROTON_GEV**2 - M_PI0_GEV**2) / (2 * M_PROTON_GEV)
    phase_space = momentum**2 / (8 * math.pi * M_PROTON_GEV)
    width = phase_space * (report.A_L * report.w0_lattice_gev2) ** 2 * (amp_r**2 + amp_l**2)
    assert report.gamma_e_pi0_gev == pytest.approx(width, rel=2e-14, abs=0.0)
