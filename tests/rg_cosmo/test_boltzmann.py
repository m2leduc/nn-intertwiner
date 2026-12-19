"""Decay completion and residual washout in the flavored Boltzmann solver."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.special import kv

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner.spin10_leptogenesis_cosmo import (
    _solve_flavored_boltzmann_ode,
    equilibrium_neutrino_mass_ev,
    evaluate_flavored_leptogenesis,
)


def test_incomplete_decay_cannot_pass_leptogenesis_window() -> None:
    v = 174.104
    masses = np.diag([1e11, 1e12, 1e13]).astype(complex)
    y = np.zeros((3, 3), dtype=complex)
    y[0, 0] = math.sqrt(1e-10 * equilibrium_neutrino_mass_ev() * 1e-9 * 1e11) / v
    y[0, 1] = 0.02 * np.exp(-1j * math.pi / 4)
    sm = np.diag([1e-5, 8e-4, 0.02]).astype(complex)
    boundary = GUTYukawaBoundaryExport(
        bridge_hash="synthetic", config_label="weak washout", v_ew_gev=v,
        Y_u=sm, Y_d=sm, Y_e=sm, Y_nu=y, M_R_gev=masses, M_L_gev=np.zeros_like(y),
        M_nu_light_ev=-1e9 * v**2 * y @ np.linalg.solve(masses, y.T),
    )
    report = evaluate_flavored_leptogenesis(boundary)
    assert report.cp_report.K_1_total == pytest.approx(1e-10, rel=1e-12, abs=0)
    # Independent DOP853 integration in log z to 1.2e6 and 1.5e6 agrees to 9 decimals.
    # At z=20000 the same integration gives 0.75554 with 98% of N1 still present.
    assert report.eta_B_ratio == pytest.approx(38.161613861, rel=1e-7)
    assert report.has_correct_sign
    assert not report.passes_magnitude_window
    assert not report.passes_full_leptogenesis


@pytest.mark.parametrize("k", [1e-8, 1e-10, 1e-16])
def test_zero_initial_abundance_retains_quadratic_weak_washout(k: float) -> None:
    # Without scattering, N_eq D = 2 W_ID. To leading order N = 2 integral W_ID,
    # hence d(Delta - eps N)/dz = -W_ID Delta gives Delta_inf = -eps (integral W_ID)^2.
    integral, _ = quad(lambda z: 0.25 * z**3 * kv(1, z), 0.05, np.inf)
    delta, remaining = _solve_flavored_boltzmann_ode(
        np.array([1e-6]), np.array([k]), np.eye(1), initial_abundance="zero", include_scatterings=False
    )
    assert remaining == pytest.approx(0.0, abs=1e-20 * k)
    assert delta[0] == pytest.approx(-1e-6 * (k * integral) ** 2, rel=2e-4, abs=0)


def test_late_delta_l2_washout_against_independent_integration() -> None:
    # Retain the exact Bessel ratio through z=120. Decays have ended by then,
    # so scalar quadrature of the remaining washout gives the asymptotic solution.
    k, mass, light = 0.02, 1e14, 0.05
    amp = 0.186 * mass * (light * 1e-9) ** 2 / (174.104**2 * equilibrium_neutrino_mass_ev() * 1e-9)

    def washout(z: float) -> float:
        return amp * z**2 / (1 + z**2) ** 2

    def rates(z: float, state: np.ndarray) -> np.ndarray:
        k1, k2 = kv([1, 2], z)
        dn = -k * z * k1 / k2 * (state[0] - 0.5 * z**2 * k2)
        return np.array([dn, 1e-6 * dn - (0.25 * k * z**3 * k1 + washout(z)) * state[1]])

    initial = [0.5 * 0.05**2 * kv(2, 0.05), 0.0]
    ref = solve_ivp(rates, (0.05, 120.0), initial, method="DOP853", rtol=1e-12, atol=1e-24)
    assert ref.success
    assert ref.y[0, -1] == pytest.approx(0.0, abs=1e-21)
    tail, _ = quad(washout, 120.0, np.inf)
    expected = ref.y[1, -1] * math.exp(-tail)
    delta, remaining = _solve_flavored_boltzmann_ode(
        np.array([1e-6]), np.array([k]), np.eye(1), include_scatterings=False,
        M_1_gev=mass, m_nu_light_ev=[light],
    )
    assert remaining == pytest.approx(0.0, abs=1e-20)
    assert delta[0] == pytest.approx(expected, rel=1e-4, abs=0)


def test_exactly_decoupled_population_is_stationary() -> None:
    for initial in ("zero", "thermal"):
        delta, n = _solve_flavored_boltzmann_ode(
            np.array([1e-6]), np.zeros(1), np.eye(1), initial_abundance=initial
        )
        np.testing.assert_array_equal(delta, [0.0])
        expected = 0.0 if initial == "zero" else 0.5 * 0.05**2 * kv(2, 0.05)
        assert n == pytest.approx(expected, rel=1e-14, abs=0)


@pytest.mark.parametrize("z_min", [-1.0, 0.0, math.inf, math.nan, 55.0, 60.0])
def test_reject_invalid_or_reversed_grid(z_min: float) -> None:
    with pytest.raises(ValueError, match="Boltzmann grid"):
        _solve_flavored_boltzmann_ode(np.array([1e-6]), np.ones(1), np.eye(1), z_min=z_min)


@pytest.mark.parametrize("k", [-0.1, math.inf, math.nan])
def test_reject_invalid_washout_even_if_other_flavors_are_positive(k: float) -> None:
    with pytest.raises(ValueError, match="Washout parameters"):
        _solve_flavored_boltzmann_ode(np.ones(2), np.array([k, 1.0]), np.eye(2))


def test_reject_invalid_rate_inputs() -> None:
    inputs = (np.array([1e-6]), np.ones(1), np.eye(1))
    with pytest.raises(ValueError, match="positive n_steps"):
        _solve_flavored_boltzmann_ode(*inputs, n_steps=0)
    with pytest.raises(ValueError, match="Scattering coefficient"):
        _solve_flavored_boltzmann_ode(*inputs, c_scattering_dl1=math.nan)
    with pytest.raises(ValueError, match="Light neutrino masses"):
        _solve_flavored_boltzmann_ode(*inputs, M_1_gev=1e11, m_nu_light_ev=[0.05, math.nan])
    with pytest.raises(ValueError, match="finite positive M_1"):
        _solve_flavored_boltzmann_ode(*inputs, M_1_gev=math.inf, m_nu_light_ev=[0.05])
    with pytest.raises(ValueError, match="Non-finite CP"):
        _solve_flavored_boltzmann_ode(np.array([math.nan]), np.ones(1), np.eye(1))
    with pytest.raises(ValueError, match="flavor dimensions"):
        _solve_flavored_boltzmann_ode(np.ones(2), np.ones(1), np.eye(2))


def test_unfinished_decay_raises_before_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    # Simulate an integration that stops at the old cap, independent of the grid policy.
    def truncated(*args: object) -> tuple[np.ndarray, float]:
        return np.array([4.75e-8]), 0.97959

    monkeypatch.setattr("intertwiner.spin10_leptogenesis_cosmo.boltzmann._integrate_decays", truncated)
    with pytest.raises(ValueError, match="decay did not converge"):
        _solve_flavored_boltzmann_ode(np.array([-2.4e-6]), np.array([1e-10]), np.eye(1))
