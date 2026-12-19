"""Finite-time Benettin QR checks for stiff linear tangent flows."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.linalg import expm

from intertwiner.jet_sindy_poincare import (
    BasisTerm,
    SINDyVectorField,
    _spectral_helpers,
    estimate_lyapunov_spectrum,
)
from intertwiner.jet_sindy_poincare._spectral_helpers import propagate_stiff_schur_qr


@pytest.mark.parametrize("coupling", [511.0, 513.0, 1000.0])
@pytest.mark.parametrize("duration", [2.0, -2.0])
def test_coupled_finite_time_spectrum_across_stiffness_threshold(coupling: float, duration: float) -> None:
    jac = np.array([[-2.0, 0.0], [coupling, -1.0]])
    field = SINDyVectorField(("x", "y"), (BasisTerm((1, 0)), BasisTerm((0, 1))), jac, 0.0, {}, {})
    # Starting from e1, x = exp(-2t) and y + coupling*x = coupling*exp(-t).
    x = math.exp(-2.0 * duration)
    y = coupling * (math.exp(-duration) - x)
    first = math.log(math.hypot(x, y)) / duration
    expected = sorted([first, -3.0 - first], reverse=True)
    for steps in (2, 4, 8):
        times = np.linspace(0.0, duration, steps + 1)
        actual = estimate_lyapunov_spectrum(times, np.zeros((steps + 1, 2)), field)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize(
    "jac",
    [
        np.array([[-2.0, 0.0], [800.0, -2.0]]),  # defective Jordan block
        np.array([[0.0, -900.0], [400.0, 0.0]]),  # oscillatory, non-normal
        np.array([[-2.0, 0.0, 0.0], [600.0, -1.0, 0.0], [0.0, 4.0, -3.0]]),
    ],
)
def test_stiff_frame_and_growth_match_direct_exponential(jac: np.ndarray) -> None:
    rng = np.random.default_rng(57)
    frame, _ = np.linalg.qr(rng.normal(size=jac.shape))
    expected, r = np.linalg.qr(expm(jac) @ frame)
    result = propagate_stiff_schur_qr(frame, jac, 1.0)
    assert result is not None
    actual, logs = result
    # QR column signs are arbitrary. Compare the oriented frame and individual growth rates.
    signs = np.sign(np.diag(expected.T @ actual))
    np.testing.assert_allclose(actual * signs, expected, rtol=0, atol=1e-10)
    np.testing.assert_allclose(actual.T @ actual, np.eye(len(frame)), rtol=0, atol=1e-13)
    np.testing.assert_allclose(logs, np.log(np.abs(np.diag(r))), rtol=1e-9, atol=1e-10)
    assert math.fsum(logs) == pytest.approx(np.trace(jac), rel=1e-11, abs=1e-10)


def test_extreme_stiff_logs_are_not_clipped() -> None:
    jac = np.diag([1.0, -2e6])
    result = propagate_stiff_schur_qr(np.eye(2), jac, 1.0)
    assert result is not None
    frame, logs = result
    np.testing.assert_allclose(frame, np.eye(2), rtol=0, atol=1e-14)
    np.testing.assert_allclose(logs, [1.0, -2e6], rtol=1e-14, atol=1e-12)
    assert math.fsum(logs) == pytest.approx(-1999999.0, rel=0, abs=1e-9)


def test_extreme_triangular_rates_and_scalar_shift() -> None:
    # A slow positive rate must survive even when rescaling by the fast
    # rate would place its exponential within one ulp of 1.
    result = propagate_stiff_schur_qr(np.eye(2), np.array([[1.0, 300.0], [0.0, -2e20]]), 1.0)
    assert result is not None
    np.testing.assert_array_equal(result[1], [1.0, -2e20])

    # A uniform scalar shift changes both log rates and leaves the frame intact.
    shear = np.array([[0.0, 0.0], [800.0, 0.0]])
    shifted = propagate_stiff_schur_qr(np.eye(2), shear - 2e6 * np.eye(2), 1.0)
    assert shifted is not None
    growth = math.log(math.hypot(1.0, 800.0))
    np.testing.assert_allclose(shifted[1], [growth - 2e6, -growth - 2e6], rtol=0, atol=1e-9)


def test_stiff_qr_rejects_invalid_frames_and_excess_work(monkeypatch: pytest.MonkeyPatch) -> None:

    jac = np.array([[-2.0, 0.0], [513.0, -1.0]])
    assert propagate_stiff_schur_qr(np.eye(2), jac, math.inf) is None
    assert propagate_stiff_schur_qr(np.zeros((2, 2)), jac, 1.0) is None
    monkeypatch.setattr(_spectral_helpers, "_MAX_QR_STEPS", 1)
    with pytest.raises(FloatingPointError, match="refine the time grid"):
        propagate_stiff_schur_qr(np.eye(2), jac, 1.0)


def test_stiff_varying_jacobian_refines_toward_exact_shear() -> None:
    # x' = -2x, y' = (600 + 100z)x - y, z' = 1 along (0, 0, t).
    # The midpoint Jacobians do not commute, so a single averaged J loses time ordering.
    terms = tuple(BasisTerm(p) for p in ((1, 0, 0), (0, 1, 0), (1, 0, 1), (0, 0, 0)))
    coefficients = np.array([[-2.0, 0.0, 0.0, 0.0], [600.0, -1.0, 100.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    field = SINDyVectorField(("x", "y", "z"), terms, coefficients, 0.0, {}, {})
    duration = 2.0
    decay = math.exp(-duration)
    y = decay * (700.0 - (700.0 + 100.0 * duration) * decay)
    first = math.log(math.hypot(decay**2, y)) / duration
    for steps, tolerance in ((2, 2.0e-6), (4, 5.0e-7)):
        times = np.linspace(0.0, duration, steps + 1)
        trajectory = np.zeros((len(times), 3))
        trajectory[:, 2] = times
        actual = estimate_lyapunov_spectrum(times, trajectory, field)
        np.testing.assert_allclose(actual, [first, 0.0, -3.0 - first], rtol=0, atol=tolerance)
        assert math.fsum(actual) == pytest.approx(-3.0, rel=0, abs=1e-10)
