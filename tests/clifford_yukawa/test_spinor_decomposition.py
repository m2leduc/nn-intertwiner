"""Rational reconstruction of central charges in the spinor bridge."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from intertwiner.blackboard_ast import ExactRational
from intertwiner.clifford_spinor_bridge import _snap_rational_clean, decompose_and_analyze_spinor_rep


@pytest.mark.parametrize("sign", [-1, 1])
def test_charge_fallback_respects_relative_tolerance(sign: int) -> None:
    # Between 9999/10000 and 1 there is no fraction with denominator <= 10000.
    charge = sign * 0.99996
    with pytest.raises(ValueError, match="failed exact rational snapping within tol=1e-05"):
        _snap_rational_clean(charge)
    assert _snap_rational_clean(charge, tol=5e-5) == ExactRational(p=sign)

    # The wider search can recover 128/257, but must honor a tighter caller tolerance.
    perturbed = sign * (128 / 257 + 1e-8)
    assert _snap_rational_clean(perturbed).to_fraction() == Fraction(sign * 128, 257)
    with pytest.raises(ValueError, match="failed exact rational snapping within tol=1e-09"):
        _snap_rational_clean(perturbed, tol=1e-9)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nonfinite_charge_never_enters_fallback(value: float) -> None:
    with pytest.raises(ValueError, match="Non-finite float cannot enter blackboard"):
        _snap_rational_clean(value)


@pytest.mark.parametrize("tol", [math.nan, math.inf, -1e-5])
def test_invalid_tolerance_cannot_accept_charge(tol: float) -> None:
    with pytest.raises(ValueError, match="finite and non-negative"):
        _snap_rational_clean(0.99996, tol=tol)


def test_denominator_limits_do_not_trigger_an_unchecked_retry() -> None:
    with pytest.raises(ValueError, match="denominator limit must be positive"):
        _snap_rational_clean(0.5, max_den=0)
    with pytest.raises(ValueError, match="failed exact rational snapping"):
        _snap_rational_clean(0.99996, max_den=10_000)


def test_charge_zero_cutoff_and_small_nonzero_values() -> None:
    assert _snap_rational_clean(math.nextafter(1e-9, 0.0)) == ExactRational(p=0)
    assert _snap_rational_clean(1e-9).to_fraction() == Fraction(1, 10**9)
    assert _snap_rational_clean(-0.5, tol=0.0).to_fraction() == Fraction(-1, 2)


def test_central_charge_reconstruction_in_spinor_decomposition() -> None:
    # For a one-dimensional compact representation rho(Z) = i q, -i rho(Z) = q.
    structure = np.zeros((1, 1, 1), dtype=np.float64)
    rho = torch.tensor([[[1j * (128 / 257)]]], dtype=torch.complex128)
    result = decompose_and_analyze_spinor_rep(rho, ["Z"], structure)
    (component,) = result.irrep_components
    assert component.central_u1_charges == {"Z": ExactRational(p=128, q=257)}
    with pytest.raises(ValueError, match="failed exact rational snapping within tol=1e-05"):
        decompose_and_analyze_spinor_rep(torch.full_like(rho, 0.99996j), ["Z"], structure)
