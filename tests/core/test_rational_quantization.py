"""Boundary cases for conversion from measurements to rational coefficients."""

import math

import pytest

from intertwiner.blackboard_ast import ExactRational, Rat, rat_ast_bounded


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -1.0])
def test_invalid_tolerances_cannot_relax_rational_checks(bad: float) -> None:
    with pytest.raises(ValueError, match="tol"):
        ExactRational.from_float(0.99996, max_denominator=120, tol=bad)
    with pytest.raises(ValueError, match="zero_tol"):
        ExactRational.from_float(0.0, zero_tol=bad)
    with pytest.raises(ValueError, match="zero_tol"):
        rat_ast_bounded(0.0, zero_tol=bad)
    with pytest.raises(ValueError, match="bound"):
        rat_ast_bounded(1e14, bound=bad)


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, math.nan, math.inf])
def test_denominator_validated_even_for_zero(bad: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        ExactRational.from_float(0.0, max_denominator=bad)
    with pytest.raises(ValueError, match="positive integer"):
        rat_ast_bounded(0.0, max_denom=bad)


@pytest.mark.parametrize("value", [1e-20, -6e-19, 1e-310, math.ulp(0.0)])
def test_explicit_zero_cutoff_preserves_tiny_ast_values(value: float) -> None:
    assert rat_ast_bounded(value) == Rat(0)
    node = rat_ast_bounded(value, zero_tol=0)
    assert isinstance(node.value, ExactRational)
    assert float(node.value.to_fraction()) == pytest.approx(value, rel=1e-3, abs=0)


def test_strict_snapping_still_rejects_bad_approximations() -> None:
    with pytest.raises(ValueError, match="failed exact rational snapping"):
        ExactRational.from_float(0.99996, tol=1e-5, max_denominator=120)
    assert ExactRational.from_float(0.5, tol=0.0) == ExactRational(p=1, q=2)
