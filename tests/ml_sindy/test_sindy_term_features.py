"""SINDy term diagnostics under changes in state and derivative scale."""

from __future__ import annotations

import math

import numpy as np
import pytest

from intertwiner.sindy_training_generator import build_sindy_term_items
from intertwiner.sindy_training_generator.features import _rational_snap_distance


def test_constant_large_derivative_preserves_contributions_and_residuals() -> None:
    x = np.linspace(0.0, 1.0, 16)[:, None]
    normal = build_sindy_term_items(x, np.ones_like(x), [(0, 0)])
    large = build_sindy_term_items(x, np.full_like(x, 1e200), [(0, 0)])
    assert [item.is_true_term for item in large] == [True, False, False]
    for actual, reference in zip(large, normal, strict=True):
        assert np.isfinite(actual.features).all()
        # Contribution, relative dominance, drop-one jump and fit residual.
        indices = [1, 2, 3, 7]
        np.testing.assert_allclose(
            actual.features[indices], reference.features[indices], rtol=1e-7, atol=1e-10
        )


@pytest.mark.parametrize("scale", [1.0, 1e200, 4e307])
def test_orthogonal_design_matches_analytic_ridge(scale: float) -> None:
    # The constant, x and noise vectors are orthogonal, each with norm 4.
    # Only the first two are fitted. The normalized ridge shrinks each by r.
    x = np.tile([-1.0, 1.0], 8)[:, None]
    noise = np.tile([-1.0, -1.0, 1.0, 1.0], 4)[:, None]
    y = scale * (2.0 + x + 0.5 * noise)
    items = build_sindy_term_items(x, y, [(0, 0), (0, 1)], max_degree=1)
    r = 1.0 / (1.0 + 1e-10)
    norm = math.sqrt(5.25)
    residual = math.sqrt(5 * (1 - r) ** 2 + 0.25) / norm
    for item, c in zip(items, (2.0, 1.0), strict=True):
        dropped = math.sqrt(c**2 + (5 - c**2) * (1 - r) ** 2 + 0.25) / norm
        expected = np.log10([c * r / norm, c / 2, dropped - residual, residual]) / 6
        np.testing.assert_allclose(item.features[[1, 2, 3, 7]], expected, rtol=1e-10, atol=1e-12)
        assert item.features[0] == pytest.approx(min(4.0, math.log10(c * r * scale)) / 6, abs=1e-12)
        assert item.features[4] == pytest.approx(0.0, abs=1e-12)


def test_large_library_column_preserves_physical_coefficient() -> None:
    x = np.tile([-1e200, 1e200], 8)[:, None]
    _, slope = build_sindy_term_items(x, 2.0 * x, [(0, 1)], max_degree=1)
    assert slope.features[0] == pytest.approx(math.log10(2 / (1 + 1e-10)) / 6, abs=1e-12)
    assert slope.features[1] == pytest.approx(0.0, abs=1e-10)
    assert np.isfinite(slope.features).all()


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nonfinite_values_rejected_before_ridge_and_quantization(value: float) -> None:
    x = np.ones((16, 1))
    bad = np.full_like(x, value)
    for state, derivative in [(x, bad), (bad, x)]:
        with pytest.raises(ValueError, match="finite states and derivatives"):
            build_sindy_term_items(state, derivative, [])
    with pytest.raises(ValueError, match="non-finite SINDy coefficient"):
        _rational_snap_distance(value)


def test_unrepresentable_monomial_rejected_before_fit() -> None:
    x = np.full((16, 1), 1e200)
    with pytest.raises(ValueError, match="monomial library"):
        build_sindy_term_items(x, np.ones_like(x), [])


def test_invalid_shapes_and_unrepresentable_scales() -> None:
    x = np.ones((16, 1))
    with pytest.raises(ValueError, match="matching shapes"):
        build_sindy_term_items(x, x[:-1], [])
    with pytest.raises(ValueError, match="library column norm"):
        build_sindy_term_items(x * 1e308, x, [], max_degree=1)
    # Both arrays are finite but the fitted slope in original units exceeds float64.
    alternating = np.tile([-1.0, 1.0], 8)[:, None]
    with pytest.raises(ValueError, match="non-finite SINDy coefficient"):
        build_sindy_term_items(alternating * 0.01, alternating * 1e307, [], max_degree=1)


def test_large_channel_does_not_change_ordinary_channel() -> None:
    rng = np.random.default_rng(171)
    x = rng.normal(size=(64, 2))
    y = rng.normal(size=x.shape)
    baseline = build_sindy_term_items(x, y, [], max_degree=2)
    y[:, 1] *= 1e200
    mixed = build_sindy_term_items(x, y, [], max_degree=2)
    # Six library terms per output. All eight diagnostics of channel zero stay fixed.
    np.testing.assert_allclose(
        [item.features for item in mixed[:6]],
        [item.features for item in baseline[:6]],
        rtol=1e-10,
        atol=1e-12,
    )
    assert all(np.isfinite(item.features).all() for item in mixed)
