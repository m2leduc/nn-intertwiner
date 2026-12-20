"""Scale and support checks for fitted polynomial vector fields."""

import math
from unittest.mock import Mock

import numpy as np
import pytest

from intertwiner.blackboard_ast import ExactRational, ExprAST, Op, Sym, hash_expr_ast
from intertwiner.jet_sindy_poincare import (
    BasisTerm,
    JetDataset,
    fit_jet_sindy,
    float_to_rational_safe,
    linear_combo_to_ast,
)


def _trajectory(scale: float) -> JetDataset:
    t = np.linspace(0.0, 1.0, 32)
    x = np.column_stack([t**2 / 2, scale * t])
    dx = np.column_stack([t, np.full_like(t, scale)])
    return JetDataset(("x", "y"), 1, (t,), (x,), (dx,), x, dx)


@pytest.mark.parametrize("scale", [1e14, 1e20, -1e20, 1e200])
def test_active_term_survives_rescaling_in_ast_and_numeric_field(scale: float) -> None:
    ds = _trajectory(scale)
    field = fit_jet_sindy(ds, poly_degree=1)
    c = field.coefficients[0, 2]
    assert c == pytest.approx(1 / scale, rel=1e-12, abs=0)
    ast = field.vector_field_asts["x"]
    assert ast.op == "mul"
    rat = ast.args[0].value
    assert isinstance(rat, ExactRational)
    assert float(rat.to_fraction()) == c
    expected = Op("mul", ExprAST(op="rat", value=rat), Sym("y"))
    assert hash_expr_ast(expected, make_monic=False) == (ast, field.vector_field_hashes["x"])
    np.testing.assert_allclose(field.eval_F_and_J(ds.x_all)[0], ds.xdot_all, rtol=1e-12, atol=0)
    np.testing.assert_allclose(field.residual_l2_by_coordinate, [0.0, 0.0], atol=1e-12, rtol=0)


def test_small_coordinate_error_is_visible_alongside_global_residual() -> None:
    field = fit_jet_sindy(_trajectory(1e20), poly_degree=0)
    t = np.linspace(0.0, 1.0, 32)
    expected = np.linalg.norm(t - t.mean()) / np.linalg.norm(t)
    assert field.residual_l2 < 1e-12
    np.testing.assert_allclose(field.residual_l2_by_coordinate, [expected, 0.0], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("speed", [1e154, 1e200])
def test_large_finite_speed_does_not_overflow_norms(speed: float) -> None:
    x = np.linspace(0.0, 1.0, 32)[:, None]
    dx = np.full_like(x, speed)
    ds = JetDataset(("x",), 1, (x[:, 0] / speed,), (x,), (dx,), x, dx)
    field = fit_jet_sindy(ds, poly_degree=1)
    np.testing.assert_allclose(field.coefficients, [[speed, 0.0]], rtol=1e-14, atol=0)
    assert field.residual_l2 == pytest.approx(0.0, abs=1e-14)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_invalid_coefficients_rejected_before_masking(bad: float) -> None:
    for mask in (None, [True, True], [False, True]):
        with pytest.raises(ValueError, match="Non-finite SINDy coefficient"):
            linear_combo_to_ast(
                [bad, 2.0], [BasisTerm((0,)), BasisTerm((1,))], ["x"],
                active_mask=mask, make_monic=False, coeff_tol=0.0,
            )


@pytest.mark.parametrize("bad", [math.nan, math.inf, -1.0])
def test_invalid_parameters_cannot_bypass_validation(bad: float) -> None:
    with pytest.raises(ValueError, match="tol"):
        float_to_rational_safe(0.99996, max_denom=120, strict_tol=bad)
    with pytest.raises(ValueError, match="zero_tol"):
        float_to_rational_safe(0.0, zero_tol=bad)
    with pytest.raises(ValueError, match="coeff_tol"):
        linear_combo_to_ast([2.0], [BasisTerm((0,))], ["x"], coeff_tol=bad)
    with pytest.raises(ValueError, match="threshold"):
        fit_jet_sindy(_trajectory(1.0), threshold=bad)


def test_tiny_coefficient_can_round_trip_even_with_a_large_denominator() -> None:
    tiny = float_to_rational_safe(1e-310, zero_tol=0.0)
    assert tiny == ExactRational(p=1, q=10**310)
    assert float(tiny.to_fraction()) == 1e-310
    assert float_to_rational_safe(1e-20) == ExactRational(p=0)
    with pytest.raises(ValueError, match="positive integer"):
        float_to_rational_safe(0.0, max_denom=0)
    with pytest.raises(ValueError, match="tol"):
        linear_combo_to_ast([0.0], [BasisTerm((0,))], ["x"], rat_tol=math.nan)


def test_nonfinite_least_squares_result_cannot_disappear_at_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def invalid_weights(a: np.ndarray, b: np.ndarray, rcond: float | None) -> tuple[np.ndarray]:
        return (np.full(a.shape[1], math.nan),)

    monkeypatch.setattr(np.linalg, "lstsq", invalid_weights)
    with pytest.raises(ValueError, match="Non-finite SINDy least-squares weights"):
        fit_jet_sindy(_trajectory(1.0), poly_degree=1)


def test_reject_overflowing_polynomial_and_invalid_fitting_data() -> None:
    with pytest.raises(ValueError, match="Unrepresentable SINDy library"):
        fit_jet_sindy(_trajectory(1e200), poly_degree=2)
    ds = _trajectory(1.0)
    with pytest.raises(ValueError, match="ridge_alpha"):
        fit_jet_sindy(ds, ridge_alpha=math.nan)
    ds.xdot_all[0, 0] = math.nan
    with pytest.raises(ValueError, match="finite states and derivatives"):
        fit_jet_sindy(ds)


def test_zero_derivative_has_exact_zero_residual() -> None:
    ds = _trajectory(1.0)
    ds.xdot_all.fill(0.0)
    field = fit_jet_sindy(ds, poly_degree=1)
    assert field.residual_l2_by_coordinate == (0.0, 0.0)
    assert field.residual_l2 == 0.0
    np.testing.assert_array_equal(field.coefficients, np.zeros((2, 3)))


def test_optional_backend_validates_weights_and_fallback_predictions(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = Mock()
    model = backend.SINDy.return_value
    monkeypatch.setattr("intertwiner.jet_sindy_poincare.sindy.ps", backend)
    ds = _trajectory(1e20)
    model.feature_library.powers_ = np.array([[0, 1], [0, 0], [1, 0]])
    model.coefficients.return_value = np.array([[1e-20, 0, 0], [0, 1e20, 0]])
    field = fit_jet_sindy(ds, poly_degree=1, backend="pysindy")
    np.testing.assert_allclose(field.eval_F_and_J(ds.x_all)[0], ds.xdot_all, rtol=1e-14, atol=0)
    model.coefficients.return_value[0, 0] = math.nan
    with pytest.raises(ValueError, match="Non-finite PySINDy coefficients"):
        fit_jet_sindy(ds, poly_degree=1, backend="pysindy")
    model.coefficients.return_value[0, 0] = 1e-20
    model.feature_library.powers_ = None
    model.predict.return_value = np.full_like(ds.xdot_all, math.inf)
    with pytest.raises(ValueError, match="Non-finite PySINDy prediction"):
        fit_jet_sindy(ds, poly_degree=1, backend="pysindy")


def test_pysindy_unmapped_power_rejected_and_fallback_keeps_tiny_coupling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = Mock()
    model = backend.SINDy.return_value
    monkeypatch.setattr("intertwiner.jet_sindy_poincare.sindy.ps", backend)
    ds = _trajectory(1e20)

    # Unmapped power with nonzero weight must raise ValueError (MN-A10)
    model.feature_library.powers_ = np.array([[0, 0], [5, 0]])
    model.coefficients.return_value = np.array([[0.0, 1.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="Unmapped PySINDy basis power"):
        fit_jet_sindy(ds, poly_degree=1, backend="pysindy")

    # Zero weight on unmapped power is harmless
    model.coefficients.return_value = np.array([[0.0, 0.0], [0.0, 0.0]])
    field_zero = fit_jet_sindy(ds, poly_degree=1, backend="pysindy")
    np.testing.assert_array_equal(field_zero.coefficients, np.zeros((2, 3)))

    # Fallback lstsq projection must NOT re-threshold tiny active coupling (1e-20) in raw space
    model.feature_library.powers_ = None
    model.predict.return_value = ds.xdot_all
    field_fb = fit_jet_sindy(ds, poly_degree=1, threshold=1e-3, backend="pysindy")
    assert field_fb.coefficients[0, 2] == pytest.approx(1e-20, rel=1e-12, abs=0.0)


def test_snapping_residual_and_stlsq_warnings(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import logging

    # Exact integer/dyadic couplings yield machine-epsilon snapping residual; irrational yields > 0 (MJ-10)
    exact_ds = _trajectory(1.0)
    exact_field = fit_jet_sindy(exact_ds, poly_degree=1)
    assert 0.0 <= exact_field.max_snapping_residual <= 1e-14

    t = np.linspace(0.0, 1.0, 32)
    x = np.column_stack([t, np.ones_like(t)])
    dx = np.column_stack([math.pi * t, np.zeros_like(t)])
    irr_ds = JetDataset(("x", "y"), 1, (t,), (x,), (dx,), x, dx)
    irr_field = fit_jet_sindy(irr_ds, poly_degree=1)
    assert 1e-12 < irr_field.max_snapping_residual <= 1e-6

    # STLSQ logs warnings when zeroing all weights or exhausting max_iter (MN-A3)
    with caplog.at_level(logging.WARNING, logger="intertwiner.jet_sindy_poincare._regression"):
        fit_jet_sindy(exact_ds, poly_degree=1, threshold=10.0, max_iter=1)
    assert any("zeroed all active weights" in r.message for r in caplog.records)

    # Non-finite rescaled coefficient after ldexp is rejected locally (MN-A3)
    monkeypatch.setattr(np, "ldexp", lambda x, _e: np.full_like(x, math.inf, dtype=np.float64))
    with pytest.raises(ValueError, match="Non-finite rescaled SINDy coefficient"):
        fit_jet_sindy(exact_ds, poly_degree=1)
