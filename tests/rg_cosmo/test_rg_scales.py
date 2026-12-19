"""Range and diagnostics of logarithmic RG scales in GeV."""

from __future__ import annotations

import math
import sys
from dataclasses import replace

import numpy as np
import pytest

from intertwiner.rg_gauge_yukawa import CoupledRGState, _integrate_segment_fp64


@pytest.fixture
def state() -> CoupledRGState:
    return CoupledRGState(
        scale_log_mu=40.0,
        g1=0.5,
        g2=0.5,
        g3=0.5,
        lam=0.1,
        Y_u=np.zeros((3, 3), dtype=np.complex128),
        Y_d=np.zeros((3, 3), dtype=np.complex128),
        Y_e=np.zeros((3, 3), dtype=np.complex128),
        Y_nu=np.zeros((3, 0), dtype=np.complex128),
        M_R=np.zeros((0, 0), dtype=np.complex128),
        W_nu=np.zeros((3, 3), dtype=np.complex128),
    )


@pytest.mark.parametrize("log_mu", [40.0, 710.0, -800.0])
def test_invalid_coupling_reports_original_log_scale(state: CoupledRGState, log_mu: float) -> None:
    invalid = replace(state, scale_log_mu=log_mu, g1=math.nan)
    with pytest.raises(ValueError, match="Non-finite initial RG state") as error:
        _integrate_segment_fp64(invalid, 0.0, n_points=3, loop_order=1)
    assert f"ln(mu/GeV) = {log_mu}" in str(error.value)


@pytest.mark.parametrize("scale", [math.ulp(0.0), 1e-200, 1.0, 91.1876, 2e16, 1e307, sys.float_info.max])
def test_representable_rg_scales_round_trip(state: CoupledRGState, scale: float) -> None:
    actual = replace(state, scale_log_mu=math.log(scale)).mu_gev
    assert math.isfinite(actual) and actual > 0.0
    assert actual == pytest.approx(scale, rel=1e-13, abs=0.0)


@pytest.mark.parametrize(
    "log_mu",
    [math.nextafter(math.log(sys.float_info.max), math.inf), 710.0, -800.0, math.inf, -math.inf, math.nan],
)
def test_invalid_physical_scale_is_rejected(state: CoupledRGState, log_mu: float) -> None:
    with pytest.raises(ValueError, match="finite positive RG scale") as error:
        _ = replace(state, scale_log_mu=log_mu).mu_gev
    assert f"ln(mu/GeV) = {log_mu}" in str(error.value)


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf])
def test_nonfinite_segment_endpoints_rejected_before_grid(state: CoupledRGState, invalid: float) -> None:
    # Even a coupling above the Landau cap cannot mask an invalid integration interval.
    blown = replace(state, g3=15.0)
    for start, end in [(replace(blown, scale_log_mu=invalid), 0.0), (blown, invalid)]:
        with pytest.raises(ValueError, match="RG segment log scales must be finite"):
            _integrate_segment_fp64(start, end, n_points=3, loop_order=1)
