import math

import numpy as np
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy.special import kv

from intertwiner.spin10_leptogenesis_cosmo import ETA_B_CONVERSION, _solve_flavored_boltzmann_ode


@settings(derandomize=True, max_examples=10, deadline=None)
@given(st.floats(-16, 4))
@example(-16.0)
@example(-10.0)
@example(-8.0)
@example(-3.0)
@example(4.0)
def test_thermal_washout_sign(log_k: float) -> None:
    asymmetry, abundance = _solve_flavored_boltzmann_ode(
        np.array([1e-6]), np.array([10.0**log_k]), np.eye(1), initial_abundance="thermal"
    )
    eta = ETA_B_CONVERSION * asymmetry[0]
    assert math.isfinite(abundance) and 0.0 <= abundance <= 1e-18
    assert math.isfinite(eta) and eta < 0
    if log_k <= -8:
        # At thermal initialization the weak limit is the entire initial abundance.
        initial = 0.5 * 0.05**2 * kv(2, 0.05)
        assert math.isclose(-asymmetry[0] / 1e-6, initial, rel_tol=1e-9)
