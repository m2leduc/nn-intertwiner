import math

import numpy as np
from hypothesis import example, given, settings
from hypothesis import strategies as st

from intertwiner.spin10_leptogenesis_cosmo import ETA_B_CONVERSION, _solve_flavored_boltzmann_ode


@settings(derandomize=True, max_examples=10, deadline=None)
@given(st.floats(-3, 4))
@example(-3.0)
@example(4.0)
def test_thermal_washout_sign(log_k: float) -> None:
    asymmetry, abundance = _solve_flavored_boltzmann_ode(
        np.array([1e-6]), np.array([10.0**log_k]), np.eye(1), initial_abundance="thermal"
    )
    eta = ETA_B_CONVERSION * asymmetry[0]
    assert math.isfinite(abundance)
    assert math.isfinite(eta) and eta < 0
