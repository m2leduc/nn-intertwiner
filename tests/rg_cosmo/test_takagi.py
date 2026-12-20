from __future__ import annotations

import numpy as np
import pytest

from intertwiner.rg_gauge_yukawa import takagi_factorization


@pytest.mark.parametrize("shape", [(), (3,), (0, 2), (1, 2), (3, 1), (2, 3, 3)])
def test_takagi_rejects_nonsquare_inputs_before_shortcuts(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="square matrix"):
        takagi_factorization(np.ones(shape, dtype=np.complex128))


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4])
def test_takagi_supports_changing_active_rank(n: int) -> None:
    spectrum = np.arange(1, n + 1, dtype=np.float64)
    matrix = np.diag(-spectrum)
    u, masses = takagi_factorization(matrix)
    assert u.shape == (n, n)
    assert (u.dtype, masses.dtype) == (np.complex128, np.float64)
    np.testing.assert_allclose(masses, spectrum, rtol=1e-14, atol=0)
    np.testing.assert_allclose(u @ np.diag(masses) @ u.T, matrix, rtol=1e-14, atol=1e-14)
