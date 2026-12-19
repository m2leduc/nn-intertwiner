from dataclasses import replace

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from intertwiner.rg_gauge_yukawa import (
    CoupledRGState,
    compute_coupled_betas,
    extract_low_energy_observables,
    takagi_factorization,
)


def _matrix(rng: np.random.Generator) -> np.ndarray:
    return 0.2 * (rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))


def _state(rng: np.random.Generator) -> CoupledRGState:
    w = _matrix(rng)
    return CoupledRGState(
        20.0, 0.48, 0.58, 0.72, 0.13, *[_matrix(rng) for _ in range(4)], 1e12 * np.eye(3), 1e-13 * (w + w.T)
    )


@settings(derandomize=True, max_examples=24, deadline=None)
@given(st.integers(0, 2**32 - 1))
def test_flavor_covariance(seed: int) -> None:
    rng = np.random.default_rng(seed)
    s = _state(rng)
    q, l_rot = (np.linalg.qr(_matrix(rng))[0] for _ in range(2))
    rotated = replace(
        s, Y_u=q @ s.Y_u, Y_d=q @ s.Y_d, Y_e=l_rot @ s.Y_e, Y_nu=l_rot @ s.Y_nu, W_nu=l_rot @ s.W_nu @ l_rot.T
    )
    for order in (1, 2):
        b = compute_coupled_betas(s, loop_order=order)
        actual = compute_coupled_betas(rotated, loop_order=order)
        for i, rotation in enumerate((q, q, l_rot, l_rot), start=4):
            np.testing.assert_allclose(actual[i], rotation @ b[i], rtol=1e-11, atol=1e-15)
        np.testing.assert_allclose(actual[9], l_rot @ b[9] @ l_rot.T, rtol=1e-11, atol=1e-28)


@settings(derandomize=True, max_examples=30, deadline=None)
@given(st.integers(0, 2**32 - 1), st.integers(-20, 20))
def test_takagi_scale_and_ordering(seed: int, exponent: int) -> None:
    rng = np.random.default_rng(seed)
    raw = _matrix(rng)
    m = raw + raw.T
    scale = 10.0**exponent
    u, masses = takagi_factorization(scale * m)
    expected = np.linalg.svd(m, compute_uv=False)[::-1]
    assert np.all(masses >= 0)
    np.testing.assert_allclose(masses / scale, expected, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(u.conj().T @ u, np.eye(3), rtol=0, atol=1e-12)
    np.testing.assert_allclose(u @ np.diag(masses / scale) @ u.T, m, rtol=1e-11, atol=1e-12)
    state = replace(_state(rng), Y_nu=np.zeros((3, 3)), W_nu=-m * 1e-9 / 174.104**2)
    for ordering, indices in (("NO", [0, 1, 2]), ("IO", [1, 2, 0])):
        obs = extract_low_energy_observables(state, ordering=ordering)
        np.testing.assert_allclose(obs["m_nu_ev"], expected[indices], rtol=1e-11, atol=1e-13)
