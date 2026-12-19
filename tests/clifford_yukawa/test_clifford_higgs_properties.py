import math

import pytest
import torch
from hypothesis import example, given, settings
from hypothesis import strategies as st

from intertwiner.clifford_spinor_bridge import build_spin10_u5_or_sm_bivectors
from intertwiner.clifford_yukawa_higgs import Spin10SMMassAnalyzer, Spin10YukawaBasis


@pytest.fixture(scope="module")
def basis() -> Spin10YukawaBasis:
    return Spin10YukawaBasis(device=torch.device("cpu"))


@settings(derandomize=True, max_examples=16, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), scale=st.floats(0, 1))
@example(seed=0, scale=0.0)
def test_rotation(basis: Spin10YukawaBasis, seed: int, scale: float) -> None:
    angles = scale * torch.randn(45, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    o = basis.vector_rotation_matrix(angles)
    identity = torch.eye(10, dtype=torch.float64)
    if scale == 0:
        torch.testing.assert_close(o, identity, rtol=0, atol=1e-13)
    torch.testing.assert_close(o.T @ o, identity, rtol=0, atol=1e-12)
    assert torch.linalg.det(o).item() == pytest.approx(1, rel=0, abs=1e-12)


@pytest.fixture(scope="module")
def analyzer(basis: Spin10YukawaBasis) -> Spin10SMMassAnalyzer:
    return Spin10SMMassAnalyzer(basis)


@settings(derandomize=True, max_examples=10, deadline=None)
@given(angle=st.floats(-math.pi, math.pi))
def test_neutral_operators(analyzer: Spin10SMMassAnalyzer, angle: float) -> None:
    a = analyzer
    _, names, rows, _ = build_spin10_u5_or_sm_bivectors("sm_u1x")
    y = a.rep.lift_bivectors([rows[names.index("U1_Y")]], sector="S+")[0]
    up = (a.M_Phi_u_1_120, a.M_Phi_u_15_120)
    down = (a.M_Phi_d_1_120, a.M_Phi_d_15_120)
    for m in (
        a.M_Hu_10,
        a.M_Hd_10,
        a.M_Sigma_u_126,
        a.M_Sigma_d_126,
        a.M_Delta_R_126,
        a.M_Delta_L_126,
        *up,
        *down,
    ):
        assert torch.linalg.norm(m).item() == pytest.approx(1, rel=0, abs=1e-12)
    for charge, (singlet, adjoint) in ((0.5, up), (-0.5, down)):
        mixed = math.cos(angle) * singlet + 1j * math.sin(angle) * adjoint
        assert torch.linalg.norm(mixed).item() == pytest.approx(1, rel=0, abs=1e-12)
        # The Higgs cancels the bilinear charge, so its generator is the negative dual.
        torch.testing.assert_close(1j * (y.T @ mixed + mixed @ y), charge * mixed, rtol=0, atol=1e-12)
