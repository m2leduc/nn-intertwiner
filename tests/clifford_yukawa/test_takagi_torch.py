from __future__ import annotations

from typing import cast

import pytest
import torch
from jaxtyping import TypeCheckError

from intertwiner.spin10_yukawa_observables import (
    ExtractedMassMatrices,
    NeutrinoOrdering,
    compute_flavor_observables,
)
from intertwiner.spin10_yukawa_observables.takagi_torch import _takagi_ascending, _takagi_neutrino_ordered


@pytest.mark.parametrize("shape", [(3,), (1, 3), (3, 1), (2, 2), (4, 4), (2, 1, 3)])
@pytest.mark.parametrize("ordering", ["NO", "IO"])
def test_neutrino_requires_three_generations(shape: tuple[int, ...], ordering: NeutrinoOrdering) -> None:
    with pytest.raises(ValueError, match="3, 3"):
        _takagi_neutrino_ordered(torch.ones(shape, dtype=torch.complex128), ordering)


def test_neutrino_rejects_unknown_ordering() -> None:
    with pytest.raises(ValueError, match="ordering must be 'NO' or 'IO'"):
        _takagi_neutrino_ordered(torch.eye(3, dtype=torch.complex128), cast(NeutrinoOrdering, "unknown"))


def test_takagi_rejects_broadcastable_rectangles() -> None:
    with pytest.raises(ValueError, match="square"):
        _takagi_ascending(torch.ones((2, 3, 1), dtype=torch.complex128))


@pytest.mark.parametrize(("ordering", "expected"), [("NO", [1, 2, 4]), ("IO", [2, 4, 1])])
def test_neutrino_batched_ordering_and_gradient(ordering: NeutrinoOrdering, expected: list[int]) -> None:
    matrix = torch.diag(torch.tensor([1j, -4, 2], dtype=torch.complex128)).expand(2, 1, 3, 3).requires_grad_()
    u, masses = _takagi_neutrino_ordered(matrix, ordering)
    assert u.dtype == torch.complex128
    torch.testing.assert_close(masses, torch.tensor(expected, dtype=torch.float64).expand(2, 1, 3))
    torch.testing.assert_close(
        u @ torch.diag_embed(masses.to(u.dtype)) @ u.transpose(-1, -2), matrix, atol=1e-13, rtol=1e-13
    )
    # The sum of squared Takagi masses is the squared Frobenius norm.
    (grad,) = torch.autograd.grad(masses.square().sum(), matrix)
    torch.testing.assert_close(grad, 2 * matrix, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.complex64])
def test_takagi_promotes_before_phase_alignment(dtype: torch.dtype) -> None:
    matrix = torch.diag(torch.tensor([-4, 1, 2], dtype=dtype)).requires_grad_()
    u, masses = _takagi_neutrino_ordered(matrix, "NO")
    assert (u.dtype, masses.dtype) == (torch.complex128, torch.float64)
    torch.testing.assert_close(masses, torch.tensor([1, 2, 4], dtype=torch.float64))
    torch.testing.assert_close(
        u @ torch.diag(masses.to(u.dtype)) @ u.T, matrix.to(u.dtype), atol=1e-13, rtol=1e-13
    )
    (grad,) = torch.autograd.grad(masses.square().sum(), matrix)
    torch.testing.assert_close(grad, 2 * matrix)


def test_empty_neutrino_batch_preserves_axes_and_autograd() -> None:
    matrix = torch.empty((2, 0, 3, 3), dtype=torch.complex128, requires_grad=True)
    u, masses = _takagi_neutrino_ordered(matrix, "IO")
    assert (u.shape, masses.shape) == ((2, 0, 3, 3), (2, 0, 3))
    (grad,) = torch.autograd.grad(masses.sum(), matrix)
    assert grad.shape == matrix.shape


def _observable_input(light: torch.Tensor) -> ExtractedMassMatrices:
    matrix = torch.diag(torch.tensor([1, 2, 4], dtype=torch.complex128)).expand(2, 3, 3)
    return ExtractedMassMatrices(
        M_u=matrix, M_d=matrix, M_e=matrix, M_nu_D=matrix, M_R=matrix,
        M_L=torch.zeros_like(matrix), M_nu_light_ev=light,
        color_universality_err=torch.zeros(2, dtype=torch.float64),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_flavor_observables_reject_rounded_neutrino_matrices(dtype: torch.dtype) -> None:
    masses = _observable_input(torch.eye(3, dtype=dtype).expand(2, 3, 3))
    with pytest.raises(TypeCheckError, match="parameters"):
        compute_flavor_observables(masses)


def test_flavor_observables_reject_silent_batch_broadcast() -> None:
    masses = _observable_input(torch.eye(3, dtype=torch.complex128).expand(1, 3, 3))
    with pytest.raises(ValueError, match="identical batch and matrix shapes"):
        compute_flavor_observables(masses)
