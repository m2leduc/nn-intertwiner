"""The production and compatibility entry points share the same contracts."""
from __future__ import annotations

import jaxtyping
import numpy as np
import pytest
import torch

from intertwiner.rg_gauge_yukawa import takagi_contract as numpy_contract
from intertwiner.spin10_yukawa_observables import takagi_contract as torch_contract
from tools import matrix_contracts as contracts


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4])
def test_checked_numpy_real_and_complex(n: int) -> None:
    for phase in (1.0, 1j):
        matrix = phase * np.diag(np.arange(1, n + 1, dtype=np.float64))
        u, s = contracts.checked_takagi(matrix)
        np.testing.assert_allclose(u @ np.diag(s) @ u.T, matrix, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("matrix", [np.eye(3, dtype=np.float32), np.eye(2, dtype=np.complex64), np.ones((1, 2))])
def test_checked_numpy_rejects_invalid_inputs(matrix: np.ndarray) -> None:
    with pytest.raises(jaxtyping.TypeCheckError, match="parameters"):
        contracts.checked_takagi(matrix)


def test_checked_tensor_keeps_batches_and_gradients() -> None:
    x = torch.diag(torch.tensor([1j, 2, -4], dtype=torch.complex128)).expand(2, 1, 3, 3).requires_grad_()
    u, s = contracts.checked_neutrino_takagi(x, "IO")
    torch.testing.assert_close(s, torch.tensor([2.0, 4.0, 1.0], dtype=torch.float64).expand(2, 1, 3))
    torch.testing.assert_close(u @ torch.diag_embed(s.to(u.dtype)) @ u.transpose(-1, -2), x)
    (grad,) = torch.autograd.grad(s.square().sum(), x)
    torch.testing.assert_close(grad, 2 * x)


@pytest.mark.parametrize("shape,dtype", [((3, 3), torch.complex64), ((2, 1, 3), torch.float64)])
def test_checked_tensor_rejects_invalid_inputs(shape: tuple[int, ...], dtype: torch.dtype) -> None:
    with pytest.raises(jaxtyping.TypeCheckError, match="parameters"):
        contracts.checked_neutrino_takagi(torch.zeros(shape, dtype=dtype), "NO")


def test_checked_numpy_rejects_inconsistent_output_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(numpy_contract, "takagi_factorization", lambda *_a, **_kw: (np.eye(3, dtype=complex), np.ones(2)))
    with pytest.raises(jaxtyping.TypeCheckError, match="return value"):
        contracts.checked_takagi(np.eye(3))


@pytest.mark.parametrize("shape,dtype", [((3,), torch.float64), ((2, 3), torch.float32)])
def test_checked_tensor_rejects_lost_batch_or_precision(
    monkeypatch: pytest.MonkeyPatch, shape: tuple[int, ...], dtype: torch.dtype,
) -> None:
    monkeypatch.setattr(
        torch_contract, "_takagi_neutrino_ordered", lambda x, _: (x, torch.ones(shape, dtype=dtype))
    )
    with pytest.raises(jaxtyping.TypeCheckError, match="return value"):
        contracts.checked_neutrino_takagi(torch.zeros((2, 3, 3), dtype=torch.complex128), "NO")


def test_production_contracts_cannot_be_silently_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jaxtyping.config, "jaxtyping_disable", True)
    with pytest.raises(RuntimeError, match="require runtime checks enabled"):
        contracts.checked_takagi(np.eye(3))
    with pytest.raises(RuntimeError, match="require runtime checks enabled"):
        contracts.checked_neutrino_takagi(torch.eye(3, dtype=torch.float64), "NO")


def test_checked_takagi_rejects_asymmetric_inputs() -> None:
    asym_np = np.array([[1.0, 2.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]], dtype=np.complex128)
    with pytest.raises(ValueError, match="requires symmetric matrix"):
        contracts.checked_takagi(asym_np)

    asym_t = torch.tensor(asym_np, dtype=torch.complex128)
    with pytest.raises(ValueError, match="requires symmetric matrix"):
        contracts.checked_neutrino_takagi(asym_t, "NO")

    if torch.cuda.is_available():
        with pytest.raises(ValueError, match="requires symmetric matrix"):
            contracts.checked_neutrino_takagi(asym_t.cuda(), "NO", check_symmetry_on_cuda=True)
