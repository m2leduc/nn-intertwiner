"""Production FP64 contracts for Majorana matrices, independent of PyTorch."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from beartype import beartype
from jaxtyping import Complex128, Float64, config, jaxtyped

from .takagi import takagi_factorization

if TYPE_CHECKING:
    from numpy.typing import NDArray

    NumpyBasis = NDArray[np.complex128]
    NumpyMatrix = NDArray[np.float64] | NumpyBasis
    NumpyMasses = NDArray[np.float64]
else:
    NumpyBasis = Complex128[np.ndarray, "n n"]
    NumpyMatrix = Float64[np.ndarray, "n n"] | NumpyBasis
    NumpyMasses = Float64[np.ndarray, "n"]

__all__ = ["checked_takagi", "require_majorana_matrix", "symmetric_majorana_matrix"]


def ensure_contracts_enabled() -> None:
    """Prevent optimized Python or a disabled type checker from silently skipping contracts."""
    if not __debug__ or config.jaxtyping_disable:
        raise RuntimeError("Takagi contracts require runtime checks enabled (no -O or JAXTYPING_DISABLE).")


def require_majorana_matrix(matrix: np.ndarray, name: str, *, size: int = 3) -> None:
    """Validate the original input before symmetrization, casting or addition can hide errors."""
    if matrix.shape != (size, size):
        raise ValueError(f"{name} must have shape ({size}, {size}), got {matrix.shape}.")
    if matrix.dtype not in (np.float64, np.complex128):
        raise TypeError(f"{name} must be float64 or complex128, got {matrix.dtype}.")


def symmetric_majorana_matrix(matrix: np.ndarray, name: str, *, size: int = 3) -> np.ndarray:
    """Match a Majorana sector with the specified number of active generations."""
    require_majorana_matrix(matrix, name, size=size)
    symmetric: np.ndarray = 0.5 * (matrix + matrix.T).astype(np.complex128)
    return symmetric


@jaxtyped(typechecker=beartype)
def checked_takagi(
    matrix: NumpyMatrix,
    *,
    deg_tol: float = 1e-10,
    sym_tol: float = 1e-8,
) -> tuple[NumpyBasis, NumpyMasses]:
    """Allow the active heavy-neutrino dimension to change across thresholds."""
    ensure_contracts_enabled()
    if matrix.size > 0:
        scale = max(float(np.max(np.abs(matrix))), 1.0)
        asym = float(np.max(np.abs(matrix - matrix.T)))
        if asym > sym_tol * scale:
            raise ValueError(
                f"checked_takagi requires symmetric matrix (max|M - M^T| = {asym:.3e} > {sym_tol * scale:.3e})."
            )
    return takagi_factorization(matrix, deg_tol=deg_tol)
