"""Opt-in FP64 checks on Takagi inputs and results. Never imported by the physics stack."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from beartype import beartype
from jaxtyping import Complex128, Float64, jaxtyped

from intertwiner.rg_gauge_yukawa import takagi_factorization
from intertwiner.spin10_yukawa_observables import NeutrinoOrdering
from intertwiner.spin10_yukawa_observables.takagi_torch import _takagi_neutrino_ordered

# Keep static types available in checkouts without the optional runtime checkers.
if TYPE_CHECKING:
    from numpy.typing import NDArray

    NumpyBasis = NDArray[np.complex128]
    NumpyMatrix = NDArray[np.float64] | NumpyBasis
    NumpyMasses = NDArray[np.float64]
    NeutrinoBasis = torch.Tensor
    NeutrinoMatrix = torch.Tensor
    NeutrinoMasses = torch.Tensor
else:
    NumpyBasis = Complex128[np.ndarray, "n n"]
    NumpyMatrix = Float64[np.ndarray, "n n"] | NumpyBasis
    NumpyMasses = Float64[np.ndarray, "n"]
    NeutrinoBasis = Complex128[torch.Tensor, "*batch 3 3"]
    NeutrinoMatrix = Float64[torch.Tensor, "*batch 3 3"] | NeutrinoBasis
    NeutrinoMasses = Float64[torch.Tensor, "*batch 3"]

__all__ = ["checked_neutrino_takagi", "checked_takagi"]


@jaxtyped(typechecker=beartype)
def checked_takagi(
    matrix: NumpyMatrix,
    *,
    deg_tol: float = 1e-10,
) -> tuple[NumpyBasis, NumpyMasses]:
    """Allow the active heavy-neutrino dimension to change across thresholds."""
    return takagi_factorization(matrix, deg_tol=deg_tol)


@jaxtyped(typechecker=beartype)
def checked_neutrino_takagi(
    matrix: NeutrinoMatrix,
    ordering: NeutrinoOrdering,
) -> tuple[NeutrinoBasis, NeutrinoMasses]:
    """Require three generations and identical leading axes throughout."""
    return _takagi_neutrino_ordered(matrix, ordering)
