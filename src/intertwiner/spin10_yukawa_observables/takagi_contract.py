"""FP64 contract for the three light neutrinos at the flavor-observable boundary."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from beartype import beartype
from jaxtyping import Complex128, Float64, jaxtyped

from intertwiner.rg_gauge_yukawa.takagi_contract import ensure_contracts_enabled

from .benchmarks import NeutrinoOrdering
from .takagi_torch import _takagi_neutrino_ordered

if TYPE_CHECKING:
    NeutrinoBasis = torch.Tensor
    NeutrinoMatrix = torch.Tensor
    NeutrinoMasses = torch.Tensor
else:
    NeutrinoBasis = Complex128[torch.Tensor, "*batch 3 3"]
    NeutrinoMatrix = Float64[torch.Tensor, "*batch 3 3"] | NeutrinoBasis
    NeutrinoMasses = Float64[torch.Tensor, "*batch 3"]

__all__ = ["checked_neutrino_takagi"]


@jaxtyped(typechecker=beartype)
def checked_neutrino_takagi(
    matrix: NeutrinoMatrix,
    ordering: NeutrinoOrdering,
    *,
    sym_tol: float = 1e-8,
    check_symmetry_on_cuda: bool = False,
) -> tuple[NeutrinoBasis, NeutrinoMasses]:
    """Require three generations and identical leading axes throughout."""
    ensure_contracts_enabled()
    if matrix.numel() > 0 and (matrix.device.type == "cpu" or check_symmetry_on_cuda):
        with torch.no_grad():
            asym = torch.amax(torch.abs(matrix - matrix.transpose(-1, -2)))
            scale = torch.clamp(torch.amax(torch.abs(matrix)), min=1.0)
            if bool((asym > sym_tol * scale).item()):
                raise ValueError(
                    f"checked_neutrino_takagi requires symmetric matrix "
                    f"(max|M - M^T| = {float(asym.item()):.3e})."
                )
    return _takagi_neutrino_ordered(matrix, ordering)
