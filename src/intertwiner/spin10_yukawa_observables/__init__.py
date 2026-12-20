from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from .benchmarks import (
    NUFIT60_PRESETS,
    ExtractedMassMatrices,
    GUTTargetBenchmarks,
    NeutrinoOrdering,
    TextureMode,
)

if TYPE_CHECKING:
    from .batched_texture import BatchedSpin10YukawaTexture
    from .extractor import DifferentiableSpin10MassExtractor
    from .observables import FlavorObservables, compute_flavor_observables, compute_gut_chi2_loss
    from .takagi_contract import checked_neutrino_takagi

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BatchedSpin10YukawaTexture": (".batched_texture", "BatchedSpin10YukawaTexture"),
    "DifferentiableSpin10MassExtractor": (".extractor", "DifferentiableSpin10MassExtractor"),
    "checked_neutrino_takagi": (".takagi_contract", "checked_neutrino_takagi"),
    "FlavorObservables": (".observables", "FlavorObservables"),
    "compute_flavor_observables": (".observables", "compute_flavor_observables"),
    "compute_gut_chi2_loss": (".observables", "compute_gut_chi2_loss"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name, __name__), attr_name)
    globals()[name] = value
    return value


__all__ = [
    "BatchedSpin10YukawaTexture",
    "DifferentiableSpin10MassExtractor",
    "ExtractedMassMatrices",
    "FlavorObservables",
    "GUTTargetBenchmarks",
    "NUFIT60_PRESETS",
    "NeutrinoOrdering",
    "TextureMode",
    "checked_neutrino_takagi",
    "compute_flavor_observables",
    "compute_gut_chi2_loss",
]
