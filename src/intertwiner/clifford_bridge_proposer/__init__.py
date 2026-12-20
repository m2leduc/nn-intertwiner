from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from .models import (
    BridgeMorphism,
    BridgeProposalReport,
    CliffordEmbeddingResult,
    CommutingCheck,
    InvariantBridgeSynthesis,
    bridge_endpoint_hash,
    bridge_parent_hashes,
    hash_bridge_morphism,
)

if TYPE_CHECKING:
    from .algebra import CliffordBivectorAlgebra, SpinEquivariantBivectorLayer
    from .casimirs import (
        propose_clifford_bridge_morphism,
        scan_candidate_clifford_signatures,
        synthesize_clifford_casimirs,
    )
    from .embedding import find_clifford_bivector_embedding

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CliffordBivectorAlgebra": (".algebra", "CliffordBivectorAlgebra"),
    "SpinEquivariantBivectorLayer": (".algebra", "SpinEquivariantBivectorLayer"),
    "propose_clifford_bridge_morphism": (".casimirs", "propose_clifford_bridge_morphism"),
    "scan_candidate_clifford_signatures": (".casimirs", "scan_candidate_clifford_signatures"),
    "synthesize_clifford_casimirs": (".casimirs", "synthesize_clifford_casimirs"),
    "find_clifford_bivector_embedding": (".embedding", "find_clifford_bivector_embedding"),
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
    "BridgeMorphism",
    "BridgeProposalReport",
    "CliffordBivectorAlgebra",
    "CliffordEmbeddingResult",
    "CommutingCheck",
    "InvariantBridgeSynthesis",
    "SpinEquivariantBivectorLayer",
    "bridge_endpoint_hash",
    "bridge_parent_hashes",
    "find_clifford_bivector_embedding",
    "hash_bridge_morphism",
    "propose_clifford_bridge_morphism",
    "scan_candidate_clifford_signatures",
    "synthesize_clifford_casimirs",
]
