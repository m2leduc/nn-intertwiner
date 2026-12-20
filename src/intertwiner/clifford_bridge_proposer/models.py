from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from intertwiner._shared import validate_sha256_hex
from intertwiner.blackboard_ast import (
    ExprAST,
)

# =============================================================================
# 1. Blackboard BridgeMorphism Schema (Matches Shared Blackboard Definition)
# =============================================================================

class CommutingCheck(BaseModel):
    source_op: str
    target_op: str
    discrepancy_norm: float
    exact_symbolic_match: bool
    formal_equation: ExprAST | None = None

def bridge_endpoint_hash(value: object, *, field: str) -> str | None:
    """Return a digest for artifact references, None for labels, or reject invalid input."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{field} must be a non-empty string without surrounding whitespace.")
    return validate_sha256_hex(value, label=field) if len(value) == 64 else None


def bridge_parent_hashes(payload: Mapping[str, object]) -> list[str]:
    """Collect only canonical lookup keys. The verification gate reports invalid endpoints."""
    hashes: list[str] = []
    for field in ("source_hash", "target_hash"):
        try:
            digest = bridge_endpoint_hash(payload.get(field), field=field)
        except ValueError:
            continue
        if digest is not None and digest not in hashes:
            hashes.append(digest)
    return hashes


class BridgeMorphism(BaseModel):
    # Keep nulls representable for reporting failures on historical payloads.
    source_hash: str | None = None
    target_hash: str | None = None
    source_label: str | None = None
    target_label: str | None = None
    morphism_kind: Literal[
        "COSET_TO_LATTICE",
        "RG_FLOW_LIFT",
        "CONTINUUM_LIMIT",
        "IR_SYMMETRY_ENHANCEMENT",
        "UV_TO_IR_SYMMETRY_BREAKING",
        "DUALITY_INTERTWINER",
    ]
    symbol_dictionary: dict[str, ExprAST]
    commuting_checks: list[CommutingCheck]
    validity_constraints: list[ExprAST] = Field(default_factory=list)
    metric_axioms: list[ExprAST] = Field(default_factory=list)

def hash_bridge_morphism(bridge: BridgeMorphism) -> str:
    payload = bridge.model_dump(mode="json", exclude_none=True)
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(b"bridge:v1:" + raw).hexdigest()

# =============================================================================
# 3. Functorial Homomorphism Optimizer & Rotor Sparsifier
# =============================================================================

@dataclass(frozen=True)
class CliffordEmbeddingResult:
    signature: tuple[int, int, int]
    generator_names: tuple[str, ...]
    W_float: np.ndarray                         # Shape (d, m)
    W_rational: list[list[Fraction]] | None     # Exact snapped bivector coords
    homomorphism_loss_float: float
    exact_symbolic_verified: bool
    bracket_checks: list[CommutingCheck]
    centralizer_dim: int                        # Dim of commuting partner in spin(p, q)
    coset_complement_dim: int                   # m - d

# =============================================================================
# 4. Exact SymPy Covariant Invariant & Clifford Casimir/Pfaffian Synthesizer
# =============================================================================

@dataclass(frozen=True)
class InvariantBridgeSynthesis:
    strict_scalar_indices: tuple[int, ...]
    has_adjoint_multiplet: bool
    casimir_2_ast: ExprAST | None
    casimir_2_hash: str | None
    matched_scalar_invariant_index: int | None
    pfaffian_4_asts: dict[str, ExprAST]
    invariant_checks: list[CommutingCheck]
    validity_constraints: tuple[ExprAST, ...] = ()

# =============================================================================
# 5. Unified Proposer: DynamicalInvariantSpec -> Candidate BridgeMorphism
# =============================================================================

@dataclass(frozen=True)
class BridgeProposalReport:
    bridge: BridgeMorphism
    bridge_hash: str
    embedding: CliffordEmbeddingResult
    invariants: InvariantBridgeSynthesis
    accepted: bool
