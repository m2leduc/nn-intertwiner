from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

from pydantic import BaseModel, Field

# Reuse ExactRational if blackboard_ast.py is alongside; otherwise define inline.
try:
    from intertwiner.blackboard_ast import ExactRational
except ImportError:
    import math

    from pydantic import model_validator

    class ExactRational(BaseModel):  # type: ignore[no-redef]
        p: int
        q: int = 1

        @model_validator(mode="after")
        def _normalize(self) -> Any:
            if self.q == 0:
                raise ValueError("Denominator cannot be zero.")
            if self.p == 0:
                self.q = 1
                return self
            if self.q < 0:
                self.p, self.q = -self.p, -self.q
            g = math.gcd(abs(self.p), self.q)
            self.p //= g
            self.q //= g
            return self

        def to_fraction(self) -> Fraction:
            return Fraction(self.p, self.q)

# =============================================================================
# 1. Minimal Blackboard Interface Models (Compatible with Schema Definitions)
# =============================================================================

class AlgebraicSpecRef(BaseModel):
    """Subset of AlgebraicSpec fields required by the GAP Lie verifier."""
    canonical_hash: str
    clifford_signature: tuple[int, int, int] = (0, 0, 0)
    cartan_type: str
    subgroup_cartan: str | None = None

class DynamicalSpecRef(BaseModel):
    """Subset of DynamicalInvariantSpec fields required by the GAP Lie verifier."""
    canonical_hash: str
    generator_names: list[str] | None = None
    structure_constants: dict[str, ExactRational] = Field(default_factory=dict)

class VerificationCertificate(BaseModel):
    target_hash: str
    verifier_engine: Literal[
        "SYMPY",
        "GAP",
        "GAP_SLA",
        "GAP_SLA_CHAIN",
        "CHAIN_COMPLEX",
        "FP64_INTEGRATOR",
        "PYTORCH_SPINOR",
        "STIM_OOD",
        "LEAN4",
        "SAGEMATH",
    ] = "GAP"
    verdict: Literal["PASS", "FAIL", "TIMEOUT", "UNDECIDED"]
    checked_axioms: list[str]
    proof_or_log_hash: str
    counterexample_witness: dict[str, Any] | None = None

@dataclass(frozen=True)
class GapLieAnalysis:
    dim: int
    jacobi_ok: bool
    jacobi_counterexample: tuple[int, int, int] | None
    killing_matrix: list[list[Fraction]]
    killing_signature: tuple[int, int, int]
    radical_dim: int
    center_dim: int
    is_abelian: bool
    is_solvable: bool
    is_reductive: bool
    semisimple_dim: int
    semisimple_type_raw: str
    canonical_simple_factors: tuple[str, ...]
    raw_json: str
    gap_script: str
    semisimple_type_failed: bool = False
