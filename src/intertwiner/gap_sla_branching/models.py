from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from intertwiner.blackboard_ast import ExactRational

# =============================================================================
# 1. Extended Blackboard Models for Coset Embeddings, Branching & Anomalies
# =============================================================================

class CosetEmbeddingSpec(BaseModel):
    """
    Specifies how H = K (+) u(1)^t embeds inside a simple Lie algebra G.
      - mode="regular_levi": Omit 1-based Bourbaki simple root(s) of G to form
        the Levi subalgebra K and its commuting Cartan u(1)^t centralizer
        (e.g., E6 omit [6] -> D5 x U(1); A4 omit [3] -> A2 x A1 x U(1);
        A1 omit [1] -> U(1) pure-Cartan breaking). Pure-Cartan breaking omitting
        all simple roots is supported for A1 -> U(1) only; higher-rank algebras
        (rank >= 2) must leave at least one simple root retained.
      - mode="sla_database": Look up K in SLA's LieAlgebraAndSubalgebras(G)
        database by subgroup_cartan (and optional sla_subalg_index or
        expected_embedding_indices), covering equal-rank maximal and special
        S-subalgebras (e.g., E8 -> E6 x A2, D5 -> A3 x A1 x A1, E6 -> F4).

    Note:
        ``expected_embedding_indices`` is paired against the canonicalized
        target simple factors sorted by ``(-rank, family)`` (e.g., ``A3``
        before ``A1``), **not** the textual order in ``subgroup_cartan``.
    """
    mode: Literal["regular_levi", "sla_database"] = "regular_levi"
    omit_bourbaki_roots: list[int] = Field(default_factory=list)
    sla_subalg_index: int | None = None
    expected_embedding_indices: list[ExactRational] | None = None

class ReductiveIrrep(BaseModel):
    """Canonical Bourbaki Dynkin labels for K plus exact rational u(1)^t charges."""
    dynkin_labels: list[int]
    u1_charges: list[ExactRational] = Field(default_factory=list)

    @field_validator("dynkin_labels")
    @classmethod
    def _validate_nonneg_dynkin(cls, value: list[int]) -> list[int]:
        if any(x < 0 for x in value):
            raise ValueError(f"Dynkin labels must be non-negative, got {value}.")
        return value

class ReductiveBranchingRule(BaseModel):
    """Expected decomposition of one parent G-irrep under H = K (+) u(1)^t."""
    parent_irrep: list[int]  # Bourbaki Dynkin labels of G
    children: list[tuple[ReductiveIrrep, int]]  # (child_irrep, multiplicity)

    @field_validator("parent_irrep")
    @classmethod
    def _validate_nonneg_parent(cls, value: list[int]) -> list[int]:
        if any(x < 0 for x in value):
            raise ValueError(f"Parent Dynkin labels must be non-negative, got {value}.")
        return value

    @field_validator("children")
    @classmethod
    def _validate_positive_multiplicities(
        cls, value: list[tuple[ReductiveIrrep, int]]
    ) -> list[tuple[ReductiveIrrep, int]]:
        for idx, (_child, mult) in enumerate(value):
            if mult <= 0:
                raise ValueError(
                    f"Branching rule child at index {idx} has non-positive multiplicity {mult}; "
                    "expected a positive integer."
                )
        return value

class ChiralMultiplet(BaseModel):
    """Left-handed Weyl fermion multiplet in parent G to test for H-anomalies."""
    parent_irrep: list[int]
    multiplicity: int = 1

    @field_validator("parent_irrep")
    @classmethod
    def _validate_nonneg_parent(cls, value: list[int]) -> list[int]:
        if any(x < 0 for x in value):
            raise ValueError(f"Parent Dynkin labels must be non-negative, got {value}.")
        return value

    @field_validator("multiplicity")
    @classmethod
    def _validate_positive_multiplicity(cls, value: int) -> int:
        if value <= 0:
            raise ValueError(
                f"ChiralMultiplet multiplicity must be positive, got {value}."
            )
        return value

class CosetAlgebraicSpec(BaseModel):
    """AlgebraicSpec slice verified by GAP SLA branching + anomaly gates."""
    canonical_hash: str
    cartan_type: str               # Parent simple algebra G, e.g., "E6", "A4"
    subgroup_cartan: str           # Target reductive H, e.g., "D5 + U1", "A2 + A1 + U1"
    embedding: CosetEmbeddingSpec
    branching_rules: list[ReductiveBranchingRule] = Field(default_factory=list)
    chiral_spectrum: list[ChiralMultiplet] = Field(default_factory=list)
    anomaly_cubic_gauge: ExactRational = Field(default_factory=lambda: ExactRational(p=0, q=1))
    anomaly_mixed_grav: ExactRational = Field(default_factory=lambda: ExactRational(p=0, q=1))
    witten_su2_parity: Literal[0, 1] = 0

@dataclass(frozen=True)
class BranchingTerm:
    factor_weights: tuple[tuple[int, ...], ...]   # One Bourbaki Dynkin tuple per simple factor of K
    factor_dims: tuple[int, ...]                  # Exact dim of each simple factor irrep
    u1_charges: tuple[Fraction, ...]              # Exact rational eigenvalues of cc
    multiplicity: int

    @property
    def flat_dynkin(self) -> tuple[int, ...]:
        return tuple(x for w in self.factor_weights for x in w)

    @property
    def total_dim(self) -> int:
        d = 1
        for x in self.factor_dims:
            d *= x
        return d

@dataclass(frozen=True)
class AnomalyReport:
    cubic_nonabelian: dict[str, Fraction]         # [G_a]^3 (A_{n>=2}, D_3 = A_3)
    mixed_gauge_u1: dict[str, Fraction]           # [G_a]^2 U(1)_alpha
    cubic_u1: dict[str, Fraction]                 # U(1)_a U(1)_b U(1)_c
    mixed_grav_u1: dict[str, Fraction]            # [Grav]^2 U(1)_alpha
    witten_z2_by_factor: dict[str, int]           # mod 2 parity for A1 / B1 / B2 / C_n factors
    all_local_vanish: bool
    all_global_vanish: bool

    def to_witness_dict(self) -> dict[str, Any]:
        return {
            "cubic_nonabelian": {k: str(v) for k, v in self.cubic_nonabelian.items() if v != 0},
            "mixed_gauge_u1": {k: str(v) for k, v in self.mixed_gauge_u1.items() if v != 0},
            "cubic_u1": {k: str(v) for k, v in self.cubic_u1.items() if v != 0},
            "mixed_grav_u1": {k: str(v) for k, v in self.mixed_grav_u1.items() if v != 0},
            "witten_z2_by_factor": {k: v for k, v in self.witten_z2_by_factor.items() if v != 0},
        }

# =============================================================================
# 3. Unified GAP SLA Script Generator & Subprocess Driver (Shared with Chain)
# =============================================================================

class GapSlaDefinitiveRejectionError(RuntimeError):
    """Raised when GAP SLA's complete subalgebra database definitively refutes an embedding."""

    def __init__(self, violation: str, detail: dict[str, Any] | None = None) -> None:
        self.violation = violation
        self.detail = dict(detail or {})
        super().__init__(f"GAP SLA definitive rejection: {violation}")


@dataclass(frozen=True)
class StepGapResult:
    """Canonical Bourbaki-ordered GAP SLA output for a single symmetry-breaking step."""
    parent_type: str
    parent_bilinear_mat: list[list[Fraction]]
    parent_dims_by_hw: dict[tuple[int, ...], int]
    subgroup_semisimple_type_raw: str
    child_simple_factors: tuple[tuple[str, int], ...]
    child_u1_dim: int
    dynkin_embedding_indices: tuple[Fraction, ...]
    local_projection_matrix: list[list[Fraction]]  # (rank(K) + dt) x rank(L)
    child_bilinear_mats: tuple[list[list[Fraction]], ...]
    branching_by_parent_hw: dict[tuple[int, ...], list[BranchingTerm]]
    raw_json: str
    gap_script: str

@dataclass(frozen=True)
class SlaBranchingAnalysis:
    parent_type: str
    subgroup_semisimple_type_raw: str
    simple_factors: tuple[tuple[str, int], ...]
    u1_dim: int
    dynkin_embedding_indices: tuple[Fraction, ...]
    projection_matrix_bourbaki: list[list[Fraction]]  # (rank(K) + t) x rank(G)
    factor_bilinear_mats: tuple[list[list[Fraction]], ...]
    branching_by_parent_hw: dict[tuple[int, ...], list[BranchingTerm]]
    raw_json: str
    gap_script: str
