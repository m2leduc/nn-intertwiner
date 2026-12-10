from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from pydantic import BaseModel, Field

from intertwiner.blackboard_ast import ExactRational
from intertwiner.gap_sla_branching import (
    AnomalyReport,
    BranchingTerm,
    ChiralMultiplet,
    CosetEmbeddingSpec,
    ReductiveBranchingRule,
)

# =============================================================================
# 1. Multi-Step Symmetry-Breaking Chain Schema
# =============================================================================

class ChainStepSpec(BaseModel):
    """
    One symmetry-breaking transition inside a multi-step GUT chain.

    Note:
        In ``regular_levi`` mode, pure-Cartan breaking omitting all simple roots
        is supported for ``A1 -> U1`` (e.g., ``SU(2)_R -> U(1)_R`` in Pati-Salam
        and Left-Right chains); higher-rank factors must retain at least one
        simple root per step.
    """
    step_name: str
    target_factor_index: int = 0  # Index into currently active simple factors
    target_subgroup_cartan: str   # Expected subgroup of the broken factor, e.g. "D5 + U1" or "U1"
    embedding: CosetEmbeddingSpec
    u1_labels: list[str] = Field(default_factory=list)
    u1_scale_factors: list[ExactRational] | None = None  # Optional explicit charge scaling
    expected_branching_rules: list[ReductiveBranchingRule] = Field(default_factory=list)
    require_anomaly_free: bool = True

class SymmetryBreakingChainSpec(BaseModel):
    """Full UV -> ... -> IR symmetry-breaking chain attached to AlgebraicSpec."""
    canonical_hash: str
    uv_cartan_type: str  # Simple UV algebra G_0, e.g. "E6", "E8", "D5"
    steps: list[ChainStepSpec]
    chiral_spectrum: list[ChiralMultiplet] = Field(default_factory=list)
    orthogonalize_multi_u1: bool = True
    normalize_u1_primitive: bool = False  # If True and no explicit scale, clear denoms/GCD

# =============================================================================
# 3. Projection Composition, Inductive Branching & Multi-U(1) Comparator
# =============================================================================

@dataclass(frozen=True)
class ChainStageReport:
    step_index: int
    step_name: str
    active_simple_factors: tuple[tuple[str, int], ...]
    u1_labels: tuple[str, ...]
    step_lifted_matrix: list[list[Fraction]]      # P_hat_s
    composed_projection_matrix: list[list[Fraction]]  # P_total_s (from UV G_0)
    u1_killing_gram: list[list[Fraction]]         # P_U1 @ G_coroot @ P_U1^T
    u1_gut_normalizations: dict[str, Fraction]    # k_alpha = 2 * (Q_alpha, Q_alpha)_G0
    u1_semisimple_cross_gram: list[list[Fraction]]
    is_u1_orthogonal: bool
    is_u1_centralizing: bool
    branching_by_uv_hw: dict[tuple[int, ...], list[BranchingTerm]]
    anomaly_report: AnomalyReport | None
    active_dynkin_embedding_indices: tuple[Fraction, ...] = ()

@dataclass(frozen=True)
class ChainAnalysis:
    uv_type: str
    uv_coroot_metric: list[list[Fraction]]
    stages: tuple[ChainStageReport, ...]
    final_projection_matrix: list[list[Fraction]]
    final_u1_killing_gram: list[list[Fraction]]
    final_u1_gut_normalizations: dict[str, Fraction]
    combined_log_hash: str
    final_dynkin_embedding_indices: tuple[Fraction, ...] = ()
    used_step_results_override: bool = False
