from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal

from intertwiner.blackboard_worker import (
    ArtifactKind,
    EpistemicState,
)

ArmName = Literal["coset_chain", "higgs_vev", "rg_sindy"]
ProducerName = Literal[
    "clifford_gatr", "equivariant_gnn", "jet_sindy", "rg_generator", "bridge_opt", "verifier"
]

# =============================================================================
# 1. Controller Records, UCB1 Arm Stats & Counterexample Repair Memory
# =============================================================================

@dataclass(frozen=True)
class BlackboardArtifactRow:
    canonical_hash: str
    artifact_kind: ArtifactKind
    producer_module: ProducerName
    epistemic_state: EpistemicState
    ood_regime_tag: str
    payload: dict[str, Any]

@dataclass(frozen=True)
class CounterexampleRow:
    feedback_id: int
    target_hash: str
    target_producer: ProducerName
    violation_code: str
    witness: dict[str, Any]

@dataclass(frozen=True)
class CrossModelMatchRow:
    expr_hash: str
    artifact_count: int
    producers: tuple[str, ...]
    artifact_hashes: tuple[str, ...]

@dataclass
class RepairTicket:
    source_feedback_id: int
    failed_hash: str
    violation_code: str
    target_arm: ArmName
    patch_hint: dict[str, Any]

@dataclass
class ArmStats:
    pulls: int = 0
    reward_sum: float = 0.0
    passes: int = 0
    fails: int = 0

    def ucb1_score(self, total_pulls: int, exploration_c: float = 1.35) -> float:
        if self.pulls == 0:
            return float("inf")
        mean = self.reward_sum / self.pulls
        return mean + exploration_c * math.sqrt(math.log(max(2, total_pulls)) / self.pulls)

@dataclass
class SearchMemory:
    """In-process search state updated from PostgreSQL verified artifacts & feedback."""
    arms: dict[ArmName, ArmStats] = field(
        default_factory=lambda: {
            "coset_chain": ArmStats(),
            "higgs_vev": ArmStats(),
            "rg_sindy": ArmStats(),
        }
    )
    # Maps canonical_hash -> arm_name, per-pull weight, and highest scored epistemic state
    submitted_by_arm: dict[str, ArmName] = field(default_factory=dict)
    submitted_weight_by_hash: dict[str, float] = field(default_factory=dict)
    scored_state_by_hash: dict[str, EpistemicState] = field(default_factory=dict)
    pending_niche_by_hash: dict[str, tuple[Any, ...]] = field(default_factory=dict)
    scored_collisions: set[str] = field(default_factory=set)
    # MAP-Elites structural novelty niches (recorded only AFTER verification passes)
    discovered_niches: set[tuple[Any, ...]] = field(default_factory=set)
    # Tabu set of refuted hashes
    refuted_hashes: set[str] = field(default_factory=set)
    # Adaptive numerical hyperparameters refined by counterexamples
    rg_flow_dt: float = 0.25
    rg_lattice_L: int = 6
    sindy_poly_degree: int = 2
    sindy_threshold: float = 1e-3
    # Priority queue of deterministic repairs compiled from counterexample_feedback
    repair_queue: deque[RepairTicket] = field(default_factory=deque)
    # Non-destructive cursor so search repair does not steal consumed_by_training from neural trainers
    last_seen_feedback_id: int = 0
    seen_feedback_ids: set[int] = field(default_factory=set)
    consecutive_repairs: int = 0

    @property
    def total_pulls(self) -> int:
        return sum(a.pulls for a in self.arms.values())

# =============================================================================
# 4. Outer Search Controller (Ingest -> Compile Repairs -> UCB1 -> Publish)
# =============================================================================

@dataclass(frozen=True)
class ControllerRoundSummary:
    round_index: int
    selected_arm: ArmName
    was_repair: bool
    submitted_hashes: tuple[str, ...]
    counterexamples_ingested: int
    cross_model_matches: int
    discovered_niches_total: int

_EPISTEMIC_REWARD: dict[EpistemicState, float] = {
    "CONJECTURED": 0.0,
    "NUMERICAL_PASS": 0.45,
    "SYMBOLIC_PASS": 0.75,
    "FORMALLY_PROVEN": 1.0,
    "REFUTED": -0.5,
}
_PASS_STATES: frozenset[EpistemicState] = frozenset({
    "NUMERICAL_PASS",
    "SYMBOLIC_PASS",
    "FORMALLY_PROVEN",
})
