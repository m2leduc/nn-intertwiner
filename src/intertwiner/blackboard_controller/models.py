from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Iterator, MutableSet
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

from intertwiner._contracts import ProducerName
from intertwiner.blackboard_worker import (
    ArtifactKind,
    EpistemicState,
)

ArmName = Literal["coset_chain", "higgs_vev", "rg_sindy", "yukawa_fit"]
_T = TypeVar("_T")


class BoundedOrderedSet(MutableSet[_T]):
    """Insertion-ordered bounded set with O(1) membership and LRU/FIFO eviction."""

    def __init__(self, iterable: Iterable[_T] = (), *, max_size: int = 4096) -> None:
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size!r}")
        self.max_size = int(max_size)
        self._data: dict[_T, None] = {}
        for item in iterable:
            self.add(item)

    def __contains__(self, value: object) -> bool:
        return value in self._data

    def __iter__(self) -> Iterator[_T]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def add(self, value: _T) -> None:
        if value in self._data:
            del self._data[value]
        self._data[value] = None
        self.trim()

    def discard(self, value: _T) -> None:
        self._data.pop(value, None)

    def trim(self, max_size: int | None = None) -> int:
        cap = self.max_size if max_size is None else max(1, int(max_size))
        evicted = 0
        while len(self._data) > cap:
            self._data.pop(next(iter(self._data)))
            evicted += 1
        return evicted

    def __repr__(self) -> str:
        return f"BoundedOrderedSet({list(self._data)!r}, max_size={self.max_size})"


def _fifo_trim_dict(mapping: dict[Any, Any], max_size: int) -> int:
    evicted = 0
    while len(mapping) > max_size:
        mapping.pop(next(iter(mapping)))
        evicted += 1
    return evicted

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
    scored_collisions: BoundedOrderedSet[str] = field(
        default_factory=lambda: BoundedOrderedSet(max_size=4096)
    )
    # MAP-Elites structural novelty niches (recorded only AFTER verification passes)
    discovered_niches: BoundedOrderedSet[tuple[Any, ...]] = field(
        default_factory=lambda: BoundedOrderedSet(max_size=4096)
    )
    # Tabu set of refuted hashes
    refuted_hashes: BoundedOrderedSet[str] = field(
        default_factory=lambda: BoundedOrderedSet(max_size=8192)
    )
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

    def evict_bounded(
        self,
        *,
        max_tracked_hashes: int = 8192,
        retain_tracked_hashes: int = 4096,
        max_pending_niches: int = 4096,
        max_seen_feedback_ids: int = 4096,
        max_repair_queue: int = 64,
    ) -> None:
        """Bound every in-memory map/set/queue for unbounded --rounds 0 daemon runs."""
        terminal_states = ("FORMALLY_PROVEN", "REFUTED")
        if len(self.seen_feedback_ids) > max_seen_feedback_ids:
            pruned = {fid for fid in self.seen_feedback_ids if fid >= self.last_seen_feedback_id}
            if len(pruned) > max_seen_feedback_ids:
                pruned = set(sorted(pruned)[-max_seen_feedback_ids:])
            self.seen_feedback_ids = pruned

        while len(self.repair_queue) > max_repair_queue:
            self.repair_queue.popleft()

        if len(self.submitted_by_arm) > max_tracked_hashes:
            # First evict oldest terminal hashes (plus all companion maps) down to retain_tracked_hashes
            retain = min(retain_tracked_hashes, max_tracked_hashes)
            for sh in list(self.submitted_by_arm.keys())[:-retain]:
                if self.scored_state_by_hash.get(sh) in terminal_states:
                    self.submitted_by_arm.pop(sh, None)
                    self.submitted_weight_by_hash.pop(sh, None)
                    self.scored_state_by_hash.pop(sh, None)
                    self.pending_niche_by_hash.pop(sh, None)
            # Hard ceiling: if workers are paused/offline, evict oldest remaining hashes too
            while len(self.submitted_by_arm) > max_tracked_hashes:
                oldest = next(iter(self.submitted_by_arm))
                self.submitted_by_arm.pop(oldest, None)
                self.submitted_weight_by_hash.pop(oldest, None)
                self.scored_state_by_hash.pop(oldest, None)
                self.pending_niche_by_hash.pop(oldest, None)

        _fifo_trim_dict(self.scored_state_by_hash, max_tracked_hashes)
        _fifo_trim_dict(self.submitted_weight_by_hash, max_tracked_hashes)
        _fifo_trim_dict(self.pending_niche_by_hash, max_pending_niches)

        if isinstance(self.refuted_hashes, BoundedOrderedSet):
            self.refuted_hashes.trim()
        if isinstance(self.scored_collisions, BoundedOrderedSet):
            self.scored_collisions.trim()
        if isinstance(self.discovered_niches, BoundedOrderedSet):
            self.discovered_niches.trim()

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
