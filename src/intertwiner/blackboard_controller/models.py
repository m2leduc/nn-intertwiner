from __future__ import annotations

import json
import math
import re
from collections import deque
from collections.abc import Iterable, Iterator, MutableSet, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

from intertwiner._contracts import CounterexampleRow, ProducerName
from intertwiner._shared import validate_sha256_hex
from intertwiner.blackboard_worker import (
    ArtifactKind,
    EpistemicState,
    GateEvaluationResult,
    validate_declared_anomaly_fields,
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
_SYMBOLIC_PASS_ENGINES: frozenset[str] = frozenset({
    "SYMPY",
    "GAP",
    "GAP_SLA",
    "GAP_SLA_CHAIN",
    "CHAIN_COMPLEX",
})
_RAW_LATENT_KEYS: frozenset[str] = frozenset({"raw_latent", "hidden_state", "embedding_vector"})
_RAW_LATENT_RE = re.compile(r'"(raw_latent|hidden_state|embedding_vector)"\s*:')


def validate_inmemory_submission(payload: dict[str, Any], parent_hashes: Sequence[str]) -> None:
    """Enforce SQL content-address and chk_no_raw_latents schema contracts for InMemoryBlackboardStore."""
    for p_hash in parent_hashes:
        validate_sha256_hex(p_hash, label="parent_hash")
    raw_json = json.dumps(payload, allow_nan=False, ensure_ascii=True)
    if any(k in payload for k in _RAW_LATENT_KEYS) or _RAW_LATENT_RE.search(raw_json):
        raise ValueError(
            "chk_no_raw_latents violated: raw_latent, hidden_state, and embedding_vector are illegal."
        )


# Mirror of PostgreSQL epistemic_state_rank() in sql/01_blackboard_schema.sql, so the
# in-memory store enforces the same monotonic-rank / terminal-state guards as the
# verification_certificates trigger instead of diverging from it.
EPISTEMIC_STATE_RANK: dict[str, int] = {
    "REFUTED": -1,
    "CONJECTURED": 0,
    "NUMERICAL_PASS": 1,
    "SYMBOLIC_PASS": 2,
    "FORMALLY_PROVEN": 3,
}


def extract_violation_code(witness: Any) -> str:
    """Primary violation code of a counterexample witness (PG trigger parity)."""
    if not isinstance(witness, dict):
        return "VERIFICATION_FAILED"
    raw = witness.get("violation")
    if not raw:
        fails = witness.get("failures")
        if isinstance(fails, list) and fails and isinstance(fails[0], dict):
            raw = fails[0].get("violation")
    return str(raw) if raw else "VERIFICATION_FAILED"


def apply_gate_result(
    store: Any,
    c_hash: str,
    *,
    artifact_kind: ArtifactKind,
    producer_module: ProducerName,
    ood_regime_tag: str,
    payload: dict[str, Any],
    invariance_class: Literal["STRICT_INVARIANT", "EQUIVARIANT_TENSOR", "GAUGE_FIXED_REP"],
    gate_res: GateEvaluationResult,
) -> None:
    """
    Apply a gate result to the in-memory store, mirroring the PostgreSQL
    verification_certificates trigger (trg_apply_verification_certificate):
    monotonic rank-only upgrades on PASS, REFUTED transition on FAIL, and
    contradictory certificates rejected on terminal states (P0002 parity).
    """
    if gate_res.verdict == "PASS":
        if gate_res.granted_state not in _PASS_STATES:
            raise ValueError(
                f"chk_pass_requires_granted_state violated: PASS requires granted_state in "
                f"{sorted(_PASS_STATES)}, got {gate_res.granted_state!r}."
            )
        if gate_res.counterexample_witness is not None:
            raise ValueError("chk_pass_forbids_witness violated: PASS cannot carry a counterexample witness.")
        if gate_res.granted_state == "FORMALLY_PROVEN" and gate_res.verifier_engine != "LEAN4":
            raise ValueError(
                f"chk_formally_proven_requires_lean4 violated: engine={gate_res.verifier_engine!r}."
            )
        if (
            gate_res.granted_state == "SYMBOLIC_PASS"
            and gate_res.verifier_engine not in _SYMBOLIC_PASS_ENGINES
        ):
            raise ValueError(
                f"chk_symbolic_pass_requires_symbolic_engine violated: engine={gate_res.verifier_engine!r}."
            )
        if artifact_kind == "ALGEBRAIC_SPEC" and gate_res.granted_state in ("SYMBOLIC_PASS", "FORMALLY_PROVEN"):
            anom_failures = validate_declared_anomaly_fields(payload)
            if anom_failures:
                raise ValueError(
                    f"chk_algebraic_anomaly_free_on_pass violated: {anom_failures[0]['violation']}."
                )
    else:
        if gate_res.granted_state is not None:
            raise ValueError(
                f"chk_nonpass_forbids_granted_state violated: verdict={gate_res.verdict!r}, "
                f"granted_state={gate_res.granted_state!r}."
            )
        if gate_res.verdict == "FAIL" and gate_res.counterexample_witness is None:
            raise ValueError("chk_fail_requires_witness violated: FAIL requires counterexample_witness.")

    cur_state = store.artifacts[c_hash].epistemic_state
    if gate_res.verdict == "PASS" and gate_res.granted_state is not None:
        if cur_state not in ("FORMALLY_PROVEN", "REFUTED") and (
            EPISTEMIC_STATE_RANK.get(gate_res.granted_state, -99)
            > EPISTEMIC_STATE_RANK.get(cur_state, -99)
        ):
            store.artifacts[c_hash] = BlackboardArtifactRow(
                canonical_hash=c_hash,
                artifact_kind=artifact_kind,
                producer_module=producer_module,
                epistemic_state=gate_res.granted_state,
                ood_regime_tag=ood_regime_tag,
                payload=payload,
            )
        # Attribute derived_exprs to the artifact's actual producer_module (matching Postgres view)
        if invariance_class != "GAUGE_FIXED_REP":
            for expr in gate_res.derived_exprs:
                store.expr_index.setdefault(expr.expr_hash, []).append((c_hash, producer_module))
    elif gate_res.verdict == "FAIL" and gate_res.counterexample_witness is not None:
        # PG rejects a FAIL certificate on FORMALLY_PROVEN (P0002) and skips the REFUTED
        # transition + feedback insert when already REFUTED.
        if cur_state == "FORMALLY_PROVEN" or cur_state == "REFUTED":
            return
        store.artifacts[c_hash] = BlackboardArtifactRow(
            canonical_hash=c_hash,
            artifact_kind=artifact_kind,
            producer_module=producer_module,
            epistemic_state="REFUTED",
            ood_regime_tag=ood_regime_tag,
            payload=payload,
        )
        fb = CounterexampleRow(
            feedback_id=store._next_fb_id,
            target_hash=c_hash,
            target_producer=producer_module,
            violation_code=extract_violation_code(gate_res.counterexample_witness),
            witness=gate_res.counterexample_witness,
        )
        store._next_fb_id += 1
        store.feedback_rows.append((fb, False))
