from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import random
import signal
import uuid
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import torch

from intertwiner.blackboard_worker import (
    ArtifactKind,
    BlackboardGateway,
    EpistemicState,
    GateEvaluationResult,
    VerificationGateDispatcher,
    canonical_payload_hash,
    extract_indexed_exprs,
)
from intertwiner.clifford_spinor_bridge import build_spin10_u5_or_sm_bivectors
from intertwiner.clifford_yukawa_higgs import (
    Spin10SMMassAnalyzer,
    Spin10YukawaBasis,
    analyze_higgs_breaking_pattern,
)
from intertwiner.equivariant_simplicial_gnn import (
    run_qec_tanner_rg_experiment,
    run_su2_simplicial_rg_experiment,
)
from intertwiner.gap_lie_verifier import AlgebraicSpecRef
from intertwiner.gap_sla_branching import (
    ChiralMultiplet,
    CosetAlgebraicSpec,
    CosetEmbeddingSpec,
)
from intertwiner.gap_sla_chain import ChainStepSpec, SymmetryBreakingChainSpec
from intertwiner.jet_sindy_poincare import analyze_jet_trajectories

logger = logging.getLogger(__name__)

psycopg: Any
dict_row: Any
try:
    import psycopg as _psycopg
    from psycopg.rows import dict_row as _dict_row

    psycopg = _psycopg
    dict_row = _dict_row
except ImportError:
    psycopg = None
    dict_row = None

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
# 2. Storage Backend Protocol (PostgreSQL v3 + Zero-Dependency In-Memory Mock)
# =============================================================================

class BlackboardStore(Protocol):
    async def fetch_artifacts(
        self,
        *,
        kinds: Sequence[ArtifactKind] | None = None,
        states: Sequence[EpistemicState] | None = None,
        limit: int = 100,
    ) -> list[BlackboardArtifactRow]: ...

    async def fetch_artifacts_by_hashes(
        self,
        hashes: Sequence[str],
    ) -> dict[str, BlackboardArtifactRow]: ...

    async def fetch_cross_model_matches(self, limit: int = 50) -> list[CrossModelMatchRow]: ...

    async def claim_counterexamples(
        self,
        *,
        producers: Sequence[ProducerName] | None = None,
        limit: int = 32,
        mark_consumed: bool = True,
        after_id: int = 0,
    ) -> list[CounterexampleRow]: ...

    async def submit(
        self,
        *,
        artifact_kind: ArtifactKind,
        payload: dict[str, Any],
        producer_module: ProducerName,
        model_version: str,
        precision_mode: Literal["bf16", "fp32", "fp64", "exact"],
        ood_regime_tag: str,
        invariance_class: Literal["STRICT_INVARIANT", "EQUIVARIANT_TENSOR", "GAUGE_FIXED_REP"],
        parent_hashes: Sequence[str] = (),
        residual_l2: float | None = None,
        precision_floor: float | None = None,
    ) -> str: ...

class PostgresBlackboardStore:
    """Production PostgreSQL store talking directly to blackboard_schema.sql."""

    def __init__(self, dsn: str) -> None:
        if psycopg is None:
            raise ImportError("Install psycopg v3 (`pip install 'psycopg[binary]'`) for PostgreSQL mode.")
        self.dsn = dsn
        self.gateway = BlackboardGateway(dsn)

    async def fetch_artifacts(
        self,
        *,
        kinds: Sequence[ArtifactKind] | None = None,
        states: Sequence[EpistemicState] | None = None,
        limit: int = 100,
    ) -> list[BlackboardArtifactRow]:
        clauses: list[str] = []
        params: list[Any] = []
        if kinds:
            clauses.append("artifact_kind = ANY(%s::artifact_kind_enum[])")
            params.append(list(kinds))
        if states:
            clauses.append("epistemic_state = ANY(%s::epistemic_state_enum[])")
            params.append(list(states))
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(limit)

        async with await psycopg.AsyncConnection.connect(self.dsn) as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    f"""
                    SELECT canonical_hash, artifact_kind, producer_module,
                           epistemic_state, ood_regime_tag, payload
                      FROM blackboard_artifacts
                      {where_sql}
                     ORDER BY updated_at DESC
                     LIMIT %s
                    """,
                    tuple(params),
                )
                rows = await cur.fetchall()
        return [
            BlackboardArtifactRow(
                canonical_hash=r["canonical_hash"].strip(),
                artifact_kind=r["artifact_kind"],
                producer_module=r["producer_module"],
                epistemic_state=r["epistemic_state"],
                ood_regime_tag=r["ood_regime_tag"],
                payload=r["payload"],
            )
            for r in rows
        ]

    async def fetch_artifacts_by_hashes(
        self,
        hashes: Sequence[str],
    ) -> dict[str, BlackboardArtifactRow]:
        unique_hashes = sorted({h.strip() for h in hashes if h})
        if not unique_hashes:
            return {}
        async with await psycopg.AsyncConnection.connect(self.dsn) as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """
                    SELECT canonical_hash, artifact_kind, producer_module,
                           epistemic_state, ood_regime_tag, payload
                      FROM blackboard_artifacts
                     WHERE canonical_hash = ANY(%s)
                    """,
                    (unique_hashes,),
                )
                rows = await cur.fetchall()
        return {
            r["canonical_hash"].strip(): BlackboardArtifactRow(
                canonical_hash=r["canonical_hash"].strip(),
                artifact_kind=r["artifact_kind"],
                producer_module=r["producer_module"],
                epistemic_state=r["epistemic_state"],
                ood_regime_tag=r["ood_regime_tag"],
                payload=r["payload"],
            )
            for r in rows
        }

    async def fetch_cross_model_matches(self, limit: int = 50) -> list[CrossModelMatchRow]:
        async with await psycopg.AsyncConnection.connect(self.dsn) as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """
                    SELECT expr_hash, artifact_count, producers, artifact_hashes
                      FROM v_cross_module_invariant_matches
                     ORDER BY artifact_count DESC
                     LIMIT %s
                    """,
                    (limit,),
                )
                rows = await cur.fetchall()
        return [
            CrossModelMatchRow(
                expr_hash=r["expr_hash"].strip(),
                artifact_count=int(r["artifact_count"]),
                producers=tuple(r["producers"]),
                artifact_hashes=tuple(h.strip() for h in r["artifact_hashes"]),
            )
            for r in rows
        ]

    async def claim_counterexamples(
        self,
        *,
        producers: Sequence[ProducerName] | None = None,
        limit: int = 32,
        mark_consumed: bool = True,
        after_id: int = 0,
    ) -> list[CounterexampleRow]:
        filter_sql = "AND target_producer = ANY(%s::producer_module_enum[])" if producers else ""
        if not mark_consumed:
            params_ro: list[Any] = [after_id]
            if producers:
                params_ro.append(list(producers))
            params_ro.append(limit)
            async with await psycopg.AsyncConnection.connect(self.dsn) as conn:
                async with conn.cursor(row_factory=dict_row) as cur:
                    await cur.execute(
                        f"""
                        SELECT feedback_id, target_hash, target_producer,
                               violation_code, witness
                          FROM counterexample_feedback
                         WHERE feedback_id > %s
                           {filter_sql}
                         ORDER BY feedback_id ASC
                         LIMIT %s
                        """,
                        tuple(params_ro),
                    )
                    rows = await cur.fetchall()
            return [
                CounterexampleRow(
                    feedback_id=int(r["feedback_id"]),
                    target_hash=r["target_hash"].strip(),
                    target_producer=r["target_producer"],
                    violation_code=r["violation_code"],
                    witness=r["witness"],
                )
                for r in rows
            ]

        params: list[Any] = [after_id]
        if producers:
            params.append(list(producers))
        params.append(limit)

        async with await psycopg.AsyncConnection.connect(self.dsn) as conn:
            async with conn.transaction():
                async with conn.cursor(row_factory=dict_row) as cur:
                    await cur.execute(
                        f"""
                        WITH batch AS (
                            SELECT feedback_id
                              FROM counterexample_feedback
                             WHERE NOT consumed_by_training
                               AND feedback_id > %s
                               {filter_sql}
                             ORDER BY feedback_id ASC
                             LIMIT %s
                               FOR UPDATE SKIP LOCKED
                        )
                        UPDATE counterexample_feedback f
                           SET consumed_by_training = TRUE,
                               consumed_at = now()
                          FROM batch
                         WHERE f.feedback_id = batch.feedback_id
                        RETURNING f.feedback_id, f.target_hash, f.target_producer,
                                  f.violation_code, f.witness
                        """,
                        tuple(params),
                    )
                    rows = await cur.fetchall()
        return [
            CounterexampleRow(
                feedback_id=int(r["feedback_id"]),
                target_hash=r["target_hash"].strip(),
                target_producer=r["target_producer"],
                violation_code=r["violation_code"],
                witness=r["witness"],
            )
            for r in rows
        ]

    async def submit(
        self,
        *,
        artifact_kind: ArtifactKind,
        payload: dict[str, Any],
        producer_module: ProducerName,
        model_version: str,
        precision_mode: Literal["bf16", "fp32", "fp64", "exact"],
        ood_regime_tag: str,
        invariance_class: Literal["STRICT_INVARIANT", "EQUIVARIANT_TENSOR", "GAUGE_FIXED_REP"],
        parent_hashes: Sequence[str] = (),
        residual_l2: float | None = None,
        precision_floor: float | None = None,
    ) -> str:
        return await self.gateway.submit_artifact(
            artifact_kind=artifact_kind,
            payload_obj=payload,
            producer_module=producer_module,
            model_version=model_version,
            precision_mode=precision_mode,
            ood_regime_tag=ood_regime_tag,
            invariance_class=invariance_class,
            parent_hashes=parent_hashes,
            residual_l2=residual_l2,
            precision_floor=precision_floor,
        )

class InMemoryBlackboardStore:
    """
    Zero-dependency in-memory blackboard mirroring blackboard_schema.sql triggers
    and invoking VerificationGateDispatcher synchronously on every submit().
    """

    def __init__(self, dispatcher: VerificationGateDispatcher | None = None) -> None:
        self.dispatcher = dispatcher or VerificationGateDispatcher()
        self.artifacts: dict[str, BlackboardArtifactRow] = {}
        self.parents: dict[str, list[str]] = {}
        self.expr_index: dict[str, list[tuple[str, ProducerName]]] = {}
        self.feedback_rows: list[tuple[CounterexampleRow, bool]] = []
        self._next_fb_id = 1

    async def fetch_artifacts(
        self,
        *,
        kinds: Sequence[ArtifactKind] | None = None,
        states: Sequence[EpistemicState] | None = None,
        limit: int = 100,
    ) -> list[BlackboardArtifactRow]:
        out = [
            row
            for row in reversed(list(self.artifacts.values()))
            if (not kinds or row.artifact_kind in kinds)
            and (not states or row.epistemic_state in states)
        ]
        return out[:limit]

    async def fetch_artifacts_by_hashes(
        self,
        hashes: Sequence[str],
    ) -> dict[str, BlackboardArtifactRow]:
        return {h: self.artifacts[h] for h in hashes if h in self.artifacts}

    async def fetch_cross_model_matches(self, limit: int = 50) -> list[CrossModelMatchRow]:
        matches: list[CrossModelMatchRow] = []
        for e_hash, refs in self.expr_index.items():
            valid_refs = [
                (ah, prod)
                for ah, prod in refs
                if self.artifacts[ah].epistemic_state
                in ("NUMERICAL_PASS", "SYMBOLIC_PASS", "FORMALLY_PROVEN")
            ]
            prods = sorted({p for _, p in valid_refs})
            if len(prods) >= 2:
                matches.append(
                    CrossModelMatchRow(
                        expr_hash=e_hash,
                        artifact_count=len({ah for ah, _ in valid_refs}),
                        producers=tuple(prods),
                        artifact_hashes=tuple(sorted({ah for ah, _ in valid_refs})),
                    )
                )
        return matches[:limit]

    async def claim_counterexamples(
        self,
        *,
        producers: Sequence[ProducerName] | None = None,
        limit: int = 32,
        mark_consumed: bool = True,
        after_id: int = 0,
    ) -> list[CounterexampleRow]:
        claimed: list[CounterexampleRow] = []
        for idx, (row, consumed) in enumerate(self.feedback_rows):
            if mark_consumed and consumed:
                continue
            if row.feedback_id <= after_id:
                continue
            if producers and row.target_producer not in producers:
                continue
            if mark_consumed:
                self.feedback_rows[idx] = (row, True)
            claimed.append(row)
            if len(claimed) >= limit:
                break
        return claimed

    async def submit(
        self,
        *,
        artifact_kind: ArtifactKind,
        payload: dict[str, Any],
        producer_module: ProducerName,
        model_version: str,
        precision_mode: Literal["bf16", "fp32", "fp64", "exact"],
        ood_regime_tag: str,
        invariance_class: Literal["STRICT_INVARIANT", "EQUIVARIANT_TENSOR", "GAUGE_FIXED_REP"],
        parent_hashes: Sequence[str] = (),
        residual_l2: float | None = None,
        precision_floor: float | None = None,
    ) -> str:
        c_hash = canonical_payload_hash(artifact_kind, payload)
        if c_hash in self.artifacts:
            return c_hash

        row = BlackboardArtifactRow(
            canonical_hash=c_hash,
            artifact_kind=artifact_kind,
            producer_module=producer_module,
            epistemic_state="CONJECTURED",
            ood_regime_tag=ood_regime_tag,
            payload=payload,
        )
        self.artifacts[c_hash] = row
        self.parents[c_hash] = [p for p in parent_hashes if p in self.artifacts]

        for expr in extract_indexed_exprs(artifact_kind, payload):
            self.expr_index.setdefault(expr.expr_hash, []).append((c_hash, producer_module))

        parent_dicts = [
            {
                "canonical_hash": p_h,
                "artifact_kind": self.artifacts[p_h].artifact_kind,
                "epistemic_state": self.artifacts[p_h].epistemic_state,
                "payload": self.artifacts[p_h].payload,
            }
            for p_h in self.parents[c_hash]
        ]
        if artifact_kind == "BRIDGE_MORPHISM" and isinstance(payload, dict):
            seen_p = {p["canonical_hash"] for p in parent_dicts}
            for ep_key in ("source_hash", "target_hash"):
                ep_h = payload.get(ep_key)
                if (
                    isinstance(ep_h, str)
                    and ep_h.strip() in self.artifacts
                    and ep_h.strip() not in seen_p
                ):
                    ep_row = self.artifacts[ep_h.strip()]
                    parent_dicts.append(
                        {
                            "canonical_hash": ep_row.canonical_hash,
                            "artifact_kind": ep_row.artifact_kind,
                            "epistemic_state": ep_row.epistemic_state,
                            "payload": ep_row.payload,
                        }
                    )
                    seen_p.add(ep_row.canonical_hash)

        gate_res: GateEvaluationResult = await asyncio.to_thread(
            self.dispatcher.evaluate,
            canonical_hash=c_hash,
            artifact_kind=artifact_kind,
            payload=payload,
            parents=parent_dicts,
            precision_floor=precision_floor,
        )

        # Mirror PostgreSQL verification_certificates trigger semantics
        if gate_res.verdict == "PASS" and gate_res.granted_state is not None:
            self.artifacts[c_hash] = BlackboardArtifactRow(
                canonical_hash=c_hash,
                artifact_kind=artifact_kind,
                producer_module=producer_module,
                epistemic_state=gate_res.granted_state,
                ood_regime_tag=ood_regime_tag,
                payload=payload,
            )
            # Attribute derived_exprs to the artifact's actual producer_module (matching Postgres view)
            for expr in gate_res.derived_exprs:
                self.expr_index.setdefault(expr.expr_hash, []).append((c_hash, producer_module))
        elif gate_res.verdict == "FAIL" and gate_res.counterexample_witness is not None:
            self.artifacts[c_hash] = BlackboardArtifactRow(
                canonical_hash=c_hash,
                artifact_kind=artifact_kind,
                producer_module=producer_module,
                epistemic_state="REFUTED",
                ood_regime_tag=ood_regime_tag,
                payload=payload,
            )
            raw_viol = gate_res.counterexample_witness.get("violation")
            if not raw_viol:
                fails_list = gate_res.counterexample_witness.get("failures")
                if isinstance(fails_list, list) and fails_list and isinstance(fails_list[0], dict):
                    raw_viol = fails_list[0].get("violation")
            viol = str(raw_viol) if raw_viol else "VERIFICATION_FAILED"
            fb = CounterexampleRow(
                feedback_id=self._next_fb_id,
                target_hash=c_hash,
                target_producer=producer_module,
                violation_code=viol,
                witness=gate_res.counterexample_witness,
            )
            self._next_fb_id += 1
            self.feedback_rows.append((fb, False))

        return c_hash

# =============================================================================
# 3. Domain Proposal Engines (Cosets/Chains, Spin(10) Higgs VEVs, RG + SINDy)
# =============================================================================

class ProposalEngine:
    """Generates executable physics hypotheses backed by the 9-module local stack."""

    def __init__(
        self,
        *,
        seed: int = 42,
        device: torch.device | None = None,
        ckpt_root_dir: str | Path | None = None,
    ) -> None:
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt_root_dir: Path | None = Path(ckpt_root_dir) if ckpt_root_dir is not None else None
        self._last_rg_model_version: str = "simplicial_gnn_v1"

        # Lazy-initialized Spin(10) Yukawa/Higgs engine (reused across rounds)
        self._spin10_basis: Spin10YukawaBasis | None = None
        self._spin10_sm: Spin10SMMassAnalyzer | None = None
        self._adjoint_45_library: dict[str, list[Fraction]] | None = None

        # Structured catalog of candidate coset embeddings & symmetry-breaking chains
        self._coset_catalog: list[dict[str, Any]] = [
            {
                "tag": "su5_sm_gen1",
                "kind": "ALGEBRAIC_SPEC",
                "cartan_type": "A4",
                "subgroup_cartan": "A2 + A1 + U1",
                "omit_roots": [3],
                "chiral_spectrum": [
                    ChiralMultiplet(parent_irrep=[0, 0, 0, 1], multiplicity=1),
                    ChiralMultiplet(parent_irrep=[0, 1, 0, 0], multiplicity=1),
                ],
            },
            {
                "tag": "so10_su5_u1x",
                "kind": "ALGEBRAIC_SPEC",
                "cartan_type": "D5",
                "subgroup_cartan": "A4 + U1",
                "omit_roots": [5],
                "chiral_spectrum": [
                    ChiralMultiplet(parent_irrep=[0, 0, 0, 1, 0], multiplicity=1),
                ],
            },
            {
                "tag": "e6_so10_u1psi",
                "kind": "ALGEBRAIC_SPEC",
                "cartan_type": "E6",
                "subgroup_cartan": "D5 + U1",
                "omit_roots": [6],
                "chiral_spectrum": [
                    ChiralMultiplet(parent_irrep=[1, 0, 0, 0, 0, 0], multiplicity=1),
                ],
            },
            {
                "tag": "e6_full_3step_chain",
                "kind": "SYMMETRY_CHAIN",
                "uv_cartan_type": "E6",
                "steps": [
                    ChainStepSpec(
                        step_name="E6_to_SO10_x_U1psi",
                        target_factor_index=0,
                        target_subgroup_cartan="D5 + U1",
                        embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[6]),
                        u1_labels=["U1_psi"],
                    ),
                    ChainStepSpec(
                        step_name="SO10_to_SU5_x_U1chi",
                        target_factor_index=0,
                        target_subgroup_cartan="A4 + U1",
                        embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[5]),
                        u1_labels=["U1_chi"],
                    ),
                    ChainStepSpec(
                        step_name="SU5_to_SM",
                        target_factor_index=0,
                        target_subgroup_cartan="A2 + A1 + U1",
                        embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[3]),
                        u1_labels=["U1_Y"],
                    ),
                ],
                "chiral_spectrum": [
                    ChiralMultiplet(parent_irrep=[1, 0, 0, 0, 0, 0], multiplicity=3),
                ],
            },
            {
                "tag": "su3_to_su2_u1_seed",
                "kind": "ALGEBRAIC_SPEC",
                "cartan_type": "A2",
                "subgroup_cartan": "A1 + U1",
                "omit_roots": [2],
                "chiral_spectrum": [
                    ChiralMultiplet(parent_irrep=[1, 0], multiplicity=1),
                    ChiralMultiplet(parent_irrep=[0, 1], multiplicity=1),
                ],
            },
        ]
        self._coset_cursor = 0

        # Structured Spin(10) Higgs VEV texture templates (mutated by the controller)
        self._higgs_templates: list[dict[str, Any]] = [
            {"name": "DeltaR_126_only", "yuk": ["Delta_R_126"], "adj": []},
            {"name": "DeltaR_126_plus_45Y", "yuk": ["Delta_R_126"], "adj": ["U1_Y"]},
            {"name": "LeftRight_45BL", "yuk": [], "adj": ["B_minus_L"]},
            {"name": "LeftRight_plus_T3R", "yuk": [], "adj": ["B_minus_L", "T3R"]},
            {"name": "Flipped_SU5_45", "yuk": [], "adj": ["U1_X_flipped"]},
            {"name": "Full_EW_10_126", "yuk": ["Delta_R_126", "Hu_10", "Hd_10", "Sigma_d_126"], "adj": ["U1_Y"]},
            {"name": "GeorgiJarlskog_126_EW", "yuk": ["Delta_R_126", "Sigma_u_126", "Sigma_d_126"], "adj": ["U1_Y"]},
        ]
        self._higgs_cursor = 0

    def _ensure_spin10(self) -> tuple[Spin10YukawaBasis, Spin10SMMassAnalyzer, dict[str, list[Fraction]]]:
        if self._spin10_basis is None:
            self._spin10_basis = Spin10YukawaBasis(device=self.device)
            self._spin10_sm = Spin10SMMassAnalyzer(self._spin10_basis)
            alg, sm_names, sm_W, _ = build_spin10_u5_or_sm_bivectors("sm_u1x")
            F = Fraction

            def _biv(terms: dict[tuple[int, int], Fraction]) -> list[Fraction]:
                vec = [F(0)] * alg.m
                for (i, j), val in terms.items():
                    vec[alg.pair_to_idx[(i, j)]] += val
                return vec

            self._adjoint_45_library = {
                "U1_Y": sm_W[sm_names.index("U1_Y")],
                "U1_X": sm_W[sm_names.index("U1_X")],
                # Centralizer of B-L = SU(3)_C x SU(2)_L x SU(2)_R x U(1)_{B-L} (dim 15)
                "B_minus_L": _biv({(0, 1): F(2, 3), (2, 3): F(2, 3), (4, 5): F(2, 3)}),
                # Breaks SU(2)_R -> U(1)_{T3R}
                "T3R": _biv({(6, 7): F(-1, 2), (8, 9): F(-1, 2)}),
                # Flipped U(1)_X orientation (flips plane 4 relative to standard SU(5))
                "U1_X_flipped": _biv(
                    {(0, 1): F(-2, 1), (2, 3): F(-2, 1), (4, 5): F(-2, 1), (6, 7): F(-2, 1), (8, 9): F(2, 1)}
                ),
            }
        assert self._spin10_sm is not None and self._adjoint_45_library is not None
        return self._spin10_basis, self._spin10_sm, self._adjoint_45_library

    def _load_trained_su2_layer(self) -> tuple[Any | None, str]:
        if self.ckpt_root_dir is None or not self.ckpt_root_dir.exists():
            return None, "simplicial_gnn_v1"
        from intertwiner.equivariant_simplicial_gnn import GaugeEquivariantSimplicialLayer
        from intertwiner.training_generators_base import (
            CheckpointIntegrityError,
            ContentAddressedCheckpointStore,
        )

        try:
            cstore = ContentAddressedCheckpointStore(self.ckpt_root_dir)
            latest_h = cstore.get_latest_hash("su2_simplicial_rg")
            if latest_h is None:
                return None, "simplicial_gnn_v1"
            meta = cstore.load_metadata(latest_h)
            arch = meta.get("arch_config", {})
            layer = GaugeEquivariantSimplicialLayer(hidden_dim=int(arch.get("hidden_dim", 16)))
            man = cstore.load_into(layer, latest_h, device=self.device, verify_hash=True)
            return layer, man.model_version_tag
        except CheckpointIntegrityError:
            raise
        except (OSError, json.JSONDecodeError, KeyError, ValueError, RuntimeError) as exc:
            logger.warning("Skipping optional su2_simplicial_rg checkpoint: %s", exc)
            return None, "simplicial_gnn_v1"

    def _load_trained_qec_decoder(self) -> tuple[Any | None, str]:
        if self.ckpt_root_dir is None or not self.ckpt_root_dir.exists():
            return None, "tanner_bp_v1"
        from intertwiner.equivariant_simplicial_gnn import EquivariantTannerNeuralBP
        from intertwiner.training_generators_base import (
            CheckpointIntegrityError,
            ContentAddressedCheckpointStore,
        )

        try:
            cstore = ContentAddressedCheckpointStore(self.ckpt_root_dir)
            latest_h = cstore.get_latest_hash("qec_tanner_neural_bp")
            if latest_h is None:
                return None, "tanner_bp_v1"
            meta = cstore.load_metadata(latest_h)
            arch = meta.get("arch_config", {})
            bp = EquivariantTannerNeuralBP(n_iters=int(arch.get("n_iters", 8)))
            man = cstore.load_into(bp, latest_h, device=self.device, verify_hash=True)
            return bp, man.model_version_tag
        except CheckpointIntegrityError:
            raise
        except (OSError, json.JSONDecodeError, KeyError, ValueError, RuntimeError) as exc:
            logger.warning("Skipping optional qec_tanner_neural_bp checkpoint: %s", exc)
            return None, "tanner_bp_v1"

    # -------------------------------------------------------------------------
    # Proposal Track A: Coset Embeddings & Symmetry-Breaking Chains
    # -------------------------------------------------------------------------
    def build_coset_or_chain_proposal(
        self,
        memory: SearchMemory,
        *,
        repair: RepairTicket | None = None,
    ) -> tuple[ArtifactKind, dict[str, Any], ProducerName, str]:
        # Deterministic repair for anomalous AlgebraicSpec / SymmetryChain counterexamples
        if repair is not None and repair.violation_code in {
            "ANOMALY_CANCELLATION_FAILED",
            "STAGE_ANOMALY_CANCELLATION_FAILED",
            "NONZERO_ANOMALY_CUBIC_GAUGE",
            "NONZERO_ANOMALY_MIXED_GRAV",
            "NONZERO_WITTEN_SU2_PARITY",
        }:
            hint_cartan = repair.patch_hint.get("cartan_type", "A4")
            if hint_cartan == "A4":
                # Complete unbalanced SU(5) spectrum with exact anomaly-free 5bar + 10
                repaired = CosetAlgebraicSpec(
                    canonical_hash="pending",
                    cartan_type="A4",
                    subgroup_cartan="A2 + A1 + U1",
                    embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[3]),
                    chiral_spectrum=[
                        ChiralMultiplet(parent_irrep=[0, 0, 0, 1], multiplicity=1),
                        ChiralMultiplet(parent_irrep=[0, 1, 0, 0], multiplicity=1),
                    ],
                ).model_dump(mode="json")
                return "ALGEBRAIC_SPEC", repaired, "clifford_gatr", "repair_su5_anomaly_free"

            # Safe fallback: automatically anomaly-free Spin(10) -> SU(5) x U(1)_chi 16 coset
            repaired_d5 = CosetAlgebraicSpec(
                canonical_hash="pending",
                cartan_type="D5",
                subgroup_cartan="A4 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[5]),
                chiral_spectrum=[
                    ChiralMultiplet(parent_irrep=[0, 0, 0, 1, 0], multiplicity=1),
                ],
            ).model_dump(mode="json")
            return "ALGEBRAIC_SPEC", repaired_d5, "clifford_gatr", "repair_lift_to_d5_anomaly_free"

        # Normal exploration over catalog with generation-multiplicity scaling on repeat cycles
        # so content-address deduplication does not poison UCB1 with duplicate 0.0-reward pulls.
        cycle_idx = self._coset_cursor // len(self._coset_catalog)
        entry = self._coset_catalog[self._coset_cursor % len(self._coset_catalog)]
        self._coset_cursor += 1
        gen_scale = cycle_idx + 1

        scaled_spectrum = [
            ChiralMultiplet(
                parent_irrep=list(m.parent_irrep),
                multiplicity=m.multiplicity * gen_scale,
            )
            for m in entry["chiral_spectrum"]
        ]

        if entry["kind"] == "SYMMETRY_CHAIN":
            spec = SymmetryBreakingChainSpec(
                canonical_hash="pending",
                uv_cartan_type=entry["uv_cartan_type"],
                steps=entry["steps"],
                chiral_spectrum=scaled_spectrum,
                normalize_u1_primitive=True,
            ).model_dump(mode="json")
            return "SYMMETRY_CHAIN", spec, "clifford_gatr", f"{entry['tag']}_g{gen_scale}"

        spec = CosetAlgebraicSpec(
            canonical_hash="pending",
            cartan_type=entry["cartan_type"],
            subgroup_cartan=entry["subgroup_cartan"],
            embedding=CosetEmbeddingSpec(
                mode="regular_levi", omit_bourbaki_roots=list(entry["omit_roots"])
            ),
            chiral_spectrum=scaled_spectrum,
        ).model_dump(mode="json")
        return "ALGEBRAIC_SPEC", spec, "clifford_gatr", f"{entry['tag']}_g{gen_scale}"

    # -------------------------------------------------------------------------
    # Proposal Track B: Spin(10) Higgs VEV Textures -> BridgeMorphism
    # -------------------------------------------------------------------------
    def build_higgs_vev_proposal(
        self,
        memory: SearchMemory,
        verified_parents: Sequence[BlackboardArtifactRow],
        *,
        repair: RepairTicket | None = None,
    ) -> tuple[dict[str, Any], list[str], str, tuple[Any, ...]]:
        basis, sm_ana, adj_lib = self._ensure_spin10()

        yuk_map = {
            "Hu_10": sm_ana.M_Hu_10,
            "Hd_10": sm_ana.M_Hd_10,
            "Sigma_u_126": sm_ana.M_Sigma_u_126,
            "Sigma_d_126": sm_ana.M_Sigma_d_126,
            "Delta_R_126": sm_ana.M_Delta_R_126,
            "Delta_L_126": sm_ana.M_Delta_L_126,
        }

        if repair is not None:
            # Repair broken bridge by reverting to canonical SM-preserving Delta_R + 45_Y
            tpl: dict[str, Any] = {"name": "repair_SO10_to_SM", "yuk": ["Delta_R_126"], "adj": ["U1_Y"]}
        elif self._higgs_cursor < len(self._higgs_templates):
            tpl = self._higgs_templates[self._higgs_cursor]
            self._higgs_cursor += 1
        else:
            # Evolutionary mutation: combine Delta_R + random neutral Higgs texture + 1-2 adjoints
            ew_choices = ["Hu_10", "Hd_10", "Sigma_u_126", "Sigma_d_126", "Delta_L_126"]
            picked_yuk = ["Delta_R_126"] + self.rng.sample(ew_choices, k=self.rng.choice([1, 2]))
            picked_adj = self.rng.sample(list(adj_lib.keys()), k=self.rng.choice([0, 1, 2]))
            tpl = {
                "name": f"mut_{'_'.join(picked_yuk[:2])}_{self._higgs_cursor}",
                "yuk": picked_yuk,
                "adj": picked_adj,
            }
            self._higgs_cursor += 1

        yuk_mats: list[torch.Tensor] = []
        combined_ew = torch.zeros((16, 16), dtype=torch.complex128, device=self.device)
        for y_name in tpl["yuk"]:
            # Assign realistic hierarchical scales so mass ratios & seesaw remain well-conditioned
            scale = 1e14 if y_name == "Delta_R_126" else float(self.np_rng.uniform(1.0, 175.0))
            mat = scale * yuk_map[y_name]
            yuk_mats.append(mat)
            combined_ew = combined_ew + mat

        adj_vevs = [adj_lib[a_name] for a_name in tpl["adj"]]
        mass_rep = sm_ana.extract_fermion_masses(combined_ew) if yuk_mats else None

        # Anchor provenance to a verified AlgebraicSpec parent if available
        alg_parents = [
            p.canonical_hash
            for p in verified_parents
            if p.artifact_kind in ("ALGEBRAIC_SPEC", "SYMMETRY_CHAIN")
            and p.canonical_hash not in memory.refuted_hashes
        ]
        src_hash = alg_parents[0] if alg_parents else "uv_spin10_cl10_0"

        stage_name = str(tpl["name"])
        higgs_rep = analyze_higgs_breaking_pattern(
            basis,
            stage_name=stage_name,
            yukawa_vev_matrices=yuk_mats,
            adjoint_45_vevs=adj_vevs,
            source_hash=src_hash,
            mass_report=mass_rep,
            seed=self.rng.randint(1, 10_000),
        )
        niche = (
            "D5_higgs",
            higgs_rep.unbroken_dim,
            higgs_rep.u1_center_dim,
            higgs_rep.is_net_chiral,
        )
        parent_hashes = [src_hash] if alg_parents else []
        return higgs_rep.bridge.model_dump(mode="json"), parent_hashes, f"higgs_{stage_name}", niche

    # -------------------------------------------------------------------------
    # Proposal Track C: Equivariant Lattice RG -> Jet-Space SINDy Discovery
    # -------------------------------------------------------------------------
    def build_rg_and_sindy_experiment(
        self,
        memory: SearchMemory,
        verified_parents: Sequence[BlackboardArtifactRow],
        *,
        repair: RepairTicket | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], list[str], str, tuple[Any, ...]]:
        """
        Run a multi-basin SU(2) simplicial RG or Z2 QEC Tanner experiment conditioned
        on verified AlgebraicSpec parents, then pass trajectories straight into
        jet_sindy_poincare.analyze_jet_trajectories.
        """
        if repair is not None:
            if repair.violation_code == "INVARIANT_DRIFT_EXCEEDED":
                memory.rg_flow_dt = max(0.08, memory.rg_flow_dt * 0.65)
                memory.sindy_poly_degree = min(3, memory.sindy_poly_degree + 1)
            elif repair.violation_code == "JACOBI_IDENTITY_FAILED":
                # Tighten STLSQ sparsity threshold to suppress spurious bracket terms
                memory.sindy_threshold = min(5e-2, memory.sindy_threshold * 2.0)
                memory.rg_flow_dt = max(0.08, memory.rg_flow_dt * 0.8)
            elif repair.violation_code == "NON_COMPACT_REAL_FORM":
                # Refine lattice step size and keep compact SU(2) regime well-conditioned
                memory.rg_flow_dt = max(0.08, memory.rg_flow_dt * 0.75)
                memory.sindy_threshold = max(1e-4, memory.sindy_threshold * 0.5)

        # Look for a verified A1 (SU(2)) AlgebraicSpec on the blackboard
        a1_parent = next(
            (
                p
                for p in verified_parents
                if p.artifact_kind == "ALGEBRAIC_SPEC"
                and (
                    p.payload.get("cartan_type") == "A1"
                    or "A1" in str(p.payload.get("subgroup_cartan") or "")
                )
                and p.canonical_hash not in memory.refuted_hashes
            ),
            None,
        )

        mode = "su2" if (a1_parent is not None or self.rng.random() < 0.7) else "qec_z2"
        L_val = memory.rg_lattice_L

        if mode == "su2":
            alg_hash = a1_parent.canonical_hash if a1_parent is not None else "alg_a1_compact"
            alg_ref = AlgebraicSpecRef(canonical_hash=alg_hash, cartan_type="A1")
            trained_layer, su2_ver = self._load_trained_su2_layer()
            self._last_rg_model_version = su2_ver
            betas = [round(float(self.np_rng.uniform(1.8, 3.2)), 2) for _ in range(3)]
            jet_trajs = []
            last_art = None
            for idx, b0 in enumerate(betas):
                art = run_su2_simplicial_rg_experiment(
                    alg_ref,
                    L=L_val,
                    beta_bare=b0,
                    batch_size=10,
                    flow_steps=36,
                    flow_dt=memory.rg_flow_dt,
                    coarse_steps=1,
                    layer=trained_layer,
                    seed=self.rng.randint(1, 50_000) + idx,
                    device=self.device,
                )
                jet_trajs.append(art.jet_samples)
                last_art = art
            assert last_art is not None
            sym_order = ["a_su2_plaq", "a_su2_rect"]
            ood_tag = f"su2_L{L_val}_dt{memory.rg_flow_dt:.2f}"
            parent_hashes = [a1_parent.canonical_hash] if a1_parent is not None else []
        else:
            alg_ref = AlgebraicSpecRef(canonical_hash="alg_z2_toric", cartan_type="U1")
            trained_decoder, qec_ver = self._load_trained_qec_decoder()
            self._last_rg_model_version = qec_ver
            qec_art = run_qec_tanner_rg_experiment(
                alg_ref,
                L=L_val,
                n_shots=128,
                decoder=trained_decoder,
                seed=self.rng.randint(1, 50_000),
                device=self.device,
            )
            last_art = qec_art
            jet_trajs = [qec_art.jet_samples]
            sym_order = ["K_z2_eff", "syn_clear_eff"]
            ood_tag = f"qec_d{L_val}_zero_shot"
            parent_hashes = []

        dyn_art = analyze_jet_trajectories(
            jet_trajs,
            source_complex_hash=last_art.canonical_hash,
            symbol_order=sym_order,
            manifold_traj_index=0,
            sindy_poly_degree=memory.sindy_poly_degree,
            sindy_threshold=memory.sindy_threshold,
            invariant_poly_degree=2,
            include_inverse_invariants=False,
            sym_poly_degree=1,
            ai_poincare_steps=600,
            seed=self.rng.randint(1, 50_000),
            device=self.device,
        )

        # Alternate lattice scale across rounds to probe OOD scale invariance
        memory.rg_lattice_L = 8 if memory.rg_lattice_L == 6 else 6
        niche = (
            f"rg_{mode}",
            L_val,
            dyn_art.spec.invariant_count_gap,
            len(dyn_art.spec.symmetry_generators),
        )
        return (
            last_art.spec.model_dump(mode="json"),
            dyn_art.spec.model_dump(mode="json"),
            parent_hashes,
            ood_tag,
            niche,
        )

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

class OuterSearchController:
    """
    Lightweight outer hypothesis scheduler over PostgreSQL (or InMemoryBlackboardStore).
    Never accesses raw neural latents; steers search strictly via verified epistemic
    upgrades, cross-model ExprAST collisions, and counterexample witnesses.
    """

    def __init__(
        self,
        store: BlackboardStore,
        *,
        exploration_c: float = 1.35,
        seed: int = 42,
        device: torch.device | None = None,
        ckpt_root_dir: str | Path | None = None,
    ) -> None:
        self.store = store
        self.exploration_c = exploration_c
        self.memory = SearchMemory()
        self.ckpt_root_dir: Path | None = Path(ckpt_root_dir) if ckpt_root_dir is not None else None
        self._cursor_loaded_from: Path | None = None
        self.proposer = ProposalEngine(seed=seed, device=device, ckpt_root_dir=self.ckpt_root_dir)
        self._sync_ckpt_root_dir()

    def _cursor_file_path(self) -> Path | None:
        if self.ckpt_root_dir is None:
            return None
        return self.ckpt_root_dir / "controller_feedback_cursor.json"

    def _sync_ckpt_root_dir(self) -> None:
        if self.ckpt_root_dir is not None:
            self.proposer.ckpt_root_dir = self.ckpt_root_dir
        cpath = self._cursor_file_path()
        if cpath is not None and self._cursor_loaded_from != cpath:
            self._cursor_loaded_from = cpath
            if cpath.is_file():
                try:
                    raw = json.loads(cpath.read_text(encoding="utf-8"))
                    saved_id = raw.get("last_seen_feedback_id") if isinstance(raw, dict) else None
                    if isinstance(saved_id, int) and not isinstance(saved_id, bool) and saved_id > 0:
                        self.memory.last_seen_feedback_id = max(
                            self.memory.last_seen_feedback_id, saved_id
                        )
                except (OSError, json.JSONDecodeError) as exc:
                    logger.warning("Failed to load controller feedback cursor %s: %s", cpath, exc)

    def _persist_feedback_cursor(self) -> None:
        cpath = self._cursor_file_path()
        if cpath is None:
            return
        try:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            tmp = cpath.parent / f".{cpath.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
            tmp.write_text(
                json.dumps(
                    {"last_seen_feedback_id": int(self.memory.last_seen_feedback_id)},
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n",
                encoding="utf-8",
            )
            os.replace(tmp, cpath)
        except OSError as exc:
            logger.warning("Failed to persist controller feedback cursor %s: %s", cpath, exc)

    async def ingest_blackboard_signals(self) -> tuple[list[BlackboardArtifactRow], int, int]:
        """
        Pull latest artifacts, score newly settled or upgraded proposals for UCB1,
        reward genuine cross-arm ExprAST matches, and compile unconsumed counterexamples.
        """
        self._sync_ckpt_root_dir()
        all_rows = await self.store.fetch_artifacts(limit=250)
        verified = [r for r in all_rows if r.epistemic_state in _PASS_STATES]
        by_hash = {r.canonical_hash: r for r in all_rows}

        # Read new counterexample_feedback rows without marking consumed_by_training=TRUE
        # (so `intertwiner train` still ingests them for neural replay)
        feedback_batch = await self.store.claim_counterexamples(
            limit=32,
            mark_consumed=False,
            after_id=self.memory.last_seen_feedback_id,
        )

        # Fetch only non-terminal submitted hashes + failed hashes outside the recent 250-row window
        terminal_states = ("FORMALLY_PROVEN", "REFUTED")
        missing_hashes = [
            h
            for h in (
                *(
                    sh
                    for sh in self.memory.submitted_by_arm.keys()
                    if self.memory.scored_state_by_hash.get(sh) not in terminal_states
                ),
                *(fb.target_hash for fb in feedback_batch),
            )
            if h not in by_hash
        ]
        if missing_hashes:
            extra_rows = await self.store.fetch_artifacts_by_hashes(missing_hashes)
            by_hash.update(extra_rows)

        # 1. Score newly settled or epistemically upgraded/refuted artifacts (per-pull weighted)
        for c_hash, arm_name in list(self.memory.submitted_by_arm.items()):
            row = by_hash.get(c_hash)
            if row is None or row.epistemic_state == "CONJECTURED":
                continue

            prev_state = self.memory.scored_state_by_hash.get(c_hash)
            if prev_state == row.epistemic_state:
                continue

            weight = self.memory.submitted_weight_by_hash.get(c_hash, 1.0)
            prev_reward = _EPISTEMIC_REWARD.get(prev_state, 0.0) if prev_state is not None else 0.0
            new_reward = _EPISTEMIC_REWARD.get(row.epistemic_state, 0.0)
            arm = self.memory.arms[arm_name]
            arm.reward_sum += weight * (new_reward - prev_reward)

            was_pass = prev_state in _PASS_STATES
            is_pass = row.epistemic_state in _PASS_STATES
            was_refuted = prev_state == "REFUTED"
            is_refuted = row.epistemic_state == "REFUTED"

            if is_pass and not was_pass:
                arm.passes += 1
                # Award MAP-Elites novelty bonus ONLY after verification passes
                pending_niche = self.memory.pending_niche_by_hash.pop(c_hash, None)
                if pending_niche is not None and pending_niche not in self.memory.discovered_niches:
                    self.memory.discovered_niches.add(pending_niche)
                    arm.reward_sum += 0.25 * weight
            elif is_refuted and not was_refuted:
                if was_pass and arm.passes > 0:
                    arm.passes -= 1
                arm.fails += 1
                self.memory.refuted_hashes.add(c_hash)
                self.memory.pending_niche_by_hash.pop(c_hash, None)

            self.memory.scored_state_by_hash[c_hash] = row.epistemic_state

        # 2. Bounded bonus reward for genuine cross-arm ExprAST collisions
        #    (prevents a single multi-artifact arm like rg_sindy from farming self-collisions)
        matches = await self.store.fetch_cross_model_matches(limit=50)
        collision_bonus_this_round: dict[ArmName, float] = {}
        for m in matches:
            if m.expr_hash in self.memory.scored_collisions:
                continue
            participating_arms: set[ArmName] = set()
            has_external = False
            for ah in m.artifact_hashes:
                matched_arm = self.memory.submitted_by_arm.get(ah)
                if matched_arm is not None:
                    participating_arms.add(matched_arm)
                else:
                    has_external = True
            # Require at least 2 distinct arms, or 1 controller arm matching an external producer
            if len(participating_arms) >= 2 or (len(participating_arms) == 1 and has_external):
                self.memory.scored_collisions.add(m.expr_hash)
                for p_arm in participating_arms:
                    cur_bonus = collision_bonus_this_round.get(p_arm, 0.0)
                    if cur_bonus < 1.5:
                        self.memory.arms[p_arm].reward_sum += 0.5
                        collision_bonus_this_round[p_arm] = cur_bonus + 0.5

        # 3. Compile repair tickets from newly observed counterexamples
        new_fb_count = 0
        prev_cursor_id = self.memory.last_seen_feedback_id
        for fb in feedback_batch:
            if fb.feedback_id in self.memory.seen_feedback_ids:
                continue
            self.memory.seen_feedback_ids.add(fb.feedback_id)
            if fb.feedback_id > self.memory.last_seen_feedback_id:
                self.memory.last_seen_feedback_id = fb.feedback_id
            new_fb_count += 1
            self.memory.refuted_hashes.add(fb.target_hash)
            failed_row = by_hash.get(fb.target_hash)
            ticket = self._compile_repair_ticket(fb, failed_row)
            if ticket is not None:
                self.memory.repair_queue.append(ticket)

        if self.memory.last_seen_feedback_id > prev_cursor_id:
            self._persist_feedback_cursor()

        # Bound in-memory tracking tables for long-running --rounds 0 daemons
        if len(self.memory.seen_feedback_ids) > 4096:
            self.memory.seen_feedback_ids = {
                fid for fid in self.memory.seen_feedback_ids if fid >= self.memory.last_seen_feedback_id
            }
        if len(self.memory.submitted_by_arm) > 8192:
            for sh in list(self.memory.submitted_by_arm.keys())[:-4096]:
                if self.memory.scored_state_by_hash.get(sh) in terminal_states:
                    self.memory.submitted_by_arm.pop(sh, None)
                    self.memory.submitted_weight_by_hash.pop(sh, None)

        return verified, new_fb_count, len(matches)

    def _compile_repair_ticket(
        self, fb: CounterexampleRow, failed_row: BlackboardArtifactRow | None
    ) -> RepairTicket | None:
        """Translate a structured VerificationCertificate witness into a concrete repair action."""
        code = fb.violation_code
        payload = failed_row.payload if failed_row is not None else {}

        if code in {
            "ANOMALY_CANCELLATION_FAILED",
            "NONZERO_ANOMALY_CUBIC_GAUGE",
            "NONZERO_ANOMALY_MIXED_GRAV",
            "NONZERO_WITTEN_SU2_PARITY",
            "STAGE_ANOMALY_CANCELLATION_FAILED",
        }:
            return RepairTicket(
                source_feedback_id=fb.feedback_id,
                failed_hash=fb.target_hash,
                violation_code=code,
                target_arm="coset_chain",
                patch_hint={
                    "cartan_type": payload.get("cartan_type") or payload.get("uv_cartan_type") or "A4",
                    "nonzero_anomalies": fb.witness.get("nonzero_anomalies"),
                },
            )

        if code in {"INVARIANT_DRIFT_EXCEEDED", "JACOBI_IDENTITY_FAILED", "NON_COMPACT_REAL_FORM"}:
            return RepairTicket(
                source_feedback_id=fb.feedback_id,
                failed_hash=fb.target_hash,
                violation_code=code,
                target_arm="rg_sindy",
                patch_hint={"witness": fb.witness},
            )

        if code in {"COMMUTING_DIAGRAM_DISCREPANCY", "REFUTED_ENDPOINT_DEPENDENCY"}:
            return RepairTicket(
                source_feedback_id=fb.feedback_id,
                failed_hash=fb.target_hash,
                violation_code=code,
                target_arm="higgs_vev",
                patch_hint={"witness": fb.witness},
            )

        return None

    def _select_arm(self) -> tuple[ArmName, RepairTicket | None]:
        if self.memory.repair_queue and self.memory.consecutive_repairs < 2:
            ticket = self.memory.repair_queue.popleft()
            self.memory.consecutive_repairs += 1
            return ticket.target_arm, ticket

        self.memory.consecutive_repairs = 0
        total = self.memory.total_pulls
        best_arm = max(
            self.memory.arms.keys(),
            key=lambda a: self.memory.arms[a].ucb1_score(total, self.exploration_c),
        )
        return best_arm, None

    async def run_one_round(self, round_index: int) -> ControllerRoundSummary:
        verified, n_fb, n_matches = await self.ingest_blackboard_signals()
        arm_name, repair = self._select_arm()
        prior_submitted = set(self.memory.submitted_by_arm.keys())

        submitted: list[str] = []

        if arm_name == "coset_chain":
            kind, payload, prod, tag = self.proposer.build_coset_or_chain_proposal(
                self.memory, repair=repair
            )
            h = await self.store.submit(
                artifact_kind=kind,
                payload=payload,
                producer_module=prod,
                model_version="outer_ctrl_v1",
                precision_mode="exact",
                ood_regime_tag=tag,
                invariance_class="STRICT_INVARIANT",
            )
            self.memory.submitted_by_arm[h] = "coset_chain"
            self.memory.submitted_weight_by_hash[h] = 1.0
            submitted.append(h)

        elif arm_name == "higgs_vev":
            bridge_payload, parent_hashes, tag, niche = await asyncio.to_thread(
                self.proposer.build_higgs_vev_proposal,
                self.memory,
                verified,
                repair=repair,
            )
            h = await self.store.submit(
                artifact_kind="BRIDGE_MORPHISM",
                payload=bridge_payload,
                producer_module="bridge_opt",
                model_version="spin10_yukawa_v1",
                precision_mode="fp64",
                ood_regime_tag=tag,
                invariance_class="STRICT_INVARIANT",
                parent_hashes=parent_hashes,
            )
            self.memory.submitted_by_arm[h] = "higgs_vev"
            self.memory.submitted_weight_by_hash[h] = 1.0
            self.memory.pending_niche_by_hash[h] = niche
            submitted.append(h)

        else:  # arm_name == "rg_sindy"
            cplx_payload, dyn_payload, parent_hashes, tag, niche = await asyncio.to_thread(
                self.proposer.build_rg_and_sindy_experiment,
                self.memory,
                verified,
                repair=repair,
            )
            h_cplx = await self.store.submit(
                artifact_kind="DISCRETE_COMPLEX",
                payload=cplx_payload,
                producer_module="equivariant_gnn",
                model_version=self.proposer._last_rg_model_version,
                precision_mode="fp64",
                ood_regime_tag=tag,
                invariance_class="STRICT_INVARIANT",
                parent_hashes=parent_hashes,
            )
            # Only attach direct A1 AlgebraicSpec parents to h_dyn (avoid A4/A2 Cartan mismatch)
            verified_by_h = {p.canonical_hash: p for p in verified}
            dyn_alg_parents = [
                p_h
                for p_h in parent_hashes
                if p_h in verified_by_h and verified_by_h[p_h].payload.get("cartan_type") == "A1"
            ]
            # Construct a fresh payload dict with h_cplx before hashing/submission (no post-dump mutation)
            dyn_payload_bound = {**dyn_payload, "source_complex_hash": h_cplx}
            h_dyn = await self.store.submit(
                artifact_kind="DYNAMICAL_INVARIANT",
                payload=dyn_payload_bound,
                producer_module="jet_sindy",
                model_version="jet_sindy_poincare_v1",
                precision_mode="fp64",
                ood_regime_tag=tag,
                invariance_class="STRICT_INVARIANT",
                parent_hashes=[h_cplx, *dyn_alg_parents],
                precision_floor=1e-4,
            )
            # Split per-pull weight (0.5 + 0.5 = 1.0) so rg_sindy does not earn 2x UCB1 reward
            self.memory.submitted_by_arm[h_cplx] = "rg_sindy"
            self.memory.submitted_by_arm[h_dyn] = "rg_sindy"
            self.memory.submitted_weight_by_hash[h_cplx] = 0.5
            self.memory.submitted_weight_by_hash[h_dyn] = 0.5
            self.memory.pending_niche_by_hash[h_dyn] = niche
            submitted.extend([h_cplx, h_dyn])

        # Avoid diluting UCB1 pull average on any duplicate-hash submission
        if any(h not in prior_submitted for h in submitted):
            self.memory.arms[arm_name].pulls += 1

        return ControllerRoundSummary(
            round_index=round_index,
            selected_arm=arm_name,
            was_repair=(repair is not None),
            submitted_hashes=tuple(submitted),
            counterexamples_ingested=n_fb,
            cross_model_matches=n_matches,
            discovered_niches_total=len(self.memory.discovered_niches),
        )

    async def run(self, *, max_rounds: int | None = None, sleep_sec: float = 0.0) -> list[ControllerRoundSummary]:
        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop_event.set)
            except (NotImplementedError, RuntimeError):
                pass

        summaries: list[ControllerRoundSummary] = []
        r = 1
        while (not stop_event.is_set()) and (max_rounds is None or r <= max_rounds):
            summary = await self.run_one_round(r)
            summaries.append(summary)
            logger.info(
                "[Round %02d] arm=%-11s | repair=%-5s | submitted=%d | fb_in=%d | niches=%d",
                r,
                summary.selected_arm,
                str(summary.was_repair),
                len(summary.submitted_hashes),
                summary.counterexamples_ingested,
                summary.discovered_niches_total,
            )
            if sleep_sec > 0.0:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=sleep_sec)
                except TimeoutError:
                    pass
            r += 1
        # Final signal ingestion pass to record outcomes of the last round
        await self.ingest_blackboard_signals()
        return summaries

# =============================================================================
# 5. Offline Closed-Loop Dry-Run (Including Counterexample Injection & Repair)
# =============================================================================

async def _run_offline_closed_loop_demo(rounds: int = 8) -> None:
    store = InMemoryBlackboardStore()

    # 1. Seed a verified SU(2) AlgebraicSpec + one DELIBERATELY ANOMALOUS spec
    #    so the controller demonstrates counterexample consumption & automatic repair.
    await store.submit(
        artifact_kind="ALGEBRAIC_SPEC",
        payload={
            "clifford_signature": [3, 0, 0],
            "cartan_type": "A1",
            "subgroup_cartan": None,
            "symbols": [{"name": "a_su2_plaq", "domain": "real"}],
            "invariant_basis": [],
            "anomaly_cubic_gauge": {"p": 0, "q": 1},
            "anomaly_mixed_grav": {"p": 0, "q": 1},
            "witten_su2_parity": 0,
        },
        producer_module="clifford_gatr",
        model_version="seed_v1",
        precision_mode="exact",
        ood_regime_tag="seed_su2_valid",
        invariance_class="STRICT_INVARIANT",
    )

    bad_hash = await store.submit(
        artifact_kind="ALGEBRAIC_SPEC",
        payload={
            "clifford_signature": [10, 0, 0],
            "cartan_type": "D5",
            "subgroup_cartan": None,
            "symbols": [],
            "invariant_basis": [],
            "anomaly_cubic_gauge": {"p": 1, "q": 1},  # Deliberate anomaly defect -> REFUTED
            "anomaly_mixed_grav": {"p": 0, "q": 1},
            "witten_su2_parity": 0,
        },
        producer_module="clifford_gatr",
        model_version="seed_v1",
        precision_mode="exact",
        ood_regime_tag="seed_deliberate_anomaly",
        invariance_class="STRICT_INVARIANT",
    )
    assert store.artifacts[bad_hash].epistemic_state == "REFUTED"

    # 2. Run OuterSearchController for `rounds` closed-loop iterations
    ctrl = OuterSearchController(store, seed=42)
    summaries = await ctrl.run(max_rounds=rounds)

    # Confirm Round 1 automatically consumed the counterexample and triggered a repair
    assert summaries[0].counterexamples_ingested >= 1
    assert summaries[0].was_repair and summaries[0].selected_arm == "coset_chain"

    verified = await store.fetch_artifacts(
        states=("NUMERICAL_PASS", "SYMBOLIC_PASS", "FORMALLY_PROVEN"), limit=100
    )
    refuted = await store.fetch_artifacts(states=("REFUTED",), limit=100)

    print("\n--- Closed-Loop Controller Summary ---")
    print(f"Verified artifacts : {len(verified)} | Refuted : {len(refuted)}")
    print(f"Discovered niches  : {sorted(ctrl.memory.discovered_niches)}")
    for arm_name, st in ctrl.memory.arms.items():
        print(
            f"  Arm {arm_name:11s}: pulls={st.pulls}, passes={st.passes}, "
            f"fails={st.fails}, reward={st.reward_sum:.2f}"
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Outer MCTS/Evolutionary Physics Blackboard Controller")
    parser.add_argument("--dsn", type=str, default=None, help="PostgreSQL DSN (omit for in-memory dry-run)")
    parser.add_argument("--rounds", type=int, default=8, help="Number of rounds (0 = run forever in PG mode)")
    parser.add_argument("--sleep", type=float, default=1.0, help="Seconds between rounds in PostgreSQL mode")
    args = parser.parse_args()

    if args.dsn is None:
        asyncio.run(_run_offline_closed_loop_demo(rounds=max(1, args.rounds)))
    else:
        pg_store = PostgresBlackboardStore(args.dsn)
        controller = OuterSearchController(pg_store)
        max_r = None if args.rounds <= 0 else args.rounds
        asyncio.run(controller.run(max_rounds=max_r, sleep_sec=args.sleep))

