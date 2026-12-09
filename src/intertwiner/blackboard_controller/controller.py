from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import uuid
from pathlib import Path

import torch

from intertwiner._contracts import CounterexampleRow

from .models import (
    _EPISTEMIC_REWARD,
    _PASS_STATES,
    ArmName,
    BlackboardArtifactRow,
    ControllerRoundSummary,
    RepairTicket,
    SearchMemory,
)
from .proposal import ProposalEngine
from .stores import BlackboardStore, InMemoryBlackboardStore

logger = logging.getLogger(__name__)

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
