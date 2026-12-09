from __future__ import annotations

import argparse
import asyncio
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from intertwiner.blackboard_worker import AsyncBlackboardWorker, GateEvaluationResult
from intertwiner.lean4_sindy_conservation import (
    Lean4ConservationDispatcher,
    Lean4ConservationPlugin,
)
from intertwiner.spin10_yukawa_blackboard import YukawaAwareGateDispatcher

logger = logging.getLogger(__name__)

# =============================================================================
# 1. Unified Production Gate Dispatcher (SymPy + GAP/SLA + Spinor/Yukawa + Lean 4)
# =============================================================================

class UnifiedGateDispatcher(Lean4ConservationDispatcher, YukawaAwareGateDispatcher):
    """
    Single production VerificationGateDispatcher combining:
      - Stage 1 (requested_gate='AUTO'):
          * ALGEBRAIC_SPEC / SYMMETRY_CHAIN -> SymPy + GAP SLA + 2-loop RG AST indexing
          * DISCRETE_COMPLEX                -> Exact d_{k-1} d_k == 0 + WL graph hash
          * DYNAMICAL_INVARIANT             -> SymPy Lie derivative / GAP Lie & Killing gate
          * BRIDGE_MORPHISM                 -> Spin(10) payload invariants + granular Yukawa & RG
                                               violation mapping (YukawaAwareGateDispatcher)
      - Stage 2 (requested_gate='LEAN4'):
          * Upgrades SYMBOLIC_PASS -> FORMALLY_PROVEN via zero-Mathlib Lean 4 kernel
            reflection (polynomial identities, boundary_sq==0, Lie antisym/Jacobi,
            SINDy conservation dh/dt=0, Laurent RG conservation, and [L_a, F]=0).
    """

    def __init__(
        self,
        *,
        gap_binary: str = "gap",
        gap_timeout_sec: float = 45.0,
        drift_tol: float = 1e-6,
        enable_spinor_screen: bool = True,
        lean_binary: str = "lean",
        lake_project_dir: str | Path | None = None,
        lean_timeout_sec: float = 60.0,
        verify_sindy_symmetries: bool = True,
        auto_promote_to_lean4: bool = False,
    ) -> None:
        plugin = Lean4ConservationPlugin(
            lean_binary=lean_binary,
            lake_project_dir=lake_project_dir,
            timeout_sec=lean_timeout_sec,
            verify_symmetries=verify_sindy_symmetries,
        )
        super().__init__(
            lean_plugin=plugin,
            auto_promote_to_lean4=auto_promote_to_lean4,
            gap_binary=gap_binary,
            gap_timeout_sec=gap_timeout_sec,
            drift_tol=drift_tol,
            enable_spinor_screen=enable_spinor_screen,
        )

# =============================================================================
# 2. Unified Async PostgreSQL Worker (Two-Stage AUTO -> LEAN4 + LISTEN/NOTIFY)
# =============================================================================

LEAN4_ELIGIBLE_KINDS = frozenset({
    "ALGEBRAIC_SPEC",
    "DISCRETE_COMPLEX",
    "DYNAMICAL_INVARIANT",
    "BRIDGE_MORPHISM",
})

class UnifiedAsyncBlackboardWorker(AsyncBlackboardWorker):
    """
    Production PostgreSQL verification-gate daemon wired with UnifiedGateDispatcher:
      - Inherits atomic job claiming, stale-lock recovery, guarded certificate persistence,
        and LISTEN/NOTIFY + reconnect + graceful shutdown from AsyncBlackboardWorker.
      - Claims both 'AUTO' and 'LEAN4' verification jobs.
      - Passes `requested_gate` and `current_epistemic_state` into UnifiedGateDispatcher.
      - Optionally enqueues a separate priority-90 `LEAN4` promotion job whenever
        an `AUTO` gate certifies SYMBOLIC_PASS (preserving both certificates in
        `verification_certificates`).
    """

    dispatcher: UnifiedGateDispatcher

    def __init__(
        self,
        dsn: str,
        dispatcher: UnifiedGateDispatcher | None = None,
        *,
        worker_id: str | None = None,
        poll_interval_sec: float = 2.0,
        stale_lock_timeout_sec: float = 300.0,
        auto_enqueue_lean4: bool = True,
    ) -> None:
        resolved_dispatcher = dispatcher or UnifiedGateDispatcher()
        if auto_enqueue_lean4 and resolved_dispatcher.auto_promote_to_lean4:
            logger.warning(
                "Suppressing inline auto_promote_to_lean4 during worker evaluation because "
                "auto_enqueue_lean4=True preserves separate Stage-1 and Stage-2 certificates."
            )

        super().__init__(
            dsn=dsn,
            dispatcher=resolved_dispatcher,
            worker_id=worker_id or f"unified-gate-{os.getpid()}",
            poll_interval_sec=poll_interval_sec,
            stale_lock_timeout_sec=stale_lock_timeout_sec,
            allowed_gates=("AUTO", "LEAN4"),
        )
        self.auto_enqueue_lean4 = auto_enqueue_lean4
        # Check Lean 4 availability once outside any DB transaction
        self._lean4_available: bool = bool(resolved_dispatcher.lean_plugin.is_available())

    async def _evaluate_artifact(
        self,
        *,
        artifact: dict[str, Any],
        parents: Sequence[dict[str, Any]],
        requested_gate: str,
    ) -> GateEvaluationResult:
        def _run_eval() -> GateEvaluationResult:
            return self.dispatcher.evaluate(
                canonical_hash=str(artifact["canonical_hash"]).strip(),
                artifact_kind=artifact["artifact_kind"],
                payload=artifact["payload"],
                parents=parents,
                precision_floor=artifact["precision_floor"],
                requested_gate=requested_gate,
                current_epistemic_state=str(artifact["epistemic_state"]),
                inline_lean4=(False if self.auto_enqueue_lean4 else None),
            )

        return await asyncio.to_thread(_run_eval)

    async def _on_certificate_persisted(
        self,
        cur: Any,
        *,
        job: dict[str, Any],
        artifact: dict[str, Any],
        gate_res: GateEvaluationResult,
    ) -> None:
        kind = artifact["artifact_kind"]
        payload = artifact.get("payload")
        state_ok = gate_res.granted_state == "SYMBOLIC_PASS"
        if not state_ok or not isinstance(payload, dict):
            eligible_payload = False
        elif kind == "BRIDGE_MORPHISM":
            vcs = payload.get("validity_constraints")
            eligible_payload = (
                isinstance(vcs, list)
                and len(vcs) > 0
                and all(isinstance(c, dict) and c.get("op") == "eq" for c in vcs)
            )
        elif kind == "ALGEBRAIC_SPEC":
            inv_basis = payload.get("invariant_basis")
            eligible_payload = (
                isinstance(inv_basis, list)
                and len(inv_basis) > 0
                and all(
                    isinstance(p, dict)
                    and isinstance(p.get("expr"), dict)
                    and p["expr"].get("op") == "eq"
                    for p in inv_basis
                )
            )
        elif kind == "DYNAMICAL_INVARIANT":
            has_vf = isinstance(payload.get("vector_field_ast"), dict) and bool(payload["vector_field_ast"])
            has_sc = isinstance(payload.get("structure_constants"), dict) and bool(payload["structure_constants"])
            has_invs = bool(payload.get("conserved_invariants"))
            has_syms = bool(payload.get("symmetry_generators"))
            eligible_payload = has_vf or (has_sc and not has_invs and not has_syms)
        else:
            eligible_payload = True

        if (
            self.auto_enqueue_lean4
            and self._lean4_available
            and job["requested_gate"] == "AUTO"
            and gate_res.verdict == "PASS"
            and eligible_payload
            and kind in LEAN4_ELIGIBLE_KINDS
        ):
            await cur.execute(
                """
                INSERT INTO verification_jobs (target_hash, requested_gate, priority)
                SELECT %s, 'LEAN4', 90
                 WHERE NOT EXISTS (
                     SELECT 1
                       FROM verification_certificates c
                      WHERE c.target_hash = %s
                        AND c.verifier_engine = 'LEAN4'
                        AND c.verdict IN ('PASS', 'FAIL')
                 )
                ON CONFLICT DO NOTHING
                """,
                (gate_res.target_hash, gate_res.target_hash),
            )
            if (cur.rowcount or 0) > 0:
                await cur.execute("SELECT pg_notify('blackboard_jobs', %s);", (gate_res.target_hash,))

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Unified Symbolic + Lean 4 + Yukawa Blackboard Worker")
    parser.add_argument("--dsn", type=str, required=True, help="PostgreSQL DSN")
    parser.add_argument("--gap-bin", type=str, default="gap", help="Path to GAP binary")
    parser.add_argument("--lean-bin", type=str, default="lean", help="Path to Lean 4 binary")
    parser.add_argument("--lake-dir", type=str, default=None, help="Optional Lake project directory")
    parser.add_argument("--poll-interval", type=float, default=2.0, help="Queue poll interval in seconds")
    parser.add_argument("--stale-lock-timeout", type=float, default=300.0, help="Stale RUNNING lock timeout in seconds")
    parser.add_argument("--no-auto-lean4", action="store_true", help="Disable auto-queuing LEAN4 promotions")
    args = parser.parse_args()

    dispatcher = UnifiedGateDispatcher(
        gap_binary=args.gap_bin,
        lean_binary=args.lean_bin,
        lake_project_dir=args.lake_dir,
    )
    worker = UnifiedAsyncBlackboardWorker(
        dsn=args.dsn,
        dispatcher=dispatcher,
        poll_interval_sec=args.poll_interval,
        stale_lock_timeout_sec=args.stale_lock_timeout,
        auto_enqueue_lean4=(not args.no_auto_lean4),
    )
    asyncio.run(worker.run_forever())
