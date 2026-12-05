from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
from typing import Any, Optional

from intertwiner.blackboard_worker import AsyncBlackboardWorker, GateEvaluationResult
from intertwiner.lean4_sindy_conservation import (
    Lean4ConservationDispatcher,
    Lean4ConservationPlugin,
)
from intertwiner.spin10_yukawa_blackboard import YukawaAwareGateDispatcher

try:
    import psycopg  # type: ignore[import-untyped]
    from psycopg.rows import dict_row  # type: ignore[import-untyped]
    from psycopg.types.json import Jsonb  # type: ignore[import-untyped]
except ImportError:
    psycopg = None
    dict_row = None
    Jsonb = None

# =============================================================================
# 1. Unified Production Gate Dispatcher (SymPy + GAP/SLA + Spinor/Yukawa + Lean 4)
# =============================================================================

class UnifiedGateDispatcher(Lean4ConservationDispatcher, YukawaAwareGateDispatcher):
    """
    Single production VerificationGateDispatcher combining:
      - Stage 1 (requested_gate='AUTO'):
          * ALGEBRAIC_SPEC / SYMMETRY_CHAIN -> SymPy + GAP SLA + 2-loop RG AST indexing
          * DISCRETE_COMPLEX                -> Exact d_{k-1} d_k == 0 + WL graph hash
          * DYNAMICAL_INVARIANT             -> FP64 drift bounds + GAP Lie/Killing gate
          * BRIDGE_MORPHISM                 -> Spin(10) C/Yukawa + granular Yukawa & RG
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
        lake_project_dir: Optional[str | Path] = None,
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
      - Claims jobs via FOR UPDATE SKIP LOCKED including `requested_gate`.
      - Passes `requested_gate` and `current_epistemic_state` into the dispatcher.
      - Optionally enqueues a separate priority-90 `LEAN4` promotion job whenever
        an `AUTO` gate certifies SYMBOLIC_PASS (preserving both certificates in
        `verification_certificates`).
    """

    def __init__(
        self,
        dsn: str,
        dispatcher: Optional[UnifiedGateDispatcher] = None,
        *,
        worker_id: Optional[str] = None,
        poll_interval_sec: float = 2.0,
        auto_enqueue_lean4: bool = True,
    ) -> None:
        super().__init__(
            dsn=dsn,
            dispatcher=dispatcher or UnifiedGateDispatcher(),
            worker_id=worker_id or f"unified-gate-{os.getpid()}",
            poll_interval_sec=poll_interval_sec,
        )
        self.auto_enqueue_lean4 = auto_enqueue_lean4

    async def process_one_job(self, conn: Any) -> bool:
        """Claim and execute one verification job (AUTO or LEAN4)."""
        assert psycopg is not None and dict_row is not None and Jsonb is not None

        async with conn.transaction():
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """
                    WITH next_job AS (
                        SELECT job_id
                          FROM verification_jobs
                         WHERE status = 'PENDING'
                           AND available_at <= now()
                         ORDER BY priority DESC, available_at ASC
                         LIMIT 1
                           FOR UPDATE SKIP LOCKED
                    )
                    UPDATE verification_jobs j
                       SET status = 'RUNNING',
                           worker_id = %s,
                           locked_at = now(),
                           attempts = attempts + 1
                      FROM next_job
                     WHERE j.job_id = next_job.job_id
                    RETURNING j.job_id, j.target_hash, j.requested_gate,
                              j.attempts, j.max_attempts
                    """,
                    (self.worker_id,),
                )
                job = await cur.fetchone()
                if job is None:
                    return False

                await cur.execute(
                    """
                    SELECT canonical_hash, artifact_kind, epistemic_state,
                           precision_floor, payload
                      FROM blackboard_artifacts
                     WHERE canonical_hash = %s
                    """,
                    (job["target_hash"],),
                )
                artifact = await cur.fetchone()

                await cur.execute(
                    """
                    SELECT a.canonical_hash, a.artifact_kind, a.epistemic_state, a.payload
                      FROM artifact_provenance p
                      JOIN blackboard_artifacts a ON a.canonical_hash = p.parent_hash
                     WHERE p.child_hash = %s
                    """,
                    (job["target_hash"],),
                )
                parents = await cur.fetchall()

        try:
            gate_res: GateEvaluationResult = await asyncio.to_thread(
                self.dispatcher.evaluate,
                canonical_hash=artifact["canonical_hash"].strip(),
                artifact_kind=artifact["artifact_kind"],
                payload=artifact["payload"],
                parents=parents,
                precision_floor=artifact["precision_floor"],
                requested_gate=job["requested_gate"],
                current_epistemic_state=artifact["epistemic_state"],
            )
        except Exception as exc:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    retryable = job["attempts"] < job["max_attempts"]
                    backoff_sec = 5 * (2 ** job["attempts"])
                    await cur.execute(
                        """
                        UPDATE verification_jobs
                           SET status = %s,
                               error_text = %s,
                               available_at = now() + (%s || ' seconds')::INTERVAL,
                               finished_at = CASE WHEN %s THEN NULL ELSE now() END
                         WHERE job_id = %s
                        """,
                        (
                            "PENDING" if retryable else "FAILED",
                            str(exc),
                            str(backoff_sec),
                            retryable,
                            job["job_id"],
                        ),
                    )
            return True

        async with conn.transaction():
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO verification_certificates (
                        target_hash, verifier_engine, verdict, granted_state,
                        checked_axioms, proof_or_log_hash, counterexample_witness, elapsed_ms
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        gate_res.target_hash,
                        gate_res.verifier_engine,
                        gate_res.verdict,
                        gate_res.granted_state,
                        gate_res.checked_axioms,
                        gate_res.proof_or_log_hash,
                        Jsonb(gate_res.counterexample_witness)
                        if gate_res.counterexample_witness is not None
                        else None,
                        gate_res.elapsed_ms,
                    ),
                )
                for expr in gate_res.derived_exprs:
                    await cur.execute(
                        """
                        INSERT INTO expr_ast_index (
                            expr_hash, artifact_hash, role, label, is_monic, canonical_ast
                        ) VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT DO NOTHING
                        """,
                        (
                            expr.expr_hash,
                            gate_res.target_hash,
                            expr.role,
                            expr.label,
                            expr.is_monic,
                            Jsonb(expr.canonical_ast),
                        ),
                    )
                await cur.execute(
                    """
                    UPDATE verification_jobs
                       SET status = 'DONE', finished_at = now(), error_text = NULL
                     WHERE job_id = %s
                    """,
                    (job["job_id"],),
                )

                # Optionally schedule Stage-2 Lean 4 formal promotion in the audit queue
                if (
                    self.auto_enqueue_lean4
                    and job["requested_gate"] == "AUTO"
                    and gate_res.verdict == "PASS"
                    and gate_res.granted_state == "SYMBOLIC_PASS"
                    and artifact["artifact_kind"] in LEAN4_ELIGIBLE_KINDS
                    and isinstance(self.dispatcher, UnifiedGateDispatcher)
                    and self.dispatcher.lean_plugin.is_available()
                ):
                    await cur.execute(
                        """
                        INSERT INTO verification_jobs (target_hash, requested_gate, priority)
                        VALUES (%s, 'LEAN4', 90)
                        ON CONFLICT DO NOTHING
                        """,
                        (gate_res.target_hash,),
                    )
                    await cur.execute("SELECT pg_notify('blackboard_jobs', %s);", (gate_res.target_hash,))

        return True

    async def run_forever(self) -> None:
        """Event-driven PostgreSQL LISTEN/NOTIFY loop with fallback timeout polling."""
        assert psycopg is not None
        listen_conn = await psycopg.AsyncConnection.connect(self.dsn, autocommit=True)
        work_conn = await psycopg.AsyncConnection.connect(self.dsn)
        try:
            await listen_conn.execute("LISTEN blackboard_jobs;")
            print(f"[{self.worker_id}] Unified worker listening on PostgreSQL...")
            while True:
                while await self.process_one_job(work_conn):
                    pass
                async for _ in listen_conn.notifies(timeout=self.poll_interval_sec, stop_after=1):
                    break
        finally:
            await work_conn.close()
            await listen_conn.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified Symbolic + Lean 4 + Yukawa Blackboard Worker")
    parser.add_argument("--dsn", type=str, required=True, help="PostgreSQL DSN")
    parser.add_argument("--gap-bin", type=str, default="gap", help="Path to GAP binary")
    parser.add_argument("--lean-bin", type=str, default="lean", help="Path to Lean 4 binary")
    parser.add_argument("--lake-dir", type=str, default=None, help="Optional Lake project directory")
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
        auto_enqueue_lean4=(not args.no_auto_lean4),
    )
    asyncio.run(worker.run_forever())

