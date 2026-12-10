from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import subprocess
import time
from collections.abc import Sequence
from typing import Any

from intertwiner._shared import PGError, default_worker_id, open_async_pg_connection, strict_jsonb

# --- Local 9-module mathematical-physics stack ---
from .dispatcher import VerificationGateDispatcher
from .models import GateEvaluationResult

logger = logging.getLogger(__name__)

# Optional PostgreSQL driver (allows offline dry-run self-test without psycopg installed)
psycopg: Any = None
dict_row: Any = None
Jsonb: Any = None
try:
    import psycopg as _psycopg
    from psycopg.rows import dict_row as _dict_row
    from psycopg.types.json import Jsonb as _Jsonb

    psycopg = _psycopg
    dict_row = _dict_row
    Jsonb = _Jsonb
except ImportError:
    pass

class AsyncBlackboardWorker:
    """
    Production PostgreSQL verification-gate daemon:
      - Claims jobs atomically via FOR UPDATE SKIP LOCKED filtered by `allowed_gates`.
      - Reclaims stale RUNNING jobs whose locks exceeded `stale_lock_timeout_sec`.
      - Runs CPU/GAP/PyTorch/Lean verification inside asyncio.to_thread.
      - Persists immutable verification_certificates inside guarded transactions.
      - Uses LISTEN blackboard_jobs (`listen_conn.notifies`) with reconnect & graceful shutdown.
    """

    def __init__(
        self,
        dsn: str,
        dispatcher: VerificationGateDispatcher | None = None,
        *,
        worker_id: str | None = None,
        poll_interval_sec: float = 2.0,
        stale_lock_timeout_sec: float = 300.0,
        allowed_gates: Sequence[str] = ("AUTO",),
        reconnect_backoff_sec: float = 2.0,
    ) -> None:
        if psycopg is None:
            raise ImportError(
                "Install psycopg v3 (`pip install 'psycopg[binary]'`) to run AsyncBlackboardWorker."
            )
        self.dsn = dsn
        self.dispatcher = dispatcher or VerificationGateDispatcher()
        self.worker_id = worker_id or default_worker_id("gate-worker")
        self.poll_interval_sec = max(0.1, float(poll_interval_sec))
        self.stale_lock_timeout_sec = max(10.0, float(stale_lock_timeout_sec))
        self.allowed_gates: tuple[str, ...] = tuple(allowed_gates) if allowed_gates else ("AUTO",)
        self.reconnect_backoff_sec = max(0.5, float(reconnect_backoff_sec))
        self._stop_event: asyncio.Event | None = None

    def request_stop(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()

    async def _reclaim_stale_jobs(self, conn: Any) -> int:
        """Reclaim jobs stuck in RUNNING past stale_lock_timeout_sec."""
        async with conn.transaction():
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE verification_jobs
                       SET status = CASE WHEN attempts < max_attempts THEN 'PENDING' ELSE 'FAILED' END,
                           error_text = COALESCE(error_text, 'Reclaimed stale RUNNING job lock'),
                           available_at = now(),
                           finished_at = CASE WHEN attempts < max_attempts THEN NULL ELSE now() END
                     WHERE status = 'RUNNING'
                       AND requested_gate = ANY(%s)
                       AND locked_at < now() - (%s || ' seconds')::INTERVAL
                    """,
                    (list(self.allowed_gates), str(self.stale_lock_timeout_sec)),
                )
                reclaimed = int(cur.rowcount or 0)
        if reclaimed > 0:
            logger.warning("[%s] Reclaimed %d stale RUNNING verification job(s).", self.worker_id, reclaimed)
        return reclaimed

    async def _evaluate_artifact(
        self,
        *,
        artifact: dict[str, Any],
        parents: Sequence[dict[str, Any]],
        requested_gate: str,
    ) -> GateEvaluationResult:
        """Run the dispatcher off the event loop. Subclasses may override to pass extra kwargs."""
        _ = requested_gate
        return await asyncio.to_thread(
            self.dispatcher.evaluate,
            canonical_hash=str(artifact["canonical_hash"]).strip(),
            artifact_kind=artifact["artifact_kind"],
            payload=artifact["payload"],
            parents=parents,
            precision_floor=artifact["precision_floor"],
        )

    async def _on_certificate_persisted(
        self,
        cur: Any,
        *,
        job: dict[str, Any],
        artifact: dict[str, Any],
        gate_res: GateEvaluationResult,
    ) -> None:
        """Hook called inside the certificate persistence transaction after marking the job DONE."""
        _ = (cur, job, artifact, gate_res)

    async def _mark_job_failed_or_retry(
        self, conn: Any, job: dict[str, Any], error_text: str, *, force_failed: bool = False
    ) -> None:
        retryable = (not force_failed) and int(job["attempts"]) < int(job["max_attempts"])
        backoff_sec = min(300, 5 * (2 ** int(job["attempts"])))
        async with conn.transaction():
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE verification_jobs
                       SET status = %s,
                           error_text = %s,
                           available_at = now() + (%s || ' seconds')::INTERVAL,
                           finished_at = CASE WHEN %s THEN NULL ELSE now() END
                     WHERE job_id = %s
                       AND worker_id = %s
                       AND status = 'RUNNING'
                    """,
                    (
                        "PENDING" if retryable else "FAILED",
                        error_text[:2000],
                        str(backoff_sec),
                        retryable,
                        job["job_id"],
                        self.worker_id,
                    ),
                )

    async def _load_job_parents(
        self, cur: Any, target_hash: str, artifact: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Load provenance parents (plus bridge endpoints if BRIDGE_MORPHISM)."""
        await cur.execute(
            """
            SELECT a.canonical_hash, a.artifact_kind, a.epistemic_state, a.payload
              FROM artifact_provenance p
              JOIN blackboard_artifacts a ON a.canonical_hash = p.parent_hash
             WHERE p.child_hash = %s
            """,
            (target_hash,),
        )
        parents: list[dict[str, Any]] = list(await cur.fetchall())
        if artifact["artifact_kind"] == "BRIDGE_MORPHISM" and isinstance(artifact["payload"], dict):
            ep_hashes = [
                str(h).strip()
                for h in (
                    artifact["payload"].get("source_hash"),
                    artifact["payload"].get("target_hash"),
                )
                if isinstance(h, str) and len(h.strip()) == 64
            ]
            if ep_hashes:
                seen_p = {str(p["canonical_hash"]).strip() for p in parents}
                await cur.execute(
                    """
                    SELECT canonical_hash, artifact_kind, epistemic_state, payload
                      FROM blackboard_artifacts
                     WHERE canonical_hash = ANY(%s)
                    """,
                    (ep_hashes,),
                )
                for row in await cur.fetchall():
                    if str(row["canonical_hash"]).strip() not in seen_p:
                        parents.append(row)
        return parents

    async def _claim_job_and_parents(
        self, conn: Any
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]] | bool:
        """Claim one pending job, resolve its artifact/parents, or return True/False if no gate work needed."""
        async with conn.transaction():
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """
                    WITH next_job AS (
                        SELECT job_id
                          FROM verification_jobs
                         WHERE status = 'PENDING'
                           AND available_at <= now()
                           AND requested_gate = ANY(%s)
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
                    (list(self.allowed_gates), self.worker_id),
                )
                job = await cur.fetchone()
                if job is None:
                    return False

                await cur.execute(
                    """
                    SELECT canonical_hash, artifact_kind, epistemic_state,
                           invariance_class, precision_floor, payload
                      FROM blackboard_artifacts
                     WHERE canonical_hash = %s
                    """,
                    (job["target_hash"],),
                )
                artifact = await cur.fetchone()

                if artifact is None:
                    await cur.execute(
                        """
                        UPDATE verification_jobs
                           SET status = 'FAILED',
                               error_text = 'Target artifact not found in blackboard_artifacts',
                               finished_at = now()
                         WHERE job_id = %s
                        """,
                        (job["job_id"],),
                    )
                    return True

                # Skip already-terminal artifacts cleanly so duplicate jobs do not churn
                if artifact["epistemic_state"] in ("FORMALLY_PROVEN", "REFUTED"):
                    await cur.execute(
                        """
                        UPDATE verification_jobs
                           SET status = 'DONE',
                               error_text = NULL,
                               finished_at = now()
                         WHERE job_id = %s
                        """,
                        (job["job_id"],),
                    )
                    return True

                parents = await self._load_job_parents(cur, str(job["target_hash"]), artifact)
                return job, artifact, parents

    async def _persist_certificate_tx(
        self,
        conn: Any,
        *,
        job: dict[str, Any],
        artifact: dict[str, Any],
        gate_res: GateEvaluationResult,
        violation_code: str,
    ) -> None:
        """Persist immutable certificate and expr_ast_index entries inside a guarded DB transaction."""
        final_job_status = "FAILED" if gate_res.verdict == "TIMEOUT" else "DONE"
        final_err_text = (violation_code or "VERIFICATION_TIMEOUT") if final_job_status == "FAILED" else None
        try:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        UPDATE verification_jobs
                           SET status = %s, finished_at = now(), error_text = %s
                         WHERE job_id = %s
                           AND worker_id = %s
                           AND status = 'RUNNING'
                        """,
                        (final_job_status, final_err_text, job["job_id"], self.worker_id),
                    )
                    if (cur.rowcount or 0) == 0:
                        logger.warning(
                            "[%s] Lost ownership lock for job %s before persisting certificate; skipping stale write.",
                            self.worker_id,
                            job["job_id"],
                        )
                        return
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
                            strict_jsonb(
                                gate_res.counterexample_witness, sanitize=True, jsonb_cls=Jsonb
                            )
                            if gate_res.counterexample_witness is not None
                            else None,
                            gate_res.elapsed_ms,
                        ),
                    )
                    derived_to_index = (
                        () if artifact.get("invariance_class") == "GAUGE_FIXED_REP" else gate_res.derived_exprs
                    )
                    for expr in derived_to_index:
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
                                strict_jsonb(expr.canonical_ast, jsonb_cls=Jsonb),
                            ),
                        )
                    await self._on_certificate_persisted(
                        cur, job=job, artifact=artifact, gate_res=gate_res
                    )
        except (PGError, OSError) as exc:
            err_msg = str(exc)
            is_terminal_sqlstate = getattr(exc, "sqlstate", None) == "P0002"
            if is_terminal_sqlstate or any(
                tok in err_msg
                for tok in ("already FORMALLY_PROVEN", "already REFUTED", "Terminal epistemic_state")
            ):
                logger.info(
                    "[%s] Artifact for job %s already reached terminal state; closing job cleanly.",
                    self.worker_id,
                    job["job_id"],
                )
                try:
                    async with conn.transaction():
                        async with conn.cursor() as cur:
                            await cur.execute(
                                """
                                UPDATE verification_jobs
                                   SET status = 'DONE', finished_at = now(), error_text = NULL
                                 WHERE job_id = %s AND worker_id = %s AND status = 'RUNNING'
                                """,
                                (job["job_id"], self.worker_id),
                            )
                except (PGError, OSError) as close_exc:
                    logger.warning("[%s] Could not close terminal job %s: %s", self.worker_id, job["job_id"], close_exc)
                return
            logger.exception(
                "[%s] Certificate persistence failed for job %s: %s", self.worker_id, job["job_id"], exc
            )
            try:
                await self._mark_job_failed_or_retry(conn, job, f"DB persistence error: {exc}")
            except (PGError, OSError) as rec_exc:
                logger.error(
                    "[%s] Could not release RUNNING lock for job %s: %s",
                    self.worker_id,
                    job["job_id"],
                    rec_exc,
                )

    async def process_one_job(self, conn: Any) -> bool:
        """Claim and execute a single verification job. Returns True if a job was processed."""
        claimed = await self._claim_job_and_parents(conn)
        if isinstance(claimed, bool):
            return claimed
        job, artifact, parents = claimed

        # Execute verification gate off the async event loop
        try:
            gate_res = await self._evaluate_artifact(
                artifact=artifact,
                parents=parents,
                requested_gate=str(job["requested_gate"]),
            )
        except (
            ValueError,
            TypeError,
            KeyError,
            OSError,
            RuntimeError,
            ArithmeticError,
            TimeoutError,
            subprocess.SubprocessError,
            PGError,
        ) as exc:
            logger.exception("[%s] Verification failed for job %s: %s", self.worker_id, job["job_id"], exc)
            await self._mark_job_failed_or_retry(conn, job, str(exc))
            return True

        # Retry TIMEOUT and transient UNDECIDED verdicts with backoff before exhausting attempts
        violation_code = (
            str(gate_res.counterexample_witness.get("violation", ""))
            if isinstance(gate_res.counterexample_witness, dict)
            else ""
        )
        transient_undecided = violation_code == "NOT_AT_SYMBOLIC_PASS"
        if (
            (gate_res.verdict == "TIMEOUT" or (gate_res.verdict == "UNDECIDED" and transient_undecided))
            and int(job["attempts"]) < int(job["max_attempts"])
        ):
            await self._mark_job_failed_or_retry(
                conn, job, f"{gate_res.verdict}: {violation_code or 'transient verification retry'}"
            )
            return True

        await self._persist_certificate_tx(
            conn,
            job=job,
            artifact=artifact,
            gate_res=gate_res,
            violation_code=violation_code,
        )
        return True

    async def run_forever(self) -> None:
        """Event-driven PostgreSQL LISTEN/NOTIFY loop with stale-lock reaping, reconnect & shutdown."""
        stop_event = asyncio.Event()
        self._stop_event = stop_event

        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop_event.set)
            except (NotImplementedError, RuntimeError):
                pass

        backoff = self.reconnect_backoff_sec
        while not stop_event.is_set():
            listen_conn = None
            work_conn = None
            try:
                listen_conn = await open_async_pg_connection(psycopg, self.dsn, autocommit=True)
                work_conn = await open_async_pg_connection(psycopg, self.dsn)
                await listen_conn.execute("LISTEN blackboard_jobs;")
                logger.info(
                    "[%s] Listening for verification jobs (gates=%s) on PostgreSQL...",
                    self.worker_id,
                    ",".join(self.allowed_gates),
                )
                backoff = self.reconnect_backoff_sec
                last_reap: float | None = None

                while not stop_event.is_set():
                    now_mono = time.monotonic()
                    if last_reap is None or (now_mono - last_reap >= max(10.0, self.stale_lock_timeout_sec / 4.0)):
                        await self._reclaim_stale_jobs(work_conn)
                        last_reap = now_mono

                    while not stop_event.is_set() and await self.process_one_job(work_conn):
                        pass
                    if stop_event.is_set():
                        break

                    async for _ in listen_conn.notifies(timeout=self.poll_interval_sec, stop_after=1):
                        break
            except asyncio.CancelledError:
                break
            except (PGError, OSError, TimeoutError) as exc:
                if stop_event.is_set():
                    break
                logger.warning(
                    "[%s] PostgreSQL connection error (%s); reconnecting in %.1fs...",
                    self.worker_id,
                    exc,
                    backoff,
                )
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=backoff)
                except TimeoutError:
                    pass
                backoff = min(30.0, backoff * 2.0)
            finally:
                if work_conn is not None:
                    with contextlib.suppress(PGError, OSError):
                        await work_conn.close()
                if listen_conn is not None:
                    with contextlib.suppress(PGError, OSError):
                        await listen_conn.close()
