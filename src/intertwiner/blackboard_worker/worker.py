from __future__ import annotations

import asyncio
import contextlib
import logging
import subprocess
import time
from collections.abc import Sequence
from typing import Any

from intertwiner._shared import (
    PGError,
    default_worker_id,
    install_shutdown_signal_handlers,
    open_async_pg_connection,
    strict_jsonb,
    stringify_nonfinite,
    validate_sha256_hex,
)

# --- Local 9-module mathematical-physics stack ---
from .dispatcher import VerificationGateDispatcher
from .models import GateEvaluationResult
from .worker_errors import persist_exception_certificate_tx
from .worker_sql import (
    SQL_CLAIM_NEXT_JOB,
    SQL_CLOSE_JOB_BEFORE_CERT,
    SQL_CLOSE_TERMINAL_ARTIFACT_JOB,
    SQL_CLOSE_TERMINAL_CONFLICT_JOB,
    SQL_FAIL_MISSING_ARTIFACT_JOB,
    SQL_INSERT_CERTIFICATE,
    SQL_INSERT_EXPR_AST,
    SQL_LOAD_ARTIFACT,
    SQL_LOAD_BRIDGE_ENDPOINTS,
    SQL_LOAD_PARENTS,
    SQL_MARK_JOB_FAILED_OR_RETRY,
    SQL_RECLAIM_STALE_JOBS,
)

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
                    SQL_RECLAIM_STALE_JOBS,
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
                    SQL_MARK_JOB_FAILED_OR_RETRY,
                    (
                        "PENDING" if retryable else "FAILED",
                        retryable,
                        retryable,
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
        await cur.execute(SQL_LOAD_PARENTS, (target_hash,))
        parents: list[dict[str, Any]] = list(await cur.fetchall())
        if artifact["artifact_kind"] == "BRIDGE_MORPHISM" and isinstance(artifact["payload"], dict):
            ep_hashes: list[str] = []
            for h in (
                artifact["payload"].get("source_hash"),
                artifact["payload"].get("target_hash"),
            ):
                # Only well-formed SHA-256 hex endpoints reference artifacts; labels and
                # malformed values are never used as content-addressed lookups.
                if isinstance(h, str):
                    try:
                        ep_hashes.append(validate_sha256_hex(h.strip(), label="bridge endpoint"))
                    except ValueError:
                        continue
            if ep_hashes:
                seen_p = {str(p["canonical_hash"]).strip() for p in parents}
                await cur.execute(SQL_LOAD_BRIDGE_ENDPOINTS, (ep_hashes,))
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
                await cur.execute(SQL_CLAIM_NEXT_JOB, (list(self.allowed_gates), self.worker_id))
                job = await cur.fetchone()
                if job is None:
                    return False

                await cur.execute(SQL_LOAD_ARTIFACT, (job["target_hash"],))
                artifact = await cur.fetchone()

                if artifact is None:
                    await cur.execute(SQL_FAIL_MISSING_ARTIFACT_JOB, (job["job_id"], self.worker_id))
                    return True

                # Skip already-terminal artifacts cleanly so duplicate jobs do not churn
                if artifact["epistemic_state"] in ("FORMALLY_PROVEN", "REFUTED"):
                    await cur.execute(SQL_CLOSE_TERMINAL_ARTIFACT_JOB, (job["job_id"], self.worker_id))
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
        is_failed_terminal = gate_res.verdict == "TIMEOUT" or (
            gate_res.verdict == "UNDECIDED"
            and violation_code in {"NOT_AT_SYMBOLIC_PASS", "GAP_BINARY_NOT_FOUND"}
        )
        final_job_status = "FAILED" if is_failed_terminal else "DONE"
        final_err_text = (violation_code or "VERIFICATION_TIMEOUT") if final_job_status == "FAILED" else None
        try:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        SQL_CLOSE_JOB_BEFORE_CERT,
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
                        SQL_INSERT_CERTIFICATE,
                        (
                            gate_res.target_hash,
                            gate_res.verifier_engine,
                            gate_res.verdict,
                            gate_res.granted_state,
                            gate_res.checked_axioms,
                            gate_res.proof_or_log_hash,
                            # Non-finite witness values are stringified (tagged, sign-preserving)
                            # rather than collapsed to JSON null, so the diagnostic magnitude
                            # survives while strict allow_nan=False serialization still holds.
                            strict_jsonb(
                                stringify_nonfinite(gate_res.counterexample_witness), jsonb_cls=Jsonb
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
                            SQL_INSERT_EXPR_AST,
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
        except (PGError, OSError, ValueError, TypeError) as exc:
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
                                SQL_CLOSE_TERMINAL_CONFLICT_JOB,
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
            # A dispatcher crash is an internal verifier failure, not a refutation: persist an
            # UNDECIDED certificate (leaving the artifact's epistemic_state untouched) and keep
            # the full cause chain in error_text instead of a bare str(exc).
            await persist_exception_certificate_tx(
                conn, worker_id=self.worker_id, job=job, artifact=artifact, exc=exc, jsonb_cls=Jsonb
            )
            return True

        # Retry TIMEOUT and transient UNDECIDED verdicts with backoff before exhausting attempts
        violation_code = (
            str(gate_res.counterexample_witness.get("violation", ""))
            if isinstance(gate_res.counterexample_witness, dict)
            else ""
        )
        transient_undecided = violation_code in {"NOT_AT_SYMBOLIC_PASS", "GAP_BINARY_NOT_FOUND"}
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
        backoff = self.reconnect_backoff_sec
        with install_shutdown_signal_handlers(stop_event):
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
                        if last_reap is None or (
                            now_mono - last_reap >= max(10.0, self.stale_lock_timeout_sec / 4.0)
                        ):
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
                except (PGError, OSError, TimeoutError, ValueError, TypeError) as exc:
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
