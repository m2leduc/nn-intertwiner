from __future__ import annotations

import logging
from typing import Any

from intertwiner._shared import PGError, strict_jsonb, stringify_nonfinite

from .models import (
    GateEvaluationResult,
    VerifierEngine,
    _exception_cause_chain,
    _safe_json_sha256,
)
from .worker_sql import SQL_INSERT_CERTIFICATE, SQL_MARK_JOB_FAILED_OR_RETRY

logger = logging.getLogger(__name__)

# Best-effort verifier engine for exception certificates, keyed by artifact kind
# (the dispatcher crashed before returning an engine-specific result).
KIND_TO_ENGINE: dict[str, VerifierEngine] = {
    "ALGEBRAIC_SPEC": "GAP_SLA",
    "SYMMETRY_CHAIN": "GAP_SLA_CHAIN",
    "DISCRETE_COMPLEX": "CHAIN_COMPLEX",
    "DYNAMICAL_INVARIANT": "SYMPY",
    "BRIDGE_MORPHISM": "SYMPY",
}


def exception_chain_text(exc: BaseException) -> str:
    """One-line rendering of an exception plus its full cause chain for job `error_text`."""
    return " <- ".join(_exception_cause_chain(exc))


def build_exception_certificate(
    *, job: dict[str, Any], artifact: dict[str, Any], exc: BaseException
) -> GateEvaluationResult:
    """
    UNDECIDED `VERIFIER_EXCEPTION` certificate for a dispatcher crash. A crash is an
    internal verifier failure, not a refutation: the artifact's epistemic_state stays
    untouched, and the full cause chain is preserved in the witness for diagnostics.
    """
    witness: dict[str, Any] = {
        "violation": "VERIFIER_EXCEPTION",
        "error_type": type(exc).__name__,
        "error": str(exc),
        "cause_chain": _exception_cause_chain(exc),
        "requested_gate": str(job["requested_gate"]),
    }
    return GateEvaluationResult(
        target_hash=str(artifact["canonical_hash"]).strip(),
        verifier_engine=KIND_TO_ENGINE.get(str(artifact.get("artifact_kind")), "SYMPY"),
        verdict="UNDECIDED",
        granted_state=None,
        checked_axioms=["VERIFIER_DISPATCH"],
        proof_or_log_hash=_safe_json_sha256(witness),
        counterexample_witness=witness,
        elapsed_ms=0,
    )


async def persist_exception_certificate_tx(
    conn: Any,
    *,
    worker_id: str,
    job: dict[str, Any],
    artifact: dict[str, Any],
    exc: BaseException,
    jsonb_cls: Any = None,
) -> None:
    """
    Persist an UNDECIDED `VERIFIER_EXCEPTION` certificate for a dispatcher crash and mark
    the job failed-or-retry in the same transaction, keeping the full exception cause
    chain in both the certificate witness and the job `error_text`.
    """
    gate_res = build_exception_certificate(job=job, artifact=artifact, exc=exc)
    error_text = exception_chain_text(exc)
    retryable = int(job["attempts"]) < int(job["max_attempts"])
    backoff_sec = min(300, 5 * (2 ** int(job["attempts"])))
    mark_params = (
        "PENDING" if retryable else "FAILED",
        retryable,
        retryable,
        error_text[:2000],
        str(backoff_sec),
        retryable,
        job["job_id"],
        worker_id,
    )
    try:
        async with conn.transaction():
            async with conn.cursor() as cur:
                await cur.execute(
                    SQL_INSERT_CERTIFICATE,
                    (
                        gate_res.target_hash,
                        gate_res.verifier_engine,
                        gate_res.verdict,
                        gate_res.granted_state,
                        gate_res.checked_axioms,
                        gate_res.proof_or_log_hash,
                        strict_jsonb(stringify_nonfinite(gate_res.counterexample_witness), jsonb_cls=jsonb_cls)
                        if gate_res.counterexample_witness is not None
                        else None,
                        gate_res.elapsed_ms,
                    ),
                )
                await cur.execute(SQL_MARK_JOB_FAILED_OR_RETRY, mark_params)
    except (PGError, OSError, ValueError, TypeError) as db_exc:
        logger.error(
            "[%s] Could not persist exception certificate for job %s: %s; falling back to job-only failure mark.",
            worker_id,
            job["job_id"],
            db_exc,
        )
        try:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(SQL_MARK_JOB_FAILED_OR_RETRY, mark_params)
        except (PGError, OSError) as rec_exc:
            logger.error(
                "[%s] Could not release RUNNING lock for job %s: %s",
                worker_id,
                job["job_id"],
                rec_exc,
            )
