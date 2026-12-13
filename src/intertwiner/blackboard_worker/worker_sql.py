"""Lock-fenced PostgreSQL SQL statements for AsyncBlackboardWorker."""

from __future__ import annotations

SQL_RECLAIM_STALE_JOBS = """
UPDATE verification_jobs
   SET status = CASE WHEN attempts < max_attempts THEN 'PENDING' ELSE 'FAILED' END,
       worker_id = CASE WHEN attempts < max_attempts THEN NULL ELSE worker_id END,
       locked_at = CASE WHEN attempts < max_attempts THEN NULL ELSE locked_at END,
       error_text = COALESCE(error_text, 'Reclaimed stale RUNNING job lock'),
       available_at = now(),
       finished_at = CASE WHEN attempts < max_attempts THEN NULL ELSE now() END
 WHERE status = 'RUNNING'
   AND requested_gate = ANY(%s)
   AND locked_at < now() - (%s || ' seconds')::INTERVAL
"""

SQL_MARK_JOB_FAILED_OR_RETRY = """
UPDATE verification_jobs
   SET status = %s,
       worker_id = CASE WHEN %s THEN NULL ELSE worker_id END,
       locked_at = CASE WHEN %s THEN NULL ELSE locked_at END,
       error_text = %s,
       available_at = now() + (%s || ' seconds')::INTERVAL,
       finished_at = CASE WHEN %s THEN NULL ELSE now() END
 WHERE job_id = %s
   AND worker_id = %s
   AND status = 'RUNNING'
"""

SQL_CLAIM_NEXT_JOB = """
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
"""

SQL_LOAD_ARTIFACT = """
SELECT canonical_hash, artifact_kind, epistemic_state,
       invariance_class, precision_floor, payload
  FROM blackboard_artifacts
 WHERE canonical_hash = %s
"""

SQL_FAIL_MISSING_ARTIFACT_JOB = """
UPDATE verification_jobs
   SET status = 'FAILED',
       error_text = 'Target artifact not found in blackboard_artifacts',
       finished_at = now()
 WHERE job_id = %s
   AND worker_id = %s
   AND status = 'RUNNING'
"""

SQL_CLOSE_TERMINAL_ARTIFACT_JOB = """
UPDATE verification_jobs
   SET status = 'DONE',
       error_text = NULL,
       finished_at = now()
 WHERE job_id = %s
   AND worker_id = %s
   AND status = 'RUNNING'
"""

SQL_LOAD_PARENTS = """
SELECT a.canonical_hash, a.artifact_kind, a.epistemic_state, a.payload
  FROM artifact_provenance p
  JOIN blackboard_artifacts a ON a.canonical_hash = p.parent_hash
 WHERE p.child_hash = %s
"""

SQL_LOAD_BRIDGE_ENDPOINTS = """
SELECT canonical_hash, artifact_kind, epistemic_state, payload
  FROM blackboard_artifacts
 WHERE canonical_hash = ANY(%s)
"""

SQL_CLOSE_JOB_BEFORE_CERT = """
UPDATE verification_jobs
   SET status = %s, finished_at = now(), error_text = %s
 WHERE job_id = %s
   AND worker_id = %s
   AND status = 'RUNNING'
"""

SQL_INSERT_CERTIFICATE = """
INSERT INTO verification_certificates (
    target_hash, verifier_engine, verdict, granted_state,
    checked_axioms, proof_or_log_hash, counterexample_witness, elapsed_ms
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
"""

SQL_INSERT_EXPR_AST = """
INSERT INTO expr_ast_index (
    expr_hash, artifact_hash, role, label, is_monic, canonical_ast
) VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT DO NOTHING
"""

SQL_CLOSE_TERMINAL_CONFLICT_JOB = """
UPDATE verification_jobs
   SET status = 'DONE', finished_at = now(), error_text = NULL
 WHERE job_id = %s
   AND worker_id = %s
   AND status = 'RUNNING'
"""

__all__ = [
    "SQL_CLAIM_NEXT_JOB",
    "SQL_CLOSE_JOB_BEFORE_CERT",
    "SQL_CLOSE_TERMINAL_ARTIFACT_JOB",
    "SQL_CLOSE_TERMINAL_CONFLICT_JOB",
    "SQL_FAIL_MISSING_ARTIFACT_JOB",
    "SQL_INSERT_CERTIFICATE",
    "SQL_INSERT_EXPR_AST",
    "SQL_LOAD_ARTIFACT",
    "SQL_LOAD_BRIDGE_ENDPOINTS",
    "SQL_LOAD_PARENTS",
    "SQL_MARK_JOB_FAILED_OR_RETRY",
    "SQL_RECLAIM_STALE_JOBS",
]
