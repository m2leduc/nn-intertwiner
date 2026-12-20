-- psql -X -f tools/audit_failed_lean_jobs.sql "$DSN" > lean_jobs_audit.json
-- Certificates are linked by target, not job. Include timestamps and later jobs
-- to distinguish an exhausted attempt from a subsequent successful verification.
-- Omit payloads, free-form error text, logs and witness bodies.
\set ON_ERROR_STOP on
\set QUIET on
\pset pager off
\pset format unaligned
\pset tuples_only on
BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY;
SET LOCAL search_path = pg_catalog, public, pg_temp;
SET LOCAL lock_timeout = '3s';
SET LOCAL statement_timeout = '30s';

WITH failed AS (
    SELECT j.job_id, j.target_hash, j.attempts, j.max_attempts, j.created_at, j.finished_at,
           a.artifact_kind, a.epistemic_state,
           CASE
               WHEN j.error_text IS NULL THEN 'NO_ERROR_RECORDED'
               WHEN j.error_text IN ('NOT_AT_SYMBOLIC_PASS', 'GAP_BINARY_NOT_FOUND',
                                     'LEAN4_TIMEOUT', 'LEAN4_HEARTBEAT_TIMEOUT', 'VERIFICATION_TIMEOUT',
                                     'LEAN4_RESOURCE_EXHAUSTED') THEN j.error_text
               WHEN j.error_text LIKE 'DB persistence error:%' THEN 'DB_PERSISTENCE_ERROR'
               WHEN j.error_text = 'Reclaimed stale RUNNING job lock' THEN 'STALE_LOCK'
               WHEN j.error_text = 'Target artifact not found in blackboard_artifacts' THEN 'MISSING_TARGET'
               WHEN j.error_text LIKE 'TIMEOUT:%' THEN 'TIMEOUT'
               WHEN j.error_text LIKE 'UNDECIDED:%' THEN 'UNDECIDED'
               ELSE coalesce(substring(j.error_text FROM '^([A-Za-z]+(?:Error|Exception)):'), 'OTHER')
           END AS error_category
    FROM verification_jobs j
    LEFT JOIN blackboard_artifacts a ON a.canonical_hash = j.target_hash
    WHERE j.requested_gate = 'LEAN4' AND j.status = 'FAILED'
), evidence AS (
    SELECT f.*,
           ARRAY(
               SELECT jsonb_build_object('id', j.job_id, 'gate', j.requested_gate,
                                         'status', j.status, 'finished', j.finished_at)
               FROM verification_jobs j
               WHERE j.target_hash = f.target_hash AND j.job_id <> f.job_id
               ORDER BY j.job_id
           ) AS other_jobs,
           ARRAY(
               SELECT jsonb_build_object(
                   'id', c.cert_id, 'created', c.created_at, 'engine', c.verifier_engine,
                   'verdict', c.verdict, 'grant', c.granted_state, 'elapsed_ms', c.elapsed_ms,
                   'violation', substring(c.counterexample_witness->>'violation' FROM '^[A-Z][A-Z0-9_]{0,79}$'),
                   'timeout_sec', CASE WHEN jsonb_typeof(c.counterexample_witness->'timeout_sec') = 'number'
                                       THEN c.counterexample_witness->'timeout_sec' END
               )
               FROM verification_certificates c
               WHERE c.target_hash = f.target_hash
               ORDER BY c.created_at, c.cert_id
           ) AS target_certificates
    FROM failed f
)
SELECT jsonb_pretty(jsonb_build_object(
    'snapshot_utc', transaction_timestamp() AT TIME ZONE 'UTC',
    'read_only', current_setting('transaction_read_only'),
    'failed_lean_jobs', coalesce(jsonb_agg(to_jsonb(e) ORDER BY e.job_id), '[]'::jsonb)
)) FROM evidence e;
ROLLBACK;
