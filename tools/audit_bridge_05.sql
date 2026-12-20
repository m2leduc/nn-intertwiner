-- Run with psql -X -f tools/audit_bridge_05.sql "$DSN"
-- Add -v details=on for IDs and evidence per affected bridge. No raw payloads.
-- Output is one JSON document. Run in a new session with SELECT access to
-- blackboard_artifacts, artifact_provenance and verification_certificates.
-- migration_05_invalid includes reject and invalid_checks_type.
-- unknown_accepted and accepted_review are additional leads, not blockers.
-- Downstream counts exclude invalid roots. They measure current reachability,
-- not whether a verifier used a particular parent when issuing a certificate.
-- No explicit parent can be legitimate for a bridge with symbolic labels.
\set ON_ERROR_STOP on
\set QUIET on
\pset pager off
\pset format unaligned
\pset tuples_only on
\if :{?details}
\else
  \set details off
\endif

BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY;
SET LOCAL search_path = pg_catalog, public, pg_temp;
SET LOCAL lock_timeout = '3s';
SET LOCAL statement_timeout = '120s';

WITH RECURSIVE
bridges AS MATERIALIZED (
    SELECT canonical_hash AS id, producer_module, model_version, epistemic_state,
           payload->>'morphism_kind' AS kind,
           jsonb_typeof(payload->'commuting_checks') AS checks_type,
           CASE WHEN jsonb_typeof(payload->'commuting_checks') = 'array'
                THEN jsonb_array_length(payload->'commuting_checks') END AS check_count,
           payload->'source_hash' AS src, payload->'target_hash' AS dst,
           jsonb_typeof(payload->'source_label') = 'string'
               AND btrim(payload->>'source_label') <> '' AS source_labeled,
           jsonb_typeof(payload->'target_label') = 'string'
               AND btrim(payload->>'target_label') <> '' AS target_labeled,
           (payload->>'target_label') LIKE 'higgs\_broken\_%' AS higgs_label
    FROM blackboard_artifacts WHERE artifact_kind = 'BRIDGE_MORPHISM'
),
-- An absent key yields SQL NULL. A present JSON null has type 'null'.
endpoints AS (
    SELECT b.id, e.side,
           CASE WHEN e.val IS NULL THEN 'missing'
                WHEN jsonb_typeof(e.val) <> 'string' THEN 'json_' || jsonb_typeof(e.val)
                WHEN e.txt = '' THEN 'empty'
                WHEN e.txt ~ '^[[:space:]]+$' THEN 'whitespace'
                WHEN e.txt ~ '^[0-9a-f]{64}$' THEN 'hash'
                WHEN char_length(e.txt) = 64 THEN 'malformed_64'
                WHEN e.trimmed ~ '^[0-9a-f]{64}$' THEN 'padded_hash'
                ELSE 'label' END AS category,
           CASE WHEN jsonb_typeof(e.val) = 'string' AND e.trimmed ~ '^[0-9a-f]{64}$'
                THEN e.trimmed::char(64) END AS lookup_id
    FROM bridges b
    CROSS JOIN LATERAL (
        SELECT side, val, val #>> '{}' AS txt,
               regexp_replace(val #>> '{}', '^[[:space:]]+|[[:space:]]+$', '', 'g') AS trimmed
        FROM (VALUES ('source', b.src), ('target', b.dst)) AS v(side, val)
    ) e
),
-- Keep FALSE separate from UNKNOWN. CHECK accepts UNKNOWN. Non-array checks
-- are invalid and can also raise an array-length error in the original SQL.
assessed AS (
    SELECT b.id, b.producer_module, b.model_version, b.epistemic_state, b.kind,
           coalesce(b.higgs_label, false) AS higgs_label,
           coalesce(b.source_labeled, false) AS source_labeled,
           coalesce(b.target_labeled, false) AS target_labeled,
           s.category AS source_kind, t.category AS target_kind,
           CASE WHEN b.checks_type IS NULL THEN 'missing'
                WHEN b.checks_type <> 'array' THEN 'json_' || b.checks_type
                WHEN b.check_count = 0 THEN 'empty' ELSE 'nonempty' END AS checks,
           CASE WHEN b.checks_type <> 'array' THEN 'invalid_checks_type'
                WHEN b.check_count = 0
                  OR s.category = 'malformed_64' OR s.category LIKE 'json\_%'
                  OR t.category = 'malformed_64' OR t.category LIKE 'json\_%'
                    THEN 'reject'
                WHEN b.checks_type IS NULL OR s.category = 'missing' OR t.category = 'missing'
                    THEN 'unknown_accepted'
                WHEN s.category IN ('empty', 'whitespace', 'padded_hash')
                  OR t.category IN ('empty', 'whitespace', 'padded_hash')
                    THEN 'accepted_review'
                ELSE 'accepted' END AS disposition
    FROM bridges b
    JOIN endpoints s ON s.id = b.id AND s.side = 'source'
    JOIN endpoints t ON t.id = b.id AND t.side = 'target'
),
affected AS (
    SELECT * FROM assessed WHERE disposition <> 'accepted'
),
-- Mirror the worker's two independent parent sources. Labels do not resolve
-- to artifacts. A missing hash lookup alone does not prove lost provenance.
links AS (
    SELECT p.child_hash AS child, p.parent_hash AS parent, 'provenance' AS via
    FROM artifact_provenance p
    UNION ALL
    SELECT id, lookup_id, side FROM endpoints WHERE lookup_id IS NOT NULL
),
dependencies AS (
    SELECT l.child,
           array_agg(DISTINCT l.parent ORDER BY l.parent)
               FILTER (WHERE l.via = 'provenance') AS parents,
           array_agg(DISTINCT l.parent ORDER BY l.parent)
               FILTER (WHERE p.epistemic_state = 'REFUTED') AS refuted_dependencies,
           array_agg(DISTINCT l.parent ORDER BY l.parent)
               FILTER (WHERE l.via <> 'provenance' AND p.canonical_hash IS NULL) AS unresolved_endpoints
    FROM links l JOIN affected a ON a.id = l.child
    LEFT JOIN blackboard_artifacts p ON p.canonical_hash = l.parent
    GROUP BY l.child
),
pass_history AS (
    SELECT c.target_hash, array_agg(DISTINCT coalesce(c.granted_state::text, 'NULL')
                                    ORDER BY coalesce(c.granted_state::text, 'NULL')) AS grants,
           array_agg(c.cert_id ORDER BY c.cert_id) AS cert_ids
    FROM verification_certificates c JOIN affected a ON a.id = c.target_hash
    WHERE c.verdict = 'PASS'
    GROUP BY c.target_hash
),
evidence AS (
    SELECT a.*, coalesce(d.parents, '{}') AS parents,
           coalesce(d.refuted_dependencies, '{}') AS refuted_dependencies,
           coalesce(d.unresolved_endpoints, '{}') AS unresolved_endpoints,
           coalesce(h.grants, '{}') AS past_grants, coalesce(h.cert_ids, '{}') AS pass_cert_ids
    FROM affected a
    LEFT JOIN dependencies d ON d.child = a.id
    LEFT JOIN pass_history h ON h.target_hash = a.id
),
-- UNION deduplicates repeated paths and terminates even with endpoint cycles.
downstream(id) AS (
    SELECT id FROM affected WHERE disposition IN ('reject', 'invalid_checks_type')
    UNION
    SELECT l.child FROM downstream d JOIN links l ON l.parent = d.id
),
exposure AS (
    SELECT b.artifact_kind, b.epistemic_state, count(*) AS artifacts,
           CASE WHEN :'details'::boolean THEN array_agg(d.id ORDER BY d.id) END AS ids
    FROM downstream d JOIN blackboard_artifacts b ON b.canonical_hash = d.id
    WHERE NOT EXISTS (SELECT 1 FROM affected a WHERE a.id = d.id
                      AND a.disposition IN ('reject', 'invalid_checks_type'))
    GROUP BY 1, 2
),
breakdown AS (
    SELECT disposition, producer_module, model_version, kind, epistemic_state,
           source_kind, target_kind, checks, source_labeled, target_labeled, higgs_label,
           count(*) AS artifacts,
           count(*) FILTER (WHERE cardinality(parents) = 0) AS no_explicit_parent,
           count(*) FILTER (WHERE cardinality(refuted_dependencies) > 0) AS with_refuted_dependency,
           count(*) FILTER (WHERE cardinality(unresolved_endpoints) > 0) AS with_unresolved_hash,
           count(*) FILTER (WHERE past_grants && ARRAY['SYMBOLIC_PASS','FORMALLY_PROVEN']) AS ever_symbolic_or_formal,
           count(*) FILTER (WHERE 'NULL' = ANY(past_grants)) AS pass_without_grant
    FROM evidence GROUP BY 1,2,3,4,5,6,7,8,9,10,11
)
SELECT jsonb_pretty(jsonb_build_object(
    'snapshot_utc', transaction_timestamp() AT TIME ZONE 'UTC',
    'read_only', current_setting('transaction_read_only'),
    'installed_check', (SELECT pg_get_constraintdef(oid) FROM pg_constraint
                        WHERE conrelid = 'blackboard_artifacts'::regclass
                          AND conname = 'chk_bridge_requires_commuting_checks'),
    'totals', (SELECT jsonb_build_object(
        'all_bridges', count(*),
        'migration_05_invalid', count(*) FILTER (WHERE disposition IN ('reject', 'invalid_checks_type')),
        'invalid_checks_type', count(*) FILTER (WHERE disposition = 'invalid_checks_type'),
        'unknown_accepted', count(*) FILTER (WHERE disposition = 'unknown_accepted'),
        'accepted_review', count(*) FILTER (WHERE disposition = 'accepted_review'),
        'other_accepted', count(*) FILTER (WHERE disposition = 'accepted')
    ) FROM assessed),
    'breakdown', coalesce((SELECT jsonb_agg(to_jsonb(g) ORDER BY g.disposition, g.artifacts DESC, to_jsonb(g))
                           FROM breakdown g), '[]'),
    'downstream_of_invalid', coalesce((SELECT jsonb_agg(to_jsonb(x) ORDER BY x.artifact_kind, x.epistemic_state)
                                      FROM exposure x), '[]'),
    'details', CASE WHEN :'details'::boolean THEN
        coalesce((SELECT jsonb_agg(to_jsonb(e) ORDER BY e.id) FROM evidence e), '[]') END
));
ROLLBACK;
