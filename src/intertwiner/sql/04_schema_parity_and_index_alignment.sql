-- =============================================================================
-- Migration 04: Index NULLS LAST Alignment & Schema Parity for Existing DBs
-- Safe idempotent upgrade for databases that already applied 01 + 02 + 03.
-- =============================================================================

BEGIN;

-- 1. Align idx_certs_formal_created with pg_collector ORDER BY (... DESC NULLS LAST, created_at DESC)
DROP INDEX IF EXISTS idx_certs_formal_created;
CREATE INDEX IF NOT EXISTS idx_certs_formal_created
    ON verification_certificates ((granted_state = 'FORMALLY_PROVEN') DESC NULLS LAST, created_at DESC);

-- 2. Ensure verification_jobs.requested_gate has named CHECK constraint
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'chk_verification_jobs_requested_gate'
    ) THEN
        ALTER TABLE verification_jobs
            ADD CONSTRAINT chk_verification_jobs_requested_gate
            CHECK (requested_gate IN ('AUTO', 'LEAN4'));
    END IF;
END;
$$;

-- 3. Upgrade any non-RESTRICT FKs on core blackboard tables to ON DELETE RESTRICT
DO $$
DECLARE
    rec RECORD;
BEGIN
    FOR rec IN
        SELECT con.conname,
               rel.relname AS table_name,
               att.attname AS col_name,
               ref_rel.relname AS ref_table,
               ref_att.attname AS ref_col
          FROM pg_constraint con
          JOIN pg_class rel ON rel.oid = con.conrelid
          JOIN pg_class ref_rel ON ref_rel.oid = con.confrelid
          JOIN pg_attribute att ON att.attrelid = con.conrelid AND att.attnum = con.conkey[1]
          JOIN pg_attribute ref_att ON ref_att.attrelid = con.confrelid AND ref_att.attnum = con.confkey[1]
         WHERE con.contype = 'f'
           AND con.confdeltype <> 'r'
           AND rel.relnamespace = 'public'::regnamespace
           AND rel.relname IN (
               'artifact_provenance',
               'expr_ast_index',
               'verification_certificates',
               'verification_jobs',
               'counterexample_feedback'
           )
    LOOP
        EXECUTE format(
            'ALTER TABLE %I DROP CONSTRAINT %I, ADD CONSTRAINT %I FOREIGN KEY (%I) REFERENCES %I(%I) ON DELETE RESTRICT',
            rec.table_name, rec.conname, rec.conname, rec.col_name, rec.ref_table, rec.ref_col
        );
    END LOOP;
END;
$$;

-- 4. Ensure t_guard_artifact_immutability fires BEFORE INSERT OR UPDATE OR DELETE (with ERRCODE P0002)
CREATE OR REPLACE FUNCTION trg_guard_artifact_immutability()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'INSERT' THEN
        IF NEW.epistemic_state <> 'CONJECTURED' THEN
            RAISE EXCEPTION 'All artifacts must be inserted in CONJECTURED state (got %)', NEW.epistemic_state;
        END IF;
        RETURN NEW;
    END IF;

    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'blackboard_artifacts is strictly append-only (DELETE forbidden).';
    END IF;

    IF NEW.artifact_id IS DISTINCT FROM OLD.artifact_id
       OR NEW.canonical_hash IS DISTINCT FROM OLD.canonical_hash
       OR NEW.artifact_kind IS DISTINCT FROM OLD.artifact_kind
       OR NEW.producer_module IS DISTINCT FROM OLD.producer_module
       OR NEW.model_version IS DISTINCT FROM OLD.model_version
       OR NEW.precision_mode IS DISTINCT FROM OLD.precision_mode
       OR NEW.ood_regime_tag IS DISTINCT FROM OLD.ood_regime_tag
       OR NEW.invariance_class IS DISTINCT FROM OLD.invariance_class
       OR NEW.residual_l2 IS DISTINCT FROM OLD.residual_l2
       OR NEW.precision_floor IS DISTINCT FROM OLD.precision_floor
       OR NEW.payload IS DISTINCT FROM OLD.payload
       OR NEW.created_at IS DISTINCT FROM OLD.created_at THEN
        RAISE EXCEPTION 'blackboard_artifacts payloads and envelope metadata are strictly immutable.';
    END IF;

    -- Defense-in-depth: in multi-tenant DBs, also REVOKE UPDATE ON blackboard_artifacts FROM non-owner roles
    -- so untrusted sessions cannot create pg_temp triggers to raise pg_trigger_depth().
    IF current_setting('blackboard.internal_gate', true) IS DISTINCT FROM 'on'
       OR pg_trigger_depth() <= 1 THEN
        RAISE EXCEPTION 'blackboard_artifacts can only be updated via inserting a verification_certificates record.';
    END IF;

    IF NEW.epistemic_state <> OLD.epistemic_state THEN
        IF OLD.epistemic_state IN ('FORMALLY_PROVEN', 'REFUTED') THEN
            RAISE EXCEPTION 'Terminal epistemic_state % cannot transition to %.', OLD.epistemic_state, NEW.epistemic_state
                USING ERRCODE = 'P0002';
        END IF;

        IF NEW.epistemic_state <> 'REFUTED'
           AND epistemic_state_rank(NEW.epistemic_state) <= epistemic_state_rank(OLD.epistemic_state) THEN
            RAISE EXCEPTION 'Invalid epistemic_state downgrade from % to %.', OLD.epistemic_state, NEW.epistemic_state;
        END IF;
    END IF;

    NEW.updated_at := now();
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS t_guard_artifact_immutability ON blackboard_artifacts;
CREATE TRIGGER t_guard_artifact_immutability
    BEFORE INSERT OR UPDATE OR DELETE ON blackboard_artifacts
    FOR EACH ROW EXECUTE FUNCTION trg_guard_artifact_immutability();

-- 5. Enforce exact anomaly declarations on new writes. Defer the scan of
-- append-only history to 08, including sites with this migration already recorded.
ALTER TABLE blackboard_artifacts
    DROP CONSTRAINT IF EXISTS chk_algebraic_anomaly_free_on_pass,
    ADD CONSTRAINT chk_algebraic_anomaly_free_on_pass
        CHECK (
            artifact_kind <> 'ALGEBRAIC_SPEC'
            OR epistemic_state NOT IN ('SYMBOLIC_PASS', 'FORMALLY_PROVEN')
            OR (
                (payload #> '{anomaly_cubic_gauge,p}')::text = '0'
                AND (payload #> '{anomaly_cubic_gauge,q}')::text ~ '^-?[1-9][0-9]*$' COLLATE "C"
                AND (payload #> '{anomaly_mixed_grav,p}')::text = '0'
                AND (payload #> '{anomaly_mixed_grav,q}')::text ~ '^-?[1-9][0-9]*$' COLLATE "C"
                AND (payload->'witten_su2_parity')::text = '0'
            ) IS TRUE
        ) NOT VALID;

CREATE OR REPLACE VIEW v_cross_module_invariant_matches AS
SELECT
    e.expr_hash,
    COUNT(DISTINCT e.artifact_hash)                                              AS artifact_count,
    ARRAY_AGG(DISTINCT a.artifact_kind::TEXT ORDER BY a.artifact_kind::TEXT)     AS artifact_kinds,
    ARRAY_AGG(DISTINCT a.producer_module::TEXT ORDER BY a.producer_module::TEXT) AS producers,
    ARRAY_AGG(DISTINCT e.artifact_hash ORDER BY e.artifact_hash)                 AS artifact_hashes,
    (ARRAY_AGG(e.canonical_ast ORDER BY e.artifact_hash, e.role, e.label))[1]    AS canonical_ast
FROM expr_ast_index e
JOIN blackboard_artifacts a ON a.canonical_hash = e.artifact_hash
WHERE a.epistemic_state IN ('NUMERICAL_PASS', 'SYMBOLIC_PASS', 'FORMALLY_PROVEN')
  AND a.invariance_class <> 'GAUGE_FIXED_REP'
GROUP BY e.expr_hash
HAVING COUNT(DISTINCT a.producer_module) >= 2;

COMMIT;
