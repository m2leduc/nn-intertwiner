-- =============================================================================
-- Symbolic Physics Blackboard DDL (PostgreSQL 16+)
-- Append-only, content-addressed, certificate-gated mathematical artifact store
-- =============================================================================

BEGIN;

-- ---------------------------------------------------------------------------
-- 1. Core Domain Enums
-- ---------------------------------------------------------------------------

CREATE TYPE artifact_kind_enum AS ENUM (
    'ALGEBRAIC_SPEC',
    'SYMMETRY_CHAIN',
    'DISCRETE_COMPLEX',
    'DYNAMICAL_INVARIANT',
    'BRIDGE_MORPHISM'
);

CREATE TYPE epistemic_state_enum AS ENUM (
    'CONJECTURED',
    'NUMERICAL_PASS',
    'SYMBOLIC_PASS',
    'FORMALLY_PROVEN',
    'REFUTED'
);

CREATE TYPE invariance_class_enum AS ENUM (
    'STRICT_INVARIANT',
    'EQUIVARIANT_TENSOR',
    'GAUGE_FIXED_REP'
);

CREATE TYPE producer_module_enum AS ENUM (
    'clifford_gatr',
    'equivariant_gnn',
    'jet_sindy',
    'rg_generator',
    'bridge_opt',
    'verifier'
);

CREATE TYPE verifier_engine_enum AS ENUM (
    'SYMPY',
    'GAP',
    'GAP_SLA',
    'GAP_SLA_CHAIN',
    'CHAIN_COMPLEX',
    'FP64_INTEGRATOR',
    'PYTORCH_SPINOR',
    'STIM_OOD',
    'LEAN4'
);

CREATE TYPE verdict_enum AS ENUM (
    'PASS',
    'FAIL',
    'TIMEOUT',
    'UNDECIDED'
);

-- ---------------------------------------------------------------------------
-- 2. Universal Blackboard Envelope + Typed JSONB Payload
-- ---------------------------------------------------------------------------

CREATE TABLE blackboard_artifacts (
    artifact_id      UUID                  PRIMARY KEY,
    canonical_hash   CHAR(64)              NOT NULL UNIQUE,
    artifact_kind    artifact_kind_enum    NOT NULL,
    producer_module  producer_module_enum  NOT NULL,
    model_version    TEXT                  NOT NULL,
    precision_mode   TEXT                  NOT NULL
        CHECK (precision_mode IN ('bf16', 'fp32', 'fp64', 'exact')),
    ood_regime_tag   TEXT                  NOT NULL,
    invariance_class invariance_class_enum NOT NULL,
    epistemic_state  epistemic_state_enum  NOT NULL DEFAULT 'CONJECTURED',
    residual_l2      DOUBLE PRECISION
        CHECK (
            residual_l2 IS NULL
            OR (residual_l2 >= 0.0 AND residual_l2 <> 'NaN'::DOUBLE PRECISION AND residual_l2 <> 'Infinity'::DOUBLE PRECISION)
        ),
    precision_floor  DOUBLE PRECISION
        CHECK (
            precision_floor IS NULL
            OR (
                precision_floor >= 0.0 AND precision_floor <> 'NaN'::DOUBLE PRECISION AND precision_floor <> 'Infinity'::DOUBLE PRECISION
            )
        ),
    payload          JSONB                 NOT NULL,
    created_at       TIMESTAMPTZ           NOT NULL DEFAULT now(),
    updated_at       TIMESTAMPTZ           NOT NULL DEFAULT now(),

    -- Content-address integrity
    CONSTRAINT chk_canonical_hash_hex
        CHECK (canonical_hash ~ '^[0-9a-f]{64}$'),

    -- Raw neural latents are schema-illegal on the blackboard
    CONSTRAINT chk_no_raw_latents
        CHECK (
            NOT (
                payload ? 'raw_latent'
                OR payload ? 'hidden_state'
                OR payload ? 'embedding_vector'
            )
            AND payload::TEXT !~ '"(raw_latent|hidden_state|embedding_vector)"[[:space:]]*:'
        ),

    -- Match the worker's JSON integers. Casting JSONB itself to text keeps
    -- string quotes and decimal scales. Missing fields must never pass as UNKNOWN.
    CONSTRAINT chk_algebraic_anomaly_free_on_pass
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
        ),

    -- Missing keys yield UNKNOWN. Require a definite TRUE, canonical labels
    -- or lowercase SHA-256 references, and a nonempty array of checks.
    CONSTRAINT chk_bridge_requires_commuting_checks
        CHECK (
            artifact_kind <> 'BRIDGE_MORPHISM'
            OR (
                CASE WHEN jsonb_typeof(payload->'commuting_checks') = 'array'
                     THEN jsonb_array_length(payload->'commuting_checks') > 0
                     ELSE FALSE END
                -- Match Python str.strip() independent of the database locale.
                AND jsonb_typeof(payload->'source_hash') = 'string'
                AND payload->>'source_hash' <> ''
                AND payload->>'source_hash' = btrim(payload->>'source_hash',
                    U&'\0009\000A\000B\000C\000D\001C\001D\001E\001F\0020\0085\00A0\1680\2000\2001\2002\2003\2004\2005\2006\2007\2008\2009\200A\2028\2029\202F\205F\3000')
                AND (
                    char_length(payload->>'source_hash') <> 64
                    OR payload->>'source_hash' ~ '^[0-9a-f]{64}$' COLLATE "C"
                )
                AND jsonb_typeof(payload->'target_hash') = 'string'
                AND payload->>'target_hash' <> ''
                AND payload->>'target_hash' = btrim(payload->>'target_hash',
                    U&'\0009\000A\000B\000C\000D\001C\001D\001E\001F\0020\0085\00A0\1680\2000\2001\2002\2003\2004\2005\2006\2007\2008\2009\200A\2028\2029\202F\205F\3000')
                AND (
                    char_length(payload->>'target_hash') <> 64
                    OR payload->>'target_hash' ~ '^[0-9a-f]{64}$' COLLATE "C"
                )
            ) IS TRUE
        )
);

-- ---------------------------------------------------------------------------
-- 3. Provenance DAG Edges (Referentially Enforced Parent Links)
-- ---------------------------------------------------------------------------

CREATE TABLE artifact_provenance (
    child_hash    CHAR(64) NOT NULL
        REFERENCES blackboard_artifacts(canonical_hash) ON DELETE RESTRICT,
    parent_hash   CHAR(64) NOT NULL
        REFERENCES blackboard_artifacts(canonical_hash) ON DELETE RESTRICT,
    relation_role TEXT     NOT NULL DEFAULT 'derived_from',
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (child_hash, parent_hash, relation_role),
    CHECK (child_hash <> parent_hash)
);

-- Enforce full DAG acyclicity on artifact_provenance (blocks 2+ cycles)
CREATE OR REPLACE FUNCTION trg_enforce_provenance_dag()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    v_cycle BOOLEAN;
BEGIN
    -- Serialize concurrent provenance edge inserts to prevent READ COMMITTED 2-cycle races
    PERFORM pg_advisory_xact_lock(hashtext('artifact_provenance_dag'));

    WITH RECURSIVE ancestors(node) AS (
        SELECT ap.parent_hash
          FROM artifact_provenance ap
         WHERE ap.child_hash = NEW.parent_hash
        UNION
        SELECT ap.parent_hash
          FROM artifact_provenance ap
          JOIN ancestors a ON ap.child_hash = a.node
    )
    SELECT EXISTS (
        SELECT 1 FROM ancestors WHERE node = NEW.child_hash
    ) INTO v_cycle;

    IF v_cycle THEN
        RAISE EXCEPTION 'Provenance cycle detected: inserting edge (% -> %) would violate DAG acyclicity.',
            NEW.child_hash, NEW.parent_hash;
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER t_enforce_provenance_dag
    BEFORE INSERT ON artifact_provenance
    FOR EACH ROW EXECUTE FUNCTION trg_enforce_provenance_dag();

CREATE OR REPLACE FUNCTION trg_forbid_provenance_mutation()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'artifact_provenance is strictly append-only (UPDATE/DELETE forbidden).';
END;
$$;

CREATE TRIGGER t_forbid_provenance_mutation
    BEFORE UPDATE OR DELETE ON artifact_provenance
    FOR EACH ROW EXECUTE FUNCTION trg_forbid_provenance_mutation();

-- ---------------------------------------------------------------------------
-- 4. Cross-Model Canonical ExprAST Index (O(1) Invariant Collision Joins)
-- ---------------------------------------------------------------------------

CREATE TABLE expr_ast_index (
    expr_hash     CHAR(64) NOT NULL CHECK (expr_hash ~ '^[0-9a-f]{64}$'),
    artifact_hash CHAR(64) NOT NULL
        REFERENCES blackboard_artifacts(canonical_hash) ON DELETE RESTRICT,
    role          TEXT     NOT NULL, -- e.g. 'invariant_poly', 'beta_2loop', 'conserved_invariant', 'casimir_2'
    label         TEXT     NOT NULL,
    is_monic      BOOLEAN  NOT NULL DEFAULT TRUE,
    canonical_ast JSONB    NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (expr_hash, artifact_hash, role, label)
);

CREATE OR REPLACE FUNCTION trg_forbid_expr_ast_mutation()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'expr_ast_index is strictly append-only (UPDATE/DELETE forbidden).';
END;
$$;

CREATE TRIGGER t_forbid_expr_ast_mutation
    BEFORE UPDATE OR DELETE ON expr_ast_index
    FOR EACH ROW EXECUTE FUNCTION trg_forbid_expr_ast_mutation();

-- ---------------------------------------------------------------------------
-- 5. Immutable Verification Certificate Audit Trail
-- ---------------------------------------------------------------------------

CREATE TABLE verification_certificates (
    cert_id                BIGSERIAL            PRIMARY KEY,
    target_hash            CHAR(64)             NOT NULL
        REFERENCES blackboard_artifacts(canonical_hash) ON DELETE RESTRICT,
    verifier_engine        verifier_engine_enum NOT NULL,
    verdict                verdict_enum         NOT NULL,
    granted_state          epistemic_state_enum, -- Target state certified when verdict = 'PASS'
    checked_axioms         TEXT[]               NOT NULL,
    proof_or_log_hash      CHAR(64)             NOT NULL CHECK (proof_or_log_hash ~ '^[0-9a-f]{64}$'),
    counterexample_witness JSONB,
    elapsed_ms             INTEGER              CHECK (elapsed_ms IS NULL OR elapsed_ms >= 0),
    created_at             TIMESTAMPTZ          NOT NULL DEFAULT now(),

    CONSTRAINT chk_fail_requires_witness
        CHECK (verdict <> 'FAIL' OR counterexample_witness IS NOT NULL),
    CONSTRAINT chk_pass_forbids_witness
        CHECK (verdict <> 'PASS' OR counterexample_witness IS NULL),
    CONSTRAINT chk_pass_requires_granted_state
        CHECK (
            verdict <> 'PASS'
            OR (
                granted_state IS NOT NULL
                AND granted_state IN ('NUMERICAL_PASS', 'SYMBOLIC_PASS', 'FORMALLY_PROVEN')
            )
        ),
    CONSTRAINT chk_nonpass_forbids_granted_state
        CHECK (verdict = 'PASS' OR granted_state IS NULL),
    CONSTRAINT chk_pass_requires_checked_axioms
        CHECK (verdict <> 'PASS' OR cardinality(checked_axioms) > 0),
    CONSTRAINT chk_formally_proven_requires_lean4
        CHECK (
            granted_state IS DISTINCT FROM 'FORMALLY_PROVEN'
            OR verifier_engine = 'LEAN4'
        ),
    CONSTRAINT chk_symbolic_pass_requires_symbolic_engine
        CHECK (
            granted_state IS DISTINCT FROM 'SYMBOLIC_PASS'
            OR verifier_engine IN ('SYMPY', 'GAP', 'GAP_SLA', 'GAP_SLA_CHAIN', 'CHAIN_COMPLEX')
        )
);

-- ---------------------------------------------------------------------------
-- 6. Verification Job Queue (FOR UPDATE SKIP LOCKED)
-- ---------------------------------------------------------------------------

CREATE TABLE verification_jobs (
    job_id         BIGSERIAL PRIMARY KEY,
    target_hash    CHAR(64)  NOT NULL
        REFERENCES blackboard_artifacts(canonical_hash) ON DELETE RESTRICT,
    requested_gate TEXT      NOT NULL DEFAULT 'AUTO'
        CONSTRAINT chk_verification_jobs_requested_gate CHECK (requested_gate IN ('AUTO', 'LEAN4')),
    status         TEXT      NOT NULL DEFAULT 'PENDING'
        CHECK (status IN ('PENDING', 'RUNNING', 'DONE', 'FAILED')),
    priority       SMALLINT  NOT NULL DEFAULT 50,
    attempts       SMALLINT  NOT NULL DEFAULT 0,
    max_attempts   SMALLINT  NOT NULL DEFAULT 3,
    worker_id      TEXT,
    error_text     TEXT,
    available_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    locked_at      TIMESTAMPTZ,
    finished_at    TIMESTAMPTZ,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Prevent duplicate active jobs for the same (artifact, gate)
CREATE UNIQUE INDEX uq_active_verification_job
    ON verification_jobs (target_hash, requested_gate)
    WHERE status IN ('PENDING', 'RUNNING');

-- ---------------------------------------------------------------------------
-- 7. Active Counterexample Routing Queue (For Replay Buffers & Search)
-- ---------------------------------------------------------------------------

CREATE TABLE counterexample_feedback (
    feedback_id          BIGSERIAL            PRIMARY KEY,
    cert_id              BIGINT               NOT NULL UNIQUE
        REFERENCES verification_certificates(cert_id) ON DELETE RESTRICT,
    target_hash          CHAR(64)             NOT NULL
        REFERENCES blackboard_artifacts(canonical_hash) ON DELETE RESTRICT,
    target_producer      producer_module_enum NOT NULL,
    violation_code       TEXT                 NOT NULL,
    witness              JSONB                NOT NULL,
    consumed_by_training BOOLEAN              NOT NULL DEFAULT FALSE,
    consumed_at          TIMESTAMPTZ,
    created_at           TIMESTAMPTZ          NOT NULL DEFAULT now()
);

CREATE OR REPLACE FUNCTION trg_guard_counterexample_feedback_immutability()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'counterexample_feedback is strictly append-only (DELETE forbidden).';
    END IF;
    IF NEW.feedback_id IS DISTINCT FROM OLD.feedback_id
       OR NEW.cert_id IS DISTINCT FROM OLD.cert_id
       OR NEW.target_hash IS DISTINCT FROM OLD.target_hash
       OR NEW.target_producer IS DISTINCT FROM OLD.target_producer
       OR NEW.violation_code IS DISTINCT FROM OLD.violation_code
       OR NEW.witness IS DISTINCT FROM OLD.witness
       OR NEW.created_at IS DISTINCT FROM OLD.created_at THEN
        RAISE EXCEPTION 'counterexample_feedback witness fields are strictly immutable (only consumed_by_training/consumed_at may update).';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER t_guard_counterexample_feedback_immutability
    BEFORE UPDATE OR DELETE ON counterexample_feedback
    FOR EACH ROW EXECUTE FUNCTION trg_guard_counterexample_feedback_immutability();

-- ---------------------------------------------------------------------------
-- 8. High-Selectivity JSONB, Graph & Queue Indexes
-- ---------------------------------------------------------------------------

CREATE INDEX idx_artifacts_kind_state
    ON blackboard_artifacts (artifact_kind, epistemic_state, created_at DESC);

CREATE INDEX idx_artifacts_updated_at
    ON blackboard_artifacts (updated_at DESC);

CREATE INDEX idx_artifacts_symbolic_pass_updated
    ON blackboard_artifacts (updated_at ASC)
    WHERE epistemic_state = 'SYMBOLIC_PASS';

CREATE INDEX idx_artifacts_yukawa_bridge
    ON blackboard_artifacts (epistemic_state, updated_at DESC)
    WHERE artifact_kind = 'BRIDGE_MORPHISM'
      AND (payload->'symbol_dictionary' ? 'Yukawa_Chi2_Total');

CREATE INDEX idx_artifacts_payload_gin
    ON blackboard_artifacts USING GIN (payload jsonb_path_ops);

CREATE INDEX idx_artifacts_algebraic_cartan
    ON blackboard_artifacts ((payload->>'cartan_type'), (payload->>'subgroup_cartan'))
    WHERE artifact_kind = 'ALGEBRAIC_SPEC';

CREATE INDEX idx_artifacts_discrete_wl_hash
    ON blackboard_artifacts ((payload->>'canonical_graph_hash'))
    WHERE artifact_kind = 'DISCRETE_COMPLEX';

CREATE INDEX idx_artifacts_bridge_endpoints
    ON blackboard_artifacts ((payload->>'source_hash'), (payload->>'target_hash'))
    WHERE artifact_kind = 'BRIDGE_MORPHISM';

CREATE INDEX idx_provenance_parent
    ON artifact_provenance (parent_hash);

CREATE INDEX idx_expr_ast_hash_lookup
    ON expr_ast_index (expr_hash, role);

CREATE INDEX idx_certs_target_time
    ON verification_certificates (target_hash, created_at DESC);

CREATE INDEX idx_certs_formal_created
    ON verification_certificates ((granted_state = 'FORMALLY_PROVEN') DESC NULLS LAST, created_at DESC);

CREATE INDEX idx_jobs_claimable
    ON verification_jobs (priority DESC, available_at ASC)
    WHERE status = 'PENDING';

CREATE INDEX idx_jobs_running_locked
    ON verification_jobs (locked_at ASC)
    WHERE status = 'RUNNING';

CREATE INDEX idx_feedback_unconsumed
    ON counterexample_feedback (target_producer, feedback_id ASC)
    WHERE NOT consumed_by_training;

-- ---------------------------------------------------------------------------
-- 9. Epistemic State Machine & Immutability Triggers
-- ---------------------------------------------------------------------------

CREATE OR REPLACE FUNCTION epistemic_state_rank(s epistemic_state_enum)
RETURNS SMALLINT LANGUAGE SQL IMMUTABLE AS $$
    SELECT CASE s
        WHEN 'REFUTED'         THEN -1
        WHEN 'CONJECTURED'     THEN  0
        WHEN 'NUMERICAL_PASS'  THEN  1
        WHEN 'SYMBOLIC_PASS'   THEN  2
        WHEN 'FORMALLY_PROVEN' THEN  3
    END;
$$;

-- Guard inserts/updates/deletes on blackboard_artifacts: immutable payloads & metadata, gate-only state upgrades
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

    -- UPDATE path: freeze all content-addressed and envelope metadata fields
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

    -- Require internal gate GUC + nested trigger on ALL updates (blocks direct no-op updated_at bumps)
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

CREATE TRIGGER t_guard_artifact_immutability
    BEFORE INSERT OR UPDATE OR DELETE ON blackboard_artifacts
    FOR EACH ROW EXECUTE FUNCTION trg_guard_artifact_immutability();

-- Auto-enqueue verification job + notify worker whenever a CONJECTURED artifact arrives
CREATE OR REPLACE FUNCTION trg_enqueue_verification_job()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.epistemic_state = 'CONJECTURED' THEN
        INSERT INTO verification_jobs (target_hash, requested_gate, priority)
        VALUES (
            NEW.canonical_hash,
            'AUTO',
            CASE NEW.artifact_kind
                WHEN 'BRIDGE_MORPHISM'     THEN 80
                WHEN 'DYNAMICAL_INVARIANT' THEN 70
                WHEN 'SYMMETRY_CHAIN'      THEN 65
                WHEN 'ALGEBRAIC_SPEC'      THEN 60
                ELSE 50
            END
        )
        ON CONFLICT DO NOTHING;

        PERFORM pg_notify('blackboard_jobs', NEW.canonical_hash);
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER t_enqueue_verification_job
    AFTER INSERT ON blackboard_artifacts
    FOR EACH ROW EXECUTE FUNCTION trg_enqueue_verification_job();

-- Enforce append-only audit log on verification_certificates
CREATE OR REPLACE FUNCTION trg_forbid_cert_mutation()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'verification_certificates is strictly append-only (UPDATE/DELETE forbidden).';
END;
$$;

CREATE TRIGGER t_forbid_cert_mutation
    BEFORE UPDATE OR DELETE ON verification_certificates
    FOR EACH ROW EXECUTE FUNCTION trg_forbid_cert_mutation();

-- Certificate insert drives epistemic_state upgrade & routes counterexample witnesses.
-- Note: This schema is designed for installation in the PostgreSQL `public` schema
-- (SECURITY DEFINER pins search_path = public, pg_temp to prevent search_path hijacking).
CREATE OR REPLACE FUNCTION trg_apply_verification_certificate()
RETURNS TRIGGER
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
    v_cur_state epistemic_state_enum;
    v_producer  producer_module_enum;
    v_violation TEXT;
BEGIN
    SELECT epistemic_state, producer_module
      INTO v_cur_state, v_producer
      FROM blackboard_artifacts
     WHERE canonical_hash = NEW.target_hash
       FOR UPDATE;

    IF NEW.verdict = 'FAIL' AND v_cur_state = 'FORMALLY_PROVEN' THEN
        RAISE EXCEPTION 'Contradictory FAIL certificate rejected for already FORMALLY_PROVEN artifact %.', NEW.target_hash
            USING ERRCODE = 'P0002';
    END IF;

    IF NEW.verdict = 'PASS' AND v_cur_state = 'REFUTED' THEN
        RAISE EXCEPTION 'Contradictory PASS certificate rejected for already REFUTED artifact %.', NEW.target_hash
            USING ERRCODE = 'P0002';
    END IF;

    IF NEW.verdict = 'PASS' THEN
        IF v_cur_state NOT IN ('FORMALLY_PROVEN', 'REFUTED')
           AND epistemic_state_rank(NEW.granted_state) > epistemic_state_rank(v_cur_state) THEN
            BEGIN
                PERFORM set_config('blackboard.internal_gate', 'on', true);
                UPDATE blackboard_artifacts
                   SET epistemic_state = NEW.granted_state
                 WHERE canonical_hash = NEW.target_hash;
                PERFORM set_config('blackboard.internal_gate', 'off', true);
            EXCEPTION WHEN OTHERS THEN
                PERFORM set_config('blackboard.internal_gate', 'off', true);
                RAISE;
            END;

            PERFORM pg_notify(
                'blackboard_verified',
                json_build_object(
                    'target_hash', NEW.target_hash,
                    'verdict', 'PASS',
                    'state', NEW.granted_state,
                    'engine', NEW.verifier_engine
                )::TEXT
            );
        END IF;

    ELSIF NEW.verdict = 'FAIL' THEN
        IF v_cur_state <> 'REFUTED' THEN
            BEGIN
                PERFORM set_config('blackboard.internal_gate', 'on', true);
                UPDATE blackboard_artifacts
                   SET epistemic_state = 'REFUTED'
                 WHERE canonical_hash = NEW.target_hash;
                PERFORM set_config('blackboard.internal_gate', 'off', true);
            EXCEPTION WHEN OTHERS THEN
                PERFORM set_config('blackboard.internal_gate', 'off', true);
                RAISE;
            END;

            v_violation := COALESCE(
                NEW.counterexample_witness->>'violation',
                NEW.counterexample_witness->'failures'->0->>'violation',
                'VERIFICATION_FAILED'
            );

            INSERT INTO counterexample_feedback (
                cert_id, target_hash, target_producer, violation_code, witness
            ) VALUES (
                NEW.cert_id, NEW.target_hash, v_producer, v_violation, NEW.counterexample_witness
            );

            PERFORM pg_notify(
                'blackboard_counterexamples',
                json_build_object(
                    'target_hash', NEW.target_hash,
                    'producer', v_producer,
                    'violation', v_violation
                )::TEXT
            );
        END IF;
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER t_apply_verification_certificate
    AFTER INSERT ON verification_certificates
    FOR EACH ROW EXECUTE FUNCTION trg_apply_verification_certificate();

-- Convenient view: verified cross-module invariant collisions (same ExprAST hash, >= 2 artifacts)
CREATE VIEW v_cross_module_invariant_matches AS
SELECT
    e.expr_hash,
    COUNT(DISTINCT e.artifact_hash)                   AS artifact_count,
    ARRAY_AGG(DISTINCT a.artifact_kind::TEXT ORDER BY a.artifact_kind::TEXT)     AS artifact_kinds,
    ARRAY_AGG(DISTINCT a.producer_module::TEXT ORDER BY a.producer_module::TEXT) AS producers,
    ARRAY_AGG(DISTINCT e.artifact_hash ORDER BY e.artifact_hash)                 AS artifact_hashes,
    (ARRAY_AGG(e.canonical_ast ORDER BY e.artifact_hash, e.role, e.label))[1] AS canonical_ast
FROM expr_ast_index e
JOIN blackboard_artifacts a ON a.canonical_hash = e.artifact_hash
WHERE a.epistemic_state IN ('NUMERICAL_PASS', 'SYMBOLIC_PASS', 'FORMALLY_PROVEN')
  AND a.invariance_class <> 'GAUGE_FIXED_REP'
GROUP BY e.expr_hash
HAVING COUNT(DISTINCT a.producer_module) >= 2;

COMMIT;

