-- Earlier checks cast unquoted JSON values to NUMERIC. That admitted
-- numeric strings, fractional denominators and even the string "NaN".
-- JSONB text retains quotes and decimal scales, matching the worker's int
-- checks on the stored payload. Signed nonzero denominators are valid.
BEGIN;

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

DO $$
BEGIN
    ALTER TABLE blackboard_artifacts
        VALIDATE CONSTRAINT chk_algebraic_anomaly_free_on_pass;
EXCEPTION WHEN check_violation THEN
    RAISE WARNING 'Historical algebraic promotions violate chk_algebraic_anomaly_free_on_pass. New promotions are enforced. Audit blackboard_artifacts before validating the constraint.';
END;
$$;

COMMIT;
