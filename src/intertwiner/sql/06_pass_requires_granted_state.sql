-- PostgreSQL accepts UNKNOWN in a CHECK. Require a grant explicitly on PASS.
BEGIN;

ALTER TABLE verification_certificates
    DROP CONSTRAINT IF EXISTS chk_pass_requires_granted_state,
    ADD CONSTRAINT chk_pass_requires_granted_state
        CHECK (
            verdict <> 'PASS'
            OR (
                granted_state IS NOT NULL
                AND granted_state IN ('NUMERICAL_PASS', 'SYMBOLIC_PASS', 'FORMALLY_PROVEN')
            )
        ) NOT VALID;

-- Enforce the new rule immediately, including on databases with malformed
-- append-only history. Only validation of historical rows may be deferred.
DO $$
BEGIN
    ALTER TABLE verification_certificates
        VALIDATE CONSTRAINT chk_pass_requires_granted_state;
EXCEPTION WHEN check_violation THEN
    RAISE WARNING 'Historical PASS certificates violate chk_pass_requires_granted_state. New grants are enforced. Audit verification_certificates before validating the constraint.';
END;
$$;

COMMIT;
