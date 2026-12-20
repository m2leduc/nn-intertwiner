-- The original 05 accepted missing keys and blank strings. Replace its
-- predicate even when the migration ledger already contains 05.
BEGIN;

ALTER TABLE blackboard_artifacts
    DROP CONSTRAINT IF EXISTS chk_bridge_requires_commuting_checks,
    ADD CONSTRAINT chk_bridge_requires_commuting_checks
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
        ) NOT VALID;

DO $$
BEGIN
    ALTER TABLE blackboard_artifacts
        VALIDATE CONSTRAINT chk_bridge_requires_commuting_checks;
EXCEPTION WHEN check_violation THEN
    RAISE WARNING 'Historical bridges violate chk_bridge_requires_commuting_checks. New writes are enforced. Audit blackboard_artifacts before validating the constraint.';
END;
$$;

COMMIT;
