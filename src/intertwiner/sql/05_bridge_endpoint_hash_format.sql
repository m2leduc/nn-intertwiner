-- =============================================================================
-- Migration 05: BridgeMorphism endpoint hash-format hardening (fail closed)
-- Safe idempotent upgrade for databases that already applied 01 + 02 + 03 + 04.
--
-- Previously `payload ? 'source_hash'` was true for JSON null values, so a
-- BRIDGE_MORPHISM with a null endpoint passed the constraint while the worker
-- silently skipped loading its parents (including the REFUTED-endpoint check).
-- Now: endpoints must be non-null strings, and any 64-char (hash-shaped) value
-- must match ^[0-9a-f]{64}$.
-- =============================================================================

BEGIN;

ALTER TABLE blackboard_artifacts
    DROP CONSTRAINT IF EXISTS chk_bridge_requires_commuting_checks;

ALTER TABLE blackboard_artifacts
    ADD CONSTRAINT chk_bridge_requires_commuting_checks
        CHECK (
            artifact_kind <> 'BRIDGE_MORPHISM'
            OR (
                jsonb_typeof(payload->'commuting_checks') = 'array'
                AND jsonb_array_length(payload->'commuting_checks') > 0
                AND jsonb_typeof(payload->'source_hash') = 'string'
                AND jsonb_typeof(payload->'target_hash') = 'string'
                AND (
                    char_length(payload->>'source_hash') <> 64
                    OR payload->>'source_hash' ~ '^[0-9a-f]{64}$'
                )
                AND (
                    char_length(payload->>'target_hash') <> 64
                    OR payload->>'target_hash' ~ '^[0-9a-f]{64}$'
                )
            )
        );

COMMIT;
