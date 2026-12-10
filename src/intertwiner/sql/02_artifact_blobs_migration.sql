-- =============================================================================
-- Off-Blackboard Content-Addressed Blob Registry (Extends blackboard_schema.sql)
-- =============================================================================

BEGIN;

CREATE TYPE blob_kind_enum AS ENUM (
    'GUT_YUKAWA_BOUNDARY',
    'COUPLED_RG_RESULT',
    'JET_TRAJECTORY_ENSEMBLE',
    'NEURAL_CHECKPOINT'
);

CREATE TABLE artifact_blobs (
    blob_hash      CHAR(64)       PRIMARY KEY CHECK (blob_hash ~ '^[0-9a-f]{64}$'),
    blob_kind      blob_kind_enum NOT NULL,
    storage_format TEXT           NOT NULL CHECK (storage_format IN ('npz', 'parquet', 'pt')),
    rel_path       TEXT           NOT NULL UNIQUE
        CHECK (
            length(rel_path) > 0
            AND rel_path !~ '(^/|(^|/)\.\.(/|$)|\\|[[:cntrl:]])'
            AND rel_path ~ ('(^|/)' || blob_hash || '\.' || storage_format || '$')
        ),
    byte_size      BIGINT         NOT NULL CHECK (byte_size >= 0),
    metadata       JSONB          NOT NULL DEFAULT '{}'::JSONB,
    created_at     TIMESTAMPTZ    NOT NULL DEFAULT now(),

    CONSTRAINT chk_blob_kind_storage_format
        CHECK (
            (blob_kind IN ('GUT_YUKAWA_BOUNDARY', 'COUPLED_RG_RESULT') AND storage_format = 'npz')
            OR (blob_kind = 'JET_TRAJECTORY_ENSEMBLE' AND storage_format IN ('npz', 'parquet'))
            OR (blob_kind = 'NEURAL_CHECKPOINT' AND storage_format = 'pt')
        )
);

-- Enforce append-only immutability of content-addressed blob registry records
CREATE OR REPLACE FUNCTION trg_forbid_blob_update()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'artifact_blobs records are strictly append-only (UPDATE/DELETE forbidden).';
END;
$$;

CREATE TRIGGER t_forbid_blob_update
    BEFORE UPDATE OR DELETE ON artifact_blobs
    FOR EACH ROW EXECUTE FUNCTION trg_forbid_blob_update();

-- Many-to-many link table so one immutable blob (e.g. a JetSpaceSample ensemble)
-- can be referenced by both DISCRETE_COMPLEX and DYNAMICAL_INVARIANT artifacts.
CREATE TABLE artifact_blob_links (
    artifact_hash  CHAR(64)    NOT NULL
        REFERENCES blackboard_artifacts(canonical_hash) ON DELETE RESTRICT,
    blob_hash      CHAR(64)    NOT NULL
        REFERENCES artifact_blobs(blob_hash) ON DELETE RESTRICT,
    link_role      TEXT        NOT NULL, -- e.g. 'gut_boundary', 'rg_states', 'sindy_jets'
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (artifact_hash, blob_hash, link_role)
);

CREATE OR REPLACE FUNCTION trg_forbid_blob_link_update()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'artifact_blob_links records are strictly append-only (UPDATE/DELETE forbidden).';
END;
$$;

CREATE TRIGGER t_forbid_blob_link_update
    BEFORE UPDATE OR DELETE ON artifact_blob_links
    FOR EACH ROW EXECUTE FUNCTION trg_forbid_blob_link_update();

CREATE INDEX idx_blob_links_blob ON artifact_blob_links (blob_hash);
CREATE INDEX idx_blobs_kind_created ON artifact_blobs (blob_kind, created_at DESC);
CREATE INDEX idx_blobs_metadata_gin ON artifact_blobs USING GIN (metadata jsonb_path_ops);

COMMIT;

