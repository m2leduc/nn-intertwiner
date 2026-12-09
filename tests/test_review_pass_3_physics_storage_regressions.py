from __future__ import annotations

import os
import uuid

import pytest

# =============================================================================
# 7. Optional Live PostgreSQL Schema & Pagination Regressions (--run-live)
# =============================================================================


@pytest.mark.postgres
def test_pass3_live_postgres_nan_rejection_and_init_db_idempotence() -> None:
    import psycopg

    from intertwiner.cli import _cmd_init_db

    dsn = os.environ["BLACKBOARD_TEST_DSN"]
    _cmd_init_db(dsn)
    _cmd_init_db(dsn)

    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            with pytest.raises(psycopg.errors.CheckViolation):
                cur.execute(
                    """
                    INSERT INTO blackboard_artifacts (
                        artifact_id, canonical_hash, artifact_kind, producer_module,
                        model_version, precision_mode, ood_regime_tag, invariance_class,
                        epistemic_state, residual_l2, payload
                    ) VALUES (
                        %s, %s, 'ALGEBRAIC_SPEC', 'clifford_gatr',
                        'nan_test', 'fp64', 'nan_test', 'STRICT_INVARIANT',
                        'CONJECTURED', 'NaN'::DOUBLE PRECISION, '{}'::JSONB
                    )
                    """,
                    (str(uuid.uuid4()), uuid.uuid4().hex + uuid.uuid4().hex),
                )
            conn.rollback()
