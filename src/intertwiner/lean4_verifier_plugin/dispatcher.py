from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from intertwiner.blackboard_worker import (
    ArtifactKind,
    GateEvaluationResult,
    VerificationGateDispatcher,
)

from .plugin import Lean4VerifierPlugin

psycopg: Any = None
try:
    import psycopg as _psycopg

    psycopg = _psycopg
except ImportError:
    pass

logger = logging.getLogger(__name__)

# =============================================================================
# 5. Drop-In VerificationGateDispatcher Extension & PostgreSQL Enqueue Helper
# =============================================================================

class Lean4EnabledGateDispatcher(VerificationGateDispatcher):
    """
    Drop-in replacement for VerificationGateDispatcher in blackboard_worker.py.
    Supports two-stage epistemic promotion:
      - Stage 1 (requested_gate='AUTO'): fast SymPy/GAP/PyTorch -> SYMBOLIC_PASS
      - Stage 2 (requested_gate='LEAN4'): Lean 4 kernel -> FORMALLY_PROVEN
    """

    def __init__(
        self,
        *,
        lean_plugin: Lean4VerifierPlugin | None = None,
        auto_promote_to_lean4: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.lean_plugin = lean_plugin or Lean4VerifierPlugin()
        self.auto_promote_to_lean4 = auto_promote_to_lean4

    def evaluate(
        self,
        *,
        canonical_hash: str,
        artifact_kind: ArtifactKind,
        payload: dict[str, Any],
        parents: Sequence[dict[str, Any]] = (),
        precision_floor: float | None = None,
        requested_gate: str = "AUTO",
        current_epistemic_state: str = "CONJECTURED",
        inline_lean4: bool | None = None,
    ) -> GateEvaluationResult:
        if requested_gate == "LEAN4":
            return self.lean_plugin.verify_artifact(
                canonical_hash=canonical_hash,
                artifact_kind=artifact_kind,
                payload=payload,
                current_epistemic_state=current_epistemic_state,
                require_symbolic_pass=True,
            )

        # Stage 1: run standard fast symbolic/numerical gate
        sym_res = super().evaluate(
            canonical_hash=canonical_hash,
            artifact_kind=artifact_kind,
            payload=payload,
            parents=parents,
            precision_floor=precision_floor,
        )

        # Optional inline upgrade to FORMALLY_PROVEN when Lean 4 is available
        use_inline = self.auto_promote_to_lean4 if inline_lean4 is None else inline_lean4
        inline_eligible = (
            sym_res.verdict == "PASS" and sym_res.granted_state == "SYMBOLIC_PASS"
        )
        if (
            use_inline
            and inline_eligible
            and self.lean_plugin.is_available()
        ):
            lean_res = self.lean_plugin.verify_artifact(
                canonical_hash=canonical_hash,
                artifact_kind=artifact_kind,
                payload=payload,
                current_epistemic_state=sym_res.granted_state or "SYMBOLIC_PASS",
                require_symbolic_pass=True,
            )
            if lean_res.verdict == "PASS":
                return replace(
                    lean_res,
                    derived_exprs=sym_res.derived_exprs,
                    elapsed_ms=sym_res.elapsed_ms + lean_res.elapsed_ms,
                )
            if lean_res.verdict == "FAIL":
                return lean_res
            logger.warning(
                "Lean 4 inline promotion for %s (%s) returned %s (keeping Stage-1 %s): %s",
                artifact_kind,
                canonical_hash[:12],
                lean_res.verdict,
                sym_res.granted_state,
                lean_res.counterexample_witness,
            )
            return sym_res

        return sym_res

async def enqueue_lean4_promotions(dsn: str, *, limit: int = 25) -> int:
    """
    Queue requested_gate='LEAN4' jobs in PostgreSQL for all SYMBOLIC_PASS
    artifacts that have not yet been formally verified by Lean 4.
    """
    if psycopg is None:
        raise ImportError("Install psycopg v3 (`pip install 'psycopg[binary]'`) to enqueue PostgreSQL jobs.")

    async with await psycopg.AsyncConnection.connect(dsn) as conn:
        async with conn.transaction():
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO verification_jobs (target_hash, requested_gate, priority)
                    SELECT a.canonical_hash, 'LEAN4', 90
                      FROM blackboard_artifacts a
                     WHERE (
                           (
                               a.epistemic_state = 'SYMBOLIC_PASS'
                               AND a.artifact_kind IN ('DISCRETE_COMPLEX', 'DYNAMICAL_INVARIANT')
                           )
                           OR (
                               a.epistemic_state = 'SYMBOLIC_PASS'
                               AND a.artifact_kind = 'ALGEBRAIC_SPEC'
                               AND jsonb_typeof(a.payload->'chiral_anomaly_terms') = 'array'
                               AND jsonb_array_length(a.payload->'chiral_anomaly_terms') > 0
                           )
                           OR (
                               a.epistemic_state = 'SYMBOLIC_PASS'
                               AND a.artifact_kind = 'BRIDGE_MORPHISM'
                               AND jsonb_typeof(a.payload->'validity_constraints') = 'array'
                               AND jsonb_array_length(a.payload->'validity_constraints') > 0
                               AND jsonb_typeof(a.payload->'commuting_checks') = 'array'
                               AND jsonb_array_length(a.payload->'commuting_checks') > 0
                               AND NOT EXISTS (
                                   SELECT 1
                                     FROM jsonb_array_elements(a.payload->'commuting_checks') cc
                                    WHERE jsonb_typeof(cc->'formal_equation') <> 'object'
                                       OR cc->'formal_equation'->>'op' <> 'eq'
                               )
                           )
                     )
                       AND NOT EXISTS (
                           SELECT 1
                             FROM verification_certificates c
                            WHERE c.target_hash = a.canonical_hash
                              AND c.verifier_engine = 'LEAN4'
                              AND c.verdict IN ('PASS', 'FAIL')
                       )
                     ORDER BY a.updated_at ASC
                     LIMIT %s
                    ON CONFLICT DO NOTHING
                    """,
                    (limit,),
                )
                inserted = cur.rowcount or 0
                if inserted > 0:
                    await cur.execute("SELECT pg_notify('blackboard_jobs', 'LEAN4_BATCH');")
                return inserted
