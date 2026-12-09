from __future__ import annotations

import asyncio
import os
import uuid

import pytest


@pytest.mark.postgres
def test_live_postgres_claim_feedback_for_training() -> None:
    import psycopg

    from intertwiner.blackboard_worker import BlackboardGateway
    from intertwiner.clifford_bridge_proposer import BridgeMorphism, CommutingCheck
    from intertwiner.training_generators_base import claim_feedback_from_postgres
    from intertwiner.unified_blackboard_worker import UnifiedAsyncBlackboardWorker, UnifiedGateDispatcher

    dsn = os.environ["BLACKBOARD_TEST_DSN"]

    async def _run_pg_replay() -> None:
        gw = BlackboardGateway(dsn)
        # Artifacts are content-addressed (INSERT ... ON CONFLICT DO NOTHING), so a fixed payload is a
        # no-op on any re-run against a persistent DB: its feedback row was already consumed. A unique
        # target_hash makes every run produce a fresh artifact and a fresh feedback row.
        bad_bridge = BridgeMorphism(
            source_hash="uv_spin10_cl10_0",
            target_hash=f"pg_train_replay_nonpert_{uuid.uuid4().hex}",
            morphism_kind="IR_SYMMETRY_ENHANCEMENT",
            symbol_dictionary={},
            commuting_checks=[
                CommutingCheck(
                    source_op="yukawa_perturbativity_gate",
                    target_op="max|Y_ij| <= 3.5449",
                    discrepancy_norm=4.2,
                    exact_symbolic_match=False,
                )
            ],
        )
        h_bad = await gw.submit_artifact(
            artifact_kind="BRIDGE_MORPHISM",
            payload_obj=bad_bridge,
            producer_module="bridge_opt",
            model_version="pytest_replay_seed",
            precision_mode="fp64",
            ood_regime_tag="pytest_nonpert_replay",
            invariance_class="STRICT_INVARIANT",
        )

        # Process the verification job so counterexample_feedback receives NON_PERTURBATIVE_YUKAWA
        worker = UnifiedAsyncBlackboardWorker(dsn, dispatcher=UnifiedGateDispatcher(), auto_enqueue_lean4=False)
        async with await psycopg.AsyncConnection.connect(dsn) as conn:
            while await worker.process_one_job(conn):
                pass

        claimed = await claim_feedback_from_postgres(dsn, producers=("bridge_opt",), limit=32)
        matching = [r for r in claimed if r.target_hash == h_bad]
        assert matching and matching[0].violation_code == "NON_PERTURBATIVE_YUKAWA"

        # Confirm atomic claim prevents double consumption on immediate second call
        claimed_again = await claim_feedback_from_postgres(dsn, producers=("bridge_opt",), limit=32)
        assert all(r.target_hash != h_bad for r in claimed_again)

    asyncio.run(_run_pg_replay())

