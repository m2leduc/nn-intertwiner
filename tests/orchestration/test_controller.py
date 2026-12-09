from __future__ import annotations

import asyncio
from pathlib import Path

from intertwiner.blackboard_controller import (
    BlackboardArtifactRow,
    InMemoryBlackboardStore,
    OuterSearchController,
    RepairTicket,
    SearchMemory,
)


def test_proposal_engine_repair_tickets_adjust_hyperparams() -> None:
    store = InMemoryBlackboardStore()
    ctrl = OuterSearchController(store, seed=17)
    proposer = ctrl.proposer
    mem = SearchMemory()

    # 1. Anomaly repair selects an anomaly-free coset/chain spec
    ticket_anom = RepairTicket(
        source_feedback_id=1,
        failed_hash="a" * 64,
        violation_code="ANOMALY_CANCELLATION_FAILED",
        target_arm="coset_chain",
        patch_hint={"cartan_type": "E6"},
    )
    kind, payload, prod, _tag = proposer.build_coset_or_chain_proposal(mem, repair=ticket_anom)
    assert kind == "ALGEBRAIC_SPEC"
    assert prod == "clifford_gatr"
    assert payload["anomaly_cubic_gauge"] == {"p": 0, "q": 1}

    # 2. RG + SINDy repair tickets mutate search hyperparameters deterministically
    a1_parent = BlackboardArtifactRow(
        canonical_hash="b" * 64,
        artifact_kind="ALGEBRAIC_SPEC",
        producer_module="CLIFFORD_GATR",
        epistemic_state="SYMBOLIC_PASS",
        ood_regime_tag="id",
        payload={"cartan_type": "A1"},
    )

    dt_before = mem.rg_flow_dt
    deg_before = mem.sindy_poly_degree
    proposer.build_rg_and_sindy_experiment(
        mem,
        [a1_parent],
        repair=RepairTicket(
            source_feedback_id=2,
            failed_hash="c" * 64,
            violation_code="INVARIANT_DRIFT_EXCEEDED",
            target_arm="rg_sindy",
            patch_hint={},
        ),
    )
    assert mem.rg_flow_dt < dt_before
    assert mem.sindy_poly_degree == min(3, deg_before + 1)

    thresh_before = mem.sindy_threshold
    proposer.build_rg_and_sindy_experiment(
        mem,
        [a1_parent],
        repair=RepairTicket(
            source_feedback_id=3,
            failed_hash="c" * 64,
            violation_code="JACOBI_IDENTITY_FAILED",
            target_arm="rg_sindy",
            patch_hint={},
        ),
    )
    assert mem.sindy_threshold > thresh_before

    thresh_mid = mem.sindy_threshold
    proposer.build_rg_and_sindy_experiment(
        mem,
        [a1_parent],
        repair=RepairTicket(
            source_feedback_id=4,
            failed_hash="c" * 64,
            violation_code="NON_COMPACT_REAL_FORM",
            target_arm="rg_sindy",
            patch_hint={},
        ),
    )
    assert mem.sindy_threshold < thresh_mid


def test_outer_search_controller_rotates_all_three_arms() -> None:
    store = InMemoryBlackboardStore()
    ctrl = OuterSearchController(store, seed=17)
    chosen_arms = [asyncio.run(ctrl.run_one_round(round_index=i)).selected_arm for i in range(3)]
    assert set(chosen_arms) == {"coset_chain", "higgs_vev", "rg_sindy"}


def test_controller_catalog_claim_and_cursor_persistence(tmp_path: Path) -> None:
    from intertwiner.blackboard_controller import CounterexampleRow

    store = InMemoryBlackboardStore()
    ctrl = OuterSearchController(store, seed=7)
    assert all(e["kind"] != "ALGEBRAIC_SPEC_STANDALONE" for e in ctrl.proposer._coset_catalog)
    tkt = ctrl._compile_repair_ticket(
        CounterexampleRow(
            feedback_id=1,
            target_hash="a" * 64,
            target_producer="clifford_gatr",
            violation_code="STAGE_ANOMALY_CANCELLATION_FAILED",
            witness={},
        ),
        BlackboardArtifactRow(
            canonical_hash="a" * 64,
            artifact_kind="SYMMETRY_CHAIN",
            producer_module="clifford_gatr",
            epistemic_state="REFUTED",
            ood_regime_tag="t",
            payload={"uv_cartan_type": "E6"},
        ),
    )
    assert tkt is not None and tkt.patch_hint["cartan_type"] == "E6"

    async def _chk_store() -> None:
        store.feedback_rows.append(
            (
                CounterexampleRow(
                    feedback_id=10,
                    target_hash="b" * 64,
                    target_producer="jet_sindy",
                    violation_code="X",
                    witness={},
                ),
                True,
            )
        )
        assert len(await store.claim_counterexamples(mark_consumed=False, after_id=0)) == 1
        assert len(await store.claim_counterexamples(mark_consumed=True, after_id=0)) == 0

    asyncio.run(_chk_store())

    ctrl_dir = tmp_path / "ctrl_ckpt"
    mem_store = InMemoryBlackboardStore()
    mem_store.feedback_rows.append(
        (CounterexampleRow(7, "a" * 64, "jet_sindy", "INVARIANT_DRIFT_EXCEEDED", {}), False)
    )
    ctrl1 = OuterSearchController(mem_store, ckpt_root_dir=ctrl_dir, seed=1)
    asyncio.run(ctrl1.ingest_blackboard_signals())
    assert ctrl1.memory.last_seen_feedback_id == 7
    ctrl2 = OuterSearchController(mem_store, ckpt_root_dir=ctrl_dir, seed=1)
    assert ctrl2.memory.last_seen_feedback_id == 7
    _, new_fb, _ = asyncio.run(ctrl2.ingest_blackboard_signals())
    assert new_fb == 0
