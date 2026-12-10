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


def test_proposal_engine_anomaly_repair_ticket() -> None:
    ctrl = OuterSearchController(InMemoryBlackboardStore(), seed=17)
    ticket_anom = RepairTicket(
        source_feedback_id=1,
        failed_hash="a" * 64,
        violation_code="ANOMALY_CANCELLATION_FAILED",
        target_arm="coset_chain",
        patch_hint={"cartan_type": "E6"},
    )
    kind, payload, prod, _ = ctrl.proposer.build_coset_or_chain_proposal(SearchMemory(), repair=ticket_anom)
    assert kind == "ALGEBRAIC_SPEC"
    assert prod == "clifford_gatr"
    assert payload["anomaly_cubic_gauge"] == {"p": 0, "q": 1}


def test_proposal_engine_rg_sindy_repair_tickets_adjust_hyperparams() -> None:
    ctrl = OuterSearchController(InMemoryBlackboardStore(), seed=17)
    proposer = ctrl.proposer
    mem = SearchMemory()
    a1_parent = BlackboardArtifactRow(
        canonical_hash="b" * 64, artifact_kind="ALGEBRAIC_SPEC", producer_module="CLIFFORD_GATR",
        epistemic_state="SYMBOLIC_PASS", ood_regime_tag="id", payload={"cartan_type": "A1"},
    )

    dt_before, deg_before = mem.rg_flow_dt, mem.sindy_poly_degree
    proposer.build_rg_and_sindy_experiment(
        mem, [a1_parent],
        repair=RepairTicket(source_feedback_id=2, failed_hash="c" * 64, violation_code="INVARIANT_DRIFT_EXCEEDED", target_arm="rg_sindy", patch_hint={}),
    )
    assert mem.rg_flow_dt < dt_before
    assert mem.sindy_poly_degree == min(3, deg_before + 1)

    thresh_before = mem.sindy_threshold
    proposer.build_rg_and_sindy_experiment(
        mem, [a1_parent],
        repair=RepairTicket(source_feedback_id=3, failed_hash="c" * 64, violation_code="JACOBI_IDENTITY_FAILED", target_arm="rg_sindy", patch_hint={}),
    )
    assert mem.sindy_threshold > thresh_before

    thresh_mid = mem.sindy_threshold
    proposer.build_rg_and_sindy_experiment(
        mem, [a1_parent],
        repair=RepairTicket(source_feedback_id=4, failed_hash="c" * 64, violation_code="NON_COMPACT_REAL_FORM", target_arm="rg_sindy", patch_hint={}),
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


def test_pass2_pass3_inmemory_gauge_fixed_coset_cap_and_yukawa_niche_window() -> None:
    import numpy as np

    from intertwiner.blackboard_ast import Rat, Sym
    from intertwiner.rg_gauge_yukawa import CoupledRGState
    from intertwiner.rg_gauge_yukawa_blackboard import compute_rank1_closure_defects
    from intertwiner.spin10_yukawa_blackboard import YukawaOuterSearchController

    # 1. InMemoryBlackboardStore skips expr_index when invariance_class == 'GAUGE_FIXED_REP'
    mem_store = InMemoryBlackboardStore()
    asyncio.run(
        mem_store.submit(
            artifact_kind="ALGEBRAIC_SPEC",
            payload={
                "cartan_type": "A1",
                "anomaly_cubic_gauge": {"p": 0, "q": 1},
                "anomaly_mixed_grav": {"p": 0, "q": 1},
                "witten_su2_parity": 0,
                "invariant_basis": [{"label": "c2", "expr": Sym("x").model_dump(mode="json")}],
            },
            producer_module="clifford_gatr",
            model_version="v1",
            precision_mode="exact",
            ood_regime_tag="id",
            invariance_class="GAUGE_FIXED_REP",
        )
    )
    assert mem_store.expr_index == {}

    # 2. Coset proposal catalog caps generation multiplicity scaling to {1, 3} (no unbounded farming)
    ctrl = OuterSearchController(InMemoryBlackboardStore(), seed=5)
    n_cat = len(ctrl.proposer._coset_catalog)
    seen_mults: set[int] = set()
    for _ in range(4 * n_cat):
        _, payload, _, _ = ctrl.proposer.build_coset_or_chain_proposal(SearchMemory())
        for m in payload["chiral_spectrum"]:
            seen_mults.add(int(m["multiplicity"]))
    assert max(seen_mults) <= 3

    # 3. YukawaOuterSearchController resolves _pending_yukawa_niches from by_hash outside 250-row window
    class _WindowOverflowStore(InMemoryBlackboardStore):
        async def fetch_artifacts(self, **_kw: object) -> list[BlackboardArtifactRow]:
            return []  # Simulate target outside the recent 250-row window

    ov_store = _WindowOverflowStore()
    h_old = "f" * 64
    ov_store.artifacts[h_old] = BlackboardArtifactRow(
        canonical_hash=h_old,
        artifact_kind="BRIDGE_MORPHISM",
        producer_module="bridge_opt",
        epistemic_state="NUMERICAL_PASS",
        ood_regime_tag="old",
        payload={"symbol_dictionary": {"x": Rat(1).model_dump(mode="json")}},
    )
    y_ctrl = YukawaOuterSearchController(ov_store, seed=9)
    y_ctrl._pending_yukawa_niches[h_old] = ("yukawa_fit", "M1_10_126", "NO", "TypeI", "delta_pred", "tier_A")
    asyncio.run(y_ctrl.ingest_blackboard_signals())
    assert h_old not in y_ctrl._pending_yukawa_niches
    assert ("yukawa_fit", "M1_10_126", "NO", "TypeI", "delta_pred", "tier_A") in y_ctrl.memory.discovered_niches

    # 4. Rank-1 closure defect is 0.0 for rank-1 Yukawa and ~2/3 for degenerate 3-gen Yukawa
    st = CoupledRGState(
        scale_log_mu=0.0,
        g1=0.4,
        g2=0.6,
        g3=1.0,
        lam=0.1,
        Y_u=np.diag([0.0, 0.0, 1.0]).astype(np.complex128),
        Y_d=np.diag([0.0, 0.0, 0.02]).astype(np.complex128),
        Y_e=np.diag([0.0, 0.0, 0.01]).astype(np.complex128),
        Y_nu=np.diag([0.5, 0.5, 0.5]).astype(np.complex128),
        M_R=np.diag([1e12, 1e13, 1e14]).astype(np.complex128),
        W_nu=np.zeros((3, 3), dtype=np.complex128),
    )
    defects = compute_rank1_closure_defects(st)
    import pytest

    assert defects["u"] == 0.0
    assert defects["nu"] == pytest.approx(2.0 / 3.0, rel=0.0, abs=1e-12)
