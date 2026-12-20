from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from intertwiner.blackboard_ast import Rat
from intertwiner.blackboard_controller import (
    BlackboardArtifactRow,
    InMemoryBlackboardStore,
    OuterSearchController,
    RepairTicket,
    SearchMemory,
)


def test_higgs_proposal_distinguishes_labels_and_provenance() -> None:
    store = InMemoryBlackboardStore()
    proposer = OuterSearchController(store, seed=17).proposer
    payload, parents, _, _ = proposer.build_higgs_vev_proposal(SearchMemory(), [])
    assert parents == []
    assert payload["source_hash"] == payload["source_label"] == "uv_spin10_cl10_0"
    assert payload["target_hash"] == payload["target_label"]
    assert payload["target_hash"].startswith("higgs_broken_")

    digest = "a" * 64
    parent = BlackboardArtifactRow(
        canonical_hash=digest, artifact_kind="ALGEBRAIC_SPEC", producer_module="clifford_gatr",
        epistemic_state="SYMBOLIC_PASS", ood_regime_tag="D5", payload={"cartan_type": "D5"},
    )
    payload, parents, tag, _ = proposer.build_higgs_vev_proposal(SearchMemory(), [parent])
    assert parents == [digest]
    assert payload["source_hash"] == digest
    assert payload["target_hash"] == payload["target_label"]

    # A refutation after proposal must still be found through the endpoint
    # when the submitting client omits the explicit provenance edge.
    store.artifacts[digest] = replace(parent, epistemic_state="REFUTED")
    child = asyncio.run(store.submit(
        artifact_kind="BRIDGE_MORPHISM", producer_module="bridge_opt", payload=payload,
        model_version="spin10_yukawa_v1", precision_mode="fp64", ood_regime_tag=tag,
        invariance_class="STRICT_INVARIANT",
    ))
    assert store.artifacts[child].epistemic_state == "REFUTED"
    assert store.feedback_rows[0][0].violation_code == "REFUTED_ENDPOINT_DEPENDENCY"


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


def test_inmemory_gauge_fixed_coset_cap_and_yukawa_niche_window() -> None:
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


def test_yukawa_cold_start_policy_secondary_pool_and_multi_pair_ucb_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    import torch

    from intertwiner.clifford_bridge_proposer import BridgeMorphism, CommutingCheck
    from intertwiner.off_blackboard_store import LocalArtifactStore
    from intertwiner.spin10_yukawa_blackboard import YukawaOuterSearchController
    from intertwiner.spin10_yukawa_blackboard.models import (
        SecondaryYukawaCandidate,
        ShotYukawaRoundResult,
        YukawaAcceptanceGates,
        YukawaBridgePackage,
    )
    from intertwiner.spin10_yukawa_blackboard.proposal_policy import (
        merge_secondary_fits,
        should_force_cold_start,
        update_sector_streak,
    )
    from intertwiner.spin10_yukawa_blackboard.shooting_helpers import (
        YukawaAdaptiveHyperparams,
        evaluate_secondary_sector_fits,
    )
    from intertwiner.spin10_yukawa_observables import GUTTargetBenchmarks
    from intertwiner.spin10_yukawa_optimizer import OptimizerConfig, YukawaFitResult

    hp = YukawaAdaptiveHyperparams(cold_start_interval=4, max_sector_streak_before_cold=3)
    # 1. Cold-start policy: periodic applies to all modes, streak breaking only to M3, never on repairs
    assert not should_force_cold_start(
        mode="M3_10_126_120_scpv", cfg_round=0, sec_streak=0, cfg_hp=hp, is_repair=False
    )
    assert should_force_cold_start(
        mode="M1_10_126", cfg_round=4, sec_streak=0, cfg_hp=hp, is_repair=False
    )
    assert not should_force_cold_start(
        mode="M1_10_126", cfg_round=2, sec_streak=5, cfg_hp=hp, is_repair=False
    )
    assert should_force_cold_start(
        mode="M3_10_126_120_scpv", cfg_round=2, sec_streak=3, cfg_hp=hp, is_repair=False
    )
    assert not should_force_cold_start(
        mode="M3_10_126_120_scpv", cfg_round=4, sec_streak=4, cfg_hp=hp, is_repair=True
    )

    last_sec: dict[tuple[object, ...], tuple[int, int, int, int]] = {}
    streaks: dict[tuple[object, ...], int] = {}
    key_m3 = ("M3_10_126_120_scpv", "NO", True, 0.0)
    update_sector_streak(
        mode="M3_10_126_120_scpv",
        key=key_m3,  # type: ignore[arg-type]
        primary_sec=(1, -1, 1, 1),
        sec_streak=0,
        accepted=True,
        force_cold=False,
        last_sector_by_config=last_sec,  # type: ignore[arg-type]
        sector_streak_by_config=streaks,  # type: ignore[arg-type]
    )
    update_sector_streak(
        mode="M3_10_126_120_scpv",
        key=key_m3,  # type: ignore[arg-type]
        primary_sec=(1, -1, 1, 1),
        sec_streak=streaks[key_m3],
        accepted=True,
        force_cold=False,
        last_sector_by_config=last_sec,  # type: ignore[arg-type]
        sector_streak_by_config=streaks,  # type: ignore[arg-type]
    )
    assert streaks[key_m3] == 2
    update_sector_streak(
        mode="M3_10_126_120_scpv",
        key=key_m3,  # type: ignore[arg-type]
        primary_sec=(1, -1, 1, 1),
        sec_streak=streaks[key_m3],
        accepted=True,
        force_cold=True,
        last_sector_by_config=last_sec,  # type: ignore[arg-type]
        sector_streak_by_config=streaks,  # type: ignore[arg-type]
    )
    assert streaks[key_m3] == 0

    # 2. merge_secondary_fits must not overwrite a UV-viable fit with a degraded later fit
    def _dummy_fit(chi2: float, signs: list[float], vl: float = 1.0) -> YukawaFitResult:
        z3 = np.zeros((3, 3), dtype=np.complex128)
        return YukawaFitResult(
            config=OptimizerConfig(mode="M3_10_126_120_scpv", ordering="NO", include_type_ii=True),
            chi2_total=chi2,
            loss_total=chi2,
            n_observables=18,
            n_free_params=17,
            chi2_breakdown={},
            viability=SimpleNamespace(all_gates_passed=True),  # type: ignore[arg-type]
            Y10=z3, Y126=z3, Y120=None,
            v10=np.zeros(10, dtype=np.complex128),
            v126=np.zeros(126, dtype=np.complex128),
            v120=None,
            M_u=z3, M_d=z3, M_e=z3, M_nu_D=z3, M_R=z3, M_L=z3, M_nu_light_ev=z3,
            observables_summary={},
            state_dict={
                "y126_diag_signs": torch.tensor([signs], dtype=torch.float64),
                "vL_sign": torch.tensor([vl], dtype=torch.float64),
            },
            elapsed_sec=0.0,
            n_effective_params=17,
        )

    tgt = GUTTargetBenchmarks.nufit60("NO")
    pool: dict[tuple[int, int, int, int], tuple[int, YukawaFitResult, GUTTargetBenchmarks, float]] = {}
    good_s0 = _dummy_fit(8.5, [-1.0, 1.0, 1.0], -1.0)
    bad_s1 = _dummy_fit(46.0, [-1.0, 1.0, 1.0], -1.0)
    better_s1 = _dummy_fit(12.0, [-1.0, 1.0, 1.0], -1.0)
    merge_secondary_fits(pool, [good_s0], s_idx=0, cur_target=tgt, cur_lam_gut=0.04, max_chi2_accept=25.0)
    merge_secondary_fits(pool, [bad_s1], s_idx=1, cur_target=tgt, cur_lam_gut=0.04, max_chi2_accept=25.0)
    assert pool[(-1, 1, 1, -1)][0] == 0 and pool[(-1, 1, 1, -1)][1].chi2_total == 8.5
    merge_secondary_fits(pool, [better_s1], s_idx=1, cur_target=tgt, cur_lam_gut=0.04, max_chi2_accept=25.0)
    assert pool[(-1, 1, 1, -1)][0] == 1 and pool[(-1, 1, 1, -1)][1].chi2_total == 12.0

    # 3. evaluate_secondary_sector_fits short-circuits UV-rejected fits before calling 2-loop RG
    import intertwiner.rg_gauge_yukawa_blackboard as rg_bb_mod
    import intertwiner.spin10_yukawa_blackboard.shooting_helpers as sh_mod

    rg_calls = 0

    def _fake_pkg(_ext: object, f: YukawaFitResult, **_kw: object) -> YukawaBridgePackage:
        return YukawaBridgePackage(
            bridge=BridgeMorphism(
                source_hash="a" * 64,
                target_hash=None,
                morphism_kind="UV_TO_IR_SYMMETRY_BREAKING",
                symbol_dictionary={"c": Rat(1)},
                commuting_checks=[],
            ),
            bridge_hash="b" * 64,
            higgs_report=SimpleNamespace(unbroken_dim=9),  # type: ignore[arg-type]
            boundary_export=SimpleNamespace(v_ew_gev=174.104),  # type: ignore[arg-type]
            boundary_hash="c" * 64,
            niche=("yukawa_fit",),
            accepted=(f.chi2_total < 20.0),
        )

    def _counting_rg(*_a: object, **_kw: object) -> object:
        nonlocal rg_calls
        rg_calls += 1
        return SimpleNamespace(
            rg_result=SimpleNamespace(hit_landau_pole=True),
            bridge=BridgeMorphism(
                source_hash="a" * 64,
                target_hash=None,
                morphism_kind="RG_FLOW_LIFT",
                symbol_dictionary={"c": Rat(1)},
                commuting_checks=[],
            ),
            chi2_mz_total=10.0,
            accepted=True,
        )

    monkeypatch.setattr(sh_mod, "package_yukawa_fit_as_bridge", _fake_pkg)
    monkeypatch.setattr(rg_bb_mod, "verify_gut_boundary_at_mz", _counting_rg)
    pool_uv = {
        (-1, -1, 1, 1): (1, _dummy_fit(30.0, [-1.0, -1.0, 1.0]), tgt, 0.04),  # UV rejected (chi2>=20)
        (-1, 1, -1, 1): (0, _dummy_fit(9.0, [-1.0, 1.0, -1.0]), tgt, 0.04),    # UV accepted -> calls RG
    }
    res_sec = evaluate_secondary_sector_fits(
        SimpleNamespace(),  # type: ignore[arg-type]
        pool_uv,
        primary_sector=(1, 1, 1, 1),
        gates=YukawaAcceptanceGates(),
        src_hash="a" * 64,
        cfg_hp=hp,
        max_exports=2,
    )
    assert res_sec == ()
    assert rg_calls == 1

    # 4. YukawaOuterSearchController submits only strictly accepted secondary pairs and normalizes UCB1 weights
    from dataclasses import dataclass

    from intertwiner._contracts import GUTYukawaBoundaryExport

    @dataclass(frozen=True)
    class _FakeRT:
        bridge: BridgeMorphism
        bridge_hash: str
        chi2_mz_total: float
        rg_result: object
        jet_segments: tuple[object, ...]
        jet_samples: tuple[object, ...]
        accepted: bool

    def _make_cand(label_idx: int, accepted: bool) -> SecondaryYukawaCandidate:
        z3 = np.eye(3, dtype=np.complex128) * (0.01 * (label_idx + 1))
        b_exp = GUTYukawaBoundaryExport(
            bridge_hash="0" * 64,
            config_label=f"M3_10_126_120_scpv|NO|TypeI+II|delta_pred_{label_idx}",
            v_ew_gev=174.104,
            Y_u=z3, Y_d=z3, Y_e=z3, Y_nu=z3,
            M_R_gev=np.diag([1e10, 1e11, 1e12]).astype(np.complex128),
            M_L_gev=np.zeros((3, 3), dtype=np.complex128),
            M_nu_light_ev=np.diag([0.005, 0.01, 0.05]).astype(np.complex128),
        )
        uv_br = BridgeMorphism(
            source_hash="a" * 64,
            target_hash=None,
            target_label=f"uv_{label_idx}",
            morphism_kind="UV_TO_IR_SYMMETRY_BREAKING",
            symbol_dictionary={"idx": Rat(label_idx + 1)},
            commuting_checks=[
                CommutingCheck(
                    source_op="uv_ok",
                    target_op="uv_ok",
                    exact_symbolic_match=accepted,
                    discrepancy_norm=0.0 if accepted else 1.0,
                )
            ],
        )
        rg_br = BridgeMorphism(
            source_hash="a" * 64,
            target_hash=None,
            target_label=f"rg_{label_idx}",
            morphism_kind="RG_FLOW_LIFT",
            symbol_dictionary={"idx_mz": Rat(label_idx + 10)},
            commuting_checks=[],
        )
        pkg = YukawaBridgePackage(
            bridge=uv_br,
            bridge_hash=f"{label_idx + 1:064x}",
            higgs_report=SimpleNamespace(unbroken_dim=9),  # type: ignore[arg-type]
            boundary_export=b_exp,
            boundary_hash=b_exp.content_hash(),
            niche=("yukawa_fit", "M3_10_126_120_scpv", "NO", "TypeI+II", "delta_pred", f"t{label_idx}"),
            accepted=accepted,
        )
        rt = _FakeRT(
            bridge=rg_br,
            bridge_hash=f"{label_idx + 10:064x}",
            chi2_mz_total=5.0 + label_idx,
            rg_result=SimpleNamespace(loop_order=2, hit_landau_pole=False),
            jet_segments=(),
            jet_samples=(),
            accepted=accepted,
        )
        return SecondaryYukawaCandidate(
            uv_package=pkg,
            fit=_dummy_fit(4.0 + label_idx, [1.0, -1.0 if label_idx else 1.0, 1.0]),
            round_trip=rt,  # type: ignore[arg-type]
        )

    prim = _make_cand(0, accepted=True)
    sec_pass = _make_cand(1, accepted=True)
    sec_fail = _make_cand(2, accepted=False)
    shot = ShotYukawaRoundResult(
        uv_package=prim.uv_package,
        fit=prim.fit,
        round_trip=prim.round_trip,
        shooting_iterations_run=2,
        chi2_mz_history=(8.0, 5.0),
        parent_hashes=(),
        ood_regime_tag="yukawa_M3_NO_shoot2",
        secondary_candidates=(sec_pass, sec_fail),
    )

    store = InMemoryBlackboardStore()
    bstore = LocalArtifactStore(tmp_path / "ctrl_blobs")
    y_ctrl = YukawaOuterSearchController(store, blob_store=bstore, seed=11)
    monkeypatch.setattr(y_ctrl, "_select_arm", lambda: ("yukawa_fit", None))
    monkeypatch.setattr(y_ctrl.yukawa_addon, "propose_with_shooting", lambda *_a, **_kw: shot)
    monkeypatch.setattr(bstore, "put_coupled_rg_result", lambda _rg: bstore.put_gut_boundary(prim.uv_package.boundary_export))

    summary = asyncio.run(y_ctrl.run_one_round(1))
    # Primary + 1 accepted secondary = 2 pairs = 4 artifacts (rejected secondary omitted)
    assert len(summary.submitted_hashes) == 4
    assert y_ctrl.memory.arms["yukawa_fit"].pulls == 1
    weights = [y_ctrl.memory.submitted_weight_by_hash[h] for h in summary.submitted_hashes]
    assert weights == [pytest.approx(0.25)] * 4
    assert sum(weights) == pytest.approx(1.0)


def test_search_memory_bounded_eviction_and_graceful_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from intertwiner.blackboard_controller.models import (
        BoundedOrderedSet,
        ControllerRoundSummary,
        RepairTicket,
        SearchMemory,
    )

    # 1. BoundedOrderedSet enforces FIFO/LRU eviction and set equality
    bset: BoundedOrderedSet[str] = BoundedOrderedSet(max_size=3)
    for k in ("a", "b", "c", "b", "d"):
        bset.add(k)
    assert list(bset) == ["c", "b", "d"]
    assert bset == {"b", "c", "d"}
    with pytest.raises(ValueError, match="max_size must be >= 1"):
        BoundedOrderedSet(max_size=0)

    # 2. SearchMemory.evict_bounded cleans terminal & non-terminal maps, queues, and sets
    mem = SearchMemory()
    for i in range(20):
        h = f"{i:064x}"
        mem.submitted_by_arm[h] = "coset_chain"
        mem.submitted_weight_by_hash[h] = 1.0
        mem.scored_state_by_hash[h] = "REFUTED" if i < 12 else "CONJECTURED"
        mem.pending_niche_by_hash[h] = ("niche", i)
        mem.seen_feedback_ids.add(i + 1)
        mem.repair_queue.append(
            RepairTicket(
                source_feedback_id=i + 1,
                failed_hash=h,
                violation_code="TEST_FAIL",
                target_arm="coset_chain",
                patch_hint={},
            )
        )
    mem.last_seen_feedback_id = 18
    mem.evict_bounded(
        max_tracked_hashes=6,
        retain_tracked_hashes=4,
        max_pending_niches=4,
        max_seen_feedback_ids=5,
        max_repair_queue=3,
    )
    assert len(mem.submitted_by_arm) <= 6
    assert len(mem.scored_state_by_hash) <= 6
    assert len(mem.submitted_weight_by_hash) <= 6
    assert len(mem.pending_niche_by_hash) <= 4
    assert len(mem.repair_queue) == 3
    assert [t.source_feedback_id for t in mem.repair_queue] == [18, 19, 20]
    assert mem.seen_feedback_ids == {18, 19, 20}
    # All evicted terminal hashes must also be gone from scored_state_by_hash
    for i in range(12):
        assert f"{i:064x}" not in mem.scored_state_by_hash

    # 3. OuterSearchController.run(max_rounds=None) bounds summary history & exits cleanly on signal
    store = InMemoryBlackboardStore()
    ctrl = OuterSearchController(store, ckpt_root_dir=tmp_path / "ckpt_ctrl", seed=7)
    ingest_calls = 0
    captured_stop: list[asyncio.Event] = []

    import contextlib
    from collections.abc import Iterator

    @contextlib.contextmanager
    def _capture_stop(ev: asyncio.Event) -> Iterator[None]:
        captured_stop.append(ev)
        yield

    monkeypatch.setattr(
        "intertwiner.blackboard_controller.controller.install_shutdown_signal_handlers",
        _capture_stop,
    )

    async def _fake_round(r: int) -> ControllerRoundSummary:
        ctrl.memory.last_seen_feedback_id = r
        if r >= 3:
            captured_stop[0].set()
        return ControllerRoundSummary(
            round_index=r,
            selected_arm="coset_chain",
            was_repair=False,
            submitted_hashes=(),
            counterexamples_ingested=0,
            cross_model_matches=0,
            discovered_niches_total=0,
        )

    async def _count_ingest() -> tuple[list[Any], int, int]:
        nonlocal ingest_calls
        ingest_calls += 1
        return [], 0, 0

    monkeypatch.setattr(ctrl, "run_one_round", _fake_round)
    monkeypatch.setattr(ctrl, "ingest_blackboard_signals", _count_ingest)

    summaries = asyncio.run(ctrl.run(max_rounds=None, sleep_sec=5.0))
    assert [s.round_index for s in summaries] == [1, 2, 3]
    # On signal shutdown, skips final DB round-trip and persists feedback cursor atomically
    assert ingest_calls == 0
    cursor_file = tmp_path / "ckpt_ctrl" / "controller_feedback_cursor.json"
    assert cursor_file.is_file()
    assert json.loads(cursor_file.read_text(encoding="utf-8")) == {"last_seen_feedback_id": 3}
    assert list((tmp_path / "ckpt_ctrl").glob("*.tmp")) == []


def test_shooting_telemetry_decoding_and_secondary_polish(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify format_shooting_telemetry AST decoding and multi-round secondary L-BFGS polish."""
    from types import SimpleNamespace

    import torch

    import intertwiner.rg_gauge_yukawa_blackboard as rg_bb_mod
    import intertwiner.spin10_leptogenesis_cosmo as lc_mod
    import intertwiner.spin10_yukawa_blackboard.shooting_helpers as sh_mod
    import intertwiner.spin10_yukawa_optimizer as opt_mod
    from intertwiner.blackboard_ast import Rat
    from intertwiner.clifford_bridge_proposer import BridgeMorphism
    from intertwiner.spin10_yukawa_blackboard.models import (
        YukawaAcceptanceGates,
        YukawaBridgePackage,
    )
    from intertwiner.spin10_yukawa_blackboard.shooting_helpers import (
        YukawaAdaptiveHyperparams,
        evaluate_secondary_sector_fits,
        format_shooting_telemetry,
    )
    from intertwiner.spin10_yukawa_observables import GUTTargetBenchmarks
    from intertwiner.spin10_yukawa_optimizer import OptimizerConfig, YukawaFitResult

    def _fit(chi2: float) -> YukawaFitResult:
        z3 = np.zeros((3, 3), dtype=np.complex128)
        return YukawaFitResult(
            config=OptimizerConfig(
                mode="M3_10_126_120_scpv", ordering="NO", include_type_ii=True, lbfgs_steps=60
            ),
            chi2_total=chi2,
            loss_total=chi2,
            n_observables=18,
            n_free_params=17,
            chi2_breakdown={},
            viability=SimpleNamespace(all_gates_passed=True),  # type: ignore[arg-type]
            Y10=z3, Y126=z3, Y120=None,
            v10=np.zeros(10, dtype=np.complex128),
            v126=np.zeros(126, dtype=np.complex128),
            v120=None,
            M_u=z3, M_d=z3, M_e=z3, M_nu_D=z3, M_R=z3, M_L=z3, M_nu_light_ev=z3,
            observables_summary={},
            state_dict={
                "y126_diag_signs": torch.tensor([[1.0, -1.0, 1.0]], dtype=torch.float64),
                "vL_sign": torch.tensor([1.0], dtype=torch.float64),
            },
            elapsed_sec=0.0,
            n_effective_params=17,
        )

    # 1. format_shooting_telemetry decodes symbol_dictionary entries and accepted flags
    rt_bridge = BridgeMorphism(
        source_hash="a" * 64,
        target_hash=None,
        morphism_kind="RG_FLOW_LIFT",
        symbol_dictionary={
            "Lepto_Eta_B_x1e10": Rat(612, 100),
            "Cosmo_Sum_Mnu_meV": Rat(59, 1),
        },
        commuting_checks=[],
    )
    pkg = SimpleNamespace(accepted=True)
    rt = SimpleNamespace(bridge=rt_bridge, chi2_mz_total=12.34, accepted=False)
    line = format_shooting_telemetry(pkg, _fit(5.5), rt, max_mz_chi2_accept=35.0)
    assert "eta_B=6.12e-10" in line
    assert "sum_mnu=0.0590" in line
    assert "uv_ok=True | rt_ok=False" in line

    # 2. evaluate_secondary_sector_fits polishes a secondary candidate until chi2_mz <= 0.65 * max_mz
    opt_calls: list[OptimizerConfig] = []
    rg_call_idx = 0

    def _fake_pkg(_ext: object, f: YukawaFitResult, **_kw: object) -> YukawaBridgePackage:
        return YukawaBridgePackage(
            bridge=BridgeMorphism(
                source_hash="a" * 64,
                target_hash=None,
                morphism_kind="UV_TO_IR_SYMMETRY_BREAKING",
                symbol_dictionary={"c": Rat(1)},
                commuting_checks=[],
            ),
            bridge_hash="b" * 64,
            higgs_report=SimpleNamespace(unbroken_dim=9),  # type: ignore[arg-type]
            boundary_export=SimpleNamespace(v_ew_gev=174.104),  # type: ignore[arg-type]
            boundary_hash="c" * 64,
            niche=("yukawa_fit",),
            accepted=(f.chi2_total < 20.0),
        )

    def _fake_opt(
        _ext: object,
        cfg: OptimizerConfig,
        **_kw: object,
    ) -> YukawaFitResult:
        opt_calls.append(cfg)
        return _fit(4.2)

    def _fake_rg(*_a: object, **_kw: object) -> object:
        nonlocal rg_call_idx
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class _FakeRT:
            rg_result: object
            bridge: BridgeMorphism
            bridge_hash: str
            chi2_mz_total: float
            accepted: bool

        rg_call_idx += 1
        chi2_mz = 120.0 if rg_call_idx == 1 else 15.0
        return _FakeRT(
            rg_result=SimpleNamespace(hit_landau_pole=False, final_observables={"lam": 0.12}),
            bridge=BridgeMorphism(
                source_hash="a" * 64,
                target_hash=None,
                morphism_kind="RG_FLOW_LIFT",
                symbol_dictionary={"c": Rat(1)},
                commuting_checks=[],
            ),
            bridge_hash="d" * 64,
            chi2_mz_total=chi2_mz,
            accepted=(chi2_mz <= 35.0),
        )

    def _fake_lc(*_a: object, **_kw: object) -> tuple[object, object, list[object], dict[str, Rat]]:
        return None, None, [], {"Lepto_Eta_B_x1e10": Rat(6, 1)}

    monkeypatch.setattr(sh_mod, "package_yukawa_fit_as_bridge", _fake_pkg)
    monkeypatch.setattr(opt_mod, "optimize_spin10_yukawa_texture", _fake_opt)
    monkeypatch.setattr(rg_bb_mod, "verify_gut_boundary_at_mz", _fake_rg)
    monkeypatch.setattr(rg_bb_mod, "refine_gut_targets_from_ir", lambda tgt, *_a, **_kw: tgt)
    monkeypatch.setattr(lc_mod, "evaluate_leptogenesis_and_cosmo", _fake_lc)

    tgt = GUTTargetBenchmarks.nufit60("NO")
    hp = YukawaAdaptiveHyperparams(max_mz_chi2_accept=35.0, shooting_rounds=8)
    cands = evaluate_secondary_sector_fits(
        SimpleNamespace(),  # type: ignore[arg-type]
        {(1, -1, 1, 1): (1, _fit(8.0), tgt, 0.04)},
        primary_sector=(-1, -1, 1, 1),
        gates=YukawaAcceptanceGates(),
        src_hash="a" * 64,
        cfg_hp=hp,
        polish_shooting_rounds=3,
    )
    assert len(cands) == 1
    assert cands[0].round_trip.accepted is True
    assert cands[0].round_trip.chi2_mz_total == 15.0
    assert rg_call_idx == 2
    assert len(opt_calls) == 1
    assert opt_calls[0].batch_size == 1
    assert opt_calls[0].adam_steps == 0
    assert opt_calls[0].basin_hops == 0
    assert opt_calls[0].lbfgs_steps == 60


def test_sindy_pruner_and_amortized_poincare_live_advisory_wiring(tmp_path: Path) -> None:
    """
    Verify Task #7:
      1. ProposalEngine loads verified sindy_cegar_pruner & amortized_ai_poincare in .eval() mode,
         skips legacy pre-set_attention Poincare checkpoints, and fails closed on tampered weights.
      2. discover_unnamed_invariants advisory scorer re-ranks/prunes noisy candidates while NEVER
         pruning exact zero-drift algebraic invariants (even if scorer returns 0.0).
      3. analyze_jet_trajectories uses amortized_dim_hint warm-start/cross-check while keeping
         exact nullspace SVD authoritative.
      4. ProposalEngine.build_rg_and_sindy_experiment runs su2 and qec_z2 with live checkpoints.
    """
    import math

    import torch

    from intertwiner.blackboard_controller import ProposalEngine, SearchMemory
    from intertwiner.blackboard_controller.proposal_sindy_advisory import (
        estimate_amortized_intrinsic_dim,
        make_pruner_invariant_scorer,
    )
    from intertwiner.jet_sindy_poincare import (
        CandidateInvariant,
        analyze_jet_trajectories,
        discover_unnamed_invariants,
        pack_jet_trajectories,
    )
    from intertwiner.rg_beta_generator import JetSpaceSample
    from intertwiner.sindy_training_generator import (
        SINDyTrajectoryGenerator,
        train_sindy_and_amortized_poincare,
    )
    from intertwiner.training_generators_base import (
        CheckpointIntegrityError,
        ContentAddressedCheckpointStore,
    )

    cpu = torch.device("cpu")
    ckpt_dir = tmp_path / "sindy_live_ckpts"
    cstore = ContentAddressedCheckpointStore(ckpt_dir)
    gen = SINDyTrajectoryGenerator(n_points=48, seed=19, device=cpu)
    p_net, s_net, stats = train_sindy_and_amortized_poincare(
        gen,
        steps=4,
        batch_size=4,
        checkpoint_store=cstore,
    )
    assert "amortized_poincare" in stats["manifests"]
    assert "sindy_pruner" in stats["manifests"]

    # 1. Verified loading in .eval() mode
    prop = ProposalEngine(seed=11, device=cpu, ckpt_root_dir=ckpt_dir)
    loaded_pruner, pruner_tag = prop._load_trained_sindy_pruner()
    loaded_poincare, poincare_tag = prop._load_trained_amortized_poincare()
    assert loaded_pruner is not None and not loaded_pruner.training
    assert loaded_poincare is not None and not loaded_poincare.training
    assert pruner_tag.startswith("sindy_cegar_pruner")
    assert poincare_tag.startswith("amortized_ai_poincare")

    # 2. Advisory scorer never prunes exact zero-drift invariants, but does filter noisy ones
    t_grid = np.linspace(0.0, 6.0, 64)
    exact_traj = [
        JetSpaceSample(
            scale_log_mu=float(ti),
            jet_order=1,
            jets={
                "x": [float(math.cos(ti)), float(-math.sin(ti))],
                "y": [float(math.sin(ti)), float(math.cos(ti))],
            },
        )
        for ti in t_grid
    ]
    ds_exact = pack_jet_trajectories([exact_traj], symbol_order=["x", "y"])
    inv_never_pruned = discover_unnamed_invariants(
        ds_exact,
        max_poly_degree=2,
        include_inverse_couplings=False,
        max_invariants=2,
        invariant_scorer=lambda *_a: 0.0,
        pruner_min_prob=0.99,
    )
    assert len(inv_never_pruned) == 1
    assert inv_never_pruned[0].max_drift_dh_dt < 1e-12

    # Slightly noisy trajectory (rel_drift > 1e-10, < 1e-2): pruner can filter or re-rank
    rng = np.random.default_rng(7)
    noisy_traj = [
        JetSpaceSample(
            scale_log_mu=float(ti),
            jet_order=1,
            jets={
                "x": [float(math.cos(ti) + 1e-4 * rng.normal()), float(-math.sin(ti))],
                "y": [float(math.sin(ti) + 1e-4 * rng.normal()), float(math.cos(ti))],
            },
        )
        for ti in t_grid
    ]
    ds_noisy = pack_jet_trajectories([noisy_traj], symbol_order=["x", "y"])
    inv_noisy_unfiltered = discover_unnamed_invariants(
        ds_noisy,
        max_poly_degree=2,
        include_inverse_couplings=False,
        null_sv_tol=1e-2,
        max_invariants=2,
    )
    assert len(inv_noisy_unfiltered) >= 1
    inv_noisy_filtered = discover_unnamed_invariants(
        ds_noisy,
        max_poly_degree=2,
        include_inverse_couplings=False,
        null_sv_tol=1e-2,
        max_invariants=2,
        invariant_scorer=lambda *_a: 0.05,
        pruner_min_prob=0.50,
    )
    assert inv_noisy_filtered == []

    # 3. Live advisory scorer + amortized warm-start/cross-check on analyze_jet_trajectories
    scorer_fn = make_pruner_invariant_scorer(loaded_pruner, cpu)
    d_hint = estimate_amortized_intrinsic_dim(loaded_poincare, ds_exact.x_list[0], cpu)
    assert d_hint is not None and 0.0 <= d_hint <= 2.0
    scored_val = scorer_fn(
        CandidateInvariant(
            expr=inv_never_pruned[0].expr,
            complexity_nodes=inv_never_pruned[0].complexity_nodes,
            max_drift_dh_dt=0.0,
            is_hilbert_weyl_basis=True,
        ),
        np.ones_like(t_grid),
        np.zeros_like(t_grid),
        np.ones_like(t_grid),
        np.ones_like(t_grid),
        t_grid,
    )
    assert 0.0 <= scored_val <= 1.0
    art_ws = analyze_jet_trajectories(
        [exact_traj],
        symbol_order=["x", "y"],
        sindy_poly_degree=2,
        invariant_poly_degree=2,
        include_inverse_invariants=False,
        ai_poincare_steps=180,
        amortized_dim_hint=d_hint,
        invariant_scorer=scorer_fn,
        pruner_min_prob=0.25,
        seed=5,
        device=cpu,
    )
    assert art_ws.amortized_dim_est == pytest.approx(d_hint, rel=1e-12)

    # Accurate amortized hint (d_int=1.0) rescues invariant budget even on short AI Poincare
    # runs, and over-claiming gap=2 (hint=0.0) never fabricates a 2nd invariant (SVD authoritative)
    art_rescue = analyze_jet_trajectories(
        [exact_traj],
        symbol_order=["x", "y"],
        sindy_poly_degree=2,
        invariant_poly_degree=2,
        include_inverse_invariants=False,
        ai_poincare_steps=180,
        amortized_dim_hint=1.0,
        invariant_scorer=scorer_fn,
        pruner_min_prob=0.25,
        seed=5,
        device=cpu,
    )
    assert art_rescue.amortized_dim_est == pytest.approx(1.0, abs=1e-12)
    assert len(art_rescue.spec.conserved_invariants) == 1
    assert art_rescue.spec.conserved_invariants[0].max_drift_dh_dt < 1e-12

    art_over = analyze_jet_trajectories(
        [exact_traj],
        symbol_order=["x", "y"],
        sindy_poly_degree=2,
        invariant_poly_degree=2,
        include_inverse_invariants=False,
        ai_poincare_steps=180,
        amortized_dim_hint=0.0,
        seed=5,
        device=cpu,
    )
    assert len(art_over.spec.conserved_invariants) == 1

    # 4. Live ProposalEngine RG/SINDy execution on qec_z2 (cursor=1) and su2 (cursor=4)
    mem = SearchMemory(rg_lattice_L=4)
    prop._rg_mode_cursor = 1  # qec_z2
    _c_qec, d_qec, _p_qec, tag_qec, _n_qec = prop.build_rg_and_sindy_experiment(mem, [])
    assert tag_qec.startswith("qec_d4")
    assert "ambient_dim" in d_qec

    prop._rg_mode_cursor = 4  # su2
    _c_su2, d_su2, _p_su2, tag_su2, _n_su2 = prop.build_rg_and_sindy_experiment(mem, [])
    assert tag_su2.startswith("su2_L")
    assert d_su2["ambient_dim"] == 2

    # 5. Legacy amortized_ai_poincare without encoder_type=="set_attention" is cleanly skipped
    legacy_dir = tmp_path / "legacy_poincare_ckpts"
    legacy_store = ContentAddressedCheckpointStore(legacy_dir)
    legacy_store.save(
        p_net,
        model_family="amortized_ai_poincare",
        producer_module="jet_sindy",
        step=1,
        metrics={"final_dim_mae": 0.5},
        arch_config={"max_dim": 7},
    )
    prop_legacy = ProposalEngine(seed=1, device=cpu, ckpt_root_dir=legacy_dir)
    net_leg, tag_leg = prop_legacy._load_trained_amortized_poincare()
    assert net_leg is None
    assert tag_leg == "amortized_poincare_untrained"

    # 6. Tampered sindy_cegar_pruner checkpoint fails closed with CheckpointIntegrityError
    pruner_h = cstore.get_latest_hash("sindy_cegar_pruner")
    assert pruner_h is not None
    pt_path = ckpt_dir / str(cstore.load_metadata(pruner_h)["rel_path"])
    bundle = torch.load(pt_path, map_location="cpu", weights_only=True)
    first_k = next(iter(bundle["state_dict"]))
    bundle["state_dict"][first_k] = bundle["state_dict"][first_k] + 1.0
    torch.save(bundle, pt_path)
    with pytest.raises(CheckpointIntegrityError, match="hash mismatch|mismatch|integrity"):
        prop._load_trained_sindy_pruner()


def test_proposal_rg_degree_2_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    import random

    import torch

    from intertwiner.blackboard_controller.proposal_rg import _RgAndSindyProposalMixin

    captured_degs: list[int] = []

    class _DummyDynArt:
        class _Spec:
            invariant_count_gap = 1
            symmetry_generators: list[Any] = []

        spec = _Spec()

    def _fake_analyze(*_args: Any, **kwargs: Any) -> Any:
        captured_degs.append(int(kwargs["sindy_poly_degree"]))
        return _DummyDynArt()

    monkeypatch.setattr("intertwiner.blackboard_controller.proposal_rg.analyze_jet_trajectories", _fake_analyze)
    monkeypatch.setattr(
        "intertwiner.blackboard_controller.proposal_rg.attach_sindy_vector_field",
        lambda d: d,
    )

    class _DummyRG(_RgAndSindyProposalMixin):
        def __init__(self) -> None:
            self.rng = random.Random(42)
            self.np_rng = np.random.default_rng(42)
            self.device = torch.device("cpu")
            self._last_rg_model_version = "test"

        def _load_trained_su2_layer(self) -> tuple[Any, str]:
            return None, "test_su2"

        def _load_trained_qec_decoder(self) -> tuple[Any, str]:
            return None, "test_qec"

    dummy = _DummyRG()
    dummy._rg_mode_cursor = 5  # selects "exact_rg_1loop"
    mem = SearchMemory(sindy_poly_degree=3)
    dummy.build_rg_and_sindy_experiment(mem, [])
    assert captured_degs == [2]


def test_postgres_blackboard_store_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    import contextlib

    import intertwiner.blackboard_controller.stores as stores_mod
    import intertwiner.blackboard_worker.gateway as gateway_mod
    from intertwiner._contracts import CounterexampleRow
    from intertwiner.blackboard_controller.models import BlackboardArtifactRow, CrossModelMatchRow
    from intertwiner.blackboard_controller.stores import PostgresBlackboardStore

    orig_pg = stores_mod.psycopg
    monkeypatch.setattr(stores_mod, "psycopg", None)
    with pytest.raises(ImportError, match="Install psycopg v3"):
        PostgresBlackboardStore("postgresql://fake")
    monkeypatch.setattr(stores_mod, "psycopg", orig_pg if orig_pg is not None else object())
    # PostgresBlackboardStore.__init__ also constructs a BlackboardGateway, which
    # fail-closed checks its own module-level psycopg global: stub it so this mocked
    # test stays hermetic on hosts without the optional psycopg driver installed.
    monkeypatch.setattr(gateway_mod, "psycopg", object())

    executed: list[tuple[str, Any]] = []
    rows_queue: list[list[dict[str, Any]]] = []
    tx_count = 0

    class _FakeCursor:
        async def __aenter__(self) -> _FakeCursor:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def execute(self, sql: str, params: Any = None) -> None:
            executed.append((sql, params))

        async def fetchall(self) -> list[dict[str, Any]]:
            return rows_queue.pop(0) if rows_queue else []

    class _FakeConn:
        def cursor(self, **_kw: Any) -> _FakeCursor:
            return _FakeCursor()

        @contextlib.asynccontextmanager
        async def transaction(self) -> Any:
            nonlocal tx_count
            tx_count += 1
            yield self

    class _FakePool:
        @contextlib.asynccontextmanager
        async def connection(self) -> Any:
            yield _FakeConn()

    async def _fake_open_conn(_pg: Any, _dsn: str) -> Any:
        @contextlib.asynccontextmanager
        async def _cm() -> Any:
            yield _FakeConn()

        return _cm()

    monkeypatch.setattr(stores_mod, "open_async_pg_connection", _fake_open_conn)
    monkeypatch.setattr(stores_mod, "dict_row", object())

    async def _exercise() -> None:
        store_pool = PostgresBlackboardStore("postgresql://fake", pool=_FakePool())
        store_direct = PostgresBlackboardStore("postgresql://fake")

        # 1. fetch_artifacts without filters and with kinds+states filters
        rows_queue.append(
            [
                {
                    "canonical_hash": " " + ("a" * 64) + " ",
                    "artifact_kind": "DYNAMICAL_INVARIANT",
                    "producer_module": "jet_sindy",
                    "epistemic_state": "SYMBOLIC_PASS",
                    "ood_regime_tag": "regime_a",
                    "payload": {"k": 1},
                }
            ]
        )
        arts = await store_pool.fetch_artifacts(limit=15)
        assert arts == [
            BlackboardArtifactRow(
                canonical_hash="a" * 64,
                artifact_kind="DYNAMICAL_INVARIANT",
                producer_module="jet_sindy",
                epistemic_state="SYMBOLIC_PASS",
                ood_regime_tag="regime_a",
                payload={"k": 1},
            )
        ]
        assert "WHERE" not in executed[-1][0]
        assert executed[-1][1] == (15,)

        rows_queue.append([])
        arts_filt = await store_direct.fetch_artifacts(
            kinds=["ALGEBRAIC_SPEC"], states=["FORMALLY_PROVEN"], limit=7
        )
        assert arts_filt == []
        assert "artifact_kind = ANY(%s::artifact_kind_enum[])" in executed[-1][0]
        assert "epistemic_state = ANY(%s::epistemic_state_enum[])" in executed[-1][0]
        assert executed[-1][1] == (["ALGEBRAIC_SPEC"], ["FORMALLY_PROVEN"], 7)

        # 2. fetch_artifacts_by_hashes (empty fast-path + non-empty deduplication)
        n_before = len(executed)
        assert await store_pool.fetch_artifacts_by_hashes(["", ""]) == {}
        assert len(executed) == n_before

        rows_queue.append(
            [
                {
                    "canonical_hash": ("b" * 64) + " ",
                    "artifact_kind": "HIGGS_SPECTRUM",
                    "producer_module": "clifford_higgs",
                    "epistemic_state": "NUMERICAL_PASS",
                    "ood_regime_tag": "regime_b",
                    "payload": {"v": 2},
                }
            ]
        )
        by_h = await store_pool.fetch_artifacts_by_hashes([" " + ("b" * 64), "b" * 64, "c" * 64])
        assert by_h == {
            "b" * 64: BlackboardArtifactRow(
                canonical_hash="b" * 64,
                artifact_kind="HIGGS_SPECTRUM",
                producer_module="clifford_higgs",
                epistemic_state="NUMERICAL_PASS",
                ood_regime_tag="regime_b",
                payload={"v": 2},
            )
        }
        assert executed[-1][1] == (["b" * 64, "c" * 64],)

        # 3. fetch_cross_model_matches
        rows_queue.append(
            [
                {
                    "expr_hash": " " + ("d" * 64),
                    "artifact_count": 3,
                    "producers": ["jet_sindy", "clifford_higgs"],
                    "artifact_hashes": [("e" * 64) + " ", "f" * 64],
                }
            ]
        )
        matches = await store_pool.fetch_cross_model_matches(limit=10)
        assert matches == [
            CrossModelMatchRow(
                expr_hash="d" * 64,
                artifact_count=3,
                producers=("jet_sindy", "clifford_higgs"),
                artifact_hashes=("e" * 64, "f" * 64),
            )
        ]
        assert executed[-1][1] == (10,)

        # 4. claim_counterexamples: mark_consumed=False (no transaction, no SKIP LOCKED)
        rows_queue.append(
            [
                {
                    "feedback_id": 11,
                    "target_hash": ("a" * 64) + " ",
                    "target_producer": "jet_sindy",
                    "violation_code": "RESIDUAL_TOO_HIGH",
                    "witness": {"err": 0.5},
                }
            ]
        )
        ce_ro = await store_pool.claim_counterexamples(
            producers=["jet_sindy"], limit=5, mark_consumed=False, after_id=4
        )
        assert ce_ro == [
            CounterexampleRow(
                feedback_id=11,
                target_hash="a" * 64,
                target_producer="jet_sindy",
                violation_code="RESIDUAL_TOO_HIGH",
                witness={"err": 0.5},
            )
        ]
        assert tx_count == 0
        assert "FOR UPDATE SKIP LOCKED" not in executed[-1][0]
        assert executed[-1][1] == (4, ["jet_sindy"], 5)

        # 5. claim_counterexamples: mark_consumed=True (transaction + SKIP LOCKED)
        rows_queue.append(
            [
                {
                    "feedback_id": 12,
                    "target_hash": "c" * 64,
                    "target_producer": "clifford_higgs",
                    "violation_code": "ANOMALY",
                    "witness": {"q": 1},
                }
            ]
        )
        ce_rw = await store_pool.claim_counterexamples(
            producers=None, limit=8, mark_consumed=True, after_id=10
        )
        assert ce_rw == [
            CounterexampleRow(
                feedback_id=12,
                target_hash="c" * 64,
                target_producer="clifford_higgs",
                violation_code="ANOMALY",
                witness={"q": 1},
            )
        ]
        assert tx_count == 1
        assert "FOR UPDATE SKIP LOCKED" in executed[-1][0]
        assert executed[-1][1] == (10, 8)

    asyncio.run(_exercise())




def test_inmemory_store_mirrors_pg_rank_monotonicity_and_terminal_guards() -> None:
    import dataclasses

    from intertwiner.blackboard_controller.models import apply_gate_result
    from intertwiner.blackboard_worker import GateEvaluationResult

    store = InMemoryBlackboardStore()
    c_hash = "f" * 64
    store.artifacts[c_hash] = BlackboardArtifactRow(
        canonical_hash=c_hash,
        artifact_kind="DYNAMICAL_INVARIANT",
        producer_module="jet_sindy",
        epistemic_state="CONJECTURED",
        ood_regime_tag="test",
        payload={},
    )

    def _res(verdict: str, granted: str | None, witness: dict[str, Any] | None = None) -> GateEvaluationResult:
        return GateEvaluationResult(
            target_hash=c_hash,
            verifier_engine="SYMPY",
            verdict=verdict,  # type: ignore[arg-type]
            granted_state=granted,  # type: ignore[arg-type]
            checked_axioms=[],
            proof_or_log_hash="0" * 64,
            counterexample_witness=witness,
            elapsed_ms=0,
        )

    def _apply(gate_res: GateEvaluationResult) -> None:
        apply_gate_result(
            store,
            c_hash,
            artifact_kind="DYNAMICAL_INVARIANT",
            producer_module="jet_sindy",
            ood_regime_tag="test",
            payload={},
            invariance_class="STRICT_INVARIANT",
            gate_res=gate_res,
        )

    # PASS with a higher rank upgrades (CONJECTURED -> SYMBOLIC_PASS).
    _apply(_res("PASS", "SYMBOLIC_PASS"))
    assert store.artifacts[c_hash].epistemic_state == "SYMBOLIC_PASS"
    # A lower-rank PASS must NOT downgrade (PG monotonic-rank guard).
    _apply(_res("PASS", "NUMERICAL_PASS"))
    assert store.artifacts[c_hash].epistemic_state == "SYMBOLIC_PASS"
    # FAIL on a non-terminal state -> REFUTED + exactly one feedback row.
    _apply(_res("FAIL", None, {"violation": "X"}))
    assert store.artifacts[c_hash].epistemic_state == "REFUTED"
    assert len(store.feedback_rows) == 1
    # FAIL again on REFUTED -> no state change, no duplicate feedback (PG parity).
    _apply(_res("FAIL", None, {"violation": "Y"}))
    assert store.artifacts[c_hash].epistemic_state == "REFUTED"
    assert len(store.feedback_rows) == 1
    # FORMALLY_PROVEN is terminal: a contradictory FAIL must not refute it (PG P0002 parity).
    store.artifacts[c_hash] = dataclasses.replace(store.artifacts[c_hash], epistemic_state="FORMALLY_PROVEN")
    _apply(_res("FAIL", None, {"violation": "Z"}))
    assert store.artifacts[c_hash].epistemic_state == "FORMALLY_PROVEN"
    assert len(store.feedback_rows) == 1
    # PASS on a terminal state -> no change either.
    _apply(_res("PASS", "SYMBOLIC_PASS"))
    assert store.artifacts[c_hash].epistemic_state == "FORMALLY_PROVEN"


def test_inmemory_store_sql_01_08_schema_and_trigger_parity() -> None:
    from intertwiner.blackboard_controller.models import apply_gate_result
    from intertwiner.blackboard_worker import GateEvaluationResult

    store = InMemoryBlackboardStore()
    c_hash = "e" * 64
    store.artifacts[c_hash] = BlackboardArtifactRow(
        canonical_hash=c_hash,
        artifact_kind="ALGEBRAIC_SPEC",
        producer_module="clifford_gatr",
        epistemic_state="CONJECTURED",
        ood_regime_tag="test",
        payload={"cartan_type": "A1"},
    )

    def _cert(
        verdict: str,
        granted: str | None,
        *,
        engine: str = "SYMPY",
        witness: dict[str, Any] | None = None,
    ) -> GateEvaluationResult:
        return GateEvaluationResult(
            target_hash=c_hash,
            verifier_engine=engine,  # type: ignore[arg-type]
            verdict=verdict,  # type: ignore[arg-type]
            granted_state=granted,  # type: ignore[arg-type]
            checked_axioms=["AX"],
            proof_or_log_hash="0" * 64,
            counterexample_witness=witness,
            elapsed_ms=0,
        )

    # Migration 06 & schema checks on verification_certificates
    with pytest.raises(ValueError, match="chk_pass_requires_granted_state"):
        apply_gate_result(
            store, c_hash, artifact_kind="DYNAMICAL_INVARIANT", producer_module="jet_sindy",
            ood_regime_tag="t", payload={}, invariance_class="STRICT_INVARIANT",
            gate_res=_cert("PASS", None),
        )
    with pytest.raises(ValueError, match="chk_pass_forbids_witness"):
        apply_gate_result(
            store, c_hash, artifact_kind="DYNAMICAL_INVARIANT", producer_module="jet_sindy",
            ood_regime_tag="t", payload={}, invariance_class="STRICT_INVARIANT",
            gate_res=_cert("PASS", "NUMERICAL_PASS", witness={"violation": "W"}),
        )
    with pytest.raises(ValueError, match="chk_formally_proven_requires_lean4"):
        apply_gate_result(
            store, c_hash, artifact_kind="DYNAMICAL_INVARIANT", producer_module="jet_sindy",
            ood_regime_tag="t", payload={}, invariance_class="STRICT_INVARIANT",
            gate_res=_cert("PASS", "FORMALLY_PROVEN", engine="SYMPY"),
        )
    with pytest.raises(ValueError, match="chk_symbolic_pass_requires_symbolic_engine"):
        apply_gate_result(
            store, c_hash, artifact_kind="DYNAMICAL_INVARIANT", producer_module="jet_sindy",
            ood_regime_tag="t", payload={}, invariance_class="STRICT_INVARIANT",
            gate_res=_cert("PASS", "SYMBOLIC_PASS", engine="PYTORCH_SPINOR"),
        )
    with pytest.raises(ValueError, match="chk_fail_requires_witness"):
        apply_gate_result(
            store, c_hash, artifact_kind="DYNAMICAL_INVARIANT", producer_module="jet_sindy",
            ood_regime_tag="t", payload={}, invariance_class="STRICT_INVARIANT",
            gate_res=_cert("FAIL", None),
        )
    # Migration 08: ALGEBRAIC_SPEC promotion requires valid zero anomaly fields
    with pytest.raises(ValueError, match="chk_algebraic_anomaly_free_on_pass"):
        apply_gate_result(
            store, c_hash, artifact_kind="ALGEBRAIC_SPEC", producer_module="clifford_gatr",
            ood_regime_tag="t", payload={"cartan_type": "A1"}, invariance_class="STRICT_INVARIANT",
            gate_res=_cert("PASS", "SYMBOLIC_PASS", engine="GAP_SLA"),
        )

    # submit enforces chk_no_raw_latents and parent SHA-256 format
    with pytest.raises(ValueError, match="chk_no_raw_latents"):
        asyncio.run(
            store.submit(
                artifact_kind="ALGEBRAIC_SPEC",
                payload={"nested": {"hidden_state": [1.0, 2.0]}},
                producer_module="clifford_gatr",
                model_version="v1",
                precision_mode="exact",
                ood_regime_tag="t",
                invariance_class="STRICT_INVARIANT",
            )
        )
    with pytest.raises(ValueError, match="parent_hash.*expected 64 lowercase hex chars"):
        asyncio.run(
            store.submit(
                artifact_kind="ALGEBRAIC_SPEC",
                payload={"cartan_type": "A1"},
                producer_module="clifford_gatr",
                model_version="v1",
                precision_mode="exact",
                ood_regime_tag="t",
                invariance_class="STRICT_INVARIANT",
                parent_hashes=("not_a_sha256",),
            )
        )
