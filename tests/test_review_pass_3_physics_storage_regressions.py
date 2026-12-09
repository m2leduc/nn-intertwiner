from __future__ import annotations

import asyncio
import os
import uuid
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

ROOT_DIR = Path(__file__).resolve().parent.parent


# =============================================================================
# 5. Producer -> Verifier -> Trainer Contracts (P6a + P6b)
# =============================================================================


def test_pass3_qec_verifier_and_live_witness_trainer_contracts(tmp_path: Path) -> None:
    from intertwiner.blackboard_controller import CounterexampleRow
    from intertwiner.blackboard_worker import VerificationGateDispatcher, canonical_payload_hash
    from intertwiner.clifford_yukawa_generator import (
        CliffordRealFormGenerator,
        Spin10YukawaForwardGenerator,
        encode_gut_target_condition,
    )
    from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
    from intertwiner.equivariant_simplicial_gnn import SparseMatrixCSR, run_qec_tanner_rg_experiment
    from intertwiner.gap_lie_verifier import AlgebraicSpecRef
    from intertwiner.jet_sindy_poincare import JetDataset, discover_unnamed_invariants, pack_jet_trajectories
    from intertwiner.off_blackboard_store import LocalArtifactStore
    from intertwiner.rg_beta_generator import JetSpaceSample
    from intertwiner.sindy_training_generator import SINDyTrajectoryGenerator
    from intertwiner.spin10_yukawa_observables import DifferentiableSpin10MassExtractor, GUTTargetBenchmarks
    from intertwiner.training_generators_base import hash_state_dict

    # 1. TANNER_QEC passes Gate 3 WL hash check & keeps only winning p_grid observables
    qec = run_qec_tanner_rg_experiment(
        AlgebraicSpecRef(canonical_hash="z2", cartan_type="U1"), L=4, p_grid=(0.02, 0.05), n_shots=32
    )
    qec_payload = qec.spec.model_dump(mode="json")
    res_qec = VerificationGateDispatcher().evaluate(
        canonical_hash=canonical_payload_hash("DISCRETE_COMPLEX", qec_payload),
        artifact_kind="DISCRETE_COMPLEX",
        payload=qec_payload,
    )
    assert res_qec.verdict == "PASS" and res_qec.granted_state == "SYMBOLIC_PASS"
    assert len(qec.spec.observables) == 2 * len(qec.spec.rg_trajectory)
    with pytest.raises(ValidationError):
        SparseMatrixCSR(shape=(1, 2), field="Z", row_ptr=[0, 1], col_idx=[0], vals=[0])

    # 2. pack_jet_trajectories NaN guard, multi-scale invariant & hash_state_dict finiteness/-0.0
    with pytest.raises(ValueError):
        pack_jet_trajectories([[JetSpaceSample(scale_log_mu=0.0, jet_order=1, jets={"x": [float("nan"), 0.0]})]])
    t = np.linspace(0.0, 5.0, 60)
    X_ms = np.column_stack([np.sin(t), -1e8 * np.sin(t)])
    dX_ms = np.column_stack([np.cos(t), -1e8 * np.cos(t)])
    invs_ms = discover_unnamed_invariants(
        JetDataset(("x1", "x2"), 1, (t,), (X_ms,), (dX_ms,), X_ms, dX_ms),
        max_poly_degree=1,
        include_inverse_couplings=False,
    )
    assert len(invs_ms) == 1 and invs_ms[0].max_drift_dh_dt < 1e-6

    assert hash_state_dict({"w": torch.tensor([0.0, 1.0], dtype=torch.float64)}, model_family="t") == (
        hash_state_dict({"w": torch.tensor([-0.0, 1.0], dtype=torch.float64)}, model_family="t")
    )
    with pytest.raises(ValueError):
        hash_state_dict({"w": torch.tensor([float("nan")], dtype=torch.float64)}, model_family="t")

    # 3. Live GAP & Yukawa witnesses ingested cleanly and conditioned on physical targets
    cl_gen = CliffordRealFormGenerator(device=torch.device("cpu"))
    fmt_cl = cl_gen.format_counterexample(
        CounterexampleRow(
            feedback_id=1, target_hash="a" * 64, target_producer="clifford_gatr",
            violation_code="NON_COMPACT_REAL_FORM",
            witness={"discovered_killing_signature": [2, 1, 0], "failures": [{"violation": "NON_COMPACT_REAL_FORM", "policy": "compact", "discovered_signature": [2, 1, 0]}]},
        )
    )
    assert fmt_cl is not None and fmt_cl["signature"] == [3, 0]

    ex = DifferentiableSpin10MassExtractor(Spin10YukawaBasis(device=torch.device("cpu")))
    yk_gen = Spin10YukawaForwardGenerator(ex, mode="M1_10_126", include_type_ii=False)
    fmt_yk = yk_gen.format_counterexample(
        CounterexampleRow(
            feedback_id=2, target_hash="b" * 64, target_producer="rg_generator",
            violation_code="RG_MZ_CHI2_TOO_HIGH", witness={"ordering": "NO"},
        )
    )
    assert fmt_yk is not None
    tgt_c = encode_gut_target_condition(GUTTargetBenchmarks.nufit60("NO"), include_type_ii=False).numpy()
    np.testing.assert_allclose(fmt_yk["condition"], tgt_c, rtol=0.0, atol=1e-12)

    # 4. 11-symbol multi-segment jet blob ingestion & degree-3 2-loop SINDy term supervision
    s_gen = SINDyTrajectoryGenerator(n_points=40, device=torch.device("cpu"))
    tr2 = s_gen.generate_family_sample("sm_rg_2loop_3d", noise_level=1e-4)
    assert len(tr2.term_items) > 0 and any(it.is_true_term for it in tr2.term_items)
    bs = LocalArtifactStore(tmp_path / "jets11")
    syms11 = ("a_1", "a_2", "a_3", "a_lam", "a_t", "a_b", "a_tau", "a_nu", "tr_HuHd", "jarlskog_det_im", "sum_mnu_sq_ev2")
    seg = [JetSpaceSample(scale_log_mu=float(i), jet_order=1, jets={k: [0.01, -0.001] for k in syms11}) for i in range(15)]
    bs.put_jet_trajectories([seg, seg])
    assert s_gen.ingest_verified_blobs(bs) == 2


# =============================================================================
# 6. Storage Concurrency, Controller Cursors, Dashboard & CLI Resilience (P1, P6c)
# =============================================================================


def test_pass3_storage_concurrency_controller_dashboard_and_cli(tmp_path: Path) -> None:
    from intertwiner.blackboard_controller import (
        CounterexampleRow,
        InMemoryBlackboardStore,
        OuterSearchController,
    )
    from intertwiner.blackboard_dashboard import _redact_dsn, collect_offline_blob_snapshot
    from intertwiner.cli import _load_feedback_cursors, _save_feedback_cursors, build_parser
    from intertwiner.off_blackboard_store import LocalArtifactStore

    # 1. Offline dashboard survives corrupt sidecar JSON
    bs_bad = LocalArtifactStore(tmp_path / "corrupt_blobs")
    bad_meta = bs_bad.blobs_dir / "aa" / "aa" / ("a" * 64 + ".meta.json")
    bad_meta.parent.mkdir(parents=True, exist_ok=True)
    bad_meta.write_text("{corrupt json", encoding="utf-8")
    snap = collect_offline_blob_snapshot(tmp_path / "corrupt_blobs")
    assert snap.blob_summary["corrupt_count"] == 1

    # 3. Controller feedback cursor persists across restarts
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

    # 4. Monotonic per-family CLI cursor merge, sslpassword/IPv6 redaction & new CLI flags
    cli_dir = tmp_path / "cli_ckpt"
    _save_feedback_cursors(cli_dir, {"yukawa_flow_M1_10_126_t1": 50, "sindy": 20})
    _save_feedback_cursors(cli_dir, {"yukawa_flow_M3_10_126_120_scpv_t2": 40, "sindy": 10})
    merged = _load_feedback_cursors(cli_dir)
    assert merged["yukawa_flow_M1_10_126_t1"] == 50
    assert merged["yukawa_flow_M3_10_126_120_scpv_t2"] == 40
    assert merged["sindy"] == 20

    assert "s3cr3t" not in _redact_dsn("host=localhost sslpassword=s3cr3t dbname=bb")
    assert "[::1]:5432" in _redact_dsn("postgresql://u:pw@[::1]:5432/bb")

    ns_s = build_parser().parse_args(
        ["search", "--device", "cpu", "--chain", "LR_3221", "--sum-mnu-policy-io", "desi_dr2_w0wa"]
    )
    assert ns_s.chain == "LR_3221" and ns_s.sum_mnu_policy_io == "desi_dr2_w0wa"
    ns_w = build_parser().parse_args(
        ["worker", "--dsn", "postgresql://localhost/bb", "--poll-interval", "1.5", "--stale-lock-timeout", "120"]
    )
    assert ns_w.poll_interval == 1.5 and ns_w.stale_lock_timeout == 120.0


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
