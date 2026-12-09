from __future__ import annotations

import asyncio
import json
import os
import uuid
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn


def test_gnn_su2_rg_and_multicode_qec_tanner_generators(tmp_path: Path) -> None:
    from intertwiner.blackboard_controller import CounterexampleRow
    from intertwiner.equivariant_simplicial_gnn import (
        EquivariantTannerNeuralBP,
        GaugeEquivariantSimplicialLayer,
        SparseMatrixCSR,
    )
    from intertwiner.gnn_training_generator import (
        QECTannerTrainingGenerator,
        SU2LatticeRGGenerator,
        build_default_qldpc_codes,
        train_equivariant_tanner_bp,
        train_gauge_equivariant_simplicial_rg,
    )
    from intertwiner.training_generators_base import ContentAddressedCheckpointStore

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_store = ContentAddressedCheckpointStore(tmp_path / "gnn_ckpts")

    # A. SU(2) gauge-equivariant simplicial RG training + OOD(L=8) audit
    su2_gen = SU2LatticeRGGenerator(
        lattice_sizes=(4, 6), beta_range=(2.2, 3.8), configs_per_sample=4, mc_sweeps=20, seed=42, device=dev
    )
    su2_gen.ingest_feedback([
        CounterexampleRow(
            feedback_id=10, target_hash="d" * 64, target_producer="equivariant_gnn",
            violation_code="INVARIANT_DRIFT_EXCEEDED", witness={"L": 4, "beta_bare": 2.5},
        )
    ])
    _, rg_stats = train_gauge_equivariant_simplicial_rg(
        su2_gen, steps=12, batch_size=2, ood_eval_L=8, checkpoint_store=ckpt_store
    )
    assert rg_stats["gauge_equivariance_err"] < 1e-13
    assert rg_stats["manifest"] is not None
    reloaded_rg = GaugeEquivariantSimplicialLayer(hidden_dim=16)
    ckpt_store.load_into(reloaded_rg, rg_stats["manifest"].checkpoint_hash, device=dev, verify_hash=True)

    # B. Multi-code CSS/qLDPC Tanner BP training + stalled-syndrome mining + HGP-58 perm equivariance
    qec_gen = QECTannerTrainingGenerator(shots_per_batch=24, seed=7, device=dev)
    assert {"toric_d4", "surface_d3", "surface_d5", "hgp_34_4_3"} == set(qec_gen.code_names)
    assert qec_gen.codes["hgp_34_4_3"].n == 34 and qec_gen.codes["hgp_34_4_3"].k == 4

    bp_net, qec_stats = train_equivariant_tanner_bp(
        qec_gen, n_iters=6, steps=15, codes_per_step=2, mine_every=8, checkpoint_store=ckpt_store
    )
    assert qec_stats["mined_stalled_syndromes"] > 0
    assert qec_stats["manifest"] is not None
    assert "hgp_58_16_3" in qec_stats["ood_metrics"]

    bp_reload = EquivariantTannerNeuralBP(n_iters=6)
    ckpt_store.load_into(bp_reload, qec_stats["manifest"].checkpoint_hash, device=dev, verify_hash=True)

    # Exact post-training permutation equivariance on unseen [[58, 16, 3]] HGP qLDPC
    qldpc58 = build_default_qldpc_codes(dev)["hgp_58_16_3"]
    assert qldpc58.n == 58 and qldpc58.k == 16
    rng = np.random.default_rng(13)
    p_c = rng.permutation(qldpc58.hz_dense.shape[0])
    p_v = rng.permutation(qldpc58.n)
    inv_c, inv_v = np.argsort(p_c), np.argsort(p_v)
    hz_perm = SparseMatrixCSR.from_coo(
        qldpc58.hz_csr.shape,
        [
            (int(p_c[r]), int(p_v[qldpc58.hz_csr.col_idx[i]]), 1)
            for r in range(qldpc58.hz_csr.shape[0])
            for i in range(qldpc58.hz_csr.row_ptr[r], qldpc58.hz_csr.row_ptr[r + 1])
        ],
        field="GF2",
    )
    syn = torch.randint(0, 2, (3, qldpc58.hz_csr.shape[0]), dtype=torch.float64, device=dev)
    llr = torch.randn((3, qldpc58.n), dtype=torch.float64, device=dev) * 0.3 + 2.5
    with torch.no_grad():
        o1 = bp_reload(qldpc58.hz_csr, syn, llr)
        o2 = bp_reload(hz_perm, syn[:, torch.tensor(inv_c, device=dev)], llr[:, torch.tensor(inv_v, device=dev)])
        perm_err = float(torch.max(torch.abs(o2 - o1[:, torch.tensor(inv_v, device=dev)])).item())
    assert perm_err < 1e-13

# =============================================================================
# 4. sindy_training_generator.py — Amortized AI Poincare & CEGAR 1L-on-2L Pruner
# =============================================================================

def test_sindy_amortized_poincare_and_cegar_pruner(tmp_path: Path) -> None:
    from intertwiner.blackboard_controller import CounterexampleRow
    from intertwiner.off_blackboard_store import LocalArtifactStore
    from intertwiner.sindy_training_generator import (
        AmortizedAIPoincareEstimator,
        SINDyPrunerNet,
        SINDyTrajectoryGenerator,
        train_sindy_and_amortized_poincare,
    )
    from intertwiner.training_generators_base import ContentAddressedCheckpointStore

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_store = ContentAddressedCheckpointStore(tmp_path / "sindy_ckpts")
    blob_store = LocalArtifactStore(tmp_path / "sindy_blobs")

    gen = SINDyTrajectoryGenerator(n_points=72, seed=42, device=dev)
    s_blob = gen.generate_family_sample("coupled_sm_rg_2loop_7d", noise_level=1e-4)
    blob_store.put_jet_trajectories(s_blob.to_jet_samples(noisy=False))

    ing = gen.ingest_feedback(
        counterexamples=[
            CounterexampleRow(
                feedback_id=21, target_hash="f" * 64, target_producer="jet_sindy",
                violation_code="LEAN4_PROOF_REJECTED", witness={},
            )
        ],
        blob_store=blob_store,
    )
    assert ing["negatives_ingested"] == 1 and ing["positives_ingested"] == 1

    p_net, s_net, stats = train_sindy_and_amortized_poincare(
        gen, steps=55, batch_size=9, checkpoint_store=ckpt_store
    )
    assert stats["final_dim_mae"] < 0.30
    assert stats["final_inv_acc"] >= 0.85
    assert set(stats["manifests"].keys()) == {"amortized_poincare", "sindy_pruner"}

    # Verify SHA-256 reload
    p_reload = AmortizedAIPoincareEstimator()
    s_reload = SINDyPrunerNet()
    ckpt_store.load_into(p_reload, stats["manifests"]["amortized_poincare"].checkpoint_hash, device=dev, verify_hash=True)
    ckpt_store.load_into(s_reload, stats["manifests"]["sindy_pruner"].checkpoint_hash, device=dev, verify_hash=True)

    # Held-out intrinsic dimension & sharp CEGAR 1L-exact vs 1L-on-2L-approximate check
    eval_gen = SINDyTrajectoryGenerator(n_points=72, seed=777, device=dev)
    for fam, expected_d in [("euler_rigid_3d", 1), ("iso_anharm_6d", 2), ("henon_heiles_4d", 3)]:
        tr = eval_gen.generate_family_sample(fam, noise_level=1e-3)  # type: ignore[arg-type]
        est = p_reload.estimate_trajectory_manifold(tr.X_noisy, device=dev)
        assert est["intrinsic_dim_rounded"] == expected_d
        assert est["denoise_mse_ratio"] < 0.95

    tr_1l = eval_gen.generate_family_sample("sm_rg_1loop_3d", noise_level=3e-4)
    tr_2l = eval_gen.generate_family_sample("sm_rg_2loop_3d", noise_level=1e-4)
    p_exact = float(s_reload.predict_invariant_exact_prob(tr_1l.invariant_items[0].features)[0])
    p_cegar = float(s_reload.predict_invariant_exact_prob(tr_2l.invariant_items[0].features)[0])
    assert p_exact > 0.70 and p_cegar < 0.30, (p_exact, p_cegar)

# =============================================================================
# 5. cli.py — End-to-End `intertwiner train all --json` & `--resume` Verification
# =============================================================================

def test_cli_train_all_and_resume_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from intertwiner.cli import main as cli_main
    from intertwiner.training_generators_base import ContentAddressedCheckpointStore

    ckpt_dir = tmp_path / "cli_ckpts"

    # Run `intertwiner train all` with fast smoke budgets and JSON output
    cli_main([
        "train",
        "all",
        "--ckpt-dir", str(ckpt_dir),
        "--steps", "4",
        "--batch-size", "4",
        "--device", "cpu",
        "--json",
    ])
    captured = capsys.readouterr()
    report = json.loads(captured.out)

    assert report["target"] == "all"
    assert set(report["results"].keys()) == {"clifford", "yukawa", "su2_gnn", "qec_bp", "sindy"}

    cstore = ContentAddressedCheckpointStore(ckpt_dir)
    for fam in ("clifford_feasibility", "su2_simplicial_rg", "qec_tanner_neural_bp", "amortized_ai_poincare", "sindy_cegar_pruner"):
        assert cstore.get_latest_hash(fam) is not None, f"Missing latest pointer for {fam}"

    # Verify `--resume` loads the existing checkpoint cleanly on a single target
    cli_main([
        "train",
        "sindy",
        "--ckpt-dir", str(ckpt_dir),
        "--steps", "3",
        "--batch-size", "4",
        "--device", "cpu",
        "--resume",
        "--json",
    ])
    resumed = json.loads(capsys.readouterr().out)
    assert resumed["target"] == "sindy"
    assert "amortized_poincare" in resumed["results"]["sindy"]["manifests"]


def test_cli_resume_skips_legacy_clifford_feasibility_checkpoint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:

    from intertwiner.cli import main as cli_main
    from intertwiner.training_generators_base import ContentAddressedCheckpointStore

    class _LegacyFeasNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(10, 32, dtype=torch.float64),
                nn.SiLU(),
                nn.Linear(32, 32, dtype=torch.float64),
                nn.SiLU(),
                nn.Linear(32, 1, dtype=torch.float64),
            )

    ckpt_dir = tmp_path / "ckpts_legacy"
    cstore = ContentAddressedCheckpointStore(ckpt_dir)
    legacy_man = cstore.save(
        _LegacyFeasNet(),
        model_family="clifford_feasibility",
        producer_module="clifford_gatr",
        step=5,
        metrics={"accuracy": 0.5},
        arch_config={"in_dim": 10, "hidden_dim": 32},
    )

    cli_main([
        "train",
        "clifford",
        "--ckpt-dir", str(ckpt_dir),
        "--steps", "3",
        "--batch-size", "4",
        "--device", "cpu",
        "--resume",
        "--json",
    ])
    out = json.loads(capsys.readouterr().out)
    assert "feasibility" in out["results"]["clifford"]["manifests"]

    new_hash = cstore.get_latest_hash("clifford_feasibility")
    assert new_hash is not None and new_hash != legacy_man.checkpoint_hash
    new_meta = cstore.load_metadata(new_hash)
    assert new_meta["arch_config"].get("use_layernorm") is True

# =============================================================================
# 6. Optional Live PostgreSQL Counterexample Replay Claim Test (--run-live)
# =============================================================================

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

