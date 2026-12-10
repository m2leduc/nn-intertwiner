from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from intertwiner.blackboard_controller import CounterexampleRow
from intertwiner.jet_sindy_poincare import (
    JetDataset,
    discover_unnamed_invariants,
    estimate_betti_numbers,
    estimate_intrinsic_dimension_ai_poincare,
    estimate_koopman_eigenvalues_edmd,
    pack_jet_trajectories,
)
from intertwiner.off_blackboard_store import LocalArtifactStore
from intertwiner.rg_beta_generator import JetSpaceSample
from intertwiner.sindy_training_generator import (
    AmortizedAIPoincareEstimator,
    SINDyPrunerNet,
    SINDyTrajectoryGenerator,
    train_sindy_and_amortized_poincare,
)
from intertwiner.training_generators_base import ContentAddressedCheckpointStore


def test_sindy_amortized_poincare_and_cegar_pruner(tmp_path: Path) -> None:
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

    _, _, stats = train_sindy_and_amortized_poincare(
        gen, steps=55, batch_size=9, checkpoint_store=ckpt_store
    )
    assert stats["final_dim_mae"] < 0.30
    assert stats["final_inv_acc"] >= 0.85
    assert set(stats["manifests"].keys()) == {"amortized_poincare", "sindy_pruner"}

    p_reload = AmortizedAIPoincareEstimator()
    s_reload = SINDyPrunerNet()
    ckpt_store.load_into(p_reload, stats["manifests"]["amortized_poincare"].checkpoint_hash, device=dev, verify_hash=True)
    ckpt_store.load_into(s_reload, stats["manifests"]["sindy_pruner"].checkpoint_hash, device=dev, verify_hash=True)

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


def test_jet_sindy_single_monomial_koopman_and_f2_betti1() -> None:
    t = np.linspace(0.0, 1.0, 30)
    trajs: list[list[JetSpaceSample]] = []
    for c0, c1 in [(0.5, 1.0), (1.2, 0.7), (2.0, -0.5)]:
        samples: list[JetSpaceSample] = []
        for ti in t:
            x1_val = float(c1 * math.exp(float(ti)))
            samples.append(
                JetSpaceSample(
                    scale_log_mu=float(ti),
                    jet_order=1,
                    jets={"x0": [float(c0), 0.0], "x1": [x1_val, x1_val]},
                )
            )
        trajs.append(samples)
    ds = pack_jet_trajectories(trajs, symbol_order=["x0", "x1"])
    invs = discover_unnamed_invariants(ds, max_poly_degree=1, include_inverse_couplings=False)
    assert len(invs) == 1
    assert invs[0].max_drift_dh_dt < 1e-8

    t_fwd = np.linspace(0.0, 2.0, 40)
    x_fwd = np.column_stack([np.exp(-0.5 * t_fwd), np.exp(-1.5 * t_fwd)])
    modes_fwd = estimate_koopman_eigenvalues_edmd(t_fwd, x_fwd, obs_degree=1)
    modes_rev = estimate_koopman_eigenvalues_edmd(t_fwd[::-1], x_fwd[::-1], obs_degree=1)
    assert any(
        math.isclose(re, -0.5, rel_tol=0.0, abs_tol=1e-3) and math.isclose(im, 0.0, rel_tol=0.0, abs_tol=1e-3)
        for re, im in modes_fwd
    )
    assert any(
        math.isclose(re, -0.5, rel_tol=0.0, abs_tol=1e-3) and math.isclose(im, 0.0, rel_tol=0.0, abs_tol=1e-3)
        for re, im in modes_rev
    )

    angles = np.linspace(0.0, 2.0 * math.pi, 40, endpoint=False)
    s1_pts = np.column_stack([np.cos(angles), np.sin(angles)])
    assert estimate_betti_numbers(s1_pts, max_points=60)[:2] == [1, 1]

    k8_pts = np.eye(8, dtype=np.float64)
    assert estimate_betti_numbers(k8_pts, max_points=60)[:2] == [1, 0]


def test_sindy_multiscale_and_nonuniform_edmd() -> None:
    t = np.linspace(0.0, 10.0, 120)
    X_fp = np.column_stack([np.sin(t), -1e7 * np.cos(t)])
    dX_fp = np.column_stack([np.cos(t), 1e7 * np.sin(t)])
    assert (
        discover_unnamed_invariants(
            JetDataset(("x1", "x2"), 1, (t,), (X_fp,), (dX_fp,), X_fp, dX_fp),
            max_poly_degree=1,
            include_inverse_couplings=False,
        )
        == []
    )

    X_tr = np.column_stack([1e8 * np.sin(t), -np.sin(t)])
    dX_tr = np.column_stack([1e8 * np.cos(t), -np.cos(t)])
    invs_tr = discover_unnamed_invariants(
        JetDataset(("x1", "x2"), 1, (t,), (X_tr,), (dX_tr,), X_tr, dX_tr),
        max_poly_degree=1,
        include_inverse_couplings=False,
    )
    assert len(invs_tr) == 1 and invs_tr[0].max_drift_dh_dt < 1e-6

    t_ms = np.linspace(0.0, 5.0, 60)
    X_ms = np.column_stack([np.sin(t_ms), -1e8 * np.sin(t_ms)])
    dX_ms = np.column_stack([np.cos(t_ms), -1e8 * np.cos(t_ms)])
    invs_ms = discover_unnamed_invariants(
        JetDataset(("x1", "x2"), 1, (t_ms,), (X_ms,), (dX_ms,), X_ms, dX_ms),
        max_poly_degree=1,
        include_inverse_couplings=False,
    )
    assert len(invs_ms) == 1 and invs_ms[0].max_drift_dh_dt < 1e-6

    assert (
        estimate_intrinsic_dimension_ai_poincare(X_tr, train_steps=0, n_probes=1, n_sweep=0).ambient_dim
        == 2
    )

    t_nu = np.cumsum(np.concatenate([[0.0], np.linspace(0.05, 0.25, 59)]))
    eigs = estimate_koopman_eigenvalues_edmd(
        t_nu, np.column_stack([np.cos(t_nu), np.sin(t_nu)]), obs_degree=1
    )
    assert any(math.isclose(abs(im), 1.0, rel_tol=0.0, abs_tol=0.05) for _, im in eigs)


def test_sindy_generator_families_and_poincare_denoiser_guards(tmp_path: Path) -> None:
    gen = SINDyTrajectoryGenerator(n_points=72, seed=42)
    for fam in ("henon_heiles_4d", "osc_incomm_6d"):
        tr = gen.generate_family_sample(fam, noise_level=0.0)
        assert tr.invariant_items[0].is_exact and tr.invariant_items[0].max_rel_drift < 1e-3

    assert (
        gen.format_counterexample(
            CounterexampleRow(
                feedback_id=1,
                target_hash="a" * 64,
                target_producer="jet_sindy",
                violation_code="INVARIANT_DRIFT_EXCEEDED",
                witness={"invariant_features": [1.0, float("nan")]},
            )
        )
        is None
    )

    p_net = AmortizedAIPoincareEstimator()
    x_req = torch.randn(16, 8, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor(
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64
    ).expand_as(x_req)
    p_net.denoise(
        x_req * mask,
        mask,
        torch.full((16, 1), -2.0, dtype=torch.float64),
        torch.zeros(16, 32, dtype=torch.float64),
    ).sum().backward()
    assert x_req.grad is not None and torch.isfinite(x_req.grad).all()

    _, _, stats0 = train_sindy_and_amortized_poincare(gen, steps=0, batch_size=2)
    assert math.isfinite(stats0["final_dim_mae"]) and math.isfinite(stats0["final_denoise_loss"])

    with pytest.raises(ValueError, match="non-finite values"):
        pack_jet_trajectories([[JetSpaceSample(scale_log_mu=0.0, jet_order=1, jets={"x": [float("nan"), 0.0]})]])

    s_gen = SINDyTrajectoryGenerator(n_points=40, device=torch.device("cpu"))
    tr2 = s_gen.generate_family_sample("sm_rg_2loop_3d", noise_level=1e-4)
    assert len(tr2.term_items) > 0 and any(it.is_true_term for it in tr2.term_items)
    bs = LocalArtifactStore(tmp_path / "jets11")
    syms11 = ("a_1", "a_2", "a_3", "a_lam", "a_t", "a_b", "a_tau", "a_nu", "tr_HuHd", "jarlskog_det_im", "sum_mnu_sq_ev2")
    seg = [JetSpaceSample(scale_log_mu=float(i), jet_order=1, jets={k: [0.01, -0.001] for k in syms11}) for i in range(15)]
    bs.put_jet_trajectories([seg, seg])
    assert s_gen.ingest_verified_blobs(bs) == 2

    # Blobs without true_intrinsic_dim metadata must decode with true_intrinsic_dim=0 (unlabeled), not 1
    pos_sample = s_gen.decode_positive_replay(s_gen.replay.sample_positives(1)[0])
    assert pos_sample.true_intrinsic_dim == 0

    # steps=0 must not overwrite latest checkpoint pointer
    from intertwiner.training_generators_base import ContentAddressedCheckpointStore

    cstore0 = ContentAddressedCheckpointStore(tmp_path / "ckpt_steps0")
    _, _, stats_zero = train_sindy_and_amortized_poincare(
        s_gen, steps=0, batch_size=2, checkpoint_store=cstore0
    )
    assert stats_zero["manifests"] == {}
    assert cstore0.get_latest_hash("amortized_ai_poincare") is None
