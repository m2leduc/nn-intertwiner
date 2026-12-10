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


def test_jet_sindy_pass6_betti_stlsq_symmetries_poincare_lyapunov_edmd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import intertwiner.jet_sindy_poincare.diagnostics as diag_mod
    from intertwiner.jet_sindy_poincare import (
        analyze_jet_trajectories,
        discover_symmetries_and_structure_constants,
        estimate_lyapunov_spectrum,
        fit_jet_sindy,
        float_to_rational_safe,
    )

    # 1. estimate_betti_numbers: deterministic length-2 schema & median/IQR beta_0 in ripser mode
    angles = np.linspace(0.0, 2.0 * math.pi, 40, endpoint=False)
    s1_pts = np.column_stack([np.cos(angles), np.sin(angles)])
    betti_np = estimate_betti_numbers(s1_pts, max_points=60, backend="numpy")
    assert betti_np == [1, 1] and len(betti_np) == 2

    # 10 clusters -> 9 inter-cluster H_0 bars out of 99 finite bars (>5%), 1 infinite bar
    h0_dgm = np.vstack(
        [
            np.column_stack([np.zeros(90), np.full(90, 0.1)]),
            np.column_stack([np.zeros(9), np.full(9, 3.0)]),
            np.array([[0.0, np.inf]]),
        ]
    )
    h1_dgm = np.array([[0.2, 1.5]], dtype=np.float64)
    monkeypatch.setattr(
        diag_mod,
        "_ripser_fn",
        lambda _z, maxdim=1: {"dgms": [h0_dgm, h1_dgm][: maxdim + 1]},
    )
    betti_rip = estimate_betti_numbers(s1_pts, max_points=60, backend="ripser")
    assert betti_rip == [10, 1] and len(betti_rip) == 2

    # 2. float_to_rational_safe & fit_jet_sindy preserve small physical couplings (< 1e-7)
    r_small = float_to_rational_safe(3.1415926e-8, strict_tol=1e-9, max_denom=10**4)
    assert not r_small.is_zero()
    assert float(r_small.to_fraction()) == pytest.approx(3.1415926e-8, rel=1e-3, abs=0.0)

    t_sm = np.linspace(0.0, 2.0, 50)
    trajs_small: list[list[JetSpaceSample]] = []
    for x0_0, x1_0 in [(0.4, 1.0), (0.8, 2.5), (1.3, 0.6)]:
        seq: list[JetSpaceSample] = []
        for ti in t_sm:
            # dx0/dt = -2 * x0^2, dx1/dt = 1e-8 * x1
            x0_t = x0_0 / (1.0 + 2.0 * x0_0 * float(ti))
            x1_t = x1_0 * math.exp(1e-8 * float(ti))
            seq.append(
                JetSpaceSample(
                    scale_log_mu=float(ti),
                    jet_order=1,
                    jets={
                        "x0": [x0_t, -2.0 * (x0_t ** 2)],
                        "x1": [x1_t, 1e-8 * x1_t],
                    },
                )
            )
        trajs_small.append(seq)
    ds_small = pack_jet_trajectories(trajs_small, symbol_order=["x0", "x1"])
    sf_small = fit_jet_sindy(ds_small, poly_degree=2, threshold=1e-3)
    assert sf_small.residual_l2 < 1e-6
    x1_term_idx = next(i for i, term in enumerate(sf_small.terms) if term.exponents == (0, 1))
    assert sf_small.coefficients[1, x1_term_idx] == pytest.approx(1e-8, rel=1e-3, abs=0.0)
    assert not (sf_small.vector_field_asts["x1"].op == "rat" and sf_small.vector_field_asts["x1"].value.is_zero())

    # 4. Multi-scale symmetry discovery row scaling rejects generators violating small-scale [L, F]^1 = 0
    rng = np.random.default_rng(123)
    X_ms = np.column_stack([rng.uniform(0.5, 2.0, 80), rng.uniform(0.5e-5, 2.0e-5, 80)])
    F_ms = np.column_stack([X_ms[:, 0], 2.0 * X_ms[:, 1]])
    ds_ms = JetDataset(("x0", "x1"), 1, (np.linspace(0.0, 1.0, 80),), (X_ms,), (F_ms,), X_ms, F_ms)
    sf_ms = fit_jet_sindy(ds_ms, poly_degree=1, threshold=1e-3)
    gens_ms, sc_ms = discover_symmetries_and_structure_constants(ds_ms, sf_ms, max_sym_degree=1)
    assert len(gens_ms) == 2  # Exactly the two scaling symmetries x0 d/dx0 and x1 d/dx1
    assert sc_ms == {}  # Abelian 2D scaling algebra closes with empty dict
    assert all(g.commutator_residual_inf < 1e-10 for g in gens_ms)

    # 5. discover_unnamed_invariants(max_invariants=0) & analyze_jet_trajectories respects gap==0
    assert discover_unnamed_invariants(ds_small, max_poly_degree=2, max_invariants=0) == []
    monkeypatch.setattr(
        diag_mod,
        "estimate_intrinsic_dimension_ai_poincare",
        lambda X, **_kw: diag_mod.AIPoincareResult(
            ambient_dim=X.shape[1],
            intrinsic_dim_est=float(X.shape[1]),
            invariant_count_gap=0,
            noise_scale_plateau=(0.01, 0.1),
            sweep_L=[0.01, 0.1],
            sweep_dim_soft=[float(X.shape[1]), float(X.shape[1])],
            sweep_dim_hard=[X.shape[1], X.shape[1]],
        ),
    )
    art_gap0 = analyze_jet_trajectories(trajs_small, symbol_order=["x0", "x1"], sindy_poly_degree=2)
    assert art_gap0.spec.invariant_count_gap == 0
    assert art_gap0.spec.conserved_invariants == []

    # 6. AI Poincare log_grid never inverts for narrow log10_L_range and rejects lo >= hi
    narrow_res = estimate_intrinsic_dimension_ai_poincare(
        s1_pts, train_steps=40, log10_L_range=(-0.5, -0.4), n_sweep=5, seed=7
    )
    assert all(
        narrow_res.sweep_L[i] < narrow_res.sweep_L[i + 1]
        for i in range(len(narrow_res.sweep_L) - 1)
    )
    with pytest.raises(ValueError, match="lo < hi"):
        estimate_intrinsic_dimension_ai_poincare(s1_pts, log10_L_range=(-0.4, -0.5))

    # Short 1D helix in R^3 (M=36) does not collapse to d_est == 0 via memorization
    th36 = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
    helix36 = np.column_stack([np.cos(th36), np.sin(th36), 0.25 * np.cos(2.0 * th36)])
    res36 = estimate_intrinsic_dimension_ai_poincare(helix36, train_steps=1500, seed=42)
    assert 0.6 <= res36.intrinsic_dim_est <= 1.6

    # 7. estimate_lyapunov_spectrum: monotonic validation & stiff segment A-stability
    t_stiff = np.linspace(0.0, 2.0, 21)  # dt = 0.1; |dt| * ||J|| = 10 >> 2 (unstable for RK2)
    X_stiff = np.column_stack([np.exp(-100.0 * t_stiff) + 0.1, np.exp(-2.0 * t_stiff) + 0.1])
    F_stiff = np.column_stack([-100.0 * (X_stiff[:, 0] - 0.1), -2.0 * (X_stiff[:, 1] - 0.1)])
    ds_stiff = JetDataset(("u", "v"), 1, (t_stiff,), (X_stiff,), (F_stiff,), X_stiff, F_stiff)
    sf_stiff = fit_jet_sindy(ds_stiff, poly_degree=1, threshold=1e-3)
    lyap_stiff = estimate_lyapunov_spectrum(t_stiff, X_stiff, sf_stiff)
    np.testing.assert_allclose(lyap_stiff, [-2.0, -100.0], rtol=1e-3, atol=1e-2)

    t_nonmono = np.array([0.0, 0.5, 0.2, 0.8, 1.0, 1.2], dtype=np.float64)
    with pytest.raises(ValueError, match="monotonic time array"):
        estimate_lyapunov_spectrum(t_nonmono, X_stiff[:6], sf_stiff)

    # 8. estimate_koopman_eigenvalues_edmd: monotonic guard, underdetermined adaptation & Nyquist filter
    with pytest.raises(ValueError, match="monotonic time array"):
        estimate_koopman_eigenvalues_edmd(t_nonmono, X_stiff[:6], obs_degree=1)

    t_short = np.linspace(0.0, 1.9, 20)  # T-1=19 < comb(7+2,2)=36 -> adapts obs_degree=2 to 1
    x_short = np.column_stack(
        [np.exp(-0.3 * t_short), np.cos(t_short), np.sin(t_short)]
        + [np.exp(-(0.5 + 0.2 * k) * t_short) for k in range(4)]
    )
    eigs_short = estimate_koopman_eigenvalues_edmd(t_short, x_short, obs_degree=2)
    nyq_im = math.pi / float(t_short[1] - t_short[0])
    assert len(eigs_short) > 0
    assert all(abs(im) < nyq_im - 1e-3 for _, im in eigs_short)

    # 9. pack_jet_trajectories rejects any empty trajectory & analyze_jet_trajectories checks manifold_traj_index
    with pytest.raises(ValueError, match="Trajectory at index 1 is empty"):
        pack_jet_trajectories([trajs_small[0], []])
    with pytest.raises(ValueError, match="manifold_traj_index=5 out of range"):
        analyze_jet_trajectories([trajs_small[0]], manifold_traj_index=5)
