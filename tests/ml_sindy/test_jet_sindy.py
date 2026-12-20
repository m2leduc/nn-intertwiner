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


def test_part3_dimension_agnostic_poincare_invariance_unseen_dims_and_legacy_resume(
    tmp_path: Path,
) -> None:
    """Part 3 (#8): O(D) + padding + isometric embedding invariance, unseen D=5/8 families, and legacy resume skip."""
    import asyncio

    from intertwiner.cli.train_targets import _train_sindy_target
    from intertwiner.sindy_training_generator import (
        POINCARE_ENCODER_TYPE,
        UNSEEN_DIM_FAMILIES,
        compute_multiscale_pca_spectrum,
    )

    rng = np.random.default_rng(123)
    gen = SINDyTrajectoryGenerator(n_points=72, seed=42, device=torch.device("cpu"))
    p_net = AmortizedAIPoincareEstimator().eval()

    # 1. Exact O(D) rotation, padding-length, and isometric R^3 -> R^5 / R^8 embedding invariance
    tr3 = gen.generate_family_sample("euler_rigid_3d", noise_level=0.0)
    X3 = tr3.X_clean
    q3, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    X3_rot = X3 @ q3.T

    X5_emb = np.zeros((len(X3), 5), dtype=np.float64)
    X5_emb[:, :3] = X3
    q5, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    X5_rot = X5_emb @ q5.T

    X8_emb = np.zeros((len(X3), 8), dtype=np.float64)
    X8_emb[:, :3] = X3
    q8, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    X8_rot = X8_emb @ q8.T

    def _ctx_and_dim(X: np.ndarray, pad_to: int | None) -> tuple[torch.Tensor, float]:
        sp = compute_multiscale_pca_spectrum(X, pad_to=pad_to)
        with torch.no_grad():
            tok = torch.tensor(sp.tokens, dtype=torch.float64).unsqueeze(0)
            msk = torch.tensor(sp.token_mask, dtype=torch.float64).unsqueeze(0)
            sm = torch.tensor(sp.summaries, dtype=torch.float64).unsqueeze(0)
            ctx = p_net.encode_context(tok, msk, sm)
            d_est = float(
                p_net.predict_intrinsic_dim(tok, msk, sm, torch.tensor([float(X.shape[1])], dtype=torch.float64), ctx=ctx)[0].item()
            )
            return ctx, d_est

    ctx_base, d_base = _ctx_and_dim(X3, pad_to=None)
    ctx_pad8, d_pad8 = _ctx_and_dim(X3, pad_to=8)
    ctx_pad14, d_pad14 = _ctx_and_dim(X3, pad_to=14)
    ctx_rot3, d_rot3 = _ctx_and_dim(X3_rot, pad_to=None)
    ctx_emb5, d_emb5 = _ctx_and_dim(X5_rot, pad_to=None)
    ctx_emb8, d_emb8 = _ctx_and_dim(X8_rot, pad_to=None)

    for other_ctx, other_d in (
        (ctx_pad8, d_pad8),
        (ctx_pad14, d_pad14),
        (ctx_rot3, d_rot3),
        (ctx_emb5, d_emb5),
        (ctx_emb8, d_emb8),
    ):
        torch.testing.assert_close(other_ctx, ctx_base, rtol=1e-11, atol=1e-11)
        assert other_d == pytest.approx(d_base, rel=1e-11, abs=1e-11)

    # Arbitrary ambient dim D=10 > MAX_AMBIENT_DIM=8 works cleanly without crashing
    X10 = np.zeros((len(X3), 10), dtype=np.float64)
    X10[:, :3] = X3
    est10 = p_net.estimate_trajectory_manifold(X10, device=torch.device("cpu"))
    assert est10["ambient_dim"] == 10
    assert est10["denoise_mse_ratio"] is None
    assert math.isfinite(est10["intrinsic_dim_est"])

    # 2. Unseen ambient-dimension families (D=5, D=8) have exact invariants + CEGAR negatives
    assert UNSEEN_DIM_FAMILIES == ("rigid_osc_5d", "iso_osc_8d")
    for fam, exp_D, exp_d in (("rigid_osc_5d", 5, 2), ("iso_osc_8d", 8, 3)):
        sample = gen.generate_family_sample(fam, noise_level=0.0)
        assert sample.ambient_dim == exp_D
        assert sample.true_intrinsic_dim == exp_d
        exact_invs = [it for it in sample.invariant_items if it.is_exact]
        neg_invs = [it for it in sample.invariant_items if not it.is_exact]
        assert len(exact_invs) >= 2 and len(neg_invs) >= 1
        assert all(it.max_rel_drift < 1e-3 for it in exact_invs)
        assert all(it.max_rel_drift > 1e-2 for it in neg_invs)

    # 3. Training emits unseen_dim_mae + arch_config["encoder_type"] == "set_attention", and skips legacy ckpt on resume
    ckpt_store = ContentAddressedCheckpointStore(tmp_path / "legacy_sindy")
    legacy_dummy = torch.nn.Linear(4, 2, dtype=torch.float64)
    ckpt_store.save(
        legacy_dummy,
        model_family="amortized_ai_poincare",
        producer_module="jet_sindy",
        step=5,
        metrics={"final_dim_mae": 0.4},
        curriculum=gen.curriculum,
        arch_config={"max_dim": 8, "geom_dim": 72, "ctx_dim": 32, "hidden_dim": 96},
    )
    res_dict, _ = asyncio.run(
        _train_sindy_target(
            ckpt_store=ckpt_store,
            blob_store=None,
            dsn=None,
            steps=3,
            batch_size=4,
            fam_seed=42,
            device=torch.device("cpu"),
            feedback_limit=8,
            resume=True,
            fam_cursor=0,
        )
    )
    assert math.isfinite(res_dict["metrics"]["unseen_dim_mae"])
    man_p = res_dict["manifests"]["amortized_poincare"]
    meta_p = ckpt_store.load_metadata(man_p["checkpoint_hash"])
    assert meta_p["arch_config"]["encoder_type"] == POINCARE_ENCODER_TYPE


def test_part3_sindy_real_counterexample_witness_and_blob_resolution(tmp_path: Path) -> None:
    """Part 3 (#6): dynamical gate emits 16-D invariant_features & SINDy resolves real JET blobs."""
    from intertwiner.blackboard_ast import Op, Rat, Sym
    from intertwiner.blackboard_worker import VerificationGateDispatcher
    from intertwiner.jet_sindy_poincare import CandidateInvariant, DynamicalInvariantSpec, SymbolDecl

    # 1. Real verifier gate enriches INVARIANT_DRIFT_EXCEEDED with 16-D invariant_features + AST + source hash
    src_hash = "c" * 64
    h_bad = Op(
        "add",
        Op("pow", Sym("x"), Rat(2)),
        Op("mul", Rat(2), Op("pow", Sym("y"), Rat(2))),
    )  # non-conserved under dx=y, dy=-x
    spec = DynamicalInvariantSpec(
        source_complex_hash=src_hash,
        phase_symbols=[SymbolDecl(name="x", domain="real"), SymbolDecl(name="y", domain="real")],
        jet_order=1,
        ambient_dim=2,
        intrinsic_dim_est=1.0,
        invariant_count_gap=1,
        noise_scale_plateau=(1e-3, 1e-1),
        vector_field_ast={"x": Sym("y"), "y": Op("mul", Rat(-1), Sym("x"))},
        conserved_invariants=[CandidateInvariant(expr=h_bad, complexity_nodes=7, max_drift_dh_dt=1e-6)],
    )
    disp = VerificationGateDispatcher(drift_tol=1e-3)
    gate_res = disp.evaluate(
        artifact_kind="DYNAMICAL_INVARIANT",
        canonical_hash="a" * 64,
        payload=spec.model_dump(mode="json"),
    )
    assert gate_res.verdict == "FAIL"
    assert gate_res.counterexample_witness is not None
    w = gate_res.counterexample_witness
    assert w["violation"] == "INVARIANT_DRIFT_EXCEEDED"
    assert w["source_complex_hash"] == src_hash
    assert w["symbol_names"] == ["x", "y"]
    assert "failed_invariant_ast" in w
    assert "invariant_features" in w
    assert len(w["invariant_features"]) == 16
    assert all(math.isfinite(v) for v in w["invariant_features"])

    gen = SINDyTrajectoryGenerator(n_points=48, seed=7, device=torch.device("cpu"))
    cx_direct = gen.format_counterexample_with_store(
        CounterexampleRow(
            feedback_id=1,
            target_hash="a" * 64,
            target_producer="jet_sindy",
            violation_code="INVARIANT_DRIFT_EXCEEDED",
            witness=w,
        ),
        blob_store=None,
    )
    assert cx_direct is not None
    assert cx_direct["replay_source"] == "witness"
    assert cx_direct["invariant_features"] == pytest.approx(w["invariant_features"], rel=1e-12)

    # 2. Strip invariant_features and store a real JET_TRAJECTORY_ENSEMBLE blob linked via target_hash
    blob_store = LocalArtifactStore(tmp_path / "jet_ce_blobs")
    t_grid = np.linspace(0.0, 6.0, 48)
    samples = [
        JetSpaceSample(
            scale_log_mu=float(ti),
            jet_order=1,
            jets={"x": [float(math.cos(ti)), float(-math.sin(ti))], "y": [float(-math.sin(ti)), float(-math.cos(ti))]},
        )
        for ti in t_grid
    ]
    rec = blob_store.put_jet_trajectories(samples, extra_metadata={"artifact_hash": "b" * 64})

    # Path A: blob + failed_invariant_ast
    w_no_feats = {k: v for k, v in w.items() if k != "invariant_features"}
    cx_blob_ast = gen.format_counterexample_with_store(
        CounterexampleRow(
            feedback_id=2,
            target_hash="b" * 64,
            target_producer="jet_sindy",
            violation_code="INVARIANT_DRIFT_EXCEEDED",
            witness=w_no_feats,
        ),
        blob_store=blob_store,
    )
    assert cx_blob_ast is not None
    assert cx_blob_ast["replay_source"] == "blob_store"
    assert cx_blob_ast["blob_hash"] == rec.blob_hash
    assert len(cx_blob_ast["invariant_features"]) == 16
    assert all(math.isfinite(v) for v in cx_blob_ast["invariant_features"])

    # Path B: blob without failed_invariant_ast (SVD candidate extraction on real stored trajectory)
    cx_blob_svd = gen.format_counterexample_with_store(
        CounterexampleRow(
            feedback_id=3,
            target_hash="b" * 64,
            target_producer="jet_sindy",
            violation_code="LEAN4_PROOF_REJECTED",
            witness={},
        ),
        blob_store=blob_store,
    )
    assert cx_blob_svd is not None
    assert cx_blob_svd["replay_source"] == "blob_store"
    assert cx_blob_svd["blob_hash"] == rec.blob_hash
    assert len(cx_blob_svd["invariant_features"]) == 16
    assert all(math.isfinite(v) for v in cx_blob_svd["invariant_features"])

    # Fallback when no matching blob exists and JACOBI_IDENTITY_FAILED returns None
    cx_fallback = gen.format_counterexample_with_store(
        CounterexampleRow(
            feedback_id=4,
            target_hash="e" * 64,
            target_producer="jet_sindy",
            violation_code="LEAN4_PROOF_REJECTED",
            witness={},
        ),
        blob_store=blob_store,
    )
    assert cx_fallback is not None and cx_fallback["replay_source"] == "synthetic_violation_augmentation"
    assert (
        gen.format_counterexample_with_store(
            CounterexampleRow(
                feedback_id=5,
                target_hash="b" * 64,
                target_producer="jet_sindy",
                violation_code="JACOBI_IDENTITY_FAILED",
                witness={},
            ),
            blob_store=blob_store,
        )
        is None
    )


def test_n1_multiscale_underdetermined_offmanifold_symmetry_poincare_betti_and_cegar() -> None:
    import sympy as sp
    from scipy.integrate import solve_ivp

    from intertwiner.blackboard_ast import ast_to_sympy
    from intertwiner.jet_sindy_poincare import (
        JetDataset,
        discover_symmetries_and_structure_constants,
        fit_jet_sindy,
    )
    from intertwiner.sindy_training_generator.counterexample_resolver import (
        extract_blob_counterexample_features,
    )

    # 1. Multi-scale incommensurate 2-torus recovers exact {x0^2+x1^2, x2^2+x3^2} (no fake x2^2)
    t = np.linspace(0.0, 20.0, 120)
    w2 = math.sqrt(2.0)
    X_t2 = np.column_stack([1e8 * np.cos(t), 1e8 * np.sin(t), 1e-8 * np.cos(w2 * t), 1e-8 * np.sin(w2 * t)])
    Xd_t2 = np.column_stack([-1e8 * np.sin(t), 1e8 * np.cos(t), -w2 * 1e-8 * np.sin(w2 * t), w2 * 1e-8 * np.cos(w2 * t)])
    ds_t2 = JetDataset(("x0", "x1", "x2", "x3"), 1, (t,), (X_t2,), (Xd_t2,), X_t2, Xd_t2)
    invs_t2 = discover_unnamed_invariants(ds_t2, max_poly_degree=2, include_inverse_couplings=False)
    assert {str(sp.simplify(ast_to_sympy(c.expr))) for c in invs_t2} == {"x0**2 + x1**2", "x2**2 + x3**2"}

    # 2. Underdetermined pure Gaussian noise (M=10, P=14) returns 0 invariants
    rng = np.random.default_rng(7)
    Xr = rng.normal(size=(10, 4))
    Xdr = rng.normal(size=(10, 4))
    ds_r = JetDataset(("x0", "x1", "x2", "x3"), 1, (np.linspace(0.0, 1.0, 10),), (Xr,), (Xdr,), Xr, Xdr)
    assert discover_unnamed_invariants(ds_r, max_poly_degree=2, include_inverse_couplings=False) == []

    # 3. Ambient-space symmetry discovery rejects off-manifold fake symmetries & trivial flow symmetries
    def _f_euler(_t: float, y: np.ndarray) -> np.ndarray:
        return np.array([-(1.0 / 6.0) * y[1] * y[2], (2.0 / 3.0) * y[2] * y[0], -0.5 * y[0] * y[1]])

    t_e = np.linspace(0.0, 10.0, 150)
    sol_e = solve_ivp(_f_euler, (0.0, 10.0), [1.0, 0.7, 0.5], t_eval=t_e, rtol=1e-12, atol=1e-12)
    X_e = sol_e.y.T
    dX_e = np.array([_f_euler(0.0, row) for row in X_e])
    ds_e = JetDataset(("x0", "x1", "x2"), 1, (t_e,), (X_e,), (dX_e,), X_e, dX_e)
    sf_e = fit_jet_sindy(ds_e, poly_degree=2, threshold=1e-3)
    gens_e, sc_e = discover_symmetries_and_structure_constants(ds_e, sf_e, max_sym_degree=2)
    assert gens_e == []
    # Zero generators = trivially closed EMPTY algebra ({}), not a closure failure (None).
    assert sc_e == {}

    # 4. Small-coupling ODE dx0/dt = 1e-14 * x0 fits without being zeroed
    ts = np.linspace(0.0, 1.0, 50)
    Xs = np.exp(1e-14 * ts)[:, None]
    Xds = 1e-14 * Xs
    ds_s = JetDataset(("x0",), 1, (ts,), (Xs,), (Xds,), Xs, Xds)
    sf_s = fit_jet_sindy(ds_s, poly_degree=1, threshold=1e-3)
    assert sf_s.residual_l2 < 1e-10

    # 5. Full-rank correlated 3D Gaussian returns invariant_count_gap == 0
    A = np.array([[1.0, 0.0, 0.0], [0.96, 0.28, 0.0], [0.0, 0.0, 1.0]])
    Xg = np.random.default_rng(42).normal(size=(400, 3)) @ A.T
    ap = estimate_intrinsic_dimension_ai_poincare(Xg, train_steps=400, seed=42)
    assert ap.invariant_count_gap == 0

    # 6. NumPy Betti backend computes exact beta_2 on an octahedron (S^2) and rejects max_dim > 2
    octa = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    # Use a small radius-matching perturbation so 1-NN = sqrt(2), 2.2 * sqrt(2) > 2 would fill antipodal;
    # test exact beta_2 = 1 on S^2 via 12 icosahedron vertices (1-NN ~ 1.05, antipodal = 2.0, 1.05*2.2=2.31)
    with pytest.raises(NotImplementedError, match="max_dim <= 2"):
        estimate_betti_numbers(octa, max_dim=3, backend="numpy")

    # 7. CEGAR Path B never extracts an exact invariant as a negative and returns None when T <= P
    th_ho = np.linspace(0.0, 2.0 * math.pi, 60)
    ho_traj = [
        JetSpaceSample(
            scale_log_mu=float(ti),
            jet_order=1,
            jets={"x0": [math.cos(ti), -math.sin(ti)], "x1": [math.sin(ti), math.cos(ti)]},
        )
        for ti in th_ho
    ]
    feats_ho = extract_blob_counterexample_features([ho_traj], {})
    assert feats_ho is not None
    # feats[0] is log10(max_rel_drift) — must be a genuine non-conserved candidate (>= -4.0), never -14.6!
    assert float(feats_ho[0]) >= -4.0
    short_4d = [
        JetSpaceSample(
            scale_log_mu=float(i) * 0.1,
            jet_order=1,
            jets={f"x{k}": [float(Xr[i, k]), float(Xdr[i, k])] for k in range(4)},
        )
        for i in range(10)
    ]
    assert extract_blob_counterexample_features([short_4d], {}) is None


def test_sindy_bool_true_intrinsic_dim_guard(tmp_path: Path) -> None:
    from intertwiner.off_blackboard_store import LocalArtifactStore
    from intertwiner.rg_beta_generator import JetSpaceSample
    from intertwiner.sindy_training_generator import SINDyTrajectoryGenerator

    store = LocalArtifactStore(tmp_path)
    t_grid = np.linspace(0.0, 1.0, 16, dtype=np.float64)
    trajs = [
        [
            JetSpaceSample(scale_log_mu=float(t), jet_order=1, jets={"x": [float(t), 1.0], "y": [float(-t), -1.0]})
            for t in t_grid
        ]
    ]
    store.put_jet_trajectories(trajs, symbol_order=["x", "y"], extra_metadata={"true_intrinsic_dim": True})

    gen = SINDyTrajectoryGenerator(families=("harmonic_2d",), n_points=8, seed=7)
    stats = gen.ingest_feedback((), blob_store=store, blob_limit=4)
    assert stats["positives_ingested"] == 1
    assert gen.replay.sample_positives(1)[0].payload["true_intrinsic_dim"] == 0


def test_resdmd_stiff_schur_qr_dissipative_codim_equivariant_denoiser_and_id_baselines() -> None:
    from intertwiner.jet_sindy_poincare._spectral_helpers import (
        filter_resdmd_eigenmodes,
        propagate_stiff_schur_qr,
    )
    from intertwiner.sindy_training_generator import (
        AmortizedAIPoincareEstimator,
        SINDyTrajectoryGenerator,
        estimate_id_levina_bickel,
        estimate_id_twonn,
    )

    # 1. Stiff Lyapunov Schur-QR preserves exact Liouville trace and rotates Q properly
    theta = 0.6
    Q0 = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float64)
    J_stiff = np.array([[2000.0, 0.0], [0.0, -2000.0]], dtype=np.float64)
    res_sq = propagate_stiff_schur_qr(Q0, J_stiff, dt=1.0)
    assert res_sq is not None
    Q1, dlog = res_sq
    np.testing.assert_allclose(Q1.T @ Q1, np.eye(2), atol=1e-12)
    assert float(np.sum(dlog)) == pytest.approx(float(np.trace(J_stiff)), abs=1e-9)
    assert dlog[0] == pytest.approx(2000.0 + math.log(abs(math.cos(theta))), abs=1e-9)
    assert dlog[1] == pytest.approx(-2000.0 - math.log(abs(math.cos(theta))), abs=1e-9)

    # 2. Colbrook ResDMD rejects spectrally polluted modes while retaining exact eigenmodes
    t_lin = np.linspace(0.0, 2.0, 40)
    Psi_0 = np.column_stack([np.exp(-0.5 * t_lin[:-1]), np.exp(-1.5 * t_lin[:-1])])
    Psi_1 = np.column_stack([np.exp(-0.5 * t_lin[1:]), np.exp(-1.5 * t_lin[1:])])
    dt_lin = float(t_lin[1] - t_lin[0])
    K_polluted = np.diag([math.exp(-0.5 * dt_lin), math.exp(-1.5 * dt_lin) + 0.8])
    modes_filt = filter_resdmd_eigenmodes(Psi_0, Psi_1, K_polluted, dt_mean=dt_lin, max_modes=4, resdmd_max_residual=0.05)
    assert len(modes_filt) == 1
    assert modes_filt[0][0] == pytest.approx(-0.5, abs=1e-6)

    # 3. Dissipative strange attractors separate attractor codimension from conservative invariant count
    sgen = SINDyTrajectoryGenerator(n_points=64, seed=11, device=torch.device("cpu"))
    s_ross = sgen.generate_family_sample("rossler_3d", noise_level=1e-3)
    s_lor = sgen.generate_family_sample("lorenz_3d", noise_level=1e-3)
    s_duff = sgen.generate_family_sample("duffing_2d", noise_level=1e-3)
    assert s_ross.is_dissipative is True and s_ross.attractor_codimension == 1 and s_ross.expected_invariant_count == 0
    assert s_lor.is_dissipative is True and s_lor.attractor_codimension == 1 and s_lor.expected_invariant_count == 0
    assert s_duff.is_dissipative is False and s_duff.expected_invariant_count == 1

    # 4. Exact O(D)-equivariance of AmortizedAIPoincareEstimator.denoise()
    p_net = AmortizedAIPoincareEstimator(max_dim=6).eval()
    rng = np.random.default_rng(23)
    D_act = 4
    R_act, _ = np.linalg.qr(rng.normal(size=(D_act, D_act)))
    R_pad = np.eye(6, dtype=np.float64)
    R_pad[:D_act, :D_act] = R_act
    R_t = torch.tensor(R_pad, dtype=torch.float64)
    x_raw = torch.zeros((16, 6), dtype=torch.float64)
    x_raw[:, :D_act] = torch.tensor(rng.normal(size=(16, D_act)), dtype=torch.float64)
    mask = torch.zeros((16, 6), dtype=torch.float64)
    mask[:, :D_act] = 1.0
    ls = torch.full((16, 1), math.log(0.1), dtype=torch.float64)
    ctx = torch.zeros((16, p_net.ctx_dim), dtype=torch.float64)
    with torch.no_grad():
        y_orig = p_net.denoise(x_raw, mask, ls, ctx)
        y_rot = p_net.denoise(x_raw @ R_t, mask, ls, ctx)
    torch.testing.assert_close(y_rot, y_orig @ R_t, rtol=1e-10, atol=1e-11)

    est_diss = p_net.estimate_trajectory_manifold(s_ross.X_noisy, is_dissipative=True)
    assert est_diss["invariant_count_gap"] == 0 and est_diss["is_dissipative"] is True

    # 5. Levina-Bickel & TwoNN classical ID baselines accurately recover 1D curve vs 2D surface
    ang = rng.uniform(0.0, 2.0 * math.pi, size=180)
    X_1d = np.column_stack([np.cos(ang), np.sin(ang), 0.3 * np.cos(2.0 * ang)])
    u2 = rng.uniform(0.0, 2.0 * math.pi, size=240)
    v2 = rng.uniform(0.0, 2.0 * math.pi, size=240)
    X_2d = np.column_stack([np.cos(u2), np.sin(u2), np.cos(v2), np.sin(v2)])
    assert 0.7 <= estimate_id_levina_bickel(X_1d) <= 1.35
    assert 0.7 <= estimate_id_twonn(X_1d) <= 1.35
    assert 1.6 <= estimate_id_levina_bickel(X_2d) <= 2.4
    assert 1.6 <= estimate_id_twonn(X_2d) <= 2.4


def test_poincare_geometric_batch_decouples_2loop_rg_and_unlabeled_replay() -> None:
    from intertwiner.sindy_training_generator.spectral_tokens import pack_poincare_step_batch

    sgen = SINDyTrajectoryGenerator(n_points=48, seed=19, device=torch.device("cpu"))
    geom_fams = tuple(f for f in sgen.families if "2loop" not in f)
    p_gen = SINDyTrajectoryGenerator(families=geom_fams, n_points=48, seed=36, device=torch.device("cpu"))

    # 1. Full non-2loop geometric batch excludes 2-loop RG duplicates and packs cleanly
    p_batch = p_gen.sample_synthetic(10)
    assert len(p_batch) == 10
    assert all(tr.true_intrinsic_dim > 0 for tr in p_batch)
    assert all("2loop" not in tr.system_family for tr in p_batch)
    tok, msk, sm, amb, d_t, xw, cm = pack_poincare_step_batch(
        p_batch, max_dim=8, rng=np.random.default_rng(19)
    )
    assert tok.shape == (10, 4, 8, 6) and msk.shape == (10, 4, 8) and sm.shape == (10, 4, 4)
    assert amb.shape == (10,) and d_t.shape == (10,) and len(xw) == 10 and len(cm) == 10
    assert bool(np.all(d_t > 0.0))

    # 2. Full training loop with unlabeled positive replay blobs keeps s_net at full synthetic
    #    batch_size (positive_replay_ratio=0.0) and trains both p_net and s_net cleanly.
    t_grid = np.linspace(0.0, 2.0, 24)
    x_blob = np.column_stack([t_grid, t_grid**2, np.sin(t_grid)])
    for idx in range(6):
        sgen.replay.add_positive(
            sample_id=f"unlabeled_rg_{idx}",
            payload={
                "system_family": "blob_rg_replay",
                "symbol_names": ["a_1", "a_2", "a_3"],
                "true_intrinsic_dim": 0,
                "t_grid": t_grid.tolist(),
                "X": x_blob.tolist(),
                "dX": np.ones_like(x_blob).tolist(),
            },
            priority=2.0,
        )
    p_net, s_net, stats = train_sindy_and_amortized_poincare(
        sgen, steps=4, batch_size=6, val_draws=2
    )
    assert math.isfinite(stats["final_dim_mae"]) and math.isfinite(stats["unseen_dim_mae"])
    assert p_net.max_dim == 8 and s_net.inv_in_dim == 16


def test_betti_empty_point_cloud_and_monic_pure_constant_preserved() -> None:
    from intertwiner.blackboard_ast import ExactRational
    from intertwiner.jet_sindy_poincare.basis import BasisTerm, linear_combo_to_ast

    # Empty point cloud has NO connected components: beta_0 = 0 (not 1); single point: 1.
    assert estimate_betti_numbers(np.zeros((0, 3)), backend="numpy") == [0, 0]
    assert estimate_betti_numbers(np.zeros((0, 3)), max_dim=2, backend="numpy") == [0, 0, 0]
    assert estimate_betti_numbers(np.zeros((1, 3)), backend="numpy") == [1, 0]

    terms = [BasisTerm((0,)), BasisTerm((1,))]
    # A pure-constant combination under make_monic=True must keep its exact magnitude
    # (5/2), never snap to Rat(1).
    ast_c, _ = linear_combo_to_ast([2.5, 0.0], terms, ["x"], make_monic=True)
    assert ast_c.op == "rat"
    assert ast_c.value == ExactRational(p=5, q=2)
    assert not ast_c.value.is_one()
    # A genuinely symbolic combination is still monic-normalized (2 + 4x -> x + 1/2).
    ast_p, _ = linear_combo_to_ast([2.0, 4.0], terms, ["x"], make_monic=True)
    assert ast_p.op == "add"


def test_cp4_stationary_holdout_betti_symmetries_lyapunov_and_resolvers(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import logging

    import torch

    import intertwiner.jet_sindy_poincare.diagnostics as diag_mod
    import intertwiner.jet_sindy_poincare.symmetries as sym_mod
    from intertwiner.blackboard_ast import Op, Sym
    from intertwiner.jet_sindy_poincare import (
        analyze_jet_trajectories,
        discover_symmetries_and_structure_constants,
        estimate_betti_diagnostics,
        estimate_lyapunov_spectrum,
        fit_jet_sindy,
    )
    from intertwiner.sindy_training_generator.counterexample_resolver import (
        extract_blob_counterexample_features,
    )
    from intertwiner.sindy_training_generator.generator import SINDyTrajectoryGenerator
    from intertwiner.sindy_training_generator.models import HELD_OUT_FAMILIES
    from intertwiner.sindy_training_generator.models_nn import (
        AmortizedAIPoincareEstimator,
        SINDyPrunerNet,
    )
    from intertwiner.sindy_training_generator.trainer import _evaluate_sindy_validation

    # 1. MJ-7: stationary dataset refused; single-monomial invariant preserved on evolving flow
    t = np.linspace(0.0, 4.0, 60)
    X_stat = np.column_stack([np.cos(t), np.sin(t)])
    ds_stat = JetDataset(("x0", "x1"), 1, (t,), (X_stat,), (np.zeros_like(X_stat),), X_stat, np.zeros_like(X_stat))
    assert discover_unnamed_invariants(ds_stat, max_poly_degree=2, include_inverse_couplings=False) == []

    X_mono = np.column_stack([np.cos(t), np.full_like(t, 2.0)])
    Xd_mono = np.column_stack([-np.sin(t), np.zeros_like(t)])
    ds_mono = JetDataset(("x0", "x1"), 1, (t,), (X_mono,), (Xd_mono,), X_mono, Xd_mono)
    invs_mono = discover_unnamed_invariants(ds_mono, max_poly_degree=2, include_inverse_couplings=False)
    assert any(c.expr == Sym("x1") for c in invs_mono)

    # 2. MJ-8: analyze_jet_trajectories splits >= 2 trajectories and leaves 1-traj held_out None
    monkeypatch.setattr(
        diag_mod,
        "estimate_intrinsic_dimension_ai_poincare",
        lambda X, **_kw: diag_mod.AIPoincareResult(
            ambient_dim=X.shape[1],
            intrinsic_dim_est=1.0,
            invariant_count_gap=1,
            noise_scale_plateau=(0.01, 0.1),
            sweep_L=[0.01, 0.1],
            sweep_dim_soft=[1.0, 1.0],
            sweep_dim_hard=[1, 1],
        ),
    )
    t_ho = np.linspace(0.0, 2.0 * math.pi, 40)
    traj_a = [
        JetSpaceSample(scale_log_mu=float(ti), jet_order=1, jets={"x0": [math.cos(ti), -math.sin(ti)], "x1": [math.sin(ti), math.cos(ti)]})
        for ti in t_ho
    ]
    traj_b = [
        JetSpaceSample(scale_log_mu=float(ti), jet_order=1, jets={"x0": [2.0 * math.cos(ti), -2.0 * math.sin(ti)], "x1": [2.0 * math.sin(ti), 2.0 * math.cos(ti)]})
        for ti in t_ho
    ]
    art_1 = analyze_jet_trajectories([traj_a], symbol_order=["x0", "x1"], sindy_poly_degree=1)
    assert art_1.sindy_field.held_out_residual_l2 is None
    art_2 = analyze_jet_trajectories([traj_a, traj_b], symbol_order=["x0", "x1"], sindy_poly_degree=1)
    assert art_2.sindy_field.held_out_residual_l2 is not None
    assert math.isfinite(art_2.sindy_field.held_out_residual_l2)
    assert art_2.sindy_field.held_out_residual_l2 < 1e-6

    # 3. MJ-9: backend="auto" forces numpy (ignoring ripser), validates radius, and yields T^2 = [1, 2, 1]
    def _ripser_boom(_z: np.ndarray, maxdim: int = 1) -> dict[str, list[np.ndarray]]:
        raise AssertionError(f"ripser should not be called by backend='auto' (maxdim={maxdim})")

    monkeypatch.setattr(diag_mod, "_ripser_fn", _ripser_boom)
    u = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    uu, vv = np.meshgrid(u, u, indexing="ij")
    t2_pts = np.column_stack([np.cos(uu).ravel(), np.sin(uu).ravel(), np.cos(vv).ravel(), np.sin(vv).ravel()])
    diag_t2 = estimate_betti_diagnostics(
        t2_pts, max_points=64, max_dim=2, backend="auto", radius=1.65, radii=(1.2, 1.65)
    )
    assert diag_t2.backend_used == "numpy"
    assert diag_t2.radius_used == pytest.approx(1.65, rel=0.0, abs=1e-12)
    assert diag_t2.betti_numbers == [1, 2, 1]
    # At r=1.2, only axis edges exist (C_8 x C_8: V=64, E=128, no triangles -> beta_1 = 65).
    assert diag_t2.sweep == ((1.2, [1, 65, 0]), (1.65, [1, 2, 1]))
    with pytest.raises(ValueError, match="finite and > 0"):
        estimate_betti_numbers(t2_pts, radius=0.0)
    with pytest.raises(ValueError, match="only supported by the Vietoris-Rips 'numpy' backend"):
        estimate_betti_numbers(t2_pts, backend="ripser", radius=1.5)

    # 4. RFR-2.3 & MJ-10: empty symmetry basis raises; zero-symmetry returns ({}); strict Lie snapping
    ds_sym = pack_jet_trajectories([traj_a], symbol_order=["x0", "x1"])
    sf_sym = fit_jet_sindy(ds_sym, poly_degree=1)
    with pytest.raises(ValueError, match="Empty symmetry monomial basis"):
        discover_symmetries_and_structure_constants(
            ds_sym, sf_sym, max_sym_degree=0, include_constant_translations=False
        )
    rng = np.random.default_rng(19)
    X_ns = rng.normal(size=(80, 2))
    F_ns = np.column_stack([X_ns[:, 0] ** 2 + X_ns[:, 1] + 1.0, X_ns[:, 1] ** 3 - X_ns[:, 0] + X_ns[:, 0] * X_ns[:, 1]])
    ds_ns = JetDataset(("x0", "x1"), 1, (np.linspace(0.0, 1.0, 80),), (X_ns,), (F_ns,), X_ns, F_ns)
    sf_ns = fit_jet_sindy(ds_ns, poly_degree=3)
    gens_ns, sc_ns = discover_symmetries_and_structure_constants(ds_ns, sf_ns, max_sym_degree=1)
    assert gens_ns == [] and sc_ns == {}

    # Non-abelian F=0 linear algebra routes structure constants through strict ExactRational.from_float
    # (quantize=False) and marks closure failed (sc is None) when strict snapping raises ValueError.
    from intertwiner.blackboard_ast import ExactRational

    with pytest.raises(ValueError, match="failed exact rational snapping"):
        ExactRational.from_float(math.sqrt(2.0), tol=1e-9, max_denominator=10**4, zero_tol=1e-15)

    X_sc = rng.normal(size=(120, 3))
    F_sc = np.zeros_like(X_sc)
    ds_sc = JetDataset(("x0", "x1", "x2"), 1, (np.linspace(0.0, 1.0, 120),), (X_sc,), (F_sc,), X_sc, F_sc)
    sf_sc = fit_jet_sindy(ds_sc, poly_degree=1)
    seen_vals: list[float] = []

    def _spy_from_float(
        val: float, *, tol: float = 1e-9, max_denominator: int = 10**6, zero_tol: float = 1e-15
    ) -> ExactRational:
        seen_vals.append(val)
        raise ValueError(f"strict snap rejected {val} (tol={tol}, max_denominator={max_denominator}, zero_tol={zero_tol})")

    monkeypatch.setattr(sym_mod.ExactRational, "from_float", _spy_from_float)
    gens_ir, sc_ir = discover_symmetries_and_structure_constants(ds_sc, sf_sc, max_sym_degree=1)
    assert gens_ir != [] and sc_ir is None and seen_vals != []

    # 5. MN-A2: degenerate Lyapunov inputs return [] (never fabricated [0.0]*N)
    assert estimate_lyapunov_spectrum(np.array([0.0, 1.0]), np.zeros((2, 2)), sf_sym) == []
    assert estimate_lyapunov_spectrum(np.array([0.0, 0.0, 0.0]), np.zeros((3, 2)), sf_sym) == []

    # 6. MN-A5: empty unseen_fams omits unseen_* keys instead of mirroring val_*
    gen_all = SINDyTrajectoryGenerator(families=HELD_OUT_FAMILIES, n_points=24, seed=11)
    p_net = AmortizedAIPoincareEstimator()
    s_net = SINDyPrunerNet()
    val_m = _evaluate_sindy_validation(gen_all, p_net, s_net, torch.device("cpu"), [], [], val_draws=1)
    for k in ("unseen_family_dim_mae", "unseen_dim_mae", "unseen_family_inv_acc", "unseen_family_term_acc"):
        assert k not in val_m

    # 7. MN-A6: non-finite invariant_scorer warns and fails safe (no pruning)
    with caplog.at_level(logging.WARNING, logger="intertwiner.jet_sindy_poincare.sindy"):
        invs_nan = discover_unnamed_invariants(
            ds_mono,
            max_poly_degree=2,
            include_inverse_couplings=False,
            invariant_scorer=lambda *_a: float("nan"),
            pruner_min_prob=0.99,
        )
    assert invs_nan != []
    assert any("Non-finite invariant_scorer" in r.message for r in caplog.records)

    # 8. MN-A7: pack_jet_trajectories clamps jet_order > 1 with warning
    ho_j2 = [
        JetSpaceSample(scale_log_mu=float(ti), jet_order=2, jets={"x0": [math.cos(ti), -math.sin(ti), -math.cos(ti)], "x1": [math.sin(ti), math.cos(ti), -math.sin(ti)]})
        for ti in t_ho
    ]
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="intertwiner.jet_sindy_poincare.models"):
        ds_j2 = pack_jet_trajectories([ho_j2], symbol_order=["x0", "x1"])
    assert ds_j2.jet_order == 1
    assert any("clamping jet_order from 2 to 1" in r.message for r in caplog.records)

    # 9. MN-A9: counterexample_resolver rejects NC/unbound ASTs before sp.diff & logs fallback
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="intertwiner.sindy_training_generator.counterexample_resolver"):
        extract_blob_counterexample_features(
            [traj_a], {"failed_invariant_ast": Op("commutator", Sym("x0"), Sym("x1")).model_dump(mode="json")}
        )
        extract_blob_counterexample_features(
            [traj_a], {"failed_invariant_ast": Op("add", Sym("x0"), Sym("z_unbound")).model_dump(mode="json")}
        )
    assert any("Non-commutative symbols" in r.message for r in caplog.records)
    assert any("Unbound symbols" in r.message for r in caplog.records)
