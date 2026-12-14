from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from intertwiner.blackboard_controller import CounterexampleRow
from intertwiner.blackboard_worker import VerificationGateDispatcher, canonical_payload_hash
from intertwiner.equivariant_simplicial_gnn import (
    EquivariantTannerNeuralBP,
    GaugeEquivariantSimplicialLayer,
    SparseMatrixCSR,
    run_qec_tanner_rg_experiment,
    run_su2_simplicial_rg_experiment,
)
from intertwiner.gap_lie_verifier import AlgebraicSpecRef
from intertwiner.gnn_training_generator import (
    QECTannerTrainingGenerator,
    SU2LatticeRGGenerator,
    build_default_qldpc_codes,
    su2_2d_invert_plaquette_to_beta,
    su2_2d_wilson_plaquette,
    train_equivariant_tanner_bp,
    train_gauge_equivariant_simplicial_rg,
)
from intertwiner.training_generators_base import ContentAddressedCheckpointStore


def test_su2_simplicial_rg_generator_and_checkpoint(tmp_path: Path) -> None:
    dev = torch.device("cpu")
    ckpt_store = ContentAddressedCheckpointStore(tmp_path / "gnn_ckpts")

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


def test_qec_tanner_bp_multicode_training_and_hgp58_equivariance(tmp_path: Path) -> None:
    dev = torch.device("cpu")
    ckpt_store = ContentAddressedCheckpointStore(tmp_path / "qec_ckpts")
    qec_gen = QECTannerTrainingGenerator(shots_per_batch=24, seed=7, device=dev)
    assert {"toric_d4", "surface_d3", "surface_d5", "hgp_34_4_3"} == set(qec_gen.code_names)
    assert qec_gen.codes["hgp_34_4_3"].n == 34 and qec_gen.codes["hgp_34_4_3"].k == 4

    _, qec_stats = train_equivariant_tanner_bp(
        qec_gen, n_iters=6, steps=15, codes_per_step=2, mine_every=8, checkpoint_store=ckpt_store
    )
    assert qec_stats["mined_stalled_syndromes"] > 0
    assert qec_stats["manifest"] is not None
    assert "hgp_58_16_3" in qec_stats["ood_metrics"]

    bp_reload = EquivariantTannerNeuralBP(n_iters=6)
    ckpt_store.load_into(bp_reload, qec_stats["manifest"].checkpoint_hash, device=dev, verify_hash=True)

    qldpc58 = build_default_qldpc_codes(dev)["hgp_58_16_3"]
    assert qldpc58.n == 58 and qldpc58.k == 16
    rng = np.random.default_rng(13)
    p_c, p_v = rng.permutation(qldpc58.hz_dense.shape[0]), rng.permutation(qldpc58.n)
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
    t_gen = torch.Generator(device=dev).manual_seed(13)
    syn = torch.randint(0, 2, (3, qldpc58.hz_csr.shape[0]), dtype=torch.float64, device=dev, generator=t_gen)
    llr = torch.randn((3, qldpc58.n), dtype=torch.float64, device=dev, generator=t_gen) * 0.3 + 2.5
    with torch.no_grad():
        o1 = bp_reload(qldpc58.hz_csr, syn, llr)
        o2 = bp_reload(hz_perm, syn[:, torch.tensor(inv_c, device=dev)], llr[:, torch.tensor(inv_v, device=dev)])
        torch.testing.assert_close(o2, o1[:, torch.tensor(inv_v, device=dev)], rtol=0.0, atol=1e-13)


def test_gnn_zero_smearing_qec_scale_and_gate_contracts() -> None:
    alg_su2 = AlgebraicSpecRef(canonical_hash="a1", cartan_type="A1")
    id_layer = GaugeEquivariantSimplicialLayer()
    with torch.no_grad():
        id_layer.log_rate.fill_(-30.0)
    art_zero = run_su2_simplicial_rg_experiment(
        alg_su2, L=6, beta_bare=2.4, batch_size=6, flow_steps=10, layer=id_layer
    )
    assert all(
        s.beta_estimates is not None and abs(s.beta_estimates["a_su2_plaq"]) == 0.0
        for s in art_zero.spec.rg_trajectory
    )

    for b_true in (2.1, 3.5):
        assert su2_2d_invert_plaquette_to_beta(su2_2d_wilson_plaquette(b_true), (2.0, 4.2)) == pytest.approx(
            b_true, rel=0.0, abs=1e-5
        )

    qec_art = run_qec_tanner_rg_experiment(
        AlgebraicSpecRef(canonical_hash="z2", cartan_type="U1"), L=4, n_shots=32
    )
    assert len(qec_art.spec.rg_trajectory) == 6
    assert qec_art.spec.rg_trajectory[0].scale_log_mu > qec_art.spec.rg_trajectory[-1].scale_log_mu
    assert "K_z2_bare" not in qec_art.spec.rg_trajectory[0].couplings

    qec_gen = QECTannerTrainingGenerator(shots_per_batch=16, seed=3)
    b1 = qec_gen._sample_rare_importance_errors(qec_gen.codes["surface_d3"], 0.03, n_shots=1, difficulty=0.5)
    assert b1.true_error.shape[0] == 1
    b32 = qec_gen._sample_rare_importance_errors(qec_gen.codes["surface_d3"], 0.03, n_shots=32, difficulty=0.5)
    assert int((b32.true_error.sum(dim=1) == 0).sum().item()) == 0

    qldpc58 = build_default_qldpc_codes(torch.device("cpu"))["hgp_58_16_3"]
    assert int(qldpc58.logical_z_ops.sum(axis=1).max()) <= 3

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
    with pytest.raises(ValidationError, match="field"):
        SparseMatrixCSR(shape=(1, 2), field="Z", row_ptr=[0, 1], col_idx=[0], vals=[0])


def test_gnn_pass11_validation_and_weighted_wl_hash(tmp_path: Path) -> None:
    import torch

    from intertwiner.equivariant_simplicial_gnn import (
        EquivariantTannerNeuralBP,
        SparseMatrixCSR,
        TorusCellComplex2D,
        compute_edge_staples,
        compute_wl_complex_hash,
        random_su2,
        run_qec_tanner_rg_experiment,
        run_su2_simplicial_rg_experiment,
    )

    spec = AlgebraicSpecRef(canonical_hash="su2", cartan_type="A1")
    with pytest.raises(ValueError, match="flow_steps must be >= 1"):
        run_su2_simplicial_rg_experiment(spec, L=4, flow_steps=0, batch_size=2)
    with pytest.raises(ValueError, match="batch_size must be >= 1"):
        run_su2_simplicial_rg_experiment(spec, L=4, flow_steps=2, batch_size=0)
    with pytest.raises(ValueError, match="n_shots must be >= 1"):
        run_qec_tanner_rg_experiment(spec, L=4, n_shots=0)

    # TannerBP rejects non-GF2 matrices and mismatched shapes
    bp = EquivariantTannerNeuralBP(n_iters=2)
    h_z = SparseMatrixCSR(shape=(2, 3), field="Z", row_ptr=[0, 1, 2], col_idx=[0, 1], vals=[1, -1])
    with pytest.raises(ValueError, match="requires a GF2 parity-check matrix"):
        bp(h_z, torch.zeros((2, 2)), torch.ones((2, 3)))
    h_gf2 = SparseMatrixCSR(shape=(2, 3), field="GF2", row_ptr=[0, 1, 2], col_idx=[0, 1], vals=[1, 1])
    with pytest.raises(ValueError, match="channel_llr qubit count"):
        bp(h_gf2, torch.zeros((2, 2)), torch.ones((2, 4)))
    with pytest.raises(ValueError, match="syndrome shape"):
        bp(h_gf2, torch.zeros((2, 3)), torch.ones((2, 3)))

    # WL hash distinguishes non-unit integer weights in Z mode
    d1_a = SparseMatrixCSR(shape=(2, 2), field="Z", row_ptr=[0, 1, 2], col_idx=[0, 1], vals=[1, -1])
    d1_b = SparseMatrixCSR(shape=(2, 2), field="Z", row_ptr=[0, 1, 2], col_idx=[0, 1], vals=[2, -3])
    d2_empty = SparseMatrixCSR(shape=(2, 0), field="Z", row_ptr=[0, 0, 0], col_idx=[], vals=[])
    assert compute_wl_complex_hash(d1_a, d2_empty) != compute_wl_complex_hash(d1_b, d2_empty)

    # Subset compute_edge_staples matches full staple tensor slice
    cplx = TorusCellComplex2D(4, device=torch.device("cpu"))
    gen = torch.Generator().manual_seed(7)
    U = random_su2((2, cplx.n1), torch.device("cpu"), gen)
    idx = torch.tensor([0, 3, 7, 11], dtype=torch.long)
    torch.testing.assert_close(
        compute_edge_staples(cplx, U, edge_indices=idx),
        compute_edge_staples(cplx, U)[:, idx],
    )


def test_gnn_mid_trajectory_stalled_flow_preserves_earlier_betas() -> None:
    class _StallingLayer(GaugeEquivariantSimplicialLayer):
        def __init__(self, stall_after: int) -> None:
            super().__init__()
            self.stall_after = stall_after
            self.calls = 0

        def step_with_mean_weight(
            self, complex_2d: Any, U: torch.Tensor, *, dt: float
        ) -> tuple[torch.Tensor, float]:
            self.calls += 1
            if self.calls > self.stall_after:
                return U, 0.0
            return super().step_with_mean_weight(complex_2d, U, dt=dt)

    spec = AlgebraicSpecRef(canonical_hash="su2", cartan_type="A1")
    stalling = _StallingLayer(stall_after=4)
    art = run_su2_simplicial_rg_experiment(
        spec, L=6, beta_bare=2.6, batch_size=6, flow_steps=8, flow_dt=0.05, layer=stalling, seed=11
    )
    t_vals = [s.scale_log_mu for s in art.spec.rg_trajectory]
    assert len(t_vals) == 4
    assert all(t_vals[i] > t_vals[i + 1] for i in range(len(t_vals) - 1))
    assert any(
        s.beta_estimates is not None and abs(s.beta_estimates["a_su2_plaq"]) > 1e-6
        for s in art.spec.rg_trajectory
    )


def test_part3_qec_real_counterexample_witness_true_error_roundtrip() -> None:
    """Part 3 (#6): QEC experiment & DISCRETE_COMPLEX gate emit real true_error consumed by QEC generator."""
    from intertwiner._contracts import CounterexampleRow
    from intertwiner.blackboard_worker import VerificationGateDispatcher
    from intertwiner.equivariant_simplicial_gnn import (
        DiscreteComplexSpec,
        TorusCellComplex2D,
        run_qec_tanner_rg_experiment,
    )

    alg_ref = AlgebraicSpecRef(canonical_hash="z2_toric", cartan_type="U1")
    qec_art = run_qec_tanner_rg_experiment(
        alg_ref, L=4, lattice_sizes=(4,), p_bare=0.09, n_shots=64, seed=19, device=torch.device("cpu")
    )
    assert qec_art.spec.qec_witness is not None
    qw = qec_art.spec.qec_witness
    assert qw["code_name"] == "toric_d4"
    assert len(qw["true_error"]) == 32
    assert set(qw["true_error"]).issubset({0, 1})

    # Corrupt d2 so d1 @ d2 != 0 over GF(2) and verify gate emits real true_error + code_name
    cplx4 = TorusCellComplex2D(4, device=torch.device("cpu"))
    bad_d2 = SparseMatrixCSR.from_coo(
        cplx4.d2_gf2.shape, [(0, 0, 1)], field="GF2"
    )
    bad_spec_with_qw = DiscreteComplexSpec(
        complex_type="TANNER_QEC",
        canonical_graph_hash=cplx4.canonical_graph_hash_gf2,
        max_dim=2,
        boundary_ops={1: cplx4.hx_gf2, 2: bad_d2},
        code_params={"n": cplx4.n1, "k": 2, "d_bound": 4},
        qec_witness=qw,
    )
    disp = VerificationGateDispatcher()
    res_qw = disp.evaluate(
        artifact_kind="DISCRETE_COMPLEX",
        canonical_hash="d" * 64,
        payload=bad_spec_with_qw.model_dump(mode="json"),
    )
    assert res_qw.verdict == "FAIL"
    assert res_qw.counterexample_witness is not None
    assert res_qw.counterexample_witness["violation"] == "BOUNDARY_SQUARED_NONZERO"
    assert res_qw.counterexample_witness["code_name"] == "toric_d4"
    assert res_qw.counterexample_witness["true_error"] == qw["true_error"]

    # Feed real verifier witness into QECTannerTrainingGenerator -> replay_source == "witness"
    qec_gen = QECTannerTrainingGenerator(shots_per_batch=16, seed=5, device=torch.device("cpu"))
    fmt_qw = qec_gen.format_counterexample(
        CounterexampleRow(
            feedback_id=10,
            target_hash="d" * 64,
            target_producer="equivariant_gnn",
            violation_code="BOUNDARY_SQUARED_NONZERO",
            witness=res_qw.counterexample_witness,
        )
    )
    assert fmt_qw is not None
    assert fmt_qw["replay_source"] == "witness"
    assert fmt_qw["code_name"] == "toric_d4"
    assert fmt_qw["true_error"] == qw["true_error"]

    # Also without pre-attached qec_witness: gate derives concrete violating qubit support from d1 @ d2 != 0
    bad_spec_no_qw = bad_spec_with_qw.model_copy(update={"qec_witness": None})
    res_derived = disp.evaluate(
        artifact_kind="DISCRETE_COMPLEX",
        canonical_hash="e" * 64,
        payload=bad_spec_no_qw.model_dump(mode="json"),
    )
    assert res_derived.verdict == "FAIL" and res_derived.counterexample_witness is not None
    fmt_derived = qec_gen.format_counterexample(
        CounterexampleRow(
            feedback_id=11,
            target_hash="e" * 64,
            target_producer="equivariant_gnn",
            violation_code="BOUNDARY_SQUARED_NONZERO",
            witness=res_derived.counterexample_witness,
        )
    )
    assert fmt_derived is not None
    assert fmt_derived["replay_source"] == "witness"
    assert len(fmt_derived["true_error"]) == 32
    assert sum(fmt_derived["true_error"]) >= 1


def test_qec_stabilizer_degenerate_loss_and_bposd_mwpm_baselines() -> None:
    from intertwiner.equivariant_simplicial_gnn import EquivariantTannerNeuralBP
    from intertwiner.gnn_training_generator import (
        QECTannerTrainingGenerator,
        build_default_qldpc_codes,
        build_rotated_surface_css_code,
        build_toric_css_code,
        compute_tanner_coset_loss,
        decode_bp_osd_batch,
        decode_mwpm_batch,
        evaluate_qec_baselines,
        is_graph_like_parity_matrix,
    )

    dev = torch.device("cpu")
    toric = build_toric_css_code(4, dev)
    surf = build_rotated_surface_css_code(5, dev)
    hgp = build_default_qldpc_codes(dev)["hgp_34_4_3"]

    # 1. Stabilizer-degenerate coset loss is strictly invariant under X-stabilizer equivalence e -> e ^ g
    m_x, n_q = toric.hx_csr.shape
    hx_dense = np.zeros((m_x, n_q), dtype=np.int64)
    for row_i in range(m_x):
        for p in range(toric.hx_csr.row_ptr[row_i], toric.hx_csr.row_ptr[row_i + 1]):
            hx_dense[row_i, toric.hx_csr.col_idx[p]] = int(toric.hx_csr.vals[p]) % 2
    rng = np.random.default_rng(17)
    e0 = np.zeros((4, toric.n), dtype=np.int64)
    e0[:, 0] = 1
    e0[:, 5] = 1
    e_equiv = (e0 ^ hx_dense[:4]) % 2
    syn = (e0 @ toric.hz_dense.T) % 2
    assert np.array_equal((e_equiv @ toric.hz_dense.T) % 2, syn)

    post_llr = torch.tensor(rng.normal(1.2, 2.5, size=(4, toric.n)), dtype=torch.float64)
    syn_t = torch.tensor(syn, dtype=torch.float64)
    iw_t = torch.ones(4, dtype=torch.float64)
    l0, _ = compute_tanner_coset_loss(toric, post_llr, syn_t, torch.tensor(e0, dtype=torch.float64), iw_t)
    l1, _ = compute_tanner_coset_loss(toric, post_llr, syn_t, torch.tensor(e_equiv, dtype=torch.float64), iw_t)
    torch.testing.assert_close(l0, l1, rtol=1e-12, atol=1e-13)

    # 2. Stratified sampler explicitly distinguishes exact-IS vs auxiliary cluster stratum
    gen = QECTannerTrainingGenerator(train_codes=[toric], shots_per_batch=16, seed=9, device=dev)
    batch = gen.sample_synthetic(1)[0]
    assert batch.is_exact_is_mask is not None
    assert int(batch.is_exact_is_mask.sum().item()) == 8

    # 3. BP+OSD (all codes) and exact MWPM (graph-like toric/surface) achieve 100% syndrome clearance
    bp = EquivariantTannerNeuralBP(n_iters=6).to(dev).eval()
    for code in (toric, surf, hgp):
        res = evaluate_qec_baselines(bp, code, p_phys=0.05, n_shots=32, seed=42)
        assert res["bp_osd"]["syndrome_clear_rate"] == pytest.approx(1.0, abs=1e-12)
        if is_graph_like_parity_matrix(code.hz_dense):
            assert "mwpm" in res
            assert res["mwpm"]["syndrome_clear_rate"] == pytest.approx(1.0, abs=1e-12)
        else:
            assert "mwpm" not in res
            assert decode_mwpm_batch(code.hz_dense, np.zeros((2, code.hz_dense.shape[0]), dtype=np.int64)) is None

    # Direct single-error exact recovery check on BP+OSD and MWPM
    errs_1 = np.zeros((3, surf.n), dtype=np.int64)
    errs_1[0, 0] = 1
    errs_1[1, 7] = 1
    errs_1[2, 12] = 1
    syns_1 = (errs_1 @ surf.hz_dense.T) % 2
    mwpm_pred = decode_mwpm_batch(surf.hz_dense, syns_1)
    assert mwpm_pred is not None
    assert np.all(((errs_1 ^ mwpm_pred) @ surf.hz_dense.T) % 2 == 0)
    osd_pred = decode_bp_osd_batch(surf.hz_dense, syns_1, np.full((3, surf.n), 2.0))
    assert np.all(((errs_1 ^ osd_pred) @ surf.hz_dense.T) % 2 == 0)
