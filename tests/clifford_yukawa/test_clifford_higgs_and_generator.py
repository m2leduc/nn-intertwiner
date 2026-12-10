from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import intertwiner.clifford_yukawa_higgs.higgs_breaking as higgs_mod
from intertwiner.blackboard_controller import CounterexampleRow
from intertwiner.clifford_spinor_bridge import build_spin10_u5_or_sm_bivectors
from intertwiner.clifford_yukawa_generator import (
    CliffordRealFormGenerator,
    ConditionalYukawaFlowPrior,
    Spin10YukawaForwardGenerator,
    TextureParameterCodec,
    invert_m1_boundary_to_theta,
    train_clifford_bivector_and_feasibility,
    train_yukawa_flow_prior,
    warm_start_batched_texture,
)
from intertwiner.clifford_yukawa_higgs import (
    Spin10SMMassAnalyzer,
    Spin10YukawaBasis,
    Spin10YukawaLayer,
    analyze_higgs_breaking_pattern,
)
from intertwiner.off_blackboard_store import LocalArtifactStore
from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport
from intertwiner.spin10_yukawa_observables import (
    BatchedSpin10YukawaTexture,
    DifferentiableSpin10MassExtractor,
    GUTTargetBenchmarks,
    compute_flavor_observables,
)
from intertwiner.training_generators_base import ContentAddressedCheckpointStore


def test_spin10_vector_rotation_and_yukawa_layer_state_dict() -> None:
    basis = Spin10YukawaBasis(device=torch.device("cpu"))
    O_zero = basis.vector_rotation_matrix(torch.zeros(45, dtype=torch.float64))
    torch.testing.assert_close(O_zero, torch.eye(10, dtype=torch.float64), rtol=0.0, atol=1e-13)

    rng = np.random.default_rng(123)
    theta = torch.tensor(rng.normal(scale=0.35, size=45), dtype=torch.float64)
    O_rot = basis.vector_rotation_matrix(theta)
    torch.testing.assert_close(O_rot.T @ O_rot, torch.eye(10, dtype=torch.float64), rtol=0.0, atol=1e-12)
    assert float(torch.linalg.det(O_rot).item()) == pytest.approx(1.0, rel=0.0, abs=1e-12)
    assert "_E10_t" not in Spin10YukawaLayer(basis).state_dict()


def test_spin10_sm_neutral_vevs_126_and_120_hypercharge() -> None:
    basis = Spin10YukawaBasis(device=torch.device("cpu"))
    analyzer = Spin10SMMassAnalyzer(basis)
    subspaces = analyzer.find_su3_u1em_neutral_vev_subspaces()
    assert subspaces["126bar_S"].shape == (4, 126)
    _, sm_names, sm_W, _ = build_spin10_u5_or_sm_bivectors("sm_u1x")
    idx_map = {n: i for i, n in enumerate(sm_names)}
    su3_rows = [sm_W[idx_map[n]] for n in sm_names if n.startswith("SU3_")]
    q_em_row = [sm_W[idx_map["SU2_H0"]][k] + sm_W[idx_map["U1_Y"]][k] for k in range(analyzer.alg.m)]
    rho_unb = analyzer.rep.lift_bivectors(su3_rows + [q_em_row], sector="S+").to(torch.device("cpu"))
    rho_Y = analyzer.rep.lift_bivectors([sm_W[idx_map["U1_Y"]]], sector="S+").to(torch.device("cpu"))[0]

    for k in range(subspaces["126bar_S"].shape[0]):
        M_126 = basis.contract_vev(v126=torch.tensor(subspaces["126bar_S"][k], dtype=torch.complex128))
        for gen in rho_unb:
            assert float(torch.linalg.norm(gen.T @ M_126 + M_126 @ gen).item()) < 1e-12

    assert subspaces["120_A"].shape == (4, 120)
    y_eigs_seen: set[float] = set()
    for k in range(subspaces["120_A"].shape[0]):
        M_120 = basis.contract_vev(v120=torch.tensor(subspaces["120_A"][k], dtype=torch.complex128))
        delta_M = rho_Y.T @ M_120 + M_120 @ rho_Y
        denom = float(torch.linalg.norm(M_120).item())
        assert denom > 1e-10
        ratio = torch.vdot(M_120.reshape(-1), delta_M.reshape(-1)) / (denom**2)
        assert (float(torch.linalg.norm(delta_M - ratio * M_120).item()) / denom) < 1e-12
        assert abs(complex(ratio.item())) == pytest.approx(0.5, rel=0.0, abs=1e-11)
        y_eigs_seen.add(round(float(ratio.imag if abs(ratio.imag) > abs(ratio.real) else ratio.real), 3))
    assert {-0.5, 0.5}.issubset(y_eigs_seen)


def test_spin10_higgs_breaking_unbroken_dims_and_hermiticity() -> None:
    basis = Spin10YukawaBasis(device=torch.device("cpu"))
    analyzer = Spin10SMMassAnalyzer(basis)
    extractor = DifferentiableSpin10MassExtractor(basis=basis)
    yv = BatchedSpin10YukawaTexture(extractor, batch_size=2, mode="M3_10_126_120_scpv", seed=7).build_yukawas_and_vevs()
    for key in ("Y10", "Y126", "Y120"):
        mat = yv[key]
        assert mat is not None
        torch.testing.assert_close(mat, mat.conj().transpose(-1, -2), rtol=0.0, atol=1e-13)

    rep_so10 = analyze_higgs_breaking_pattern(basis, stage_name="unbroken", yukawa_vev_matrices=[])
    assert rep_so10.unbroken_dim == 45 and rep_so10.witten_su2_parity == 0
    assert (
        analyze_higgs_breaking_pattern(
            basis,
            stage_name="multi",
            yukawa_vev_matrices=[1e14 * analyzer.M_Delta_R_126, 174.0 * analyzer.M_Hu_10, 10.0 * analyzer.M_Hd_10],
        ).unbroken_dim
        == 15
    )
    assert (
        analyze_higgs_breaking_pattern(
            basis, stage_name="dl", yukawa_vev_matrices=[1e-10 * analyzer.M_Delta_L_126]
        ).unbroken_dim
        == 24
    )
    assert rep_so10.bridge.validity_constraints == []
    assert len(rep_so10.bridge.metric_axioms) == 10


def test_higgs_breaking_schur_fail_closed_and_complex_mass_ratios(monkeypatch: pytest.MonkeyPatch) -> None:
    basis = Spin10YukawaBasis(device=torch.device("cpu"))
    analyzer = Spin10SMMassAnalyzer(basis)

    # 1. Complex mass ratios are emitted as _Abs/_Real/_Imag rather than silently omitted
    m_real = analyzer.extract_fermion_masses(10.0 * analyzer.M_Sigma_u_126 + 2.0 * analyzer.M_Sigma_d_126)
    m_complex = replace(m_real, ratio_nuD_over_u=complex(-3.0, 0.5), ratio_e_over_d=complex(-3.0, 0.0))
    rep_cx = analyze_higgs_breaking_pattern(
        basis,
        stage_name="scpv_complex",
        yukawa_vev_matrices=[analyzer.M_Delta_R_126],
        mass_report=m_complex,
    )
    sym_d = rep_cx.bridge.symbol_dictionary
    assert "Mass_Ratio_e_Over_d" in sym_d
    assert "Mass_Ratio_NuD_Over_u_Abs" in sym_d
    assert "Mass_Ratio_NuD_Over_u_Real" in sym_d
    assert "Mass_Ratio_NuD_Over_u_Imag" in sym_d

    # 2. Failed schur_completeness_ok appends failing check and sets accepted=False
    orig_decomp = higgs_mod.decompose_and_analyze_spinor_rep

    def _bad_schur(*args: Any, **kwargs: Any) -> Any:
        res = orig_decomp(*args, **kwargs)
        return replace(res, schur_completeness_ok=False, schur_invariance_err=0.25)

    monkeypatch.setattr(higgs_mod, "decompose_and_analyze_spinor_rep", _bad_schur)
    rep_fail = analyze_higgs_breaking_pattern(
        basis, stage_name="bad_schur", yukawa_vev_matrices=[analyzer.M_Delta_R_126]
    )
    assert not rep_fail.schur_completeness_ok
    assert not rep_fail.accepted
    assert any(
        c.source_op == "unbroken_schur_decomposition(bad_schur)" and not c.exact_symbolic_match
        for c in rep_fail.bridge.commuting_checks
    )


def test_texture_parameter_codec_full_mode_roundtrip() -> None:
    basis = Spin10YukawaBasis(device=torch.device("cpu"))
    extractor = DifferentiableSpin10MassExtractor(basis)
    for mode in ("M1_10_126", "M3_10_126_120_scpv"):
        codec = TextureParameterCodec(extractor, mode=mode, include_type_ii=False)
        model = BatchedSpin10YukawaTexture(extractor, batch_size=2, mode=mode, include_type_ii=False, seed=3)
        theta = codec.pack(model)
        assert theta.shape == (2, codec.dim)
        model2 = BatchedSpin10YukawaTexture(extractor, batch_size=2, mode=mode, include_type_ii=False, seed=9)
        codec.unpack_into(model2, theta)
        torch.testing.assert_close(codec.pack(model2), theta, rtol=0.0, atol=0.0)


def test_clifford_real_form_generator_feedback_and_bivector_equivariance(tmp_path: Path) -> None:
    dev = torch.device("cpu")
    ckpt_store = ContentAddressedCheckpointStore(tmp_path / "ckpts")
    cl_gen = CliffordRealFormGenerator(seed=42, device=dev)
    ing_cl = cl_gen.ingest_feedback([
        CounterexampleRow(
            feedback_id=1,
            target_hash="a" * 64,
            target_producer="clifford_gatr",
            violation_code="NON_COMPACT_REAL_FORM",
            witness={"clifford_signature": [3, 0], "killing_signature": [2, 1, 0]},
        )
    ])
    assert ing_cl["negatives_ingested"] == 1

    cl_out = train_clifford_bivector_and_feasibility(
        cl_gen, denoiser_sig=(2, 1), denoiser_subalgebra="sl2r",
        steps=45, batch_size=20, checkpoint_store=ckpt_store,
    )
    assert cl_out["feasibility_acc"] >= 0.85
    assert set(cl_out["manifests"].keys()) == {"feasibility", "bivector_denoiser"}

    alg21 = cl_gen.get_algebra((2, 1))
    biv_layer = cl_out["bivector_layer"]
    W_probe, _, _ = cl_gen.sample_denoising_batch((2, 1), "sl2r", batch_size=2)
    Ad_R = alg21.spin_adjoint_matrix(torch.tensor([0.18, -0.12, 0.09], dtype=torch.float64, device=dev))
    with torch.no_grad():
        torch.testing.assert_close(
            biv_layer(W_probe @ Ad_R.T), biv_layer(W_probe) @ Ad_R.T, rtol=0.0, atol=1e-12
        )


def test_spin10_yukawa_m1_inversion_roundtrip_and_feedback(tmp_path: Path) -> None:
    dev = torch.device("cpu")
    blob_store = LocalArtifactStore(tmp_path / "blobs")
    extractor = DifferentiableSpin10MassExtractor(Spin10YukawaBasis(device=dev)).to(dev)
    yk_gen = Spin10YukawaForwardGenerator(extractor, mode="M1_10_126", include_type_ii=False, seed=7)

    m_ref = yk_gen._sample_random_model(1, difficulty=0.5)
    with torch.no_grad():
        masses_ref = m_ref()
        v_ew = m_ref.v_ew_gev
        b_ref = GUTYukawaBoundaryExport(
            bridge_hash="inv_pytest", config_label="M1_10_126|NO|TypeI", v_ew_gev=v_ew,
            Y_u=masses_ref.M_u[0].cpu().numpy() / v_ew,
            Y_d=masses_ref.M_d[0].cpu().numpy() / v_ew,
            Y_e=masses_ref.M_e[0].cpu().numpy() / v_ew,
            Y_nu=masses_ref.M_nu_D[0].cpu().numpy() / v_ew,
            M_R_gev=masses_ref.M_R[0].cpu().numpy(),
            M_L_gev=masses_ref.M_L[0].cpu().numpy(),
            M_nu_light_ev=masses_ref.M_nu_light_ev[0].cpu().numpy(),
        )
    blob_store.put_gut_boundary(b_ref)
    theta_inv = invert_m1_boundary_to_theta(b_ref, extractor, yk_gen.codec, vev_consts=yk_gen.vev_consts)
    assert theta_inv is not None

    m_rec = BatchedSpin10YukawaTexture(extractor, batch_size=1, mode="M1_10_126", v_ew_gev=v_ew).to(dev)
    yk_gen.codec.unpack_into(m_rec, theta_inv.unsqueeze(0))
    with torch.no_grad():
        obs_ref = compute_flavor_observables(masses_ref, ordering="NO")
        obs_rec = compute_flavor_observables(m_rec(), ordering="NO")
        torch.testing.assert_close(obs_ref.m_u_gev, obs_rec.m_u_gev, rtol=0.0, atol=1e-9)
        torch.testing.assert_close(obs_ref.ckm_abs, obs_rec.ckm_abs, rtol=0.0, atol=1e-10)
        torch.testing.assert_close(obs_ref.pmns_abs, obs_rec.pmns_abs, rtol=0.0, atol=1e-10)

    ing_yk = yk_gen.ingest_feedback(
        counterexamples=[
            CounterexampleRow(
                feedback_id=2, target_hash="b" * 64, target_producer="bridge_opt",
                violation_code="NON_PERTURBATIVE_YUKAWA", witness={},
            ),
            CounterexampleRow(
                feedback_id=3, target_hash="c" * 64, target_producer="rg_generator",
                violation_code="COSMO_DESI_SUM_MNU_EXCEEDED", witness={},
            ),
        ],
        blob_store=blob_store,
    )
    assert ing_yk["negatives_ingested"] == 2 and ing_yk["positives_ingested"] == 1


def test_conditional_yukawa_flow_prior_training_and_warm_start(tmp_path: Path) -> None:
    dev = torch.device("cpu")
    ckpt_store = ContentAddressedCheckpointStore(tmp_path / "ckpts")
    extractor = DifferentiableSpin10MassExtractor(Spin10YukawaBasis(device=dev)).to(dev)
    yk_gen = Spin10YukawaForwardGenerator(extractor, mode="M1_10_126", include_type_ii=False, seed=7)

    flow, stats = train_yukawa_flow_prior(
        yk_gen, steps=45, batch_size=24, hidden_dim=48, n_layers=4, checkpoint_store=ckpt_store
    )
    assert stats["final_nll"] < stats["initial_nll"]
    assert stats["manifest"] is not None

    sample_p = yk_gen.sample_synthetic(3)
    t_chk = torch.tensor(np.stack([p.theta for p in sample_p]), dtype=torch.float64, device=dev)
    c_chk = torch.tensor(np.stack([p.condition for p in sample_p]), dtype=torch.float64, device=dev)
    with torch.no_grad():
        z_chk, _ = flow.forward_to_latent(t_chk, c_chk)
        torch.testing.assert_close(t_chk, flow.inverse_from_latent(z_chk, c_chk), rtol=0.0, atol=1e-12)

    flow_reload = ConditionalYukawaFlowPrior(theta_dim=yk_gen.codec.dim, hidden_dim=48, n_layers=4)
    ckpt_store.load_into(flow_reload, stats["manifest"].checkpoint_hash, device=dev, verify_hash=True)

    for ordering in ("NO", "IO"):
        tgt = GUTTargetBenchmarks.nufit60(ordering)  # type: ignore[arg-type]
        warm_m = warm_start_batched_texture(flow_reload, extractor, tgt, batch_size=4, seed=19)
        with torch.no_grad():
            obs_w = compute_flavor_observables(warm_m(), ordering=ordering)  # type: ignore[arg-type]
        assert torch.isfinite(obs_w.m_u_gev).all() and torch.isfinite(obs_w.pmns_sin2_12).all()


def test_yukawa_m3_theta_blob_ingestion_and_counterexample_blob_lookup(tmp_path: Path) -> None:
    dev = torch.device("cpu")
    blob_store = LocalArtifactStore(tmp_path / "m3_blobs")
    ckpt_store = ContentAddressedCheckpointStore(tmp_path / "m3_ckpts")
    extractor = DifferentiableSpin10MassExtractor(Spin10YukawaBasis(device=dev)).to(dev)
    gen_m3 = Spin10YukawaForwardGenerator(
        extractor, mode="M3_10_126_120_scpv", include_type_ii=False, max_replay_chi2=None, seed=11
    )
    gen_m1 = Spin10YukawaForwardGenerator(
        extractor, mode="M1_10_126", include_type_ii=False, max_replay_chi2=None, seed=11
    )

    m_ref = gen_m3._sample_random_model(1, difficulty=0.3)
    with torch.no_grad():
        theta_ref = gen_m3.codec.pack(m_ref)[0].cpu().numpy()
        masses = m_ref()
        v_ew = m_ref.v_ew_gev
        bridge_h = "e" * 64
        b_m3 = GUTYukawaBoundaryExport(
            bridge_hash=bridge_h,
            config_label="M3_10_126_120_scpv|NO|TypeI",
            v_ew_gev=v_ew,
            Y_u=masses.M_u[0].cpu().numpy() / v_ew,
            Y_d=masses.M_d[0].cpu().numpy() / v_ew,
            Y_e=masses.M_e[0].cpu().numpy() / v_ew,
            Y_nu=masses.M_nu_D[0].cpu().numpy() / v_ew,
            M_R_gev=masses.M_R[0].cpu().numpy(),
            M_L_gev=masses.M_L[0].cpu().numpy(),
            M_nu_light_ev=masses.M_nu_light_ev[0].cpu().numpy(),
        )

    blob_store.put_gut_boundary(
        b_m3,
        extra_metadata={
            "theta": [float(x) for x in theta_ref.tolist()],
            "texture_mode": "M3_10_126_120_scpv",
            "include_type_ii": False,
        },
    )
    assert blob_store.verify_all()["corrupt"] == {}

    # M3 generator ingests M3 blob via sidecar theta; M1 generator rejects it cleanly
    assert gen_m1.ingest_verified_blobs(blob_store) == 0
    assert gen_m1.last_skipped_mode_blobs == 1

    ing = gen_m3.ingest_feedback(
        counterexamples=[
            CounterexampleRow(
                feedback_id=99,
                target_hash=bridge_h,
                target_producer="bridge_opt",
                violation_code="NON_PERTURBATIVE_YUKAWA",
                witness={},
            )
        ],
        blob_store=blob_store,
    )
    assert ing == {"negatives_ingested": 1, "positives_ingested": 1}
    neg = gen_m3.replay.sample_negatives(1)[0]
    assert neg.payload["replay_source"] == "blob_lookup"
    np.testing.assert_allclose(neg.payload["theta"], theta_ref, rtol=0.0, atol=1e-12)

    # steps=0 must not clobber/create checkpoints
    _, stats0 = train_yukawa_flow_prior(
        gen_m3, steps=0, batch_size=8, hidden_dim=32, n_layers=2, validate_warm_starts=False, checkpoint_store=ckpt_store
    )
    assert stats0["manifest"] is None
    assert ckpt_store.get_latest_hash(gen_m3.model_family) is None


def test_clifford_expanded_signatures_so22_and_decoupled_curriculum(tmp_path: Path) -> None:
    from intertwiner.clifford_yukawa_generator.real_form import _canonical_subalgebra_frame

    dev = torch.device("cpu")
    ckpt_store = ContentAddressedCheckpointStore(tmp_path / "cl_multi")
    gen = CliffordRealFormGenerator(seed=19, device=dev)

    # Expanded signatures must remain strictly disjoint from p+q=5 OOD signatures (even under (p,q)<->(q,p))
    assert len(gen.signatures) >= 15
    ood_canonical = {(max(p, q), min(p, q)) for p, q in ((5, 0), (4, 1), (3, 2))}
    train_canonical = {(max(p, q), min(p, q)) for p, q in gen.signatures}
    assert train_canonical.isdisjoint(ood_canonical)

    assert _canonical_subalgebra_frame(gen.get_algebra((2, 2)), "so22") is not None
    assert _canonical_subalgebra_frame(gen.get_algebra((3, 2)), "so22") is not None
    assert _canonical_subalgebra_frame(gen.get_algebra((3, 1)), "so22") is None
    assert _canonical_subalgebra_frame(gen.get_algebra((4, 1)), "so22") is None

    # Train non-(2,1) bivector denoiser (3, 0) su2 and verify steps=0 guard
    out0 = train_clifford_bivector_and_feasibility(
        gen, denoiser_sig=(3, 0), denoiser_subalgebra="su2", steps=0, batch_size=8, checkpoint_store=ckpt_store
    )
    assert out0["manifests"] == {}

    out30 = train_clifford_bivector_and_feasibility(
        gen, denoiser_sig=(3, 0), denoiser_subalgebra="su2", steps=12, batch_size=16, checkpoint_store=ckpt_store
    )
    assert out30["rotor_equivariance_err"] < 1e-12
    assert 0.0 <= out30["ood_feasibility_acc"] <= 1.0
    assert ckpt_store.get_latest_hash("clifford_biv_3_0_su2") is not None
