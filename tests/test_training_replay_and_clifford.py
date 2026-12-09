from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

# =============================================================================
# 1. training_generators_base.py — Replay Buffer, Curriculum & Checkpointing
# =============================================================================

def test_replay_buffer_curriculum_and_checkpoint_integrity(tmp_path: Path) -> None:
    from intertwiner.training_generators_base import (
        CheckpointIntegrityError,
        ContentAddressedCheckpointStore,
        CounterexampleReplayBuffer,
        CurriculumState,
    )

    # Priority-based eviction & histogram
    buf = CounterexampleReplayBuffer(max_negatives=4, max_positives=3, seed=7)
    for idx in range(6):
        buf.add_negative(
            f"neg_{idx}",
            "NON_PERTURBATIVE_YUKAWA" if idx % 2 == 0 else "LEAN4_PROOF_REJECTED",
            {"idx": idx},
            priority=float(idx + 1),
        )
    assert buf.num_negatives == 4
    assert {s.payload["idx"] for s in buf._negatives.values()} == {2, 3, 4, 5}
    assert sum(buf.violation_histogram().values()) == 4
    assert len(buf.sample_negatives(2)) == 2

    # Curriculum stage promotion once pass rate exceeds threshold
    cur = CurriculumState(stage=0, max_stage=3)
    promoted = False
    for _ in range(15):
        promoted = cur.update(loss=0.2, pass_rate=0.95) or promoted
    assert promoted and cur.stage >= 1 and cur.difficulty > 0.0

    # Content-addressed checkpointing: deduplication, exact reload & tamper rejection
    cstore = ContentAddressedCheckpointStore(tmp_path)
    m1 = nn.Sequential(
        nn.Linear(4, 8, dtype=torch.float64),
        nn.SiLU(),
        nn.Linear(8, 2, dtype=torch.float64),
    )
    man1 = cstore.save(
        m1,
        model_family="unit_net",
        producer_module="bridge_opt",
        step=5,
        metrics={"loss": 0.12},
        curriculum=cur,
        arch_config={"hidden": 8},
    )
    man2 = cstore.save(
        m1,
        model_family="unit_net",
        producer_module="bridge_opt",
        step=5,
        metrics={"loss": 0.12},
        curriculum=cur,
        arch_config={"hidden": 8},
    )
    assert (not man1.already_existed) and man2.already_existed
    assert man1.checkpoint_hash == man2.checkpoint_hash
    assert man1.model_version_tag == f"unit_net@{man1.checkpoint_hash[:8]}"
    assert cstore.get_latest_hash("unit_net") == man1.checkpoint_hash

    m2 = nn.Sequential(
        nn.Linear(4, 8, dtype=torch.float64),
        nn.SiLU(),
        nn.Linear(8, 2, dtype=torch.float64),
    )
    cstore.load_into(m2, man1.checkpoint_hash, verify_hash=True)
    for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
        assert torch.equal(p1, p2)

    # Tamper with stored weights -> CheckpointIntegrityError
    pt_path = cstore.root / man1.rel_path
    bundle = torch.load(pt_path, map_location="cpu", weights_only=True)
    bundle["state_dict"]["0.weight"][0, 0] += 1e-4
    torch.save(bundle, pt_path)
    with pytest.raises(CheckpointIntegrityError):
        cstore.load_into(m2, man1.checkpoint_hash, verify_hash=True)

# =============================================================================
# 2. clifford_yukawa_generator.py — Real-Form Denoiser, M1 Inversion & Flow Prior
# =============================================================================

def test_clifford_real_form_and_yukawa_flow_generator(tmp_path: Path) -> None:
    from intertwiner.blackboard_controller import CounterexampleRow
    from intertwiner.clifford_yukawa_generator import (
        CliffordRealFormGenerator,
        ConditionalYukawaFlowPrior,
        Spin10YukawaForwardGenerator,
        invert_m1_boundary_to_theta,
        train_clifford_bivector_and_feasibility,
        train_yukawa_flow_prior,
        warm_start_batched_texture,
    )
    from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
    from intertwiner.off_blackboard_store import LocalArtifactStore
    from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport
    from intertwiner.spin10_yukawa_observables import (
        BatchedSpin10YukawaTexture,
        DifferentiableSpin10MassExtractor,
        GUTTargetBenchmarks,
        compute_flavor_observables,
    )
    from intertwiner.training_generators_base import ContentAddressedCheckpointStore

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_store = ContentAddressedCheckpointStore(tmp_path / "ckpts")
    blob_store = LocalArtifactStore(tmp_path / "blobs")

    # A. Clifford real-form screen + Spin(2,1) equivariant bivector denoiser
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

    # Exact post-training Spin(2,1) equivariance (< 1e-12)
    alg21 = cl_gen.get_algebra((2, 1))
    biv_layer = cl_out["bivector_layer"]
    W_probe, _, _ = cl_gen.sample_denoising_batch((2, 1), "sl2r", batch_size=2)
    Ad_R = alg21.spin_adjoint_matrix(torch.tensor([0.18, -0.12, 0.09], dtype=torch.float64, device=dev))
    with torch.no_grad():
        eq_err = float(torch.max(torch.abs(biv_layer(W_probe @ Ad_R.T) - biv_layer(W_probe) @ Ad_R.T)).item())
    assert eq_err < 1e-12

    # B. Exact M1 Takagi/Georgi-Jarlskog blob inversion + ConditionalYukawaFlowPrior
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
        assert float(torch.max(torch.abs(obs_ref.m_u_gev - obs_rec.m_u_gev)).item()) < 1e-9
        assert float(torch.max(torch.abs(obs_ref.ckm_abs - obs_rec.ckm_abs)).item()) < 1e-10
        assert float(torch.max(torch.abs(obs_ref.pmns_abs - obs_rec.pmns_abs)).item()) < 1e-10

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

    flow, stats = train_yukawa_flow_prior(
        yk_gen, steps=45, batch_size=24, hidden_dim=48, n_layers=4, checkpoint_store=ckpt_store
    )
    assert stats["final_nll"] < stats["initial_nll"]
    assert stats["manifest"] is not None

    # Exact RealNVP invertibility (< 1e-12), checkpoint reload & NO/IO warm-start
    sample_p = yk_gen.sample_synthetic(3)
    t_chk = torch.tensor(np.stack([p.theta for p in sample_p]), dtype=torch.float64, device=dev)
    c_chk = torch.tensor(np.stack([p.condition for p in sample_p]), dtype=torch.float64, device=dev)
    with torch.no_grad():
        z_chk, _ = flow.forward_to_latent(t_chk, c_chk)
        assert float(torch.max(torch.abs(t_chk - flow.inverse_from_latent(z_chk, c_chk))).item()) < 1e-12

    flow_reload = ConditionalYukawaFlowPrior(theta_dim=yk_gen.codec.dim, hidden_dim=48, n_layers=4)
    ckpt_store.load_into(flow_reload, stats["manifest"].checkpoint_hash, device=dev, verify_hash=True)

    for ordering in ("NO", "IO"):
        tgt = GUTTargetBenchmarks.nufit60(ordering)  # type: ignore[arg-type]
        warm_m = warm_start_batched_texture(flow_reload, extractor, tgt, batch_size=4, seed=19)
        with torch.no_grad():
            obs_w = compute_flavor_observables(warm_m(), ordering=ordering)  # type: ignore[arg-type]
        assert torch.isfinite(obs_w.m_u_gev).all() and torch.isfinite(obs_w.pmns_sin2_12).all()

# =============================================================================
# 3. gnn_training_generator.py — SU(2) 2-Loop RG & Multi-Code CSS/qLDPC Tanner BP
# =============================================================================

