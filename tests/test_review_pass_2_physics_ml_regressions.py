from __future__ import annotations

import asyncio
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sympy as sp
import torch
import torch.nn as nn
from pydantic import ValidationError

from intertwiner.blackboard_ast import (
    ExactRational,
    Op,
    Rat,
    ast_to_sympy,
    rat_ast_bounded,
    sympy_to_ast,
)


def test_pass2_clifford_witten_multiscale_and_free_scale_snapping() -> None:
    from intertwiner.clifford_bridge_proposer import (
        CliffordBivectorAlgebra,
        find_clifford_bivector_embedding,
    )
    from intertwiner.clifford_spinor_bridge import (
        CliffordSpinorRepresentation,
        _compute_witten_su2_parity,
        analyze_spinor_embedding,
    )
    from intertwiner.clifford_yukawa_higgs import (
        Spin10SMMassAnalyzer,
        Spin10YukawaBasis,
        analyze_higgs_breaking_pattern,
    )

    # Non-orthogonal reductive Witten SU(2) parity invariance
    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    T = []
    for sk in (s1, s2, s3):
        m = np.zeros((4, 4), dtype=np.complex128)
        m[:2, :2] = -0.5j * sk
        T.append(m)
    Z = np.diag([0.5j, 0.5j, -0.5j, -0.5j])
    for c in (0.0, 1.0, 5.0):
        rho_anom = np.stack([T[0] + c * Z, T[1], T[2], Z], axis=0)
        f_c = np.zeros((4, 4, 4), dtype=np.float64)
        f_c[0, 1, 2] = 1.0
        f_c[1, 0, 2] = -1.0
        f_c[2, 0, 1] = 1.0
        f_c[0, 2, 1] = -1.0
        f_c[1, 2, 0] = 1.0
        f_c[2, 1, 0] = -1.0
        f_c[1, 2, 3] = -c
        f_c[2, 1, 3] = c
        assert _compute_witten_su2_parity(rho_anom, f_c, True) == 1

    # d == 0 guard
    rep4 = CliffordSpinorRepresentation(CliffordBivectorAlgebra(4, 0))
    r0 = analyze_spinor_embedding(rep4, [], [], {}, sector="S+")
    assert r0.sector_dim == 2 and r0.weyl_commutator_err == 0.0

    # Multi-scale Higgs VEV stacking & fast SO(10) Witten parity
    basis = Spin10YukawaBasis()
    sm = Spin10SMMassAnalyzer(basis)
    rep_so10 = analyze_higgs_breaking_pattern(basis, stage_name="unbroken", yukawa_vev_matrices=[])
    assert rep_so10.unbroken_dim == 45 and rep_so10.witten_su2_parity == 0
    assert (
        analyze_higgs_breaking_pattern(
            basis,
            stage_name="multi",
            yukawa_vev_matrices=[1e14 * sm.M_Delta_R_126, 174.0 * sm.M_Hu_10, 10.0 * sm.M_Hd_10],
        ).unbroken_dim
        == 15
    )
    assert (
        analyze_higgs_breaking_pattern(
            basis, stage_name="dl", yukawa_vev_matrices=[1e-10 * sm.M_Delta_L_126]
        ).unbroken_dim
        == 24
    )

    # Free-scale d=1 U(1) & 2D Borel rational snapping
    emb_u1 = find_clifford_bivector_embedding(
        CliffordBivectorAlgebra(3, 0), ["Z"], {}, num_restarts=4, seed=1
    )
    assert emb_u1.exact_symbolic_verified and emb_u1.W_rational is not None
    borel_t = {(1, 2, 2): Fraction(2), (2, 1, 2): Fraction(-2)}
    emb_b = find_clifford_bivector_embedding(
        CliffordBivectorAlgebra(2, 1), ["H", "E"], borel_t, num_restarts=8, seed=1
    )
    assert emb_b.exact_symbolic_verified and emb_b.W_rational is not None


# =============================================================================
# Batch 4 — GNN, SINDy & Yukawa Flow Generators
# =============================================================================


def test_pass2_gnn_zero_smearing_qec_scale_and_qldpc_weights() -> None:
    from intertwiner.equivariant_simplicial_gnn import (
        GaugeEquivariantSimplicialLayer,
        run_qec_tanner_rg_experiment,
        run_su2_simplicial_rg_experiment,
    )
    from intertwiner.gap_lie_verifier import AlgebraicSpecRef
    from intertwiner.gnn_training_generator import (
        QECTannerTrainingGenerator,
        build_default_qldpc_codes,
        su2_2d_invert_plaquette_to_beta,
        su2_2d_wilson_plaquette,
    )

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
        assert (
            abs(su2_2d_invert_plaquette_to_beta(su2_2d_wilson_plaquette(b_true), (2.0, 4.2)) - b_true)
            < 1e-5
        )

    qec_art = run_qec_tanner_rg_experiment(
        AlgebraicSpecRef(canonical_hash="z2", cartan_type="U1"), L=4, n_shots=32
    )
    assert len(qec_art.spec.rg_trajectory) >= 6
    assert qec_art.spec.rg_trajectory[0].scale_log_mu > qec_art.spec.rg_trajectory[-1].scale_log_mu
    assert "K_z2_bare" not in qec_art.spec.rg_trajectory[0].couplings

    qec_gen = QECTannerTrainingGenerator(shots_per_batch=16, seed=3)
    b1 = qec_gen._sample_rare_importance_errors(
        qec_gen.codes["surface_d3"], 0.03, n_shots=1, difficulty=0.5
    )
    assert b1.true_error.shape[0] == 1
    b32 = qec_gen._sample_rare_importance_errors(
        qec_gen.codes["surface_d3"], 0.03, n_shots=32, difficulty=0.5
    )
    assert int((b32.true_error.sum(dim=1) == 0).sum().item()) == 0

    qldpc58 = build_default_qldpc_codes(torch.device("cpu"))["hgp_58_16_3"]
    assert int(qldpc58.logical_z_ops.sum(axis=1).max()) <= 3


def test_pass2_sindy_multiscale_and_generator_guards() -> None:
    from intertwiner.blackboard_controller import CounterexampleRow
    from intertwiner.jet_sindy_poincare import (
        JetDataset,
        discover_unnamed_invariants,
        estimate_intrinsic_dimension_ai_poincare,
        estimate_koopman_eigenvalues_edmd,
    )
    from intertwiner.sindy_training_generator import (
        AmortizedAIPoincareEstimator,
        SINDyTrajectoryGenerator,
        train_sindy_and_amortized_poincare,
    )

    t = np.linspace(0.0, 10.0, 120)
    X_fp = np.column_stack([np.sin(t), -1e7 * np.cos(t)])
    dX_fp = np.column_stack([np.cos(t), 1e7 * np.sin(t)])
    assert (
        len(
            discover_unnamed_invariants(
                JetDataset(("x1", "x2"), 1, (t,), (X_fp,), (dX_fp,), X_fp, dX_fp),
                max_poly_degree=1,
                include_inverse_couplings=False,
            )
        )
        == 0
    )

    X_tr = np.column_stack([1e8 * np.sin(t), -np.sin(t)])
    dX_tr = np.column_stack([1e8 * np.cos(t), -np.cos(t)])
    invs_tr = discover_unnamed_invariants(
        JetDataset(("x1", "x2"), 1, (t,), (X_tr,), (dX_tr,), X_tr, dX_tr),
        max_poly_degree=1,
        include_inverse_couplings=False,
    )
    assert len(invs_tr) == 1 and invs_tr[0].max_drift_dh_dt < 1e-6

    assert (
        estimate_intrinsic_dimension_ai_poincare(X_tr, train_steps=0, n_probes=1, n_sweep=0).ambient_dim
        == 2
    )

    t_nu = np.cumsum(np.concatenate([[0.0], np.linspace(0.05, 0.25, 59)]))
    eigs = estimate_koopman_eigenvalues_edmd(
        t_nu, np.column_stack([np.cos(t_nu), np.sin(t_nu)]), obs_degree=1
    )
    assert any(abs(abs(im) - 1.0) < 0.05 for _, im in eigs)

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


# =============================================================================
# Batch 5 — Controller, CLI, Dashboard, Base & AST/RG Final Hardening
# =============================================================================


def test_pass2_controller_cli_dashboard_and_ast_rg(tmp_path: Path) -> None:
    from intertwiner.blackboard_controller import (
        BlackboardArtifactRow,
        CounterexampleRow,
        InMemoryBlackboardStore,
        OuterSearchController,
    )
    from intertwiner.blackboard_dashboard import YukawaFitRow, _compute_pheno_rollup, _redact_dsn
    from intertwiner.cli import _load_feedback_cursors, _save_feedback_cursors, build_parser
    from intertwiner.rg_beta_generator import (
        FixedPointCandidate,
        MatterMultiplet,
        _classify_fixed_point_stability,
    )
    from intertwiner.training_generators_base import (
        BaseTrainingGenerator,
        CheckpointIntegrityError,
        ContentAddressedCheckpointStore,
        CounterexampleReplayBuffer,
    )

    # Controller catalog & non-destructive counterexample claim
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

    # CLI device + persistent cursors
    assert build_parser().parse_args(["train", "all", "--device", "cuda:0"]).device == "cuda:0"
    _save_feedback_cursors(tmp_path, {"yukawa": 128, "sindy": 96})
    assert _load_feedback_cursors(tmp_path) == {"yukawa": 128, "sindy": 96}

    # Dashboard DSN redaction & finite eta_b guard
    red = _redact_dsn("postgresql://alice:s3cr3t@host:badport/db?password=leak")
    assert "s3cr3t" not in red and "leak" not in red
    inf_row = YukawaFitRow(
        artifact_hash="a" * 64,
        ordering="NO",
        epistemic_state="NUMERICAL_PASS",
        model_version="v1",
        ood_regime_tag="t",
        chi2_gut=1.0,
        chi2_mz=1.0,
        max_abs_y=1.0,
        type_ii_frac=0.0,
        log10_mr1=10.0,
        sum_mnu_mev=60.0,
        m_bb_mev=2.0,
        delta_cp_deg=0.0,
        min_lambda=0.0,
        linked_blobs=0,
        eta_b_x1e10=float("inf"),
    )
    assert _compute_pheno_rollup([inf_row], [])["NO"]["eta_b_pos"] == 0

    # Replay without replacement, checkpoint tag tamper & invalid model_family
    buf = CounterexampleReplayBuffer(seed=42)
    for i in range(10):
        buf.add_negative(f"n{i}", "HIGH_CHI2_FIT", {"i": i}, priority=float(i + 1))
    draw = buf.sample_negatives(6)
    assert len(draw) == 6 and len({s.sample_id for s in draw}) == 6

    cs = ContentAddressedCheckpointStore(tmp_path / "ckpts")
    man = cs.save(nn.Linear(2, 2), model_family="valid_net", producer_module="bridge_opt", step=1)
    mp = cs._meta_path(man.checkpoint_hash)
    mp.write_text(mp.read_text().replace(man.model_version_tag, "forged@00000000"), encoding="utf-8")
    with pytest.raises(CheckpointIntegrityError):
        cs.load_into(nn.Linear(2, 2), man.checkpoint_hash)

    class _DummyGen(BaseTrainingGenerator[int]):
        def sample_synthetic(self, batch_size: int, *, difficulty: float | None = None) -> list[int]:
            return list(range(batch_size))

        def ingest_verified_blobs(self, blob_store: Any, *, limit: int = 64) -> int:
            return 0

        def format_counterexample(self, row: CounterexampleRow) -> dict[str, Any] | None:
            return None

        def decode_positive_replay(self, sample: Any) -> int:
            return 0

    with pytest.raises(ValueError):
        _DummyGen(model_family="../escape", producer_modules=("bridge_opt",))
    dg = _DummyGen(model_family="ok_gen", producer_modules=("bridge_opt",))
    dg.replay.add_negative("x", "HIGH_CHI2_FIT", {})
    mb0 = dg.mix_batch(0)
    assert mb0.synthetic == [] and mb0.counterexamples == []

    # AST & RG final hardening
    r_eta = rat_ast_bounded(6.1e-10)
    assert isinstance(r_eta.value, ExactRational) and r_eta.value.p != 0
    assert ast_to_sympy(Op("pow", sympy_to_ast(sp.I), Rat(2))) == -1
    _, stab = _classify_fixed_point_stability(
        ["a"], [Fraction(1, 10**7)], [[Fraction(1, 1)]], True
    )
    assert stab == "IR_ATTRACTIVE"
    fp = FixedPointCandidate(
        active_couplings=["a"],
        a_star={"a": ExactRational(p=-1, q=1)},
        g_star_approx={"a": None},
        is_physical_positive=False,
        jacobian_eigenvalues_real=[-1.0],
        stability="UNPHYSICAL",
    )
    assert json.dumps(fp.model_dump(mode="json"), allow_nan=False)
    with pytest.raises(ValidationError):
        MatterMultiplet(field_kind="weyl_fermion", factor_weights=((-1, 0),), factor_dims=(3,))
