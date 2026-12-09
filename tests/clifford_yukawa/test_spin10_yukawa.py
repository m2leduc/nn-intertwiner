from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import torch

import intertwiner.spin10_yukawa_optimizer.optimizer as opt_mod
from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
from intertwiner.rg_gauge_yukawa import takagi_factorization
from intertwiner.spin10_yukawa_blackboard import (
    GUTYukawaBoundaryExport,
    YukawaAdaptiveHyperparams,
    package_yukawa_fit_as_bridge,
)
from intertwiner.spin10_yukawa_observables import (
    BatchedSpin10YukawaTexture,
    DifferentiableSpin10MassExtractor,
    GUTTargetBenchmarks,
)
from intertwiner.spin10_yukawa_optimizer import OptimizerConfig, optimize_spin10_yukawa_texture
from intertwiner.spin10_yukawa_optimizer.helpers import (
    _clip_grad_per_candidate,
    _reseed_stalled_candidates,
)


def test_spin10_optimizer_helpers_and_flow_warm_start(monkeypatch: pytest.MonkeyPatch) -> None:
    basis = Spin10YukawaBasis(device=torch.device("cpu"))
    extractor = DifferentiableSpin10MassExtractor(basis)
    model = BatchedSpin10YukawaTexture(extractor, batch_size=4, mode="M1_10_126", seed=11)

    _clip_grad_per_candidate(model, 1.0)

    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.full_like(p.data, 100.0)
            p.grad.view(4, -1)[0, 0] = float("nan")
            p.grad.view(4, -1)[1, 0] = float("inf")
    _clip_grad_per_candidate(model, max_norm=0.5)
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    gen = torch.Generator(device=extractor.device).manual_seed(7)

    losses = torch.tensor([float("nan"), 10.0, 2.0, 1.0], dtype=torch.float64)
    assert _reseed_stalled_candidates(model, opt, losses, noise_scale=0.05, gen=gen) == 1

    all_nan = torch.full((4,), float("nan"), dtype=torch.float64)
    assert _reseed_stalled_candidates(model, opt, all_nan, noise_scale=0.05, gen=gen) == 4

    small_model = BatchedSpin10YukawaTexture(extractor, batch_size=2, mode="M1_10_126", seed=13)
    small_opt = torch.optim.AdamW([p for p in small_model.parameters() if p.requires_grad], lr=1e-2)
    assert _reseed_stalled_candidates(small_model, small_opt, torch.tensor([1.0, 2.0]), noise_scale=0.1, gen=gen) == 0

    monkeypatch.setattr(
        opt_mod,
        "warm_start_batched_texture",
        lambda _fp, ext, _tgt, *, batch_size, mode, include_type_ii, flow_fraction, seed: BatchedSpin10YukawaTexture(
            ext, batch_size=batch_size, mode=mode, include_type_ii=include_type_ii, seed=seed
        ),
    )
    cfg = OptimizerConfig(
        mode="M1_10_126",
        ordering="NO",
        batch_size=4,
        adam_steps=2,
        top_k_polish=1,
        lbfgs_steps=2,
        basin_hops=0,
        seed=5,
    )
    res = optimize_spin10_yukawa_texture(
        extractor,
        cfg,
        base_target=GUTTargetBenchmarks.nufit60("NO"),
        flow_prior=object(),
    )
    assert math.isfinite(res.chi2_total) and res.chi2_total >= 0.0


def test_spin10_yukawa_takagi_m3_signs_and_bridge_packaging() -> None:
    rng = np.random.default_rng(2026)
    M_small_raw = 1e-11 * (rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    M_small = 0.5 * (M_small_raw + M_small_raw.T)
    U_tak, s_tak = takagi_factorization(M_small)
    recon = U_tak @ np.diag(s_tak) @ U_tak.T
    np.testing.assert_allclose(recon, M_small, rtol=1e-12, atol=1e-13 * float(np.linalg.norm(M_small)))
    np.testing.assert_allclose(U_tak.conj().T @ U_tak, np.eye(3, dtype=np.complex128), rtol=0.0, atol=1e-13)
    assert np.all(s_tak >= 0.0) and np.all(s_tak[:-1] <= s_tak[1:])

    b_bad = GUTYukawaBoundaryExport(
        bridge_hash="x",
        config_label="M1|NO|TypeI",
        v_ew_gev=174.104,
        Y_u=np.diag([1e-6, 1e-4, 0.05]).astype(np.complex128),
        Y_d=np.diag([1e-6, 1e-5, 1e-3]).astype(np.complex128),
        Y_e=np.diag([1e-6, 1e-4, 2e-3]).astype(np.complex128),
        Y_nu=np.diag([1e-3, 1e-2, 0.05]).astype(np.complex128),
        M_R_gev=np.diag([1e10, 1e11, 1e12]).astype(np.complex128),
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.diag([0.005, 0.010, 0.020]).astype(np.complex128),
    )
    b_neg0 = dataclasses.replace(b_bad, M_L_gev=np.full((3, 3), -0.0 + (-0.0j), dtype=np.complex128))
    assert b_bad.content_hash() == b_neg0.content_hash()
    assert YukawaAdaptiveHyperparams().sum_mnu_policy_io == "planck_2018"

    ex = DifferentiableSpin10MassExtractor(Spin10YukawaBasis(device=torch.device("cpu")))
    m3 = BatchedSpin10YukawaTexture(ex, batch_size=16, mode="M3_10_126_120_scpv", include_type_ii=True, seed=7)
    y126_d = torch.diagonal(m3.build_yukawas_and_vevs()["Y126"].real, dim1=-2, dim2=-1)  # type: ignore[union-attr]
    assert bool((y126_d < 0).any()) and bool((m3.vL_sign < 0).any())
    fit = optimize_spin10_yukawa_texture(
        ex,
        OptimizerConfig(mode="M1_10_126", ordering="NO", batch_size=4, adam_steps=10, top_k_polish=1, lbfgs_steps=5, basin_hops=0),
    )
    assert package_yukawa_fit_as_bridge(ex, fit).higgs_report.unbroken_dim == 9
