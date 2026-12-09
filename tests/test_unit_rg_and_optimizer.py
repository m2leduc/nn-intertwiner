from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import intertwiner.rg_beta_generator.solver as rg_solver
import intertwiner.spin10_yukawa_optimizer.optimizer as opt_mod
from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
from intertwiner.rg_beta_generator.solver import (
    _classify_fixed_point_stability,
    find_exact_2loop_fixed_points,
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


def test_rg_fixed_point_stability_and_guards() -> None:
    # m == 1: UNPHYSICAL, IR_ATTRACTIVE, UV_ATTRACTIVE, MARGINAL, SADDLE (with inactive_b_eff)
    assert _classify_fixed_point_stability(["g1"], [Fraction(-1, 2)], [[Fraction(1)]], False)[1] == "UNPHYSICAL"
    assert _classify_fixed_point_stability(["g1"], [Fraction(1, 2)], [[Fraction(2)]], True)[1] == "IR_ATTRACTIVE"
    assert _classify_fixed_point_stability(["g1"], [Fraction(1, 2)], [[Fraction(-2)]], True)[1] == "UV_ATTRACTIVE"
    assert _classify_fixed_point_stability(["g1"], [Fraction(1, 2)], [[Fraction(0)]], True)[1] == "MARGINAL"
    assert (
        _classify_fixed_point_stability(
            ["g1"], [Fraction(1, 2)], [[Fraction(2)]], True, inactive_b_eff=[Fraction(-1)]
        )[1]
        == "SADDLE"
    )
    assert (
        _classify_fixed_point_stability(
            ["g1"], [Fraction(1, 2)], [[Fraction(2)]], True, inactive_b_eff=[Fraction(0)]
        )[1]
        == "MARGINAL"
    )

    # m == 2: SADDLE & UNPHYSICAL
    assert (
        _classify_fixed_point_stability(
            ["g1", "g2"],
            [Fraction(1, 2), Fraction(1, 2)],
            [[Fraction(2), Fraction(0)], [Fraction(0), Fraction(-2)]],
            True,
        )[1]
        == "SADDLE"
    )
    assert (
        _classify_fixed_point_stability(
            ["g1", "g2"],
            [Fraction(-1, 2), Fraction(1, 2)],
            [[Fraction(2), Fraction(0)], [Fraction(0), Fraction(2)]],
            False,
        )[1]
        == "UNPHYSICAL"
    )

    # Kinetic mixing NotImplementedError and >12 couplings ValueError
    fake_rg_km: Any = SimpleNamespace(
        stage_name="km_stage",
        has_kinetic_mixing=True,
        kinetic_mixing_1loop={"u1a,u1b": Fraction(1, 5)},
        coupling_names=["u1a", "u1b"],
    )
    with pytest.raises(NotImplementedError, match="kinetic mixing"):
        find_exact_2loop_fixed_points(fake_rg_km)

    fake_rg_13: Any = SimpleNamespace(
        stage_name="too_many",
        has_kinetic_mixing=False,
        coupling_names=[f"g{i}" for i in range(13)],
    )
    with pytest.raises(ValueError, match="max 12 couplings"):
        find_exact_2loop_fixed_points(fake_rg_13)

    # Ensure rg_solver module reference stays used
    assert hasattr(rg_solver, "find_exact_2loop_fixed_points")


def test_spin10_optimizer_helpers_and_flow_warm_start(monkeypatch: pytest.MonkeyPatch) -> None:
    basis = Spin10YukawaBasis(device=torch.device("cpu"))
    extractor = DifferentiableSpin10MassExtractor(basis)
    model = BatchedSpin10YukawaTexture(extractor, batch_size=4, mode="M1_10_126", seed=11)

    # _clip_grad_per_candidate with no grads is a no-op
    _clip_grad_per_candidate(model, 1.0)

    # Populate NaN/Inf/large grads and verify sanitization + norm clipping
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

    # Partial NaN + worst quartile reseeding
    losses = torch.tensor([float("nan"), 10.0, 2.0, 1.0], dtype=torch.float64)
    replaced = _reseed_stalled_candidates(model, opt, losses, noise_scale=0.05, gen=gen)
    assert replaced >= 1

    # All-NaN recovery path resets all B candidates
    all_nan = torch.full((4,), float("nan"), dtype=torch.float64)
    replaced_all = _reseed_stalled_candidates(model, opt, all_nan, noise_scale=0.05, gen=gen)
    assert replaced_all == 4

    # Batch size < 4 returns 0
    small_model = BatchedSpin10YukawaTexture(extractor, batch_size=2, mode="M1_10_126", seed=13)
    small_opt = torch.optim.AdamW([p for p in small_model.parameters() if p.requires_grad], lr=1e-2)
    assert _reseed_stalled_candidates(small_model, small_opt, torch.tensor([1.0, 2.0]), noise_scale=0.1, gen=gen) == 0

    # Minimal optimize_spin10_yukawa_texture with mocked flow_prior warm start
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
    assert res.chi2_total >= 0.0
