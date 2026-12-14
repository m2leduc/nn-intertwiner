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
    compute_flavor_observables,
    compute_gut_chi2_loss,
)
from intertwiner.spin10_yukawa_observables.observables import _takagi_ascending
from intertwiner.spin10_yukawa_optimizer import (
    OptimizerConfig,
    evaluate_viability,
    optimize_spin10_yukawa_texture,
)
from intertwiner.spin10_yukawa_optimizer.helpers import (
    _clip_grad_per_candidate,
    _polish_lbfgs,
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


def test_flow_prior_m3_preserves_sign_buffers_and_stage3_respects_lbfgs_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    basis = Spin10YukawaBasis(device=torch.device("cpu"))
    extractor = DifferentiableSpin10MassExtractor(basis)
    target = GUTTargetBenchmarks.nufit60("NO")

    # Build a deterministic m_flow with all-positive signs and very poor chi2,
    # while m_rand slot 15 carries sign sector (-1, -1, -1) and vL_sign = -1.
    def _bad_flow(
        _fp: object,
        ext: DifferentiableSpin10MassExtractor,
        _tgt: GUTTargetBenchmarks,
        *,
        batch_size: int,
        mode: str,
        include_type_ii: bool,
        flow_fraction: float,
        seed: int,
    ) -> BatchedSpin10YukawaTexture:
        m = BatchedSpin10YukawaTexture(
            ext,
            batch_size=batch_size,
            mode=mode,  # type: ignore[arg-type]
            include_type_ii=include_type_ii,
            v_ew_gev=_tgt.v_ew_gev,
            seed=seed,
        )
        with torch.no_grad():
            m.y126_diag_signs.fill_(1.0)
            m.vL_sign.fill_(1.0)
            m.y10_re.fill_(1e4)
        return m

    monkeypatch.setattr(opt_mod, "warm_start_batched_texture", _bad_flow)

    seed = 23
    m_rand_ref = BatchedSpin10YukawaTexture(
        extractor,
        batch_size=16,
        mode="M3_10_126_120_scpv",
        include_type_ii=True,
        v_ew_gev=target.v_ew_gev,
        seed=seed + 313,
    )
    # Pick the actual best candidate among m_rand_ref's 16 sign sectors, and ensure
    # its sign sector differs from (+1, +1, +1) / +1 by forcing all other slots high.
    orig_cls = opt_mod.BatchedSpin10YukawaTexture

    class _RiggedBatched(orig_cls):  # type: ignore[valid-type, misc]
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            if kwargs.get("batch_size") == 16 and kwargs.get("seed") == seed + 313:
                with torch.no_grad():
                    self.y10_re[:15].fill_(1e4)

    monkeypatch.setattr(opt_mod, "BatchedSpin10YukawaTexture", _RiggedBatched)

    with torch.no_grad():
        m_rand_ref.y10_re[:15].fill_(1e4)
        masses_ref, d_ref = m_rand_ref.forward_with_yukawas()
        _, brk_ref = compute_gut_chi2_loss(
            compute_flavor_observables(masses_ref, ordering="NO"),
            target,
            yukawas=d_ref,
            reg_weight=10.0,
        )
        expected_chi2 = float(brk_ref["chi2_total"][15].item())
        expected_y126_signs = m_rand_ref.y126_diag_signs[15:16].clone()
        expected_vl_sign = m_rand_ref.vL_sign[15:16].clone()

    torch.testing.assert_close(expected_y126_signs, torch.tensor([[-1.0, -1.0, -1.0]], dtype=torch.float64))
    torch.testing.assert_close(expected_vl_sign, torch.tensor([-1.0], dtype=torch.float64))

    cfg = OptimizerConfig(
        mode="M3_10_126_120_scpv",
        ordering="NO",
        include_type_ii=True,
        batch_size=16,
        adam_steps=0,
        top_k_polish=1,
        lbfgs_steps=0,
        basin_hops=0,
        seed=seed,
    )
    fit = optimize_spin10_yukawa_texture(extractor, cfg, base_target=target, flow_prior=object())
    torch.testing.assert_close(fit.state_dict["y126_diag_signs"], expected_y126_signs)
    torch.testing.assert_close(fit.state_dict["vL_sign"], expected_vl_sign)
    assert fit.chi2_total == pytest.approx(expected_chi2, rel=1e-12, abs=1e-12)

    # Verify Stage 3 respects lbfgs_steps=0 and scales max_iter properly when > 0
    monkeypatch.setattr(opt_mod, "BatchedSpin10YukawaTexture", orig_cls)
    recorded_iters: list[int] = []

    def _spy_polish(
        single: BatchedSpin10YukawaTexture,
        tgt: GUTTargetBenchmarks,
        *,
        max_iter: int = 80,
        reg_weight: float = 10.0,
    ) -> float:
        recorded_iters.append(max_iter)
        return _polish_lbfgs(single, tgt, max_iter=0, reg_weight=reg_weight)

    monkeypatch.setattr(opt_mod, "_polish_lbfgs", _spy_polish)

    optimize_spin10_yukawa_texture(
        extractor,
        OptimizerConfig(
            mode="M1_10_126", ordering="NO", batch_size=2, adam_steps=0, top_k_polish=1, lbfgs_steps=0, basin_hops=2
        ),
        base_target=target,
    )
    assert recorded_iters == [0, 0, 0]

    recorded_iters.clear()
    optimize_spin10_yukawa_texture(
        extractor,
        OptimizerConfig(
            mode="M1_10_126", ordering="NO", batch_size=2, adam_steps=0, top_k_polish=1, lbfgs_steps=10, basin_hops=1
        ),
        base_target=target,
    )
    assert recorded_iters == [10, 20]

    recorded_iters.clear()
    optimize_spin10_yukawa_texture(
        extractor,
        OptimizerConfig(
            mode="M1_10_126", ordering="NO", batch_size=2, adam_steps=0, top_k_polish=1, lbfgs_steps=60, basin_hops=1
        ),
        base_target=target,
    )
    assert recorded_iters == [60, 30]


def test_differentiable_takagi_gradcheck_and_degenerate_train_eval_parity() -> None:
    rng = np.random.default_rng(77)
    A = rng.normal(size=(2, 3, 3)) + 1j * rng.normal(size=(2, 3, 3))
    M_gen = torch.tensor(0.5 * (A + np.swapaxes(A, -1, -2)), dtype=torch.complex128, requires_grad=True)
    w_re = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=torch.float64)
    w_im = torch.tensor([[0.5, -1.0, 0.2], [1.3, 0.7, -0.4], [-0.6, 0.8, 1.1]], dtype=torch.float64)

    def _loss_fn(x: torch.Tensor) -> torch.Tensor:
        u, s = _takagi_ascending(x)
        u_sq = u * u
        return torch.sum(s ** 2) + torch.sum(u_sq.real * w_re) + torch.sum(u_sq.imag * w_im)

    assert torch.autograd.gradcheck(_loss_fn, (M_gen,), eps=1e-6, atol=1e-6, rtol=1e-5)

    # Degenerate off-diagonal block (diag(U^H M U^*) can vanish) and complex rotated IO degeneracy
    Q = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))[0]
    M_io_deg = Q @ np.diag([0.001, 0.05, 0.05]) @ Q.T
    M_swap = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 2.0]], dtype=np.complex128)
    M_zero = np.zeros((3, 3), dtype=np.complex128)
    M_batch = torch.tensor(
        np.stack([M_swap, M_io_deg, M_zero], axis=0),
        dtype=torch.complex128,
        requires_grad=True,
    )

    u_tr, s_tr = _takagi_ascending(M_batch)
    with torch.no_grad():
        u_ev, s_ev = _takagi_ascending(M_batch)

    recon_tr = torch.matmul(torch.matmul(u_tr, torch.diag_embed(s_tr.to(torch.complex128))), u_tr.transpose(-1, -2))
    torch.testing.assert_close(recon_tr, M_batch, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(u_tr, u_ev, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(s_tr, s_ev, rtol=1e-12, atol=1e-12)

    _loss_fn(M_batch).backward()
    assert M_batch.grad is not None and torch.isfinite(M_batch.grad).all()


def test_evaluate_viability_rejects_nan_and_inf_yukawas() -> None:
    basis = Spin10YukawaBasis(device=torch.device("cpu"))
    extractor = DifferentiableSpin10MassExtractor(basis)
    target = GUTTargetBenchmarks.nufit60("NO")
    model = BatchedSpin10YukawaTexture(extractor, batch_size=1, mode="M1_10_126", seed=5)
    with torch.no_grad():
        masses, yukawas = model.forward_with_yukawas()
        obs = compute_flavor_observables(masses, ordering="NO")

    # 1. NaN inside Y120 (even when Y10, Y126 are finite and v120 is None)
    y120_nan = torch.zeros((1, 3, 3), dtype=torch.complex128)
    y120_nan[0, 0, 1] = complex(float("nan"), 0.0)
    rep_nan_y120 = evaluate_viability(masses, obs, {**yukawas, "Y120": y120_nan}, target)
    assert math.isnan(rep_nan_y120.max_yukawa_abs)
    assert math.isnan(rep_nan_y120.max_yukawa_spec)
    assert not rep_nan_y120.is_perturbative
    assert not rep_nan_y120.all_gates_passed

    # 2. NaN inside Y10 followed by finite Y126 must stay NaN (never overwritten by max(nan, val))
    y10_nan = yukawas["Y10"].clone()  # type: ignore[union-attr]
    y10_nan[0, 1, 2] = complex(0.0, float("nan"))
    rep_nan_y10 = evaluate_viability(masses, obs, {**yukawas, "Y10": y10_nan}, target)
    assert math.isnan(rep_nan_y10.max_yukawa_abs)
    assert math.isnan(rep_nan_y10.max_yukawa_spec)
    assert not rep_nan_y10.is_perturbative

    # 3. Inf inside Y126 fails perturbativity cleanly without crashing svdvals
    y126_inf = yukawas["Y126"].clone()  # type: ignore[union-attr]
    y126_inf[0, 0, 0] = complex(float("inf"), 0.0)
    rep_inf_y126 = evaluate_viability(masses, obs, {**yukawas, "Y126": y126_inf}, target)
    assert math.isinf(rep_inf_y126.max_yukawa_abs)
    assert math.isinf(rep_inf_y126.max_yukawa_spec)
    assert not rep_inf_y126.is_perturbative
    assert not rep_inf_y126.all_gates_passed


def test_m3_type_i_canonical_vl_sign_and_secondary_sector_harvesting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from intertwiner.spin10_yukawa_blackboard.shooting_helpers import extract_fit_sign_sector

    basis = Spin10YukawaBasis(device=torch.device("cpu"))
    extractor = DifferentiableSpin10MassExtractor(basis)
    target = GUTTargetBenchmarks.nufit60("NO")

    # 1. In M3 Type-I (include_type_ii=False), vL_sign is physically inert and must stay +1.0
    m3_t1 = BatchedSpin10YukawaTexture(
        extractor, batch_size=16, mode="M3_10_126_120_scpv", include_type_ii=False, seed=9
    )
    torch.testing.assert_close(m3_t1.vL_sign, torch.ones(16, dtype=torch.float64))

    # 2. Stub _polish_lbfgs so multiple distinct M3 sectors finish under the 50.0 cutoff
    call_losses = iter([4.0, 7.5, 9.0, 12.0, 60.0, 15.0, 20.0, 25.0])

    def _fake_polish(
        _cand: BatchedSpin10YukawaTexture,
        _tgt: GUTTargetBenchmarks,
        *,
        max_iter: int,
        reg_weight: float,
    ) -> float:
        return next(call_losses, 80.0)

    monkeypatch.setattr(opt_mod, "_polish_lbfgs", _fake_polish)
    fit = optimize_spin10_yukawa_texture(
        extractor,
        OptimizerConfig(
            mode="M3_10_126_120_scpv",
            ordering="NO",
            include_type_ii=False,
            batch_size=16,
            adam_steps=0,
            top_k_polish=6,
            lbfgs_steps=0,
            basin_hops=0,
            seed=17,
        ),
        base_target=target,
    )
    primary_sec = extract_fit_sign_sector(fit)
    assert primary_sec[3] == 1
    assert 1 <= len(fit.secondary_fits) <= 3
    sec_keys = [extract_fit_sign_sector(sf) for sf in fit.secondary_fits]
    assert primary_sec not in sec_keys
    assert len(set(sec_keys)) == len(sec_keys)
    assert all(k[3] == 1 for k in sec_keys)


def test_opt2_cached_target_and_io_perm_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """OPT-2: cached target log-pulls and IO permutation are bit-identical with 0 warm allocations."""
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    orig_tensor = torch.tensor
    for dev in devices:
        basis = Spin10YukawaBasis(device=dev)
        extractor = DifferentiableSpin10MassExtractor(basis).to(dev)
        for ordering in ("NO", "IO"):
            target = GUTTargetBenchmarks.nufit60(ordering)  # type: ignore[arg-type]
            m1 = BatchedSpin10YukawaTexture(
                extractor, batch_size=4, mode="M1_10_126", ordering=ordering, seed=31  # type: ignore[arg-type]
            ).to(dev)
            masses, d = m1.forward_with_yukawas()
            obs = compute_flavor_observables(masses, ordering=ordering)  # type: ignore[arg-type]
            loss_cached, brk_cached = compute_gut_chi2_loss(obs, target, yukawas=d, reg_weight=10.0)

            # Compare bit-exact against uncached formula
            eps = 1e-18
            for key, pred, tgt_vals, rel_vals in (
                ("chi2_u", obs.m_u_gev, target.m_u_gev, target.rel_err_u),
                ("chi2_d", obs.m_d_gev, target.m_d_gev, target.rel_err_d),
                ("chi2_e", obs.m_e_gev, target.m_e_gev, target.rel_err_e),
            ):
                t_ref = torch.tensor(tgt_vals, dtype=torch.float64, device=dev)
                s_ref = torch.tensor(rel_vals, dtype=torch.float64, device=dev)
                ref_pull = torch.sum(((torch.log(torch.clamp(pred, min=eps)) - torch.log(t_ref)) / s_ref) ** 2, dim=-1)
                torch.testing.assert_close(brk_cached[key], ref_pull, atol=0.0, rtol=0.0)

            loss_cached.sum().backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m1.parameters() if p.requires_grad)

            # Warm second call must perform 0 torch.tensor allocations inside chi2 + IO ordering
            alloc_count = 0

            def _counting_tensor(*args: object, **kwargs: object) -> torch.Tensor:
                nonlocal alloc_count
                alloc_count += 1
                return orig_tensor(*args, **kwargs)  # type: ignore[arg-type]

            monkeypatch.setattr(torch, "tensor", _counting_tensor)
            try:
                m2, d2 = m1.forward_with_yukawas()
                obs2 = compute_flavor_observables(m2, ordering=ordering)  # type: ignore[arg-type]
                loss_warm, _ = compute_gut_chi2_loss(obs2, target, yukawas=d2, reg_weight=10.0)
            finally:
                monkeypatch.setattr(torch, "tensor", orig_tensor)

            assert alloc_count == 0
            torch.testing.assert_close(loss_warm, loss_cached, atol=0.0, rtol=0.0)


def test_opt1_cpu_clone_evaluator_and_lbfgs_parity() -> None:
    """OPT-1: cached CPU extractor clone matches CUDA to 1e-12 and L-BFGS parity holds (<1e-6)."""
    from intertwiner.spin10_yukawa_optimizer.helpers import _polish_lbfgs

    cpu_basis = Spin10YukawaBasis(device=torch.device("cpu"))
    cpu_ex = DifferentiableSpin10MassExtractor(cpu_basis)
    assert cpu_ex.to_cpu_clone() is cpu_ex

    if not torch.cuda.is_available():
        return

    cuda_dev = torch.device("cuda")
    cuda_basis = Spin10YukawaBasis(device=cuda_dev)
    cuda_ex = DifferentiableSpin10MassExtractor(cuda_basis).to(cuda_dev)
    orig_keys = set(cuda_ex.state_dict().keys())
    cloned = cuda_ex.to_cpu_clone()
    assert cloned is cuda_ex.to_cpu_clone()
    assert cloned.device.type == "cpu"
    assert set(cuda_ex.state_dict().keys()) == orig_keys

    target = GUTTargetBenchmarks.nufit60("NO")
    m_cuda = BatchedSpin10YukawaTexture(
        cuda_ex, batch_size=1, mode="M3_10_126_120_scpv", ordering="NO", include_type_ii=True, seed=19
    ).to(cuda_dev)
    m_cpu = BatchedSpin10YukawaTexture(
        cloned, batch_size=1, mode="M3_10_126_120_scpv", ordering="NO", include_type_ii=True, seed=19
    )
    m_cpu.load_state_dict({k: v.detach().cpu().clone() for k, v in m_cuda.state_dict().items()}, strict=True)

    # 1. Single-step evaluator & gradient parity to 1e-12
    masses_g, d_g = m_cuda.forward_with_yukawas()
    loss_g, _ = compute_gut_chi2_loss(
        compute_flavor_observables(masses_g, ordering="NO"), target, yukawas=d_g, reg_weight=10.0
    )
    loss_g.sum().backward()

    masses_c, d_c = m_cpu.forward_with_yukawas()
    loss_c, _ = compute_gut_chi2_loss(
        compute_flavor_observables(masses_c, ordering="NO"), target, yukawas=d_c, reg_weight=10.0
    )
    loss_c.sum().backward()

    torch.testing.assert_close(masses_c.M_u, masses_g.M_u.cpu(), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(masses_c.M_nu_light_ev, masses_g.M_nu_light_ev.cpu(), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(loss_c, loss_g.cpu(), rtol=1e-12, atol=1e-12)
    for (_, pg), (_, pc) in zip(m_cuda.named_parameters(), m_cpu.named_parameters(), strict=True):
        if pg.requires_grad:
            assert pg.grad is not None and pc.grad is not None
            torch.testing.assert_close(pc.grad, pg.grad.cpu(), rtol=1e-11, atol=1e-11)

    # 2. Direct _polish_lbfgs CPU vs CUDA parity on identical state_dict
    val_cuda = _polish_lbfgs(m_cuda, target, max_iter=20, reg_weight=10.0)
    val_cpu = _polish_lbfgs(m_cpu, target, max_iter=20, reg_weight=10.0)
    assert math.isfinite(val_cuda) and math.isfinite(val_cpu)
    assert abs(val_cpu - val_cuda) / max(1.0, abs(val_cuda)) < 1e-6


def test_opt1_parallel_stage2_deterministic_and_restores_threads() -> None:
    """OPT-1: parallel CPU process-pool Stage-2 matches serial bit-for-bit and cleans up."""
    from intertwiner.spin10_yukawa_optimizer.cpu_pool import shutdown_cpu_lbfgs_pool
    from intertwiner.spin10_yukawa_optimizer.helpers import (
        _extract_single_candidate,
        _polish_lbfgs,
        _polish_stage2_candidates,
    )

    basis = Spin10YukawaBasis(device=torch.device("cpu"))
    extractor = DifferentiableSpin10MassExtractor(basis)
    target = GUTTargetBenchmarks.nufit60("NO")
    batched = BatchedSpin10YukawaTexture(
        extractor, batch_size=4, mode="M1_10_126", ordering="NO", seed=23
    )

    cands_a = [_extract_single_candidate(batched, i) for i in range(4)]
    cands_b = [_extract_single_candidate(batched, i) for i in range(4)]
    cands_s = [_extract_single_candidate(batched, i) for i in range(4)]

    orig_threads = torch.get_num_threads()
    try:
        res_a = _polish_stage2_candidates(cands_a, target, max_iter=10, reg_weight=10.0)
        res_b = _polish_stage2_candidates(cands_b, target, max_iter=10, reg_weight=10.0)
        res_s = [(_polish_lbfgs(c, target, max_iter=10, reg_weight=10.0), c) for c in cands_s]
        assert torch.get_num_threads() == orig_threads
        assert len(res_a) == len(res_b) == len(res_s) == 4
        for (va, ma), (vb, mb), (vs, ms) in zip(res_a, res_b, res_s, strict=True):
            assert va == vb == vs
            for k, ta in ma.state_dict().items():
                torch.testing.assert_close(ta, mb.state_dict()[k], atol=0.0, rtol=0.0)
                torch.testing.assert_close(ta, ms.state_dict()[k], atol=0.0, rtol=0.0)

        # Exception propagation on custom polish_fn must still restore thread count cleanly
        def _boom(*_args: object, **_kwargs: object) -> float:
            raise RuntimeError("injected polish failure")

        cands_err = [_extract_single_candidate(batched, i) for i in range(2)]
        with pytest.raises(RuntimeError, match="injected polish failure"):
            _polish_stage2_candidates(cands_err, target, max_iter=5, reg_weight=10.0, polish_fn=_boom)
        assert torch.get_num_threads() == orig_threads
    finally:
        shutdown_cpu_lbfgs_pool()
