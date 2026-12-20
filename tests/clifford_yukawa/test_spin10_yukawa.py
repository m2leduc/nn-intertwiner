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


def test_opt3_gpu_jacobi_takagi_adversarial_zero_sync_and_gradcheck(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPT-3: FP64 Jacobi Takagi handles all degeneracies to 1e-12 with 0 CUDA .item() syncs."""
    from intertwiner.spin10_yukawa_observables.takagi_torch import (
        _svd_ascending,
        _takagi_exact_batch,
        _takagi_jacobi_refine,
    )

    rng = np.random.default_rng(2026)
    Q = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))[0]
    Q2 = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))[0]
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    adv_np = np.stack(
        [
            Q @ np.diag([1.0, 1.0, 1.0]) @ Q.T,  # exact 3-fold degeneracy
            Q2 @ np.diag([0.001, 0.05, 0.05]) @ Q2.T,  # exact 2-fold IO degeneracy
            Q @ np.diag([0.05, 0.05 * (1.0 + 1e-12), 0.12]) @ Q.T,  # near-degenerate 1e-12
            np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 2.0]], dtype=np.complex128),
            np.zeros((3, 3), dtype=np.complex128),  # zero matrix
            0.5 * (A + A.T),  # generic complex symmetric
        ],
        axis=0,
    )

    # 1. Verify _takagi_jacobi_refine directly on CPU (always runs in CI)
    M_cpu = torch.tensor(adv_np, dtype=torch.complex128)
    U0, _ = _svd_ascending(M_cpu)
    S0 = torch.matmul(torch.matmul(U0.conj().transpose(-1, -2), M_cpu), U0.conj())
    m_fin = torch.ones((M_cpu.shape[0],), dtype=torch.bool)
    u_j, s_j = _takagi_jacobi_refine(U0, S0, m_fin, n_sweeps=6)
    _, s_ref = _takagi_exact_batch(M_cpu)
    recon_j = torch.matmul(torch.matmul(u_j, torch.diag_embed(s_j.to(torch.complex128))), u_j.transpose(-1, -2))
    torch.testing.assert_close(recon_j, M_cpu, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        torch.matmul(u_j.conj().transpose(-1, -2), u_j),
        torch.eye(3, dtype=torch.complex128).expand_as(u_j),
        rtol=1e-12,
        atol=1e-12,
    )
    torch.testing.assert_close(s_j, s_ref, rtol=1e-12, atol=1e-12)

    if not torch.cuda.is_available():
        return

    # 2. Verify CUDA _TakagiAutogradFunction: 0 .item() syncs, 1e-12 accuracy, and gradcheck
    dev = torch.device("cuda")
    M_gpu = torch.tensor(adv_np, dtype=torch.complex128, device=dev, requires_grad=True)
    cuda_item_syncs = 0
    orig_item = torch.Tensor.item

    def _counted_item(self: torch.Tensor) -> int | float | bool:
        nonlocal cuda_item_syncs
        if self.device.type == "cuda":
            cuda_item_syncs += 1
        return orig_item(self)

    monkeypatch.setattr(torch.Tensor, "item", _counted_item)
    try:
        u_g, s_g = _takagi_ascending(M_gpu)
    finally:
        monkeypatch.setattr(torch.Tensor, "item", orig_item)

    assert cuda_item_syncs == 0
    recon_g = torch.matmul(torch.matmul(u_g, torch.diag_embed(s_g.to(torch.complex128))), u_g.transpose(-1, -2))
    torch.testing.assert_close(recon_g.cpu(), M_cpu, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(s_g.cpu(), s_ref, rtol=1e-12, atol=1e-12)

    # Gradcheck on CUDA in float64/complex128
    M_gc = torch.tensor(adv_np[5:6], dtype=torch.complex128, device=dev, requires_grad=True)
    w_re = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=torch.float64, device=dev)

    def _gpu_loss(x: torch.Tensor) -> torch.Tensor:
        u_x, s_x = _takagi_ascending(x)
        return torch.sum(s_x ** 2) + torch.sum((u_x * u_x).real * w_re)

    assert torch.autograd.gradcheck(_gpu_loss, (M_gc,), eps=1e-6, atol=1e-6, rtol=1e-5)


def test_opt3_eigvalsh_spectral_norm_and_stacked_svd_parity() -> None:
    """OPT-3: eigvalsh spectral norm matches svdvals (incl. Y=0 finite grad) & m_R_sv reuse matches."""
    import dataclasses

    basis = Spin10YukawaBasis(device=torch.device("cpu"))
    extractor = DifferentiableSpin10MassExtractor(basis)
    target = GUTTargetBenchmarks.nufit60("NO")
    model = BatchedSpin10YukawaTexture(extractor, batch_size=4, mode="M3_10_126_120_scpv", seed=41)
    masses, d = model.forward_with_yukawas()
    assert masses.m_R_sv is not None

    obs_cached = compute_flavor_observables(masses, ordering="NO")
    obs_fresh = compute_flavor_observables(dataclasses.replace(masses, m_R_sv=None), ordering="NO")
    torch.testing.assert_close(obs_cached.m_R_gev, obs_fresh.m_R_gev, rtol=1e-14, atol=1e-14)
    torch.testing.assert_close(obs_cached.m_u_gev, obs_fresh.m_u_gev, atol=0.0, rtol=0.0)
    loss_cached, _ = compute_gut_chi2_loss(obs_cached, target, yukawas=d, reg_weight=10.0)
    assert torch.isfinite(loss_cached).all()

    # Verify eigvalsh spectral norm penalty matches svdvals on large non-perturbative Y10/Y126 + zero Y
    rng = np.random.default_rng(99)
    y_big = torch.tensor(
        5.0 * (rng.normal(size=(3, 3, 3)) + 1j * rng.normal(size=(3, 3, 3))),
        dtype=torch.complex128,
        requires_grad=True,
    )
    y_big_ref = y_big.detach().clone().requires_grad_(True)
    gram = torch.matmul(y_big, y_big.conj().transpose(-1, -2))
    spec_eig = torch.sqrt(torch.clamp(torch.linalg.eigvalsh(gram)[..., -1], min=0.0) + 1e-30)
    spec_svd = torch.linalg.svdvals(y_big_ref)[..., 0]
    torch.testing.assert_close(spec_eig, spec_svd, rtol=1e-13, atol=1e-13)
    spec_eig.sum().backward()
    spec_svd.sum().backward()
    assert y_big.grad is not None and y_big_ref.grad is not None
    torch.testing.assert_close(y_big.grad, y_big_ref.grad, rtol=1e-12, atol=1e-12)

    # Zero matrix must yield finite zero gradient (no sqrt(0) NaN)
    y_zero = torch.zeros((2, 3, 3), dtype=torch.complex128, requires_grad=True)
    g0 = torch.matmul(y_zero, y_zero.conj().transpose(-1, -2))
    s0 = torch.sqrt(torch.clamp(torch.linalg.eigvalsh(g0)[..., -1], min=0.0) + 1e-30)
    s0.sum().backward()
    assert y_zero.grad is not None and torch.isfinite(y_zero.grad).all()


def test_stage1_batch_size_cpu_cuda_routing_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify both branches of STAGE1_CPU_MAX_BATCH_SIZE (CPU small-batch & CUDA large-batch)."""
    from intertwiner.clifford_yukawa_generator import (
        CONDITION_DIM,
        ConditionalYukawaFlowPrior,
        TextureParameterCodec,
    )

    if not torch.cuda.is_available():
        return

    cuda_dev = torch.device("cuda")
    cuda_ex = DifferentiableSpin10MassExtractor(Spin10YukawaBasis(device=cuda_dev)).to(cuda_dev)
    target = GUTTargetBenchmarks.nufit60("NO")
    seen_stage1_devices: list[str] = []
    orig_adam_cls = opt_mod._ScaledBatchAdam

    class _SpyAdam(orig_adam_cls):  # type: ignore[misc,valid-type]
        def __init__(self, mdl: BatchedSpin10YukawaTexture) -> None:
            seen_stage1_devices.append(mdl.extractor.device.type)
            super().__init__(mdl)

    monkeypatch.setattr(opt_mod, "_ScaledBatchAdam", _SpyAdam)
    monkeypatch.setattr(opt_mod, "STAGE1_CPU_MAX_BATCH_SIZE", 2)

    orig_threads = torch.get_num_threads()
    codec = TextureParameterCodec(cuda_ex, mode="M1_10_126", include_type_ii=False)
    flow = ConditionalYukawaFlowPrior(theta_dim=codec.dim, cond_dim=CONDITION_DIM, hidden_dim=16, n_layers=2).to(cuda_dev)

    # 1. Small batch (B=2 <= 2) with CUDA flow_prior routes Stage-1 Adam to CPU & restores threads
    fit_small = optimize_spin10_yukawa_texture(
        cuda_ex,
        OptimizerConfig(
            mode="M1_10_126", ordering="NO", batch_size=2, adam_steps=3,
            top_k_polish=1, lbfgs_steps=0, basin_hops=0, seed=11,
        ),
        base_target=target,
        flow_prior=flow,
    )
    assert math.isfinite(fit_small.chi2_total)
    assert torch.get_num_threads() == orig_threads

    # 2. Large batch (B=4 > 2) keeps Stage-1 Adam on CUDA with zero .item() syncs
    cuda_item_syncs = 0
    orig_item = torch.Tensor.item

    def _counted_item(self: torch.Tensor) -> int | float | bool:
        nonlocal cuda_item_syncs
        if self.device.type == "cuda":
            cuda_item_syncs += 1
        return orig_item(self)

    monkeypatch.setattr(torch.Tensor, "item", _counted_item)
    try:
        fit_large = optimize_spin10_yukawa_texture(
            cuda_ex,
            OptimizerConfig(
                mode="M1_10_126", ordering="NO", batch_size=4, adam_steps=3,
                top_k_polish=1, lbfgs_steps=0, basin_hops=0, seed=11,
            ),
            base_target=target,
        )
    finally:
        monkeypatch.setattr(torch.Tensor, "item", orig_item)

    assert math.isfinite(fit_large.chi2_total)
    assert seen_stage1_devices == ["cpu", "cuda"]
    assert cuda_item_syncs == 0


def test_opt4_stalled_shooting_early_abort_policy_and_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPT-4: stalled >5000 basins abort at s_idx==3; descending basins (incl. M3) never abort."""
    from types import SimpleNamespace

    from intertwiner.spin10_yukawa_blackboard import proposal as prop_mod
    from intertwiner.spin10_yukawa_blackboard.proposal import YukawaProposalAddon
    from intertwiner.spin10_yukawa_blackboard.proposal_policy import should_abort_stalled_shooting
    from intertwiner.spin10_yukawa_blackboard.shooting_helpers import YukawaAdaptiveHyperparams

    # 1. Direct policy unit checks
    # Monotonic descent never aborts
    desc = [5256.0, 2717.0, 283.0, 96.7]
    assert not any(should_abort_stalled_shooting(desc[: i + 1], s_idx=i, best_mz=min(desc[: i + 1])) for i in range(4))

    # Initially high then descending (m3_no_t1_rand pattern) never aborts at s_idx=3
    m3_pat = [23829.6, 9718.3, 16893.2, 14587.7]
    assert not should_abort_stalled_shooting(m3_pat, s_idx=3, best_mz=min(m3_pat))

    # Stalled > 5000 does not abort before s_idx=3, aborts cleanly at s_idx=3
    stalled = [20000.0, 19800.0, 19750.0, 19700.0]
    assert not should_abort_stalled_shooting(stalled[:3], s_idx=2, best_mz=19750.0)
    assert should_abort_stalled_shooting(stalled, s_idx=3, best_mz=19700.0)

    # Diverging > 5000 (m1_io_t1_rand pattern) aborts cleanly at s_idx=3
    div = [28360.8, 29143.0, 34792.1, 38111.4]
    assert should_abort_stalled_shooting(div, s_idx=3, best_mz=28360.8)

    # 2. End-to-end shooting loop stops at 4 iterations (s_idx==3) and returns best valid tuple
    mz_seq = iter([20000.0, 19800.0, 19750.0, 19700.0, 19690.0, 19680.0])

    def _fake_opt(_ex: object, cfg: OptimizerConfig, **_kw: object) -> object:
        return SimpleNamespace(
            config=cfg,
            chi2_total=500.0,
            state_dict={},
            secondary_fits=(),
        )

    def _fake_pkg(_ex: object, _fit: object, **_kw: object) -> object:
        return SimpleNamespace(accepted=False, boundary_export=object(), bridge=SimpleNamespace(commuting_checks=[]))

    def _fake_rg(_pkg: object, **_kw: object) -> object:
        c2 = next(mz_seq)
        return SimpleNamespace(
            chi2_mz_total=c2,
            accepted=False,
            rg_result=SimpleNamespace(hit_landau_pole=False, final_observables={"lam": 0.12}),
            bridge=SimpleNamespace(commuting_checks=[]),
        )

    monkeypatch.setattr(prop_mod, "optimize_spin10_yukawa_texture", _fake_opt)
    monkeypatch.setattr(prop_mod, "package_yukawa_fit_as_bridge", _fake_pkg)
    monkeypatch.setattr(prop_mod, "evaluate_rg_and_lepto_step", _fake_rg)
    monkeypatch.setattr(prop_mod, "refine_gut_targets_from_ir", lambda cur, *_a, **_kw: cur)
    monkeypatch.setattr(prop_mod, "evaluate_secondary_sector_fits", lambda *_a, **_kw: ())

    addon = YukawaProposalAddon(
        hyperparams=YukawaAdaptiveHyperparams(shooting_rounds=8),
        device=torch.device("cpu"),
    )
    res = addon.propose_with_shooting([], set())
    assert res.shooting_iterations_run == 4
    assert res.chi2_mz_history == (20000.0, 19800.0, 19750.0, 19700.0)
    assert res.round_trip.chi2_mz_total == 19700.0


def test_harvest_distinct_survivors_m3_sectors_and_m1_basins() -> None:
    """Part 1: harvest top-3 distinct Stage-2/3 survivors across M3 sectors and M1 basins."""
    from intertwiner.spin10_yukawa_observables import BatchedSpin10YukawaTexture
    from intertwiner.spin10_yukawa_optimizer.survivors import harvest_distinct_survivors

    basis = Spin10YukawaBasis(device=torch.device("cpu"))
    extractor = DifferentiableSpin10MassExtractor(basis).to(torch.device("cpu"))
    target = GUTTargetBenchmarks.nufit60("NO")

    # 1. M3: distinct sign sectors prioritized in Pass 1, distant same-sector basin fills Pass 2
    cfg_m3 = OptimizerConfig(
        mode="M3_10_126_120_scpv", ordering="NO", include_type_ii=False, batch_size=1, seed=11
    )

    def _make_m3(signs: tuple[float, float, float], shift: float) -> BatchedSpin10YukawaTexture:
        m = BatchedSpin10YukawaTexture(
            extractor, batch_size=1, mode="M3_10_126_120_scpv", include_type_ii=False, seed=11
        )
        with torch.no_grad():
            m.y126_diag_signs.copy_(torch.tensor([list(signs)], dtype=torch.float64))
            m.y10_re.add_(shift)
        return m

    m3_best = _make_m3((1.0, 1.0, 1.0), 0.0)
    m3_dup = _make_m3((1.0, 1.0, 1.0), 1e-4)           # near-duplicate of best -> rejected
    m3_sec2 = _make_m3((-1.0, 1.0, 1.0), 0.0)          # distinct sector A (rank tier 0)
    m3_sec3 = _make_m3((1.0, -1.0, 1.0), 0.0)          # distinct sector B (rank tier 2)
    m3_same_far = _make_m3((1.0, 1.0, 1.0), 2.5)       # same sector as best, far continuous basin
    m3_bad = _make_m3((-1.0, -1.0, -1.0), 0.0)         # loss > 60 -> filtered out

    m3_records = [
        ((4, 8.0), 0, 8.0, m3_best),
        ((4, 8.1), 1, 8.1, m3_dup),
        ((0, 12.0), 2, 12.0, m3_sec2),
        ((2, 14.0), 3, 14.0, m3_sec3),
        ((1, 16.0), 4, 16.0, m3_same_far),
        ((0, 75.0), 5, 75.0, m3_bad),
    ]
    m3_sec_fits = harvest_distinct_survivors(
        m3_records, best_model=m3_best, config=cfg_m3, target=target, max_secondary=3
    )
    assert len(m3_sec_fits) == 3
    sectors = [
        tuple(int(1 if x >= 0 else -1) for x in f.state_dict["y126_diag_signs"][0].tolist())
        for f in m3_sec_fits
    ]
    assert sectors == [(-1, 1, 1), (1, -1, 1), (1, 1, 1)]

    # 2. M1: no discrete sign sectors; Pass 2 still harvests top-3 distinct continuous basins
    cfg_m1 = OptimizerConfig(mode="M1_10_126", ordering="NO", include_type_ii=False, batch_size=1, seed=17)

    def _make_m1(shift: float) -> BatchedSpin10YukawaTexture:
        m = BatchedSpin10YukawaTexture(
            extractor, batch_size=1, mode="M1_10_126", include_type_ii=False, seed=17
        )
        with torch.no_grad():
            m.y10_re.add_(shift)
        return m

    m1_best = _make_m1(0.0)
    m1_c1 = _make_m1(1.5)
    m1_c1_dup = _make_m1(1.5001)
    m1_c2 = _make_m1(-1.5)
    m1_c3 = _make_m1(3.5)
    m1_records = [
        ((4, 6.0), 0, 6.0, m1_best),
        ((0, 10.0), 1, 10.0, m1_c1),
        ((0, 10.2), 2, 10.2, m1_c1_dup),
        ((1, 11.0), 3, 11.0, m1_c2),
        ((2, 12.0), 4, 12.0, m1_c3),
    ]
    m1_sec_fits = harvest_distinct_survivors(
        m1_records, best_model=m1_best, config=cfg_m1, target=target, max_secondary=3
    )
    assert len(m1_sec_fits) == 3
    shifts = [
        float((f.state_dict["y10_re"] - m1_best.state_dict()["y10_re"]).mean().item())
        for f in m1_sec_fits
    ]
    assert shifts == pytest.approx([1.5, -1.5, 3.5], abs=1e-9)


def test_portfolio_shooting_promotes_positive_eta_b_sibling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Part 1: when #1 chi2_mz <= 35 fails leptogenesis, shoot eta_B > 0 siblings and promote winner."""
    from types import SimpleNamespace

    from intertwiner.spin10_yukawa_blackboard import portfolio_shooting as port_mod
    from intertwiner.spin10_yukawa_blackboard import proposal as prop_mod
    from intertwiner.spin10_yukawa_blackboard.proposal import YukawaProposalAddon
    from intertwiner.spin10_yukawa_blackboard.shooting_helpers import YukawaAdaptiveHyperparams
    from intertwiner.spin10_yukawa_optimizer.models import ViabilityReport

    def _make_fit(
        cfg: OptimizerConfig,
        tag: str,
        chi2: float,
        signs: tuple[float, float, float],
        mr1: float,
        secondary: tuple[object, ...] = (),
    ) -> object:
        z3 = np.eye(3, dtype=np.complex128)
        return SimpleNamespace(
            config=cfg,
            chi2_total=chi2,
            viability=ViabilityReport(
                max_yukawa_abs=0.8,
                is_perturbative=True,
                color_universality_err=0.0,
                mr1_gev=mr1,
                mr3_gev=1e14,
                leptogenesis_ok=True,
                sub_gut_mr_ok=True,
                type_ii_fraction=0.0,
                sum_m_nu_ev=0.06,
                all_gates_passed=True,
            ),
            M_u=z3,
            M_d=z3,
            M_e=z3,
            M_nu_D=z3 * mr1,  # encode tag via mr1 for screen lookup
            M_R=z3 * mr1,
            M_L=np.zeros((3, 3), dtype=np.complex128),
            M_nu_light_ev=np.zeros((3, 3), dtype=np.complex128),
            state_dict={
                "tag_val": torch.tensor([mr1], dtype=torch.float64),
                "y126_diag_signs": torch.tensor([list(signs)], dtype=torch.float64),
            },
            secondary_fits=secondary,
            _tag=tag,
        )

    eta_by_mr1 = {
        1.0e10: -3.0e-10,  # primary: eta_B < 0
        2.0e10: -1.5e-10,  # sibling A: eta_B < 0 (must NOT be shot!)
        3.0e10: +4.8e-10,  # sibling B: eta_B > 0 in window -> promoted winner
        4.0e10: +1.0e-10,  # sibling C: eta_B > 0 out of window -> evaluated secondary
    }
    shot_tags: list[str] = []

    def _fake_lepto(boundary: object, **_kw: object) -> object:
        mr1 = float(np.real(boundary.M_R_gev[0, 0]))  # type: ignore[attr-defined]
        return SimpleNamespace(eta_B_total=eta_by_mr1[mr1])

    def _fake_opt(_ex: object, cfg: OptimizerConfig, **kw: object) -> object:
        init_sd = kw.get("init_state_dict")
        if init_sd is not None and isinstance(init_sd, dict) and "tag_val" in init_sd:
            mr1 = float(init_sd["tag_val"][0].item())
            if mr1 == 3.0e10:
                return _make_fit(cfg, "sib_B", 10.5, (-1.0, 1.0, 1.0), 3.0e10)
            if mr1 == 4.0e10:
                return _make_fit(cfg, "sib_C", 13.5, (1.0, -1.0, 1.0), 4.0e10)
            return _make_fit(cfg, "primary", 9.0, (1.0, 1.0, 1.0), 1.0e10)
        sib_a = _make_fit(cfg, "sib_A", 9.5, (-1.0, -1.0, 1.0), 2.0e10)
        sib_b = _make_fit(cfg, "sib_B", 11.0, (-1.0, 1.0, 1.0), 3.0e10)
        sib_c = _make_fit(cfg, "sib_C", 14.0, (1.0, -1.0, 1.0), 4.0e10)
        return _make_fit(cfg, "primary", 9.0, (1.0, 1.0, 1.0), 1.0e10, secondary=(sib_a, sib_b, sib_c))

    def _fake_pkg(_ex: object, fit: object, **_kw: object) -> object:
        tag = getattr(fit, "_tag", "unknown")
        return SimpleNamespace(
            accepted=True,
            bridge_hash=f"hash_{tag}",
            boundary_export=SimpleNamespace(_tag=tag),
            bridge=SimpleNamespace(commuting_checks=[], symbol_dictionary={}),
        )

    def _fake_rg(pkg: object, **_kw: object) -> object:
        tag = pkg.boundary_export._tag  # type: ignore[attr-defined]
        shot_tags.append(tag)
        if tag == "primary":
            return SimpleNamespace(
                chi2_mz_total=18.0,
                accepted=False,  # failed leptogenesis despite chi2_mz <= 35
                rg_result=SimpleNamespace(hit_landau_pole=False, final_observables={"lam": 0.12}),
                bridge=SimpleNamespace(commuting_checks=[], symbol_dictionary={}),
            )
        if tag == "sib_B":
            return SimpleNamespace(
                chi2_mz_total=14.5,
                accepted=True,
                rg_result=SimpleNamespace(hit_landau_pole=False, final_observables={"lam": 0.12}),
                bridge=SimpleNamespace(commuting_checks=[], symbol_dictionary={}),
            )
        return SimpleNamespace(
            chi2_mz_total=24.0,
            accepted=False,
            rg_result=SimpleNamespace(hit_landau_pole=False, final_observables={"lam": 0.12}),
            bridge=SimpleNamespace(commuting_checks=[], symbol_dictionary={}),
        )

    monkeypatch.setattr(prop_mod, "optimize_spin10_yukawa_texture", _fake_opt)
    monkeypatch.setattr(port_mod, "optimize_spin10_yukawa_texture", _fake_opt)
    monkeypatch.setattr(prop_mod, "package_yukawa_fit_as_bridge", _fake_pkg)
    monkeypatch.setattr(port_mod, "package_yukawa_fit_as_bridge", _fake_pkg)
    monkeypatch.setattr(prop_mod, "evaluate_rg_and_lepto_step", _fake_rg)
    monkeypatch.setattr(port_mod, "evaluate_rg_and_lepto_step", _fake_rg)
    monkeypatch.setattr(port_mod, "evaluate_flavored_leptogenesis", _fake_lepto)
    monkeypatch.setattr(prop_mod, "refine_gut_targets_from_ir", lambda cur, *_a, **_kw: cur)
    monkeypatch.setattr(port_mod, "refine_gut_targets_from_ir", lambda cur, *_a, **_kw: cur)
    monkeypatch.setattr(prop_mod, "evaluate_secondary_sector_fits", lambda *_a, **_kw: ())

    addon = YukawaProposalAddon(
        hyperparams=YukawaAdaptiveHyperparams(shooting_rounds=2, enforce_leptogenesis=True),
        device=torch.device("cpu"),
    )
    res = addon.propose_with_shooting([], set())

    # Sibling B promoted over failing primary; negative-eta_B Sibling A was never shot
    assert res.uv_package.bridge_hash == "hash_sib_B"
    assert res.round_trip.accepted is True
    assert res.round_trip.chi2_mz_total == pytest.approx(14.5)
    assert "sib_A" not in shot_tags
    assert "sib_B" in shot_tags
    assert "sib_C" in shot_tags

    # Promoted sibling's state persisted for future rounds; demoted primary + sib_C in secondaries
    key = addon._last_config_key
    assert key is not None
    assert float(addon.best_state_by_config[key]["tag_val"][0].item()) == pytest.approx(3.0e10)
    sec_hashes = [c.uv_package.bridge_hash for c in res.secondary_candidates]
    assert sec_hashes == ["hash_primary", "hash_sib_C"]


def test_portfolio_shooting_skips_when_primary_accepted_and_keeps_primary_if_worse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Part 1: zero portfolio overhead when primary passes; retain primary if siblings do not beat it."""
    from types import SimpleNamespace

    from intertwiner.spin10_yukawa_blackboard import portfolio_shooting as port_mod
    from intertwiner.spin10_yukawa_blackboard.models import YukawaAcceptanceGates
    from intertwiner.spin10_yukawa_blackboard.shooting_helpers import YukawaAdaptiveHyperparams
    from intertwiner.spin10_yukawa_optimizer.models import ViabilityReport

    cfg = OptimizerConfig(mode="M3_10_126_120_scpv", ordering="NO", include_type_ii=False, lbfgs_steps=0)
    tgt = GUTTargetBenchmarks.nufit60("NO")
    hp = YukawaAdaptiveHyperparams(shooting_rounds=2, enforce_leptogenesis=True)
    gates = YukawaAcceptanceGates()
    z3 = np.eye(3, dtype=np.complex128)
    sib_fit = SimpleNamespace(
        config=cfg,
        chi2_total=12.0,
        viability=ViabilityReport(
            max_yukawa_abs=0.8,
            is_perturbative=True,
            color_universality_err=0.0,
            mr1_gev=2e10,
            mr3_gev=1e14,
            leptogenesis_ok=True,
            sub_gut_mr_ok=True,
            type_ii_fraction=0.0,
            sum_m_nu_ev=0.06,
            all_gates_passed=True,
        ),
        M_u=z3,
        M_d=z3,
        M_e=z3,
        M_nu_D=z3,
        M_R=z3 * 2e10,
        M_L=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.zeros((3, 3), dtype=np.complex128),
        state_dict={"y126_diag_signs": torch.tensor([[-1.0, 1.0, 1.0]], dtype=torch.float64)},
    )
    prim_fit = SimpleNamespace(
        config=cfg,
        chi2_total=9.0,
        state_dict={"y126_diag_signs": torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float64)},
    )

    # Case A: primary already accepted -> shoot_portfolio_siblings_parallel must not be called
    def _fail_if_called(*_a: object, **_kw: object) -> object:
        raise AssertionError("Portfolio shooting should not run when primary is already accepted")

    monkeypatch.setattr(port_mod, "shoot_portfolio_siblings_parallel", _fail_if_called)
    ok_pkg = SimpleNamespace(accepted=True, bridge_hash="h_ok")
    ok_rt = SimpleNamespace(accepted=True, chi2_mz_total=10.0)
    res_skip = port_mod.resolve_portfolio_promotion(
        extractor=object(),  # type: ignore[arg-type]
        best_pkg=ok_pkg,  # type: ignore[arg-type]
        best_fit=prim_fit,  # type: ignore[arg-type]
        best_rt=ok_rt,
        best_score=(0, 10.0),
        best_next_target=tgt,
        best_next_lam=0.04,
        final_global_portfolio=((sib_fit, tgt, 0.04),),  # type: ignore[arg-type]
        secondary_pool={},
        gates=gates,
        src_hash="uv",
        cfg_hp=hp,
    )
    assert res_skip.promoted is False
    assert res_skip.uv_package is ok_pkg
    assert res_skip.extras == ()

    # Case B: primary fails leptogenesis (tier=2, chi2_mz=18), sibling is worse (tier=2, chi2_mz=42)
    monkeypatch.undo()
    monkeypatch.setattr(
        port_mod,
        "evaluate_flavored_leptogenesis",
        lambda *_a, **_kw: SimpleNamespace(eta_B_total=5.0e-10),
    )
    monkeypatch.setattr(
        port_mod,
        "package_yukawa_fit_as_bridge",
        lambda *_a, **_kw: SimpleNamespace(accepted=True, bridge_hash="h_sib", boundary_export=object()),
    )
    monkeypatch.setattr(
        port_mod,
        "evaluate_rg_and_lepto_step",
        lambda *_a, **_kw: SimpleNamespace(
            accepted=False,
            chi2_mz_total=42.0,
            rg_result=SimpleNamespace(hit_landau_pole=False, final_observables={"lam": 0.12}),
        ),
    )
    monkeypatch.setattr(port_mod, "refine_gut_targets_from_ir", lambda cur, *_a, **_kw: cur)

    fail_pkg = SimpleNamespace(accepted=True, bridge_hash="h_prim")
    fail_rt = SimpleNamespace(accepted=False, chi2_mz_total=18.0)
    res_keep = port_mod.resolve_portfolio_promotion(
        extractor=object(),  # type: ignore[arg-type]
        best_pkg=fail_pkg,  # type: ignore[arg-type]
        best_fit=prim_fit,  # type: ignore[arg-type]
        best_rt=fail_rt,
        best_score=(2, 18.0),
        best_next_target=tgt,
        best_next_lam=0.04,
        final_global_portfolio=((sib_fit, tgt, 0.04),),  # type: ignore[arg-type]
        secondary_pool={},
        gates=gates,
        src_hash="uv",
        cfg_hp=hp,
    )
    assert res_keep.promoted is False
    assert res_keep.uv_package is fail_pkg
    assert [c.uv_package.bridge_hash for c in res_keep.extras] == ["h_sib"]
    assert res_keep.evaluated_sectors == frozenset({(-1, 1, 1, 1)})


def test_part2_locked_sign_sector_repair_policy_and_io_resonance_guard() -> None:
    """Part 2 (#3b/#4): soft priority-sector enrichment (zero lockout), diagnostic lock, and IO s12 guard."""
    from collections import Counter
    from types import SimpleNamespace

    from intertwiner.blackboard_controller import RepairTicket
    from intertwiner.rg_gauge_yukawa_blackboard import refine_gut_targets_from_ir
    from intertwiner.spin10_yukawa_blackboard.proposal import YukawaProposalAddon
    from intertwiner.spin10_yukawa_blackboard.proposal_policy import (
        M3_NO_PRODUCTIVE_SIGN_SECTORS,
        select_repair_priority_sectors,
    )
    from intertwiner.spin10_yukawa_blackboard.shooting_helpers import extract_fit_sign_sector
    from intertwiner.spin10_yukawa_optimizer.optimizer import _apply_m3_sign_sector_policy

    # 1. All empirically productive sectors satisfy s1 * s2 == -1
    assert len(M3_NO_PRODUCTIVE_SIGN_SECTORS) == 4
    assert all(s1 * s2 == -1 for _, s1, s2 in M3_NO_PRODUCTIVE_SIGN_SECTORS)

    # 2. Soft repair priority hint applies only to M3|NO leptogenesis repairs
    assert (
        select_repair_priority_sectors(
            mode="M3_10_126_120_scpv",
            ordering="NO",
            violation_code="LEPTOGENESIS_WRONG_BARYON_SIGN",
        )
        == M3_NO_PRODUCTIVE_SIGN_SECTORS
    )
    assert (
        select_repair_priority_sectors(
            mode="M3_10_126_120_scpv",
            ordering="NO",
            violation_code="LEPTOGENESIS_INSUFFICIENT_ETA_B",
        )
        == M3_NO_PRODUCTIVE_SIGN_SECTORS
    )
    assert (
        select_repair_priority_sectors(
            mode="M3_10_126_120_scpv",
            ordering="IO",
            violation_code="LEPTOGENESIS_WRONG_BARYON_SIGN",
        )
        == ()
    )
    assert (
        select_repair_priority_sectors(
            mode="M1_10_126",
            ordering="NO",
            violation_code="LEPTOGENESIS_WRONG_BARYON_SIGN",
        )
        == ()
    )

    # 3. build_config_for_round NEVER sets locked_sign_sector automatically; sets soft priority hint on repair
    addon = YukawaProposalAddon(device=torch.device("cpu"))
    ticket = RepairTicket(
        source_feedback_id=1,
        failed_hash="deadbeef" * 8,
        violation_code="LEPTOGENESIS_WRONG_BARYON_SIGN",
        target_arm="higgs_vev",
        patch_hint={"mode": "M3_10_126_120_scpv", "ordering": "NO", "include_type_ii": True, "weight_pmns_J": 0.0},
    )
    cfg_rep, _, _ = addon.build_config_for_round(repair=ticket)
    assert cfg_rep.locked_sign_sector is None
    assert cfg_rep.priority_sign_sectors == M3_NO_PRODUCTIVE_SIGN_SECTORS
    cfg_norm, _, _ = addon.build_config_for_round(repair=None)
    assert cfg_norm.locked_sign_sector is None
    assert cfg_norm.priority_sign_sectors == ()

    # 4. Soft enrichment preserves ALL 8 y126 sectors x both vL=+-1 (zero lockout) while enriching s1*s2=-1
    basis = Spin10YukawaBasis(device=torch.device("cpu"))
    extractor = DifferentiableSpin10MassExtractor(basis).to(torch.device("cpu"))
    for include_t2, bsz in ((False, 72), (True, 72)):
        cfg_soft = OptimizerConfig(
            mode="M3_10_126_120_scpv",
            ordering="NO",
            include_type_ii=include_t2,
            batch_size=bsz,
            priority_sign_sectors=M3_NO_PRODUCTIVE_SIGN_SECTORS,
        )
        batched = BatchedSpin10YukawaTexture(
            extractor, batch_size=bsz, mode="M3_10_126_120_scpv", include_type_ii=include_t2, seed=77
        )
        _apply_m3_sign_sector_policy(batched, cfg_soft, torch.device("cpu"))
        y_rows = [
            tuple(1 if x >= 0.0 else -1 for x in row)
            for row in batched.y126_diag_signs.tolist()
        ]
        vl_rows = [1 if x >= 0.0 else -1 for x in batched.vL_sign.tolist()]
        full_counts = Counter(zip(y_rows, vl_rows, strict=True))
        expected_vls = (-1, 1) if include_t2 else (1,)
        assert len(full_counts) == 8 * len(expected_vls)
        for sec_y, vl_s in full_counts:
            if sec_y in M3_NO_PRODUCTIVE_SIGN_SECTORS:
                assert full_counts[(sec_y, vl_s)] == (7 if include_t2 else 14)
            else:
                assert full_counts[(sec_y, vl_s)] == (2 if include_t2 else 4)
        if include_t2:
            assert sum(1 for v in vl_rows if v == 1) == sum(1 for v in vl_rows if v == -1)

    # 5. Explicit diagnostic locked_sign_sector still works when requested directly
    cfg_lock = OptimizerConfig(
        mode="M3_10_126_120_scpv",
        ordering="NO",
        include_type_ii=True,
        batch_size=4,
        adam_steps=2,
        top_k_polish=1,
        lbfgs_steps=0,
        basin_hops=0,
        seed=77,
        locked_sign_sector=(-1, 1, -1, -1),
    )
    fit_lock = optimize_spin10_yukawa_texture(extractor, cfg_lock)
    assert extract_fit_sign_sector(fit_lock) == (-1, 1, -1, -1)

    # 5. IO refine_gut_targets_from_ir guards nonlinear theta_12 resonance (ir_s12 > 0.75 or < 0.05)
    from intertwiner.rg_gauge_yukawa import CoupledRGState

    tgt_io = GUTTargetBenchmarks.nufit60("IO")
    # Build an IO-ordered boundary + resonant IR observables (ir_s12 = 0.992)
    dummy_state = CoupledRGState(
        scale_log_mu=0.0,
        g1=0.5,
        g2=0.5,
        g3=0.5,
        lam=0.05,
        Y_u=np.diag([1e-5, 1e-3, 0.5]).astype(np.complex128),
        Y_d=np.diag([1e-5, 1e-3, 1e-2]).astype(np.complex128),
        Y_e=np.diag([1e-5, 1e-3, 1e-2]).astype(np.complex128),
        Y_nu=np.zeros((3, 0), dtype=np.complex128),
        M_R=np.zeros((0, 0), dtype=np.complex128),
        W_nu=np.diag([0.0500, 0.0507, 0.005]).astype(np.complex128) * (-1e-9 / (174.104 ** 2)),
    )
    boundary = SimpleNamespace(v_ew_gev=174.104, Y_u=dummy_state.Y_u, Y_d=dummy_state.Y_d, Y_e=dummy_state.Y_e)
    ir_obs = {
        "ordering": "IO",
        "m_u_gev": [0.001, 0.6, 170.0],
        "m_d_gev": [0.003, 0.05, 2.8],
        "m_e_gev": [0.0005, 0.1, 1.7],
        "ckm_s12": 0.225,
        "ckm_s23": 0.041,
        "ckm_s13": 0.0037,
        "ckm_J": 3.1e-5,
        "m_nu_ev": [0.050, 0.0507, 0.005],
        "dm21_sq_ev2": 7.5e-5,
        "dm3l_sq_ev2": -2.5e-3,
        "pmns_sin2_12": 0.992,
        "pmns_sin2_23": 0.55,
        "pmns_sin2_13": 0.022,
    }
    fake_rt = SimpleNamespace(
        rg_result=SimpleNamespace(hit_landau_pole=False, final_observables=ir_obs, states=[dummy_state])
    )
    tgt_perturbed = dataclasses.replace(tgt_io, pmns_sin2_12=0.40)
    refined = refine_gut_targets_from_ir(tgt_perturbed, boundary, fake_rt)  # type: ignore[arg-type]
    # Guard damps halfway back toward NuFIT IO reference instead of scaling down by (0.308 / 0.992)
    assert refined.pmns_sin2_12 == pytest.approx(0.5 * (0.40 + tgt_io.pmns_sin2_12), rel=1e-12)


def test_ckm_4quadrant_delta_rejects_wrong_quadrant_and_gut_j_consistent() -> None:
    from intertwiner.clifford_yukawa_generator.codec import encode_gut_target_condition
    from intertwiner.rg_gauge_yukawa_blackboard import LowEnergyMZBenchmarks, score_mz_observables
    from intertwiner.spin10_yukawa_observables import (
        FlavorObservables,
        GUTTargetBenchmarks,
        compute_gut_chi2_loss,
    )

    tgt_uv = GUTTargetBenchmarks.nufit60("NO")
    c12 = math.sqrt(1.0 - tgt_uv.ckm_s12**2)
    c23 = math.sqrt(1.0 - tgt_uv.ckm_s23**2)
    c13_sq = 1.0 - tgt_uv.ckm_s13**2
    j_expected = c12 * tgt_uv.ckm_s12 * c23 * tgt_uv.ckm_s23 * c13_sq * tgt_uv.ckm_s13 * math.sin(tgt_uv.ckm_delta_rad)
    assert tgt_uv.ckm_J == pytest.approx(j_expected, rel=2e-3, abs=1e-7)

    # Identical (s12, s23, s13, J_CKM) in wrong quadrant (pi - delta) must be heavily penalized in both UV & IR
    def _make_obs(delta_val: float) -> FlavorObservables:
        z1 = torch.tensor([1.0], dtype=torch.float64)
        return FlavorObservables(
            ordering="NO",
            m_u_gev=torch.tensor([tgt_uv.m_u_gev], dtype=torch.float64),
            m_d_gev=torch.tensor([tgt_uv.m_d_gev], dtype=torch.float64),
            m_e_gev=torch.tensor([tgt_uv.m_e_gev], dtype=torch.float64),
            m_nu_ev=torch.tensor([[0.001, 0.0087, 0.0501]], dtype=torch.float64),
            m_R_gev=torch.tensor([[1e10, 1e11, 1e12]], dtype=torch.float64),
            dm21_sq_ev2=torch.tensor([tgt_uv.dm21_sq_ev2], dtype=torch.float64),
            dm31_sq_ev2=torch.tensor([tgt_uv.dm3l_sq_ev2], dtype=torch.float64),
            dm32_sq_ev2=torch.tensor([tgt_uv.dm3l_sq_ev2 - tgt_uv.dm21_sq_ev2], dtype=torch.float64),
            dm3l_sq_ev2=torch.tensor([tgt_uv.dm3l_sq_ev2], dtype=torch.float64),
            dm3l_sq_abs_ev2=torch.tensor([abs(tgt_uv.dm3l_sq_ev2)], dtype=torch.float64),
            ckm_abs=torch.eye(3, dtype=torch.float64).unsqueeze(0),
            ckm_s12=torch.tensor([tgt_uv.ckm_s12], dtype=torch.float64),
            ckm_s23=torch.tensor([tgt_uv.ckm_s23], dtype=torch.float64),
            ckm_s13=torch.tensor([tgt_uv.ckm_s13], dtype=torch.float64),
            ckm_J=torch.tensor([tgt_uv.ckm_J], dtype=torch.float64),
            ckm_delta_rad=torch.tensor([delta_val], dtype=torch.float64),
            pmns_abs=torch.eye(3, dtype=torch.float64).unsqueeze(0),
            pmns_sin2_12=torch.tensor([tgt_uv.pmns_sin2_12], dtype=torch.float64),
            pmns_sin2_23=torch.tensor([tgt_uv.pmns_sin2_23], dtype=torch.float64),
            pmns_sin2_13=torch.tensor([tgt_uv.pmns_sin2_13], dtype=torch.float64),
            pmns_J=torch.tensor([-0.02], dtype=torch.float64),
            pmns_delta_rad=torch.tensor([tgt_uv.pmns_delta_cp_rad], dtype=torch.float64),
            m_betabeta_ev=z1 * 0.003,
            majorana_alpha21_rad=z1 * 0.0,
            majorana_alpha31_rad=z1 * 0.0,
        )

    _, bd_ok = compute_gut_chi2_loss(_make_obs(tgt_uv.ckm_delta_rad), tgt_uv)
    _, bd_wrong = compute_gut_chi2_loss(_make_obs(math.pi - tgt_uv.ckm_delta_rad), tgt_uv)
    assert float(bd_ok["chi2_ckm"].item()) == pytest.approx(0.0, abs=1e-12)
    assert float(bd_wrong["chi2_ckm"].item()) > 500.0

    tgt_mz = LowEnergyMZBenchmarks.nufit60("NO")
    base_mz = {
        "ordering": "NO",
        "m_u_gev": list(tgt_mz.m_u_mz_gev),
        "m_d_gev": list(tgt_mz.m_d_mz_gev),
        "m_e_gev": list(tgt_mz.m_e_mz_gev),
        "ckm_s12": tgt_mz.ckm_s12,
        "ckm_s23": tgt_mz.ckm_s23,
        "ckm_s13": tgt_mz.ckm_s13,
        "ckm_J": tgt_mz.ckm_J,
        "ckm_delta_rad": tgt_mz.ckm_delta_rad,
        "dm21_sq_ev2": tgt_mz.dm21_sq_ev2,
        "dm3l_sq_ev2": tgt_mz.dm3l_sq_ev2,
        "pmns_sin2_12": tgt_mz.pmns_sin2_12,
        "pmns_sin2_23": tgt_mz.pmns_sin2_23,
        "pmns_sin2_13": tgt_mz.pmns_sin2_13,
    }
    _, mz_ok = score_mz_observables(base_mz, tgt_mz, include_gauge_quartic=False)
    _, mz_wrong = score_mz_observables(
        {**base_mz, "ckm_delta_rad": math.pi - tgt_mz.ckm_delta_rad}, tgt_mz, include_gauge_quartic=False
    )
    assert mz_ok["chi2_ckm"] == pytest.approx(0.0, abs=1e-12)
    assert mz_wrong["chi2_ckm"] > 500.0

    cond = encode_gut_target_condition(tgt_uv)
    assert float(cond[12].item()) == pytest.approx(tgt_uv.ckm_delta_rad, abs=1e-12)


def test_n2_jacobian_rank_matches_effective_param_count_and_m3_flow_warm_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """N2.4: Exact Jacobian rank vs effective_physical_param_count() and M3 flow/warm zero-lockout."""
    import intertwiner.spin10_yukawa_optimizer.optimizer as opt_mod
    from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
    from intertwiner.spin10_yukawa_observables import TextureMode

    basis = Spin10YukawaBasis()
    extractor = DifferentiableSpin10MassExtractor(basis).to_cpu_clone()

    # 1. Exact finite-difference Jacobian rank minus flavor-symmetry dim == effective_physical_param_count()[1]
    modes: tuple[TextureMode, ...] = ("M1_10_126", "M3_10_126_120_scpv", "full_10_126_120")
    for mode in modes:
        for include_type_ii in (False, True):
            model = BatchedSpin10YukawaTexture(
                extractor, batch_size=1, mode=mode, include_type_ii=include_type_ii, seed=42
            )
            _n_raw, n_eff = model.effective_physical_param_count()
            params = [p for p in model.parameters() if p.requires_grad]
            flat0 = torch.cat([p.detach().reshape(-1) for p in params]).clone()

            def _eval(
                vec: torch.Tensor,
                *,
                _params: list[torch.nn.Parameter] = params,
                _model: BatchedSpin10YukawaTexture = model,
            ) -> np.ndarray:
                pos = 0
                with torch.no_grad():
                    for p in _params:
                        n = p.numel()
                        p.copy_(vec[pos : pos + n].reshape_as(p))
                        pos += n
                    mm = _model()
                    out = torch.cat([
                        mm.M_u.reshape(-1).real, mm.M_u.reshape(-1).imag,
                        mm.M_d.reshape(-1).real, mm.M_d.reshape(-1).imag,
                        mm.M_e.reshape(-1).real, mm.M_e.reshape(-1).imag,
                        mm.M_nu_D.reshape(-1).real, mm.M_nu_D.reshape(-1).imag,
                        mm.M_R.reshape(-1).real / 1e12, mm.M_R.reshape(-1).imag / 1e12,
                        mm.M_L.reshape(-1).real * 1e10, mm.M_L.reshape(-1).imag * 1e10,
                    ])
                return out.cpu().numpy()

            y0 = _eval(flat0)
            eps = 1e-6
            J = np.zeros((len(y0), len(flat0)), dtype=np.float64)
            for j in range(len(flat0)):
                e = torch.zeros_like(flat0)
                e[j] = eps
                J[:, j] = (_eval(flat0 + e) - _eval(flat0 - e)) / (2.0 * eps)
            s_row = np.linalg.norm(J, axis=1, keepdims=True)
            J_n = np.where(s_row > 1e-12, J / np.where(s_row > 1e-12, s_row, 1.0), 0.0)
            sv = np.linalg.svd(J_n, compute_uv=False)
            jac_rank = int(np.sum(sv > 1e-6 * sv[0]))
            flavor_sym_dim = 9 if mode == "full_10_126_120" else 0
            assert jac_rank - flavor_sym_dim == n_eff

    # 2. M3 with flow_prior + init_state_dict + priority_sign_sectors:
    #    - conditioned flow_prior tail slots keep their exact sign buffers (never overwritten)
    #    - all 8 Sylvester sign sectors remain represented in the batch (zero sector lockout)
    target = GUTTargetBenchmarks.nufit60("NO")
    captured_signs: list[torch.Tensor] = []

    def _fake_warm_start(
        _flow: object,
        ext: DifferentiableSpin10MassExtractor,
        tgt: GUTTargetBenchmarks,
        *,
        batch_size: int,
        mode: TextureMode,
        include_type_ii: bool,
        flow_fraction: float,
        seed: int,
    ) -> BatchedSpin10YukawaTexture:
        mf = BatchedSpin10YukawaTexture(
            ext, batch_size=batch_size, mode=mode, ordering=tgt.ordering,
            include_type_ii=include_type_ii, v_ew_gev=tgt.v_ew_gev, seed=seed + 77,
        )
        # Condition ALL flow candidates onto a distinctive non-priority sign sector (1, 1, 1)
        with torch.no_grad():
            mf.y126_diag_signs.fill_(1.0)
        return mf

    orig_adam = opt_mod._ScaledBatchAdam

    class _SpyAdam(orig_adam):
        def __init__(self, mdl: BatchedSpin10YukawaTexture) -> None:
            captured_signs.append(mdl.y126_diag_signs.detach().cpu().clone())
            super().__init__(mdl)

    monkeypatch.setattr(opt_mod, "warm_start_batched_texture", _fake_warm_start)
    monkeypatch.setattr(opt_mod, "_ScaledBatchAdam", _SpyAdam)

    warm_single = BatchedSpin10YukawaTexture(
        extractor, batch_size=1, mode="M3_10_126_120_scpv", ordering="NO", include_type_ii=False, seed=11
    )
    with torch.no_grad():
        warm_single.y126_diag_signs.copy_(torch.tensor([[-1.0, 1.0, -1.0]], dtype=torch.float64))

    cfg = OptimizerConfig(
        mode="M3_10_126_120_scpv",
        ordering="NO",
        include_type_ii=False,
        batch_size=24,
        adam_steps=0,
        top_k_polish=1,
        lbfgs_steps=0,
        basin_hops=0,
        seed=19,
        priority_sign_sectors=((-1, 1, -1), (1, -1, 1)),
    )
    optimize_spin10_yukawa_texture(
        extractor,
        cfg,
        base_target=target,
        flow_prior=object(),
        init_state_dict=warm_single.state_dict(),
    )
    assert len(captured_signs) == 1
    batch_signs = captured_signs[0]
    assert batch_signs.shape == (24, 3)
    # Tail 25% (6 slots) came from flow_prior conditioned on (1, 1, 1) and were NOT overwritten
    torch.testing.assert_close(batch_signs[18:], torch.ones((6, 3), dtype=torch.float64))
    # All 8 Sylvester sign sectors remain represented across the batch
    distinct_sectors = {
        (1 if r[0] >= 0 else -1, 1 if r[1] >= 0 else -1, 1 if r[2] >= 0 else -1)
        for r in batch_signs.tolist()
    }
    assert len(distinct_sectors) == 8


def test_higgs_breaking_bridge_uses_labels_not_slug_hashes() -> None:
    from intertwiner._shared import validate_sha256_hex
    from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis, analyze_higgs_breaking_pattern

    basis = Spin10YukawaBasis()
    rep = analyze_higgs_breaking_pattern(basis, stage_name="test_stage")
    assert rep.bridge.source_hash is None
    assert rep.bridge.target_hash is None
    assert rep.bridge.source_label == "uv_spin10_cl10_0"
    assert rep.bridge.target_label is not None and "test_stage" in rep.bridge.target_label
    validate_sha256_hex(rep.bridge_hash, label="bridge_hash")


def test_m3_y126_diag_signs_restoration_and_chi2_mz_sorting() -> None:
    from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis

    extractor = DifferentiableSpin10MassExtractor(Spin10YukawaBasis(device=torch.device("cpu")))
    mdl = BatchedSpin10YukawaTexture(
        extractor, batch_size=1, mode="M3_10_126_120_scpv", include_type_ii=True
    ).cpu()
    custom_signs = torch.tensor([[1.0, -1.0, 1.0]], dtype=torch.float64)
    mdl.y126_diag_signs.copy_(custom_signs)
    assert mdl.y126_diag_signs.shape == (1, 3)
    torch.testing.assert_close(mdl.y126_diag_signs, custom_signs)

    rows = [
        {"chi2_mz": 18.0, "chi2_gut": 2.0, "label": "worse_mz"},
        {"chi2_mz": 4.5, "chi2_gut": 9.0, "label": "best_mz"},
        {"chi2_mz": float("nan"), "chi2_gut": 0.1, "label": "nan_mz"},
    ]
    sorted_rows = sorted(
        rows,
        key=lambda r: (
            r["chi2_mz"] if math.isfinite(float(r["chi2_mz"])) else float("inf"),
            r["chi2_gut"] if math.isfinite(float(r["chi2_gut"])) else float("inf"),
        ),
    )
    assert [r["label"] for r in sorted_rows] == ["best_mz", "worse_mz", "nan_mz"]


def test_rep_aware_perturbativity_sm_yukawas_and_gauge_covariant_m1_inversion() -> None:
    from intertwiner._contracts import GUTYukawaBoundaryExport
    from intertwiner.clifford_yukawa_generator import TextureParameterCodec, invert_m1_boundary_to_theta
    from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis

    dev = torch.device("cpu")
    extractor = DifferentiableSpin10MassExtractor(Spin10YukawaBasis(device=dev))
    target = GUTTargetBenchmarks()
    assert target.max_yukawa_for_rep("Y126") == pytest.approx(math.sqrt(4.0 * math.pi / 6.0), rel=1e-12)
    assert target.max_yukawa_for_rep("Y10") == pytest.approx(math.sqrt(4.0 * math.pi), rel=1e-12)

    mdl = BatchedSpin10YukawaTexture(extractor, batch_size=1, mode="M1_10_126", include_type_ii=True).to(dev)
    with torch.no_grad():
        # Set Y126 spectral norm to 2.0 (> sqrt(4*pi/6) ~ 1.447, < sqrt(4*pi) ~ 3.545)
        mdl.log_y126_diag[0] = torch.tensor([math.log(0.1), math.log(0.5), math.log(2.0)], dtype=torch.float64)
        masses, d = mdl.forward_with_yukawas()
        obs = compute_flavor_observables(masses, ordering="NO")
        viab_y126 = evaluate_viability(masses, obs, d, target)
        assert viab_y126.max_y126_spec == pytest.approx(2.0, rel=1e-6)
        assert viab_y126.is_perturbative is False

        # Set Y126 perturbative (<= 1.0) but inflate SM-level |Y_u| = |M_u| / v_ew > sqrt(4*pi)
        mdl.log_y126_diag[0] = torch.tensor([math.log(0.05), math.log(0.15), math.log(0.3)], dtype=torch.float64)
        masses_ok, d_ok = mdl.forward_with_yukawas()
        obs_ok = compute_flavor_observables(masses_ok, ordering="NO")
        _, brk_ok = compute_gut_chi2_loss(obs_ok, target, yukawas=d_ok, masses=masses_ok)

        huge_mu = masses_ok.M_u.clone()
        huge_mu[0, 2, 2] = (5.0 * target.v_ew_gev) + 0.0j
        masses_sm_bad = dataclasses.replace(masses_ok, M_u=huge_mu)
        obs_sm_bad = compute_flavor_observables(masses_sm_bad, ordering="NO")
        viab_sm_bad = evaluate_viability(masses_sm_bad, obs_sm_bad, d_ok, target)
        assert viab_sm_bad.max_sm_yukawa_spec >= 5.0
        assert viab_sm_bad.is_perturbative is False
        _, brk_bad = compute_gut_chi2_loss(obs_sm_bad, target, yukawas=d_ok, masses=masses_sm_bad)
        assert float(brk_bad["penalty"][0].item()) > float(brk_ok["penalty"][0].item())

        # True U(1)_Y (alpha_y) x U(1)_{B-L} (alpha_bl) VEV phase transformation:
        #   Y(H_u)=+1/2, Y(H_d)=-1/2, (B-L)(Delta_R)=+2, Y(Delta_L)=+1, (B-L)(Delta_L)=-2
        v_ew = target.v_ew_gev
        alpha_y = 0.73
        alpha_bl = -1.12
        ph_u = complex(math.cos(alpha_y), math.sin(alpha_y))
        ph_d = complex(math.cos(-alpha_y), math.sin(-alpha_y))
        ph_r = complex(math.cos(2.0 * alpha_bl), math.sin(2.0 * alpha_bl))
        ph_l = complex(math.cos(2.0 * alpha_y - 2.0 * alpha_bl), math.sin(2.0 * alpha_y - 2.0 * alpha_bl))

        boundary_rot = GUTYukawaBoundaryExport(
            bridge_hash="0" * 64,
            config_label="M1_10_126|NO|TypeI+II|delta_pred",
            v_ew_gev=v_ew,
            Y_u=(ph_u * masses_ok.M_u[0].cpu().numpy()) / v_ew,
            Y_d=(ph_d * masses_ok.M_d[0].cpu().numpy()) / v_ew,
            Y_e=(ph_d * masses_ok.M_e[0].cpu().numpy()) / v_ew,
            Y_nu=(ph_u * masses_ok.M_nu_D[0].cpu().numpy()) / v_ew,
            M_R_gev=ph_r * masses_ok.M_R[0].cpu().numpy(),
            M_L_gev=ph_l * masses_ok.M_L[0].cpu().numpy(),
            M_nu_light_ev=ph_l * masses_ok.M_nu_light_ev[0].cpu().numpy(),
        )
        codec = TextureParameterCodec(extractor, mode="M1_10_126", include_type_ii=True)
        theta_inv = invert_m1_boundary_to_theta(boundary_rot, extractor, codec)
        assert theta_inv is not None
        mdl_rec = BatchedSpin10YukawaTexture(extractor, batch_size=1, mode="M1_10_126", include_type_ii=True).to(dev)
        codec.unpack_into(mdl_rec, theta_inv.unsqueeze(0))
        obs_rec = compute_flavor_observables(mdl_rec(), ordering="NO")
        torch.testing.assert_close(obs_rec.m_u_gev, obs_ok.m_u_gev, rtol=1e-7, atol=1e-12)
        torch.testing.assert_close(obs_rec.m_d_gev, obs_ok.m_d_gev, rtol=1e-7, atol=1e-12)
        torch.testing.assert_close(obs_rec.m_nu_ev, obs_ok.m_nu_ev, rtol=1e-6, atol=1e-12)
        torch.testing.assert_close(obs_rec.ckm_abs, obs_ok.ckm_abs, rtol=1e-6, atol=1e-8)
        torch.testing.assert_close(obs_rec.pmns_abs, obs_ok.pmns_abs, rtol=1e-6, atol=1e-8)
        torch.testing.assert_close(obs_rec.m_betabeta_ev, obs_ok.m_betabeta_ev, rtol=1e-6, atol=1e-12)


def test_pdg_m_betabeta_and_four_quadrant_delta_cp_reconstruction() -> None:
    from intertwiner.spin10_yukawa_observables import ExtractedMassMatrices, compute_flavor_observables

    th12, th23, th13 = 0.58, 0.82, 0.15
    c12, s12 = math.cos(th12), math.sin(th12)
    c23, s23 = math.cos(th23), math.sin(th23)
    c13, s13 = math.cos(th13), math.sin(th13)
    a21, a31 = 0.7, -1.1
    m_vals = np.array([0.005, 0.010, 0.050], dtype=np.float64)

    for delta_true in (-0.75 * math.pi, -0.25 * math.pi, 0.25 * math.pi, 0.75 * math.pi):
        emd = complex(math.cos(-delta_true), math.sin(-delta_true))
        epd = complex(math.cos(delta_true), math.sin(delta_true))
        u_dirac = np.array(
            [
                [c12 * c13, s12 * c13, s13 * emd],
                [-s12 * c23 - c12 * s23 * s13 * epd, c12 * c23 - s12 * s23 * s13 * epd, s23 * c13],
                [s12 * s23 - c12 * c23 * s13 * epd, -c12 * s23 - s12 * c23 * s13 * epd, c23 * c13],
            ],
            dtype=np.complex128,
        )
        maj = np.diag([1.0, complex(math.cos(0.5 * a21), math.sin(0.5 * a21)), complex(math.cos(0.5 * a31), math.sin(0.5 * a31))])
        u_pmns = u_dirac @ maj
        # M_nu = U^* diag(m_nu) U^\dagger so U^T M_nu U = diag(m_nu)
        m_nu_mat = u_pmns.conj() @ np.diag(m_vals) @ u_pmns.conj().T

        eye3 = torch.eye(3, dtype=torch.complex128).unsqueeze(0)
        masses = ExtractedMassMatrices(
            M_u=eye3 * 1.0,
            M_d=eye3 * 1.0,
            M_e=torch.diag(torch.tensor([0.5e-3, 0.105, 1.776], dtype=torch.complex128)).unsqueeze(0),
            M_nu_D=eye3 * 1e-3,
            M_R=eye3 * 1e12,
            M_L=torch.zeros((1, 3, 3), dtype=torch.complex128),
            M_nu_light_ev=torch.tensor(m_nu_mat, dtype=torch.complex128).unsqueeze(0),
            color_universality_err=torch.zeros((1,), dtype=torch.float64),
        )
        obs = compute_flavor_observables(masses, ordering="NO")
        assert float(obs.pmns_delta_rad[0].item()) == pytest.approx(delta_true, rel=0.0, abs=1e-10)
        assert float(obs.majorana_alpha21_rad[0].item()) == pytest.approx(a21, rel=0.0, abs=1e-10)
        assert float(obs.majorana_alpha31_rad[0].item()) == pytest.approx(a31, rel=0.0, abs=1e-10)

        m_bb_analytic = abs(
            (c12**2) * (c13**2) * m_vals[0]
            + (s12**2) * (c13**2) * m_vals[1] * complex(math.cos(a21), math.sin(a21))
            + (s13**2) * m_vals[2] * complex(math.cos(a31 - 2.0 * delta_true), math.sin(a31 - 2.0 * delta_true))
        )
        assert float(obs.m_betabeta_ev[0].item()) == pytest.approx(m_bb_analytic, rel=1e-10, abs=1e-12)


def test_tight_mr3_cap_initialization_and_state_dict_invariance() -> None:
    dev = torch.device("cpu")
    ex = DifferentiableSpin10MassExtractor(Spin10YukawaBasis(device=dev))

    # 1. Default max_mr3_gev=1e15 preserves bit-for-bit parameter initialization & state_dict keys.
    m_def_a = BatchedSpin10YukawaTexture(ex, batch_size=4, mode="M3_10_126_120_scpv", seed=19)
    m_def_b = BatchedSpin10YukawaTexture(
        ex, batch_size=4, mode="M3_10_126_120_scpv", min_mr1_gev=1e9, max_mr3_gev=1e15, seed=19
    )
    assert list(m_def_a.state_dict().keys()) == list(m_def_b.state_dict().keys())
    for k in m_def_a.state_dict():
        torch.testing.assert_close(m_def_a.state_dict()[k], m_def_b.state_dict()[k], rtol=0.0, atol=0.0)

    # 2. Tight Stage-1 caps (PS_422 & LR_3221) initialize all slots strictly below max_mr3_gev,
    #    populate the H_u - 3 S_u ~ 0 Dirac-cancellation half, and preserve stateless state_dict round-trip.
    for cap_gev in (1.54e11, 1.92e10):
        mdl = BatchedSpin10YukawaTexture(
            ex,
            batch_size=32,
            mode="M3_10_126_120_scpv",
            ordering="NO",
            include_type_ii=True,
            min_mr1_gev=1e9,
            max_mr3_gev=cap_gev,
            seed=23,
        )
        assert list(mdl.state_dict().keys()) == list(m_def_a.state_dict().keys())
        with torch.no_grad():
            masses = mdl()
            obs = compute_flavor_observables(masses, ordering="NO")
            assert bool((obs.m_R_gev[:, 2] <= cap_gev).all().item())
            assert bool((obs.m_R_gev[:, 2] >= 0.99e9).all().item())

            # Slots [16:32] are seeded on the H_u - 3 S_u ~ 0 Dirac-cancellation manifold
            ratio_std = (torch.abs(masses.M_nu_D[:16, 2, 2]) / torch.clamp(torch.abs(masses.M_u[:16, 2, 2]), min=1e-12))
            ratio_dirac = (torch.abs(masses.M_nu_D[16:, 2, 2]) / torch.clamp(torch.abs(masses.M_u[16:, 2, 2]), min=1e-12))
            assert float(ratio_dirac.median().item()) < 0.6
            assert float(ratio_dirac.median().item()) < float(ratio_std.median().item())

            # Round-trip slot 17 into a default-constructed batch_size=1 texture (as in cpu_pool / codec)
            single = BatchedSpin10YukawaTexture(
                ex, batch_size=1, mode="M3_10_126_120_scpv", ordering="NO", include_type_ii=True
            )
            slot_sd = {k: v[17:18].clone() for k, v in mdl.state_dict().items()}
            single.load_state_dict(slot_sd, strict=True)
            m_rec = single()
            torch.testing.assert_close(m_rec.M_u[0], masses.M_u[17], rtol=0.0, atol=1e-13)
            torch.testing.assert_close(m_rec.M_nu_D[0], masses.M_nu_D[17], rtol=0.0, atol=1e-13)
            torch.testing.assert_close(m_rec.M_R[0], masses.M_R[17], rtol=0.0, atol=1e-13)


def test_mr3_barrier_scaling_and_unramped_mr_reg_weight() -> None:
    dev = torch.device("cpu")
    ex = DifferentiableSpin10MassExtractor(Spin10YukawaBasis(device=dev))
    cap_gev = 1.54e11
    tgt = dataclasses.replace(GUTTargetBenchmarks.nufit60("NO"), max_mr3_gev=cap_gev)

    mdl = BatchedSpin10YukawaTexture(
        ex, batch_size=1, mode="M1_10_126", ordering="NO", min_mr1_gev=1e9, max_mr3_gev=cap_gev, seed=7
    )
    with torch.no_grad():
        masses_base, d_base = mdl.forward_with_yukawas()
        obs_base = compute_flavor_observables(masses_base, ordering="NO")
        # Construct exact M_R singular values at the cap (0 overshoot) and +0.05 dex above cap
        m_r_in = torch.tensor([[2e9, 2e10, cap_gev]], dtype=torch.float64)
        m_r_over = torch.tensor([[2e9, 2e10, cap_gev * (10.0 ** 0.05)]], dtype=torch.float64)
        obs_in = dataclasses.replace(obs_base, m_R_gev=m_r_in)
        obs_over = dataclasses.replace(obs_base, m_R_gev=m_r_over)

        loss_in, brk_in = compute_gut_chi2_loss(obs_in, tgt, yukawas=None, reg_weight=10.0)
        loss_over, brk_over = compute_gut_chi2_loss(obs_over, tgt, yukawas=None, reg_weight=10.0)
        assert float(brk_in["penalty"][0].item()) == pytest.approx(0.0, rel=0.0, abs=1e-15)
        assert float(loss_in[0].item()) == pytest.approx(float(brk_in["chi2_total"][0].item()), rel=1e-12)
        expected_mr_pen = 2000.0 * (0.05 ** 2)
        assert float(brk_over["penalty"][0].item()) == pytest.approx(expected_mr_pen, rel=1e-6)
        assert float((loss_over - brk_over["chi2_total"])[0].item()) == pytest.approx(
            10.0 * expected_mr_pen, rel=1e-6
        )

        # Un-ramped mr_reg_weight stays active even when reg_weight=0.0 (early Adam step)
        loss_unramped, brk_unramped = compute_gut_chi2_loss(
            obs_over, tgt, yukawas=d_base, reg_weight=0.0, mr_reg_weight=10.0
        )
        assert float((loss_unramped - brk_unramped["chi2_total"])[0].item()) == pytest.approx(
            10.0 * expected_mr_pen, rel=1e-6
        )


def test_optimizer_respects_stage1_ps422_mr3_perturbativity_cap() -> None:
    from intertwiner.spin10_unification_proton import run_two_stage_coupled_gut_to_ir_rg
    from intertwiner.spin10_yukawa_blackboard.models import (
        YukawaAcceptanceGates,
        package_yukawa_fit_as_bridge,
    )
    from intertwiner.spin10_yukawa_blackboard.proposal_policy import resolve_stage1_mr3_cap_gev
    from intertwiner.spin10_yukawa_blackboard.shooting_helpers import YukawaAdaptiveHyperparams

    dev = torch.device("cpu")
    ex = DifferentiableSpin10MassExtractor(Spin10YukawaBasis(device=dev))
    hp = YukawaAdaptiveHyperparams(intermediate_chain="PS_422", include_sigma_15_2_2=True)
    cap_gev = resolve_stage1_mr3_cap_gev(hp)
    tgt = dataclasses.replace(GUTTargetBenchmarks.nufit60("NO"), max_mr3_gev=cap_gev)

    cfg = OptimizerConfig(
        mode="M3_10_126_120_scpv",
        ordering="NO",
        include_type_ii=False,
        batch_size=16,
        adam_steps=120,
        top_k_polish=2,
        lbfgs_steps=30,
        basin_hops=0,
        seed=1001,
    )
    fit = optimize_spin10_yukawa_texture(ex, cfg, base_target=tgt)
    pkg = package_yukawa_fit_as_bridge(ex, fit, target=tgt, gates=YukawaAcceptanceGates())
    res = run_two_stage_coupled_gut_to_ir_rg(
        pkg.boundary_export,
        chain="PS_422",
        include_sigma_15_2_2=True,
        loop_order=2,
        points_per_segment=12,
        ordering="NO",
    )
    assert res.stage1_fR_perturbative is True
    assert res.stage1_fR_norm_gut <= math.sqrt(4.0 * math.pi)
    assert res.coupled_rg.hit_landau_pole is False
    assert res.stage1_violation is None


def test_nufit60_forwards_all_field_overrides_and_rejects_unknown_keys() -> None:
    tgt = GUTTargetBenchmarks.nufit60(
        "IO",
        weight_pmns_J=1.0,
        max_mr3_gev=1.54e11,
        min_mr1_gev=2.5e9,
        max_yukawa_entry=2.5,
        dm21_sq_ev2=7.40e-5,
    )
    assert tgt.ordering == "IO"
    assert tgt.weight_pmns_J == pytest.approx(1.0)
    assert tgt.max_mr3_gev == pytest.approx(1.54e11)
    assert tgt.min_mr1_gev == pytest.approx(2.5e9)
    assert tgt.max_yukawa_entry == pytest.approx(2.5)
    assert tgt.dm21_sq_ev2 == pytest.approx(7.40e-5)

    with pytest.raises(TypeError, match="unexpected keyword argument.*not_a_real_field"):
        GUTTargetBenchmarks.nufit60("NO", not_a_real_field=1.0)

    with pytest.raises(ValueError, match="Unsupported neutrino ordering"):
        GUTTargetBenchmarks.nufit60("BAD")  # type: ignore[arg-type]


def test_cp8_clifford_youla_and_sign_sector_guards() -> None:
    """Verify MN-C1, MN-C5, MN-C6, and MN-C8 invariants and negative controls."""
    from types import SimpleNamespace

    from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
    from intertwiner.spin10_yukawa_blackboard.shooting_helpers import extract_fit_sign_sector
    from intertwiner.spin10_yukawa_observables import compute_gut_chi2_loss

    basis = Spin10YukawaBasis(device=torch.device("cpu"))
    # MN-C1: reject complex or non-finite theta
    with pytest.raises(ValueError, match="real, finite"):
        basis.vector_rotation_matrix(torch.zeros(45, dtype=torch.complex128))
    bad_theta = torch.zeros(45, dtype=torch.float64)
    bad_theta[0] = float("nan")
    with pytest.raises(ValueError, match="real, finite"):
        basis.vector_rotation_matrix(bad_theta)

    # MN-C6: reject non-finite sign tensors instead of silently defaulting to +1
    nan_fit = SimpleNamespace(
        config=SimpleNamespace(include_type_ii=True),
        state_dict={
            "y126_diag_signs": torch.tensor([1.0, float("nan"), -1.0], dtype=torch.float64),
            "vL_sign": torch.tensor([1.0], dtype=torch.float64),
        },
    )
    with pytest.raises(ValueError, match="Non-finite y126_diag_signs"):
        extract_fit_sign_sector(nan_fit)  # type: ignore[arg-type]

    # MN-C8: Y120 Youla norm rejects non-antisymmetric or non-3x3 matrices, accepts antisymmetric
    tgt = GUTTargetBenchmarks.nufit60("NO")
    ex = DifferentiableSpin10MassExtractor(basis)
    batched = BatchedSpin10YukawaTexture(ex, batch_size=2, mode="M1_10_126", ordering="NO", seed=5)
    masses, _ = batched.forward_with_yukawas()
    obs = compute_flavor_observables(masses, ordering="NO")
    y120_bad = torch.eye(3, dtype=torch.complex128).unsqueeze(0).expand(2, 3, 3).clone()
    with pytest.raises(ValueError, match="antisymmetric"):
        compute_gut_chi2_loss(obs, tgt, yukawas={"Y120": y120_bad})

    y120_wrong_shape = torch.zeros((2, 4, 4), dtype=torch.complex128)
    with pytest.raises(ValueError, match=r"\(\.\.\., 3, 3\)"):
        compute_gut_chi2_loss(obs, tgt, yukawas={"Y120": y120_wrong_shape})

    # MN-C5: _clip_grad_per_candidate returns per-candidate nonfinite_grad_mask
    loss_vec, _ = compute_gut_chi2_loss(obs, tgt)
    loss_vec.sum().backward()
    for p in batched.parameters():
        if p.requires_grad and p.grad is not None:
            p.grad[0].fill_(float("nan"))
            break
    nf_mask = _clip_grad_per_candidate(batched, max_norm=1.0)
    assert nf_mask.tolist() == [True, False]
