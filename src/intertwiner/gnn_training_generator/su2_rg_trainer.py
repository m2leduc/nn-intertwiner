from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from intertwiner.equivariant_simplicial_gnn import (
    GaugeEquivariantSimplicialLayer,
    coarse_grain_su2_2x2,
    compute_plaquette_holonomies,
    compute_rect_wilson_loops,
    gauge_transform_links,
    random_su2,
)
from intertwiner.training_generators_base import (
    CheckpointManifest,
    ContentAddressedCheckpointStore,
)

from .su2_rg import (
    SU2LatticeBatchSample,
    SU2LatticeRGGenerator,
    estimate_integrated_autocorr,
)


def train_gauge_equivariant_simplicial_rg(
    generator: SU2LatticeRGGenerator,
    *,
    layer: GaugeEquivariantSimplicialLayer | None = None,
    n_smear_steps: int = 2,
    smear_dt: float = 0.65,
    steps: int = 40,
    batch_size: int = 3,
    lr: float = 4e-2,
    rect_loss_weight: float = 0.35,
    ood_eval_L: int = 8,
    checkpoint_store: ContentAddressedCheckpointStore | None = None,
) -> tuple[GaugeEquivariantSimplicialLayer, dict[str, Any]]:
    """
    Train GaugeEquivariantSimplicialLayer so `n_smear_steps` of covariant L-Exp
    smearing followed by 2x2 block-spin decimation matches:
      1. Exact RK3 Lüscher Wilson-flowed 2x2 block-spin plaquette target <P_coarse>, and
      2. Coarse 2x1 Wilson-rectangle consistency <W_{2x1}> on the same flowed ensemble.
    Audits exact SU(2) gauge equivariance and zero-shot OOD transfer to `ood_eval_L`.
    """
    dev = generator.device
    resumed = layer is not None
    model = (layer or GaugeEquivariantSimplicialLayer(hidden_dim=16, base_rate=0.28)).to(dev)
    model.train()
    effective_lr = lr * 0.25 if resumed else lr
    opt = torch.optim.AdamW(model.parameters(), lr=effective_lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, steps), eta_min=effective_lr * 0.1
    )

    def _eval_sample_loss(s: SU2LatticeBatchSample) -> tuple[torch.Tensor, float, float]:
        fine = generator.get_complex(s.L)
        U_cur = s.U_fine
        for _ in range(n_smear_steps):
            U_cur = model(fine, U_cur, dt=smear_dt)
        coarse, U_c = coarse_grain_su2_2x2(
            fine, U_cur, coarse_complex=generator.get_complex(s.L // 2)
        )
        _, p_c = compute_plaquette_holonomies(coarse, U_c)

        mean_p_c = p_c.mean()
        a_c = torch.clamp((1.0 - mean_p_c) / (6.0 * (math.pi ** 2)), min=1e-8)

        # Measure irreducible Monte Carlo standard error across configs in the batch
        with torch.no_grad():
            p_per_cfg = p_c.mean(dim=-1)
            a_per_cfg = torch.clamp((1.0 - p_per_cfg) / (6.0 * (math.pi ** 2)), min=1e-8)
            n_cfg = max(1, int(a_per_cfg.numel()))
            mc_se = float(a_per_cfg.std(unbiased=False).item()) / math.sqrt(n_cfg)
            mc_floor_rel = mc_se / max(s.a_target_coarse, 1e-6)

        # Relative RK3 Wilson-flow blocking error + 2x1 rectangle consistency (skip Lc < 3 wraparound)
        rel_rg = (a_c - s.a_target_coarse) / max(s.a_target_coarse, 1e-6)
        loss_rg = rel_rg ** 2
        if coarse.L >= 3:
            w21_c = compute_rect_wilson_loops(coarse, U_c)
            mean_r_c = w21_c.mean()
            loss_rect = (mean_r_c - s.target_rect_coarse) ** 2
        else:
            loss_rect = torch.tensor(0.0, dtype=torch.float64, device=dev)
        return loss_rg + rect_loss_weight * loss_rect, float(torch.abs(rel_rg).item()), mc_floor_rel

    loss_hist: list[float] = []
    last_rel_err = 1.0
    mc_floors: list[float] = []

    for _step in range(1, steps + 1):
        mb = generator.mix_batch(batch_size, negative_replay_ratio=0.33, positive_replay_ratio=0.20)
        samples = list(mb.synthetic) + list(mb.verified_positives)
        # Re-simulate hard counterexample (L, beta) points directly on-the-fly
        for neg in mb.counterexamples:
            samples.append(
                generator._build_sample(int(neg.payload["L"]), float(neg.payload["beta_bare"]))
            )

        opt.zero_grad(set_to_none=True)
        total_loss = torch.tensor(0.0, dtype=torch.float64, device=dev)
        rel_errs: list[float] = []
        step_floors: list[float] = []
        for s in samples:
            l_s, r_e, mc_f = _eval_sample_loss(s)
            total_loss = total_loss + l_s
            rel_errs.append(r_e)
            step_floors.append(mc_f)

        mean_loss = total_loss / max(1, len(samples))
        mean_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        opt.step()
        sched.step()

        # Keep log_rate bounded in a physically stable smearing window
        with torch.no_grad():
            model.log_rate.clamp_(math.log(0.02), math.log(1.2))

        l_val = float(mean_loss.item())
        last_rel_err = float(np.mean(rel_errs))
        step_mc_floor = float(np.mean(step_floors)) if step_floors else 0.05
        mc_floors.append(step_mc_floor)
        loss_hist.append(l_val)
        # Smooth pass-rate calibrated against the irreducible Metropolis MC noise floor
        excess_err = max(0.0, last_rel_err - max(0.08, 1.5 * step_mc_floor))
        smooth_pass = float(np.clip(1.0 - excess_err / 0.25, 0.0, 1.0))
        generator.curriculum.update(loss=l_val, pass_rate=smooth_pass)

    # Exact post-training SU(2) gauge-equivariance audit, constant-rate baseline & OOD transfer
    model.eval()
    const_baseline = GaugeEquivariantSimplicialLayer(
        hidden_dim=16, base_rate=float(torch.exp(model.log_rate.detach()).item())
    ).to(dev)
    linear_gates = [m for m in const_baseline.gate_net if isinstance(m, nn.Linear)]
    assert linear_gates
    linear_gates[-1].weight.data.zero_()
    linear_gates[-1].bias.data.zero_()
    const_baseline.eval()
    with torch.no_grad():
        cplx_ood = generator.get_complex(ood_eval_L)
        ood_betas = (2.4, 3.0, 3.6)
        ood_errs: list[float] = []
        ood_base_errs: list[float] = []
        ood_floors: list[float] = []
        ood_tau_ints: list[float] = []
        last_ood_sample: SU2LatticeBatchSample | None = None
        for b_ood in ood_betas:
            ood_sample = generator._build_sample(ood_eval_L, beta=b_ood, n_cfgs=24)
            _, rel_b, floor_b = _eval_sample_loss(ood_sample)
            ood_errs.append(rel_b)
            ood_floors.append(floor_b)
            last_ood_sample = ood_sample
            # Burn-in / ensemble autocorrelation diagnostic & constant-rate smearing baseline
            _, w11_fine = compute_plaquette_holonomies(cplx_ood, ood_sample.U_fine)
            ood_tau_ints.append(
                estimate_integrated_autocorr(w11_fine.mean(dim=-1).cpu().numpy())
            )
            u_base = ood_sample.U_fine
            for _ in range(n_smear_steps):
                u_base = const_baseline(cplx_ood, u_base, dt=smear_dt)
            _, u_base_c = coarse_grain_su2_2x2(
                cplx_ood, u_base, coarse_complex=generator.get_complex(ood_eval_L // 2)
            )
            _, p_base_c = compute_plaquette_holonomies(generator.get_complex(ood_eval_L // 2), u_base_c)
            a_base = max(1e-8, (1.0 - float(p_base_c.mean().item())) / (6.0 * (math.pi ** 2)))
            ood_base_errs.append(abs(a_base - ood_sample.a_target_coarse) / max(ood_sample.a_target_coarse, 1e-6))
        ood_rel_err = float(np.mean(ood_errs))
        baseline_const_rel_err = float(np.mean(ood_base_errs))
        ood_mc_floor = float(np.mean(ood_floors))
        mc_plaq_tau_int = float(np.mean(ood_tau_ints))
        assert last_ood_sample is not None
        _, mean_smear_weight = model.step_with_mean_weight(cplx_ood, last_ood_sample.U_fine, dt=smear_dt)

        gen = torch.Generator(device=dev).manual_seed(generator.seed + 99)
        U_t = random_su2((2, cplx_ood.n1), dev, gen)
        om = random_su2((2, cplx_ood.n0), dev, gen)
        lhs = model(cplx_ood, gauge_transform_links(cplx_ood, U_t, om), dt=smear_dt)
        rhs = gauge_transform_links(cplx_ood, model(cplx_ood, U_t, dt=smear_dt), om)
        eq_err = float(torch.max(torch.abs(lhs - rhs)).item())

    first_linear = model.gate_net[0]
    actual_hidden_dim = int(first_linear.out_features) if isinstance(first_linear, nn.Linear) else 16
    mean_mc_floor = float(np.mean(mc_floors)) if mc_floors else ood_mc_floor
    manifest: CheckpointManifest | None = None
    if checkpoint_store is not None and steps > 0:
        manifest = checkpoint_store.save(
            model,
            model_family=generator.model_family,
            producer_module="equivariant_gnn",
            step=generator.curriculum.steps_completed,
            metrics={
                "initial_loss": loss_hist[0] if loss_hist else 0.0,
                "final_loss": loss_hist[-1] if loss_hist else 0.0,
                "train_rel_rg_err": last_rel_err,
                "ood_rel_rg_err": ood_rel_err,
                "baseline_const_rel_rg_err": baseline_const_rel_err,
                "mc_noise_floor_rel": mean_mc_floor,
                "mc_plaq_autocorr_tau_int": mc_plaq_tau_int,
                "gauge_equivariance_err": eq_err,
                "mean_smear_weight": mean_smear_weight,
            },
            curriculum=generator.curriculum,
            arch_config={
                "hidden_dim": actual_hidden_dim,
                "n_smear_steps": n_smear_steps,
                "smear_dt": smear_dt,
            },
        )

    return model, {
        "initial_loss": loss_hist[0] if loss_hist else 0.0,
        "final_loss": loss_hist[-1] if loss_hist else 0.0,
        "train_rel_rg_err": last_rel_err,
        "ood_eval_L": ood_eval_L,
        "ood_rel_rg_err": ood_rel_err,
        "baseline_const_rel_rg_err": baseline_const_rel_err,
        "mc_noise_floor_rel": mean_mc_floor,
        "mc_plaq_autocorr_tau_int": mc_plaq_tau_int,
        "gauge_equivariance_err": eq_err,
        "mean_smear_weight": mean_smear_weight,
        "manifest": manifest,
    }
