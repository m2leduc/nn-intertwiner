"""QEC Tanner Neural-BP loss, evaluation, and training loop."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F_nn

from intertwiner.equivariant_simplicial_gnn import EquivariantTannerNeuralBP
from intertwiner.training_generators_base import (
    CheckpointManifest,
    ContentAddressedCheckpointStore,
)

from .css_codes import (
    CSSCodeBundle,
    build_default_qldpc_codes,
    build_rotated_surface_css_code,
    build_toric_css_code,
)
from .qec_baselines import evaluate_qec_baselines
from .qec_tanner import QECTannerTrainingGenerator


def compute_tanner_coset_loss(
    code: CSSCodeBundle,
    post_llr: torch.Tensor,
    syndrome: torch.Tensor,
    true_error: torch.Tensor,
    importance_weights: torch.Tensor,
    *,
    w_bce: float = 0.0,
    w_syndrome: float = 1.0,
    w_coset: float = 2.0,
    w_weight: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Stabilizer-degenerate, coset-aware differentiable QEC loss:
      1. Smooth padded-product syndrome satisfaction loss (X-stabilizer invariant):
           L_syn = mean_c (1 - (-1)^{s_c} * prod_{v in N(c)} tanh(L_v / 2)) / 2
      2. Smooth logical coset loss (strictly invariant under X-stabilizer degeneracy e -> e ^ g):
           L_coset = mean_l (1 - prod_{v in supp(L_Zl)} ((1 - 2 e_v) * tanh(L_v / 2))) / 2
      3. Soft Hamming-weight tie-breaker L_wt = mean(sigmoid(-L_v)) favoring minimal-weight
         coset representatives without penalizing equal-weight stabilizer-degenerate partners.
      4. Optional per-qubit BCE (default w_bce=0.0 so degenerate optimal decodings are unpenalized).
    """
    iw = importance_weights / torch.clamp(importance_weights.mean(), min=1e-12)

    # 1. Optional per-qubit BCE (disabled by default to preserve X-stabilizer degeneracy invariance)
    if w_bce > 0.0:
        bce_per_shot = F_nn.binary_cross_entropy_with_logits(
            -post_llr, true_error, reduction="none"
        ).mean(dim=-1)
        loss_bce = torch.mean(iw * bce_per_shot)
    else:
        loss_bce = torch.tensor(0.0, dtype=torch.float64, device=post_llr.device)

    # Soft bipolar spin variable t_v = tanh(post_llr / 2) in (-1, +1) (+1 = no error, -1 = error)
    t_pred = torch.tanh(0.5 * torch.clamp(post_llr, -16.0, 16.0))  # (B, n)

    # 2. Smooth syndrome satisfaction loss via padded check-neighbor product
    t_chk = t_pred[:, code.chk_nbr_idx]  # (B, m_z, d_max)
    t_chk_masked = torch.where(code.chk_nbr_mask.unsqueeze(0), t_chk, torch.ones_like(t_chk))
    soft_syn_parity = torch.prod(t_chk_masked, dim=-1)  # (B, m_z)
    target_syn_parity = 1.0 - 2.0 * syndrome            # (B, m_z)
    syn_per_shot = 0.5 * (1.0 - target_syn_parity * soft_syn_parity).mean(dim=-1)
    loss_syn = torch.mean(iw * syn_per_shot)

    # 3. Smooth logical coset loss (numerically stable log-abs product on weight-reduced L_Z)
    if code.k > 0:
        t_res = (1.0 - 2.0 * true_error) * t_pred       # (B, n)
        t_lz = t_res[:, code.lz_nbr_idx]                # (B, k, w_max)
        mask_lz = code.lz_nbr_mask.unsqueeze(0)
        t_lz_masked = torch.where(mask_lz, t_lz, torch.ones_like(t_lz))
        sign_lz = torch.prod(torch.where(t_lz_masked < 0.0, -1.0, 1.0), dim=-1)
        log_abs_lz = torch.where(
            mask_lz,
            torch.log(torch.clamp(torch.abs(t_lz_masked), min=1e-12)),
            torch.zeros_like(t_lz_masked),
        )
        soft_lz_parity = sign_lz * torch.exp(torch.clamp(log_abs_lz.sum(dim=-1), min=-30.0, max=0.0))
        coset_per_shot = 0.5 * (1.0 - soft_lz_parity).mean(dim=-1)
        loss_coset = torch.mean(iw * coset_per_shot)
    else:
        loss_coset = torch.tensor(0.0, dtype=torch.float64, device=post_llr.device)

    # 4. Stabilizer-degenerate soft minimum-weight tie-breaker
    wt_per_shot = torch.sigmoid(-torch.clamp(post_llr, -16.0, 16.0)).mean(dim=-1)
    loss_weight = torch.mean(iw * wt_per_shot)

    total = w_bce * loss_bce + w_syndrome * loss_syn + w_coset * loss_coset + w_weight * loss_weight
    return total, {
        "loss_bce": float(loss_bce.item()),
        "loss_syn": float(loss_syn.item()),
        "loss_coset": float(loss_coset.item()),
        "loss_weight": float(loss_weight.item()),
    }

@torch.no_grad()
def evaluate_tanner_decoder_metrics(
    bp: EquivariantTannerNeuralBP,
    code: CSSCodeBundle,
    *,
    p_phys: float = 0.05,
    n_shots: int = 256,
    seed: int = 123,
) -> dict[str, float]:
    """Evaluate exact syndrome clearance rate and logical error rate on `code`."""
    dev = code.chk_nbr_idx.device
    rng = np.random.default_rng(seed)
    errs = (rng.random((n_shots, code.n)) < p_phys).astype(np.int64)
    syns = (errs @ code.hz_dense.T) % 2
    llr_val = math.log((1.0 - p_phys) / p_phys)

    was_training = bp.training
    bp.eval()
    try:
        post = bp(
            code.hz_csr,
            torch.tensor(syns, dtype=torch.float64, device=dev),
            torch.full((n_shots, code.n), llr_val, dtype=torch.float64, device=dev),
        ).cpu().numpy()
    finally:
        if was_training:
            bp.train()
    pred = (post < 0.0).astype(np.int64)
    res = errs ^ pred
    unsat = np.any(((res @ code.hz_dense.T) % 2) != 0, axis=1)
    log_parity_err = np.any(((res @ code.logical_z_ops.T) % 2) != 0, axis=1)
    silent_log = (~unsat) & log_parity_err
    log_fail = unsat | log_parity_err
    syn_clear = float(1.0 - np.mean(unsat))
    ler = float(np.mean(log_fail))
    return {
        "syndrome_clear_rate": syn_clear,
        "syndrome_clear_rate_se": math.sqrt(max(syn_clear * (1.0 - syn_clear), 0.0) / max(1, n_shots)),
        "logical_error_rate": ler,
        "logical_error_rate_se": math.sqrt(max(ler * (1.0 - ler), 0.0) / max(1, n_shots)),
        "silent_logical_error_rate": float(np.mean(silent_log)),
        "p_phys": p_phys,
    }

def train_equivariant_tanner_bp(
    generator: QECTannerTrainingGenerator,
    *,
    decoder: EquivariantTannerNeuralBP | None = None,
    n_iters: int = 8,
    steps: int = 60,
    codes_per_step: int = 3,
    lr: float = 1.5e-2,
    mine_every: int = 15,
    ood_eval_codes: Sequence[CSSCodeBundle] | None = None,
    checkpoint_store: ContentAddressedCheckpointStore | None = None,
) -> tuple[EquivariantTannerNeuralBP, dict[str, Any]]:
    """
    Train EquivariantTannerNeuralBP across multiple CSS & qLDPC codes using
    rare-error importance sampling, active BP-stalled syndrome mining, and
    differentiable BCE + syndrome + logical-coset loss.
    """
    dev = generator.device
    resumed = decoder is not None
    bp = (decoder or EquivariantTannerNeuralBP(n_iters=n_iters)).to(dev)
    bp.train()
    effective_lr = lr * 0.10 if resumed else lr
    opt = torch.optim.AdamW(bp.parameters(), lr=effective_lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, steps), eta_min=effective_lr * 0.02
    )

    loss_hist: list[float] = []
    mined_total = 0
    ema_loss: float | None = None
    best_ema = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for step in range(1, steps + 1):
        if mine_every > 0 and (step == 1 or step % mine_every == 0):
            p_mine = float(generator.rng.uniform(*generator.p_range))
            mined_total += generator.mine_stalled_syndromes(bp, p_phys=p_mine, n_probe=64, max_store=12)

        mb = generator.mix_batch(codes_per_step, negative_replay_ratio=0.0, positive_replay_ratio=0.0)
        n_neg_shots = min(
            generator.replay.num_negatives,
            max(
                1 if generator.replay.num_negatives > 0 else 0,
                int(round(codes_per_step * generator.shots_per_batch * 0.15)),
            ),
        )
        neg_samples = generator.replay.sample_negatives(n_neg_shots)
        batches = list(mb.synthetic) + generator._assemble_replay_batch(neg_samples)

        opt.zero_grad(set_to_none=True)
        total_loss = torch.tensor(0.0, dtype=torch.float64, device=dev)
        total_shot_weight = 0.0
        syn_vals: list[float] = []

        for b in batches:
            code = generator.codes[b.code_name]
            post_llr = bp(code.hz_csr, b.syndrome, b.channel_llr)
            l_b, parts = compute_tanner_coset_loss(
                code, post_llr, b.syndrome, b.true_error, b.importance_weights
            )
            shot_w = float(b.true_error.shape[0]) * (1.25 if b.is_hard_tail else 1.0)
            total_loss = total_loss + shot_w * l_b
            total_shot_weight += shot_w
            syn_vals.append(parts["loss_syn"])

        mean_loss = total_loss / max(1.0, total_shot_weight)
        mean_loss.backward()
        torch.nn.utils.clip_grad_norm_(bp.parameters(), max_norm=2.0)
        opt.step()
        sched.step()

        # Keep learned BP damping/output weights strictly positive & bounded
        with torch.no_grad():
            bp.alpha_c2v.clamp_(0.10, 1.50)
            bp.beta_v2c.clamp_(0.10, 1.50)
            bp.logit_damp.clamp_(-3.0, 3.0)
            bp.gamma_out.clamp_(0.15, 2.00)

        l_val = float(mean_loss.item())
        loss_hist.append(l_val)
        ema_loss = l_val if ema_loss is None else (0.85 * ema_loss + 0.15 * l_val)
        if step >= max(1, steps // 4) and ema_loss < best_ema:
            best_ema = ema_loss
            best_state = {k: v.detach().clone() for k, v in bp.state_dict().items()}
        generator.curriculum.update(loss=l_val, pass_rate=1.0 - float(np.mean(syn_vals)))

    if best_state is not None:
        bp.load_state_dict(best_state)
    bp.eval()
    # Plain undamped BP baseline (alpha=1, beta=1, gamma=1, damp=sigmoid(20)~1.0)
    plain_bp = EquivariantTannerNeuralBP(n_iters=bp.n_iters).to(dev)
    with torch.no_grad():
        plain_bp.alpha_c2v.fill_(1.0)
        plain_bp.beta_v2c.fill_(1.0)
        plain_bp.logit_damp.fill_(20.0)
        plain_bp.gamma_out.fill_(1.0)
    plain_bp.eval()

    # Zero-shot OOD evaluation on larger unseen toric, surface & qLDPC codes
    if ood_eval_codes is None:
        qldpc = build_default_qldpc_codes(dev)
        eval_list = [
            build_toric_css_code(6, dev),
            build_rotated_surface_css_code(7, dev),
            qldpc["hgp_58_16_3"],
        ]
    else:
        eval_list = list(ood_eval_codes)

    ood_metrics: dict[str, dict[str, float]] = {}
    plain_bp_ood_metrics: dict[str, dict[str, float]] = {}
    bp_osd_ood_metrics: dict[str, dict[str, float]] = {}
    mwpm_ood_metrics: dict[str, dict[str, float]] = {}
    for ood_code in eval_list:
        ood_metrics[ood_code.name] = evaluate_tanner_decoder_metrics(
            bp, ood_code, p_phys=0.04, n_shots=256, seed=generator.seed + 55
        )
        plain_bp_ood_metrics[ood_code.name] = evaluate_tanner_decoder_metrics(
            plain_bp, ood_code, p_phys=0.04, n_shots=256, seed=generator.seed + 55
        )
        base_m = evaluate_qec_baselines(
            bp, ood_code, p_phys=0.04, n_shots=256, seed=generator.seed + 55
        )
        bp_osd_ood_metrics[ood_code.name] = base_m["bp_osd"]
        if "mwpm" in base_m:
            mwpm_ood_metrics[ood_code.name] = base_m["mwpm"]
        # Also evaluate hgp_58_16_3 at p_phys=0.01 to separate decoder gain from d=3 ML floor
        if ood_code.name == "hgp_58_16_3":
            ood_metrics["hgp_58_16_3_p01"] = evaluate_tanner_decoder_metrics(
                bp, ood_code, p_phys=0.01, n_shots=512, seed=generator.seed + 77
            )
            plain_bp_ood_metrics["hgp_58_16_3_p01"] = evaluate_tanner_decoder_metrics(
                plain_bp, ood_code, p_phys=0.01, n_shots=512, seed=generator.seed + 77
            )
            base_p01 = evaluate_qec_baselines(
                bp, ood_code, p_phys=0.01, n_shots=512, seed=generator.seed + 77
            )
            bp_osd_ood_metrics["hgp_58_16_3_p01"] = base_p01["bp_osd"]

    mean_damp = float(torch.sigmoid(bp.logit_damp).mean().item())
    final_loss_val = best_ema if best_state is not None else (loss_hist[-1] if loss_hist else 0.0)
    manifest: CheckpointManifest | None = None
    if checkpoint_store is not None and steps > 0:
        flat_metrics = {
            "initial_loss": loss_hist[0] if loss_hist else 0.0,
            "final_loss": final_loss_val,
            "mined_stalled_syndromes": float(mined_total),
            "mean_damp_alpha": mean_damp,
        }
        for cname, m in ood_metrics.items():
            flat_metrics[f"ood_{cname}_ler"] = m["logical_error_rate"]
            flat_metrics[f"ood_{cname}_syn_clear"] = m["syndrome_clear_rate"]
            flat_metrics[f"ood_{cname}_silent_ler"] = m["silent_logical_error_rate"]
            if cname in plain_bp_ood_metrics:
                flat_metrics[f"plain_bp_{cname}_ler"] = plain_bp_ood_metrics[cname]["logical_error_rate"]
                flat_metrics[f"plain_bp_{cname}_syn_clear"] = plain_bp_ood_metrics[cname]["syndrome_clear_rate"]
        manifest = checkpoint_store.save(
            bp,
            model_family=generator.model_family,
            producer_module="equivariant_gnn",
            step=generator.curriculum.steps_completed,
            metrics=flat_metrics,
            curriculum=generator.curriculum,
            arch_config={
                "n_iters": bp.n_iters,
                "has_logit_damp": True,
                "train_codes": list(generator.code_names),
            },
        )

    return bp, {
        "initial_loss": loss_hist[0] if loss_hist else 0.0,
        "final_loss": final_loss_val,
        "mined_stalled_syndromes": mined_total,
        "mean_damp_alpha": mean_damp,
        "ood_metrics": ood_metrics,
        "plain_bp_ood_metrics": plain_bp_ood_metrics,
        "bp_osd_ood_metrics": bp_osd_ood_metrics,
        "mwpm_ood_metrics": mwpm_ood_metrics,
        "manifest": manifest,
    }
