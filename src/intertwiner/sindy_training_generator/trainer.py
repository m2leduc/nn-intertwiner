from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F_nn

from intertwiner.training_generators_base import (
    CheckpointManifest,
    ContentAddressedCheckpointStore,
)

from .generator import SINDyTrajectoryGenerator
from .id_baselines import estimate_id_levina_bickel, estimate_id_twonn
from .models import HELD_OUT_FAMILIES, UNSEEN_DIM_FAMILIES, SINDyTrajectorySample
from .models_nn import (
    POINCARE_ENCODER_TYPE,
    AmortizedAIPoincareEstimator,
    SINDyPrunerNet,
    compute_multiscale_pca_spectrum,
    standardize_and_pad_trajectory,
)

# =============================================================================
# 6. Joint Training Loop (Amortized AI Poincare + CEGAR SINDy Pruner)
# =============================================================================


def _run_sindy_training_loop(
    generator: SINDyTrajectoryGenerator,
    p_net: AmortizedAIPoincareEstimator,
    s_net: SINDyPrunerNet,
    opt_p: torch.optim.Optimizer,
    sched_p: Any,
    opt_s: torch.optim.Optimizer,
    sched_s: Any,
    *,
    steps: int,
    batch_size: int,
    cegar_neg_weight: float,
    term_loss_weight: float,
    dev: torch.device,
    t_gen: torch.Generator,
    dim_mae_hist: list[float],
    denoise_hist: list[float],
    inv_acc_hist: list[float],
    term_acc_hist: list[float],
    term_prec_hist: list[float],
    term_rec_hist: list[float],
    cegar_2l_fp_hist: list[float],
) -> None:
    for _step in range(1, steps + 1):
        mb = generator.mix_batch(batch_size, negative_replay_ratio=0.30, positive_replay_ratio=0.15)
        trajs = list(mb.synthetic) + list(mb.verified_positives)

        # --- Step A: Amortized AI Poincare (Denoising Score on X_clean + Intrinsic Dim) ---
        tok_list = []
        tok_mask_list = []
        sum_list = []
        amb_list = []
        d_true_list = []
        x_clean_list = []
        mask_list = []

        for tr in trajs:
            # Supervise denoiser strictly on clean manifold coordinates X_clean
            X_clean_pad, mask_np, _, _ = standardize_and_pad_trajectory(tr.X_clean, max_dim=p_net.max_dim)
            spec = compute_multiscale_pca_spectrum(tr.X_noisy, pad_to=p_net.max_dim)
            tok_list.append(spec.tokens)
            tok_mask_list.append(spec.token_mask)
            sum_list.append(spec.summaries)
            amb_list.append(float(tr.ambient_dim))
            d_true_list.append(float(tr.true_intrinsic_dim))
            # Sample a random contiguous window across long trajectories (full phase coverage)
            win_len = min(48, len(X_clean_pad))
            start_w = int(generator.rng.integers(0, len(X_clean_pad) - win_len + 1)) if len(X_clean_pad) > win_len else 0
            x_clean_list.append(X_clean_pad[start_w : start_w + win_len])
            mask_list.append(mask_np)

        tok_t = torch.tensor(np.stack(tok_list, axis=0), dtype=torch.float64, device=dev)
        tok_m_t = torch.tensor(np.stack(tok_mask_list, axis=0), dtype=torch.float64, device=dev)
        sum_t = torch.tensor(np.stack(sum_list, axis=0), dtype=torch.float64, device=dev)
        amb_t = torch.tensor(amb_list, dtype=torch.float64, device=dev)
        d_true_t = torch.tensor(d_true_list, dtype=torch.float64, device=dev)

        opt_p.zero_grad(set_to_none=True)
        ctx = p_net.encode_context(tok_t, tok_m_t, sum_t)
        d_pred_t = p_net.predict_intrinsic_dim(tok_t, tok_m_t, sum_t, amb_t, ctx=ctx)
        dim_mask = d_true_t > 0
        if bool(dim_mask.any()):
            loss_dim = F_nn.smooth_l1_loss(d_pred_t[dim_mask], d_true_t[dim_mask], beta=0.25)
            dim_mae = float(torch.mean(torch.abs(d_pred_t[dim_mask] - d_true_t[dim_mask])).item())
        else:
            loss_dim = torch.tensor(0.0, dtype=torch.float64, device=dev)
            dim_mae = 0.0

        # Multi-scale denoising loss across log-uniform sigma in [0.005, 0.30]
        loss_denoise = torch.tensor(0.0, dtype=torch.float64, device=dev)
        for b_idx in range(len(trajs)):
            x_c = torch.tensor(x_clean_list[b_idx], dtype=torch.float64, device=dev)             # (P, max_dim)
            m_b = torch.tensor(mask_list[b_idx], dtype=torch.float64, device=dev).unsqueeze(0).expand_as(x_c)
            P = x_c.shape[0]
            # Shared noise scale per trajectory (matching inference on noisy trajectories)
            log_sig_scalar = (
                math.log(0.01)
                + (math.log(0.25) - math.log(0.01))
                * torch.rand((1, 1), dtype=torch.float64, device=dev, generator=t_gen)
            )
            log_sig = log_sig_scalar.expand(P, 1)
            sig = torch.exp(log_sig)
            eps_n = torch.randn(x_c.shape, dtype=torch.float64, device=dev, generator=t_gen) * m_b
            x_tilde = x_c + sig * eps_n
            x_hat = p_net.denoise(x_tilde, m_b, log_sig, ctx[b_idx : b_idx + 1].expand(P, -1))
            # Scale-normalized denoising score objective: E[ ||(x_hat - x_c)/sigma||^2 ]
            denom = torch.clamp(m_b.sum(dim=-1), min=1.0)
            per_pt = torch.sum(((x_hat - x_c) / sig) ** 2, dim=-1) / denom
            loss_denoise = loss_denoise + torch.mean(per_pt)
        loss_denoise = loss_denoise / max(1, len(trajs))

        loss_p = 3.5 * loss_dim + 1.0 * loss_denoise
        loss_p.backward()
        torch.nn.utils.clip_grad_norm_(p_net.parameters(), max_norm=5.0)
        opt_p.step()
        sched_p.step()

        dim_mae_hist.append(dim_mae)
        denoise_hist.append(float(loss_denoise.item()))

        # --- Step B: SINDy Invariant & Term Pruner (CEGAR Hard-Negative Weighted) ---
        inv_feats: list[np.ndarray] = []
        inv_labels: list[float] = []
        inv_weights: list[float] = []
        inv_is_2loop_cegar: list[bool] = []
        term_feats: list[np.ndarray] = []
        term_labels: list[float] = []

        for tr in trajs:
            for item in tr.invariant_items:
                inv_feats.append(item.features)
                inv_labels.append(1.0 if item.is_exact else 0.0)
                is_2l_neg = (not item.is_exact) and ("2loop" in item.cegar_tag)
                inv_is_2loop_cegar.append(is_2l_neg)
                hi_noise_scale = 1.35 if tr.noise_level >= 1e-3 else 1.0
                if item.is_exact and "laurent" in item.cegar_tag:
                    inv_weights.append(1.15 * hi_noise_scale * cegar_neg_weight)
                elif item.is_exact:
                    inv_weights.append(1.8)
                elif is_2l_neg:
                    inv_weights.append((1.75 if tr.noise_level >= 1e-3 else 1.0) * cegar_neg_weight)
                else:
                    inv_weights.append(1.0)
            for t_it in tr.term_items:
                term_feats.append(t_it.features)
                term_labels.append(1.0 if t_it.is_true_term else 0.0)

        # Inject PostgreSQL / offline CEGAR counterexamples directly as weighted negatives
        for neg in mb.counterexamples:
            if "invariant_features" in neg.payload:
                inv_feats.append(np.asarray(neg.payload["invariant_features"], dtype=np.float64))
                inv_labels.append(0.0)
                inv_is_2loop_cegar.append(False)
                inv_weights.append(cegar_neg_weight)

        opt_s.zero_grad(set_to_none=True)
        loss_s = torch.tensor(0.0, dtype=torch.float64, device=dev)
        inv_acc = 0.0
        term_acc = 0.0

        if inv_feats:
            f_i = torch.tensor(np.stack(inv_feats, axis=0), dtype=torch.float64, device=dev)
            y_i = torch.tensor(inv_labels, dtype=torch.float64, device=dev)
            w_i = torch.tensor(inv_weights, dtype=torch.float64, device=dev)
            logits_i = s_net.invariant_logits(f_i)
            bce_i = F_nn.binary_cross_entropy_with_logits(logits_i, y_i, reduction="none")
            loss_s = loss_s + torch.mean(w_i * bce_i)
            preds_i = (torch.sigmoid(logits_i) > 0.5).to(torch.float64)
            inv_acc = float((preds_i == y_i).float().mean().item())
            inv_acc_hist.append(inv_acc)
            mask_2l = torch.tensor(inv_is_2loop_cegar, dtype=torch.bool, device=dev)
            if mask_2l.any():
                cegar_2l_fp_hist.append(float((preds_i[mask_2l] > 0.5).float().mean().item()))

        if term_feats:
            f_t = torch.tensor(np.stack(term_feats, axis=0), dtype=torch.float64, device=dev)
            y_t = torch.tensor(term_labels, dtype=torch.float64, device=dev)
            logits_t = s_net.term_logits(f_t)
            pos_w = torch.tensor(1.15, dtype=torch.float64, device=dev)
            loss_s = loss_s + term_loss_weight * F_nn.binary_cross_entropy_with_logits(
                logits_t, y_t, pos_weight=pos_w
            )
            preds_t = (torch.sigmoid(logits_t) > 0.5).to(torch.float64)
            term_acc = float((preds_t == y_t).float().mean().item())
            tp = float(((preds_t == 1.0) & (y_t == 1.0)).sum().item())
            fp = float(((preds_t == 1.0) & (y_t == 0.0)).sum().item())
            fn = float(((preds_t == 0.0) & (y_t == 1.0)).sum().item())
            term_acc_hist.append(term_acc)
            term_prec_hist.append(tp / max(1.0, tp + fp))
            term_rec_hist.append(tp / max(1.0, tp + fn))

        if inv_feats or term_feats:
            loss_s.backward()
            torch.nn.utils.clip_grad_norm_(s_net.parameters(), max_norm=5.0)
            opt_s.step()
            sched_s.step()

        generator.curriculum.update(
            loss=dim_mae + float(loss_s.item()),
            pass_rate=0.5 * (inv_acc + (1.0 if dim_mae < 0.25 else 0.0)),
        )



def _evaluate_sindy_validation(
    generator: SINDyTrajectoryGenerator,
    p_net: AmortizedAIPoincareEstimator,
    s_net: SINDyPrunerNet,
    dev: torch.device,
    dim_mae_hist: list[float],
    denoise_hist: list[float],
    *,
    val_draws: int = 8,
) -> dict[str, float]:
    # Evaluate held-out validation metrics (fresh seeds on training families + unseen families)
    p_net.eval()
    s_net.eval()
    val_gen = SINDyTrajectoryGenerator(
        families=generator.families, n_points=generator.n_points, seed=generator.seed + 7919, device=dev
    )
    val_draws = max(1, int(val_draws))
    val_dim_errs: list[float] = []
    val_lb_errs: list[float] = []
    val_twonn_errs: list[float] = []
    val_denoise_losses: list[float] = []
    val_inv_correct: list[float] = []
    val_cegar_2l_fps: list[float] = []
    val_term_correct: list[float] = []
    val_tp = 0.0
    val_fp = 0.0
    val_fn = 0.0
    val_t_gen = torch.Generator(device=dev).manual_seed(generator.seed + 9187)

    def _eval_val_denoise(tr_s: SINDyTrajectorySample) -> float:
        with torch.no_grad():
            X_c_pad, m_np, _, _ = standardize_and_pad_trajectory(tr_s.X_clean, max_dim=p_net.max_dim)
            spec_v = compute_multiscale_pca_spectrum(tr_s.X_noisy, pad_to=None)
            tok_v = torch.tensor(spec_v.tokens, dtype=torch.float64, device=dev).unsqueeze(0)
            msk_v = torch.tensor(spec_v.token_mask, dtype=torch.float64, device=dev).unsqueeze(0)
            sum_v = torch.tensor(spec_v.summaries, dtype=torch.float64, device=dev).unsqueeze(0)
            ctx_v = p_net.encode_context(tok_v, msk_v, sum_v)
            x_c = torch.tensor(X_c_pad[: min(48, len(X_c_pad))], dtype=torch.float64, device=dev)
            m_b = torch.tensor(m_np, dtype=torch.float64, device=dev).unsqueeze(0).expand_as(x_c)
            P = x_c.shape[0]
            sig_v = 0.08
            ls_v = torch.full((P, 1), math.log(sig_v), dtype=torch.float64, device=dev)
            eps_v = torch.randn(x_c.shape, dtype=torch.float64, device=dev, generator=val_t_gen) * m_b
            x_hat_v = p_net.denoise(x_c + sig_v * eps_v, m_b, ls_v, ctx_v.expand(P, -1))
            denom = torch.clamp(m_b.sum(dim=-1), min=1.0)
            return float(torch.mean(torch.sum(((x_hat_v - x_c) / sig_v) ** 2, dim=-1) / denom).item())

    for fam in generator.families:
        val_nl = 2e-4 if "rg" in fam else 1e-3
        for _ in range(val_draws):
            tr_v = val_gen.generate_family_sample(fam, noise_level=val_nl)
            est_v = p_net.estimate_trajectory_manifold(tr_v.X_noisy, device=dev, is_dissipative=tr_v.is_dissipative)
            val_dim_errs.append(abs(float(est_v["intrinsic_dim_est"]) - float(tr_v.true_intrinsic_dim)))
            val_lb_errs.append(abs(estimate_id_levina_bickel(tr_v.X_noisy) - float(tr_v.true_intrinsic_dim)))
            val_twonn_errs.append(abs(estimate_id_twonn(tr_v.X_noisy) - float(tr_v.true_intrinsic_dim)))
            val_denoise_losses.append(_eval_val_denoise(tr_v))
            for item in tr_v.invariant_items:
                prob_i = float(s_net.predict_invariant_exact_prob(item.features)[0])
                pred_i = prob_i > 0.5
                val_inv_correct.append(1.0 if pred_i == item.is_exact else 0.0)
                if (not item.is_exact) and ("2loop" in item.cegar_tag):
                    val_cegar_2l_fps.append(1.0 if pred_i else 0.0)
            for t_it in tr_v.term_items:
                prob_t = float(s_net.predict_term_keep_prob(t_it.features)[0])
                pred_t = prob_t > 0.5
                val_term_correct.append(1.0 if pred_t == t_it.is_true_term else 0.0)
                if pred_t and t_it.is_true_term:
                    val_tp += 1.0
                elif pred_t and not t_it.is_true_term:
                    val_fp += 1.0
                elif (not pred_t) and t_it.is_true_term:
                    val_fn += 1.0

    # Audit high-noise CEGAR 2-loop FP rate at upper noise regime (5e-3)
    hi_noise_2l_fps: list[float] = []
    for _ in range(val_draws):
        tr_hi = val_gen.generate_family_sample("sm_rg_2loop_3d", noise_level=5e-3)
        for item in tr_hi.invariant_items:
            if (not item.is_exact) and ("2loop" in item.cegar_tag):
                hi_noise_2l_fps.append(1.0 if float(s_net.predict_invariant_exact_prob(item.features)[0]) > 0.5 else 0.0)

    unseen_dim_errs: list[float] = []
    unseen_ambient_dim_errs: list[float] = []
    unseen_inv_correct: list[float] = []
    unseen_term_correct: list[float] = []
    unseen_fams = [f for f in HELD_OUT_FAMILIES if f not in generator.families]
    for fam in unseen_fams:
        for _ in range(val_draws):
            tr_u = val_gen.generate_family_sample(fam, noise_level=1e-3)
            est_u = p_net.estimate_trajectory_manifold(tr_u.X_noisy, device=dev)
            err_u = abs(float(est_u["intrinsic_dim_est"]) - float(tr_u.true_intrinsic_dim))
            unseen_dim_errs.append(err_u)
            if fam in UNSEEN_DIM_FAMILIES:
                unseen_ambient_dim_errs.append(err_u)
            for item in tr_u.invariant_items:
                prob_i = float(s_net.predict_invariant_exact_prob(item.features)[0])
                unseen_inv_correct.append(1.0 if (prob_i > 0.5) == item.is_exact else 0.0)
            for t_it in tr_u.term_items:
                prob_t = float(s_net.predict_term_keep_prob(t_it.features)[0])
                unseen_term_correct.append(1.0 if (prob_t > 0.5) == t_it.is_true_term else 0.0)

    val_dim_mae = float(np.mean(val_dim_errs)) if val_dim_errs else (float(np.mean(dim_mae_hist[-10:])) if dim_mae_hist else 0.0)
    val_inv_acc = float(np.mean(val_inv_correct)) if val_inv_correct else 0.0
    val_term_acc = float(np.mean(val_term_correct)) if val_term_correct else 0.0
    unseen_family_dim_mae = float(np.mean(unseen_dim_errs)) if unseen_dim_errs else val_dim_mae
    unseen_dim_mae = float(np.mean(unseen_ambient_dim_errs)) if unseen_ambient_dim_errs else unseen_family_dim_mae
    unseen_family_inv_acc = float(np.mean(unseen_inv_correct)) if unseen_inv_correct else val_inv_acc
    unseen_family_term_acc = float(np.mean(unseen_term_correct)) if unseen_term_correct else val_term_acc

    final_dim_mae = val_dim_mae
    final_denoise_loss = float(np.mean(val_denoise_losses)) if val_denoise_losses else (
        float(np.mean(denoise_hist[-10:])) if denoise_hist else 0.0
    )
    final_inv_acc = val_inv_acc
    final_term_acc = val_term_acc
    term_precision = (val_tp / max(1.0, val_tp + val_fp)) if (val_tp + val_fp) > 0.0 else 0.0
    term_recall = (val_tp / max(1.0, val_tp + val_fn)) if (val_tp + val_fn) > 0.0 else 0.0
    cegar_2loop_fp_rate = float(np.mean(val_cegar_2l_fps)) if val_cegar_2l_fps else 0.0
    high_noise_cegar_2loop_fp_rate = float(np.mean(hi_noise_2l_fps)) if hi_noise_2l_fps else 0.0
    dim_mae_ci95 = (
        1.96 * float(np.std(val_dim_errs, ddof=1)) / math.sqrt(len(val_dim_errs))
        if len(val_dim_errs) > 1
        else 0.0
    )
    inv_acc_ci95 = (
        1.96 * float(np.std(val_inv_correct, ddof=1)) / math.sqrt(len(val_inv_correct))
        if len(val_inv_correct) > 1
        else 0.0
    )
    return {
        "val_dim_mae": val_dim_mae,
        "val_dim_mae_ci95": dim_mae_ci95,
        "val_levina_bickel_dim_mae": float(np.mean(val_lb_errs)) if val_lb_errs else 0.0,
        "val_twonn_dim_mae": float(np.mean(val_twonn_errs)) if val_twonn_errs else 0.0,
        "val_inv_acc": val_inv_acc,
        "val_inv_acc_ci95": inv_acc_ci95,
        "val_term_acc": val_term_acc,
        "unseen_family_dim_mae": unseen_family_dim_mae,
        "unseen_dim_mae": unseen_dim_mae,
        "unseen_family_inv_acc": unseen_family_inv_acc,
        "unseen_family_term_acc": unseen_family_term_acc,
        "final_dim_mae": final_dim_mae,
        "final_denoise_loss": final_denoise_loss,
        "final_inv_acc": final_inv_acc,
        "final_term_acc": final_term_acc,
        "term_precision": term_precision,
        "term_recall": term_recall,
        "cegar_2loop_fp_rate": cegar_2loop_fp_rate,
        "high_noise_cegar_2loop_fp_rate": high_noise_cegar_2loop_fp_rate,
    }

def train_sindy_and_amortized_poincare(
    generator: SINDyTrajectoryGenerator,
    *,
    poincare_net: AmortizedAIPoincareEstimator | None = None,
    pruner_net: SINDyPrunerNet | None = None,
    steps: int = 80,
    batch_size: int = 10,
    lr_poincare: float = 5e-3,
    lr_pruner: float = 8e-3,
    cegar_neg_weight: float = 4.0,
    term_loss_weight: float = 1.5,
    val_draws: int = 8,
    checkpoint_store: ContentAddressedCheckpointStore | None = None,
) -> tuple[AmortizedAIPoincareEstimator, SINDyPrunerNet, dict[str, Any]]:
    """
    Jointly train:
      1. AmortizedAIPoincareEstimator via multi-scale denoising score matching (supervised
         on X_clean) + exact intrinsic-dimension supervision across D in {2..7}, d_int in {1..3}.
      2. SINDyPrunerNet via CEGAR-weighted BCE distinguishing exact invariants from
         1-loop-on-2-loop RG and adiabatic hard negatives, plus sparse term pruning
         across degree-0, degree-1, and degree-2 polynomial vector fields.
    Evaluates held-out validation metrics including genuinely unseen dynamical families.
    """
    dev = generator.device
    resumed = (poincare_net is not None) or (pruner_net is not None)
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        torch.manual_seed(generator.seed)
        p_net = (poincare_net or AmortizedAIPoincareEstimator()).to(dev)
        s_net = (pruner_net or SINDyPrunerNet()).to(dev)
    p_net.train()
    s_net.train()

    lr_scale = 0.25 if resumed else 1.0
    opt_p = torch.optim.AdamW(p_net.parameters(), lr=lr_poincare * 1.6 * lr_scale, weight_decay=1e-5)
    opt_s = torch.optim.AdamW(s_net.parameters(), lr=lr_pruner * 1.5 * lr_scale, weight_decay=1e-5)
    sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_p, T_max=max(1, steps), eta_min=lr_poincare * 0.05 * lr_scale
    )
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_s, T_max=max(1, steps), eta_min=lr_pruner * 0.05 * lr_scale
    )
    t_gen = torch.Generator(device=dev).manual_seed(generator.seed + 303)

    dim_mae_hist: list[float] = []
    denoise_hist: list[float] = []
    inv_acc_hist: list[float] = []
    term_acc_hist: list[float] = []
    term_prec_hist: list[float] = []
    term_rec_hist: list[float] = []
    cegar_2l_fp_hist: list[float] = []

    _run_sindy_training_loop(
        generator,
        p_net,
        s_net,
        opt_p,
        sched_p,
        opt_s,
        sched_s,
        steps=steps,
        batch_size=batch_size,
        cegar_neg_weight=cegar_neg_weight,
        term_loss_weight=term_loss_weight,
        dev=dev,
        t_gen=t_gen,
        dim_mae_hist=dim_mae_hist,
        denoise_hist=denoise_hist,
        inv_acc_hist=inv_acc_hist,
        term_acc_hist=term_acc_hist,
        term_prec_hist=term_prec_hist,
        term_rec_hist=term_rec_hist,
        cegar_2l_fp_hist=cegar_2l_fp_hist,
    )
    val_metrics = _evaluate_sindy_validation(
        generator, p_net, s_net, dev, dim_mae_hist, denoise_hist, val_draws=val_draws
    )
    initial_dim_mae = dim_mae_hist[0] if dim_mae_hist else val_metrics["final_dim_mae"]

    manifests: dict[str, CheckpointManifest] = {}
    if checkpoint_store is not None and steps > 0:
        cum_step = generator.curriculum.steps_completed
        manifests["amortized_poincare"] = checkpoint_store.save(
            p_net,
            model_family="amortized_ai_poincare",
            producer_module="jet_sindy",
            step=cum_step,
            metrics={
                "final_dim_mae": val_metrics["final_dim_mae"],
                "val_dim_mae_ci95": val_metrics["val_dim_mae_ci95"],
                "unseen_family_dim_mae": val_metrics["unseen_family_dim_mae"],
                "unseen_dim_mae": val_metrics["unseen_dim_mae"],
                "final_denoise_loss": val_metrics["final_denoise_loss"],
            },
            curriculum=generator.curriculum,
            arch_config={
                "encoder_type": POINCARE_ENCODER_TYPE,
                "max_dim": p_net.max_dim,
                "tok_dim": p_net.tok_dim,
                "summary_dim": p_net.summary_dim,
                "ctx_dim": p_net.ctx_dim,
                "hidden_dim": p_net.hidden_dim,
            },
        )
        manifests["sindy_pruner"] = checkpoint_store.save(
            s_net,
            model_family="sindy_cegar_pruner",
            producer_module="jet_sindy",
            step=cum_step,
            metrics={
                "final_inv_acc": val_metrics["final_inv_acc"],
                "val_inv_acc_ci95": val_metrics["val_inv_acc_ci95"],
                "final_term_acc": val_metrics["final_term_acc"],
                "term_precision": val_metrics["term_precision"],
                "term_recall": val_metrics["term_recall"],
                "cegar_2loop_fp_rate": val_metrics["cegar_2loop_fp_rate"],
                "high_noise_cegar_2loop_fp_rate": val_metrics["high_noise_cegar_2loop_fp_rate"],
                "unseen_family_inv_acc": val_metrics["unseen_family_inv_acc"],
                "unseen_family_term_acc": val_metrics["unseen_family_term_acc"],
            },
            curriculum=generator.curriculum,
            arch_config={
                "inv_in_dim": s_net.inv_in_dim,
                "term_in_dim": s_net.term_in_dim,
                "hidden_dim": s_net.hidden_dim,
            },
        )

    return p_net, s_net, {
        "initial_dim_mae": initial_dim_mae,
        **{k: v for k, v in val_metrics.items() if k not in {"val_dim_mae", "val_inv_acc", "val_term_acc"}},
        "manifests": manifests,
    }
