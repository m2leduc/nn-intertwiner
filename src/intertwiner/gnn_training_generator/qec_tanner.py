from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F_nn

from intertwiner.blackboard_controller import CounterexampleRow
from intertwiner.equivariant_simplicial_gnn import (
    EquivariantTannerNeuralBP,
)
from intertwiner.off_blackboard_store import LocalArtifactStore
from intertwiner.training_generators_base import (
    BaseTrainingGenerator,
    CheckpointManifest,
    ContentAddressedCheckpointStore,
    ReplaySample,
)

from .css_codes import (
    CSSCodeBundle,
    build_default_qldpc_codes,
    build_rotated_surface_css_code,
    build_toric_css_code,
)

# =============================================================================
# PART C: Multi-Code Rare-Error Importance Generator & Tanner BP Trainer
# =============================================================================

@dataclass(frozen=True)
class TannerSyndromeBatch:
    code_name: str
    p_phys: float
    syndrome: torch.Tensor            # (B, m_z) float64 in {0, 1}
    channel_llr: torch.Tensor         # (B, n)   float64
    true_error: torch.Tensor          # (B, n)   float64 in {0, 1}
    importance_weights: torch.Tensor  # (B,)     float64 (mean == 1.0)
    is_hard_tail: bool = False

class QECTannerTrainingGenerator(BaseTrainingGenerator[TannerSyndromeBatch]):
    """
    Multi-code CSS/qLDPC training generator featuring:
      - Simultaneous training across toric, rotated surface, and HGP qLDPC codes.
      - Rare-error importance sampling (tempered proposal + targeted multi-qubit clusters)
        paired with exact self-normalized importance weights at physical channel LLR.
      - Active mining of BP-stalled syndromes into CounterexampleReplayBuffer.
    """

    def __init__(
        self,
        *,
        train_codes: Sequence[CSSCodeBundle] | None = None,
        p_range: tuple[float, float] = (0.015, 0.11),
        shots_per_batch: int = 48,
        seed: int = 42,
        device: torch.device | None = None,
    ) -> None:
        super().__init__(
            model_family="qec_tanner_neural_bp",
            producer_modules=("equivariant_gnn",),
            seed=seed,
        )
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.p_range = p_range
        self.shots_per_batch = shots_per_batch
        self.rng = np.random.default_rng(seed)

        if train_codes is None:
            qldpc = build_default_qldpc_codes(self.device)
            codes = [
                build_toric_css_code(4, self.device),
                build_rotated_surface_css_code(3, self.device),
                build_rotated_surface_css_code(5, self.device),
                qldpc["hgp_34_4_3"],
            ]
        else:
            codes = list(train_codes)
        self.codes: dict[str, CSSCodeBundle] = {c.name: c for c in codes}
        self.code_names: tuple[str, ...] = tuple(self.codes.keys())
        # Precompute qubit-to-qubit Tanner 2-hop adjacency (qubits sharing a Z-check)
        self._qubit_nbrs: dict[str, list[np.ndarray]] = {}
        for c in codes:
            adj = (c.hz_dense.T @ c.hz_dense) > 0
            np.fill_diagonal(adj, False)
            self._qubit_nbrs[c.name] = [np.flatnonzero(adj[q]) for q in range(c.n)]

    def _sample_rare_importance_errors(
        self,
        code: CSSCodeBundle,
        p_phys: float,
        n_shots: int,
        *,
        difficulty: float,
    ) -> TannerSyndromeBatch:
        """
        Stratified rare-error sampler combining:
          - 50% exact zero-truncated Bernoulli(p_prop) importance samples with
            exact unbiased self-normalized importance weights w(e) = P_phys(e|wt>=1) / P_prop(e|wt>=1)
            (no post-hoc mutation of zero-weight rows and no ad-hoc exponent tempering).
          - 50% Tanner-graph-localized multi-qubit clusters (weight 2 .. ceil(d/2)+1)
            grown across qubits sharing Z-checks to expose short-cycle BP traps.
        Each stratum is self-normalized independently so cluster shots do not bias IS weights.
        """
        n = code.n
        n_imp = n_shots // 2
        n_clu = n_shots - n_imp

        # 1. Exact O(1) zero-truncated Binomial(n, p_prop | wt >= 1) importance sampling
        p_prop = min(0.14, max(p_phys, p_phys * (1.20 + 0.35 * difficulty) + 0.008))
        e_imp = np.zeros((n_imp, n), dtype=np.int64)
        if n_imp > 0:
            # Exact zero-truncated Binomial PMF over w = 1..n in log-space
            ks = np.arange(1, n + 1, dtype=np.int64)
            log_pmf = np.array(
                [
                    math.lgamma(n + 1)
                    - math.lgamma(int(k) + 1)
                    - math.lgamma(n - int(k) + 1)
                    + int(k) * math.log(p_prop)
                    + (n - int(k)) * math.log(1.0 - p_prop)
                    for k in ks
                ],
                dtype=np.float64,
            )
            log_pmf -= float(np.max(log_pmf))
            pmf = np.exp(log_pmf)
            pmf /= float(np.sum(pmf))
            wts = self.rng.choice(ks, size=n_imp, p=pmf)
            for r in range(n_imp):
                locs = self.rng.choice(n, size=int(wts[r]), replace=False)
                e_imp[r, locs] = 1
            wt_imp = wts.astype(np.float64)
            log_w = wt_imp * math.log(p_phys / p_prop) + (n - wt_imp) * math.log((1.0 - p_phys) / (1.0 - p_prop))
            log_w_shifted = np.clip(log_w - float(np.max(log_w)), -40.0, 0.0)
            w_imp = np.exp(log_w_shifted)
            w_imp = w_imp / max(float(np.mean(w_imp)), 1e-12)
        else:
            w_imp = np.zeros((0,), dtype=np.float64)

        # 2. Tanner-graph-localized rare multi-qubit clusters (qubits sharing Z-checks)
        e_clu = np.zeros((n_clu, n), dtype=np.int64)
        max_w = max(2, min(5, int(math.ceil(code.d_bound / 2.0)) + 1 + int(difficulty > 0.5)))
        q_nbrs = self._qubit_nbrs.get(code.name)
        if q_nbrs is None:
            adj = (code.hz_dense.T @ code.hz_dense) > 0
            np.fill_diagonal(adj, False)
            q_nbrs = [np.flatnonzero(adj[q]) for q in range(n)]
            self._qubit_nbrs[code.name] = q_nbrs

        for r in range(n_clu):
            w_t = min(n, int(self.rng.integers(2, max_w + 1)))
            chk = int(self.rng.integers(0, code.hz_dense.shape[0]))
            chk_qubits = np.flatnonzero(code.hz_dense[chk])
            seed_q = (
                int(chk_qubits[int(self.rng.integers(0, len(chk_qubits)))])
                if len(chk_qubits) > 0
                else int(self.rng.integers(0, n))
            )
            cluster = [seed_q]
            cluster_set = {seed_q}
            while len(cluster) < w_t:
                # Collect all unvisited qubits sharing a Z-check with current cluster
                frontier: list[int] = []
                for q in cluster:
                    for nb in q_nbrs[q]:
                        nb_i = int(nb)
                        if nb_i not in cluster_set:
                            frontier.append(nb_i)
                if frontier:
                    nxt = frontier[int(self.rng.integers(0, len(frontier)))]
                else:
                    remaining = [q for q in range(n) if q not in cluster_set]
                    if not remaining:
                        break
                    nxt = remaining[int(self.rng.integers(0, len(remaining)))]
                cluster.append(nxt)
                cluster_set.add(nxt)
            e_clu[r, cluster] = 1
        w_clu = np.ones(n_clu, dtype=np.float64)

        errors = np.vstack([e_imp, e_clu])
        weights = np.concatenate([w_imp, w_clu])
        weights = weights / max(float(np.mean(weights)), 1e-12)

        syndromes = (errors @ code.hz_dense.T) % 2
        prior_llr = math.log((1.0 - p_phys) / p_phys)

        return TannerSyndromeBatch(
            code_name=code.name,
            p_phys=p_phys,
            syndrome=torch.tensor(syndromes, dtype=torch.float64, device=self.device),
            channel_llr=torch.full((n_shots, n), prior_llr, dtype=torch.float64, device=self.device),
            true_error=torch.tensor(errors, dtype=torch.float64, device=self.device),
            importance_weights=torch.tensor(weights, dtype=torch.float64, device=self.device),
            is_hard_tail=False,
        )

    def sample_synthetic(
        self, batch_size: int, *, difficulty: float | None = None
    ) -> list[TannerSyndromeBatch]:
        diff = self.curriculum.difficulty if difficulty is None else float(difficulty)
        p_lo, p_hi = self.p_range
        out: list[TannerSyndromeBatch] = []
        for idx in range(batch_size):
            # Cycle across all training CSS/qLDPC families so every step sees diverse girths
            c_name = self.code_names[(idx + int(self.rng.integers(0, len(self.code_names)))) % len(self.code_names)]
            code = self.codes[c_name]
            # Log-uniform physical error rate p spanning low-p rare tail and near-threshold regime
            log_p = float(self.rng.uniform(math.log(p_lo), math.log(p_hi)))
            p_phys = math.exp(log_p)
            out.append(self._sample_rare_importance_errors(code, p_phys, self.shots_per_batch, difficulty=diff))
        return out

    @torch.no_grad()
    def mine_stalled_syndromes(
        self,
        bp: EquivariantTannerNeuralBP,
        *,
        code_name: str | None = None,
        p_phys: float = 0.06,
        n_probe: int = 64,
        max_store: int = 16,
    ) -> int:
        """
        Evaluate `bp` on fresh errors and push any BP-stalled (unsatisfied syndrome)
        or logical-flipping error patterns straight into CounterexampleReplayBuffer.
        """
        c_name = code_name or self.code_names[int(self.rng.integers(0, len(self.code_names)))]
        code = self.codes[c_name]
        probe = self._sample_rare_importance_errors(code, p_phys, n_probe, difficulty=1.0)
        was_training = bp.training
        bp.eval()
        try:
            post = bp(code.hz_csr, probe.syndrome, probe.channel_llr).cpu().numpy()
        finally:
            if was_training:
                bp.train()
        pred = (post < 0.0).astype(np.int64)
        true_e = probe.true_error.cpu().numpy().astype(np.int64)
        residual = true_e ^ pred

        syn_unsat = np.any(((residual @ code.hz_dense.T) % 2) != 0, axis=1)
        log_flip = np.any(((residual @ code.logical_z_ops.T) % 2) != 0, axis=1)
        hard_idxs = np.flatnonzero(syn_unsat | log_flip)

        mined = 0
        for idx in hard_idxs[:max_store]:
            viol = "QEC_BP_STALLED_SYNDROME" if syn_unsat[idx] else "QEC_LOGICAL_COSET_FLIP"
            err_vec = true_e[idx]
            # Deterministic content-based sample_id so identical stalled errors deduplicate cleanly
            err_digest = hashlib.sha256(
                f"{c_name}:{p_phys:.4f}:{err_vec.tobytes().hex()}".encode("ascii")
            ).hexdigest()[:16]
            sid = f"qec:{c_name}:{err_digest}"
            self.replay.add_negative(
                sample_id=sid,
                violation_code=viol,
                payload={
                    "code_name": c_name,
                    "p_phys": p_phys,
                    "true_error": err_vec.tolist(),
                },
                priority=2.5 if syn_unsat[idx] else 2.0,
            )
            mined += 1
        return mined

    def ingest_verified_blobs(self, blob_store: LocalArtifactStore, *, limit: int = 32) -> int:
        return 0  # QEC training samples are generated exactly from verified CSS parity matrices

    def format_counterexample(self, row: CounterexampleRow) -> dict[str, Any] | None:
        if row.violation_code not in {
            "QEC_BP_STALLED_SYNDROME",
            "QEC_LOGICAL_COSET_FLIP",
            "BOUNDARY_SQUARED_NONZERO",
        }:
            return None
        w = row.witness
        raw_code = w.get("code_name")
        if raw_code is None:
            c_name = self.code_names[0]
        else:
            c_name = str(raw_code)
            if c_name not in self.codes:
                # Reject unknown/OOD code names cleanly rather than silently remapping
                return None
        code = self.codes[c_name]
        p_phys = float(np.clip(float(w.get("p_phys", 0.05)), *self.p_range))
        if "true_error" in w:
            raw_err = w["true_error"]
            if len(raw_err) != code.n:
                return None
            err = [int(x) % 2 for x in raw_err]
        else:
            # Synthesize a weight-2 error on a check neighborhood if witness omitted raw bitstring
            e_arr = np.zeros(code.n, dtype=np.int64)
            nbrs = np.flatnonzero(code.hz_dense[0])
            e_arr[nbrs[: min(2, len(nbrs))]] = 1
            err = e_arr.tolist()
        return {"code_name": c_name, "p_phys": p_phys, "true_error": err}

    def decode_positive_replay(self, sample: ReplaySample) -> TannerSyndromeBatch:
        batches = self._assemble_replay_batch([sample])
        if not batches:
            raise KeyError(
                f"Unknown or unsupported QEC code_name {sample.payload.get('code_name')!r} in replay sample."
            )
        return batches[0]

    def _assemble_replay_batch(self, items: Sequence[ReplaySample]) -> list[TannerSyndromeBatch]:
        """Group hard-tail ReplaySamples by code_name into vectorized TannerSyndromeBatches."""
        grouped: dict[str, list[ReplaySample]] = {}
        for it in items:
            c_name = str(it.payload.get("code_name", ""))
            if c_name in self.codes:
                grouped.setdefault(c_name, []).append(it)

        batches: list[TannerSyndromeBatch] = []
        for c_name, rows in grouped.items():
            code = self.codes[c_name]
            errs = np.stack([np.asarray(r.payload["true_error"], dtype=np.int64) for r in rows], axis=0)
            syns = (errs @ code.hz_dense.T) % 2
            llrs = np.stack(
                [
                    np.full(code.n, math.log((1.0 - float(r.payload["p_phys"])) / float(r.payload["p_phys"])), dtype=np.float64)
                    for r in rows
                ],
                axis=0,
            )
            batches.append(
                TannerSyndromeBatch(
                    code_name=c_name,
                    p_phys=float(np.mean([float(r.payload["p_phys"]) for r in rows])),
                    syndrome=torch.tensor(syns, dtype=torch.float64, device=self.device),
                    channel_llr=torch.tensor(llrs, dtype=torch.float64, device=self.device),
                    true_error=torch.tensor(errs, dtype=torch.float64, device=self.device),
                    importance_weights=torch.ones(len(rows), dtype=torch.float64, device=self.device),
                    is_hard_tail=True,
                )
            )
        return batches

def compute_tanner_coset_loss(
    code: CSSCodeBundle,
    post_llr: torch.Tensor,
    syndrome: torch.Tensor,
    true_error: torch.Tensor,
    importance_weights: torch.Tensor,
    *,
    w_bce: float = 0.5,
    w_syndrome: float = 0.8,
    w_coset: float = 1.8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Differentiable degeneracy-aware QEC loss:
      1. Importance-weighted per-qubit BCE on (-post_llr, true_error).
      2. Smooth padded-product syndrome satisfaction loss:
           L_syn = mean_c (1 - (-1)^{s_c} * prod_{v in N(c)} tanh(L_v / 2)) / 2
      3. Smooth logical coset loss (invariant under X-stabilizer degeneracy):
           L_coset = mean_l (1 - prod_{v in supp(L_Zl)} ((1 - 2 e_v) * tanh(L_v / 2))) / 2
    """
    iw = importance_weights / torch.clamp(importance_weights.mean(), min=1e-12)

    # 1. Per-qubit BCE (positive logit = error, so pass -post_llr)
    bce_per_shot = F_nn.binary_cross_entropy_with_logits(
        -post_llr, true_error, reduction="none"
    ).mean(dim=-1)
    loss_bce = torch.mean(iw * bce_per_shot)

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

    total = w_bce * loss_bce + w_syndrome * loss_syn + w_coset * loss_coset
    return total, {
        "loss_bce": float(loss_bce.item()),
        "loss_syn": float(loss_syn.item()),
        "loss_coset": float(loss_coset.item()),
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
    bp = (decoder or EquivariantTannerNeuralBP(n_iters=n_iters)).to(dev)
    bp.train()
    opt = torch.optim.AdamW(bp.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.02)

    loss_hist: list[float] = []
    mined_total = 0

    for step in range(1, steps + 1):
        if mine_every > 0 and (step == 1 or step % mine_every == 0):
            mined_total += generator.mine_stalled_syndromes(bp, p_phys=0.06, n_probe=64, max_store=12)

        mb = generator.mix_batch(codes_per_step, negative_replay_ratio=0.0, positive_replay_ratio=0.0)
        n_neg_shots = min(
            generator.replay.num_negatives,
            max(
                1 if generator.replay.num_negatives > 0 else 0,
                int(round(codes_per_step * generator.shots_per_batch * 0.25)),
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
        torch.nn.utils.clip_grad_norm_(bp.parameters(), max_norm=5.0)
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
        generator.curriculum.update(loss=l_val, pass_rate=1.0 - float(np.mean(syn_vals)))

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
    for ood_code in eval_list:
        ood_metrics[ood_code.name] = evaluate_tanner_decoder_metrics(
            bp, ood_code, p_phys=0.04, n_shots=256, seed=generator.seed + 55
        )
        plain_bp_ood_metrics[ood_code.name] = evaluate_tanner_decoder_metrics(
            plain_bp, ood_code, p_phys=0.04, n_shots=256, seed=generator.seed + 55
        )
        # Also evaluate hgp_58_16_3 at p_phys=0.01 to separate decoder gain from d=3 ML floor
        if ood_code.name == "hgp_58_16_3":
            ood_metrics["hgp_58_16_3_p01"] = evaluate_tanner_decoder_metrics(
                bp, ood_code, p_phys=0.01, n_shots=512, seed=generator.seed + 77
            )
            plain_bp_ood_metrics["hgp_58_16_3_p01"] = evaluate_tanner_decoder_metrics(
                plain_bp, ood_code, p_phys=0.01, n_shots=512, seed=generator.seed + 77
            )

    mean_damp = float(torch.sigmoid(bp.logit_damp).mean().item())
    manifest: CheckpointManifest | None = None
    if checkpoint_store is not None:
        flat_metrics = {
            "initial_loss": loss_hist[0] if loss_hist else 0.0,
            "final_loss": loss_hist[-1] if loss_hist else 0.0,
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
            step=steps,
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
        "final_loss": loss_hist[-1] if loss_hist else 0.0,
        "mined_stalled_syndromes": mined_total,
        "mean_damp_alpha": mean_damp,
        "ood_metrics": ood_metrics,
        "plain_bp_ood_metrics": plain_bp_ood_metrics,
        "manifest": manifest,
    }
