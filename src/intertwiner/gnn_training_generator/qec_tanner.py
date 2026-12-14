from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from intertwiner._contracts import CounterexampleRow
from intertwiner.equivariant_simplicial_gnn import (
    EquivariantTannerNeuralBP,
)
from intertwiner.off_blackboard_store import LocalArtifactStore
from intertwiner.training_generators_base import (
    BaseTrainingGenerator,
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
    # True for exact zero-truncated Binomial IS shots; False for auxiliary cluster/replay strata
    is_exact_is_mask: torch.Tensor | None = None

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
        Two-stratum curriculum sampler combining:
          - Stratum 1 (50%): exact zero-truncated Binomial(n, p_prop | wt >= 1) importance
            samples with exact unbiased self-normalized IS weights
            ``w(e) = P_phys(e | wt >= 1) / P_prop(e | wt >= 1)`` (flagged by ``is_exact_is_mask=True``).
          - Stratum 2 (50%): auxiliary Tanner-graph-localized multi-qubit cluster shots
            (weight 2 .. ceil(d/2)+1 across qubits sharing Z-checks) downweighted by a
            fixed auxiliary curriculum weight ``cluster_scale`` (flagged by ``is_exact_is_mask=False``;
            intentionally NOT an unbiased IS stratum, used to expose short-cycle BP traps).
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
        cluster_scale = min(0.25, max(0.02, p_phys * 2.0))
        w_clu = np.full(n_clu, cluster_scale, dtype=np.float64)

        errors = np.vstack([e_imp, e_clu])
        weights = np.concatenate([w_imp, w_clu])
        weights = weights / max(float(np.mean(weights)), 1e-12)

        syndromes = (errors @ code.hz_dense.T) % 2
        prior_llr = math.log((1.0 - p_phys) / p_phys)

        exact_is_mask = np.concatenate(
            [np.ones(n_imp, dtype=bool), np.zeros(n_clu, dtype=bool)]
        )
        return TannerSyndromeBatch(
            code_name=code.name,
            p_phys=p_phys,
            syndrome=torch.tensor(syndromes, dtype=torch.float64, device=self.device),
            channel_llr=torch.full((n_shots, n), prior_llr, dtype=torch.float64, device=self.device),
            true_error=torch.tensor(errors, dtype=torch.float64, device=self.device),
            importance_weights=torch.tensor(weights, dtype=torch.float64, device=self.device),
            is_hard_tail=False,
            is_exact_is_mask=torch.tensor(exact_is_mask, dtype=torch.bool, device=self.device),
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
            replay_src = "witness"
        else:
            # Violation-guided synthetic augmentation when witness omitted raw bitstring
            e_arr = np.zeros(code.n, dtype=np.int64)
            raw_chk = w.get("check_idx")
            chk_idx = (
                int(raw_chk) % code.hz_dense.shape[0]
                if isinstance(raw_chk, (int, float))
                else int(self.rng.integers(0, code.hz_dense.shape[0]))
            )
            nbrs = np.flatnonzero(code.hz_dense[chk_idx])
            e_arr[nbrs[: min(2, len(nbrs))]] = 1
            err = e_arr.tolist()
            replay_src = "synthetic_violation_augmentation"
        return {"code_name": c_name, "p_phys": p_phys, "true_error": err, "replay_source": replay_src}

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

