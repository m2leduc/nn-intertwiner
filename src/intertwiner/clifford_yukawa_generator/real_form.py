from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_nn

from intertwiner._contracts import CounterexampleRow
from intertwiner.clifford_bridge_proposer import (
    CliffordBivectorAlgebra,
    SpinEquivariantBivectorLayer,
)
from intertwiner.off_blackboard_store import LocalArtifactStore
from intertwiner.training_generators_base import (
    BaseTrainingGenerator,
    CheckpointManifest,
    ContentAddressedCheckpointStore,
    CurriculumState,
    ReplaySample,
)

SubalgebraName = Literal["su2", "sl2r", "so4", "so31", "so22"]

# =============================================================================
# PART A: Clifford Real-Form Obstruction & Spin-Equivariant Bivector Generator
# =============================================================================

@dataclass(frozen=True)
class CliffordSubalgebraSample:
    signature: tuple[int, int]             # (p, q)
    algebra_name: str                      # e.g. 'su2', 'sl2r', 'so4', 'so31'
    feasible: bool                         # True iff exact real-form embedding exists
    subalgebra_dim: int
    feature_vec: np.ndarray                # (10,) invariant signature + Killing features
    noisy_frame: np.ndarray | None         # (k, m) noisy Spin(p,q)-conjugated bivector frame
    target_frame: np.ndarray | None        # (k, m) exact Spin(p,q)-conjugated bivector frame
    target_sc: np.ndarray | None           # (k, k, k) exact structure constants of target_frame

def _canonical_subalgebra_frame(
    alg: CliffordBivectorAlgebra,
    subalgebra: SubalgebraName,
) -> np.ndarray | None:
    """
    Construct an exact canonical bivector frame W_0 (k, m) inside Cl(p, q) when
    the real form embeds into spin(p, q), or return None if obstructed.
    Preserves exact (p, q) <-> (q, p) signature isomorphism spin(p, q) ~= spin(q, p).
    """
    p, q, m = alg.p, alg.q, alg.m

    def _select_pairs(pairs: Sequence[tuple[int, int]]) -> np.ndarray:
        W = np.zeros((len(pairs), m), dtype=np.float64)
        for row, pair in enumerate(pairs):
            W[row, alg.pair_to_idx[pair]] = 1.0
        return W

    if subalgebra == "su2":
        if p >= 3:
            return _select_pairs([(0, 1), (0, 2), (1, 2)])
        if q >= 3:
            return _select_pairs([(p, p + 1), (p, p + 2), (p + 1, p + 2)])
        return None
    if subalgebra == "sl2r":
        if p >= 2 and q >= 1:
            return _select_pairs([(0, 1), (0, p), (1, p)])
        if q >= 2 and p >= 1:
            return _select_pairs([(0, p), (0, p + 1), (p, p + 1)])
        return None
    if subalgebra == "so4":
        if p >= 4:
            return _select_pairs([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
        if q >= 4:
            return _select_pairs(
                [(p, p + 1), (p, p + 2), (p, p + 3), (p + 1, p + 2), (p + 1, p + 3), (p + 2, p + 3)]
            )
        if p >= 3 and q >= 3:
            return _select_pairs([(0, 1), (0, 2), (1, 2), (p, p + 1), (p, p + 2), (p + 1, p + 2)])
        return None
    if subalgebra == "so31":
        if p >= 3 and q >= 1:
            return _select_pairs([(0, 1), (0, 2), (0, p), (1, 2), (1, p), (2, p)])
        if q >= 3 and p >= 1:
            return _select_pairs([(0, p), (0, p + 1), (0, p + 2), (p, p + 1), (p, p + 2), (p + 1, p + 2)])
        return None
    if subalgebra == "so22":
        if p >= 2 and q >= 2:
            return _select_pairs([(0, 1), (0, p), (1, p), (0, p + 1), (1, p + 1), (p, p + 1)])
        return None

    raise ValueError(f"Unknown subalgebra: {subalgebra!r}")

def _real_form_feature_vector(
    p: int, q: int, sub_dim: int, k_pos: int, k_neg: int, k_zero: int
) -> np.ndarray:
    """
    10-D coordinate-free structural feature vector for RealFormFeasibilityNet.
    Uses manifestly (p, q) <-> (q, p)-symmetric ambient invariants and raw
    subalgebra Killing-inertia counts with zero feasibility-label leakage.
    """
    amb_dim = (p + q) * (p + q - 1) // 2
    amb_neg = p * (p - 1) // 2 + q * (q - 1) // 2
    amb_pos = p * q
    amb_rank = (p + q) // 2
    p_hi = max(p, q)
    p_lo = min(p, q)
    return np.array(
        [
            p_hi / 5.0,
            p_lo / 5.0,
            amb_dim / 15.0,
            amb_pos / 10.0,
            amb_neg / 15.0,
            sub_dim / 6.0,
            k_pos / 6.0,
            k_neg / 6.0,
            k_zero / 6.0,
            amb_rank / 4.0,
        ],
        dtype=np.float64,
    )

_ALGEBRA_KILLING_SIGS: dict[SubalgebraName, tuple[int, int, int, int]] = {
    # name -> (dim, n_pos, n_neg, n_zero)
    "su2": (3, 0, 3, 0),
    "sl2r": (3, 2, 1, 0),
    "so4": (6, 0, 6, 0),
    "so31": (6, 3, 3, 0),
    "so22": (6, 4, 2, 0),
}
_ALL_SUBALGEBRAS: tuple[SubalgebraName, ...] = ("su2", "sl2r", "so4", "so31", "so22")
_DEFAULT_TRAIN_SIGNATURES: tuple[tuple[int, int], ...] = (
    (2, 0), (1, 1),
    (3, 0), (2, 1), (1, 2), (0, 3),
    (4, 0), (3, 1), (2, 2), (1, 3), (0, 4),
    (6, 0), (5, 1), (4, 2), (3, 3),
)

class CliffordRealFormGenerator(BaseTrainingGenerator[CliffordSubalgebraSample]):
    """
    Generates exact Spin(p, q)-conjugated bivector frames and hard-negative
    real-form obstructions for training RealFormFeasibilityNet and
    SpinEquivariantBivectorLayer.
    """

    def __init__(
        self,
        *,
        signatures: Sequence[tuple[int, int]] = _DEFAULT_TRAIN_SIGNATURES,
        seed: int = 42,
        device: torch.device | None = None,
    ) -> None:
        super().__init__(
            model_family="clifford_real_form",
            producer_modules=("clifford_gatr", "bridge_opt"),
            seed=seed,
        )
        self.signatures = tuple(signatures)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rng = np.random.default_rng(seed)
        self._algebras: dict[tuple[int, int], CliffordBivectorAlgebra] = {}

    def get_algebra(self, sig: tuple[int, int]) -> CliffordBivectorAlgebra:
        if sig not in self._algebras:
            self._algebras[sig] = CliffordBivectorAlgebra(sig[0], sig[1], device=self.device)
        return self._algebras[sig]

    def sample_synthetic(
        self, batch_size: int, *, difficulty: float | None = None
    ) -> list[CliffordSubalgebraSample]:
        diff = self.curriculum.difficulty if difficulty is None else float(difficulty)
        noise_sigma = 0.04 + 0.16 * diff
        out: list[CliffordSubalgebraSample] = []

        for _ in range(batch_size):
            sig = self.signatures[int(self.rng.integers(0, len(self.signatures)))]
            name = _ALL_SUBALGEBRAS[int(self.rng.integers(0, len(_ALL_SUBALGEBRAS)))]
            alg = self.get_algebra(sig)
            sub_dim, k_pos, k_neg, k_zero = _ALGEBRA_KILLING_SIGS[name]
            feat = _real_form_feature_vector(sig[0], sig[1], sub_dim, k_pos, k_neg, k_zero)

            W0 = _canonical_subalgebra_frame(alg, name)
            if W0 is None:
                out.append(
                    CliffordSubalgebraSample(
                        signature=sig, algebra_name=name, feasible=False, subalgebra_dim=sub_dim,
                        feature_vec=feat, noisy_frame=None, target_frame=None, target_sc=None,
                    )
                )
                continue

            # Random Spin(p, q) rotor conjugation preserves structure constants identically
            theta = torch.tensor(
                self.rng.normal(scale=0.35 + 0.35 * diff, size=alg.m),
                dtype=torch.float64,
                device=self.device,
            )
            Ad_R = alg.spin_adjoint_matrix(theta).cpu().numpy()
            W_rot = W0 @ Ad_R.T  # (k, m)

            S_np = alg.S_t.cpu().numpy()
            br = np.einsum("ai,bj,ijk->abk", W0, W0, S_np)
            sc = np.einsum("abk,ck->abc", br, W0)
            W_noisy = W_rot + self.rng.normal(scale=noise_sigma, size=W_rot.shape)

            out.append(
                CliffordSubalgebraSample(
                    signature=sig, algebra_name=name, feasible=True, subalgebra_dim=sub_dim,
                    feature_vec=feat, noisy_frame=W_noisy, target_frame=W_rot, target_sc=sc,
                )
            )
        return out

    def sample_denoising_batch(
        self,
        signature: tuple[int, int],
        subalgebra: SubalgebraName,
        batch_size: int,
        *,
        noise_sigma: float | None = None,
        difficulty: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate a homogeneous (B, k, m) denoising batch for SpinEquivariantBivectorLayer."""
        alg = self.get_algebra(signature)
        W0 = _canonical_subalgebra_frame(alg, subalgebra)
        if W0 is None:
            raise ValueError(f"{subalgebra} does not embed in Cl{signature}.")
        diff = self.curriculum.difficulty if difficulty is None else float(difficulty)
        sigma = (0.04 + 0.16 * diff) if noise_sigma is None else float(noise_sigma)
        rotor_scale = 0.35 + 0.35 * diff if difficulty is not None else 0.45
        S_np = alg.S_t.cpu().numpy()
        sc = np.einsum("abk,ck->abc", np.einsum("ai,bj,ijk->abk", W0, W0, S_np), W0)

        W_targets = []
        W_noisys = []
        for _ in range(batch_size):
            theta = torch.tensor(
                self.rng.normal(scale=rotor_scale, size=alg.m), dtype=torch.float64, device=self.device
            )
            Ad_R = alg.spin_adjoint_matrix(theta).cpu().numpy()
            W_rot = W0 @ Ad_R.T
            W_targets.append(W_rot)
            W_noisys.append(W_rot + self.rng.normal(scale=sigma, size=W_rot.shape))

        return (
            torch.tensor(np.stack(W_noisys, axis=0), dtype=torch.float64, device=self.device),
            torch.tensor(np.stack(W_targets, axis=0), dtype=torch.float64, device=self.device),
            torch.tensor(sc, dtype=torch.float64, device=self.device),
        )

    def ingest_verified_blobs(self, blob_store: LocalArtifactStore, *, limit: int = 64) -> int:
        return 0  # Clifford real-form records are purely symbolic (no heavy blobs)

    def format_counterexample(self, row: CounterexampleRow) -> dict[str, Any] | None:
        if row.violation_code not in {
            "NON_COMPACT_REAL_FORM",
            "KILLING_SIGNATURE_MISMATCH",
        }:
            return None
        w = row.witness
        failures = w.get("failures") if isinstance(w.get("failures"), list) else []
        first_fail = failures[0] if (failures and isinstance(failures[0], dict)) else {}
        raw_ksig = (
            w.get("killing_signature")
            or w.get("discovered_killing_signature")
            or first_fail.get("discovered_signature")
        )
        if not isinstance(raw_ksig, (list, tuple)) or len(raw_ksig) != 3:
            return None
        k_sig = (int(raw_ksig[0]), int(raw_ksig[1]), int(raw_ksig[2]))
        sub_dim = int(sum(k_sig))
        if sub_dim <= 0 or any(v < 0 for v in k_sig):
            return None

        raw_sig = w.get("clifford_signature") or first_fail.get("clifford_signature")
        if isinstance(raw_sig, (list, tuple)) and len(raw_sig) >= 2:
            sig = (int(raw_sig[0]), int(raw_sig[1]))
        elif row.violation_code == "NON_COMPACT_REAL_FORM" or first_fail.get("policy") == "compact":
            p_min = 3
            while (p_min * (p_min - 1)) // 2 < sub_dim:
                p_min += 1
            sig = (p_min, 0)
        else:
            return None
        if sig[0] < 0 or sig[1] < 0 or (sig[0] + sig[1]) < 2:
            return None
        feat = _real_form_feature_vector(
            int(sig[0]), int(sig[1]), sub_dim, int(k_sig[0]), int(k_sig[1]), int(k_sig[2])
        )
        return {
            "signature": list(sig),
            "subalgebra_dim": sub_dim,
            "feature_vec": feat.tolist(),
            "feasible": False,
        }

    def decode_positive_replay(self, sample: ReplaySample) -> CliffordSubalgebraSample:
        p = sample.payload
        return CliffordSubalgebraSample(
            signature=(int(p["signature"][0]), int(p["signature"][1])),
            algebra_name=str(p.get("algebra_name", "su2")),
            feasible=bool(p.get("feasible", True)),
            subalgebra_dim=int(p["subalgebra_dim"]),
            feature_vec=np.asarray(p["feature_vec"], dtype=np.float64),
            noisy_frame=None,
            target_frame=None,
            target_sc=None,
        )

class RealFormFeasibilityNet(nn.Module):
    """Fast invariant MLP screening whether a real Lie form embeds into Cl(p, q)."""

    def __init__(self, in_dim: int = 10, hidden_dim: int = 32) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, dtype=torch.float64),
            nn.LayerNorm(hidden_dim, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, dtype=torch.float64),
            nn.LayerNorm(hidden_dim, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, dtype=torch.float64),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x).squeeze(-1)
        return out

def train_clifford_bivector_and_feasibility(
    generator: CliffordRealFormGenerator,
    *,
    feas_net: RealFormFeasibilityNet | None = None,
    biv_layer: SpinEquivariantBivectorLayer | None = None,
    denoiser_sig: tuple[int, int] = (2, 1),
    denoiser_subalgebra: SubalgebraName = "sl2r",
    steps: int = 120,
    batch_size: int = 32,
    lr: float = 1e-2,
    checkpoint_store: ContentAddressedCheckpointStore | None = None,
) -> dict[str, Any]:
    """
    Jointly train:
      1. RealFormFeasibilityNet on synthetic + counterexample real-form obstructions.
      2. SpinEquivariantBivectorLayer to project noisy Spin(p, q)-conjugated frames
         back onto exact Lie-bracket-closed subalgebras while preserving exact equivariance.
    """
    dev = generator.device
    alg = generator.get_algebra(denoiser_sig)
    sub_dim = _ALGEBRA_KILLING_SIGS[denoiser_subalgebra][0]
    resumed_feas = feas_net is not None
    resumed_biv = biv_layer is not None
    if feas_net is None or biv_layer is None:
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
            torch.manual_seed(generator.seed)
            if feas_net is None:
                feas_net = RealFormFeasibilityNet()
            if biv_layer is None:
                biv_layer = SpinEquivariantBivectorLayer(alg, c_in=sub_dim, c_out=sub_dim)
    feas_net = feas_net.to(dev)
    opt_f = torch.optim.AdamW(feas_net.parameters(), lr=lr * 0.25 if resumed_feas else lr)
    biv_layer = biv_layer.to(dev)
    opt_b = torch.optim.AdamW(biv_layer.parameters(), lr=lr * 0.25 if resumed_biv else lr)

    last_feas_acc = 0.0
    last_biv_loss = 0.0
    denoiser_curr = CurriculumState(max_stage=generator.curriculum.max_stage)
    if resumed_biv:
        denoiser_curr.steps_completed = generator.curriculum.steps_completed

    feas_net.train()
    biv_layer.train()
    for _step in range(1, steps + 1):
        # 1. Feasibility screen step (mixing synthetic + counterexample hard negatives)
        mb = generator.mix_batch(batch_size, negative_replay_ratio=0.25, positive_replay_ratio=0.0)
        feats = [s.feature_vec for s in mb.synthetic]
        labels = [1.0 if s.feasible else 0.0 for s in mb.synthetic]
        for neg in mb.counterexamples:
            feats.append(np.asarray(neg.payload["feature_vec"], dtype=np.float64))
            labels.append(0.0)

        x_f = torch.tensor(np.stack(feats, axis=0), dtype=torch.float64, device=dev)
        y_f = torch.tensor(labels, dtype=torch.float64, device=dev)

        opt_f.zero_grad(set_to_none=True)
        logits = feas_net(x_f)
        loss_f = F_nn.binary_cross_entropy_with_logits(logits, y_f)
        loss_f.backward()
        opt_f.step()
        last_feas_acc = float(
            ((torch.sigmoid(logits) > 0.5).to(torch.float64) == y_f).float().mean().item()
        )
        generator.curriculum.update(loss=float(loss_f.item()), pass_rate=last_feas_acc)

        # 2. Spin-equivariant bivector denoising step (independent denoiser curriculum)
        W_noisy, W_tgt, sc_t = generator.sample_denoising_batch(
            denoiser_sig,
            denoiser_subalgebra,
            batch_size=max(8, batch_size // 2),
            difficulty=denoiser_curr.difficulty,
        )
        opt_b.zero_grad(set_to_none=True)
        W_pred = W_noisy + biv_layer(W_noisy)  # Residual Spin(p, q)-equivariant refinement
        br_pred = torch.einsum("bpi,bqj,ijk->bpqk", W_pred, W_pred, alg.S_t)
        br_tgt = torch.einsum("pqr,brk->bpqk", sc_t, W_pred)
        loss_bracket = torch.mean((br_pred - br_tgt) ** 2)
        loss_frame = torch.mean((W_pred - W_tgt) ** 2)
        loss_b = loss_frame + 0.5 * loss_bracket
        loss_b.backward()
        opt_b.step()
        last_biv_loss = float(loss_b.item())
        denoiser_curr.update(loss=last_biv_loss, pass_rate=1.0 if last_biv_loss < 0.05 else 0.0)

    # Exact post-training Spin(p, q) rotor equivariance audit on biv_layer
    biv_layer.eval()
    feas_net.eval()
    with torch.no_grad():
        W_probe, _, _ = generator.sample_denoising_batch(denoiser_sig, denoiser_subalgebra, batch_size=4)
        rotor_theta = torch.linspace(
            -0.21, 0.27, alg.S_t.shape[0], dtype=torch.float64, device=dev
        )
        Ad_R = alg.spin_adjoint_matrix(rotor_theta)
        lhs_eq = biv_layer(W_probe @ Ad_R.T)
        rhs_eq = biv_layer(W_probe) @ Ad_R.T
        rotor_eq_err = float(torch.max(torch.abs(lhs_eq - rhs_eq)).item())

        # Held-out OOD signature feasibility audit on unseen p+q=5 signatures
        ood_sigs: tuple[tuple[int, int], ...] = ((5, 0), (4, 1), (3, 2))
        ood_feats: list[np.ndarray] = []
        ood_labels: list[float] = []
        for sig_o in ood_sigs:
            alg_o = generator.get_algebra(sig_o)
            for a_name in _ALL_SUBALGEBRAS:
                sd_o, kp_o, kn_o, kz_o = _ALGEBRA_KILLING_SIGS[a_name]
                ood_feats.append(_real_form_feature_vector(sig_o[0], sig_o[1], sd_o, kp_o, kn_o, kz_o))
                ood_labels.append(1.0 if _canonical_subalgebra_frame(alg_o, a_name) is not None else 0.0)
        x_ood = torch.tensor(np.stack(ood_feats, axis=0), dtype=torch.float64, device=dev)
        y_ood = torch.tensor(ood_labels, dtype=torch.float64, device=dev)
        ood_feas_acc = float(
            ((torch.sigmoid(feas_net(x_ood)) > 0.5).to(torch.float64) == y_ood).float().mean().item()
        )

    manifests: dict[str, CheckpointManifest] = {}
    if checkpoint_store is not None and steps > 0:
        cum_step = generator.curriculum.steps_completed
        manifests["feasibility"] = checkpoint_store.save(
            feas_net,
            model_family="clifford_feasibility",
            producer_module="clifford_gatr",
            step=cum_step,
            metrics={"accuracy": last_feas_acc, "ood_accuracy": ood_feas_acc},
            curriculum=generator.curriculum,
            arch_config={
                "in_dim": feas_net.in_dim,
                "hidden_dim": feas_net.hidden_dim,
                "use_layernorm": True,
            },
        )
        biv_metrics: dict[str, float] = {
            "biv_loss": last_biv_loss,
            "rotor_equivariance_err": rotor_eq_err,
            f"spin{denoiser_sig[0]}{denoiser_sig[1]}_rotor_equivariance_err": rotor_eq_err,
        }
        denoiser_curr.steps_completed = cum_step
        manifests["bivector_denoiser"] = checkpoint_store.save(
            biv_layer,
            model_family=f"clifford_biv_{denoiser_sig[0]}_{denoiser_sig[1]}_{denoiser_subalgebra}",
            producer_module="clifford_gatr",
            step=cum_step,
            metrics=biv_metrics,
            curriculum=denoiser_curr,
            arch_config={"signature": list(denoiser_sig), "subalgebra": denoiser_subalgebra},
        )

    out_stats: dict[str, Any] = {
        "feasibility_net": feas_net,
        "bivector_layer": biv_layer,
        "feasibility_acc": last_feas_acc,
        "ood_feasibility_acc": ood_feas_acc,
        "bivector_loss": last_biv_loss,
        "rotor_equivariance_err": rotor_eq_err,
        f"spin{denoiser_sig[0]}{denoiser_sig[1]}_rotor_equivariance_err": rotor_eq_err,
        "manifests": manifests,
    }
    if denoiser_sig == (2, 1):
        out_stats["spin21_rotor_equivariance_err"] = rotor_eq_err
    return out_stats
