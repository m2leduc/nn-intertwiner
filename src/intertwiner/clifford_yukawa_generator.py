from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_nn

from intertwiner.blackboard_controller import CounterexampleRow
from intertwiner.clifford_bridge_proposer import (
    CliffordBivectorAlgebra,
    SpinEquivariantBivectorLayer,
)
from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
from intertwiner.off_blackboard_store import LocalArtifactStore
from intertwiner.rg_gauge_yukawa import takagi_factorization
from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport
from intertwiner.spin10_yukawa_observables import (
    BatchedSpin10YukawaTexture,
    DifferentiableSpin10MassExtractor,
    FlavorObservables,
    GUTTargetBenchmarks,
    NeutrinoOrdering,
    TextureMode,
    compute_flavor_observables,
)
from intertwiner.training_generators_base import (
    BaseTrainingGenerator,
    CheckpointManifest,
    ContentAddressedCheckpointStore,
    ReplaySample,
)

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
    subalgebra: Literal["su2", "sl2r", "so4", "so31"],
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
        # Requires >= 3 same-sign basis vectors (p >= 3 or q >= 3)
        if p >= 3:
            return _select_pairs([(0, 1), (0, 2), (1, 2)])
        if q >= 3:
            return _select_pairs([(p, p + 1), (p, p + 2), (p + 1, p + 2)])
        return None

    if subalgebra == "sl2r":
        # Requires >= 2 of one sign and >= 1 of opposite sign
        if p >= 2 and q >= 1:
            return _select_pairs([(0, 1), (0, p), (1, p)])
        if q >= 2 and p >= 1:
            return _select_pairs([(0, p), (0, p + 1), (p, p + 1)])
        return None

    if subalgebra == "so4":
        # so(4) ~= su(2) (+) su(2): embeds via p >= 4, q >= 4, or split (p >= 3 and q >= 3)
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
        # so(3, 1) ~= so(1, 3): symmetric under (p, q) <-> (q, p)
        if p >= 3 and q >= 1:
            return _select_pairs([(0, 1), (0, 2), (0, p), (1, 2), (1, p), (2, p)])
        if q >= 3 and p >= 1:
            return _select_pairs([(0, p), (0, p + 1), (0, p + 2), (p, p + 1), (p, p + 2), (p + 1, p + 2)])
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

_ALGEBRA_KILLING_SIGS: dict[Literal["su2", "sl2r", "so4", "so31"], tuple[int, int, int, int]] = {
    # name -> (dim, n_pos, n_neg, n_zero)
    "su2": (3, 0, 3, 0),
    "sl2r": (3, 2, 1, 0),
    "so4": (6, 0, 6, 0),
    "so31": (6, 3, 3, 0),
}

class CliffordRealFormGenerator(BaseTrainingGenerator[CliffordSubalgebraSample]):
    """
    Generates exact Spin(p, q)-conjugated bivector frames and hard-negative
    real-form obstructions for training RealFormFeasibilityNet and
    SpinEquivariantBivectorLayer.
    """

    def __init__(
        self,
        *,
        signatures: Sequence[tuple[int, int]] = ((3, 0), (2, 1), (4, 0), (3, 1), (1, 3), (2, 2)),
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
        self._algebras: dict[tuple[int, int], CliffordBivectorAlgebra] = {
            sig: CliffordBivectorAlgebra(sig[0], sig[1], device=self.device)
            for sig in self.signatures
        }

    def get_algebra(self, sig: tuple[int, int]) -> CliffordBivectorAlgebra:
        if sig not in self._algebras:
            self._algebras[sig] = CliffordBivectorAlgebra(sig[0], sig[1], device=self.device)
        return self._algebras[sig]

    def sample_synthetic(
        self, batch_size: int, *, difficulty: float | None = None
    ) -> list[CliffordSubalgebraSample]:
        diff = self.curriculum.difficulty if difficulty is None else float(difficulty)
        noise_sigma = 0.04 + 0.16 * diff
        alg_names: tuple[Literal["su2", "sl2r", "so4", "so31"], ...] = ("su2", "sl2r", "so4", "so31")
        out: list[CliffordSubalgebraSample] = []

        for _ in range(batch_size):
            sig = self.signatures[int(self.rng.integers(0, len(self.signatures)))]
            name = alg_names[int(self.rng.integers(0, len(alg_names)))]
            alg = self.get_algebra(sig)
            sub_dim, k_pos, k_neg, k_zero = _ALGEBRA_KILLING_SIGS[name]
            feat = _real_form_feature_vector(sig[0], sig[1], sub_dim, k_pos, k_neg, k_zero)

            W0 = _canonical_subalgebra_frame(alg, name)
            if W0 is None:
                out.append(
                    CliffordSubalgebraSample(
                        signature=sig,
                        algebra_name=name,
                        feasible=False,
                        subalgebra_dim=sub_dim,
                        feature_vec=feat,
                        noisy_frame=None,
                        target_frame=None,
                        target_sc=None,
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

            # Exact structure constants of W0 (invariant under Ad_R) in alg.S_t
            S_np = alg.S_t.cpu().numpy()
            br = np.einsum("ai,bj,ijk->abk", W0, W0, S_np)  # (k, k, m)
            # Project onto W0 (orthonormal rows)
            sc = np.einsum("abk,ck->abc", br, W0)
            W_noisy = W_rot + self.rng.normal(scale=noise_sigma, size=W_rot.shape)

            out.append(
                CliffordSubalgebraSample(
                    signature=sig,
                    algebra_name=name,
                    feasible=True,
                    subalgebra_dim=sub_dim,
                    feature_vec=feat,
                    noisy_frame=W_noisy,
                    target_frame=W_rot,
                    target_sc=sc,
                )
            )
        return out

    def sample_denoising_batch(
        self,
        signature: tuple[int, int],
        subalgebra: Literal["su2", "sl2r", "so4", "so31"],
        batch_size: int,
        *,
        noise_sigma: float = 0.10,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate a homogeneous (B, k, m) denoising batch for SpinEquivariantBivectorLayer."""
        alg = self.get_algebra(signature)
        W0 = _canonical_subalgebra_frame(alg, subalgebra)
        if W0 is None:
            raise ValueError(f"{subalgebra} does not embed in Cl{signature}.")
        S_np = alg.S_t.cpu().numpy()
        sc = np.einsum("abk,ck->abc", np.einsum("ai,bj,ijk->abk", W0, W0, S_np), W0)

        W_targets = []
        W_noisys = []
        for _ in range(batch_size):
            theta = torch.tensor(
                self.rng.normal(scale=0.45, size=alg.m), dtype=torch.float64, device=self.device
            )
            Ad_R = alg.spin_adjoint_matrix(theta).cpu().numpy()
            W_rot = W0 @ Ad_R.T
            W_targets.append(W_rot)
            W_noisys.append(W_rot + self.rng.normal(scale=noise_sigma, size=W_rot.shape))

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
        return self.net(x).squeeze(-1)

def train_clifford_bivector_and_feasibility(
    generator: CliffordRealFormGenerator,
    *,
    feas_net: RealFormFeasibilityNet | None = None,
    biv_layer: SpinEquivariantBivectorLayer | None = None,
    denoiser_sig: tuple[int, int] = (2, 1),
    denoiser_subalgebra: Literal["su2", "sl2r", "so4", "so31"] = "sl2r",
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
    feas_net = (feas_net or RealFormFeasibilityNet()).to(dev)
    opt_f = torch.optim.AdamW(feas_net.parameters(), lr=lr)

    alg = generator.get_algebra(denoiser_sig)
    sub_dim = _ALGEBRA_KILLING_SIGS[denoiser_subalgebra][0]
    biv_layer = (biv_layer or SpinEquivariantBivectorLayer(alg, c_in=sub_dim, c_out=sub_dim)).to(dev)
    opt_b = torch.optim.AdamW(biv_layer.parameters(), lr=lr)

    last_feas_acc = 0.0
    last_biv_loss = 0.0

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

        # 2. Spin-equivariant bivector denoising step (bracket closure + frame fidelity)
        W_noisy, W_tgt, sc_t = generator.sample_denoising_batch(
            denoiser_sig, denoiser_subalgebra, batch_size=max(8, batch_size // 2)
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

        generator.curriculum.update(loss=last_biv_loss, pass_rate=last_feas_acc)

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

        # Held-out OOD signature feasibility audit on unseen signatures
        ood_sigs: tuple[tuple[int, int], ...] = ((5, 0), (4, 1), (3, 2))
        alg_names_ood: tuple[Literal["su2", "sl2r", "so4", "so31"], ...] = ("su2", "sl2r", "so4", "so31")
        ood_feats: list[np.ndarray] = []
        ood_labels: list[float] = []
        for sig_o in ood_sigs:
            alg_o = generator.get_algebra(sig_o)
            for a_name in alg_names_ood:
                sd_o, kp_o, kn_o, kz_o = _ALGEBRA_KILLING_SIGS[a_name]
                ood_feats.append(_real_form_feature_vector(sig_o[0], sig_o[1], sd_o, kp_o, kn_o, kz_o))
                ood_labels.append(1.0 if _canonical_subalgebra_frame(alg_o, a_name) is not None else 0.0)
        x_ood = torch.tensor(np.stack(ood_feats, axis=0), dtype=torch.float64, device=dev)
        y_ood = torch.tensor(ood_labels, dtype=torch.float64, device=dev)
        ood_feas_acc = float(
            ((torch.sigmoid(feas_net(x_ood)) > 0.5).to(torch.float64) == y_ood).float().mean().item()
        )

    manifests: dict[str, CheckpointManifest] = {}
    if checkpoint_store is not None:
        manifests["feasibility"] = checkpoint_store.save(
            feas_net,
            model_family="clifford_feasibility",
            producer_module="clifford_gatr",
            step=steps,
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
        manifests["bivector_denoiser"] = checkpoint_store.save(
            biv_layer,
            model_family=f"clifford_biv_{denoiser_sig[0]}_{denoiser_sig[1]}_{denoiser_subalgebra}",
            producer_module="clifford_gatr",
            step=steps,
            metrics=biv_metrics,
            curriculum=generator.curriculum,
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

# =============================================================================
# PART B: Amortized Spin(10) Yukawa Forward-Inverse Generator & Flow Prior
# =============================================================================

CONDITION_DIM = 20
BINARY_CONDITION_INDICES: tuple[int, ...] = (18, 19)

def _parse_ordering_from_label(label: str) -> NeutrinoOrdering:
    """Parse neutrino mass ordering ('NO' or 'IO') from arbitrary delimited config labels."""
    tokens = re.split(r"[^A-Z0-9]+", label.upper())
    if "IO" in tokens or "INVERTED" in tokens:
        return "IO"
    return "NO"

class TextureParameterCodec:
    """
    Lossless bijection between BatchedSpin10YukawaTexture active parameters
    (requires_grad=True) and flat FP64 vectors theta in R^{D_theta}.
    """

    def __init__(
        self,
        extractor: DifferentiableSpin10MassExtractor,
        *,
        mode: TextureMode = "M1_10_126",
        include_type_ii: bool = False,
    ) -> None:
        self.mode = mode
        self.include_type_ii = include_type_ii
        probe = BatchedSpin10YukawaTexture(
            extractor, batch_size=1, mode=mode, include_type_ii=include_type_ii
        )
        self.param_specs: tuple[tuple[str, tuple[int, ...], int], ...] = tuple(
            (name, tuple(p.shape[1:]), int(p[0].numel()))
            for name, p in probe.named_parameters()
            if p.requires_grad
        )
        self.dim = sum(sz for _, _, sz in self.param_specs)
        self.param_names = tuple(name for name, _, _ in self.param_specs)

    def pack(self, model: BatchedSpin10YukawaTexture) -> torch.Tensor:
        """Pack active model parameters into shape (B, D_theta) float64."""
        B = model.batch_size
        p_map = dict(model.named_parameters())
        chunks = [p_map[name].detach().reshape(B, -1) for name, _, _ in self.param_specs]
        return torch.cat(chunks, dim=-1)

    def unpack_into(self, model: BatchedSpin10YukawaTexture, theta: torch.Tensor) -> None:
        """Load flat tensor theta of shape (B, D_theta) directly into `model`."""
        if theta.ndim == 1:
            theta = theta.unsqueeze(0)
        if theta.shape != (model.batch_size, self.dim):
            raise ValueError(f"Expected theta shape {(model.batch_size, self.dim)}, got {tuple(theta.shape)}.")
        p_map = dict(model.named_parameters())
        pos = 0
        with torch.no_grad():
            for name, tail_shape, sz in self.param_specs:
                sl = theta[:, pos : pos + sz].reshape((model.batch_size, *tail_shape))
                p_map[name].data.copy_(sl.to(device=p_map[name].device, dtype=p_map[name].dtype))
                pos += sz

def encode_observables_condition(
    obs: FlavorObservables, *, include_type_ii: bool = False
) -> torch.Tensor:
    """
    Encode batched FlavorObservables into a smooth, scale-balanced 20-D FP64
    condition vector c for ConditionalYukawaFlowPrior (supports both NO & IO).
    """
    eps = 1e-18
    ord_sign = 1.0 if obs.ordering == "NO" else -1.0
    t2_flag = 1.0 if include_type_ii else 0.0
    B_shape = obs.ckm_s12.shape
    dev = obs.ckm_s12.device

    parts = [
        torch.log10(torch.clamp(obs.m_u_gev, min=eps)),                           # 3
        torch.log10(torch.clamp(obs.m_d_gev, min=eps)),                           # 3
        torch.log10(torch.clamp(obs.m_e_gev, min=eps)),                           # 3
        obs.ckm_s12.unsqueeze(-1),                                                # 1
        obs.ckm_s23.unsqueeze(-1),                                                # 1
        obs.ckm_s13.unsqueeze(-1),                                                # 1
        torch.asinh(obs.ckm_J * 1e5).unsqueeze(-1),                               # 1
        torch.log10(torch.clamp(obs.dm21_sq_ev2, min=1e-20)).unsqueeze(-1),       # 1
        torch.log10(torch.clamp(obs.dm3l_sq_abs_ev2, min=1e-20)).unsqueeze(-1),   # 1
        obs.pmns_sin2_12.unsqueeze(-1),                                           # 1
        obs.pmns_sin2_23.unsqueeze(-1),                                           # 1
        obs.pmns_sin2_13.unsqueeze(-1),                                           # 1
        torch.full((*B_shape, 1), ord_sign, dtype=torch.float64, device=dev),     # 1
        torch.full((*B_shape, 1), t2_flag, dtype=torch.float64, device=dev),      # 1
    ]
    return torch.cat(parts, dim=-1)  # (..., 20)

def encode_gut_target_condition(
    target: GUTTargetBenchmarks,
    *,
    include_type_ii: bool = False,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Encode a PDG/NuFIT 6.0 GUTTargetBenchmarks into the exact same 20-D condition vector."""
    dev = device or torch.device("cpu")
    ord_sign = 1.0 if target.ordering == "NO" else -1.0
    vals = [
        *(math.log10(max(m, 1e-18)) for m in target.m_u_gev),
        *(math.log10(max(m, 1e-18)) for m in target.m_d_gev),
        *(math.log10(max(m, 1e-18)) for m in target.m_e_gev),
        target.ckm_s12,
        target.ckm_s23,
        target.ckm_s13,
        math.asinh(target.ckm_J * 1e5),
        math.log10(max(target.dm21_sq_ev2, 1e-20)),
        math.log10(max(abs(target.dm3l_sq_ev2), 1e-20)),
        target.pmns_sin2_12,
        target.pmns_sin2_23,
        target.pmns_sin2_13,
        ord_sign,
        1.0 if include_type_ii else 0.0,
    ]
    return torch.tensor(vals, dtype=torch.float64, device=dev)

def _measure_canonical_vev_constants(
    extractor: DifferentiableSpin10MassExtractor,
) -> dict[str, complex]:
    """Measure exact Brauer-Weyl scalar normalization factors for all 6 neutral M1 VEVs."""
    dev = extractor.basis.device
    I3 = torch.eye(3, dtype=torch.complex128, device=dev).unsqueeze(0)
    with torch.no_grad():
        m_10u = extractor.extract(extractor.contract_multi_gen(Y10=I3, v10=extractor.v10_Hu.unsqueeze(0)))
        m_10d = extractor.extract(extractor.contract_multi_gen(Y10=I3, v10=extractor.v10_Hd.unsqueeze(0)))
        m_su = extractor.extract(extractor.contract_multi_gen(Y126=I3, v126=extractor.v126_Su.unsqueeze(0)))
        m_sd = extractor.extract(extractor.contract_multi_gen(Y126=I3, v126=extractor.v126_Sd.unsqueeze(0)))
        m_dr = extractor.extract(extractor.contract_multi_gen(Y126=I3, v126=extractor.v126_DR.unsqueeze(0)))
        m_dl = extractor.extract(extractor.contract_multi_gen(Y126=I3, v126=extractor.v126_DL.unsqueeze(0)))
    return {
        "k_10u": complex(m_10u.M_u[0, 0, 0].item()),
        "k_10d": complex(m_10d.M_d[0, 0, 0].item()),
        "k_126u": complex(m_su.M_u[0, 0, 0].item()),
        "k_126d": complex(m_sd.M_d[0, 0, 0].item()),
        "k_126R": complex(m_dr.M_R[0, 0, 0].item()),
        "k_126L": complex(m_dl.M_L[0, 0, 0].item()),
    }

def invert_m1_boundary_to_theta(
    boundary: GUTYukawaBoundaryExport,
    extractor: DifferentiableSpin10MassExtractor,
    codec: TextureParameterCodec,
    *,
    vev_consts: dict[str, complex] | None = None,
    max_rel_err: float = 1e-2,
) -> torch.Tensor | None:
    """
    Exact closed-form inversion of a minimal M1_10_126 GUTYukawaBoundaryExport
    into a canonical BatchedSpin10YukawaTexture parameter vector theta (D_theta,):
      1. Separates 10_S and 126bar_S via exact Georgi-Jarlskog projections
         H_u = (3 M_u + M_nuD)/4, S_u = (M_u - M_nuD)/4, etc.
      2. Autonne-Takagi diagonalizes M_R / k_126R to restore diagonal positive Y_126.
      3. Verifies M1 proportionality, phase compatibility (real H_d/H_u and S_u/D_R
         ratios), Type-II compatibility, and post-clamp reconstruction accuracy.
      4. Fixes scaling gauge on the physical EW VEV unit sphere and packs via `codec`.
    Returns None if the boundary is not faithfully representable in M1_10_126.
    """
    if codec.mode != "M1_10_126":
        return None
    if float(np.linalg.norm(boundary.M_R_gev)) < 1e-12:
        return None

    k = vev_consts or _measure_canonical_vev_constants(extractor)
    v_ew = boundary.v_ew_gev

    M_u = v_ew * boundary.Y_u.astype(np.complex128)
    M_d = v_ew * boundary.Y_d.astype(np.complex128)
    M_e = v_ew * boundary.Y_e.astype(np.complex128)
    M_nuD = v_ew * boundary.Y_nu.astype(np.complex128)
    M_R = boundary.M_R_gev.astype(np.complex128)
    M_L = boundary.M_L_gev.astype(np.complex128)

    if not codec.include_type_ii and float(np.linalg.norm(M_L)) > 1e-15:
        return None

    # Reject textures with non-negligible antisymmetric (120_A) part
    for mat in (M_u, M_d, M_e, M_nuD):
        asym = float(np.linalg.norm(mat - mat.T)) / max(1e-15, float(np.linalg.norm(mat)))
        if asym > 1e-3:
            return None

    # Exact Takagi rotation putting M_R / k_126R into positive diagonal form
    C_R = 0.5 * ((M_R / k["k_126R"]) + (M_R / k["k_126R"]).T)
    U_tak, m_diag = takagi_factorization(C_R)
    if float(m_diag[0]) <= 1e-30:
        return None

    def _rot(A: np.ndarray) -> np.ndarray:
        R = U_tak.conj().T @ A @ U_tak.conj()
        return 0.5 * (R + R.T)

    M_u_r, M_d_r, M_e_r, M_nu_r = _rot(M_u), _rot(M_d), _rot(M_e), _rot(M_nuD)
    M_R_r = _rot(M_R)
    M_L_r = _rot(M_L)

    H_u = 0.25 * (3.0 * M_u_r + M_nu_r) / k["k_10u"]
    H_d = 0.25 * (3.0 * M_d_r + M_e_r) / k["k_10d"]
    S_u = 0.25 * (M_u_r - M_nu_r) / k["k_126u"]
    S_d = 0.25 * (M_d_r - M_e_r) / k["k_126d"]

    D_R = np.diag(m_diag.astype(np.complex128))
    norm_DR_sq = float(np.sum(m_diag ** 2))
    norm_Hu_sq = float(np.sum(np.abs(H_u) ** 2))
    if norm_Hu_sq < 1e-30 or norm_DR_sq < 1e-30:
        return None

    # Recover scalar ratios relative to v10_u and v_R and verify M1 proportionality & phase rules
    ratio_10d_over_10u_c = complex(np.vdot(H_u, H_d) / norm_Hu_sq)
    ratio_su_over_R_c = complex(np.vdot(D_R, S_u) / norm_DR_sq)
    ratio_sd_over_R_c = complex(np.vdot(D_R, S_d) / norm_DR_sq)

    ratio_10d_over_10u = float(ratio_10d_over_10u_c.real)
    ratio_su_over_R = float(ratio_su_over_R_c.real)

    # Check both complex-phase mismatch (H_d/H_u and S_u/D_R must be real in M1)
    # and matrix non-proportionality (e.g. off-diagonal Y126 or distinct 10_H couplings)
    norm_Hd = float(np.linalg.norm(H_d))
    if norm_Hd > 1e-12:
        res_Hd = float(np.linalg.norm(H_d - ratio_10d_over_10u * H_u)) / norm_Hd
        if res_Hd > max_rel_err:
            return None
    norm_Su = float(np.linalg.norm(S_u))
    if norm_Su > 1e-12:
        res_Su = float(np.linalg.norm(S_u - ratio_su_over_R * D_R)) / norm_Su
        if res_Su > max_rel_err:
            return None
    norm_Sd = float(np.linalg.norm(S_d))
    if norm_Sd > 1e-12:
        res_Sd = float(np.linalg.norm(S_d - ratio_sd_over_R_c * D_R)) / norm_Sd
        if res_Sd > max_rel_err:
            return None

    # Choose v_R inside the feasible range so both m_diag[0]/v_R >= exp(-16) and
    # m_diag[-1]/v_R <= exp(2) hold AND (s126_u^2 + s126_d_mag^2) <= 0.95 on the unit EW sphere,
    # keeping ew_norm == 1.0 identically without post-clamp drift on v_R or y126_diag.
    y126_min = math.exp(-16.0)
    y126_max = math.exp(2.0)
    v_R_lo = max(1e9, float(m_diag[-1]) / (0.85 * y126_max))
    v_R_hi = min(10.0 ** 16.5, float(m_diag[0]) / (1.15 * y126_min))
    r126_sq = (ratio_su_over_R ** 2 + abs(ratio_sd_over_R_c) ** 2) / (v_ew ** 2)
    v_R_hi_sphere = min(v_R_hi, math.sqrt(0.95 / r126_sq)) if r126_sq > 0.0 else v_R_hi

    if v_R_lo <= v_R_hi_sphere:
        v_R = min(v_R_hi_sphere, max(v_R_lo, float(m_diag[-1]) / 0.2))
        y126_diag = np.clip(m_diag / v_R, y126_min, y126_max)
        s126_u = (ratio_su_over_R * v_R) / v_ew
        s126_d_c = (ratio_sd_over_R_c * v_R) / v_ew
        s126_d_mag = abs(s126_d_c)
        s126_d_ph = float(np.angle(s126_d_c)) if s126_d_mag > 1e-14 else 0.0
        rem_10_sq = max(1e-6, 1.0 - (s126_u ** 2 + s126_d_mag ** 2))
        s10_u = math.sqrt(rem_10_sq / (1.0 + ratio_10d_over_10u ** 2))
        s10_d = s10_u * ratio_10d_over_10u
        Y10_rec = H_u / (v_ew * s10_u)
    else:
        y10_scale = max(float(np.max(np.abs(H_u))) / (0.85 * v_ew), 1e-8)
        v10_u = float(np.max(np.abs(H_u))) / y10_scale
        s10_u = v10_u / v_ew
        s10_d = s10_u * ratio_10d_over_10u
        Y10_rec = H_u / v10_u
        if v_R_lo <= v_R_hi:
            v_R = min(v_R_hi, max(v_R_lo, float(m_diag[-1]) / 0.2))
        else:
            v_R = max(1e9, min(10.0 ** 16.5, math.sqrt(float(m_diag[0]) * float(m_diag[-1])) / math.exp(-7.0)))
        y126_diag = np.clip(m_diag / v_R, y126_min, y126_max)
        s126_u = (ratio_su_over_R * v_R) / v_ew
        s126_d_c = (ratio_sd_over_R_c * v_R) / v_ew
        s126_d_mag = abs(s126_d_c)
        s126_d_ph = float(np.angle(s126_d_c)) if s126_d_mag > 1e-14 else 0.0
        ew_norm = math.sqrt(s10_u ** 2 + s10_d ** 2 + s126_u ** 2 + s126_d_mag ** 2)
        if ew_norm > 1e-15:
            s10_u /= ew_norm
            s10_d /= ew_norm
            s126_u /= ew_norm
            s126_d_mag /= ew_norm
            Y10_rec = Y10_rec * ew_norm
            y126_diag = np.clip(y126_diag * ew_norm, y126_min, y126_max)
            v_R = v_R / ew_norm

    dev = extractor.basis.device
    single = BatchedSpin10YukawaTexture(
        extractor, batch_size=1, mode="M1_10_126", include_type_ii=codec.include_type_ii, v_ew_gev=v_ew
    ).to(dev)
    with torch.no_grad():
        single.log_y126_diag[0] = torch.tensor(np.log(y126_diag), dtype=torch.float64, device=dev)
        y10_6 = [Y10_rec[0, 0], Y10_rec[1, 1], Y10_rec[2, 2], Y10_rec[0, 1], Y10_rec[0, 2], Y10_rec[1, 2]]
        single.y10_re[0] = torch.tensor([z.real for z in y10_6], dtype=torch.float64, device=dev)
        single.y10_im[0] = torch.tensor([z.imag for z in y10_6], dtype=torch.float64, device=dev)
        single.v10_u_scale[0] = s10_u
        single.v10_d_scale[0] = s10_d
        single.v126_u_scale[0] = s126_u
        single.v126_d_scale[0] = s126_d_mag
        single.v126_d_phase[0] = s126_d_ph
        single.log10_vR[0] = math.log10(max(1e-30, v_R))
        if codec.include_type_ii:
            C_L = M_L_r / k["k_126L"]
            norm_CL = float(np.linalg.norm(C_L))
            if norm_CL < 1e-18:
                # Set to BatchedSpin10YukawaTexture's lower clamp floor (-14.0 -> 1e-14 GeV)
                # so vanishing M_L never inherits the -10.5 constructor default (~0.03 eV).
                single.log10_vL[0] = -14.0
                single.vL_phase[0] = 0.0
            else:
                ratio_L_over_R_c = complex(np.vdot(D_R, C_L) / norm_DR_sq)
                res_CL = float(np.linalg.norm(C_L - ratio_L_over_R_c * D_R)) / norm_CL
                if res_CL > max_rel_err:
                    return None
                vL_c = ratio_L_over_R_c * v_R
                if abs(vL_c) <= 1e-15:
                    single.log10_vL[0] = -14.0
                    single.vL_phase[0] = 0.0
                else:
                    single.log10_vL[0] = math.log10(max(1e-14, min(1e-6, abs(vL_c))))
                    single.vL_phase[0] = float(np.angle(vL_c))

        # Post-clamp reconstruction audit: verify fermion matrices, per-eigenvalue M_R,
        # and seesaw M_nu_light_ev so hierarchical clipping never passes silently.
        rec_masses = single()
        rec_mr = rec_masses.M_R[0].cpu().numpy()
        checks: list[tuple[np.ndarray, np.ndarray]] = [
            (M_u_r, rec_masses.M_u[0].cpu().numpy()),
            (M_d_r, rec_masses.M_d[0].cpu().numpy()),
            (M_e_r, rec_masses.M_e[0].cpu().numpy()),
            (M_nu_r, rec_masses.M_nu_D[0].cpu().numpy()),
            (M_R_r, rec_mr),
        ]
        if codec.include_type_ii and float(np.linalg.norm(M_L_r)) > 1e-15:
            checks.append((M_L_r, rec_masses.M_L[0].cpu().numpy()))
        for ref_mat, rec_mat in checks:
            ref_norm = float(np.linalg.norm(ref_mat))
            if ref_norm > 1e-15:
                rel = float(np.linalg.norm(rec_mat - ref_mat)) / ref_norm
                if not math.isfinite(rel) or rel > max_rel_err:
                    return None

        # Per-eigenvalue M_R check (catches light M_R1 clipping hidden by large M_R3)
        s_mr_ref = np.linalg.svd(M_R_r, compute_uv=False)[::-1]
        s_mr_rec = np.linalg.svd(rec_mr, compute_uv=False)[::-1]
        for s_ref_i, s_rec_i in zip(s_mr_ref, s_mr_rec, strict=True):
            if s_ref_i > 1e-30:
                if abs(float(s_rec_i) - float(s_ref_i)) / float(s_ref_i) > max_rel_err:
                    return None

        # Seesaw M_nu_light_ev check
        U_r, s_r, Vh_r = np.linalg.svd(M_R_r)
        s_inv = s_r / (s_r * s_r + 1e-12)
        M_R_inv_ref = (Vh_r.conj().T * s_inv[np.newaxis, :]) @ U_r.conj().T
        M_nu_ref_ev = 1e9 * 0.5 * ((M_L_r - M_nu_r @ M_R_inv_ref @ M_nu_r.T) + (M_L_r - M_nu_r @ M_R_inv_ref @ M_nu_r.T).T)
        ref_nu_norm = float(np.linalg.norm(M_nu_ref_ev))
        if ref_nu_norm > 1e-12:
            rec_nu_ev = rec_masses.M_nu_light_ev[0].cpu().numpy()
            if float(np.linalg.norm(rec_nu_ev - M_nu_ref_ev)) / ref_nu_norm > max_rel_err:
                return None

    return codec.pack(single)[0]

@dataclass(frozen=True)
class YukawaForwardPair:
    theta: np.ndarray        # (D_theta,) active BatchedSpin10YukawaTexture parameters
    condition: np.ndarray    # (20,) encoded flavor + ordering + seesaw condition
    ordering: NeutrinoOrdering
    max_abs_y: float

_HANDLED_VIOLATION_CODES: frozenset[str] = frozenset(
    {
        "NON_PERTURBATIVE_YUKAWA",
        "LEPTOGENESIS_SCALE_TOO_LOW",
        "SUB_GUT_MR_EXCEEDED",
        "LEPTOGENESIS_WRONG_BARYON_SIGN",
        "LEPTOGENESIS_INSUFFICIENT_ETA_B",
        "COSMO_DESI_SUM_MNU_EXCEEDED",
        "COSMO_PLANCK_SUM_MNU_EXCEEDED",
        "COSMO_KAMLAND_ZEN_MBB_EXCLUDED",
        "COSMO_LEGEND_200_MBB_EXCLUDED",
        "HIGH_CHI2_FIT",
        "RG_MZ_CHI2_TOO_HIGH",
        "RG_LANDAU_POLE_HIT",
        "RG_HIGGS_INSTABILITY",
        "RG_ORDERING_SIGN_FLIP",
        "PROTON_DECAY_SUPER_K_EXCLUDED",
        "PROTON_DECAY_HYPER_K_EXCLUDED",
    }
)

class Spin10YukawaForwardGenerator(BaseTrainingGenerator[YukawaForwardPair]):
    """
    Batched forward-inverse Spin(10) Yukawa generator:
      - Samples perturbative, unit-sphere EW VEV textures in complex128.
      - Evaluates exact Cl(10,0) mass extraction & NO/IO flavor observables forward.
      - Ingests verified GUT_YUKAWA_BOUNDARY blobs via exact M1 Takagi/GJ inversion.
      - Translates PostgreSQL counterexample_feedback into contrastive hard negatives.
    """

    def __init__(
        self,
        extractor: DifferentiableSpin10MassExtractor,
        *,
        mode: TextureMode = "M1_10_126",
        include_type_ii: bool = False,
        orderings: Sequence[NeutrinoOrdering] = ("NO", "IO"),
        max_replay_chi2: float | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__(
            model_family=f"yukawa_flow_{mode}_{'t2' if include_type_ii else 't1'}",
            producer_modules=("bridge_opt", "rg_generator"),
            seed=seed,
        )
        self.extractor = extractor
        self.device = extractor.basis.device
        self.mode = mode
        self.include_type_ii = include_type_ii
        self.orderings = tuple(orderings)
        self.max_replay_chi2 = max_replay_chi2
        self.last_skipped_mode_blobs = 0
        self.last_skipped_high_chi2_blobs = 0
        self.codec = TextureParameterCodec(extractor, mode=mode, include_type_ii=include_type_ii)
        self.vev_consts = _measure_canonical_vev_constants(extractor)
        self.rng = np.random.default_rng(seed)
        self._torch_gen = torch.Generator(device=self.device).manual_seed(seed)

    def _sample_random_model(
        self,
        batch_size: int,
        *,
        difficulty: float = 0.0,
        ordering: NeutrinoOrdering = "NO",
        violation_bias: str | None = None,
    ) -> BatchedSpin10YukawaTexture:
        """Sample a physically structured (or deliberately violating) batched texture."""
        dev = self.device
        g = self._torch_gen
        spread = 0.75 - 0.35 * difficulty  # Narrows toward realistic hierarchies as curriculum advances

        model = BatchedSpin10YukawaTexture(
            self.extractor,
            batch_size=batch_size,
            mode=self.mode,
            include_type_ii=self.include_type_ii,
            seed=int(self.rng.integers(1, 100_000)),
        ).to(dev)

        with torch.no_grad():
            # Hierarchical diagonal Y126: for IO, place two near-degenerate seesaw scales
            # so m_3 << m_1 ~ m_2 (dm2_21 << |dm2_32| with dm2_32 < 0) is well represented.
            if ordering == "IO":
                base_l126 = torch.tensor([-4.3, -4.1, -1.7], dtype=torch.float64, device=dev)
                io_spread = torch.tensor(
                    [spread * 0.45, spread * 0.45, spread], dtype=torch.float64, device=dev
                )
                model.log_y126_diag.copy_(
                    base_l126.unsqueeze(0)
                    + io_spread.unsqueeze(0)
                    * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                )
            else:
                base_l126 = torch.tensor([-5.8, -3.6, -1.6], dtype=torch.float64, device=dev)
                model.log_y126_diag.copy_(
                    base_l126.unsqueeze(0)
                    + spread * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                )
            # Hierarchical symmetric Y10 with random signs & phases
            base_y10 = torch.tensor(
                [1.5e-4, 5e-3, 0.42, 1.2e-3, 2.5e-3, 2.2e-2], dtype=torch.float64, device=dev
            )
            signs = torch.where(
                torch.rand((batch_size, 6), device=dev, generator=g) < 0.5, -1.0, 1.0
            ).to(torch.float64)
            mag = base_y10.unsqueeze(0) * torch.exp(
                spread * torch.randn((batch_size, 6), dtype=torch.float64, device=dev, generator=g)
            )
            model.y10_re.copy_(signs * mag)
            if model.y10_im.requires_grad:
                model.y10_im.copy_(
                    0.4 * mag * torch.randn((batch_size, 6), dtype=torch.float64, device=dev, generator=g)
                )
            if model.y126_off_re.requires_grad:
                off_scale = torch.exp(
                    0.5 * (model.log_y126_diag[:, [0, 0, 1]] + model.log_y126_diag[:, [1, 2, 2]])
                )
                model.y126_off_re.copy_(
                    0.25 * off_scale * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                )
                model.y126_off_im.copy_(
                    0.25 * off_scale * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                )
            if model.y120_re.requires_grad or model.y120_im.requires_grad:
                base_y120 = torch.tensor([1.0e-3, 3.0e-3, 2.0e-2], dtype=torch.float64, device=dev)
                m120 = base_y120.unsqueeze(0) * torch.exp(
                    spread * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                )
                if model.y120_re.requires_grad:
                    model.y120_re.copy_(
                        m120 * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                    )
                if model.y120_im.requires_grad:
                    model.y120_im.copy_(
                        m120 * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                    )

            # Unit-sphere normalized EW VEV scales (including active 120_A VEVs)
            raw_ew_parts: list[torch.Tensor] = [
                torch.stack(
                    [
                        0.85 + 0.25 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g),
                        0.06 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g),
                        0.25 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g),
                        0.05 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g),
                    ],
                    dim=-1,
                )
            ]
            if model.v120_re.requires_grad:
                raw_ew_parts.append(
                    0.08 * torch.randn((batch_size, 4), dtype=torch.float64, device=dev, generator=g)
                )
            if model.v120_im.requires_grad:
                raw_ew_parts.append(
                    0.08 * torch.randn((batch_size, 4), dtype=torch.float64, device=dev, generator=g)
                )
            raw_ew = torch.cat(raw_ew_parts, dim=-1)
            ew_u = raw_ew / torch.clamp(torch.linalg.norm(raw_ew, dim=-1, keepdim=True), min=1e-6)
            model.v10_u_scale.copy_(ew_u[:, 0])
            model.v10_d_scale.copy_(ew_u[:, 1])
            model.v126_u_scale.copy_(ew_u[:, 2])
            model.v126_d_scale.copy_(torch.abs(ew_u[:, 3]))
            col_off = 4
            if model.v120_re.requires_grad:
                model.v120_re.copy_(ew_u[:, col_off : col_off + 4])
                col_off += 4
            if model.v120_im.requires_grad:
                model.v120_im.copy_(ew_u[:, col_off : col_off + 4])
            if model.v126_d_phase.requires_grad:
                model.v126_d_phase.copy_(
                    (2.0 * math.pi) * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    - math.pi
                )

            model.log10_vR.copy_(
                13.2 + 1.0 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g)
            )
            if self.include_type_ii:
                model.log10_vL.copy_(
                    -10.5 + 0.8 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g)
                )
                if model.vL_phase.requires_grad:
                    model.vL_phase.copy_(
                        (2.0 * math.pi) * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                        - math.pi
                    )

            # Targeted hard-negative perturbation matching a PostgreSQL counterexample violation
            if violation_bias is not None:
                if violation_bias == "NON_PERTURBATIVE_YUKAWA":
                    model.y10_re[:, 2] = (
                        4.2 + torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g) * 2.0
                    )
                elif violation_bias in {"LEPTOGENESIS_SCALE_TOO_LOW", "LEPTOGENESIS_INSUFFICIENT_ETA_B"}:
                    model.log10_vR.copy_(
                        9.5 + 0.6 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                    model.log_y126_diag[:, 0] = -7.5
                elif violation_bias == "SUB_GUT_MR_EXCEEDED":
                    model.log10_vR.copy_(
                        15.6 + 0.8 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                    model.log_y126_diag[:, 2] = (
                        0.5 + 0.8 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                elif violation_bias == "LEPTOGENESIS_WRONG_BARYON_SIGN":
                    # Explicitly enforce eta_B < 0 via exact CP-phase conjugation whenever
                    # a sampled texture lands on the positive baryon-asymmetry branch.
                    from intertwiner.spin10_leptogenesis_cosmo import evaluate_flavored_leptogenesis

                    masses_chk = model()
                    v_ew_chk = model.v_ew_gev
                    for b_i in range(batch_size):
                        b_chk = GUTYukawaBoundaryExport(
                            bridge_hash="neg_sign_chk",
                            config_label="neg_sign_chk",
                            v_ew_gev=v_ew_chk,
                            Y_u=masses_chk.M_u[b_i].cpu().numpy() / v_ew_chk,
                            Y_d=masses_chk.M_d[b_i].cpu().numpy() / v_ew_chk,
                            Y_e=masses_chk.M_e[b_i].cpu().numpy() / v_ew_chk,
                            Y_nu=masses_chk.M_nu_D[b_i].cpu().numpy() / v_ew_chk,
                            M_R_gev=masses_chk.M_R[b_i].cpu().numpy(),
                            M_L_gev=masses_chk.M_L[b_i].cpu().numpy(),
                            M_nu_light_ev=masses_chk.M_nu_light_ev[b_i].cpu().numpy(),
                        )
                        rep_chk = evaluate_flavored_leptogenesis(
                            b_chk, solver_mode="analytic_bdp", include_n2_contribution=False
                        )
                        if abs(rep_chk.eta_B_n1) < 1e-30:
                            # Break accidental CP conservation before checking/flipping baryon sign
                            for p_cp in (model.y10_im, model.y120_im):
                                if p_cp.requires_grad:
                                    p_cp.data[b_i].add_(0.05)
                            rep_chk = evaluate_flavored_leptogenesis(b_chk, solver_mode="analytic_bdp", include_n2_contribution=False)
                        if rep_chk.eta_B_n1 >= 0.0:
                            for p_cp in (
                                model.y10_im,
                                model.y126_off_im,
                                model.y120_im,
                                model.v126_d_phase,
                                model.vL_phase,
                                model.v120_im,
                            ):
                                if p_cp.requires_grad:
                                    p_cp.data[b_i].neg_()
                elif violation_bias in {"COSMO_DESI_SUM_MNU_EXCEEDED", "COSMO_PLANCK_SUM_MNU_EXCEEDED"}:
                    # Lower v_R pushes light neutrino masses above 0.064 eV
                    model.log10_vR.copy_(
                        10.8 + 0.4 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                elif violation_bias in {"COSMO_KAMLAND_ZEN_MBB_EXCLUDED", "COSMO_LEGEND_200_MBB_EXCLUDED"}:
                    # Quasi-degenerate heavy light-neutrino spectrum pushing m_bb above KamLAND-Zen bound
                    model.log10_vR.copy_(
                        10.2 + 0.5 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                    qd_l126 = torch.tensor([-4.2, -4.1, -3.9], dtype=torch.float64, device=dev)
                    model.log_y126_diag.copy_(
                        qd_l126.unsqueeze(0)
                        + 0.15 * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                    )
                    if self.include_type_ii:
                        model.log10_vL.copy_(
                            -9.2 + 0.3 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                        )
                elif violation_bias in {"HIGH_CHI2_FIT", "RG_MZ_CHI2_TOO_HIGH", "PROTON_DECAY_SUPER_K_EXCLUDED", "PROTON_DECAY_HYPER_K_EXCLUDED"}:
                    # Flattened / inverted fermion mass hierarchy guaranteeing poor flavor chi2
                    flat_y10 = 0.12 + 0.18 * torch.rand(
                        (batch_size, 6), dtype=torch.float64, device=dev, generator=g
                    )
                    model.y10_re.copy_(flat_y10)
                    model.log_y126_diag.copy_(
                        -2.4 + 0.25 * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                    )
                    model.v10_u_scale.copy_(torch.full((batch_size,), 0.65, dtype=torch.float64, device=dev))
                    model.v10_d_scale.copy_(torch.full((batch_size,), 0.65, dtype=torch.float64, device=dev))
                elif violation_bias in {"RG_LANDAU_POLE_HIT", "RG_HIGGS_INSTABILITY"}:
                    # Large O(3) Yukawas triggering a 1-loop/2-loop RG Landau pole below M_GUT
                    model.y10_re[:, 2] = (
                        2.8 + 0.9 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                    model.log_y126_diag[:, 2] = (
                        1.0 + 0.45 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                elif violation_bias == "RG_ORDERING_SIGN_FLIP":
                    # Deliberately inverted seesaw hierarchy relative to requested ordering
                    wrong_l126 = (
                        torch.tensor([-4.3, -4.1, -1.7], dtype=torch.float64, device=dev)
                        if ordering == "NO"
                        else torch.tensor([-5.8, -3.6, -1.6], dtype=torch.float64, device=dev)
                    )
                    model.log_y126_diag.copy_(
                        wrong_l126.unsqueeze(0)
                        + 0.2 * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                    )
                else:
                    raise ValueError(f"Unsupported violation_bias: {violation_bias!r}")

        return model

    def sample_synthetic(
        self, batch_size: int, *, difficulty: float | None = None
    ) -> list[YukawaForwardPair]:
        """
        Sample a synthetic batch balanced across `self.orderings` (e.g. 50/50 NO & IO)
        so flow normalizers and training batches always observe all active orderings.
        """
        if batch_size <= 0 or not self.orderings:
            return []
        diff = self.curriculum.difficulty if difficulty is None else float(difficulty)
        max_y_cap = math.sqrt(4.0 * math.pi)

        n_ord = len(self.orderings)
        base_q, rem = divmod(batch_size, n_ord)
        ord_perm = self.rng.permutation(n_ord)
        quotas: list[tuple[NeutrinoOrdering, int]] = [
            (self.orderings[int(idx_o)], base_q + (1 if rank < rem else 0))
            for rank, idx_o in enumerate(ord_perm)
        ]

        collected: list[YukawaForwardPair] = []
        for ordering, target_count in quotas:
            if target_count <= 0:
                continue
            ord_collected: list[YukawaForwardPair] = []
            attempts = 0
            while len(ord_collected) < target_count and attempts < 4:
                attempts += 1
                need = max(8, (target_count - len(ord_collected)) * 2)
                model = self._sample_random_model(need, difficulty=diff, ordering=ordering)
                with torch.no_grad():
                    masses, d = model.forward_with_yukawas()
                    y10 = d["Y10"]
                    y126 = d["Y126"]
                    if y10 is None or y126 is None:
                        continue
                    obs = compute_flavor_observables(masses, ordering=ordering)
                    cond = encode_observables_condition(obs, include_type_ii=self.include_type_ii)
                    theta = self.codec.pack(model)

                    max_y = torch.maximum(
                        torch.amax(torch.abs(y10), dim=(-2, -1)),
                        torch.amax(torch.abs(y126), dim=(-2, -1)),
                    )
                    y120 = d["Y120"]
                    if y120 is not None:
                        max_y = torch.maximum(max_y, torch.amax(torch.abs(y120), dim=(-2, -1)))
                    valid = (
                        torch.isfinite(cond).all(dim=-1)
                        & torch.isfinite(theta).all(dim=-1)
                        & (max_y <= max_y_cap)
                        & (obs.dm21_sq_ev2 > 1e-12)
                        & (obs.dm3l_sq_abs_ev2 > 1e-10)
                    )
                    valid_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1).cpu().tolist()
                    theta_np = theta.cpu().numpy()
                    cond_np = cond.cpu().numpy()
                    max_y_np = max_y.cpu().numpy()

                for idx in valid_idx:
                    ord_collected.append(
                        YukawaForwardPair(
                            theta=theta_np[idx],
                            condition=cond_np[idx],
                            ordering=ordering,
                            max_abs_y=float(max_y_np[idx]),
                        )
                    )
                    if len(ord_collected) >= target_count:
                        break
            collected.extend(ord_collected)

        if len(collected) > 1:
            perm = self.rng.permutation(len(collected))
            collected = [collected[int(i)] for i in perm]
        return collected

    def ingest_verified_blobs(
        self,
        blob_store: LocalArtifactStore,
        *,
        limit: int = 64,
        max_replay_chi2: float | None = None,
    ) -> int:
        """Recover canonical (theta, condition) pairs from stored GUT_YUKAWA_BOUNDARY blobs."""
        from intertwiner.spin10_yukawa_observables import compute_gut_chi2_loss

        chi2_cap = self.max_replay_chi2 if max_replay_chi2 is None else max_replay_chi2
        ingested = 0
        skipped_mode = 0
        skipped_chi2 = 0
        for h in blob_store.list_blob_hashes():
            if ingested >= limit:
                break
            rec = blob_store.get_record(h)
            if rec.blob_kind != "GUT_YUKAWA_BOUNDARY":
                continue
            b = blob_store.load_gut_boundary(h, verify_hash=True)
            theta_t = invert_m1_boundary_to_theta(
                b, self.extractor, self.codec, vev_consts=self.vev_consts
            )
            if theta_t is None:
                skipped_mode += 1
                continue

            ordering = _parse_ordering_from_label(b.config_label)
            single = BatchedSpin10YukawaTexture(
                self.extractor,
                batch_size=1,
                mode=self.mode,
                include_type_ii=self.include_type_ii,
                v_ew_gev=b.v_ew_gev,
            ).to(self.device)
            self.codec.unpack_into(single, theta_t.unsqueeze(0))
            with torch.no_grad():
                masses_b, d = single.forward_with_yukawas()
                obs = compute_flavor_observables(masses_b, ordering=ordering)
                cond_t = encode_observables_condition(obs, include_type_ii=self.include_type_ii)[0]
                y10 = d["Y10"]
                y126 = d["Y126"]
                if y10 is None or y126 is None:
                    skipped_mode += 1
                    continue
                max_y_t = torch.maximum(torch.max(torch.abs(y10)), torch.max(torch.abs(y126)))
                y120 = d["Y120"]
                if y120 is not None:
                    max_y_t = torch.maximum(max_y_t, torch.max(torch.abs(y120)))
                max_y = float(max_y_t.item())
                if chi2_cap is not None:
                    tgt = GUTTargetBenchmarks.nufit60(ordering)
                    chi2_v, _ = compute_gut_chi2_loss(obs, tgt, yukawas=d, reg_weight=0.0)
                    chi2_scalar = float(chi2_v[0].item())
                    sum_mnu_ev = float(torch.sum(obs.m_nu_ev[0]).item())
                    floor_ev = 0.097 if ordering == "IO" else 0.057
                    if (not math.isfinite(chi2_scalar)) or chi2_scalar > chi2_cap or sum_mnu_ev < floor_ev:
                        skipped_chi2 += 1
                        continue

            if torch.isfinite(cond_t).all():
                self.replay.add_positive(
                    sample_id=f"blob:{h}",
                    payload={
                        "theta": theta_t.cpu().numpy().tolist(),
                        "condition": cond_t.cpu().numpy().tolist(),
                        "ordering": ordering,
                        "max_abs_y": max_y,
                    },
                    priority=2.0,
                )
                ingested += 1
        self.last_skipped_mode_blobs = skipped_mode
        self.last_skipped_high_chi2_blobs = skipped_chi2
        return ingested

    def format_counterexample(self, row: CounterexampleRow) -> dict[str, Any] | None:
        """
        Convert a Yukawa/RG/Leptogenesis/Cosmo CounterexampleRow into a hard-negative
        (theta, condition) pair for contrastive margin regularization of the flow prior.
        """
        if row.violation_code not in _HANDLED_VIOLATION_CODES:
            return None

        # Use explicit theta if provided in witness, else synthesize localized violating texture
        if "theta" in row.witness and "condition" in row.witness:
            try:
                th_arr = np.asarray(row.witness["theta"], dtype=np.float64)
                c_arr = np.asarray(row.witness["condition"], dtype=np.float64)
            except (TypeError, ValueError):
                return None
            if (
                th_arr.ndim != 1
                or th_arr.shape[0] != self.codec.dim
                or c_arr.ndim != 1
                or c_arr.shape[0] != CONDITION_DIM
                or not np.all(np.isfinite(th_arr))
                or not np.all(np.isfinite(c_arr))
            ):
                return None
            return {
                "theta": th_arr.tolist(),
                "condition": c_arr.tolist(),
                "violation_code": row.violation_code,
            }

        witness_ord = row.witness.get("ordering")
        if isinstance(witness_ord, str) and witness_ord.upper() in {"NO", "IO"}:
            ordering: NeutrinoOrdering = "IO" if witness_ord.upper() == "IO" else "NO"
        elif row.violation_code in {"COSMO_DESI_SUM_MNU_EXCEEDED", "COSMO_KAMLAND_ZEN_MBB_EXCLUDED"}:
            ordering = "IO"
        else:
            ordering = "NO"
        bad_model = self._sample_random_model(
            1, difficulty=0.5, ordering=ordering, violation_bias=row.violation_code
        )
        with torch.no_grad():
            # Condition hard-negative texture on the physical target condition (where warm-start
            # queries p(theta | c_target)) so contrastive margin directly suppresses bad draws.
            cond = encode_gut_target_condition(
                GUTTargetBenchmarks.nufit60(ordering),
                include_type_ii=self.include_type_ii,
                device=self.device,
            )
            theta = self.codec.pack(bad_model)[0]
        if not (torch.isfinite(cond).all() and torch.isfinite(theta).all()):
            return None
        return {
            "theta": theta.cpu().numpy().tolist(),
            "condition": cond.cpu().numpy().tolist(),
            "violation_code": row.violation_code,
        }

    def decode_positive_replay(self, sample: ReplaySample) -> YukawaForwardPair:
        p = sample.payload
        return YukawaForwardPair(
            theta=np.asarray(p["theta"], dtype=np.float64),
            condition=np.asarray(p["condition"], dtype=np.float64),
            ordering=p["ordering"],
            max_abs_y=float(p.get("max_abs_y", 1.0)),
        )

# =============================================================================
# PART C: Exact-Invertible Conditional RealNVP Flow Prior & Warm-Start Hook
# =============================================================================

class _AffineCouplingBlock(nn.Module):
    mask: torch.Tensor

    def __init__(
        self, dim: int, cond_dim: int, hidden_dim: int, mask: torch.Tensor, scale_cap: float = 1.5
    ) -> None:
        super().__init__()
        self.register_buffer("mask", mask.to(torch.float64))
        self.scale_cap = scale_cap
        out_linear = nn.Linear(hidden_dim, 2 * dim, dtype=torch.float64)
        # Identity initialization prevents large initial log-det explosions
        nn.init.zeros_(out_linear.weight)
        nn.init.zeros_(out_linear.bias)
        self.net = nn.Sequential(
            nn.Linear(dim + cond_dim, hidden_dim, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, dtype=torch.float64),
            nn.SiLU(),
            out_linear,
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_m = x * self.mask
        st = self.net(torch.cat([x_m, cond], dim=-1))
        s_raw, t_raw = torch.chunk(st, 2, dim=-1)
        inv_m = 1.0 - self.mask
        s = self.scale_cap * torch.tanh(s_raw) * inv_m
        t = t_raw * inv_m
        z = x_m + inv_m * (x * torch.exp(s) + t)
        log_det = torch.sum(s, dim=-1)
        return z, log_det

    def inverse(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        z_m = z * self.mask
        st = self.net(torch.cat([z_m, cond], dim=-1))
        s_raw, t_raw = torch.chunk(st, 2, dim=-1)
        inv_m = 1.0 - self.mask
        s = self.scale_cap * torch.tanh(s_raw) * inv_m
        t = t_raw * inv_m
        return z_m + inv_m * ((z - t) * torch.exp(-s))

class ConditionalYukawaFlowPrior(nn.Module):
    """
    Exact-invertible FP64 conditional RealNVP normalizing flow p_phi(theta | c)
    generating Spin(10) Yukawa warm-start vectors conditioned on 20-D flavor
    observables and NO/IO ordering.
    """

    theta_mean: torch.Tensor
    theta_std: torch.Tensor
    cond_mean: torch.Tensor
    cond_std: torch.Tensor

    def __init__(
        self,
        theta_dim: int,
        cond_dim: int = CONDITION_DIM,
        hidden_dim: int = 96,
        n_layers: int = 6,
    ) -> None:
        super().__init__()
        self.theta_dim = theta_dim
        self.cond_dim = cond_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        self.register_buffer("theta_mean", torch.zeros(theta_dim, dtype=torch.float64))
        self.register_buffer("theta_std", torch.ones(theta_dim, dtype=torch.float64))
        self.register_buffer("cond_mean", torch.zeros(cond_dim, dtype=torch.float64))
        self.register_buffer("cond_std", torch.ones(cond_dim, dtype=torch.float64))

        blocks: list[_AffineCouplingBlock] = []
        for idx in range(n_layers):
            mask = torch.tensor([(i + idx) % 2 for i in range(theta_dim)], dtype=torch.float64)
            blocks.append(_AffineCouplingBlock(theta_dim, cond_dim, hidden_dim, mask))
        self.blocks = nn.ModuleList(blocks)

    @torch.no_grad()
    def fit_normalizers(
        self,
        theta: torch.Tensor,
        cond: torch.Tensor,
        *,
        binary_cond_indices: Sequence[int] = BINARY_CONDITION_INDICES,
    ) -> None:
        t_mean = theta.mean(dim=0)
        t_std = theta.std(dim=0, correction=0)
        # Never z-score constant columns with a tiny floor (avoids OOD blowup)
        t_std = torch.where(t_std < 1e-6, torch.ones_like(t_std), t_std)
        self.theta_mean.copy_(t_mean)
        self.theta_std.copy_(t_std)

        c_mean = cond.mean(dim=0)
        c_std = cond.std(dim=0, correction=0)
        c_std = torch.where(c_std < 1e-6, torch.ones_like(c_std), c_std)
        # Keep discrete/binary indicator columns (NO/IO ordering, Type-II flag) un-normalized
        for idx in binary_cond_indices:
            if 0 <= idx < self.cond_dim:
                c_mean[idx] = 0.0
                c_std[idx] = 1.0
        self.cond_mean.copy_(c_mean)
        self.cond_std.copy_(c_std)

    def forward_to_latent(self, theta: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (theta - self.theta_mean) / self.theta_std
        c = (cond - self.cond_mean) / self.cond_std
        log_det = torch.zeros(x.shape[0], dtype=torch.float64, device=x.device)
        z = x
        for blk in self.blocks:
            z, ld = blk(z, c)
            log_det = log_det + ld
        # Account for linear standardization Jacobian
        log_det = log_det - torch.sum(torch.log(self.theta_std))
        return z, log_det

    def log_prob(self, theta: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        z, log_det = self.forward_to_latent(theta, cond)
        log_base = -0.5 * torch.sum(z * z + math.log(2.0 * math.pi), dim=-1)
        return log_base + log_det

    @torch.no_grad()
    def inverse_from_latent(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        c = (cond - self.cond_mean) / self.cond_std
        x = z
        for blk in reversed(list(self.blocks)):
            assert isinstance(blk, _AffineCouplingBlock)
            x = blk.inverse(x, c)
        return x * self.theta_std + self.theta_mean

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        n_samples: int,
        *,
        temperature: float = 0.85,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw `n_samples` warm-start texture vectors conditioned on `cond` (C,) or (n, C)."""
        dev = self.theta_mean.device
        c = cond.to(device=dev, dtype=torch.float64)
        if c.ndim == 1:
            c = c.unsqueeze(0).expand(n_samples, -1)
        z = temperature * torch.randn(
            (n_samples, self.theta_dim), dtype=torch.float64, device=dev, generator=generator
        )
        return self.inverse_from_latent(z, c)

def train_yukawa_flow_prior(
    generator: Spin10YukawaForwardGenerator,
    *,
    flow: ConditionalYukawaFlowPrior | None = None,
    steps: int = 120,
    batch_size: int = 64,
    lr: float = 3e-3,
    neg_margin_weight: float = 0.25,
    neg_logp_margin: float | None = None,
    replay_jitter_std: float = 5e-3,
    hidden_dim: int = 96,
    n_layers: int = 6,
    validate_warm_starts: bool = True,
    n_val_samples: int = 64,
    checkpoint_store: ContentAddressedCheckpointStore | None = None,
) -> tuple[ConditionalYukawaFlowPrior, dict[str, Any]]:
    """
    Train ConditionalYukawaFlowPrior via:
      L = -E_{(theta,c) ~ pos}[log p(theta | c)]
          + neg_margin_weight * E_{(theta_bad, c_bad) ~ counterexamples}[
                ReLU(log p(theta_bad | c_bad) - margin)
            ]
    where `margin` defaults to `-1.0 * theta_dim` (dimension-normalized per-DOF margin).
    Applies Gaussian dequantization jitter (`replay_jitter_std`) to replayed positive blobs
    to prevent RealNVP collapse onto repeated discrete blob modes.
    """
    dev = generator.device
    if flow is None:
        flow = ConditionalYukawaFlowPrior(
            theta_dim=generator.codec.dim,
            cond_dim=CONDITION_DIM,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
        ).to(dev)

        # Fit standardization buffers on a balanced NO/IO warm-up draw
        init_pairs = generator.sample_synthetic(max(128, batch_size * 2), difficulty=0.25)
        t_init = torch.tensor(np.stack([p.theta for p in init_pairs], axis=0), dtype=torch.float64, device=dev)
        c_init = torch.tensor(
            np.stack([p.condition for p in init_pairs], axis=0), dtype=torch.float64, device=dev
        )
        flow.fit_normalizers(t_init, c_init)
    else:
        flow = flow.to(dev)

    effective_neg_margin = (
        -1.0 * float(flow.theta_dim) if neg_logp_margin is None else float(neg_logp_margin)
    )
    opt = torch.optim.AdamW(flow.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.05)
    t_gen = torch.Generator(device=dev).manual_seed(generator.seed + 505)
    nll_history: list[float] = []
    last_neg_pen = 0.0

    flow.train()
    for _step in range(1, steps + 1):
        mb = generator.mix_batch(batch_size, negative_replay_ratio=0.25, positive_replay_ratio=0.15)
        n_syn = len(mb.synthetic)
        pos_all = mb.synthetic + mb.verified_positives
        t_pos = torch.tensor(np.stack([p.theta for p in pos_all], axis=0), dtype=torch.float64, device=dev)
        c_pos = torch.tensor(
            np.stack([p.condition for p in pos_all], axis=0), dtype=torch.float64, device=dev
        )

        # Gaussian dequantization jitter on replayed positive blobs prevents RealNVP delta collapse
        if replay_jitter_std > 0.0 and len(mb.verified_positives) > 0:
            jitter = (
                replay_jitter_std
                * flow.theta_std.unsqueeze(0)
                * torch.randn(
                    (len(mb.verified_positives), flow.theta_dim),
                    dtype=torch.float64,
                    device=dev,
                    generator=t_gen,
                )
            )
            t_pos = t_pos.clone()
            t_pos[n_syn:] = t_pos[n_syn:] + jitter

        opt.zero_grad(set_to_none=True)
        logp_pos = flow.log_prob(t_pos, c_pos)
        loss_nll = -torch.mean(logp_pos)

        loss_neg = torch.tensor(0.0, dtype=torch.float64, device=dev)
        if mb.counterexamples:
            t_neg = torch.tensor(
                np.stack(
                    [np.asarray(n.payload["theta"], dtype=np.float64) for n in mb.counterexamples], axis=0
                ),
                dtype=torch.float64,
                device=dev,
            )
            c_neg = torch.tensor(
                np.stack(
                    [np.asarray(n.payload["condition"], dtype=np.float64) for n in mb.counterexamples], axis=0
                ),
                dtype=torch.float64,
                device=dev,
            )
            logp_neg = flow.log_prob(t_neg, c_neg)
            loss_neg = torch.mean(F_nn.relu(logp_neg - effective_neg_margin))

        loss = loss_nll + neg_margin_weight * loss_neg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(flow.parameters(), max_norm=5.0)
        opt.step()
        sched.step()

        nll_val = float(loss_nll.item())
        last_neg_pen = float(loss_neg.item())
        nll_history.append(nll_val)
        generator.curriculum.update(loss=nll_val, pass_rate=1.0 if last_neg_pen < 1.0 else 0.5)

    initial_nll = float(np.mean(nll_history[: min(5, len(nll_history))])) if nll_history else 0.0
    final_nll = float(np.mean(nll_history[-min(10, len(nll_history)) :])) if nll_history else 0.0

    # Post-training warm-start validation across NO & IO targets vs random initialization
    flow.eval()
    warm_val: dict[str, dict[str, float]] = {}
    if validate_warm_starts and n_val_samples >= 4:
        from intertwiner.spin10_yukawa_observables import compute_gut_chi2_loss

        pert_limit = math.sqrt(4.0 * math.pi)
        val_orderings: tuple[NeutrinoOrdering, ...] = generator.orderings or ("NO", "IO")
        with torch.no_grad():
            for ord_name in val_orderings:
                tgt = GUTTargetBenchmarks.nufit60(ord_name)
                m_flow = warm_start_batched_texture(
                    flow,
                    generator.extractor,
                    tgt,
                    batch_size=n_val_samples,
                    mode=generator.mode,
                    include_type_ii=generator.include_type_ii,
                    flow_fraction=1.0,
                    temperature=0.85,
                    seed=generator.seed + (17 if ord_name == "NO" else 31),
                )
                masses_f, d_f = m_flow.forward_with_yukawas()
                y10_f = d_f["Y10"]
                y126_f = d_f["Y126"]
                assert y10_f is not None and y126_f is not None
                obs_f = compute_flavor_observables(masses_f, ordering=ord_name)
                chi2_f, _ = compute_gut_chi2_loss(obs_f, tgt, yukawas=d_f, reg_weight=0.0)
                finite_f = chi2_f[torch.isfinite(chi2_f)]
                max_y_f = torch.maximum(
                    torch.amax(torch.abs(y10_f), dim=(-2, -1)),
                    torch.amax(torch.abs(y126_f), dim=(-2, -1)),
                )
                y120_f = d_f["Y120"]
                if y120_f is not None:
                    max_y_f = torch.maximum(max_y_f, torch.amax(torch.abs(y120_f), dim=(-2, -1)))
                theta_f = generator.codec.pack(m_flow)
                pdist = torch.pdist(theta_f)
                # Random baseline with identical batch size
                m_rand = BatchedSpin10YukawaTexture(
                    generator.extractor,
                    batch_size=n_val_samples,
                    mode=generator.mode,
                    include_type_ii=generator.include_type_ii,
                    v_ew_gev=tgt.v_ew_gev,
                    seed=generator.seed + (71 if ord_name == "NO" else 89),
                ).to(dev)
                masses_r, d_r = m_rand.forward_with_yukawas()
                obs_r = compute_flavor_observables(masses_r, ordering=ord_name)
                chi2_r, _ = compute_gut_chi2_loss(obs_r, tgt, yukawas=d_r, reg_weight=0.0)
                finite_r = chi2_r[torch.isfinite(chi2_r)]

                # Fair equal-budget 50/50 hybrid draw (B/2 flow + B/2 random = B total candidates)
                n_half = n_val_samples // 2
                hybrid_chi2 = torch.cat([chi2_f[:n_half], chi2_r[: n_val_samples - n_half]], dim=0)
                finite_h = hybrid_chi2[torch.isfinite(hybrid_chi2)]

                warm_val[ord_name] = {
                    "median_chi2_gut": float(torch.median(finite_f).item()) if finite_f.numel() else float("inf"),
                    "best_chi2_gut": float(torch.min(finite_f).item()) if finite_f.numel() else float("inf"),
                    "hybrid_median_chi2_gut": (
                        float(torch.median(finite_h).item()) if finite_h.numel() else float("inf")
                    ),
                    "hybrid_best_chi2_gut": (
                        float(torch.min(finite_h).item()) if finite_h.numel() else float("inf")
                    ),
                    "random_median_chi2_gut": (
                        float(torch.median(finite_r).item()) if finite_r.numel() else float("inf")
                    ),
                    "random_best_chi2_gut": (
                        float(torch.min(finite_r).item()) if finite_r.numel() else float("inf")
                    ),
                    "perturbative_frac": float((max_y_f < pert_limit).to(torch.float64).mean().item()),
                    "sample_pairwise_l2_std": float(pdist.std().item()) if pdist.numel() > 1 else 0.0,
                }

    skipped_mode_blobs = int(getattr(generator, "last_skipped_mode_blobs", 0))
    skipped_high_chi2_blobs = int(getattr(generator, "last_skipped_high_chi2_blobs", 0))
    manifest: CheckpointManifest | None = None
    if checkpoint_store is not None:
        save_metrics: dict[str, float] = {
            "initial_nll": initial_nll,
            "final_nll": final_nll,
            "neg_margin_loss": last_neg_pen,
            "skipped_mode_blobs": float(skipped_mode_blobs),
            "skipped_high_chi2_blobs": float(skipped_high_chi2_blobs),
        }
        for ord_key, vm in warm_val.items():
            for suffix, key in (
                ("best_chi2", "best_chi2_gut"),
                ("median_chi2", "median_chi2_gut"),
                ("hybrid_best_chi2", "hybrid_best_chi2_gut"),
                ("hybrid_median_chi2", "hybrid_median_chi2_gut"),
                ("pert_frac", "perturbative_frac"),
                ("l2_std", "sample_pairwise_l2_std"),
            ):
                val_f = vm[key]
                if math.isfinite(val_f):
                    save_metrics[f"val_{ord_key}_{suffix}"] = val_f
        manifest = checkpoint_store.save(
            flow,
            model_family=generator.model_family,
            producer_module="bridge_opt",
            step=steps,
            metrics=save_metrics,
            curriculum=generator.curriculum,
            arch_config={
                "theta_dim": flow.theta_dim,
                "cond_dim": flow.cond_dim,
                "hidden_dim": flow.hidden_dim,
                "n_layers": flow.n_layers,
                "mode": generator.mode,
                "include_type_ii": generator.include_type_ii,
            },
        )

    return flow, {
        "initial_nll": initial_nll,
        "final_nll": final_nll,
        "neg_margin_loss": last_neg_pen,
        "skipped_mode_blobs": skipped_mode_blobs,
        "skipped_high_chi2_blobs": skipped_high_chi2_blobs,
        "warm_start_validation": warm_val,
        "manifest": manifest,
    }

def warm_start_batched_texture(
    flow: ConditionalYukawaFlowPrior,
    extractor: DifferentiableSpin10MassExtractor,
    target: GUTTargetBenchmarks,
    *,
    batch_size: int = 64,
    mode: TextureMode = "M1_10_126",
    include_type_ii: bool = False,
    flow_fraction: float = 0.75,
    temperature: float = 0.85,
    seed: int = 42,
) -> BatchedSpin10YukawaTexture:
    """
    Create a BatchedSpin10YukawaTexture warm-started with `flow_fraction` draws
    from ConditionalYukawaFlowPrior conditioned on `target` (NO or IO), keeping
    `1 - flow_fraction` random exploratory seeds to prevent mode collapse.
    """
    dev = extractor.basis.device
    codec = TextureParameterCodec(extractor, mode=mode, include_type_ii=include_type_ii)
    if flow.theta_dim != codec.dim:
        raise ValueError(
            f"ConditionalYukawaFlowPrior theta_dim={flow.theta_dim} does not match "
            f"{mode} (include_type_ii={include_type_ii}) codec.dim={codec.dim}."
        )
    model = BatchedSpin10YukawaTexture(
        extractor,
        batch_size=batch_size,
        mode=mode,
        include_type_ii=include_type_ii,
        v_ew_gev=target.v_ew_gev,
        seed=seed,
    ).to(dev)

    n_flow = max(0, min(batch_size, int(round(batch_size * flow_fraction))))
    if n_flow == 0:
        return model
    cond = encode_gut_target_condition(target, include_type_ii=include_type_ii, device=dev)
    gen = torch.Generator(device=dev).manual_seed(seed + 77)

    was_training = flow.training
    flow.eval()
    try:
        with torch.no_grad():
            theta_base = codec.pack(model)
            theta_flow = flow.sample(cond, n_samples=n_flow, temperature=temperature, generator=gen)
            # Keep flow draws finite and bounded before unpacking (guard extreme OOD draws)
            finite_mask = (
                torch.isfinite(theta_flow).all(dim=-1)
                & (torch.amax(torch.abs(theta_flow), dim=-1) <= 25.0)
            )
            merged = theta_base.clone()
            merged[:n_flow] = torch.where(finite_mask.unsqueeze(-1), theta_flow, theta_base[:n_flow])
            codec.unpack_into(model, merged)
    finally:
        if was_training:
            flow.train()

    return model

# =============================================================================
# Self-Test: Equivariant Clifford Training, M1 Inversion, Flow Prior & Warm-Start
# =============================================================================

if __name__ == "__main__":
    import tempfile

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with tempfile.TemporaryDirectory(prefix="clifford_yukawa_gen_") as tmpdir:
        ckpt_store = ContentAddressedCheckpointStore(tmpdir)
        blob_store = LocalArtifactStore(tmpdir)

        # --- Test 1: Clifford Real-Form Obstruction + Spin(2,1) Equivariant Denoiser ---
        cl_gen = CliffordRealFormGenerator(seed=42, device=dev)
        cl_gen.ingest_feedback([
            CounterexampleRow(
                feedback_id=1,
                target_hash="a" * 64,
                target_producer="clifford_gatr",
                violation_code="NON_COMPACT_REAL_FORM",
                witness={"clifford_signature": [3, 0], "killing_signature": [2, 1, 0]},
            )
        ])
        cl_out = train_clifford_bivector_and_feasibility(
            cl_gen, denoiser_sig=(2, 1), denoiser_subalgebra="sl2r",
            steps=80, batch_size=24, checkpoint_store=ckpt_store,
        )
        assert cl_out["feasibility_acc"] >= 0.90, cl_out["feasibility_acc"]

        # Verify exact Spin(2,1) equivariance of trained bivector denoiser (< 1e-12)
        alg21 = cl_gen.get_algebra((2, 1))
        biv_net = cl_out["bivector_layer"]
        W_test, _, _ = cl_gen.sample_denoising_batch((2, 1), "sl2r", batch_size=3)
        th = torch.tensor([0.2, -0.15, 0.1], dtype=torch.float64, device=dev)
        Ad_R = alg21.spin_adjoint_matrix(th)
        with torch.no_grad():
            eq_err = float(torch.max(torch.abs(biv_net(W_test @ Ad_R.T) - biv_net(W_test) @ Ad_R.T)).item())
        assert eq_err < 1e-12, eq_err
        print(
            f"[PASS] Clifford RealForm & Spin(2,1) denoiser trained: "
            f"feas_acc={cl_out['feasibility_acc']:.2%}, biv_loss={cl_out['bivector_loss']:.2e}, "
            f"post-train Spin(2,1) equivariance={eq_err:.2e}"
        )

        # --- Test 2: Exact M1 Takagi/Georgi-Jarlskog Blob Inversion Round-Trip ---
        basis = Spin10YukawaBasis(device=dev)
        extractor = DifferentiableSpin10MassExtractor(basis).to(dev)
        yk_gen = Spin10YukawaForwardGenerator(extractor, mode="M1_10_126", include_type_ii=False, seed=7)

        m_ref = yk_gen._sample_random_model(1, difficulty=0.5)
        with torch.no_grad():
            masses_ref = m_ref()
            v_ew = m_ref.v_ew_gev
            b_ref = GUTYukawaBoundaryExport(
                bridge_hash="inv_test", config_label="M1_10_126|NO|TypeI", v_ew_gev=v_ew,
                Y_u=masses_ref.M_u[0].cpu().numpy() / v_ew,
                Y_d=masses_ref.M_d[0].cpu().numpy() / v_ew,
                Y_e=masses_ref.M_e[0].cpu().numpy() / v_ew,
                Y_nu=masses_ref.M_nu_D[0].cpu().numpy() / v_ew,
                M_R_gev=masses_ref.M_R[0].cpu().numpy(),
                M_L_gev=masses_ref.M_L[0].cpu().numpy(),
                M_nu_light_ev=masses_ref.M_nu_light_ev[0].cpu().numpy(),
            )
        blob_store.put_gut_boundary(b_ref)
        theta_inv = invert_m1_boundary_to_theta(b_ref, extractor, yk_gen.codec, vev_consts=yk_gen.vev_consts)
        assert theta_inv is not None

        m_rec = BatchedSpin10YukawaTexture(extractor, batch_size=1, mode="M1_10_126", v_ew_gev=v_ew).to(dev)
        yk_gen.codec.unpack_into(m_rec, theta_inv.unsqueeze(0))
        with torch.no_grad():
            obs_ref = compute_flavor_observables(masses_ref, ordering="NO")
            obs_rec = compute_flavor_observables(m_rec(), ordering="NO")
            dm_err = float(torch.max(torch.abs(obs_ref.m_u_gev - obs_rec.m_u_gev)).item())
            ckm_err = float(torch.max(torch.abs(obs_ref.ckm_abs - obs_rec.ckm_abs)).item())
            pmns_err = float(torch.max(torch.abs(obs_ref.pmns_abs - obs_rec.pmns_abs)).item())
        assert dm_err < 1e-9 and ckm_err < 1e-10 and pmns_err < 1e-10, (dm_err, ckm_err, pmns_err)
        print(
            f"[PASS] Exact M1 Takagi/GJ boundary inversion verified: "
            f"dm_u={dm_err:.2e}, dCKM={ckm_err:.2e}, dPMNS={pmns_err:.2e}"
        )

        # --- Test 3: ConditionalYukawaFlowPrior Training + Blob/Counterexample Replay + Warm-Start ---
        ing = yk_gen.ingest_feedback(
            counterexamples=[
                CounterexampleRow(
                    feedback_id=2, target_hash="b" * 64, target_producer="bridge_opt",
                    violation_code="NON_PERTURBATIVE_YUKAWA", witness={},
                ),
                CounterexampleRow(
                    feedback_id=3, target_hash="c" * 64, target_producer="rg_generator",
                    violation_code="COSMO_DESI_SUM_MNU_EXCEEDED", witness={},
                ),
            ],
            blob_store=blob_store,
        )
        assert ing["negatives_ingested"] == 2 and ing["positives_ingested"] == 1

        flow, stats = train_yukawa_flow_prior(
            yk_gen, steps=80, batch_size=32, hidden_dim=64, n_layers=4, checkpoint_store=ckpt_store
        )
        assert stats["final_nll"] < stats["initial_nll"], stats

        # Verify exact RealNVP bijectivity (< 1e-12) and SHA-256 checkpoint reload
        sample_p = yk_gen.sample_synthetic(4)
        t_chk = torch.tensor(np.stack([p.theta for p in sample_p]), dtype=torch.float64, device=dev)
        c_chk = torch.tensor(np.stack([p.condition for p in sample_p]), dtype=torch.float64, device=dev)
        with torch.no_grad():
            z_chk, _ = flow.forward_to_latent(t_chk, c_chk)
            t_rt = flow.inverse_from_latent(z_chk, c_chk)
            inv_err = float(torch.max(torch.abs(t_chk - t_rt)).item())
        assert inv_err < 1e-12, inv_err

        man = stats["manifest"]
        assert man is not None
        flow_reloaded = ConditionalYukawaFlowPrior(theta_dim=yk_gen.codec.dim, hidden_dim=64, n_layers=4)
        ckpt_store.load_into(flow_reloaded, man.checkpoint_hash, device=dev, verify_hash=True)

        # Warm-start a NO and an IO BatchedSpin10YukawaTexture directly from the reloaded prior
        test_orderings: tuple[NeutrinoOrdering, ...] = ("NO", "IO")
        for ordering in test_orderings:
            tgt = GUTTargetBenchmarks.nufit60(ordering)
            warm_m = warm_start_batched_texture(
                flow_reloaded, extractor, tgt, batch_size=8, mode="M1_10_126", seed=11
            )
            with torch.no_grad():
                obs_w = compute_flavor_observables(warm_m(), ordering=ordering)
            assert torch.isfinite(obs_w.m_u_gev).all() and torch.isfinite(obs_w.pmns_sin2_12).all()

        print(
            f"[PASS] ConditionalYukawaFlowPrior trained & verified: "
            f"NLL {stats['initial_nll']:.2f} -> {stats['final_nll']:.2f}, "
            f"bijection_err={inv_err:.2e}, ckpt={man.model_version_tag}"
        )

