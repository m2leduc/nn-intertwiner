from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence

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
    ExtractedMassMatrices,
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
    CounterexampleReplayBuffer,
    CurriculumState,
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
    noisy_frame: Optional[np.ndarray]      # (k, m) noisy Spin(p,q)-conjugated bivector frame
    target_frame: Optional[np.ndarray]     # (k, m) exact Spin(p,q)-conjugated bivector frame
    target_sc: Optional[np.ndarray]        # (k, k, k) exact structure constants of target_frame

def _canonical_subalgebra_frame(
    alg: CliffordBivectorAlgebra,
    subalgebra: Literal["su2", "sl2r", "so4", "so31"],
) -> Optional[np.ndarray]:
    """
    Construct an exact canonical bivector frame W_0 (k, m) inside Cl(p, q) when
    the real form embeds into spin(p, q), or return None if obstructed.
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
        if p >= 4:
            return _select_pairs([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
        return None

    if subalgebra == "so31":
        if p >= 3 and q >= 1:
            return _select_pairs([(0, 1), (0, 2), (0, p), (1, 2), (1, p), (2, p)])
        return None

    raise ValueError(f"Unknown subalgebra: {subalgebra!r}")

def _real_form_feature_vector(
    p: int, q: int, sub_dim: int, k_pos: int, k_neg: int, k_zero: int
) -> np.ndarray:
    """10-D coordinate-free feature vector for RealFormFeasibilityNet."""
    amb_dim = (p + q) * (p + q - 1) // 2
    amb_neg = p * (p - 1) // 2 + q * (q - 1) // 2
    amb_pos = p * q
    return np.array(
        [
            p / 10.0,
            q / 10.0,
            amb_dim / 45.0,
            amb_pos / 25.0,
            amb_neg / 45.0,
            sub_dim / 10.0,
            k_pos / 10.0,
            k_neg / 10.0,
            k_zero / 10.0,
            float(k_pos <= amb_pos and k_neg <= amb_neg and sub_dim <= amb_dim),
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
        signatures: Sequence[tuple[int, int]] = ((3, 0), (2, 1), (4, 0), (3, 1), (2, 2)),
        seed: int = 42,
        device: Optional[torch.device] = None,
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
        self, batch_size: int, *, difficulty: Optional[float] = None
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

    def format_counterexample(self, row: CounterexampleRow) -> Optional[dict[str, Any]]:
        if row.violation_code not in {"NON_COMPACT_REAL_FORM", "JACOBI_IDENTITY_FAILED", "KILLING_SIGNATURE_MISMATCH"}:
            return None
        w = row.witness
        sig = tuple(w.get("clifford_signature", (3, 0))[:2])
        k_sig = tuple(w.get("killing_signature", (2, 1, 0)))
        sub_dim = int(sum(k_sig)) or 3
        feat = _real_form_feature_vector(int(sig[0]), int(sig[1]), sub_dim, int(k_sig[0]), int(k_sig[1]), int(k_sig[2]))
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
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, dtype=torch.float64),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

def train_clifford_bivector_and_feasibility(
    generator: CliffordRealFormGenerator,
    *,
    feas_net: Optional[RealFormFeasibilityNet] = None,
    biv_layer: Optional[SpinEquivariantBivectorLayer] = None,
    denoiser_sig: tuple[int, int] = (2, 1),
    denoiser_subalgebra: Literal["su2", "sl2r", "so4", "so31"] = "sl2r",
    steps: int = 120,
    batch_size: int = 32,
    lr: float = 1e-2,
    checkpoint_store: Optional[ContentAddressedCheckpointStore] = None,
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

    for step in range(1, steps + 1):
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
        last_feas_acc = float(((torch.sigmoid(logits) > 0.5).to(torch.float64) == y_f).float().mean().item())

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
    with torch.no_grad():
        W_probe, _, _ = generator.sample_denoising_batch(denoiser_sig, denoiser_subalgebra, batch_size=4)
        rotor_theta = torch.linspace(
            -0.21, 0.27, alg.S_t.shape[0], dtype=torch.float64, device=dev
        )
        Ad_R = alg.spin_adjoint_matrix(rotor_theta)
        lhs_eq = biv_layer(W_probe @ Ad_R.T)
        rhs_eq = biv_layer(W_probe) @ Ad_R.T
        rotor_eq_err = float(torch.max(torch.abs(lhs_eq - rhs_eq)).item())

    manifests: dict[str, CheckpointManifest] = {}
    if checkpoint_store is not None:
        manifests["feasibility"] = checkpoint_store.save(
            feas_net,
            model_family="clifford_feasibility",
            producer_module="clifford_gatr",
            step=steps,
            metrics={"accuracy": last_feas_acc},
            curriculum=generator.curriculum,
            arch_config={"in_dim": 10, "hidden_dim": 32},
        )
        manifests["bivector_denoiser"] = checkpoint_store.save(
            biv_layer,
            model_family=f"clifford_biv_{denoiser_sig[0]}_{denoiser_sig[1]}_{denoiser_subalgebra}",
            producer_module="clifford_gatr",
            step=steps,
            metrics={
                "biv_loss": last_biv_loss,
                "spin21_rotor_equivariance_err": rotor_eq_err,
            },
            curriculum=generator.curriculum,
            arch_config={"signature": list(denoiser_sig), "subalgebra": denoiser_subalgebra},
        )

    return {
        "feasibility_net": feas_net,
        "bivector_layer": biv_layer,
        "feasibility_acc": last_feas_acc,
        "bivector_loss": last_biv_loss,
        "spin21_rotor_equivariance_err": rotor_eq_err,
        "manifests": manifests,
    }

# =============================================================================
# PART B: Amortized Spin(10) Yukawa Forward-Inverse Generator & Flow Prior
# =============================================================================

CONDITION_DIM = 20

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
    device: Optional[torch.device] = None,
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
    vev_consts: Optional[dict[str, complex]] = None,
) -> Optional[torch.Tensor]:
    """
    Exact closed-form inversion of a minimal M1_10_126 GUTYukawaBoundaryExport
    into a canonical BatchedSpin10YukawaTexture parameter vector theta (D_theta,):
      1. Separates 10_S and 126bar_S via exact Georgi-Jarlskog projections
         H_u = (3 M_u + M_nuD)/4, S_u = (M_u - M_nuD)/4, etc.
      2. Autonne-Takagi diagonalizes M_R / k_126R to restore diagonal positive Y_126.
      3. Fixes scaling gauge on the physical EW VEV unit sphere and packs via `codec`.
    Returns None if the boundary has significant non-M1 (antisymmetric 120_A) content.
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
    M_L_r = _rot(M_L)

    H_u = 0.25 * (3.0 * M_u_r + M_nu_r) / k["k_10u"]
    H_d = 0.25 * (3.0 * M_d_r + M_e_r) / k["k_10d"]
    S_u = 0.25 * (M_u_r - M_nu_r) / k["k_126u"]
    S_d = 0.25 * (M_d_r - M_e_r) / k["k_126d"]

    D_R = np.diag(m_diag.astype(np.complex128))
    norm_DR_sq = float(np.sum(m_diag ** 2))
    norm_Hu_sq = float(np.sum(np.abs(H_u) ** 2))
    if norm_Hu_sq < 1e-30:
        return None

    # Recover exact scalar ratios relative to v10_u and v_R
    ratio_10d_over_10u = float(np.real(np.vdot(H_u, H_d) / norm_Hu_sq))
    ratio_su_over_R = float(np.real(np.vdot(D_R, S_u) / norm_DR_sq))
    ratio_sd_over_R_c = complex(np.vdot(D_R, S_d) / norm_DR_sq)

    # Choose scale gauge so max|Y10| ~ 0.4 and max|Y126| ~ 0.2, then match exact products
    y10_scale = max(float(np.max(np.abs(H_u))) / (0.85 * v_ew), 1e-8)
    v10_u = float(np.max(np.abs(H_u))) / y10_scale
    s10_u = v10_u / v_ew
    s10_d = s10_u * ratio_10d_over_10u
    Y10_rec = H_u / v10_u

    # For Y126: pick v_R so max(Y126) = min(0.5, max(1e-3, max(m_diag) / 1e13.5))
    v_R = max(1e9, min(1e16, float(m_diag[-1]) / 0.2))
    y126_diag = np.clip(m_diag / v_R, 1e-7, 5.0)
    s126_u = (ratio_su_over_R * v_R) / v_ew
    s126_d_c = (ratio_sd_over_R_c * v_R) / v_ew
    s126_d_mag = abs(s126_d_c)
    s126_d_ph = float(np.angle(s126_d_c)) if s126_d_mag > 1e-14 else 0.0

    # Gauge-fix onto the exact unit EW VEV sphere so BatchedSpin10YukawaTexture preserves all masses identically
    ew_norm = math.sqrt(s10_u ** 2 + s10_d ** 2 + s126_u ** 2 + s126_d_mag ** 2)
    if ew_norm > 1e-15:
        s10_u /= ew_norm
        s10_d /= ew_norm
        s126_u /= ew_norm
        s126_d_mag /= ew_norm
        Y10_rec = Y10_rec * ew_norm
        y126_diag = y126_diag * ew_norm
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
        single.log10_vR[0] = math.log10(v_R)
        if codec.include_type_ii:
            C_L = M_L_r / k["k_126L"]
            ratio_L_c = complex(np.vdot(D_R, C_L) / norm_DR_sq) * v_R
            if abs(ratio_L_c) > 1e-15:
                single.log10_vL[0] = math.log10(max(1e-14, min(1e-6, abs(ratio_L_c))))
                single.vL_phase[0] = float(np.angle(ratio_L_c))

    return codec.pack(single)[0]

@dataclass(frozen=True)
class YukawaForwardPair:
    theta: np.ndarray        # (D_theta,) active BatchedSpin10YukawaTexture parameters
    condition: np.ndarray    # (20,) encoded flavor + ordering + seesaw condition
    ordering: NeutrinoOrdering
    max_abs_y: float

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
        max_replay_chi2: Optional[float] = None,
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
        violation_bias: Optional[str] = None,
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
                io_spread = torch.tensor([spread * 0.45, spread * 0.45, spread], dtype=torch.float64, device=dev)
                model.log_y126_diag.copy_(
                    base_l126.unsqueeze(0) + io_spread.unsqueeze(0) * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                )
            else:
                base_l126 = torch.tensor([-5.8, -3.6, -1.6], dtype=torch.float64, device=dev)
                model.log_y126_diag.copy_(
                    base_l126.unsqueeze(0) + spread * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                )
            # Hierarchical symmetric Y10 with random signs & phases
            base_y10 = torch.tensor([1.5e-4, 5e-3, 0.42, 1.2e-3, 2.5e-3, 2.2e-2], dtype=torch.float64, device=dev)
            signs = torch.where(torch.rand((batch_size, 6), device=dev, generator=g) < 0.5, -1.0, 1.0).to(torch.float64)
            mag = base_y10.unsqueeze(0) * torch.exp(
                spread * torch.randn((batch_size, 6), dtype=torch.float64, device=dev, generator=g)
            )
            model.y10_re.copy_(signs * mag)
            if model.y10_im.requires_grad:
                model.y10_im.copy_(
                    0.4 * mag * torch.randn((batch_size, 6), dtype=torch.float64, device=dev, generator=g)
                )

            # Unit-sphere normalized EW VEV scales (physical sum rule sum |s_EW|^2 == 1)
            raw_ew = torch.stack(
                [
                    0.85 + 0.25 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g),
                    0.06 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g),
                    0.25 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g),
                    0.05 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g),
                ],
                dim=-1,
            )
            ew_u = raw_ew / torch.clamp(torch.linalg.norm(raw_ew, dim=-1, keepdim=True), min=1e-6)
            model.v10_u_scale.copy_(ew_u[:, 0])
            model.v10_d_scale.copy_(ew_u[:, 1])
            model.v126_u_scale.copy_(ew_u[:, 2])
            model.v126_d_scale.copy_(torch.abs(ew_u[:, 3]))
            if model.v126_d_phase.requires_grad:
                model.v126_d_phase.copy_(
                    (2.0 * math.pi) * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g) - math.pi
                )

            model.log10_vR.copy_(
                13.2 + 1.0 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g)
            )
            if self.include_type_ii:
                model.log10_vL.copy_(
                    -10.5 + 0.8 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g)
                )
                model.vL_phase.copy_(
                    (2.0 * math.pi) * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g) - math.pi
                )

            # Targeted hard-negative perturbation matching a PostgreSQL counterexample violation
            if violation_bias == "NON_PERTURBATIVE_YUKAWA":
                model.y10_re[:, 2] = 4.2 + torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g) * 2.0
            elif violation_bias in {"LEPTOGENESIS_SCALE_TOO_LOW", "LEPTOGENESIS_INSUFFICIENT_ETA_B"}:
                model.log10_vR.copy_(9.5 + 0.6 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g))
                model.log_y126_diag[:, 0] = -7.5
            elif violation_bias == "COSMO_DESI_SUM_MNU_EXCEEDED":
                # Lower v_R pushes light neutrino masses above 0.064 eV
                model.log10_vR.copy_(10.8 + 0.4 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g))

        return model

    def sample_synthetic(
        self, batch_size: int, *, difficulty: Optional[float] = None
    ) -> list[YukawaForwardPair]:
        diff = self.curriculum.difficulty if difficulty is None else float(difficulty)
        max_y_cap = math.sqrt(4.0 * math.pi)
        collected: list[YukawaForwardPair] = []

        # Oversample slightly to discard any non-perturbative or ill-conditioned seesaw draws
        attempts = 0
        while len(collected) < batch_size and attempts < 4:
            attempts += 1
            need = max(8, (batch_size - len(collected)) * 2)
            ordering = self.orderings[int(self.rng.integers(0, len(self.orderings)))]
            model = self._sample_random_model(need, difficulty=diff, ordering=ordering)
            with torch.no_grad():
                d = model.build_yukawas_and_vevs()
                masses = model()
                obs = compute_flavor_observables(masses, ordering=ordering)
                cond = encode_observables_condition(obs, include_type_ii=self.include_type_ii)
                theta = self.codec.pack(model)

                max_y = torch.maximum(
                    torch.amax(torch.abs(d["Y10"]), dim=(-2, -1)),
                    torch.amax(torch.abs(d["Y126"]), dim=(-2, -1)),
                )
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
                collected.append(
                    YukawaForwardPair(
                        theta=theta_np[idx],
                        condition=cond_np[idx],
                        ordering=ordering,
                        max_abs_y=float(max_y_np[idx]),
                    )
                )
                if len(collected) >= batch_size:
                    break

        return collected

    def ingest_verified_blobs(
        self,
        blob_store: LocalArtifactStore,
        *,
        limit: int = 64,
        max_replay_chi2: Optional[float] = None,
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
            b = blob_store.load_gut_boundary(h, verify_hash=False)
            theta_t = invert_m1_boundary_to_theta(b, self.extractor, self.codec, vev_consts=self.vev_consts)
            if theta_t is None:
                skipped_mode += 1
                continue

            ordering: NeutrinoOrdering = "IO" if "IO" in b.config_label.upper().replace("|", "_").split("_") else "NO"
            single = BatchedSpin10YukawaTexture(
                self.extractor, batch_size=1, mode=self.mode, include_type_ii=self.include_type_ii, v_ew_gev=b.v_ew_gev
            ).to(self.device)
            self.codec.unpack_into(single, theta_t.unsqueeze(0))
            with torch.no_grad():
                obs = compute_flavor_observables(single(), ordering=ordering)
                cond_t = encode_observables_condition(obs, include_type_ii=self.include_type_ii)[0]
                d = single.build_yukawas_and_vevs()
                max_y = float(
                    torch.maximum(torch.max(torch.abs(d["Y10"])), torch.max(torch.abs(d["Y126"]))).item()
                )
                if chi2_cap is not None:
                    tgt = GUTTargetBenchmarks.nufit60(ordering)
                    chi2_v, _ = compute_gut_chi2_loss(obs, tgt, yukawas=d, reg_weight=0.0)
                    chi2_scalar = float(chi2_v[0].item())
                    if not math.isfinite(chi2_scalar) or chi2_scalar > chi2_cap:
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

    def format_counterexample(self, row: CounterexampleRow) -> Optional[dict[str, Any]]:
        """
        Convert a Yukawa/RG/Leptogenesis/Cosmo CounterexampleRow into a hard-negative
        (theta, condition) pair for contrastive margin regularization of the flow prior.
        """
        relevant = {
            "NON_PERTURBATIVE_YUKAWA",
            "LEPTOGENESIS_SCALE_TOO_LOW",
            "LEPTOGENESIS_WRONG_BARYON_SIGN",
            "LEPTOGENESIS_INSUFFICIENT_ETA_B",
            "COSMO_DESI_SUM_MNU_EXCEEDED",
            "COSMO_KAMLAND_ZEN_MBB_EXCLUDED",
            "HIGH_CHI2_FIT",
            "RG_LANDAU_POLE_HIT",
        }
        if row.violation_code not in relevant:
            return None

        # Use explicit theta if provided in witness, else synthesize localized violating texture
        if "theta" in row.witness and "condition" in row.witness:
            return {
                "theta": row.witness["theta"],
                "condition": row.witness["condition"],
                "violation_code": row.violation_code,
            }

        ordering: NeutrinoOrdering = "IO" if row.violation_code == "COSMO_DESI_SUM_MNU_EXCEEDED" else "NO"
        bad_model = self._sample_random_model(1, difficulty=0.5, violation_bias=row.violation_code)
        with torch.no_grad():
            obs = compute_flavor_observables(bad_model(), ordering=ordering)
            cond = encode_observables_condition(obs, include_type_ii=self.include_type_ii)[0]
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
    def __init__(self, dim: int, cond_dim: int, hidden_dim: int, mask: torch.Tensor, scale_cap: float = 1.5) -> None:
        super().__init__()
        self.register_buffer("mask", mask.to(torch.float64))
        self.scale_cap = scale_cap
        self.net = nn.Sequential(
            nn.Linear(dim + cond_dim, hidden_dim, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * dim, dtype=torch.float64),
        )
        # Identity initialization prevents large initial log-det explosions
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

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

        blocks = []
        for idx in range(n_layers):
            mask = torch.tensor([(i + idx) % 2 for i in range(theta_dim)], dtype=torch.float64)
            blocks.append(_AffineCouplingBlock(theta_dim, cond_dim, hidden_dim, mask))
        self.blocks = nn.ModuleList(blocks)

    @torch.no_grad()
    def fit_normalizers(self, theta: torch.Tensor, cond: torch.Tensor) -> None:
        self.theta_mean.copy_(theta.mean(dim=0))
        self.theta_std.copy_(torch.clamp(theta.std(dim=0), min=1e-4))
        self.cond_mean.copy_(cond.mean(dim=0))
        self.cond_std.copy_(torch.clamp(cond.std(dim=0), min=1e-4))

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
        for blk in reversed(self.blocks):
            x = blk.inverse(x, c)
        return x * self.theta_std + self.theta_mean

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        n_samples: int,
        *,
        temperature: float = 0.85,
        generator: Optional[torch.Generator] = None,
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
    flow: Optional[ConditionalYukawaFlowPrior] = None,
    steps: int = 120,
    batch_size: int = 64,
    lr: float = 3e-3,
    neg_margin_weight: float = 0.25,
    neg_logp_margin: float = -20.0,
    replay_jitter_std: float = 5e-3,
    hidden_dim: int = 96,
    n_layers: int = 6,
    validate_warm_starts: bool = True,
    n_val_samples: int = 64,
    checkpoint_store: Optional[ContentAddressedCheckpointStore] = None,
) -> tuple[ConditionalYukawaFlowPrior, dict[str, Any]]:
    """
    Train ConditionalYukawaFlowPrior via:
      L = -E_{(theta,c) ~ pos}[log p(theta | c)]
          + neg_margin_weight * E_{(theta_bad, c_bad) ~ counterexamples}[ReLU(log p(theta_bad | c_bad) - margin)]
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

        # Fit standardization buffers on an initial warm-up draw
        init_pairs = generator.sample_synthetic(max(128, batch_size * 2), difficulty=0.25)
        t_init = torch.tensor(np.stack([p.theta for p in init_pairs], axis=0), dtype=torch.float64, device=dev)
        c_init = torch.tensor(np.stack([p.condition for p in init_pairs], axis=0), dtype=torch.float64, device=dev)
        flow.fit_normalizers(t_init, c_init)
    else:
        flow = flow.to(dev)

    opt = torch.optim.AdamW(flow.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.05)
    t_gen = torch.Generator(device=dev).manual_seed(generator.seed + 505)
    nll_history: list[float] = []
    last_neg_pen = 0.0

    for step in range(1, steps + 1):
        mb = generator.mix_batch(batch_size, negative_replay_ratio=0.25, positive_replay_ratio=0.15)
        n_syn = len(mb.synthetic)
        pos_all = mb.synthetic + mb.verified_positives
        t_pos = torch.tensor(np.stack([p.theta for p in pos_all], axis=0), dtype=torch.float64, device=dev)
        c_pos = torch.tensor(np.stack([p.condition for p in pos_all], axis=0), dtype=torch.float64, device=dev)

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
                np.stack([np.asarray(n.payload["theta"], dtype=np.float64) for n in mb.counterexamples], axis=0),
                dtype=torch.float64,
                device=dev,
            )
            c_neg = torch.tensor(
                np.stack([np.asarray(n.payload["condition"], dtype=np.float64) for n in mb.counterexamples], axis=0),
                dtype=torch.float64,
                device=dev,
            )
            logp_neg = flow.log_prob(t_neg, c_neg)
            loss_neg = torch.mean(F_nn.relu(logp_neg - neg_logp_margin))

        loss = loss_nll + neg_margin_weight * loss_neg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(flow.parameters(), max_norm=5.0)
        opt.step()
        sched.step()

        nll_val = float(loss_nll.item())
        last_neg_pen = float(loss_neg.item())
        nll_history.append(nll_val)
        generator.curriculum.update(loss=nll_val, pass_rate=1.0 if last_neg_pen < 1.0 else 0.5)

    initial_nll = float(np.mean(nll_history[: min(5, len(nll_history))]))
    final_nll = float(np.mean(nll_history[-min(10, len(nll_history)) :]))

    # Post-training warm-start validation across NO & IO targets vs random initialization
    warm_val: dict[str, dict[str, float]] = {}
    if validate_warm_starts and n_val_samples >= 4:
        from intertwiner.spin10_yukawa_observables import compute_gut_chi2_loss

        pert_limit = math.sqrt(4.0 * math.pi)
        with torch.no_grad():
            for ord_name in ("NO", "IO"):
                tgt = GUTTargetBenchmarks.nufit60(ord_name)  # type: ignore[arg-type]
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
                d_f = m_flow.build_yukawas_and_vevs()
                obs_f = compute_flavor_observables(m_flow(), ordering=ord_name)  # type: ignore[arg-type]
                chi2_f, _ = compute_gut_chi2_loss(obs_f, tgt, yukawas=d_f, reg_weight=0.0)
                finite_f = chi2_f[torch.isfinite(chi2_f)]
                max_y_f = torch.maximum(
                    torch.amax(torch.abs(d_f["Y10"]), dim=(-2, -1)),
                    torch.amax(torch.abs(d_f["Y126"]), dim=(-2, -1)),
                )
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
                d_r = m_rand.build_yukawas_and_vevs()
                obs_r = compute_flavor_observables(m_rand(), ordering=ord_name)  # type: ignore[arg-type]
                chi2_r, _ = compute_gut_chi2_loss(obs_r, tgt, yukawas=d_r, reg_weight=0.0)
                finite_r = chi2_r[torch.isfinite(chi2_r)]

                # Hybrid top-B selection from B flow + B random candidates (never regresses below random)
                both_chi2 = torch.cat([chi2_f, chi2_r], dim=0)
                both_chi2_clean = torch.where(torch.isfinite(both_chi2), both_chi2, torch.full_like(both_chi2, 1e30))
                top_vals, _ = torch.topk(both_chi2_clean, k=n_val_samples, largest=False)

                warm_val[ord_name] = {
                    "median_chi2_gut": float(torch.median(finite_f).item()) if finite_f.numel() else float("inf"),
                    "best_chi2_gut": float(torch.min(finite_f).item()) if finite_f.numel() else float("inf"),
                    "hybrid_median_chi2_gut": float(torch.median(top_vals).item()),
                    "hybrid_best_chi2_gut": float(torch.min(top_vals).item()),
                    "random_median_chi2_gut": float(torch.median(finite_r).item()) if finite_r.numel() else float("inf"),
                    "random_best_chi2_gut": float(torch.min(finite_r).item()) if finite_r.numel() else float("inf"),
                    "perturbative_frac": float((max_y_f < pert_limit).to(torch.float64).mean().item()),
                    "sample_pairwise_l2_std": float(pdist.std().item()) if pdist.numel() > 1 else 0.0,
                }

    skipped_mode_blobs = int(getattr(generator, "last_skipped_mode_blobs", 0))
    skipped_high_chi2_blobs = int(getattr(generator, "last_skipped_high_chi2_blobs", 0))
    manifest: Optional[CheckpointManifest] = None
    if checkpoint_store is not None:
        save_metrics: dict[str, float] = {
            "initial_nll": initial_nll,
            "final_nll": final_nll,
            "neg_margin_loss": last_neg_pen,
            "skipped_mode_blobs": float(skipped_mode_blobs),
            "skipped_high_chi2_blobs": float(skipped_high_chi2_blobs),
        }
        for ord_name, vm in warm_val.items():
            save_metrics[f"val_{ord_name}_best_chi2"] = vm["best_chi2_gut"]
            save_metrics[f"val_{ord_name}_median_chi2"] = vm["median_chi2_gut"]
            save_metrics[f"val_{ord_name}_hybrid_best_chi2"] = vm["hybrid_best_chi2_gut"]
            save_metrics[f"val_{ord_name}_hybrid_median_chi2"] = vm["hybrid_median_chi2_gut"]
            save_metrics[f"val_{ord_name}_pert_frac"] = vm["perturbative_frac"]
            save_metrics[f"val_{ord_name}_l2_std"] = vm["sample_pairwise_l2_std"]
        manifest = checkpoint_store.save(
            flow,
            model_family=generator.model_family,
            producer_module="bridge_opt",
            step=steps,
            metrics=save_metrics,
            curriculum=generator.curriculum,
            arch_config={
                "theta_dim": generator.codec.dim,
                "cond_dim": CONDITION_DIM,
                "hidden_dim": hidden_dim,
                "n_layers": n_layers,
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
    model = BatchedSpin10YukawaTexture(
        extractor,
        batch_size=batch_size,
        mode=mode,
        include_type_ii=include_type_ii,
        v_ew_gev=target.v_ew_gev,
        seed=seed,
    ).to(dev)

    n_flow = max(1, min(batch_size, int(round(batch_size * flow_fraction))))
    cond = encode_gut_target_condition(target, include_type_ii=include_type_ii, device=dev)
    gen = torch.Generator(device=dev).manual_seed(seed + 77)

    with torch.no_grad():
        theta_base = codec.pack(model)
        theta_flow = flow.sample(cond, n_samples=n_flow, temperature=temperature, generator=gen)
        # Keep flow draws finite before unpacking
        finite_mask = torch.isfinite(theta_flow).all(dim=-1)
        merged = theta_base.clone()
        merged[:n_flow] = torch.where(finite_mask.unsqueeze(-1), theta_flow, theta_base[:n_flow])
        codec.unpack_into(model, merged)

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
        for ordering in ("NO", "IO"):
            tgt = GUTTargetBenchmarks.nufit60(ordering)  # type: ignore[arg-type]
            warm_m = warm_start_batched_texture(
                flow_reloaded, extractor, tgt, batch_size=8, mode="M1_10_126", seed=11
            )
            with torch.no_grad():
                obs_w = compute_flavor_observables(warm_m(), ordering=ordering)  # type: ignore[arg-type]
            assert torch.isfinite(obs_w.m_u_gev).all() and torch.isfinite(obs_w.pmns_sin2_12).all()

        print(
            f"[PASS] ConditionalYukawaFlowPrior trained & verified: "
            f"NLL {stats['initial_nll']:.2f} -> {stats['final_nll']:.2f}, "
            f"bijection_err={inv_err:.2e}, ckpt={man.model_version_tag}"
        )

