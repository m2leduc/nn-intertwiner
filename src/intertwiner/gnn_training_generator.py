from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_nn
from scipy.special import ive

from intertwiner.blackboard_controller import CounterexampleRow
from intertwiner.equivariant_simplicial_gnn import (
    EquivariantTannerNeuralBP,
    GaugeEquivariantSimplicialLayer,
    SparseMatrixCSR,
    TorusCellComplex2D,
    coarse_grain_su2_2x2,
    compute_edge_staples,
    compute_plaquette_holonomies,
    compute_rect_wilson_loops,
    gauge_transform_links,
    quat_exp_imag,
    quat_inv,
    quat_mul,
    quat_normalize,
    random_su2,
    sample_su2_wilson_ensemble,
)
from intertwiner.off_blackboard_store import LocalArtifactStore
from intertwiner.training_generators_base import (
    BaseTrainingGenerator,
    CheckpointManifest,
    ContentAddressedCheckpointStore,
    ReplaySample,
)

# =============================================================================
# PART A: 2D SU(2) Wilson Lattice Blocking & Exact Area-Law RG Generator
# =============================================================================

def su2_2d_wilson_plaquette(beta: float) -> float:
    """
    Exact 2D pure SU(2) Wilson fundamental plaquette expectation value via
    character expansion:
        u(beta) = <ReTr(P)/2> = I_2(beta) / I_1(beta)
    Evaluated using exponentially scaled Bessel functions `ive` for overflow-free FP64.
    """
    b = max(1e-8, float(beta))
    return float(ive(2, b) / max(float(ive(1, b)), 1e-300))


def su2_2d_exact_blocking_targets(beta: float) -> tuple[float, float, float]:
    """
    Exact 2D pure SU(2) Wilson area-law 2x2 block-spin RG targets:
      - Fine 1x1 plaquette:   <P_fine>   = u(beta) = I_2(beta) / I_1(beta)
      - Coarse 1x1 plaquette: <P_coarse> = u(beta)^4  (area = 4 fine plaquettes)
      - Coarse 2x1 rectangle: <W_{2x1}>  = <P_coarse>^2 = u(beta)^8 (exact 2D area law)
    """
    u = su2_2d_wilson_plaquette(beta)
    p_coarse = u ** 4
    rect_coarse = p_coarse * p_coarse
    return u, p_coarse, rect_coarse

def su2_2d_invert_plaquette_to_beta(
    plaq: float, beta_range: tuple[float, float] = (0.2, 20.0)
) -> float:
    """Invert exact 2D SU(2) u(beta) = I_2(beta)/I_1(beta) == plaq via monotone bisection."""
    lo, hi = float(beta_range[0]), float(beta_range[1])
    if not math.isfinite(plaq):
        return lo
    if plaq <= su2_2d_wilson_plaquette(lo):
        return lo
    if plaq >= su2_2d_wilson_plaquette(hi):
        return hi
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if su2_2d_wilson_plaquette(mid) < plaq:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

def rk3_wilson_flow_su2(
    complex_2d: TorusCellComplex2D,
    U: torch.Tensor,
    *,
    flow_tau: float = 0.25,
    n_steps: int = 4,
) -> torch.Tensor:
    """
    Exact 3rd-order Lüscher RK3 Wilson gradient flow on 2D SU(2) lattice links.
    Produces a genuinely non-trivial gauge-covariant smoothed target configuration
    U_WF(flow_tau) whose 2x2 coarse-grained Wilson loops strictly exceed unsmeared u(beta)^4,
    eliminating identity-collapse in GaugeEquivariantSimplicialLayer supervision.
    """
    if flow_tau <= 0.0 or n_steps <= 0:
        return U.clone()
    eps = float(flow_tau) / float(n_steps)

    def _wilson_force(U_cur: torch.Tensor) -> torch.Tensor:
        staples = compute_edge_staples(complex_2d, U_cur)  # (..., n1, 2, 4)
        local_hol = quat_mul(staples, quat_inv(U_cur).unsqueeze(-2))
        return torch.sum(local_hol[..., 1:], dim=-2)       # (..., n1, 3)

    W = U.clone()
    for _ in range(n_steps):
        Z0 = eps * _wilson_force(W)
        W1 = quat_normalize(quat_mul(quat_exp_imag(0.25 * Z0), W))
        Z1 = eps * _wilson_force(W1)
        W2 = quat_normalize(quat_mul(quat_exp_imag((8.0 / 9.0) * Z1 - (17.0 / 36.0) * Z0), W1))
        Z2 = eps * _wilson_force(W2)
        W = quat_normalize(
            quat_mul(quat_exp_imag(0.75 * Z2 - (8.0 / 9.0) * Z1 + (17.0 / 36.0) * Z0), W2)
        )
    return W


def su2_continuum_2loop_rg_step(
    a_start: float,
    *,
    delta_t: float = -math.log(2.0),
    n_f_dirac: int = 0,
    n_steps: int = 32,
) -> float:
    """
    Integrate exact 4D 2-loop Machacek-Vaughn SU(2) gauge RG over Delta t = ln(mu_c / mu_f):
        da/dt = 2*b_0*a^2 + 2*B_0*a^3,   a = g^2 / (16 pi^2)
    with b_0 = -22/3 + (2/3)*N_f and B_0 = -136/3 + (49/6)*N_f.
    Retained as a 4D continuum reference utility (not used to supervise 2D lattices).
    """
    b0 = -22.0 / 3.0 + (2.0 / 3.0) * n_f_dirac
    B0 = -136.0 / 3.0 + (49.0 / 6.0) * n_f_dirac
    h = delta_t / max(1, n_steps)
    a = max(1e-10, float(a_start))

    def _rhs(val: float) -> float:
        return 2.0 * b0 * (val ** 2) + 2.0 * B0 * (val ** 3)

    for _ in range(max(1, n_steps)):
        k1 = _rhs(a)
        k2 = _rhs(a + 0.5 * h * k1)
        k3 = _rhs(a + 0.5 * h * k2)
        k4 = _rhs(a + h * k3)
        a_next = a + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        a = min(0.05, max(1e-10, a_next))
    return a

@dataclass(frozen=True)
class SU2LatticeBatchSample:
    L: int
    beta_bare: float
    U_fine: torch.Tensor              # (B_cfg, n1, 4) complex-free FP64 unit quaternions
    mean_plaq_fine: float
    a_fine_plaq: float
    a_target_coarse: float
    target_plaq_coarse: float
    target_rect_coarse: float

    @property
    def a_target_coarse_2loop(self) -> float:
        """Backward-compatible alias for `a_target_coarse`."""
        return self.a_target_coarse

class SU2LatticeRGGenerator(BaseTrainingGenerator[SU2LatticeBatchSample]):
    """
    Streams thermalized 2D SU(2) Wilson gauge ensembles across (L, beta) curricula
    paired with non-trivial exact RK3 Lüscher Wilson-flowed 2x2 blocking targets
    U_WF(target_flow_tau) -> coarse_grain_su2_2x2(U_WF), preventing identity collapse
    while preserving exact SU(2) gauge covariance and common-random-numbers low variance.
    """

    def __init__(
        self,
        *,
        lattice_sizes: Sequence[int] = (4, 6),
        beta_range: tuple[float, float] = (2.0, 4.2),
        configs_per_sample: int = 16,
        mc_sweeps: int = 40,
        pool_refresh_every: int = 6,
        target_flow_tau: float = 0.25,
        rk3_steps: int = 4,
        seed: int = 42,
        device: torch.device | None = None,
    ) -> None:
        super().__init__(
            model_family="su2_simplicial_rg",
            producer_modules=("equivariant_gnn", "jet_sindy"),
            seed=seed,
        )
        for L in lattice_sizes:
            if L % 2 != 0 or L < 4:
                raise ValueError(f"2x2 coarse-graining requires even L >= 4, got {L}.")
        self.lattice_sizes = tuple(lattice_sizes)
        self.beta_range = beta_range
        self.configs_per_sample = configs_per_sample
        self.mc_sweeps = mc_sweeps
        self.pool_refresh_every = max(1, int(pool_refresh_every))
        self.target_flow_tau = max(0.05, float(target_flow_tau))
        self.rk3_steps = max(1, int(rk3_steps))
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rng = np.random.default_rng(seed)
        self._complex_cache: dict[int, TorusCellComplex2D] = {}
        # Rolling cache of thermalized ensembles amortized across `pool_refresh_every` steps
        self._ensemble_pool: list[SU2LatticeBatchSample] = []
        self._pool_age: int = 0
        self._pool_stage: int = -1
        self._pool_diff: float = -1.0

    def get_complex(self, L: int) -> TorusCellComplex2D:
        if L not in self._complex_cache:
            self._complex_cache[L] = TorusCellComplex2D(L, device=self.device)
        return self._complex_cache[L]

    def _build_sample(self, L: int, beta: float, *, n_cfgs: int | None = None) -> SU2LatticeBatchSample:
        cplx = self.get_complex(L)
        B_cfg = n_cfgs or self.configs_per_sample
        U = sample_su2_wilson_ensemble(
            cplx,
            beta=beta,
            batch_size=B_cfg,
            n_sweeps=self.mc_sweeps,
            seed=int(self.rng.integers(1, 1_000_000)),
        )
        with torch.no_grad():
            _, w11 = compute_plaquette_holonomies(cplx, U)
            mean_p = float(w11.mean().item())
            # Exact RK3 Lüscher Wilson-flow target on the SAME ensemble (common random numbers)
            U_wf = rk3_wilson_flow_su2(cplx, U, flow_tau=self.target_flow_tau, n_steps=self.rk3_steps)
            coarse_wf, U_wf_c = coarse_grain_su2_2x2(
                cplx, U_wf, coarse_complex=self.get_complex(L // 2)
            )
            _, p_wf_c = compute_plaquette_holonomies(coarse_wf, U_wf_c)
            p_tgt = float(p_wf_c.mean().item())
            if coarse_wf.L >= 3:
                rect_tgt = float(compute_rect_wilson_loops(coarse_wf, U_wf_c).mean().item())
            else:
                rect_tgt = p_tgt * p_tgt

        a_fine = max(1e-8, (1.0 - mean_p) / (6.0 * (math.pi ** 2)))
        a_tgt = max(1e-8, (1.0 - p_tgt) / (6.0 * (math.pi ** 2)))

        return SU2LatticeBatchSample(
            L=L,
            beta_bare=beta,
            U_fine=U,
            mean_plaq_fine=mean_p,
            a_fine_plaq=a_fine,
            a_target_coarse=a_tgt,
            target_plaq_coarse=p_tgt,
            target_rect_coarse=rect_tgt,
        )

    def sample_synthetic(
        self, batch_size: int, *, difficulty: float | None = None
    ) -> list[SU2LatticeBatchSample]:
        diff = self.curriculum.difficulty if difficulty is None else float(difficulty)
        b_lo, b_hi = self.beta_range
        # Curriculum ramps from weaker coupling (easier smooth flow) down toward stronger coupling
        eff_lo = b_hi - (b_hi - b_lo) * (0.35 + 0.65 * diff)

        # Refresh cached thermalized ensemble pool periodically or on curriculum stage change
        need_refresh = (
            not self._ensemble_pool
            or len(self._ensemble_pool) < batch_size
            or self._pool_age >= self.pool_refresh_every
            or self._pool_stage != self.curriculum.stage
            or abs(diff - self._pool_diff) > 1e-3
        )
        if need_refresh:
            pool_size = max(batch_size * 2, 6)
            new_pool: list[SU2LatticeBatchSample] = []
            for _ in range(pool_size):
                max_idx = 1 if diff < 0.25 else len(self.lattice_sizes)
                L = self.lattice_sizes[int(self.rng.integers(0, max_idx))]
                beta = float(self.rng.uniform(eff_lo, b_hi))
                new_pool.append(self._build_sample(L, beta))
            self._ensemble_pool = new_pool
            self._pool_age = 0
            self._pool_stage = self.curriculum.stage
            self._pool_diff = diff

        self._pool_age += 1
        idxs = self.rng.choice(len(self._ensemble_pool), size=batch_size, replace=False)
        return [self._ensemble_pool[int(i)] for i in idxs]

    def ingest_verified_blobs(self, blob_store: LocalArtifactStore, *, limit: int = 32) -> int:
        """Load verified SU(2) JetSpaceSample blobs to anchor positive (L, beta) replay targets."""
        ingested = 0
        for h in blob_store.list_blob_hashes():
            if ingested >= limit:
                break
            rec = blob_store.get_record(h)
            if rec.blob_kind != "JET_TRAJECTORY_ENSEMBLE":
                continue
            syms = rec.metadata.get("symbol_names", [])
            if "a_su2_plaq" not in syms:
                continue
            trajs = blob_store.load_jet_trajectories(h, verify_hash=True)
            if not trajs or not trajs[0]:
                continue
            meta_beta = rec.metadata.get("beta_bare")
            if isinstance(meta_beta, (int, float)) and math.isfinite(float(meta_beta)):
                beta_est = float(np.clip(float(meta_beta), *self.beta_range))
            else:
                s0 = trajs[0][0]
                a0 = float(s0.jets["a_su2_plaq"][0])
                t0 = float(s0.scale_log_mu)
                # Account for Lüscher tau_0^2 scaling when trajectory has flowing scale_log_mu != 0
                has_flow_scale = (
                    len(trajs[0]) > 1
                    and abs(float(trajs[0][-1].scale_log_mu) - t0) > 1e-9
                )
                if has_flow_scale:
                    tau0 = math.exp(-2.0 * t0) / 8.0
                    e0 = (6.0 * (math.pi ** 2) * a0) / max(tau0 * tau0, 1e-12)
                    # Compensate leading 2D Wilson-flow smoothing decay E(tau) ~ E(0) / (1 + 4*tau)
                    e0 = min(0.95, e0 * (1.0 + 4.0 * tau0))
                else:
                    e0 = 6.0 * (math.pi ** 2) * a0
                beta_est = su2_2d_invert_plaquette_to_beta(1.0 - e0, self.beta_range)
            self.replay.add_positive(
                sample_id=f"su2_blob:{h}",
                payload={"L": self.lattice_sizes[0], "beta_bare": beta_est},
                priority=1.5,
            )
            ingested += 1
        return ingested

    def format_counterexample(self, row: CounterexampleRow) -> dict[str, Any] | None:
        if row.violation_code not in {
            "INVARIANT_DRIFT_EXCEEDED",
            "BOUNDARY_SQUARED_NONZERO",
            "RG_HIGH_DRIFT",
            "SU2_COARSE_MISMATCH",
        }:
            return None
        max_L = max(16, max(self.lattice_sizes))
        try:
            L_raw = int(row.witness.get("L", self.lattice_sizes[0]))
            beta_bad = float(row.witness.get("beta_bare", self.beta_range[0]))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(beta_bad):
            return None
        L_even = min(max_L, max(4, L_raw - (L_raw % 2)))
        return {
            "L": L_even,
            "beta_bare": float(np.clip(beta_bad, self.beta_range[0], self.beta_range[1])),
            "violation_code": row.violation_code,
        }

    def decode_positive_replay(self, sample: ReplaySample) -> SU2LatticeBatchSample:
        return self._build_sample(int(sample.payload["L"]), float(sample.payload["beta_bare"]))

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
    model = (layer or GaugeEquivariantSimplicialLayer(hidden_dim=16, base_rate=0.28)).to(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)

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

    # Exact post-training SU(2) gauge-equivariance audit & zero-shot OOD lattice transfer
    model.eval()
    with torch.no_grad():
        cplx_ood = generator.get_complex(ood_eval_L)
        ood_sample = generator._build_sample(ood_eval_L, beta=3.0, n_cfgs=12)
        _, ood_rel_err, ood_mc_floor = _eval_sample_loss(ood_sample)
        _, mean_smear_weight = model.step_with_mean_weight(cplx_ood, ood_sample.U_fine, dt=smear_dt)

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
    if checkpoint_store is not None:
        manifest = checkpoint_store.save(
            model,
            model_family=generator.model_family,
            producer_module="equivariant_gnn",
            step=steps,
            metrics={
                "initial_loss": loss_hist[0] if loss_hist else 0.0,
                "final_loss": loss_hist[-1] if loss_hist else 0.0,
                "train_rel_rg_err": last_rel_err,
                "ood_rel_rg_err": ood_rel_err,
                "mc_noise_floor_rel": mean_mc_floor,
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
        "mc_noise_floor_rel": mean_mc_floor,
        "gauge_equivariance_err": eq_err,
        "mean_smear_weight": mean_smear_weight,
        "manifest": manifest,
    }

# =============================================================================
# PART B: Multi-Code CSS / qLDPC Builders (Exact H_X H_Z^T == 0 & GF(2) Logicals)
# =============================================================================

@dataclass(frozen=True)
class CSSCodeBundle:
    name: str
    family: Literal["toric", "rotated_surface", "hgp_qldpc"]
    n: int
    k: int
    d_bound: int
    hx_csr: SparseMatrixCSR
    hz_csr: SparseMatrixCSR
    hz_dense: np.ndarray               # (m_z, n) int64 in {0, 1}
    logical_z_ops: np.ndarray          # (k, n)   int64 in {0, 1}, commutes with H_X
    # Padded index tensors for smooth vectorized syndrome & logical-coset losses
    chk_nbr_idx: torch.Tensor          # (m_z, max_chk_deg) long
    chk_nbr_mask: torch.Tensor         # (m_z, max_chk_deg) bool
    lz_nbr_idx: torch.Tensor           # (k, max_lz_wt) long
    lz_nbr_mask: torch.Tensor          # (k, max_lz_wt) bool

def _rref_gf2(M: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Exact Gauss-Jordan RREF over GF(2), returning (rref_mat, pivot_cols)."""
    A = (M.astype(np.int64) % 2).copy()
    n_rows, n_cols = A.shape
    pivots: list[int] = []
    r = 0
    for c in range(n_cols):
        if r >= n_rows:
            break
        piv_row = -1
        for i in range(r, n_rows):
            if A[i, c] == 1:
                piv_row = i
                break
        if piv_row == -1:
            continue
        if piv_row != r:
            A[[r, piv_row]] = A[[piv_row, r]]
        for i in range(n_rows):
            if i != r and A[i, c] == 1:
                A[i] ^= A[r]
        pivots.append(c)
        r += 1
    return A[: len(pivots)], pivots

def _reduce_logical_weights(logicals: np.ndarray, hz_dense: np.ndarray) -> np.ndarray:
    """
    Greedy stabilizer-row weight reduction over GF(2): XOR each logical Z operator
    with rows of H_Z whenever that strictly decreases its Hamming weight.
    Preserves the exact logical coset [L_Z] in ker(H_X) / rowspan(H_Z) while
    preventing exponential gradient vanishing in smooth coset losses.
    """
    if logicals.shape[0] == 0 or hz_dense.shape[0] == 0:
        return logicals
    reduced = logicals.copy()
    hz_rows = hz_dense.astype(np.int64) % 2
    n_hz = hz_rows.shape[0]
    for i in range(reduced.shape[0]):
        cur = reduced[i]
        cur_w = int(np.sum(cur))
        improved = True
        while improved:
            improved = False
            best_w = cur_w
            best_vec = cur
            for r in range(n_hz):
                cand = cur ^ hz_rows[r]
                w = int(np.sum(cand))
                if w < best_w:
                    best_w = w
                    best_vec = cand
            if best_w < cur_w:
                cur = best_vec
                cur_w = best_w
                improved = True
        # Pairwise 2-stabilizer reduction pass (reduces qLDPC logicals toward code distance d)
        if n_hz <= 64 and cur_w > 3:
            pair_improved = True
            while pair_improved and cur_w > 3:
                pair_improved = False
                best_w = cur_w
                best_vec = cur
                for r1 in range(n_hz):
                    v1 = cur ^ hz_rows[r1]
                    for r2 in range(r1 + 1, n_hz):
                        cand = v1 ^ hz_rows[r2]
                        w = int(np.sum(cand))
                        if w < best_w:
                            best_w = w
                            best_vec = cand
                if best_w < cur_w:
                    cur = best_vec
                    cur_w = best_w
                    pair_improved = True
        reduced[i] = cur

    # Invertible GF(2) basis reduction among logical rows (L_i <- L_i ^ L_j, j != i)
    # plus stabilizer re-reduction preserves exact coset span while driving HGP qLDPC
    # logical weights down toward minimum code distance d.
    n_log = reduced.shape[0]
    if n_log > 1:
        basis_improved = True
        while basis_improved:
            basis_improved = False
            for i in range(n_log):
                cur = reduced[i]
                cur_w = int(np.sum(cur))
                best_w = cur_w
                best_vec = cur
                for j in range(n_log):
                    if j == i:
                        continue
                    cand = cur ^ reduced[j]
                    w = int(np.sum(cand))
                    if w < best_w:
                        best_w = w
                        best_vec = cand
                for r in range(n_hz):
                    cand = cur ^ hz_rows[r]
                    w = int(np.sum(cand))
                    if w < best_w:
                        best_w = w
                        best_vec = cand
                if best_w < cur_w:
                    reduced[i] = best_vec
                    basis_improved = True
    return reduced


def _compute_css_logical_z_ops(hx_dense: np.ndarray, hz_dense: np.ndarray) -> np.ndarray:
    """
    Compute an exact low-weight basis of logical Z-operators L_Z in ker_GF2(H_X) / rowspan_GF2(H_Z).
    Guarantees H_X @ L_Z^T == 0 (mod 2) and linear independence modulo Z-stabilizers.
    """
    n = hx_dense.shape[1]
    rref_x, piv_x = _rref_gf2(hx_dense)
    piv_set = set(piv_x)
    free_cols = [c for c in range(n) if c not in piv_set]

    # Basis of ker_GF2(H_X)
    ker_vecs: list[np.ndarray] = []
    for f in free_cols:
        v = np.zeros(n, dtype=np.int64)
        v[f] = 1
        for r_idx, p_col in enumerate(piv_x):
            v[p_col] = rref_x[r_idx, f]
        ker_vecs.append(v)

    # Echelon table initialized from rowspan_GF2(H_Z)
    rref_z, piv_z = _rref_gf2(hz_dense)
    echelon: dict[int, np.ndarray] = {p: rref_z[i].copy() for i, p in enumerate(piv_z)}

    logicals: list[np.ndarray] = []
    for v in ker_vecs:
        cur = v.copy()
        for p_col in sorted(echelon.keys()):
            if cur[p_col] == 1:
                cur ^= echelon[p_col]
        nz = np.flatnonzero(cur)
        if nz.size > 0:
            lead = int(nz[0])
            echelon[lead] = cur.copy()
            logicals.append(cur)

    if not logicals:
        return np.zeros((0, n), dtype=np.int64)
    L_Z = _reduce_logical_weights(np.stack(logicals, axis=0), hz_dense)
    assert np.all((hx_dense @ L_Z.T) % 2 == 0), "Logical Z failed to commute with H_X!"
    return L_Z

def _pad_binary_rows(
    mat: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    supports = [np.flatnonzero(mat[r]).tolist() for r in range(mat.shape[0])]
    max_w = max((len(s) for s in supports), default=1)
    idx = np.zeros((mat.shape[0], max_w), dtype=np.int64)
    mask = np.zeros((mat.shape[0], max_w), dtype=bool)
    for r, sup in enumerate(supports):
        if sup:
            idx[r, : len(sup)] = sup
            mask[r, : len(sup)] = True
    return (
        torch.tensor(idx, dtype=torch.long, device=device),
        torch.tensor(mask, dtype=torch.bool, device=device),
    )

def _pack_css_bundle(
    name: str,
    family: Literal["toric", "rotated_surface", "hgp_qldpc"],
    hx_dense: np.ndarray,
    hz_dense: np.ndarray,
    d_bound: int,
    device: torch.device,
    *,
    logical_z_override: np.ndarray | None = None,
) -> CSSCodeBundle:
    hx_mod = hx_dense.astype(np.int64) % 2
    hz_mod = hz_dense.astype(np.int64) % 2
    assert np.all((hx_mod @ hz_mod.T) % 2 == 0), f"Code {name} violated H_X H_Z^T == 0 mod 2!"

    hx_entries = [(int(r), int(c), 1) for r, c in np.argwhere(hx_mod == 1)]
    hz_entries = [(int(r), int(c), 1) for r, c in np.argwhere(hz_mod == 1)]
    hx_csr = SparseMatrixCSR.from_coo(hx_mod.shape, hx_entries, field="GF2")
    hz_csr = SparseMatrixCSR.from_coo(hz_mod.shape, hz_entries, field="GF2")

    lz = logical_z_override if logical_z_override is not None else _compute_css_logical_z_ops(hx_mod, hz_mod)
    assert np.all((hx_mod @ lz.T) % 2 == 0)

    chk_idx, chk_mask = _pad_binary_rows(hz_mod, device)
    lz_idx, lz_mask = _pad_binary_rows(lz, device)

    return CSSCodeBundle(
        name=name,
        family=family,
        n=int(hz_mod.shape[1]),
        k=int(lz.shape[0]),
        d_bound=d_bound,
        hx_csr=hx_csr,
        hz_csr=hz_csr,
        hz_dense=hz_mod,
        logical_z_ops=lz.astype(np.int64) % 2,
        chk_nbr_idx=chk_idx,
        chk_nbr_mask=chk_mask,
        lz_nbr_idx=lz_idx,
        lz_nbr_mask=lz_mask,
    )

def build_toric_css_code(L: int, device: torch.device) -> CSSCodeBundle:
    cplx = TorusCellComplex2D(L, device=device)
    return _pack_css_bundle(
        name=f"toric_d{L}",
        family="toric",
        hx_dense=cplx.hx_gf2.to_dense_int(),
        hz_dense=cplx.hz_gf2.to_dense_int(),
        d_bound=L,
        device=device,
        logical_z_override=cplx.logical_z_ops,
    )

def build_rotated_surface_css_code(d: int, device: torch.device) -> CSSCodeBundle:
    """Exact [[d^2, 1, d]] rotated planar surface code for odd distance d >= 3."""
    if d < 3 or d % 2 == 0:
        raise ValueError(f"Rotated surface code requires odd d >= 3, got {d}.")
    n = d * d

    def qid(r: int, c: int) -> int:
        return r * d + c

    hx_rows: list[np.ndarray] = []
    hz_rows: list[np.ndarray] = []

    # Bulk weight-4 plaquettes
    for r in range(d - 1):
        for c in range(d - 1):
            row = np.zeros(n, dtype=np.int64)
            for rr, cc in ((r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)):
                row[qid(rr, cc)] = 1
            if (r + c) % 2 == 0:
                hz_rows.append(row)
            else:
                hx_rows.append(row)

    # Top (X, even c) & Bottom (X, odd c) weight-2 boundaries
    for c in range(0, d - 1, 2):
        row = np.zeros(n, dtype=np.int64)
        row[qid(0, c)] = row[qid(0, c + 1)] = 1
        hx_rows.append(row)
    for c in range(1, d - 1, 2):
        row = np.zeros(n, dtype=np.int64)
        row[qid(d - 1, c)] = row[qid(d - 1, c + 1)] = 1
        hx_rows.append(row)

    # Left (Z, odd r) & Right (Z, even r) weight-2 boundaries
    for r in range(1, d - 1, 2):
        row = np.zeros(n, dtype=np.int64)
        row[qid(r, 0)] = row[qid(r + 1, 0)] = 1
        hz_rows.append(row)
    for r in range(0, d - 1, 2):
        row = np.zeros(n, dtype=np.int64)
        row[qid(r, d - 1)] = row[qid(r + 1, d - 1)] = 1
        hz_rows.append(row)

    lz = np.zeros((1, n), dtype=np.int64)
    for c in range(d):
        lz[0, qid(0, c)] = 1

    return _pack_css_bundle(
        name=f"surface_d{d}",
        family="rotated_surface",
        hx_dense=np.stack(hx_rows, axis=0),
        hz_dense=np.stack(hz_rows, axis=0),
        d_bound=d,
        device=device,
        logical_z_override=lz,
    )

def build_hgp_qldpc_css_code(
    H1: np.ndarray,
    H2: np.ndarray,
    *,
    name: str,
    d_bound: int,
    device: torch.device,
) -> CSSCodeBundle:
    """
    Exact Tillich-Zemor Hypergraph Product (HGP) CSS qLDPC code:
      H_X = [ H1 (x) I_{n2}  |  I_{m1} (x) H2^T ]
      H_Z = [ I_{n1} (x) H2  |  H1^T (x) I_{m2} ]
    Guarantees H_X H_Z^T == 0 mod 2 with non-planar LDPC check connectivity.
    """
    m1, n1 = H1.shape
    m2, n2 = H2.shape
    hx = np.hstack([np.kron(H1, np.eye(n2, dtype=np.int64)), np.kron(np.eye(m1, dtype=np.int64), H2.T)]) % 2
    hz = np.hstack([np.kron(np.eye(n1, dtype=np.int64), H2), np.kron(H1.T, np.eye(m2, dtype=np.int64))]) % 2
    return _pack_css_bundle(
        name=name,
        family="hgp_qldpc",
        hx_dense=hx,
        hz_dense=hz,
        d_bound=d_bound,
        device=device,
    )

def build_default_qldpc_codes(device: torch.device) -> dict[str, CSSCodeBundle]:
    """Build two canonical HGP qLDPC codes: [[34, 4, 3]] and [[58, 16, 3]]."""
    # [5, 2, 3] constant-row-weight-3 classical parity-check matrix -> [[34, 4, 3]] weight-6 qLDPC
    H_5_2 = np.array([
        [1, 1, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [1, 0, 1, 0, 1],
    ], dtype=np.int64)
    # [7, 4, 3] cyclic Hamming parity-check matrix -> [[58, 16, 3]] weight-7 qLDPC
    H_7_4 = np.array([
        [1, 0, 1, 1, 1, 0, 0],
        [0, 1, 0, 1, 1, 1, 0],
        [0, 0, 1, 0, 1, 1, 1],
    ], dtype=np.int64)
    return {
        "hgp_34_4_3": build_hgp_qldpc_css_code(H_5_2, H_5_2, name="hgp_34_4_3", d_bound=3, device=device),
        "hgp_58_16_3": build_hgp_qldpc_css_code(H_7_4, H_7_4, name="hgp_58_16_3", d_bound=3, device=device),
    }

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

# =============================================================================
# Self-Test: SU(2) 2-Loop RG Training + Multi-Code CSS/qLDPC Zero-Shot OOD Transfer
# =============================================================================

if __name__ == "__main__":
    import tempfile

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with tempfile.TemporaryDirectory(prefix="gnn_train_gen_test_") as tmpdir:
        ckpt_store = ContentAddressedCheckpointStore(tmpdir)

        # --- Test 1: SU(2) Gauge-Equivariant Simplicial RG Training ---
        su2_gen = SU2LatticeRGGenerator(
            lattice_sizes=(4, 6), beta_range=(2.2, 3.8), configs_per_sample=6, mc_sweeps=30, seed=42, device=dev
        )
        su2_gen.ingest_feedback([
            CounterexampleRow(
                feedback_id=1, target_hash="d" * 64, target_producer="equivariant_gnn",
                violation_code="INVARIANT_DRIFT_EXCEEDED", witness={"L": 4, "beta_bare": 2.4},
            )
        ])
        rg_layer, rg_stats = train_gauge_equivariant_simplicial_rg(
            su2_gen, steps=24, batch_size=2, ood_eval_L=8, checkpoint_store=ckpt_store
        )
        assert rg_stats["gauge_equivariance_err"] < 1e-13, rg_stats["gauge_equivariance_err"]
        assert rg_stats["final_loss"] < rg_stats["initial_loss"] or rg_stats["train_rel_rg_err"] < 0.15
        man_su2 = rg_stats["manifest"]
        assert man_su2 is not None
        rg_reloaded = GaugeEquivariantSimplicialLayer(hidden_dim=16)
        ckpt_store.load_into(rg_reloaded, man_su2.checkpoint_hash, device=dev, verify_hash=True)
        print(
            f"[PASS] SU(2) Simplicial RG trained: loss {rg_stats['initial_loss']:.3e} -> {rg_stats['final_loss']:.3e}, "
            f"OOD(L=8) rel_rg_err={rg_stats['ood_rel_rg_err']:.2%}, "
            f"gauge_eq={rg_stats['gauge_equivariance_err']:.2e}, ckpt={man_su2.model_version_tag}"
        )

        # --- Test 2: Multi-Code CSS & qLDPC Exactness + Rare-Error Training + Zero-Shot OOD ---
        qec_gen = QECTannerTrainingGenerator(shots_per_batch=32, seed=7, device=dev)
        assert set(qec_gen.code_names) == {"toric_d4", "surface_d3", "surface_d5", "hgp_34_4_3"}
        assert qec_gen.codes["hgp_34_4_3"].n == 34 and qec_gen.codes["hgp_34_4_3"].k == 4

        qec_gen.ingest_feedback([
            CounterexampleRow(
                feedback_id=2, target_hash="e" * 64, target_producer="equivariant_gnn",
                violation_code="QEC_BP_STALLED_SYNDROME", witness={"code_name": "surface_d5", "p_phys": 0.05},
            )
        ])

        bp_net, qec_stats = train_equivariant_tanner_bp(
            qec_gen, n_iters=6, steps=30, codes_per_step=3, mine_every=10, checkpoint_store=ckpt_store
        )
        assert qec_stats["mined_stalled_syndromes"] > 0
        man_qec = qec_stats["manifest"]
        assert man_qec is not None
        bp_reloaded = EquivariantTannerNeuralBP(n_iters=6)
        ckpt_store.load_into(bp_reloaded, man_qec.checkpoint_hash, device=dev, verify_hash=True)

        # Verify exact post-training permutation equivariance on unseen [[58, 16, 3]] HGP qLDPC code
        qldpc58 = build_default_qldpc_codes(dev)["hgp_58_16_3"]
        assert qldpc58.n == 58 and qldpc58.k == 16
        rng = np.random.default_rng(99)
        p_c = rng.permutation(qldpc58.hz_dense.shape[0])
        p_v = rng.permutation(qldpc58.n)
        inv_c, inv_v = np.argsort(p_c), np.argsort(p_v)
        hz_perm_entries = [
            (int(p_c[r]), int(p_v[qldpc58.hz_csr.col_idx[idx]]), 1)
            for r in range(qldpc58.hz_csr.shape[0])
            for idx in range(qldpc58.hz_csr.row_ptr[r], qldpc58.hz_csr.row_ptr[r + 1])
        ]
        hz_perm = SparseMatrixCSR.from_coo(qldpc58.hz_csr.shape, hz_perm_entries, field="GF2")
        syn_t = torch.randint(0, 2, (4, qldpc58.hz_csr.shape[0]), dtype=torch.float64, device=dev)
        llr_t = torch.randn((4, qldpc58.n), dtype=torch.float64, device=dev) * 0.4 + 2.5
        with torch.no_grad():
            o1 = bp_reloaded(qldpc58.hz_csr, syn_t, llr_t)
            o2 = bp_reloaded(
                hz_perm,
                syn_t[:, torch.tensor(inv_c, device=dev)],
                llr_t[:, torch.tensor(inv_v, device=dev)],
            )
            perm_err = float(torch.max(torch.abs(o2 - o1[:, torch.tensor(inv_v, device=dev)])).item())
        assert perm_err < 1e-13, perm_err

        print(
            f"[PASS] Multi-Code QEC Tanner BP trained: loss {qec_stats['initial_loss']:.3f} -> "
            f"{qec_stats['final_loss']:.3f}, mined={qec_stats['mined_stalled_syndromes']}, "
            f"HGP-58 perm_eq={perm_err:.2e}, ckpt={man_qec.model_version_tag}"
        )
        for cname, m in qec_stats["ood_metrics"].items():
            print(
                f"       Zero-shot OOD {cname:12s} (p={m['p_phys']:.2f}): "
                f"LER={m['logical_error_rate']:.3f}, syn_clear={m['syndrome_clear_rate']:.3f}"
            )

