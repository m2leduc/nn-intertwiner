from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.special import ive

from intertwiner._contracts import CounterexampleRow
from intertwiner.equivariant_simplicial_gnn import (
    TorusCellComplex2D,
    coarse_grain_su2_2x2,
    compute_edge_staples,
    compute_plaquette_holonomies,
    compute_rect_wilson_loops,
    quat_exp_imag,
    quat_inv,
    quat_mul,
    quat_normalize,
    sample_su2_wilson_ensemble,
)
from intertwiner.off_blackboard_store import LocalArtifactStore
from intertwiner.training_generators_base import (
    BaseTrainingGenerator,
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


def estimate_integrated_autocorr(series: np.ndarray, *, max_lag: int = 16) -> float:
    """Estimate Madras-Sokal integrated autocorrelation time tau_int >= 0.5 for a 1D MC series."""
    x = np.asarray(series, dtype=np.float64).ravel()
    n = int(x.size)
    if n < 4:
        return 0.5
    xc = x - float(np.mean(x))
    var = float(np.dot(xc, xc))
    if var <= 1e-30:
        return 0.5
    tau_int = 0.5
    for lag in range(1, min(max_lag, n // 2) + 1):
        rho = float(np.dot(xc[:-lag], xc[lag:])) / var
        if rho <= 0.0:
            break
        tau_int += rho
    return float(max(0.5, tau_int))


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
            raw_l = rec.metadata.get("L", rec.metadata.get("lattice_size"))
            if isinstance(raw_l, (int, float)) and int(raw_l) >= 4 and int(raw_l) % 2 == 0:
                blob_l = int(raw_l)
            else:
                blob_l = self.lattice_sizes[0]
            self.replay.add_positive(
                sample_id=f"su2_blob:{h}",
                payload={"L": blob_l, "beta_bare": beta_est},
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
