from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from intertwiner._contracts import CounterexampleRow
from intertwiner.off_blackboard_store import LocalArtifactStore
from intertwiner.training_generators_base import (
    BaseTrainingGenerator,
    ReplaySample,
)

from .counterexample_resolver import (
    extract_blob_counterexample_features,
    resolve_jet_blob_hash,
)
from .families import _FamilyGeneratorMixin
from .features import _estimate_fd_derivatives
from .models import (
    INVARIANT_FEATURE_DIM,
    MAX_AMBIENT_DIM,
    SINDyTrajectorySample,
    SystemFamily,
)

# =============================================================================
# 3. SINDyTrajectoryGenerator (Multi-Noise Physics + CEGAR Hard Negatives)
# =============================================================================

class SINDyTrajectoryGenerator(_FamilyGeneratorMixin, BaseTrainingGenerator[SINDyTrajectorySample]):
    """
    Generates multi-noise dynamical jet ensembles with exact ground-truth
    intrinsic dimension, exact invariants, and CEGAR hard negatives (including
    1-loop RG invariants evaluated on 2-loop gauge & coupled gauge-Yukawa flows).
    """

    def __init__(
        self,
        *,
        families: Sequence[SystemFamily] = (
            "duffing_2d",
            "euler_rigid_3d",
            "rossler_3d",
            "sm_rg_1loop_3d",
            "sm_rg_2loop_3d",
            "osc_incomm_4d",
            "henon_heiles_4d",
            "iso_anharm_6d",
            "coupled_sm_rg_1loop_7d",
            "coupled_sm_rg_2loop_7d",
        ),
        n_points: int = 96,
        noise_log_range: tuple[float, float] = (-4.5, -1.8),
        seed: int = 42,
        device: torch.device | None = None,
    ) -> None:
        super().__init__(
            model_family="jet_sindy_poincare",
            producer_modules=("jet_sindy", "rg_generator"),
            seed=seed,
        )
        self.families = tuple(families)
        self.n_points = n_points
        self.noise_log_range = noise_log_range
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _henon_heiles_ftle(
        q0: np.ndarray,
        p0: np.ndarray,
        t_burn: float = 40.0,
        t_meas: float = 60.0,
        dt: float = 0.05,
    ) -> float:
        """Fast post-transient finite-time maximal Lyapunov exponent via symplectic tangent propagation."""
        q = q0.copy()
        p = p0.copy()
        dq = np.array([1.0, 0.0], dtype=np.float64)
        dp = np.array([0.0, 0.0], dtype=np.float64)
        norm0 = math.sqrt(float(np.dot(dq, dq) + np.dot(dp, dp)))
        dq /= norm0
        dp /= norm0
        log_sum = 0.0
        n_burn = max(0, int(t_burn / dt))
        n_meas = max(1, int(t_meas / dt))
        renorm_every = 20

        def _grad_v(qv: np.ndarray) -> np.ndarray:
            return np.array([qv[0] + 2.0 * qv[0] * qv[1], qv[1] + qv[0] ** 2 - qv[1] ** 2], dtype=np.float64)

        def _hess_v_dot(qv: np.ndarray, dqv: np.ndarray) -> np.ndarray:
            h00 = 1.0 + 2.0 * qv[1]
            h01 = 2.0 * qv[0]
            h11 = 1.0 - 2.0 * qv[1]
            return np.array([h00 * dqv[0] + h01 * dqv[1], h01 * dqv[0] + h11 * dqv[1]], dtype=np.float64)

        a = -_grad_v(q)
        da = -_hess_v_dot(q, dq)
        for s in range(1, n_burn + n_meas + 1):
            p = p + 0.5 * dt * a
            dp = dp + 0.5 * dt * da
            q = q + dt * p
            dq = dq + dt * dp
            a = -_grad_v(q)
            da = -_hess_v_dot(q, dq)
            p = p + 0.5 * dt * a
            dp = dp + 0.5 * dt * da
            if s % renorm_every == 0:
                nrm = math.sqrt(float(np.dot(dq, dq) + np.dot(dp, dp)))
                if not math.isfinite(nrm) or nrm <= 1e-30:
                    return 0.0
                if s > n_burn:
                    log_sum += math.log(nrm)
                dq /= nrm
                dp /= nrm
        return log_sum / (n_meas * dt)

    def generate_family_sample(
        self,
        family: SystemFamily,
        *,
        noise_level: float | None = None,
    ) -> SINDyTrajectorySample:
        if noise_level is None:
            nl = 10.0 ** float(self.rng.uniform(*self.noise_log_range))
        else:
            nl = float(noise_level)
        return self._dispatch_family_sample(family, nl)

    def _add_noise(
        self,
        t: np.ndarray,
        X: np.ndarray,
        dX: np.ndarray,
        noise_level: float,
        *,
        relative: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Add measurement noise to X and estimate noisy time derivatives via 4th-order
        central finite differences (`_estimate_fd_derivatives`), faithfully capturing
        O(sigma / dt) derivative noise amplification rather than perturbing oracle dX.
        """
        if noise_level <= 0.0:
            return X.copy(), dX.copy()
        if relative:
            # Multiplicative heteroscedastic noise for strictly positive RG couplings
            scale_x = np.abs(X)
            X_n = np.maximum(X + noise_level * scale_x * self.rng.normal(size=X.shape), 1e-12)
        else:
            col_std = np.maximum(np.std(X, axis=0, keepdims=True), 1e-6)
            X_n = X + noise_level * col_std * self.rng.normal(size=X.shape)
        dX_n = _estimate_fd_derivatives(t, X_n)
        return X_n, dX_n

    def sample_synthetic(
        self, batch_size: int, *, difficulty: float | None = None
    ) -> list[SINDyTrajectorySample]:
        diff = self.curriculum.difficulty if difficulty is None else float(difficulty)
        lo_log, hi_log = self.noise_log_range
        # Ramp noise range upward with curriculum difficulty
        eff_hi = lo_log + (hi_log - lo_log) * (0.4 + 0.6 * diff)
        out: list[SINDyTrajectorySample] = []

        # Stratify batch across:
        #   - 1-loop exact RG & 2-loop CEGAR hard-negative RG (balanced 1:1 so is_laurent is unbiased)
        #   - d_int=2 and d_int=3 families (preventing d_int=1 class collapse)
        one_loop_fams = [f for f in self.families if "1loop" in f]
        two_loop_fams = [f for f in self.families if "2loop" in f]
        dim2_fams = [f for f in self.families if f in {"rossler_3d", "lorenz_3d", "osc_incomm_4d", "iso_anharm_6d"}]
        dim3_fams = [f for f in self.families if f in {"henon_heiles_4d", "osc_incomm_6d"}]

        chosen: list[SystemFamily] = []
        n_rg_each = max(1, int(round(0.18 * batch_size)))
        if two_loop_fams:
            for i in range(min(n_rg_each, batch_size)):
                chosen.append(two_loop_fams[(i + int(self.rng.integers(0, len(two_loop_fams)))) % len(two_loop_fams)])
        if one_loop_fams and len(chosen) < batch_size:
            for i in range(min(n_rg_each, batch_size - len(chosen))):
                chosen.append(one_loop_fams[(i + int(self.rng.integers(0, len(one_loop_fams)))) % len(one_loop_fams)])
        if dim3_fams and len(chosen) < batch_size:
            n_d3 = max(1, int(round(0.20 * batch_size)))
            for i in range(min(n_d3, batch_size - len(chosen))):
                chosen.append(dim3_fams[(i + int(self.rng.integers(0, len(dim3_fams)))) % len(dim3_fams)])
        if dim2_fams and len(chosen) < batch_size:
            n_d2 = max(1, int(round(0.25 * batch_size)))
            for i in range(min(n_d2, batch_size - len(chosen))):
                chosen.append(dim2_fams[(i + int(self.rng.integers(0, len(dim2_fams)))) % len(dim2_fams)])
        while len(chosen) < batch_size:
            chosen.append(self.families[int(self.rng.integers(0, len(self.families)))])

        hi_noise_hi = min(hi_log, max(eff_hi, -2.0))
        hi_noise_lo = min(hi_noise_hi, max(lo_log, -2.7))
        for idx_c, fam in enumerate(chosen):
            if ("1loop" in fam or "2loop" in fam) and (idx_c % 2 == 0) and hi_noise_lo < hi_noise_hi:
                nl = 10.0 ** float(self.rng.uniform(hi_noise_lo, hi_noise_hi))
            else:
                nl = 10.0 ** float(self.rng.uniform(lo_log, eff_hi))
            out.append(self.generate_family_sample(fam, noise_level=nl))
        return out

    def ingest_verified_blobs(self, blob_store: LocalArtifactStore, *, limit: int = 32) -> int:
        """Load stored JET_TRAJECTORY_ENSEMBLE Parquet/NPZ blobs into positive replay."""
        preferred_sm_syms = ("a_1", "a_2", "a_3", "a_lam", "a_t", "a_b", "a_tau", "a_nu")
        ingested = 0
        for h in blob_store.list_blob_hashes():
            if ingested >= limit:
                break
            rec = blob_store.get_record(h)
            if rec.blob_kind != "JET_TRAJECTORY_ENSEMBLE":
                continue
            trajs = blob_store.load_jet_trajectories(h, verify_hash=True)
            if not trajs:
                continue
            for seg_idx, traj in enumerate(trajs):
                if ingested >= limit:
                    break
                if len(traj) < 12:
                    continue
                all_syms = sorted(traj[0].jets.keys())
                if len(all_syms) > MAX_AMBIENT_DIM:
                    proj = [k for k in preferred_sm_syms if k in all_syms]
                    if len(proj) < 2 or len(proj) > MAX_AMBIENT_DIM:
                        continue
                    syms = proj
                else:
                    syms = all_syms
                t = np.array([s.scale_log_mu for s in traj], dtype=np.float64)
                X = np.array([[s.jets[k][0] for k in syms] for s in traj], dtype=np.float64)
                dX = np.array(
                    [[s.jets[k][1] if len(s.jets[k]) > 1 else 0.0 for k in syms] for s in traj],
                    dtype=np.float64,
                )
                if not (np.all(np.isfinite(X)) and np.all(np.isfinite(dX))):
                    continue
                raw_dim_val = rec.metadata.get("true_intrinsic_dim")
                true_dim = (
                    max(1, min(len(syms), int(raw_dim_val)))
                    if isinstance(raw_dim_val, (int, float)) and not isinstance(raw_dim_val, bool)
                    else 0
                )
                self.replay.add_positive(
                    sample_id=f"jet_blob:{h}:s{seg_idx}" if len(trajs) > 1 else f"jet_blob:{h}",
                    payload={
                        "system_family": "blob_rg_replay",
                        "symbol_names": syms,
                        "true_intrinsic_dim": true_dim,
                        "t_grid": t.tolist(),
                        "X": X.tolist(),
                        "dX": dX.tolist(),
                    },
                    priority=1.5,
                )
                ingested += 1
        return ingested

    def format_counterexample(self, row: CounterexampleRow) -> dict[str, Any] | None:
        """
        Translate PostgreSQL counterexample_feedback witnesses (INVARIANT_DRIFT_EXCEEDED,
        LEAN4_PROOF_REJECTED, JACOBI_IDENTITY_FAILED) into concrete CEGAR hard negatives.
        """
        if row.violation_code not in {
            "INVARIANT_DRIFT_EXCEEDED",
            "LEAN4_PROOF_REJECTED",
            "JACOBI_IDENTITY_FAILED",
            "SINDY_SPURIOUS_TERM",
        }:
            return None

        # If caller attached explicit precomputed invariant features, preserve them verbatim
        if "invariant_features" in row.witness:
            try:
                feat_arr = np.asarray(row.witness["invariant_features"], dtype=np.float64)
            except (TypeError, ValueError):
                return None
            if feat_arr.ndim != 1 or feat_arr.shape[0] != INVARIANT_FEATURE_DIM:
                return None
            if not np.all(np.isfinite(feat_arr)):
                return None
            return {
                "violation_code": row.violation_code,
                "invariant_features": feat_arr.tolist(),
                "cegar_tag": f"pg_{row.violation_code.lower()}",
                "replay_source": "witness",
            }

        # Do not poison inv_head with unrelated Lie-bracket JACOBI_IDENTITY_FAILED rows
        if row.violation_code == "JACOBI_IDENTITY_FAILED":
            return None

        # Violation-guided synthetic augmentation when witness omitted invariant_features
        fam: SystemFamily = "coupled_sm_rg_2loop_7d"
        s = self.generate_family_sample(fam, noise_level=1e-4)
        neg_item = next((it for it in s.invariant_items if not it.is_exact), s.invariant_items[0])
        return {
            "violation_code": row.violation_code,
            "invariant_features": neg_item.features.tolist(),
            "cegar_tag": f"pg_{row.violation_code.lower()}",
            "replay_source": "synthetic_violation_augmentation",
        }

    def format_counterexample_with_store(
        self,
        row: CounterexampleRow,
        blob_store: LocalArtifactStore | None = None,
    ) -> dict[str, Any] | None:
        """
        Resolve refuted JET_TRAJECTORY_ENSEMBLE blobs by `target_hash` / `source_complex_hash`
        before falling back to synthetic violation augmentation.
        """
        if row.violation_code not in {
            "INVARIANT_DRIFT_EXCEEDED",
            "LEAN4_PROOF_REJECTED",
            "JACOBI_IDENTITY_FAILED",
            "SINDY_SPURIOUS_TERM",
        }:
            return None
        if "invariant_features" in row.witness:
            return self.format_counterexample(row)
        if row.violation_code == "JACOBI_IDENTITY_FAILED":
            return None

        if blob_store is not None:
            matched_hash = resolve_jet_blob_hash(row, blob_store)
            if matched_hash is not None:
                try:
                    trajs = blob_store.load_jet_trajectories(matched_hash, verify_hash=True)
                except (ValueError, OSError):
                    trajs = []
                if trajs:
                    feats = extract_blob_counterexample_features(trajs, row.witness)
                    if feats is not None:
                        return {
                            "violation_code": row.violation_code,
                            "invariant_features": feats.tolist(),
                            "cegar_tag": f"pg_blob_{row.violation_code.lower()}",
                            "replay_source": "blob_store",
                            "blob_hash": matched_hash,
                        }
        return self.format_counterexample(row)

    def decode_positive_replay(self, sample: ReplaySample) -> SINDyTrajectorySample:
        p = sample.payload
        t = np.asarray(p["t_grid"], dtype=np.float64)
        X = np.asarray(p["X"], dtype=np.float64)
        dX = np.asarray(p["dX"], dtype=np.float64)
        return SINDyTrajectorySample(
            system_family=str(p["system_family"]),
            ambient_dim=X.shape[1],
            true_intrinsic_dim=int(p.get("true_intrinsic_dim", 0)),
            symbol_names=tuple(p["symbol_names"]),
            t_grid=t,
            X_clean=X,
            dX_clean=dX,
            X_noisy=X,
            dX_noisy=dX,
            noise_level=0.0,
            invariant_items=(),
            term_items=(),
        )
