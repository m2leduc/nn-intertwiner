from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import torch

from intertwiner.blackboard_controller import CounterexampleRow
from intertwiner.off_blackboard_store import LocalArtifactStore
from intertwiner.training_generators_base import (
    BaseTrainingGenerator,
    ReplaySample,
)

from .features import _estimate_fd_derivatives, _eval_invariant_item, build_sindy_term_items
from .models import (
    _SM_B1,
    _SM_B2,
    INVARIANT_FEATURE_DIM,
    MAX_AMBIENT_DIM,
    CandidateInvariantTrainingItem,
    SINDyTermTrainingItem,
    SINDyTrajectorySample,
    SystemFamily,
    _coupled_sm_7d_rhs,
    _rk4_integrate,
    _verlet_integrate,
)

# =============================================================================
# 3. SINDyTrajectoryGenerator (Multi-Noise Physics + CEGAR Hard Negatives)
# =============================================================================

class SINDyTrajectoryGenerator(BaseTrainingGenerator[SINDyTrajectorySample]):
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
        rng = self.rng
        n_pts = self.n_points
        if noise_level is None:
            nl = 10.0 ** float(rng.uniform(*self.noise_log_range))
        else:
            nl = float(noise_level)

        inv_items: list[CandidateInvariantTrainingItem] = []
        term_items: tuple[SINDyTermTrainingItem, ...] = ()
        syms: tuple[str, ...]

        if family == "duffing_2d":
            eps_d = float(rng.uniform(0.15, 0.8))
            q0 = np.array([float(rng.uniform(0.6, 1.4))], dtype=np.float64)
            p0 = np.array([float(rng.uniform(-0.8, 0.8))], dtype=np.float64)
            t, X, dX = _verlet_integrate(
                lambda q: np.array([q[0] + eps_d * (q[0] ** 3)], dtype=np.float64),
                q0,
                p0,
                (0.0, 14.0),
                n_pts,
            )
            syms = ("q", "p")
            d_int = 1
            X_n, dX_n = self._add_noise(t, X, dX, nl)
            # Exact Duffing Hamiltonian (balanced complexity_nodes so it cannot leak exactness)
            inv_items.append(_eval_invariant_item(
                "H_duffing", True, "exact_hamiltonian",
                lambda A: 0.5 * A[:, 1] ** 2 + 0.5 * A[:, 0] ** 2 + 0.25 * eps_d * A[:, 0] ** 4,
                lambda A: np.column_stack([A[:, 0] + eps_d * A[:, 0] ** 3, A[:, 1]]),
                X_n, dX_n, t, complexity_nodes=10,
            ))
            # CEGAR hard negative: harmonic truncation H_harm (missing quartic term)
            inv_items.append(_eval_invariant_item(
                "H_harm_approx", False, "cegar_harmonic_approx",
                lambda A: 0.5 * A[:, 1] ** 2 + 0.5 * A[:, 0] ** 2,
                lambda A: np.column_stack([A[:, 0], A[:, 1]]),
                X_n, dX_n, t, complexity_nodes=10,
            ))

        elif family == "lotka_volterra_2d":
            # Held-out unseen 2D conservative system with degree-1 & degree-2 terms
            alpha_lv, beta_lv, delta_lv, gamma_lv = 1.1, 0.4, 0.2, 0.8
            x0 = np.array([float(rng.uniform(1.2, 3.0)), float(rng.uniform(1.2, 3.0))], dtype=np.float64)
            t, X, dX = _rk4_integrate(
                lambda x: np.array(
                    [alpha_lv * x[0] - beta_lv * x[0] * x[1], delta_lv * x[0] * x[1] - gamma_lv * x[1]],
                    dtype=np.float64,
                ),
                x0,
                (0.0, 20.0),
                n_pts,
            )
            syms = ("u", "v")
            d_int = 1
            X_n, dX_n = self._add_noise(t, X, dX, nl, relative=True)
            inv_items.append(_eval_invariant_item(
                "H_lotka_volterra", True, "exact_first_integral",
                lambda A: delta_lv * A[:, 0] - gamma_lv * np.log(np.maximum(A[:, 0], 1e-12))
                          + beta_lv * A[:, 1] - alpha_lv * np.log(np.maximum(A[:, 1], 1e-12)),
                lambda A: np.column_stack([
                    delta_lv - gamma_lv / np.maximum(A[:, 0], 1e-12),
                    beta_lv - alpha_lv / np.maximum(A[:, 1], 1e-12),
                ]),
                X_n, dX_n, t, complexity_nodes=10,
            ))
            inv_items.append(_eval_invariant_item(
                "H_lv_quadratic_neg", False, "cegar_approx_integral",
                lambda A: 0.5 * (A[:, 0] ** 2 + A[:, 1] ** 2),
                lambda A: A,
                X_n, dX_n, t, complexity_nodes=10,
            ))
            # Lib for D=2: 0:1, 1:u, 2:v, 3:u^2, 4:uv, 5:v^2 -> u'=a*u-b*uv, v'=d*uv-g*v
            term_items = build_sindy_term_items(X_n, dX_n, [(0, 1), (0, 4), (1, 2), (1, 4)], rng=rng)

        elif family == "euler_rigid_3d":
            I1, I2, I3 = 1.0, 2.0, 3.5
            invI = np.array([1.0 / I1, 1.0 / I2, 1.0 / I3], dtype=np.float64)
            x0 = rng.uniform(0.4, 1.3, size=3) * rng.choice([-1.0, 1.0], size=3)
            t, X, dX = _rk4_integrate(lambda x: np.cross(x, invI * x), x0, (0.0, 18.0), n_pts)
            syms = ("L1", "L2", "L3")
            d_int = 1
            X_n, dX_n = self._add_noise(t, X, dX, nl)
            # Exact Casimir & energy
            inv_items.append(_eval_invariant_item(
                "C_casimir", True, "exact_casimir",
                lambda A: np.sum(A * A, axis=-1),
                lambda A: 2.0 * A,
                X_n, dX_n, t, complexity_nodes=10,
            ))
            inv_items.append(_eval_invariant_item(
                "H_euler", True, "exact_hamiltonian",
                lambda A: 0.5 * np.sum(invI * A * A, axis=-1),
                lambda A: invI * A,
                X_n, dX_n, t, complexity_nodes=10,
            ))
            # CEGAR negative: misweighted inertia quadratic (non-conserved)
            bad_w = np.array([1.0 / I1, 1.15 / I2, 0.90 / I3], dtype=np.float64)
            inv_items.append(_eval_invariant_item(
                "H_perturbed_inertia", False, "cegar_perturbed_metric",
                lambda A: 0.5 * np.sum(bad_w * A * A, axis=-1),
                lambda A: bad_w * A,
                X_n, dX_n, t, complexity_nodes=10,
            ))
            # True SINDy degree-2 terms: L1'=c*L2*L3 (lib idx 8), L2'=c*L1*L3 (idx 6), L3'=c*L1*L2 (idx 5)
            # Lib for D=3: 0:1, 1:L1, 2:L2, 3:L3, 4:L1^2, 5:L1L2, 6:L1L3, 7:L2^2, 8:L2L3, 9:L3^2
            term_items = build_sindy_term_items(X_n, dX_n, [(0, 8), (1, 6), (2, 5)], rng=rng)

        elif family == "rossler_3d":
            # Chaotic 3D Rossler attractor (d_int = 2 at D = 3, breaking D->d_int shortcut!)
            # Contains true degree-0 (b), degree-1 (-y, -z, x, a*y, -c*z), AND degree-2 (x*z) terms!
            a_r, b_r, c_r = 0.2, 0.2, 5.7
            x0 = np.array(
                [float(rng.uniform(-2.0, 2.0)), float(rng.uniform(-2.0, 2.0)), float(rng.uniform(0.1, 1.0))],
                dtype=np.float64,
            )
            def _rossler_rhs(x: np.ndarray) -> np.ndarray:
                return np.array([-x[1] - x[2], x[0] + a_r * x[1], b_r + x[2] * (x[0] - c_r)], dtype=np.float64)

            # Burn-in onto attractor before sampling
            _, X_burn, _ = _rk4_integrate(_rossler_rhs, x0, (0.0, 40.0), 64, substeps=8)
            t, X, dX = _rk4_integrate(_rossler_rhs, X_burn[-1], (0.0, 26.0), n_pts, substeps=12)
            syms = ("x", "y", "z")
            d_int = 2
            X_n, dX_n = self._add_noise(t, X, dX, nl)
            # Dissipative attractor: quadratic energy is NOT conserved
            inv_items.append(_eval_invariant_item(
                "E_rossler_nonconserved", False, "cegar_dissipative",
                lambda A: 0.5 * np.sum(A * A, axis=-1),
                lambda A: A,
                X_n, dX_n, t, complexity_nodes=10,
            ))
            # Lib for D=3: 0:1, 1:x, 2:y, 3:z, 4:x^2, 5:xy, 6:xz, 7:y^2, 8:yz, 9:z^2
            # x' = -y - z -> (0,2), (0,3); y' = x + a*y -> (1,1), (1,2); z' = b - c*z + xz -> (2,0), (2,3), (2,6)
            term_items = build_sindy_term_items(
                X_n, dX_n, [(0, 2), (0, 3), (1, 1), (1, 2), (2, 0), (2, 3), (2, 6)], rng=rng
            )

        elif family == "lorenz_3d":
            # Held-out unseen 3D Lorenz attractor (d_int = 2 at D = 3, degree-1 & degree-2 terms)
            sigma_l, rho_l, beta_l = 10.0, 28.0, 8.0 / 3.0
            x0 = np.array(
                [float(rng.uniform(-5.0, 5.0)), float(rng.uniform(-5.0, 5.0)), float(rng.uniform(15.0, 30.0))],
                dtype=np.float64,
            )
            def _lorenz_rhs(x: np.ndarray) -> np.ndarray:
                return np.array(
                    [sigma_l * (x[1] - x[0]), x[0] * (rho_l - x[2]) - x[1], x[0] * x[1] - beta_l * x[2]],
                    dtype=np.float64,
                )

            _, X_burn, _ = _rk4_integrate(_lorenz_rhs, x0, (0.0, 10.0), 64, substeps=12)
            t, X, dX = _rk4_integrate(_lorenz_rhs, X_burn[-1], (0.0, 25.0), n_pts, substeps=16)
            syms = ("x", "y", "z")
            d_int = 2
            X_n, dX_n = self._add_noise(t, X, dX, nl)
            inv_items.append(_eval_invariant_item(
                "E_lorenz_nonconserved", False, "cegar_dissipative",
                lambda A: 0.5 * np.sum(A * A, axis=-1),
                lambda A: A,
                X_n, dX_n, t, complexity_nodes=10,
            ))
            # Lib for D=3: x'=s(y-x)->(0,1),(0,2); y'=rho*x-y-xz->(1,1),(1,2),(1,6); z'=xy-b*z->(2,3),(2,5)
            term_items = build_sindy_term_items(
                X_n, dX_n, [(0, 1), (0, 2), (1, 1), (1, 2), (1, 6), (2, 3), (2, 5)], rng=rng
            )

        elif family in ("sm_rg_1loop_3d", "sm_rg_2loop_3d"):
            is_2l = (family == "sm_rg_2loop_3d")
            x0 = np.array([
                rng.uniform(0.0012, 0.0022),
                rng.uniform(0.0020, 0.0036),
                rng.uniform(0.0030, 0.0075),
            ], dtype=np.float64)
            def _rhs_rg(x: np.ndarray) -> np.ndarray:
                if not is_2l:
                    return 2.0 * _SM_B1 * (x * x)
                return 2.0 * (x * x) * (_SM_B1 + _SM_B2 @ x)

            # Integrate across 10 decades in mu (t = ln(mu))
            t, X, dX = _rk4_integrate(_rhs_rg, x0, (math.log(1e3), math.log(1e15)), n_pts)
            syms = ("a_1", "a_2", "a_3")
            d_int = 1
            X_n, dX_n = self._add_noise(t, X, dX, nl, relative=True)

            # 1-loop Laurent invariants: EXACT on 1-loop flow, CEGAR HARD NEGATIVES on 2-loop flow!
            r32 = _SM_B1[2] / _SM_B1[1]  # 42 / 19
            r31 = _SM_B1[2] / _SM_B1[0]  # -70 / 41
            tag = "cegar_1loop_on_2loop" if is_2l else "exact_laurent_1loop"
            inv_items.append(_eval_invariant_item(
                "rg_inv_32", (not is_2l), tag,
                lambda A: (1.0 / A[:, 2]) - r32 * (1.0 / A[:, 1]),
                lambda A: np.column_stack([np.zeros(len(A)), r32 / (A[:, 1] ** 2), -1.0 / (A[:, 2] ** 2)]),
                X_n, dX_n, t, complexity_nodes=7, is_laurent=True,
            ))
            inv_items.append(_eval_invariant_item(
                "rg_inv_31", (not is_2l), tag,
                lambda A: (1.0 / A[:, 2]) - r31 * (1.0 / A[:, 0]),
                lambda A: np.column_stack([r31 / (A[:, 0] ** 2), np.zeros(len(A)), -1.0 / (A[:, 2] ** 2)]),
                X_n, dX_n, t, complexity_nodes=7, is_laurent=True,
            ))
            if not is_2l:
                # Spurious linear combination negative on 1-loop
                inv_items.append(_eval_invariant_item(
                    "rg_spurious_sum", False, "cegar_spurious_rg",
                    lambda A: (1.0 / A[:, 2]) + (1.0 / A[:, 1]),
                    lambda A: np.column_stack([np.zeros(len(A)), -1.0 / (A[:, 1] ** 2), -1.0 / (A[:, 2] ** 2)]),
                    X_n, dX_n, t, complexity_nodes=7, is_laurent=True,
                ))
                # Lib for D=3: a1^2=4, a2^2=7, a3^2=9
                term_items = build_sindy_term_items(X_n, dX_n, [(0, 4), (1, 7), (2, 9)], rng=rng)
            else:
                # Degree-3 2-loop SM gauge terms for D=3 (12 nonzero monomials: a_i^2 and a_i^2 a_j)
                term_items = build_sindy_term_items(
                    X_n,
                    dX_n,
                    [(0, 4), (0, 10), (0, 11), (0, 12), (1, 7), (1, 13), (1, 16), (1, 17), (2, 9), (2, 15), (2, 18), (2, 19)],
                    max_degree=3,
                    rng=rng,
                )

        elif family == "osc_incomm_4d":
            w1, w2 = 1.0, math.sqrt(2.0)
            q0 = rng.uniform(0.5, 1.3, size=2) * rng.choice([-1.0, 1.0], size=2)
            p0 = rng.uniform(0.5, 1.3, size=2) * rng.choice([-1.0, 1.0], size=2)
            t, X, dX = _verlet_integrate(
                lambda q: np.array([(w1 ** 2) * q[0], (w2 ** 2) * q[1]], dtype=np.float64),
                q0,
                p0,
                (0.0, 35.0),
                n_pts,
            )
            syms = ("q1", "q2", "p1", "p2")
            d_int = 2
            X_n, dX_n = self._add_noise(t, X, dX, nl)
            inv_items.append(_eval_invariant_item(
                "H1_osc", True, "exact_hamiltonian",
                lambda A: 0.5 * (A[:, 2] ** 2 + (w1 ** 2) * A[:, 0] ** 2),
                lambda A: np.column_stack([(w1 ** 2) * A[:, 0], np.zeros(len(A)), A[:, 2], np.zeros(len(A))]),
                X_n, dX_n, t, complexity_nodes=8,
            ))
            inv_items.append(_eval_invariant_item(
                "H2_osc", True, "exact_hamiltonian",
                lambda A: 0.5 * (A[:, 3] ** 2 + (w2 ** 2) * A[:, 1] ** 2),
                lambda A: np.column_stack([np.zeros(len(A)), (w2 ** 2) * A[:, 1], np.zeros(len(A)), A[:, 3]]),
                X_n, dX_n, t, complexity_nodes=8,
            ))
            # Negative: cross-axis angular momentum is NOT conserved when w1 != w2
            inv_items.append(_eval_invariant_item(
                "J_broken_aniso", False, "cegar_broken_symmetry",
                lambda A: A[:, 0] * A[:, 3] - A[:, 1] * A[:, 2],
                lambda A: np.column_stack([A[:, 3], -A[:, 2], -A[:, 1], A[:, 0]]),
                X_n, dX_n, t, complexity_nodes=8,
            ))
            # Pure degree-1 SINDy support for D=4 (lib: 0:1, 1:q1, 2:q2, 3:p1, 4:p2, ...)
            term_items = build_sindy_term_items(X_n, dX_n, [(0, 3), (1, 4), (2, 1), (3, 2)], rng=rng)

        elif family == "henon_heiles_4d":
            # Verified chaotic regime near escape energy E in [0.145, 0.162] < 1/6:
            # confirm positive finite-time Lyapunov exponent (rejecting regular 2D KAM tori)
            # and integrate with symplectic Verlet over T=120 so the 3D energy shell is sampled.
            def _hh_grad_v(q: np.ndarray) -> np.ndarray:
                return np.array([q[0] + 2.0 * q[0] * q[1], q[1] + q[0] ** 2 - q[1] ** 2], dtype=np.float64)

            best_ic: tuple[np.ndarray, np.ndarray] | None = None
            best_ftle = -1.0
            for _attempt in range(16):
                q1 = float(rng.uniform(-0.25, 0.25))
                q2 = float(rng.uniform(-0.25, 0.35))
                V = 0.5 * (q1 * q1 + q2 * q2) + q1 * q1 * q2 - (q2 ** 3) / 3.0
                if V >= 0.140:
                    continue
                E_tgt = float(rng.uniform(max(V + 0.02, 0.148), 0.163))
                p_mag = math.sqrt(max(2.0 * (E_tgt - V), 1e-4))
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                q_cand = np.array([q1, q2], dtype=np.float64)
                p_cand = np.array([p_mag * math.cos(ang), p_mag * math.sin(ang)], dtype=np.float64)
                ftle = self._henon_heiles_ftle(q_cand, p_cand, t_burn=40.0, t_meas=60.0, dt=0.05)
                if ftle > best_ftle:
                    best_ftle = ftle
                    best_ic = (q_cand, p_cand)
                if ftle >= 0.045:
                    break
            assert best_ic is not None
            q0_hh, p0_hh = best_ic
            # Dense sampling on (0, 80) resolves the 3D chaotic energy shell for local kNN PCA
            n_pts_hh = max(192, n_pts)
            t, X, dX = _verlet_integrate(_hh_grad_v, q0_hh, p0_hh, (0.0, 80.0), n_pts_hh, substeps=12)
            syms = ("q1", "q2", "p1", "p2")
            d_int = 3
            X_n, dX_n = self._add_noise(t, X, dX, nl)

            # Use FD-resolved (0, 18) window for BOTH invariant_items and term_items
            n_pts_short = max(96, n_pts)
            t_s, X_s, dX_s = _verlet_integrate(_hh_grad_v, q0_hh, p0_hh, (0.0, 18.0), n_pts_short, substeps=12)
            X_sn, dX_sn = self._add_noise(t_s, X_s, dX_s, nl)
            inv_items.append(_eval_invariant_item(
                "H_henon_heiles", True, "exact_hamiltonian",
                lambda A: 0.5 * (A[:, 2] ** 2 + A[:, 3] ** 2 + A[:, 0] ** 2 + A[:, 1] ** 2)
                          + A[:, 0] ** 2 * A[:, 1] - (A[:, 1] ** 3) / 3.0,
                lambda A: np.column_stack([
                    A[:, 0] + 2.0 * A[:, 0] * A[:, 1],
                    A[:, 1] + A[:, 0] ** 2 - A[:, 1] ** 2,
                    A[:, 2],
                    A[:, 3],
                ]),
                X_sn, dX_sn, t_s, complexity_nodes=12,
            ))
            # CEGAR hard negative: uncoupled H_1
            inv_items.append(_eval_invariant_item(
                "H1_adiabatic_hh", False, "cegar_adiabatic_hh",
                lambda A: 0.5 * (A[:, 2] ** 2 + A[:, 0] ** 2),
                lambda A: np.column_stack([A[:, 0], np.zeros(len(A)), A[:, 2], np.zeros(len(A))]),
                X_sn, dX_sn, t_s, complexity_nodes=12,
            ))
            # Degree-1 + degree-2 SINDy support for D=4:
            # Lib: 0:1, 1:q1, 2:q2, 3:p1, 4:p2, 5:q1^2, 6:q1q2, 7:q1p1, 8:q1p2, 9:q2^2, ...
            # q1'=p1 (0,3); q2'=p2 (1,4); p1'=-q1-2q1q2 (2,1),(2,6); p2'=-q2-q1^2+q2^2 (3,2),(3,5),(3,9)
            term_items = build_sindy_term_items(
                X_sn, dX_sn, [(0, 3), (1, 4), (2, 1), (2, 6), (3, 2), (3, 5), (3, 9)], rng=rng
            )

        elif family == "iso_anharm_6d":
            # 6D isotropic anharmonic oscillator: H, J1, J2, J3 conserved => true d_int = 2
            q0 = rng.uniform(0.4, 1.0, size=3) * rng.choice([-1.0, 1.0], size=3)
            p0 = rng.uniform(0.4, 1.0, size=3) * rng.choice([-1.0, 1.0], size=3)
            t, X, dX = _verlet_integrate(
                lambda q: (1.0 + float(np.dot(q, q))) * q,
                q0,
                p0,
                (0.0, 18.0),
                n_pts,
            )
            syms = ("q1", "q2", "q3", "p1", "p2", "p3")
            d_int = 2
            X_n, dX_n = self._add_noise(t, X, dX, nl)
            inv_items.append(_eval_invariant_item(
                "J1_so3", True, "exact_so3_angular_momentum",
                lambda A: A[:, 1] * A[:, 5] - A[:, 2] * A[:, 4],
                lambda A: np.column_stack([np.zeros(len(A)), A[:, 5], -A[:, 4], np.zeros(len(A)), -A[:, 2], A[:, 1]]),
                X_n, dX_n, t, complexity_nodes=12,
            ))
            inv_items.append(_eval_invariant_item(
                "H_iso_quartic", True, "exact_hamiltonian",
                lambda A: 0.5 * np.sum(A[:, 3:] ** 2, axis=-1)
                          + 0.5 * np.sum(A[:, :3] ** 2, axis=-1)
                          + 0.25 * (np.sum(A[:, :3] ** 2, axis=-1) ** 2),
                lambda A: np.column_stack([
                    (1.0 + np.sum(A[:, :3] ** 2, axis=-1))[:, None] * A[:, :3],
                    A[:, 3:],
                ]),
                X_n, dX_n, t, complexity_nodes=12,
            ))
            inv_items.append(_eval_invariant_item(
                "H_iso_harmonic_approx", False, "cegar_harmonic_approx",
                lambda A: 0.5 * np.sum(A * A, axis=-1),
                lambda A: A,
                X_n, dX_n, t, complexity_nodes=12,
            ))

        elif family == "osc_incomm_6d":
            # Held-out unseen 6D system with d_int = 3 (same D=6 as iso_anharm_6d which has d_int=2!)
            ws = np.array([1.0, math.sqrt(2.0), math.sqrt(3.0)], dtype=np.float64)
            w2_vec = ws * ws
            q0 = rng.uniform(0.5, 1.2, size=3) * rng.choice([-1.0, 1.0], size=3)
            p0 = rng.uniform(0.5, 1.2, size=3) * rng.choice([-1.0, 1.0], size=3)
            # Dense sampling on (0, 50) resolves both the 3-torus manifold and 4th-order FD (dt <= 0.21)
            n_pts_osc6 = max(240, n_pts)
            t, X, dX = _verlet_integrate(lambda q: w2_vec * q, q0, p0, (0.0, 50.0), n_pts_osc6, substeps=12)
            syms = ("q1", "q2", "q3", "p1", "p2", "p3")
            d_int = 3
            X_n, dX_n = self._add_noise(t, X, dX, nl)
            inv_items.append(_eval_invariant_item(
                "H1_osc6", True, "exact_hamiltonian",
                lambda A: 0.5 * (A[:, 3] ** 2 + w2_vec[0] * A[:, 0] ** 2),
                lambda A: np.column_stack([
                    w2_vec[0] * A[:, 0], np.zeros(len(A)), np.zeros(len(A)),
                    A[:, 3], np.zeros(len(A)), np.zeros(len(A)),
                ]),
                X_n, dX_n, t, complexity_nodes=10,
            ))
            inv_items.append(_eval_invariant_item(
                "J12_broken_6d", False, "cegar_broken_symmetry",
                lambda A: A[:, 0] * A[:, 4] - A[:, 1] * A[:, 3],
                lambda A: np.column_stack([
                    A[:, 4], -A[:, 3], np.zeros(len(A)),
                    -A[:, 1], A[:, 0], np.zeros(len(A)),
                ]),
                X_n, dX_n, t, complexity_nodes=10,
            ))

        else:  # coupled_sm_rg_1loop_7d or coupled_sm_rg_2loop_7d
            loop_ord: Literal[1, 2] = 2 if family == "coupled_sm_rg_2loop_7d" else 1
            x0 = np.array([
                rng.uniform(0.0012, 0.0018),  # a_1
                rng.uniform(0.0022, 0.0032),  # a_2
                rng.uniform(0.0040, 0.0075),  # a_3
                rng.uniform(0.0004, 0.0010),  # a_lam
                rng.uniform(0.0025, 0.0050),  # a_t
                rng.uniform(0.0001, 0.0006),  # a_b
                rng.uniform(0.0001, 0.0005),  # a_tau
            ], dtype=np.float64)
            t, X, dX = _rk4_integrate(
                lambda x: _coupled_sm_7d_rhs(x, loop_order=loop_ord),
                x0,
                (math.log(1e3), math.log(1e12)),
                n_pts,
            )
            syms = ("a_1", "a_2", "a_3", "a_lam", "a_t", "a_b", "a_tau")
            d_int = 1
            X_n, dX_n = self._add_noise(t, X, dX, nl, relative=True)

            r32 = _SM_B1[2] / _SM_B1[1]
            r31 = _SM_B1[2] / _SM_B1[0]
            is_2l = (loop_ord == 2)
            tag = "cegar_1loop_on_2loop_coupled" if is_2l else "exact_laurent_1loop_coupled"
            inv_items.append(_eval_invariant_item(
                "coupled_rg_inv_32", (not is_2l), tag,
                lambda A: (1.0 / A[:, 2]) - r32 * (1.0 / A[:, 1]),
                lambda A: np.column_stack([
                    np.zeros(len(A)), r32 / (A[:, 1] ** 2), -1.0 / (A[:, 2] ** 2),
                    np.zeros((len(A), 4)),
                ]),
                X_n, dX_n, t, complexity_nodes=7, is_laurent=True,
            ))
            inv_items.append(_eval_invariant_item(
                "coupled_rg_inv_31", (not is_2l), tag,
                lambda A: (1.0 / A[:, 2]) - r31 * (1.0 / A[:, 0]),
                lambda A: np.column_stack([
                    r31 / (A[:, 0] ** 2), np.zeros(len(A)), -1.0 / (A[:, 2] ** 2),
                    np.zeros((len(A), 4)),
                ]),
                X_n, dX_n, t, complexity_nodes=7, is_laurent=True,
            ))
            if not is_2l:
                # Exact degree-2 1-loop 7D coupled SM support (a1=0, a2=1, a3=2, alam=3, at=4, ab=5, atau=6)
                pair_idx: dict[tuple[int, int], int] = {}
                p_cur = 1 + 7
                for i_m in range(7):
                    for j_m in range(i_m, 7):
                        pair_idx[(i_m, j_m)] = p_cur
                        p_cur += 1
                supp_7d = [
                    (0, pair_idx[(0, 0)]),
                    (1, pair_idx[(1, 1)]),
                    (2, pair_idx[(2, 2)]),
                    (3, pair_idx[(3, 3)]), (3, pair_idx[(0, 3)]), (3, pair_idx[(1, 3)]),
                    (3, pair_idx[(0, 0)]), (3, pair_idx[(0, 1)]), (3, pair_idx[(1, 1)]),
                    (3, pair_idx[(3, 4)]), (3, pair_idx[(3, 5)]), (3, pair_idx[(3, 6)]),
                    (3, pair_idx[(4, 4)]), (3, pair_idx[(5, 5)]), (3, pair_idx[(6, 6)]),
                    (4, pair_idx[(4, 4)]), (4, pair_idx[(4, 5)]), (4, pair_idx[(4, 6)]),
                    (4, pair_idx[(0, 4)]), (4, pair_idx[(1, 4)]), (4, pair_idx[(2, 4)]),
                    (5, pair_idx[(5, 5)]), (5, pair_idx[(4, 5)]), (5, pair_idx[(5, 6)]),
                    (5, pair_idx[(0, 5)]), (5, pair_idx[(1, 5)]), (5, pair_idx[(2, 5)]),
                    (6, pair_idx[(6, 6)]), (6, pair_idx[(4, 6)]), (6, pair_idx[(5, 6)]),
                    (6, pair_idx[(0, 6)]), (6, pair_idx[(1, 6)]),
                ]
                term_items = build_sindy_term_items(X_n, dX_n, supp_7d, max_degree=2, rng=rng)

        return SINDyTrajectorySample(
            system_family=family,
            ambient_dim=len(syms),
            true_intrinsic_dim=d_int,
            symbol_names=syms,
            t_grid=t,
            X_clean=X,
            dX_clean=dX,
            X_noisy=X_n,
            dX_noisy=dX_n,
            noise_level=nl,
            invariant_items=tuple(inv_items),
            term_items=term_items,
        )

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

        for fam in chosen:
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
                raw_dim = int(rec.metadata.get("true_intrinsic_dim", 1))
                true_dim = max(1, min(len(syms), raw_dim))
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
            }

        # Do not poison inv_head with unrelated Lie-bracket JACOBI_IDENTITY_FAILED rows
        if row.violation_code == "JACOBI_IDENTITY_FAILED":
            return None

        # Otherwise synthesize the canonical CEGAR hard negative matching the violation family
        fam: SystemFamily = "coupled_sm_rg_2loop_7d"
        s = self.generate_family_sample(fam, noise_level=1e-4)
        neg_item = next((it for it in s.invariant_items if not it.is_exact), s.invariant_items[0])
        return {
            "violation_code": row.violation_code,
            "invariant_features": neg_item.features.tolist(),
            "cegar_tag": f"pg_{row.violation_code.lower()}",
        }

    def decode_positive_replay(self, sample: ReplaySample) -> SINDyTrajectorySample:
        p = sample.payload
        t = np.asarray(p["t_grid"], dtype=np.float64)
        X = np.asarray(p["X"], dtype=np.float64)
        dX = np.asarray(p["dX"], dtype=np.float64)
        return SINDyTrajectorySample(
            system_family=str(p["system_family"]),
            ambient_dim=X.shape[1],
            true_intrinsic_dim=int(p.get("true_intrinsic_dim", 1)),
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
