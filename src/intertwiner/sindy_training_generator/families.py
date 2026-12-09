"""Per-family ODE/Hamiltonian trajectory & CEGAR negative sample builders."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal

import numpy as np

from .features import _eval_invariant_item, build_sindy_term_items
from .models import (
    _SM_B1,
    _SM_B2,
    CandidateInvariantTrainingItem,
    SINDyTermTrainingItem,
    SINDyTrajectorySample,
    _coupled_sm_7d_rhs,
    _rk4_integrate,
    _verlet_integrate,
)


class _FamilyGeneratorMixin:
    """Mixin providing per-family sample generators for `SINDyTrajectoryGenerator`."""

    rng: np.random.Generator
    n_points: int

    def _add_noise(
        self,
        t: np.ndarray,
        X: np.ndarray,
        dX: np.ndarray,
        noise_level: float,
        *,
        relative: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def _henon_heiles_ftle(
        self,
        q0: np.ndarray,
        p0: np.ndarray,
        *,
        t_burn: float = 30.0,
        t_meas: float = 50.0,
        dt: float = 0.05,
    ) -> float:
        raise NotImplementedError

    def _sample_duffing_2d(self, nl: float) -> SINDyTrajectorySample:
        rng = self.rng
        eps_d = float(rng.uniform(0.15, 0.8))
        q0 = np.array([float(rng.uniform(0.6, 1.4))], dtype=np.float64)
        p0 = np.array([float(rng.uniform(-0.8, 0.8))], dtype=np.float64)
        t, X, dX = _verlet_integrate(
            lambda q: np.array([q[0] + eps_d * (q[0] ** 3)], dtype=np.float64),
            q0,
            p0,
            (0.0, 14.0),
            self.n_points,
        )
        X_n, dX_n = self._add_noise(t, X, dX, nl)
        inv_items = [
            _eval_invariant_item(
                "H_duffing", True, "exact_hamiltonian",
                lambda A: 0.5 * A[:, 1] ** 2 + 0.5 * A[:, 0] ** 2 + 0.25 * eps_d * A[:, 0] ** 4,
                lambda A: np.column_stack([A[:, 0] + eps_d * A[:, 0] ** 3, A[:, 1]]),
                X_n, dX_n, t, complexity_nodes=10,
            ),
            _eval_invariant_item(
                "H_harm_approx", False, "cegar_harmonic_approx",
                lambda A: 0.5 * A[:, 1] ** 2 + 0.5 * A[:, 0] ** 2,
                lambda A: np.column_stack([A[:, 0], A[:, 1]]),
                X_n, dX_n, t, complexity_nodes=10,
            ),
        ]
        return SINDyTrajectorySample(
            system_family="duffing_2d", ambient_dim=2, true_intrinsic_dim=1,
            symbol_names=("q", "p"), t_grid=t, X_clean=X, dX_clean=dX,
            X_noisy=X_n, dX_noisy=dX_n, noise_level=nl,
            invariant_items=tuple(inv_items), term_items=(),
        )

    def _sample_lotka_volterra_2d(self, nl: float) -> SINDyTrajectorySample:
        rng = self.rng
        alpha_lv, beta_lv, delta_lv, gamma_lv = 1.1, 0.4, 0.2, 0.8
        x0 = np.array([float(rng.uniform(1.2, 3.0)), float(rng.uniform(1.2, 3.0))], dtype=np.float64)
        t, X, dX = _rk4_integrate(
            lambda x: np.array(
                [alpha_lv * x[0] - beta_lv * x[0] * x[1], delta_lv * x[0] * x[1] - gamma_lv * x[1]],
                dtype=np.float64,
            ),
            x0, (0.0, 20.0), self.n_points,
        )
        X_n, dX_n = self._add_noise(t, X, dX, nl, relative=True)
        inv_items = [
            _eval_invariant_item(
                "H_lotka_volterra", True, "exact_first_integral",
                lambda A: delta_lv * A[:, 0] - gamma_lv * np.log(np.maximum(A[:, 0], 1e-12))
                + beta_lv * A[:, 1] - alpha_lv * np.log(np.maximum(A[:, 1], 1e-12)),
                lambda A: np.column_stack([
                    delta_lv - gamma_lv / np.maximum(A[:, 0], 1e-12),
                    beta_lv - alpha_lv / np.maximum(A[:, 1], 1e-12),
                ]),
                X_n, dX_n, t, complexity_nodes=10,
            ),
            _eval_invariant_item(
                "H_lv_quadratic_neg", False, "cegar_approx_integral",
                lambda A: 0.5 * (A[:, 0] ** 2 + A[:, 1] ** 2),
                lambda A: A,
                X_n, dX_n, t, complexity_nodes=10,
            ),
        ]
        term_items = build_sindy_term_items(X_n, dX_n, [(0, 1), (0, 4), (1, 2), (1, 4)], rng=rng)
        return SINDyTrajectorySample(
            system_family="lotka_volterra_2d", ambient_dim=2, true_intrinsic_dim=1,
            symbol_names=("u", "v"), t_grid=t, X_clean=X, dX_clean=dX,
            X_noisy=X_n, dX_noisy=dX_n, noise_level=nl,
            invariant_items=tuple(inv_items), term_items=term_items,
        )

    def _sample_euler_rigid_3d(self, nl: float) -> SINDyTrajectorySample:
        rng = self.rng
        I1, I2, I3 = 1.0, 2.0, 3.5
        invI = np.array([1.0 / I1, 1.0 / I2, 1.0 / I3], dtype=np.float64)
        x0 = rng.uniform(0.4, 1.3, size=3) * rng.choice([-1.0, 1.0], size=3)
        t, X, dX = _rk4_integrate(lambda x: np.cross(x, invI * x), x0, (0.0, 18.0), self.n_points)
        X_n, dX_n = self._add_noise(t, X, dX, nl)
        bad_w = np.array([1.0 / I1, 1.15 / I2, 0.90 / I3], dtype=np.float64)
        inv_items = [
            _eval_invariant_item(
                "C_casimir", True, "exact_casimir",
                lambda A: np.sum(A * A, axis=-1),
                lambda A: 2.0 * A,
                X_n, dX_n, t, complexity_nodes=10,
            ),
            _eval_invariant_item(
                "H_euler", True, "exact_hamiltonian",
                lambda A: 0.5 * np.sum(invI * A * A, axis=-1),
                lambda A: invI * A,
                X_n, dX_n, t, complexity_nodes=10,
            ),
            _eval_invariant_item(
                "H_perturbed_inertia", False, "cegar_perturbed_metric",
                lambda A: 0.5 * np.sum(bad_w * A * A, axis=-1),
                lambda A: bad_w * A,
                X_n, dX_n, t, complexity_nodes=10,
            ),
        ]
        term_items = build_sindy_term_items(X_n, dX_n, [(0, 8), (1, 6), (2, 5)], rng=rng)
        return SINDyTrajectorySample(
            system_family="euler_rigid_3d", ambient_dim=3, true_intrinsic_dim=1,
            symbol_names=("L1", "L2", "L3"), t_grid=t, X_clean=X, dX_clean=dX,
            X_noisy=X_n, dX_noisy=dX_n, noise_level=nl,
            invariant_items=tuple(inv_items), term_items=term_items,
        )

    def _sample_rossler_3d(self, nl: float) -> SINDyTrajectorySample:
        rng = self.rng
        a_r, b_r, c_r = 0.2, 0.2, 5.7
        x0 = np.array(
            [float(rng.uniform(-2.0, 2.0)), float(rng.uniform(-2.0, 2.0)), float(rng.uniform(0.1, 1.0))],
            dtype=np.float64,
        )

        def _rossler_rhs(x: np.ndarray) -> np.ndarray:
            return np.array([-x[1] - x[2], x[0] + a_r * x[1], b_r + x[2] * (x[0] - c_r)], dtype=np.float64)

        _, X_burn, _ = _rk4_integrate(_rossler_rhs, x0, (0.0, 40.0), 64, substeps=8)
        t, X, dX = _rk4_integrate(_rossler_rhs, X_burn[-1], (0.0, 26.0), self.n_points, substeps=12)
        X_n, dX_n = self._add_noise(t, X, dX, nl)
        inv_items = [
            _eval_invariant_item(
                "E_rossler_nonconserved", False, "cegar_dissipative",
                lambda A: 0.5 * np.sum(A * A, axis=-1),
                lambda A: A,
                X_n, dX_n, t, complexity_nodes=10,
            ),
        ]
        term_items = build_sindy_term_items(
            X_n, dX_n, [(0, 2), (0, 3), (1, 1), (1, 2), (2, 0), (2, 3), (2, 6)], rng=rng
        )
        return SINDyTrajectorySample(
            system_family="rossler_3d", ambient_dim=3, true_intrinsic_dim=2,
            symbol_names=("x", "y", "z"), t_grid=t, X_clean=X, dX_clean=dX,
            X_noisy=X_n, dX_noisy=dX_n, noise_level=nl,
            invariant_items=tuple(inv_items), term_items=term_items,
        )

    def _sample_lorenz_3d(self, nl: float) -> SINDyTrajectorySample:
        rng = self.rng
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
        t, X, dX = _rk4_integrate(_lorenz_rhs, X_burn[-1], (0.0, 25.0), self.n_points, substeps=16)
        X_n, dX_n = self._add_noise(t, X, dX, nl)
        inv_items = [
            _eval_invariant_item(
                "E_lorenz_nonconserved", False, "cegar_dissipative",
                lambda A: 0.5 * np.sum(A * A, axis=-1),
                lambda A: A,
                X_n, dX_n, t, complexity_nodes=10,
            ),
        ]
        term_items = build_sindy_term_items(
            X_n, dX_n, [(0, 1), (0, 2), (1, 1), (1, 2), (1, 6), (2, 3), (2, 5)], rng=rng
        )
        return SINDyTrajectorySample(
            system_family="lorenz_3d", ambient_dim=3, true_intrinsic_dim=2,
            symbol_names=("x", "y", "z"), t_grid=t, X_clean=X, dX_clean=dX,
            X_noisy=X_n, dX_noisy=dX_n, noise_level=nl,
            invariant_items=tuple(inv_items), term_items=term_items,
        )

    def _sample_sm_rg_3d(self, nl: float, *, is_2l: bool) -> SINDyTrajectorySample:
        rng = self.rng
        family: Literal["sm_rg_1loop_3d", "sm_rg_2loop_3d"] = "sm_rg_2loop_3d" if is_2l else "sm_rg_1loop_3d"
        x0 = np.array([
            rng.uniform(0.0012, 0.0022),
            rng.uniform(0.0020, 0.0036),
            rng.uniform(0.0030, 0.0075),
        ], dtype=np.float64)

        def _rhs_rg(x: np.ndarray) -> np.ndarray:
            if not is_2l:
                return np.asarray(2.0 * _SM_B1 * (x * x), dtype=np.float64)
            return np.asarray(2.0 * (x * x) * (_SM_B1 + _SM_B2 @ x), dtype=np.float64)

        t, X, dX = _rk4_integrate(_rhs_rg, x0, (math.log(1e3), math.log(1e15)), self.n_points)
        X_n, dX_n = self._add_noise(t, X, dX, nl, relative=True)
        r32 = _SM_B1[2] / _SM_B1[1]
        r31 = _SM_B1[2] / _SM_B1[0]
        tag = "cegar_1loop_on_2loop" if is_2l else "exact_laurent_1loop"
        inv_items: list[CandidateInvariantTrainingItem] = [
            _eval_invariant_item(
                "rg_inv_32", (not is_2l), tag,
                lambda A: (1.0 / A[:, 2]) - r32 * (1.0 / A[:, 1]),
                lambda A: np.column_stack([np.zeros(len(A)), r32 / (A[:, 1] ** 2), -1.0 / (A[:, 2] ** 2)]),
                X_n, dX_n, t, complexity_nodes=7, is_laurent=True,
            ),
            _eval_invariant_item(
                "rg_inv_31", (not is_2l), tag,
                lambda A: (1.0 / A[:, 2]) - r31 * (1.0 / A[:, 0]),
                lambda A: np.column_stack([r31 / (A[:, 0] ** 2), np.zeros(len(A)), -1.0 / (A[:, 2] ** 2)]),
                X_n, dX_n, t, complexity_nodes=7, is_laurent=True,
            ),
        ]
        if not is_2l:
            inv_items.append(_eval_invariant_item(
                "rg_spurious_sum", False, "cegar_spurious_rg",
                lambda A: (1.0 / A[:, 2]) + (1.0 / A[:, 1]),
                lambda A: np.column_stack([np.zeros(len(A)), -1.0 / (A[:, 1] ** 2), -1.0 / (A[:, 2] ** 2)]),
                X_n, dX_n, t, complexity_nodes=7, is_laurent=True,
            ))
            term_items = build_sindy_term_items(X_n, dX_n, [(0, 4), (1, 7), (2, 9)], rng=rng)
        else:
            term_items = build_sindy_term_items(
                X_n, dX_n,
                [(0, 4), (0, 10), (0, 11), (0, 12), (1, 7), (1, 13), (1, 16), (1, 17), (2, 9), (2, 15), (2, 18), (2, 19)],
                max_degree=3, rng=rng,
            )
        return SINDyTrajectorySample(
            system_family=family, ambient_dim=3, true_intrinsic_dim=1,
            symbol_names=("a_1", "a_2", "a_3"), t_grid=t, X_clean=X, dX_clean=dX,
            X_noisy=X_n, dX_noisy=dX_n, noise_level=nl,
            invariant_items=tuple(inv_items), term_items=term_items,
        )

    def _sample_osc_incomm_4d(self, nl: float) -> SINDyTrajectorySample:
        rng = self.rng
        w1, w2 = 1.0, math.sqrt(2.0)
        q0 = rng.uniform(0.5, 1.3, size=2) * rng.choice([-1.0, 1.0], size=2)
        p0 = rng.uniform(0.5, 1.3, size=2) * rng.choice([-1.0, 1.0], size=2)
        t, X, dX = _verlet_integrate(
            lambda q: np.array([(w1 ** 2) * q[0], (w2 ** 2) * q[1]], dtype=np.float64),
            q0, p0, (0.0, 35.0), self.n_points,
        )
        X_n, dX_n = self._add_noise(t, X, dX, nl)
        inv_items = [
            _eval_invariant_item(
                "H1_osc", True, "exact_hamiltonian",
                lambda A: 0.5 * (A[:, 2] ** 2 + (w1 ** 2) * A[:, 0] ** 2),
                lambda A: np.column_stack([(w1 ** 2) * A[:, 0], np.zeros(len(A)), A[:, 2], np.zeros(len(A))]),
                X_n, dX_n, t, complexity_nodes=8,
            ),
            _eval_invariant_item(
                "H2_osc", True, "exact_hamiltonian",
                lambda A: 0.5 * (A[:, 3] ** 2 + (w2 ** 2) * A[:, 1] ** 2),
                lambda A: np.column_stack([np.zeros(len(A)), (w2 ** 2) * A[:, 1], np.zeros(len(A)), A[:, 3]]),
                X_n, dX_n, t, complexity_nodes=8,
            ),
            _eval_invariant_item(
                "J_broken_aniso", False, "cegar_broken_symmetry",
                lambda A: A[:, 0] * A[:, 3] - A[:, 1] * A[:, 2],
                lambda A: np.column_stack([A[:, 3], -A[:, 2], -A[:, 1], A[:, 0]]),
                X_n, dX_n, t, complexity_nodes=8,
            ),
        ]
        term_items = build_sindy_term_items(X_n, dX_n, [(0, 3), (1, 4), (2, 1), (3, 2)], rng=rng)
        return SINDyTrajectorySample(
            system_family="osc_incomm_4d", ambient_dim=4, true_intrinsic_dim=2,
            symbol_names=("q1", "q2", "p1", "p2"), t_grid=t, X_clean=X, dX_clean=dX,
            X_noisy=X_n, dX_noisy=dX_n, noise_level=nl,
            invariant_items=tuple(inv_items), term_items=term_items,
        )

    def _sample_henon_heiles_4d(self, nl: float) -> SINDyTrajectorySample:
        rng = self.rng
        n_pts = self.n_points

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
        t, X, dX = _verlet_integrate(_hh_grad_v, q0_hh, p0_hh, (0.0, 80.0), max(192, n_pts), substeps=12)
        X_n, dX_n = self._add_noise(t, X, dX, nl)
        t_s, X_s, dX_s = _verlet_integrate(_hh_grad_v, q0_hh, p0_hh, (0.0, 18.0), max(96, n_pts), substeps=12)
        X_sn, dX_sn = self._add_noise(t_s, X_s, dX_s, nl)
        inv_items = [
            _eval_invariant_item(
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
            ),
            _eval_invariant_item(
                "H1_adiabatic_hh", False, "cegar_adiabatic_hh",
                lambda A: 0.5 * (A[:, 2] ** 2 + A[:, 0] ** 2),
                lambda A: np.column_stack([A[:, 0], np.zeros(len(A)), A[:, 2], np.zeros(len(A))]),
                X_sn, dX_sn, t_s, complexity_nodes=12,
            ),
        ]
        term_items = build_sindy_term_items(
            X_sn, dX_sn, [(0, 3), (1, 4), (2, 1), (2, 6), (3, 2), (3, 5), (3, 9)], rng=rng
        )
        return SINDyTrajectorySample(
            system_family="henon_heiles_4d", ambient_dim=4, true_intrinsic_dim=3,
            symbol_names=("q1", "q2", "p1", "p2"), t_grid=t, X_clean=X, dX_clean=dX,
            X_noisy=X_n, dX_noisy=dX_n, noise_level=nl,
            invariant_items=tuple(inv_items), term_items=term_items,
        )

    def _sample_iso_anharm_6d(self, nl: float) -> SINDyTrajectorySample:
        rng = self.rng
        q0 = rng.uniform(0.4, 1.0, size=3) * rng.choice([-1.0, 1.0], size=3)
        p0 = rng.uniform(0.4, 1.0, size=3) * rng.choice([-1.0, 1.0], size=3)
        t, X, dX = _verlet_integrate(lambda q: (1.0 + float(np.dot(q, q))) * q, q0, p0, (0.0, 18.0), self.n_points)
        X_n, dX_n = self._add_noise(t, X, dX, nl)
        inv_items = [
            _eval_invariant_item(
                "J1_so3", True, "exact_so3_angular_momentum",
                lambda A: A[:, 1] * A[:, 5] - A[:, 2] * A[:, 4],
                lambda A: np.column_stack([np.zeros(len(A)), A[:, 5], -A[:, 4], np.zeros(len(A)), -A[:, 2], A[:, 1]]),
                X_n, dX_n, t, complexity_nodes=12,
            ),
            _eval_invariant_item(
                "H_iso_quartic", True, "exact_hamiltonian",
                lambda A: 0.5 * np.sum(A[:, 3:] ** 2, axis=-1)
                + 0.5 * np.sum(A[:, :3] ** 2, axis=-1)
                + 0.25 * (np.sum(A[:, :3] ** 2, axis=-1) ** 2),
                lambda A: np.column_stack([
                    (1.0 + np.sum(A[:, :3] ** 2, axis=-1))[:, None] * A[:, :3],
                    A[:, 3:],
                ]),
                X_n, dX_n, t, complexity_nodes=12,
            ),
            _eval_invariant_item(
                "H_iso_harmonic_approx", False, "cegar_harmonic_approx",
                lambda A: 0.5 * np.sum(A * A, axis=-1),
                lambda A: A,
                X_n, dX_n, t, complexity_nodes=12,
            ),
        ]
        return SINDyTrajectorySample(
            system_family="iso_anharm_6d", ambient_dim=6, true_intrinsic_dim=2,
            symbol_names=("q1", "q2", "q3", "p1", "p2", "p3"), t_grid=t, X_clean=X, dX_clean=dX,
            X_noisy=X_n, dX_noisy=dX_n, noise_level=nl,
            invariant_items=tuple(inv_items), term_items=(),
        )

    def _sample_osc_incomm_6d(self, nl: float) -> SINDyTrajectorySample:
        rng = self.rng
        ws = np.array([1.0, math.sqrt(2.0), math.sqrt(3.0)], dtype=np.float64)
        w2_vec = ws * ws
        q0 = rng.uniform(0.5, 1.2, size=3) * rng.choice([-1.0, 1.0], size=3)
        p0 = rng.uniform(0.5, 1.2, size=3) * rng.choice([-1.0, 1.0], size=3)
        t, X, dX = _verlet_integrate(lambda q: w2_vec * q, q0, p0, (0.0, 50.0), max(240, self.n_points), substeps=12)
        X_n, dX_n = self._add_noise(t, X, dX, nl)
        inv_items = [
            _eval_invariant_item(
                "H1_osc6", True, "exact_hamiltonian",
                lambda A: 0.5 * (A[:, 3] ** 2 + w2_vec[0] * A[:, 0] ** 2),
                lambda A: np.column_stack([
                    w2_vec[0] * A[:, 0], np.zeros(len(A)), np.zeros(len(A)),
                    A[:, 3], np.zeros(len(A)), np.zeros(len(A)),
                ]),
                X_n, dX_n, t, complexity_nodes=10,
            ),
            _eval_invariant_item(
                "J12_broken_6d", False, "cegar_broken_symmetry",
                lambda A: A[:, 0] * A[:, 4] - A[:, 1] * A[:, 3],
                lambda A: np.column_stack([
                    A[:, 4], -A[:, 3], np.zeros(len(A)),
                    -A[:, 1], A[:, 0], np.zeros(len(A)),
                ]),
                X_n, dX_n, t, complexity_nodes=10,
            ),
        ]
        return SINDyTrajectorySample(
            system_family="osc_incomm_6d", ambient_dim=6, true_intrinsic_dim=3,
            symbol_names=("q1", "q2", "q3", "p1", "p2", "p3"), t_grid=t, X_clean=X, dX_clean=dX,
            X_noisy=X_n, dX_noisy=dX_n, noise_level=nl,
            invariant_items=tuple(inv_items), term_items=(),
        )

    def _sample_coupled_sm_rg_7d(self, nl: float, *, loop_ord: Literal[1, 2]) -> SINDyTrajectorySample:
        rng = self.rng
        family: Literal["coupled_sm_rg_1loop_7d", "coupled_sm_rg_2loop_7d"] = (
            "coupled_sm_rg_2loop_7d" if loop_ord == 2 else "coupled_sm_rg_1loop_7d"
        )
        x0 = np.array([
            rng.uniform(0.0012, 0.0018),
            rng.uniform(0.0022, 0.0032),
            rng.uniform(0.0040, 0.0075),
            rng.uniform(0.0004, 0.0010),
            rng.uniform(0.0025, 0.0050),
            rng.uniform(0.0001, 0.0006),
            rng.uniform(0.0001, 0.0005),
        ], dtype=np.float64)
        t, X, dX = _rk4_integrate(
            lambda x: _coupled_sm_7d_rhs(x, loop_order=loop_ord),
            x0, (math.log(1e3), math.log(1e12)), self.n_points,
        )
        X_n, dX_n = self._add_noise(t, X, dX, nl, relative=True)
        r32 = _SM_B1[2] / _SM_B1[1]
        r31 = _SM_B1[2] / _SM_B1[0]
        is_2l = (loop_ord == 2)
        tag = "cegar_1loop_on_2loop_coupled" if is_2l else "exact_laurent_1loop_coupled"
        inv_items = [
            _eval_invariant_item(
                "coupled_rg_inv_32", (not is_2l), tag,
                lambda A: (1.0 / A[:, 2]) - r32 * (1.0 / A[:, 1]),
                lambda A: np.column_stack([
                    np.zeros(len(A)), r32 / (A[:, 1] ** 2), -1.0 / (A[:, 2] ** 2), np.zeros((len(A), 4)),
                ]),
                X_n, dX_n, t, complexity_nodes=7, is_laurent=True,
            ),
            _eval_invariant_item(
                "coupled_rg_inv_31", (not is_2l), tag,
                lambda A: (1.0 / A[:, 2]) - r31 * (1.0 / A[:, 0]),
                lambda A: np.column_stack([
                    r31 / (A[:, 0] ** 2), np.zeros(len(A)), -1.0 / (A[:, 2] ** 2), np.zeros((len(A), 4)),
                ]),
                X_n, dX_n, t, complexity_nodes=7, is_laurent=True,
            ),
        ]
        term_items: tuple[SINDyTermTrainingItem, ...] = ()
        if not is_2l:
            pair_idx: dict[tuple[int, int], int] = {}
            p_cur = 1 + 7
            for i_m in range(7):
                for j_m in range(i_m, 7):
                    pair_idx[(i_m, j_m)] = p_cur
                    p_cur += 1
            supp_7d = [
                (0, pair_idx[(0, 0)]), (1, pair_idx[(1, 1)]), (2, pair_idx[(2, 2)]),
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
            system_family=family, ambient_dim=7, true_intrinsic_dim=1,
            symbol_names=("a_1", "a_2", "a_3", "a_lam", "a_t", "a_b", "a_tau"),
            t_grid=t, X_clean=X, dX_clean=dX,
            X_noisy=X_n, dX_noisy=dX_n, noise_level=nl,
            invariant_items=tuple(inv_items), term_items=term_items,
        )

    def _dispatch_family_sample(self, family: Any, nl: float) -> SINDyTrajectorySample:
        dispatch: dict[str, Callable[[], SINDyTrajectorySample]] = {
            "duffing_2d": lambda: self._sample_duffing_2d(nl),
            "lotka_volterra_2d": lambda: self._sample_lotka_volterra_2d(nl),
            "euler_rigid_3d": lambda: self._sample_euler_rigid_3d(nl),
            "rossler_3d": lambda: self._sample_rossler_3d(nl),
            "lorenz_3d": lambda: self._sample_lorenz_3d(nl),
            "sm_rg_1loop_3d": lambda: self._sample_sm_rg_3d(nl, is_2l=False),
            "sm_rg_2loop_3d": lambda: self._sample_sm_rg_3d(nl, is_2l=True),
            "osc_incomm_4d": lambda: self._sample_osc_incomm_4d(nl),
            "henon_heiles_4d": lambda: self._sample_henon_heiles_4d(nl),
            "iso_anharm_6d": lambda: self._sample_iso_anharm_6d(nl),
            "osc_incomm_6d": lambda: self._sample_osc_incomm_6d(nl),
            "coupled_sm_rg_1loop_7d": lambda: self._sample_coupled_sm_rg_7d(nl, loop_ord=1),
            "coupled_sm_rg_2loop_7d": lambda: self._sample_coupled_sm_rg_7d(nl, loop_ord=2),
        }
        fn = dispatch[family]
        return fn()
