"""4D, 6D, and 7D Hamiltonian/RG trajectory family generators."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from .features import _eval_invariant_item, build_sindy_term_items
from .models import (
    _SM_B1,
    SINDyTermTrainingItem,
    SINDyTrajectorySample,
    _coupled_sm_7d_rhs,
    _rk4_integrate,
    _verlet_integrate,
)


class _HighDimFamilyMixin:
    """High-dimensional (4D/6D/7D) family generators for `_FamilyGeneratorMixin`."""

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

    @staticmethod
    def _henon_heiles_ftle(
        q0: np.ndarray,
        p0: np.ndarray,
        t_burn: float = 30.0,
        t_meas: float = 50.0,
        dt: float = 0.05,
    ) -> float:
        raise NotImplementedError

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

    def _sample_rigid_osc_5d(self, nl: float) -> SINDyTrajectorySample:
        """Unseen ambient D=5, d_int=2: 3D Euler rigid body + incommensurate 2D harmonic oscillator."""
        rng = self.rng
        invI = np.array([1.0, 0.5, 1.0 / 3.5], dtype=np.float64)
        w_osc = math.sqrt(2.0)
        w2 = w_osc * w_osc
        l0 = rng.uniform(0.5, 1.2, size=3) * rng.choice([-1.0, 1.0], size=3)
        qp0 = rng.uniform(0.5, 1.2, size=2) * rng.choice([-1.0, 1.0], size=2)
        x0 = np.concatenate([l0, qp0], axis=0)

        def _rhs_5d(x: np.ndarray) -> np.ndarray:
            lv = x[:3]
            d_lv = np.cross(lv, invI * lv)
            return np.array([d_lv[0], d_lv[1], d_lv[2], x[4], -w2 * x[3]], dtype=np.float64)

        t, X, dX = _rk4_integrate(_rhs_5d, x0, (0.0, 28.0), max(144, self.n_points))
        X_n, dX_n = self._add_noise(t, X, dX, nl)
        bad_w = np.array([1.0, 0.58, 0.25], dtype=np.float64)
        inv_items = [
            _eval_invariant_item(
                "C_casimir_5d", True, "exact_casimir",
                lambda A: np.sum(A[:, :3] ** 2, axis=-1),
                lambda A: np.column_stack([2.0 * A[:, :3], np.zeros((len(A), 2))]),
                X_n, dX_n, t, complexity_nodes=9,
            ),
            _eval_invariant_item(
                "H_osc_5d", True, "exact_hamiltonian",
                lambda A: 0.5 * (A[:, 4] ** 2 + w2 * A[:, 3] ** 2),
                lambda A: np.column_stack([np.zeros((len(A), 3)), w2 * A[:, 3], A[:, 4]]),
                X_n, dX_n, t, complexity_nodes=8,
            ),
            _eval_invariant_item(
                "H_rot_broken_5d", False, "cegar_broken_inertia",
                lambda A: 0.5 * np.sum(bad_w * (A[:, :3] ** 2), axis=-1),
                lambda A: np.column_stack([bad_w * A[:, :3], np.zeros((len(A), 2))]),
                X_n, dX_n, t, complexity_nodes=9,
            ),
        ]
        return SINDyTrajectorySample(
            system_family="rigid_osc_5d", ambient_dim=5, true_intrinsic_dim=2,
            symbol_names=("L1", "L2", "L3", "q", "p"),
            t_grid=t, X_clean=X, dX_clean=dX,
            X_noisy=X_n, dX_noisy=dX_n, noise_level=nl,
            invariant_items=tuple(inv_items), term_items=(),
        )

    def _sample_iso_osc_8d(self, nl: float) -> SINDyTrajectorySample:
        """Unseen ambient D=8, d_int=3: 6D SO(3) isotropic anharmonic oscillator + incommensurate 2D oscillator."""
        rng = self.rng
        w2 = 2.0  # omega = sqrt(2)
        q0 = rng.uniform(0.45, 1.0, size=4) * rng.choice([-1.0, 1.0], size=4)
        p0 = rng.uniform(0.45, 1.0, size=4) * rng.choice([-1.0, 1.0], size=4)

        def _grad_v_8d(q: np.ndarray) -> np.ndarray:
            r2 = float(np.dot(q[:3], q[:3]))
            g3 = (1.0 + r2) * q[:3]
            return np.array([g3[0], g3[1], g3[2], w2 * q[3]], dtype=np.float64)

        t, X, dX = _verlet_integrate(_grad_v_8d, q0, p0, (0.0, 42.0), max(220, self.n_points), substeps=12)
        X_n, dX_n = self._add_noise(t, X, dX, nl)
        inv_items = [
            _eval_invariant_item(
                "J1_so3_8d", True, "exact_so3_angular_momentum",
                lambda A: A[:, 1] * A[:, 6] - A[:, 2] * A[:, 5],
                lambda A: np.column_stack([
                    np.zeros(len(A)), A[:, 6], -A[:, 5], np.zeros(len(A)),
                    np.zeros(len(A)), -A[:, 2], A[:, 1], np.zeros(len(A)),
                ]),
                X_n, dX_n, t, complexity_nodes=12,
            ),
            _eval_invariant_item(
                "H_osc_8d", True, "exact_hamiltonian",
                lambda A: 0.5 * (A[:, 7] ** 2 + w2 * A[:, 3] ** 2),
                lambda A: np.column_stack([
                    np.zeros((len(A), 3)), w2 * A[:, 3], np.zeros((len(A), 3)), A[:, 7],
                ]),
                X_n, dX_n, t, complexity_nodes=8,
            ),
            _eval_invariant_item(
                "H_iso_harmonic_approx_8d", False, "cegar_harmonic_approx",
                lambda A: 0.5 * (np.sum(A[:, :3] ** 2, axis=-1) + np.sum(A[:, 4:7] ** 2, axis=-1)),
                lambda A: np.column_stack([A[:, :3], np.zeros(len(A)), A[:, 4:7], np.zeros(len(A))]),
                X_n, dX_n, t, complexity_nodes=12,
            ),
        ]
        return SINDyTrajectorySample(
            system_family="iso_osc_8d", ambient_dim=8, true_intrinsic_dim=3,
            symbol_names=("q1", "q2", "q3", "q4", "p1", "p2", "p3", "p4"),
            t_grid=t, X_clean=X, dX_clean=dX,
            X_noisy=X_n, dX_noisy=dX_n, noise_level=nl,
            invariant_items=tuple(inv_items), term_items=(),
        )
