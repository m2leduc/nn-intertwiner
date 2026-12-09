from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np
import torch

from intertwiner.blackboard_ast import (
    ExprAST,
    Rat,
)
from intertwiner.clifford_bridge_proposer import (
    BridgeMorphism,
    CommutingCheck,
    hash_bridge_morphism,
)
from intertwiner.clifford_spinor_bridge import (
    SpinorIrrepComponent,
    _snap_rational_clean,
    build_spin10_u5_or_sm_bivectors,
    decompose_and_analyze_spinor_rep,
)

from .basis import Spin10YukawaBasis

# =============================================================================
# 4. Canonical SM-Neutral Higgs VEVs & Fermion Mass / Seesaw Extractor
# =============================================================================

@dataclass(frozen=True)
class FermionMassSectorReport:
    M_u: np.ndarray                 # (N_g, N_g) up-type quark mass matrix
    M_d: np.ndarray                 # (N_g, N_g) down-type quark mass matrix
    M_e: np.ndarray                 # (N_g, N_g) charged-lepton mass matrix
    M_nu_D: np.ndarray              # (N_g, N_g) Dirac neutrino mass matrix
    M_R: np.ndarray                 # (N_g, N_g) heavy right-handed Majorana mass
    M_L: np.ndarray                 # (N_g, N_g) Type-II left-handed Majorana mass
    M_nu_light: np.ndarray | None   # Type-I + Type-II seesaw M_L - M_nu_D M_R^{-1} M_nu_D^T
    color_universality_err: float   # Verifies SU(3)_C invariance across all 3 colors
    ratio_nuD_over_u: complex | None
    ratio_e_over_d: complex | None

CanonicalHiggsName = Literal[
    "Hu_10",
    "Hd_10",
    "Sigma_u_126",
    "Sigma_d_126",
    "Delta_R_126",
    "Delta_L_126",
    "Phi_u_1_120",
    "Phi_u_15_120",
    "Phi_d_1_120",
    "Phi_d_15_120",
]

class Spin10SMMassAnalyzer:
    """
    Maps the 16 computational Weyl basis states of S+ to Standard Model chiral
    fermions (Q_L, u_R^c, d_R^c, L_L, e_R^c, nu_R^c), discovers all
    SU(3)_C x U(1)_em-neutral Higgs VEV directions in (10_H, 120_H, 126bar_H),
    normalizes all canonical Higgs VEV operators to unit Frobenius norm in the
    orthonormal SO(10) kinetic basis, and extracts canonicalized fermion mass
    & seesaw matrices.
    """

    def __init__(self, basis: Spin10YukawaBasis) -> None:
        if basis.sector != "S+":
            raise ValueError("Spin10SMMassAnalyzer uses the S+ (16) chirality convention.")
        self.basis = basis
        self.rep = basis.rep
        self.alg = basis.alg

        # Map each 0..15 index of S+ to its 5-bit occupation tuple (b0, b1, b2, b3, b4)
        self.bits_by_slot: list[tuple[int, int, int, int, int]] = [
            (
                (int(full_idx) >> 4) & 1,
                (int(full_idx) >> 3) & 1,
                (int(full_idx) >> 2) & 1,
                (int(full_idx) >> 1) & 1,
                int(full_idx) & 1,
            )
            for full_idx in self.rep.s_plus_idx
        ]
        self.slot_of_bits: dict[tuple[int, int, int, int, int], int] = {
            b: slot for slot, b in enumerate(self.bits_by_slot)
        }

        # Exact SM fermion slot indices inside S+ (16)
        self.u_L_slots = [self.slot_of_bits[(1, 0, 0, 0, 1)], self.slot_of_bits[(0, 1, 0, 0, 1)], self.slot_of_bits[(0, 0, 1, 0, 1)]]
        self.u_Rc_slots = [self.slot_of_bits[(0, 1, 1, 0, 0)], self.slot_of_bits[(1, 0, 1, 0, 0)], self.slot_of_bits[(1, 1, 0, 0, 0)]]
        self.d_L_slots = [self.slot_of_bits[(1, 0, 0, 1, 0)], self.slot_of_bits[(0, 1, 0, 1, 0)], self.slot_of_bits[(0, 0, 1, 1, 0)]]
        self.d_Rc_slots = [self.slot_of_bits[(0, 1, 1, 1, 1)], self.slot_of_bits[(1, 0, 1, 1, 1)], self.slot_of_bits[(1, 1, 0, 1, 1)]]
        self.nu_L_slot = self.slot_of_bits[(1, 1, 1, 0, 1)]
        self.e_L_slot = self.slot_of_bits[(1, 1, 1, 1, 0)]
        self.nu_Rc_slot = self.slot_of_bits[(0, 0, 0, 0, 0)]
        self.e_Rc_slot = self.slot_of_bits[(0, 0, 0, 1, 1)]

        # Precompute canonical neutral Higgs operators in Cl(10,0), all unit Frobenius norm
        g = self.rep.gammas_np
        g01 = g[0] @ g[1]
        g23 = g[2] @ g[3]
        g45 = g[4] @ g[5]
        g89 = g[8] @ g[9]
        A4 = g01 @ g23 + g01 @ g45 + g23 @ g45
        B4 = (g01 + g23 + g45) @ g89

        def _pm(k: int, sign: int) -> np.ndarray:
            return np.asarray(0.5 * (g[2 * k] + (1.0j if sign > 0 else -1.0j) * g[2 * k + 1]), dtype=np.complex128)

        def _unit_fro(mat: torch.Tensor) -> torch.Tensor:
            out: torch.Tensor = mat / torch.linalg.norm(mat)
            return out

        # 10_H electroweak neutral Higgs VEV matrices (16 x 16, ||M||_F == 1)
        self.M_Hu_10 = _unit_fro(self.basis.from_dirac_operator(_pm(3, -1)))
        self.M_Hd_10 = _unit_fro(self.basis.from_dirac_operator(_pm(3, +1)))

        # 126bar_H neutral Higgs VEV matrices (16 x 16, ||M||_F == 1)
        self.M_Sigma_u_126 = _unit_fro(self.basis.from_dirac_operator(0.5 * (A4 + B4) @ _pm(3, -1)))
        self.M_Sigma_d_126 = _unit_fro(self.basis.from_dirac_operator(0.5 * (A4 - B4) @ _pm(3, +1)))
        self.M_Delta_R_126 = _unit_fro(
            self.basis.from_dirac_operator(
                _pm(0, -1) @ _pm(1, -1) @ _pm(2, -1) @ _pm(3, -1) @ _pm(4, -1)
            )
        )
        self.M_Delta_L_126 = _unit_fro(
            self.basis.from_dirac_operator(
                _pm(0, +1) @ _pm(1, +1) @ _pm(2, +1) @ _pm(3, -1) @ _pm(4, +1)
            )
        )

        # Record exact unit-modulus Brauer-Weyl reference phases from canonical 10_H & 126bar_H singlets
        def _unit_phase(z: complex) -> complex:
            return z / abs(z)

        M_hu = self.M_Hu_10.cpu().numpy()
        M_hd = self.M_Hd_10.cpu().numpy()
        M_dr = self.M_Delta_R_126.cpu().numpy()
        M_dl = self.M_Delta_L_126.cpu().numpy()

        self._phase_u = [_unit_phase(complex(M_hu[self.u_L_slots[c], self.u_Rc_slots[c]])) for c in range(3)]
        self._phase_d = [_unit_phase(complex(M_hd[self.d_L_slots[c], self.d_Rc_slots[c]])) for c in range(3)]
        self._phase_e = _unit_phase(complex(M_hd[self.e_L_slot, self.e_Rc_slot]))
        self._phase_nuD = _unit_phase(complex(M_hu[self.nu_L_slot, self.nu_Rc_slot]))
        self._phase_nuR = _unit_phase(complex(M_dr[self.nu_Rc_slot, self.nu_Rc_slot]))
        self._phase_nuL = _unit_phase(complex(M_dl[self.nu_L_slot, self.nu_L_slot]))

        # Canonical 120_H neutral VEV matrices separated by Y = +/- 1/2 and Pati-Salam (1,2,2)/(15,2,2)
        v120_canon = self.find_su3_u1em_neutral_vev_subspaces()["120_A"]
        v120_t = torch.tensor(v120_canon, dtype=torch.complex128, device=self.basis.device)
        M120_canon = self.basis.contract_vev(v120=v120_t)  # (4, 16, 16), each ||M||_F == 1
        self.M_Phi_u_1_120 = M120_canon[0]
        self.M_Phi_u_15_120 = M120_canon[1]
        self.M_Phi_d_1_120 = M120_canon[2]
        self.M_Phi_d_15_120 = M120_canon[3]

    def _canonicalize_120_neutral_basis(
        self,
        V4: np.ndarray,
        rho_Y: np.ndarray,
    ) -> np.ndarray:
        """
        Project the 4D SU(3)_C x U(1)_em-neutral 120_H subspace into simultaneous
        eigenstates of hypercharge Y_H in {+1/2, -1/2} and Pati-Salam SU(4)_C = SO(6)
        Casimir C_2 in {0 [(1,2,2)], 8 [(15,2,2)]}, with deterministic phase locking
        so the leading quark coupling (u for Y_H=+1/2, d for Y_H=-1/2) is positive real.

        Returns orthonormal (4, 120) rows ordered as:
          [0] Phi_u_1_120  : Y_H = +1/2, PS (1, 2, 2),  M_nuD/M_u = +1
          [1] Phi_u_15_120 : Y_H = +1/2, PS (15, 2, 2), M_nuD/M_u = -3
          [2] Phi_d_1_120  : Y_H = -1/2, PS (1, 2, 2),  M_e/M_d   = +1
          [3] Phi_d_15_120 : Y_H = -1/2, PS (15, 2, 2), M_e/M_d   = -3
        """
        if V4.shape != (4, 120):
            raise ValueError(f"Expected 4D 120_A neutral subspace of shape (4, 120), got {V4.shape}.")

        so6_W: list[list[float]] = []
        for i in range(6):
            for j in range(i + 1, 6):
                row = [0.0] * self.alg.m
                row[self.alg.pair_to_idx[(i, j)]] = 1.0
                so6_W.append(row)
        rho_so6 = self.rep.lift_bivectors(np.asarray(so6_W, dtype=np.float64), sector="S+").cpu().numpy()  # (15, 16, 16)

        E120_np = self.basis.E120_t.cpu().numpy()
        M4 = np.einsum("ka,aij->kij", V4, E120_np)  # (4, 16, 16)

        Y4 = np.zeros((4, 4), dtype=np.complex128)
        C4 = np.zeros((4, 4), dtype=np.complex128)
        for k in range(4):
            Mk = M4[k]
            ym = -1.0j * (rho_Y.T @ Mk + Mk @ rho_Y)
            cm = np.zeros_like(Mk)
            for g_mat in rho_so6:
                ad1 = g_mat.T @ Mk + Mk @ g_mat
                cm -= g_mat.T @ ad1 + ad1 @ g_mat
            for j in range(4):
                Y4[j, k] = np.vdot(M4[j], ym)
                C4[j, k] = np.vdot(M4[j], cm)

        # Eigenvalues of H = 100 * Y_op + C_2(SO(6)) are strictly non-degenerate: (-50, -42, +50, +58)
        H_joint = 100.0 * Y4 + C4
        H_joint = 0.5 * (H_joint + H_joint.conj().T)
        _, U = np.linalg.eigh(H_joint)
        V4_canon = (U.T @ V4).astype(np.complex128)

        # Deterministic phase locking: make leading quark matrix element positive real
        for k in range(4):
            vec = V4_canon[k]
            vec = vec / float(np.linalg.norm(vec))
            Mk = np.einsum("a,aij->ij", vec, E120_np)
            # k in {0, 1} have Y_op = -1/2 (up-type, Y_H = +1/2); k in {2, 3} have Y_op = +1/2 (down-type, Y_H = -1/2)
            if k < 2:
                ref = complex(Mk[self.u_L_slots[0], self.u_Rc_slots[0]] / self._phase_u[0])
            else:
                ref = complex(Mk[self.d_L_slots[0], self.d_Rc_slots[0]] / self._phase_d[0])
            if abs(ref) > 1e-12:
                vec = vec * np.exp(-1.0j * np.angle(ref))
            V4_canon[k] = vec
        return np.asarray(V4_canon, dtype=np.complex128)

    def canonical_vev_coords(
        self,
        name: CanonicalHiggsName,
    ) -> dict[str, torch.Tensor]:
        """Return exact unit-norm (v10, v120, v126) VEV coordinates for a named canonical neutral Higgs."""
        lookup = {
            "Hu_10": self.M_Hu_10,
            "Hd_10": self.M_Hd_10,
            "Sigma_u_126": self.M_Sigma_u_126,
            "Sigma_d_126": self.M_Sigma_d_126,
            "Delta_R_126": self.M_Delta_R_126,
            "Delta_L_126": self.M_Delta_L_126,
            "Phi_u_1_120": self.M_Phi_u_1_120,
            "Phi_u_15_120": self.M_Phi_u_15_120,
            "Phi_d_1_120": self.M_Phi_d_1_120,
            "Phi_d_15_120": self.M_Phi_d_15_120,
        }
        return self.basis.decompose_matrix(lookup[name])

    def find_su3_u1em_neutral_vev_subspaces(self) -> dict[str, np.ndarray]:
        """
        Solve the exact nullspace of SU(3)_C x U(1)_em on 10_H, 120_H, and 126bar_H
        to find all electromagnetically neutral, color-singlet Higgs VEV bases.
        Returns orthonormal basis matrices of shape (n_singlets, dim_R):
          - '10_S'     -> (2, 10)   [H_u^0, H_d^0]
          - '120_A'    -> (4, 120)  [Phi_u_1, Phi_u_15, Phi_d_1, Phi_d_15] (definite Y = +/-1/2 & PS irreps)
          - '126bar_S' -> (4, 126)  [Delta_R^0, Sigma_u^0, Sigma_d^0, Delta_L^0]
        """
        _, sm_names, sm_W, _ = build_spin10_u5_or_sm_bivectors("sm_u1x")
        idx_map = {n: i for i, n in enumerate(sm_names)}
        # Build 8 SU(3)_C generators + Q_em = SU2_H0 + U1_Y
        su3_rows = [sm_W[idx_map[n]] for n in sm_names if n.startswith("SU3_")]
        q_em_row = [
            sm_W[idx_map["SU2_H0"]][k] + sm_W[idx_map["U1_Y"]][k] for k in range(self.alg.m)
        ]
        W_unb = su3_rows + [q_em_row]
        rho_unb = self.rep.lift_bivectors(W_unb, sector="S+").cpu().numpy()  # (9, 16, 16)
        rho_Y = self.rep.lift_bivectors([sm_W[idx_map["U1_Y"]]], sector="S+").cpu().numpy()[0]

        results: dict[str, np.ndarray] = {}
        for label, E_t in [
            ("10_S", self.basis.E10_t),
            ("120_A", self.basis.E120_t),
            ("126bar_S", self.basis.E126_t),
        ]:
            E_np = E_t.cpu().numpy()  # (dim_R, 16, 16)
            dim_R = E_np.shape[0]
            # Condition: sum_a c_a (rho_g^T E_a + E_a rho_g) == 0 for all g in su(3) + u(1)_em
            rows: list[np.ndarray] = []
            for g_mat in rho_unb:
                # act[a, i, j] = (g_mat^T E_a + E_a g_mat)_{ij}
                act = np.einsum("ki,akj->aij", g_mat, E_np) + np.einsum("aik,kj->aij", E_np, g_mat)
                rows.append(act.reshape(dim_R, 256).T)  # (256, dim_R)
            A_sys = np.vstack(rows)  # (9*256, dim_R)
            _, svals, Vh = np.linalg.svd(A_sys, full_matrices=True)
            s_ref = max(float(svals[0]), 1.0)
            rank = int(np.sum(svals > 1e-9 * s_ref))
            # Complex SVD A = U S V^H => ker(A) is spanned by columns of V = (Vh^H), i.e., Vh[rank:].conj()
            null_vecs = Vh[rank:].conj()
            if label == "120_A" and null_vecs.shape == (4, 120):
                null_vecs = self._canonicalize_120_neutral_basis(null_vecs, rho_Y)
            results[label] = null_vecs  # (n_singlets, dim_R)
        return results

    def extract_fermion_masses(
        self,
        M_yukawa: torch.Tensor,
        *,
        seesaw_invert_tol: float = 1e-12,
    ) -> FermionMassSectorReport:
        """
        Extract canonical (M_u, M_d, M_e, M_nu_D, M_R, M_L, M_nu_light) from either
        a 1-generation (16, 16) or N_g-generation (N_g, N_g, 16, 16) Yukawa tensor.
        """
        M_np = M_yukawa.detach().cpu().numpy()
        if M_np.ndim == 2:
            M_np = M_np[None, None, :, :]
        elif M_np.ndim != 4:
            raise ValueError(f"Expected shape (16, 16) or (Ng, Ng, 16, 16), got {M_np.shape}.")

        M_u_cols = [M_np[:, :, self.u_L_slots[c], self.u_Rc_slots[c]] / self._phase_u[c] for c in range(3)]
        M_d_cols = [M_np[:, :, self.d_L_slots[c], self.d_Rc_slots[c]] / self._phase_d[c] for c in range(3)]

        M_u: np.ndarray = (M_u_cols[0] + M_u_cols[1] + M_u_cols[2]) / 3.0
        M_d: np.ndarray = (M_d_cols[0] + M_d_cols[1] + M_d_cols[2]) / 3.0
        color_err = max(
            *(float(np.max(np.abs(mc - M_u))) for mc in M_u_cols),
            *(float(np.max(np.abs(mc - M_d))) for mc in M_d_cols),
        )

        M_e = M_np[:, :, self.e_L_slot, self.e_Rc_slot] / self._phase_e
        M_nu_D = M_np[:, :, self.nu_L_slot, self.nu_Rc_slot] / self._phase_nuD
        M_R = M_np[:, :, self.nu_Rc_slot, self.nu_Rc_slot] / self._phase_nuR
        M_L = M_np[:, :, self.nu_L_slot, self.nu_L_slot] / self._phase_nuL

        # Type-I + Type-II Seesaw light neutrino mass matrix if M_R is invertible
        M_nu_light: np.ndarray | None = None
        svals_R = np.linalg.svd(M_R, compute_uv=False)
        if (
            svals_R.size > 0
            and float(svals_R[-1]) > seesaw_invert_tol
            and float(svals_R[-1]) > 1e-14 * float(svals_R[0])
        ):
            M_nu_light = M_L - M_nu_D @ np.linalg.solve(M_R, M_nu_D.T)

        ratio_nu_u: complex | None = None
        if M_u.shape == (1, 1) and abs(M_u[0, 0]) > 1e-12:
            ratio_nu_u = complex(M_nu_D[0, 0] / M_u[0, 0])

        ratio_e_d: complex | None = None
        if M_d.shape == (1, 1) and abs(M_d[0, 0]) > 1e-12:
            ratio_e_d = complex(M_e[0, 0] / M_d[0, 0])

        return FermionMassSectorReport(
            M_u=M_u,
            M_d=M_d,
            M_e=M_e,
            M_nu_D=M_nu_D,
            M_R=M_R,
            M_L=M_L,
            M_nu_light=M_nu_light,
            color_universality_err=color_err,
            ratio_nuD_over_u=ratio_nu_u,
            ratio_e_over_d=ratio_e_d,
        )

# =============================================================================
# 5. Higgs Symmetry-Breaking Little-Group Solver & BridgeMorphism Emitter
# =============================================================================

@dataclass(frozen=True)
class HiggsBreakingReport:
    stage_name: str
    unbroken_dim: int
    goldstone_count: int
    u1_center_dim: int
    semisimple_dim: int
    unbroken_bivectors: np.ndarray                 # Shape (d_unb, 45) orthonormal in R^45
    stabilizer_residual: float
    lie_closure_residual: float
    irrep_components: tuple[SpinorIrrepComponent, ...]
    irrep_dims_sorted: tuple[int, ...]
    is_net_chiral: bool
    anomaly_grav_max: float
    anomaly_cubic_max: float
    is_anomaly_free: bool
    bridge: BridgeMorphism
    bridge_hash: str
    accepted: bool
    witten_su2_parity: int = 0

def analyze_higgs_breaking_pattern(
    basis: Spin10YukawaBasis,
    *,
    stage_name: str,
    yukawa_vev_matrices: Sequence[torch.Tensor] = (),
    adjoint_45_vevs: Sequence[torch.Tensor | np.ndarray | Sequence[Fraction]] = (),
    source_hash: str = "uv_spin10_cl10_0",
    target_hash: str | None = None,
    mass_report: FermionMassSectorReport | None = None,
    tol: float = 1e-8,
    seed: int = 42,
) -> HiggsBreakingReport:
    """
    Compute the exact unbroken gauge subalgebra h <= so(10) stabilizing a collection
    of Higgs VEVs in (10_H, 120_H, 126bar_H) and/or adjoint 45:
      1. Solves Re/Im(rho_+(X)^T M_k + M_k rho_+(X)) = 0 and [X, A_l]_spin = 0 over R^45.
      2. Verifies Lie closure [h, h] <= h and extracts Killing form eigenvalues to separate
         compact semisimple rank/dim from central U(1) factors.
      3. Delegates Schur-commutant decomposition, central U(1) charges, and local + Witten SU(2)
         global anomaly checks to clifford_spinor_bridge.decompose_and_analyze_spinor_rep, and
         emits a hashed UV_TO_IR_SYMMETRY_BREAKING BridgeMorphism.
    """
    alg = basis.alg
    rep = basis.rep
    sig_plus = rep.sector_sigmas(basis.sector).cpu().numpy()  # (45, 16, 16)
    S_np = alg.S_t.cpu().numpy()                              # (45, 45, 45)

    real_constraints: list[np.ndarray] = []

    # 1. Yukawa Higgs VEV stabilizer constraints: rho_+(X)^T M_k + M_k rho_+(X) = 0
    #    Normalize each non-zero VEV to unit Frobenius norm so multi-scale VEVs
    #    (e.g. 1e14 GeV Delta_R alongside 174 GeV EW or 1e-10 GeV Delta_L) are never dropped.
    for M_t in yukawa_vev_matrices:
        M_np = M_t.detach().cpu().numpy()
        if not np.all(np.isfinite(M_np)):
            raise ValueError("yukawa_vev_matrices contains non-finite entries.")
        m_norm = float(np.linalg.norm(M_np))
        if m_norm <= 1e-300:
            continue
        M_unit = M_np / m_norm
        act = np.einsum("aki,kj->aij", sig_plus, M_unit) + np.einsum("ik,akj->aij", M_unit, sig_plus)
        flat = act.reshape(alg.m, 256).T  # (256, 45) complex
        real_constraints.append(flat.real)
        real_constraints.append(flat.imag)

    # 2. Adjoint 45 VEV stabilizer constraints: [X, A_l]_spin = 0
    for A_raw in adjoint_45_vevs:
        if isinstance(A_raw, torch.Tensor):
            A_arr = A_raw.detach().cpu().numpy()
        elif isinstance(A_raw, np.ndarray):
            A_arr = A_raw
        else:
            A_arr = np.array([complex(x) if isinstance(x, complex) else float(x) for x in A_raw])
        if not np.all(np.isfinite(A_arr)):
            raise ValueError("adjoint_45_vevs contains non-finite entries.")
        if np.iscomplexobj(A_arr):
            max_imag = float(np.max(np.abs(A_arr.imag))) if A_arr.size > 0 else 0.0
            if max_imag > tol:
                raise ValueError(
                    f"adjoint_45_vevs must be real bivectors in so(10) = R^45, "
                    f"got non-negligible imaginary part max|Im|={max_imag:.3e}."
                )
            A_vec = A_arr.real.astype(np.float64)
        else:
            A_vec = A_arr.astype(np.float64)
        if A_vec.shape != (alg.m,):
            raise ValueError(f"Expected adjoint_45_vev of shape ({alg.m},), got {A_vec.shape}.")
        a_norm = float(np.linalg.norm(A_vec))
        if a_norm <= 1e-300:
            continue
        A_unit = A_vec / a_norm
        # [B_alpha, A_unit]^gamma = sum_beta S[alpha, beta, gamma] * A_unit[beta]
        comm_mat = np.einsum("abc,b->ca", S_np, A_unit)  # (45, 45) real
        real_constraints.append(comm_mat)

    if not real_constraints:
        W_unb = np.eye(alg.m, dtype=np.float64)
        stab_res = 0.0
    else:
        C_sys = np.vstack(real_constraints)
        _, svals, Vt = np.linalg.svd(C_sys, full_matrices=True)
        s_ref = max(float(svals[0]), 1.0)
        rank = int(np.sum(svals > 1e-8 * s_ref))
        W_unb = Vt[rank:]  # (d_unb, 45) orthonormal rows in R^45
        stab_res = float(np.max(np.abs(C_sys @ W_unb.T))) if W_unb.shape[0] > 0 else 0.0

    d_unb = int(W_unb.shape[0])
    goldstones = alg.m - d_unb

    # 3. Verify Lie-algebra closure & compute Killing form inertia on unbroken h
    closure_res = 0.0
    u1_center_dim = 0
    f_unb = np.zeros((d_unb, d_unb, d_unb), dtype=np.float64)
    if d_unb > 0:
        # Compute f_unb[a, b, c] = <[W_a, W_b], W_c> in R^45
        br_all = np.einsum("ai,bj,ijk->abk", W_unb, W_unb, S_np, optimize=True)  # (d, d, 45)
        f_unb = np.einsum("abk,ck->abc", br_all, W_unb)           # (d, d, d)
        recon = np.einsum("abc,ck->abk", f_unb, W_unb)
        closure_res = float(np.max(np.abs(br_all - recon)))

        # Killing matrix K_{ab} = Tr(ad(e_a) ad(e_b)) = sum_{c,d} f^c_{ad} f^d_{bc}
        K_mat = np.einsum("adc,bcd->ab", f_unb, f_unb)
        K_mat = 0.5 * (K_mat + K_mat.T)
        k_eigs = np.linalg.eigvalsh(K_mat)
        k_scale = max(float(np.max(np.abs(k_eigs))), 1.0)
        u1_center_dim = int(np.sum(np.abs(k_eigs) < 1e-7 * k_scale))
    semisimple_dim = d_unb - u1_center_dim

    # 4. Decompose Weyl 16 under unbroken h & evaluate all-channel 4D anomalies (shared engine)
    if d_unb == 0:
        rho_t = torch.zeros((0, 16, 16), dtype=torch.complex128, device=basis.device)
    else:
        rho_t = rep.lift_bivectors(W_unb, sector=basis.sector)  # (d_unb, 16, 16)
    gen_names = [f"h_{a}" for a in range(d_unb)]
    decomp = decompose_and_analyze_spinor_rep(rho_t, gen_names, f_unb, tol=tol, seed=seed)

    irrep_components = decomp.irrep_components
    is_net_chiral = decomp.is_net_chiral
    anom_grav_max = decomp.anomaly_grav_max
    anom_cubic_max = decomp.anomaly_cubic_max
    is_anom_free = decomp.is_anomaly_free

    # 5. Assemble canonical BridgeMorphism
    sym_dict: dict[str, ExprAST] = {
        "Unbroken_Gauge_Dim": Rat(d_unb),
        "Goldstone_Count": Rat(goldstones),
        "Semisimple_Dim": Rat(semisimple_dim),
        "U1_Center_Dim": Rat(u1_center_dim),
        "Weyl16_Irrep_Count": Rat(len(irrep_components)),
    }
    if mass_report is not None:
        if (
            mass_report.ratio_nuD_over_u is not None
            and math.isfinite(mass_report.ratio_nuD_over_u.real)
            and abs(mass_report.ratio_nuD_over_u.imag) < 1e-7
        ):
            sym_dict["Mass_Ratio_NuD_Over_u"] = ExprAST(
                op="rat", value=_snap_rational_clean(mass_report.ratio_nuD_over_u.real)
            )
        if (
            mass_report.ratio_e_over_d is not None
            and math.isfinite(mass_report.ratio_e_over_d.real)
            and abs(mass_report.ratio_e_over_d.imag) < 1e-7
        ):
            sym_dict["Mass_Ratio_e_Over_d"] = ExprAST(
                op="rat", value=_snap_rational_clean(mass_report.ratio_e_over_d.real)
            )

    checks = [
        CommutingCheck(
            source_op=f"higgs_stabilizer({stage_name})",
            target_op="rho_+(X)^T M + M rho_+(X) = 0",
            discrepancy_norm=0.0 if stab_res < tol else stab_res,
            exact_symbolic_match=(stab_res < tol),
        ),
        CommutingCheck(
            source_op=f"unbroken_lie_closure({stage_name})",
            target_op="[h, h] <= h",
            discrepancy_norm=0.0 if closure_res < tol else closure_res,
            exact_symbolic_match=(closure_res < tol),
        ),
        CommutingCheck(
            source_op=f"unbroken_grav_anomaly({stage_name})",
            target_op="Tr_16(T_a) = 0",
            discrepancy_norm=0.0 if anom_grav_max < decomp.grav_tol else anom_grav_max,
            exact_symbolic_match=(anom_grav_max < decomp.grav_tol),
        ),
        CommutingCheck(
            source_op=f"unbroken_cubic_anomaly({stage_name})",
            target_op="Tr_16(T_a {T_b, T_c}) = 0",
            discrepancy_norm=0.0 if anom_cubic_max < decomp.cubic_tol else anom_cubic_max,
            exact_symbolic_match=(anom_cubic_max < decomp.cubic_tol),
        ),
        CommutingCheck(
            source_op=f"unbroken_witten_su2_anomaly({stage_name})",
            target_op="pi_4(SU(2)) doublet parity = 0 (mod 2)",
            discrepancy_norm=float(decomp.witten_su2_parity),
            exact_symbolic_match=(decomp.witten_su2_parity == 0),
        ),
    ]

    bridge = BridgeMorphism(
        source_hash=source_hash,
        target_hash=target_hash or f"higgs_broken_{stage_name}_dim{d_unb}",
        morphism_kind="UV_TO_IR_SYMMETRY_BREAKING",
        symbol_dictionary=sym_dict,
        commuting_checks=checks,
        validity_constraints=alg.metric_validity_constraints(),
    )
    accepted = all(c.exact_symbolic_match for c in checks)

    return HiggsBreakingReport(
        stage_name=stage_name,
        unbroken_dim=d_unb,
        goldstone_count=goldstones,
        u1_center_dim=u1_center_dim,
        semisimple_dim=semisimple_dim,
        unbroken_bivectors=W_unb,
        stabilizer_residual=stab_res,
        lie_closure_residual=closure_res,
        irrep_components=irrep_components,
        irrep_dims_sorted=decomp.irrep_dims_sorted,
        is_net_chiral=is_net_chiral,
        anomaly_grav_max=anom_grav_max,
        anomaly_cubic_max=anom_cubic_max,
        is_anomaly_free=is_anom_free,
        bridge=bridge,
        bridge_hash=hash_bridge_morphism(bridge),
        accepted=accepted,
        witten_su2_parity=decomp.witten_su2_parity,
    )
