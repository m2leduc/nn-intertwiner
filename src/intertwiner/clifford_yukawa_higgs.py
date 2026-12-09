from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

from intertwiner.blackboard_ast import (
    ExprAST,
    Rat,
)
from intertwiner.clifford_bridge_proposer import (
    BridgeMorphism,
    CliffordBivectorAlgebra,
    CommutingCheck,
    hash_bridge_morphism,
)
from intertwiner.clifford_spinor_bridge import (
    CliffordSpinorRepresentation,
    SpinorIrrepComponent,
    _snap_rational_clean,
    build_spin10_u5_or_sm_bivectors,
    decompose_and_analyze_spinor_rep,
)

# =============================================================================
# 1. Exact Charge-Conjugation Matrix C for Even Euclidean Cl(2r, 0)
# =============================================================================

class CliffordChargeConjugation:
    """
    Exact charge-conjugation matrix C = Gamma_1 * Gamma_3 * ... * Gamma_{2r-1}
    for even Euclidean Clifford algebras Cl(2r, 0) (in particular Cl(10, 0)):
      - C^H C = I
      - C^T   = (-1)^(r + r*(r-1)/2) * C        (antisymmetric for r = 5)
      - C Gamma_j C^{-1}     = (-1)^r Gamma_j^T (-Gamma_j^T for r = 5)
      - C Sigma_a C^{-1}     = -Sigma_a^T       (exact for all bivectors)
      - C Gamma_chi C^{-1}   = (-1)^r Gamma_chi (-Gamma_chi for r = 5)
    """

    def __init__(self, spinor_rep: CliffordSpinorRepresentation) -> None:
        if not spinor_rep.is_even_dim or spinor_rep.q != 0:
            raise ValueError(
                f"CliffordChargeConjugation requires even Euclidean Cl(2r, 0), "
                f"got Cl({spinor_rep.p}, {spinor_rep.q})."
            )
        self.rep = spinor_rep
        self.r = spinor_rep.r
        self.device = spinor_rep.device

        C_np = np.eye(spinor_rep.dirac_dim, dtype=np.complex128)
        for k in range(self.r):
            C_np = C_np @ spinor_rep.gammas_np[2 * k + 1]

        self.C_np = C_np
        self.C_t = torch.tensor(C_np, dtype=torch.complex128, device=self.device)
        self.expected_transpose_sign = -1 if ((self.r + (self.r * (self.r - 1)) // 2) % 2) else 1
        self.expected_gamma_sign = -1 if (self.r % 2) else 1

    def verify_axioms(self) -> dict[str, float]:
        """Verify unitarity, transpose symmetry, Gamma/Sigma conjugation, and chirality flip."""
        C = self.C_t
        I_D = torch.eye(self.rep.dirac_dim, dtype=torch.complex128, device=self.device)
        unitary_err = float(torch.max(torch.abs(C.conj().T @ C - I_D)).item())
        trans_err = float(torch.max(torch.abs(C.T - self.expected_transpose_sign * C)).item())

        # C Gamma_j C^{-1} = (-1)^r Gamma_j^T
        C_inv = C.conj().T
        gam = self.rep.gammas_t
        g_conj = torch.einsum("ij,njk,kl->nil", C, gam, C_inv)
        gamma_err = float(
            torch.max(torch.abs(g_conj - self.expected_gamma_sign * gam.transpose(-1, -2))).item()
        )

        # C Sigma_a C^{-1} = -Sigma_a^T
        sig = self.rep.sigmas_t
        s_conj = torch.einsum("ij,ajk,kl->ail", C, sig, C_inv)
        sigma_err = float(torch.max(torch.abs(s_conj + sig.transpose(-1, -2))).item())

        # C Gamma_chi C^{-1} = (-1)^r Gamma_chi
        assert self.rep.gamma_chi_t is not None
        gchi = self.rep.gamma_chi_t
        chi_err = float(
            torch.max(torch.abs(C @ gchi @ C_inv - self.expected_gamma_sign * gchi)).item()
        )

        return {
            "unitarity_err": unitary_err,
            "transpose_symmetry_err": trans_err,
            "gamma_conjugation_err": gamma_err,
            "sigma_conjugation_err": sigma_err,
            "chirality_conjugation_err": chi_err,
        }

# =============================================================================
# 2. Exact Orthonormal Cl(10,0) 16 x 16 Yukawa Basis (10_S + 120_A + 126_S)
# =============================================================================

class Spin10YukawaBasis:
    """
    Complete orthonormal basis of Spin(10) Yukawa bilinears on the 16 Weyl spinor
    (16 x 16 = 10_S + 120_A + 126_S), coupling to Higgs irreps (10_H, 120_H, 126bar_H):
      - E10  : (10,  16, 16) symmetric     (10_S  bilinear via C * Gamma_i,          couples to 10_H)
      - E120 : (120, 16, 16) antisymmetric (120_A bilinear via C * Gamma_{ijk},      couples to 120_H)
      - E126 : (126, 16, 16) symmetric     (126_S bilinear via C * Gamma_{0,i2..i5}, couples to 126bar_H)
    Satisfies exact Frobenius orthonormality Tr(E_A^H E_B) = delta_{AB} across all 256 elements.
    """

    def __init__(
        self,
        spinor_rep: CliffordSpinorRepresentation | None = None,
        *,
        sector: Literal["S+", "S-"] = "S+",
        device: torch.device | None = None,
    ) -> None:
        if spinor_rep is None:
            alg = CliffordBivectorAlgebra(10, 0, device=device)
            spinor_rep = CliffordSpinorRepresentation(alg)
        if (spinor_rep.p, spinor_rep.q) != (10, 0):
            raise ValueError(f"Spin10YukawaBasis requires Cl(10,0), got Cl({spinor_rep.p},{spinor_rep.q}).")

        self.rep = spinor_rep
        self.alg = spinor_rep.alg
        self.cc = CliffordChargeConjugation(spinor_rep)
        self.sector = sector
        self.device = spinor_rep.device
        self.slice_idx = spinor_rep.s_plus_idx if sector == "S+" else spinor_rep.s_minus_idx

        gam = spinor_rep.gammas_np  # (10, 32, 32)
        C = self.cc.C_np            # (32, 32)
        sl = self.slice_idx
        norm = 0.25  # 1 / sqrt(16) gives exact Frobenius norm 1 on the 16x16 block

        # 1. 10_S: 1-forms (i,)
        self.idx_10: tuple[tuple[int, ...], ...] = tuple((i,) for i in range(10))
        e10_np = np.empty((10, 16, 16), dtype=np.complex128)
        for a, (i,) in enumerate(self.idx_10):
            full = C @ gam[i]
            e10_np[a] = norm * full[np.ix_(sl, sl)]

        # 2. 120_A: 3-forms (i < j < k)
        self.idx_120: tuple[tuple[int, ...], ...] = tuple(itertools.combinations(range(10), 3))
        e120_np = np.empty((120, 16, 16), dtype=np.complex128)
        for a, (i, j, k) in enumerate(self.idx_120):
            full = C @ gam[i] @ gam[j] @ gam[k]
            e120_np[a] = norm * full[np.ix_(sl, sl)]

        # 3. 126_S bilinear (coupling to 126bar_H): 126 Hodge-independent 5-forms starting with index 0
        self.idx_126: tuple[tuple[int, ...], ...] = tuple(
            (0, *rest) for rest in itertools.combinations(range(1, 10), 4)
        )
        e126_np = np.empty((126, 16, 16), dtype=np.complex128)
        for a, (i0, i1, i2, i3, i4) in enumerate(self.idx_126):
            full = C @ gam[i0] @ gam[i1] @ gam[i2] @ gam[i3] @ gam[i4]
            e126_np[a] = norm * full[np.ix_(sl, sl)]

        self.E10_t = torch.tensor(e10_np, dtype=torch.complex128, device=self.device)
        self.E120_t = torch.tensor(e120_np, dtype=torch.complex128, device=self.device)
        self.E126_t = torch.tensor(e126_np, dtype=torch.complex128, device=self.device)
        self.E_all_t = torch.cat([self.E10_t, self.E120_t, self.E126_t], dim=0)  # (256, 16, 16)

    def from_dirac_operator(self, op_32: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Restrict a 32x32 Clifford polynomial op_32 into the 16x16 Yukawa matrix (C @ op_32)_{++}."""
        op_t = (
            op_32.to(device=self.device, dtype=torch.complex128)
            if isinstance(op_32, torch.Tensor)
            else torch.tensor(op_32, dtype=torch.complex128, device=self.device)
        )
        full = self.cc.C_t @ op_t
        idx = torch.tensor(self.slice_idx, dtype=torch.long, device=self.device)
        return full[idx][:, idx]

    def contract_vev(
        self,
        v10: torch.Tensor | None = None,
        v120: torch.Tensor | None = None,
        v126: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Differentiable contraction of Higgs VEVs (in 10_H, 120_H, 126bar_H) into a 16x16 fermion mass matrix:
            M = sum v10_a E10_a + sum v120_b E120_b + sum v126_c E126_c.
        Supports optional leading batch dimensions (...).
        """
        parts: list[torch.Tensor] = []
        if v10 is not None:
            parts.append(torch.einsum("...a,aij->...ij", v10.to(device=self.device, dtype=torch.complex128), self.E10_t))
        if v120 is not None:
            parts.append(torch.einsum("...a,aij->...ij", v120.to(device=self.device, dtype=torch.complex128), self.E120_t))
        if v126 is not None:
            parts.append(torch.einsum("...a,aij->...ij", v126.to(device=self.device, dtype=torch.complex128), self.E126_t))
        if not parts:
            return torch.zeros((16, 16), dtype=torch.complex128, device=self.device)
        out = parts[0]
        for p in parts[1:]:
            out = out + p
        return out

    def decompose_matrix(self, M: torch.Tensor) -> dict[str, torch.Tensor]:
        """Exact Frobenius-orthogonal projection of M (..., 16, 16) onto 10_H, 120_H, 126bar_H coordinates."""
        M_c = M.to(device=self.device, dtype=torch.complex128)
        return {
            "v10": torch.einsum("aij,...ij->...a", self.E10_t.conj(), M_c),
            "v120": torch.einsum("aij,...ij->...a", self.E120_t.conj(), M_c),
            "v126": torch.einsum("aij,...ij->...a", self.E126_t.conj(), M_c),
        }

    def multi_generation_mass_matrix(
        self,
        *,
        Y10: torch.Tensor | None = None,
        v10: torch.Tensor | None = None,
        Y120: torch.Tensor | None = None,
        v120: torch.Tensor | None = None,
        Y126: torch.Tensor | None = None,
        v126: torch.Tensor | None = None,
        enforce_flavor_symmetry: bool = True,
    ) -> torch.Tensor:
        """
        Assemble the full (..., N_g, N_g, 16, 16) Yukawa mass tensor:
            M_{..., fg, ij} = Y10_{..., fg} M(v10)_{..., ij} + Y120_{..., fg} M(v120)_{..., ij} + Y126_{..., fg} M(v126)_{..., ij}
        Supports optional leading batch dimensions (...) with standard broadcasting.
        Enforces exact SO(10) flavor symmetries: Y10^T = +Y10, Y120^T = -Y120, Y126^T = +Y126.
        """
        terms: list[torch.Tensor] = []
        for Y, v, sym_sign, key in [
            (Y10, v10, +1, "v10"),
            (Y120, v120, -1, "v120"),
            (Y126, v126, +1, "v126"),
        ]:
            if Y is None or v is None:
                continue
            Y_c = Y.to(device=self.device, dtype=torch.complex128)
            if enforce_flavor_symmetry:
                Y_c = 0.5 * (Y_c + sym_sign * Y_c.transpose(-1, -2))
            M_v = self.contract_vev(**{key: v})
            terms.append(torch.einsum("...fg,...ij->...fgij", Y_c, M_v))
        if not terms:
            raise ValueError("Provide at least one (Y_R, v_R) pair.")
        out = terms[0]
        for t in terms[1:]:
            out = out + t
        return out

    def vector_rotation_matrix(self, theta: torch.Tensor) -> torch.Tensor:
        """Exact SO(10) vector representation O(R) satisfying R^{-1} Gamma_i R = sum_j O_{ij} Gamma_j."""
        R = self.rep.spin_rotor(theta, sector="Dirac")
        R_inv = R.conj().T
        gam = self.rep.gammas_t  # (10, 32, 32)
        rot_gam = torch.einsum("ab,ibc,cd->iad", R_inv, gam, R)
        # O_{ij} = (1/32) Tr(Gamma_j^H (R^{-1} Gamma_i R)) = (1/32) sum_{a,b} (Gamma_j)_{ab}^* (rot_gam_i)_{ab}
        O_c = torch.einsum("jab,iab->ij", gam.conj(), rot_gam) / 32.0
        return O_c.real

    def verify_orthonormality_and_symmetry(self) -> dict[str, float]:
        """Verify Gram == I_256 and exact symmetric/antisymmetric parities of 10_S, 120_A, 126_S."""
        flat = self.E_all_t.reshape(256, 256)
        gram = flat.conj() @ flat.T
        I_256 = torch.eye(256, dtype=torch.complex128, device=self.device)
        gram_err = float(torch.max(torch.abs(gram - I_256)).item())
        s10_err = float(torch.max(torch.abs(self.E10_t - self.E10_t.transpose(-1, -2))).item())
        a120_err = float(torch.max(torch.abs(self.E120_t + self.E120_t.transpose(-1, -2))).item())
        s126_err = float(torch.max(torch.abs(self.E126_t - self.E126_t.transpose(-1, -2))).item())
        return {
            "gram_orthonormality_err": gram_err,
            "E10_symmetry_err": s10_err,
            "E120_antisymmetry_err": a120_err,
            "E126_symmetry_err": s126_err,
        }

# =============================================================================
# 3. Differentiable Spin(10)-Equivariant Yukawa Layer (PyTorch nn.Module)
# =============================================================================

class Spin10YukawaLayer(nn.Module):
    """
    Exact Spin(10)-equivariant Yukawa bilinear & mass-coupling module on S+:
      - bilinears(psi_1, psi_2): emits covariant fermion bilinear tensors (phi_10, phi_120, phi_126)
        transforming strictly in 10_S, 120_A, and 126_S under Spin(10).
      - forward(psi_1, psi_2): evaluates the Yukawa superpotential psi_1^T M(v) psi_2
        against learnable Higgs VEV parameters (v10 in 10_H, v120 in 120_H, v126 in 126bar_H).
    """

    _E10_t: torch.Tensor
    _E120_t: torch.Tensor
    _E126_t: torch.Tensor

    def __init__(self, basis: Spin10YukawaBasis) -> None:
        super().__init__()
        self.basis = basis
        dev = basis.device
        self.v10 = nn.Parameter(torch.zeros(10, dtype=torch.complex128, device=dev))
        self.v120 = nn.Parameter(torch.zeros(120, dtype=torch.complex128, device=dev))
        self.v126 = nn.Parameter(torch.zeros(126, dtype=torch.complex128, device=dev))
        self.register_buffer("_E10_t", basis.E10_t, persistent=False)
        self.register_buffer("_E120_t", basis.E120_t, persistent=False)
        self.register_buffer("_E126_t", basis.E126_t, persistent=False)

    def bilinears(
        self, psi_1: torch.Tensor, psi_2: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Compute exact covariant Yukawa bilinears psi_1^T E_R psi_2 for R in {10, 120, 126}."""
        dev = self.v10.device
        p1 = psi_1.to(device=dev, dtype=torch.complex128)
        p2 = psi_2.to(device=dev, dtype=torch.complex128)
        return {
            "phi_10": torch.einsum("...i,aij,...j->...a", p1, self._E10_t, p2),
            "phi_120": torch.einsum("...i,aij,...j->...a", p1, self._E120_t, p2),
            "phi_126": torch.einsum("...i,aij,...j->...a", p1, self._E126_t, p2),
        }

    def forward(self, psi_1: torch.Tensor, psi_2: torch.Tensor) -> torch.Tensor:
        dev = self.v10.device
        M = (
            torch.einsum("a,aij->ij", self.v10, self._E10_t)
            + torch.einsum("a,aij->ij", self.v120, self._E120_t)
            + torch.einsum("a,aij->ij", self.v126, self._E126_t)
        )
        p1 = psi_1.to(device=dev, dtype=torch.complex128)
        p2 = psi_2.to(device=dev, dtype=torch.complex128)
        return torch.einsum("...i,ij,...j->...", p1, M, p2)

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
            tuple((int(full_idx) >> (4 - k)) & 1 for k in range(5))  # type: ignore[misc]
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
            return 0.5 * (g[2 * k] + (1.0j if sign > 0 else -1.0j) * g[2 * k + 1])

        def _unit_fro(mat: torch.Tensor) -> torch.Tensor:
            return mat / torch.linalg.norm(mat)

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
        return V4_canon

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

# =============================================================================
# 6. Self-Test: C Axioms, 10+120+126_S Basis, Georgi-Jarlskog -3, Breaking Ladder
# =============================================================================

if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    basis = Spin10YukawaBasis(device=dev)

    # --- Test 1: Exact Charge-Conjugation Matrix C Axioms ---
    cc_ax = basis.cc.verify_axioms()
    assert max(cc_ax.values()) < 1e-14, cc_ax
    print(f"[PASS] Cl(10,0) Charge-Conjugation Matrix C verified: max_err={max(cc_ax.values()):.1e}")

    # --- Test 2: Complete 256-Element Orthonormal Basis & Spin(10) Covariance ---
    ortho = basis.verify_orthonormality_and_symmetry()
    assert max(ortho.values()) < 1e-13, ortho

    torch.manual_seed(7)
    M_rand = torch.randn((16, 16), dtype=torch.complex128, device=dev)
    proj = basis.decompose_matrix(M_rand)
    M_recon = basis.contract_vev(proj["v10"], proj["v120"], proj["v126"])
    recon_err = float(torch.max(torch.abs(M_rand - M_recon)).item())
    assert recon_err < 1e-13, recon_err

    # Verify O(0) == I_10, det(O(theta)) == +1, and exact Spin(10) covariance
    O_zero = basis.vector_rotation_matrix(torch.zeros(45, dtype=torch.float64, device=dev))
    assert float(torch.max(torch.abs(O_zero - torch.eye(10, dtype=torch.float64, device=dev))).item()) < 1e-14
    yuk_layer = Spin10YukawaLayer(basis)
    psi1 = torch.randn((4, 16), dtype=torch.complex128, device=dev)
    psi2 = torch.randn((4, 16), dtype=torch.complex128, device=dev)
    theta = torch.randn(45, dtype=torch.float64, device=dev) * 0.25
    R_plus = basis.rep.spin_rotor(theta, sector="S+")
    O_10_real = basis.vector_rotation_matrix(theta)
    assert abs(float(torch.linalg.det(O_10_real).item()) - 1.0) < 1e-13
    O_10 = O_10_real.to(torch.complex128)
    with torch.no_grad():
        lhs_10 = yuk_layer.bilinears(psi1 @ R_plus.T, psi2 @ R_plus.T)["phi_10"]
        rhs_10 = yuk_layer.bilinears(psi1, psi2)["phi_10"] @ O_10.T
        cov10_err = float(torch.max(torch.abs(lhs_10 - rhs_10)).item())
    assert cov10_err < 1e-12, cov10_err

    # Verify batched multi_generation_mass_matrix
    Y10_b = torch.randn((2, 3, 3), dtype=torch.complex128, device=dev)
    v10_b = torch.randn((2, 10), dtype=torch.complex128, device=dev)
    M_batch = basis.multi_generation_mass_matrix(Y10=Y10_b, v10=v10_b)
    assert M_batch.shape == (2, 3, 3, 16, 16)
    print(
        f"[PASS] 16x16 = 10_S + 120_A + 126_S orthonormal basis verified: "
        f"gram={ortho['gram_orthonormality_err']:.1e}, recon={recon_err:.1e}, Spin(10)_cov={cov10_err:.1e}"
    )

    # --- Test 3: Automatic SM-Neutral Singlet Counts, Unit Norms & Exact GUT / GJ Relations ---
    sm_ana = Spin10SMMassAnalyzer(basis)
    singlets = sm_ana.find_su3_u1em_neutral_vev_subspaces()
    assert singlets["10_S"].shape == (2, 10)
    assert singlets["120_A"].shape == (4, 120)
    assert singlets["126bar_S"].shape == (4, 126)

    # Verify exact SU(3)_C x U(1)_em invariance of ALL discovered singlets (incl. complex 126bar_S)
    _alg_sm, sm_names, sm_W, _sm_sc = build_spin10_u5_or_sm_bivectors("sm_u1x")
    sm_idx = {n: i for i, n in enumerate(sm_names)}
    W_em = [sm_W[sm_idx[n]] for n in sm_names if n.startswith("SU3_")] + [
        [sm_W[sm_idx["SU2_H0"]][k] + sm_W[sm_idx["U1_Y"]][k] for k in range(basis.alg.m)]
    ]
    rho_em = basis.rep.lift_bivectors(W_em, sector="S+").cpu().numpy()
    for lbl, E_t in [("10_S", basis.E10_t), ("120_A", basis.E120_t), ("126bar_S", basis.E126_t)]:
        M_s = np.einsum("ka,aij->kij", singlets[lbl], E_t.cpu().numpy())
        inv_err = max(
            float(np.max(np.abs(np.einsum("ji,kjl->kil", g_m, M_s) + np.einsum("kij,jl->kil", M_s, g_m))))
            for g_m in rho_em
        )
        assert inv_err < 1e-13, f"{lbl} SU(3)xU(1)_em invariance err={inv_err:.3e}"

    # Verify unit Frobenius norm across all 10 canonical neutral Higgs operators
    canonical_names: tuple[CanonicalHiggsName, ...] = (
        "Hu_10", "Hd_10", "Sigma_u_126", "Sigma_d_126", "Delta_R_126", "Delta_L_126",
        "Phi_u_1_120", "Phi_u_15_120", "Phi_d_1_120", "Phi_d_15_120",
    )
    for cname in canonical_names:
        coords = sm_ana.canonical_vev_coords(cname)
        total_sq = sum(float(torch.sum(torch.abs(v) ** 2).item()) for v in coords.values())
        assert abs(total_sq - 1.0) < 1e-13, f"{cname} norm^2 = {total_sq}"

    # Verify 120_A Y = +/-1/2 and Pati-Salam (1,2,2)/(15,2,2) separation & SCPV Hermiticity
    m_120_u1 = sm_ana.extract_fermion_masses(sm_ana.M_Phi_u_1_120)
    m_120_u15 = sm_ana.extract_fermion_masses(sm_ana.M_Phi_u_15_120)
    m_120_d1 = sm_ana.extract_fermion_masses(sm_ana.M_Phi_d_1_120)
    m_120_d15 = sm_ana.extract_fermion_masses(sm_ana.M_Phi_d_15_120)
    assert m_120_u1.ratio_nuD_over_u is not None and abs(m_120_u1.ratio_nuD_over_u - 1.0) < 1e-12
    assert m_120_u15.ratio_nuD_over_u is not None and abs(m_120_u15.ratio_nuD_over_u - (-3.0)) < 1e-12
    assert m_120_d1.ratio_e_over_d is not None and abs(m_120_d1.ratio_e_over_d - 1.0) < 1e-12
    assert m_120_d15.ratio_e_over_d is not None and abs(m_120_d15.ratio_e_over_d - (-3.0)) < 1e-12
    # Pure imaginary antisymmetric Y120 + real 120_A VEVs must yield strictly Hermitian M_u, M_d, M_e, M_nu_D
    A_asym = torch.tensor([[0.0, 0.3, -0.2], [-0.3, 0.0, 0.5], [0.2, -0.5, 0.0]], dtype=torch.float64, device=dev)
    Y120_scpv = 1.0j * A_asym.to(torch.complex128)
    w120_real = torch.tensor([0.5, -0.3, 0.4, -0.7], dtype=torch.complex128, device=dev)
    v120_scpv = torch.einsum("k,ka->a", w120_real, torch.tensor(singlets["120_A"], dtype=torch.complex128, device=dev))
    m_scpv = sm_ana.extract_fermion_masses(basis.multi_generation_mass_matrix(Y120=Y120_scpv, v120=v120_scpv))
    for mat_f in (m_scpv.M_u, m_scpv.M_d, m_scpv.M_e, m_scpv.M_nu_D):
        assert float(np.max(np.abs(mat_f - mat_f.conj().T))) < 1e-14

    print(
        f"[PASS] SU(3)_C x U(1)_em-neutral VEV subspaces discovered & verified (<1e-13): "
        f"10_S={singlets['10_S'].shape[0]}, 120_A={singlets['120_A'].shape[0]} (Y=+/-1/2, PS 1/15), "
        f"126bar_S={singlets['126bar_S'].shape[0]}"
    )

    # Pure 10_H mass unification: M_nuD / M_u = +1, M_e / M_d = +1
    m_10 = sm_ana.extract_fermion_masses(170.0 * sm_ana.M_Hu_10 + 4.2 * sm_ana.M_Hd_10)
    assert m_10.color_universality_err < 1e-13
    assert m_10.ratio_nuD_over_u is not None and abs(m_10.ratio_nuD_over_u - 1.0) < 1e-12
    assert m_10.ratio_e_over_d is not None and abs(m_10.ratio_e_over_d - 1.0) < 1e-12

    # Pure 126bar_H Georgi-Jarlskog relation: M_nuD / M_u = -3, M_e / M_d = -3
    c_su = sm_ana.canonical_vev_coords("Sigma_u_126")
    assert float(torch.linalg.norm(c_su["v10"]).item()) < 1e-13
    assert float(torch.linalg.norm(c_su["v120"]).item()) < 1e-13
    m_126 = sm_ana.extract_fermion_masses(
        10.0 * sm_ana.M_Sigma_u_126 + 2.0 * sm_ana.M_Sigma_d_126 + 1e14 * sm_ana.M_Delta_R_126
    )
    assert m_126.color_universality_err < 1e-13
    assert m_126.ratio_nuD_over_u is not None and abs(m_126.ratio_nuD_over_u - (-3.0)) < 1e-12
    assert m_126.ratio_e_over_d is not None and abs(m_126.ratio_e_over_d - (-3.0)) < 1e-12
    # Type-I seesaw check with unit-Frobenius M_Sigma_u_126 (||M||_F = 1 => M_nuD = -30 / sqrt(24)):
    expected_mnu = -(((-30.0) / np.sqrt(24.0)) ** 2) / 1e14
    assert m_126.M_nu_light is not None and abs(m_126.M_nu_light[0, 0] - expected_mnu) < 1e-22
    print(
        f"[PASS] Exact Spin(10) Yukawa relations verified:\n"
        f"       10_H     : M_nuD/M_u = {m_10.ratio_nuD_over_u.real:+.1f}, M_e/M_d = {m_10.ratio_e_over_d.real:+.1f}\n"
        f"       126bar_H : M_nuD/M_u = {m_126.ratio_nuD_over_u.real:+.1f}, M_e/M_d = {m_126.ratio_e_over_d.real:+.1f} "
        f"(Georgi-Jarlskog), Type-I seesaw m_nu = {abs(m_126.M_nu_light[0, 0]):.2e} GeV"
    )

    # --- Test 4: Full Spin(10) Higgs Symmetry-Breaking Ladder -> BridgeMorphism ---
    u1_y_45 = sm_W[sm_names.index("U1_Y")]

    # Stage A: Real 10_H vector VEV -> SO(9) (dim 36)
    v10_real = torch.zeros(10, dtype=torch.complex128, device=dev)
    v10_real[0] = 1.0
    rep_so9 = analyze_higgs_breaking_pattern(
        basis, stage_name="SO10_to_SO9", yukawa_vev_matrices=[basis.contract_vev(v10=v10_real)]
    )
    assert rep_so9.accepted and rep_so9.unbroken_dim == 36 and rep_so9.irrep_dims_sorted == (16,)
    assert rep_so9.bridge.morphism_kind == "UV_TO_IR_SYMMETRY_BREAKING"

    # Stage B: Delta_R^0 in 126bar_H -> SU(5) (dim 24)
    rep_su5 = analyze_higgs_breaking_pattern(
        basis, stage_name="SO10_to_SU5", yukawa_vev_matrices=[sm_ana.M_Delta_R_126]
    )
    assert (
        rep_su5.accepted
        and rep_su5.unbroken_dim == 24
        and rep_su5.u1_center_dim == 0
        and rep_su5.irrep_dims_sorted == (10, 5, 1)
        and rep_su5.is_net_chiral
    )

    # Stage C: Delta_R^0 (126bar_H) + 45_Y -> Standard Model (dim 12)
    rep_sm = analyze_higgs_breaking_pattern(
        basis,
        stage_name="SO10_to_SM",
        yukawa_vev_matrices=[sm_ana.M_Delta_R_126],
        adjoint_45_vevs=[u1_y_45],
    )
    assert (
        rep_sm.accepted
        and rep_sm.unbroken_dim == 12
        and rep_sm.u1_center_dim == 1
        and rep_sm.irrep_dims_sorted == (6, 3, 3, 2, 1, 1)
        and rep_sm.is_net_chiral
        and all(len(c.central_u1_charges) == 1 for c in rep_sm.irrep_components)
    )

    # Stage D: Full EW Breaking -> SU(3)_C x U(1)_em (dim 9, vector-like)
    rep_em = analyze_higgs_breaking_pattern(
        basis,
        stage_name="SM_to_SU3_U1em",
        yukawa_vev_matrices=[sm_ana.M_Delta_R_126, sm_ana.M_Hu_10, sm_ana.M_Hd_10, sm_ana.M_Sigma_d_126],
        adjoint_45_vevs=[u1_y_45],
        mass_report=m_126,
    )
    assert (
        rep_em.accepted
        and rep_em.unbroken_dim == 9
        and rep_em.u1_center_dim == 1
        and rep_em.irrep_dims_sorted == (3, 3, 3, 3, 1, 1, 1, 1)
        and not rep_em.is_net_chiral
    )

    print("\n[PASS] Full Spin(10) Higgs Symmetry-Breaking Ladder & BridgeMorphisms verified:")
    for r in [rep_so9, rep_su5, rep_sm, rep_em]:
        print(
            f"       {r.stage_name:16s} | unbroken={r.unbroken_dim:2d} (U1={r.u1_center_dim}, "
            f"Goldstones={r.goldstone_count:2d}) | 16 -> {r.irrep_dims_sorted} | "
            f"chiral={str(r.is_net_chiral):5s} | hash={r.bridge_hash[:12]}..."
        )

