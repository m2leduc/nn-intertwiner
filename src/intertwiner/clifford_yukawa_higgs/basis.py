from __future__ import annotations

import itertools
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

from intertwiner.clifford_bridge_proposer import (
    CliffordBivectorAlgebra,
)
from intertwiner.clifford_spinor_bridge import (
    CliffordSpinorRepresentation,
)

from .charge_conj import CliffordChargeConjugation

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
        if theta.is_complex() or not bool(torch.isfinite(theta).all().item()):
            raise ValueError("theta must be a real, finite tensor.")
        R = self.rep.spin_rotor(theta, sector="Dirac")
        R_inv = R.conj().T
        gam = self.rep.gammas_t  # (10, 32, 32)
        rot_gam = torch.einsum("ab,ibc,cd->iad", R_inv, gam, R)
        # O_{ij} = (1/32) Tr(Gamma_j^H (R^{-1} Gamma_i R)) = (1/32) sum_{a,b} (Gamma_j)_{ab}^* (rot_gam_i)_{ab}
        O_c = torch.einsum("jab,iab->ij", gam.conj(), rot_gam) / 32.0
        max_imag = float(torch.max(torch.abs(O_c.imag)).item())
        if max_imag >= 1e-12:
            raise RuntimeError(f"Non-real vector rotation matrix: max |Im O| = {max_imag:.3e}.")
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
