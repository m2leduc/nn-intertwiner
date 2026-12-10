from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

from intertwiner.clifford_bridge_proposer import (
    CliffordBivectorAlgebra,
)

SpinorSector = Literal["S+", "S-", "Dirac"]
IrrepReality = Literal["complex_chiral", "real", "pseudoreal", "reducible"]

# =============================================================================
# 1. Exact Brauer-Weyl Cl(p, q) Dirac & Weyl Spinor Representation (complex128)
# =============================================================================

def _kron_list(mats: Sequence[np.ndarray]) -> np.ndarray:
    out = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for m in mats:
        out = np.kron(out, m)
    return out

class CliffordSpinorRepresentation:
    r"""
    Exact complex128 Dirac and Weyl spinor representation of Cl(p, q):
      - {Gamma_j, Gamma_k} = 2 * eta_{jk} * I   (dim = 2^(floor(n/2)))
      - Sigma_alpha = 1/2 * Gamma_i * Gamma_j   (satisfies [Sigma_a, Sigma_b] = S^c_{ab} Sigma_c)
      - Gamma_chi = sigma_3^{\otimes r}         (exact diagonal chirality for even n = 2r)
      - Dirac intertwiner A                     (satisfies Sigma_alpha^\dagger A = -A Sigma_alpha)
    """

    def __init__(
        self,
        alg: CliffordBivectorAlgebra,
        *,
        max_n: int = 12,
    ) -> None:
        if alg.n > max_n:
            raise ValueError(
                f"Cl({alg.p},{alg.q}) has Dirac dim 2^{alg.n // 2}; raise max_n explicitly if intended."
            )
        self.alg = alg
        self.p = alg.p
        self.q = alg.q
        self.n = alg.n
        self.r = alg.n // 2
        self.dirac_dim = 1 << self.r
        self.is_even_dim = (self.n % 2 == 0)
        self.weyl_dim = self.dirac_dim // 2 if self.is_even_dim else self.dirac_dim
        self.device = alg.device

        # Pauli basis
        I2 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
        s1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        s2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
        s3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

        # 1. Construct Brauer-Weyl Gamma matrices
        gammas_np: list[np.ndarray] = []
        for k in range(self.r):
            factors_e = [s3] * k + [s1] + [I2] * (self.r - 1 - k)
            factors_o = [s3] * k + [s2] + [I2] * (self.r - 1 - k)
            g_even = _kron_list(factors_e)
            g_odd = _kron_list(factors_o)
            if alg.eta[2 * k] == -1:
                g_even = 1.0j * g_even
            if alg.eta[2 * k + 1] == -1:
                g_odd = 1.0j * g_odd
            gammas_np.append(g_even)
            gammas_np.append(g_odd)

        if not self.is_even_dim:
            g_last = _kron_list([s3] * self.r)
            if alg.eta[self.n - 1] == -1:
                g_last = 1.0j * g_last
            gammas_np.append(g_last)

        self.gammas_np = np.stack(gammas_np, axis=0)  # (n, D, D)
        self.gammas_t = torch.tensor(self.gammas_np, dtype=torch.complex128, device=self.device)

        # 2. Construct spin bivector generators Sigma_alpha = 1/2 * Gamma_i * Gamma_j
        sigmas_np = np.empty((alg.m, self.dirac_dim, self.dirac_dim), dtype=np.complex128)
        for alpha, (i, j) in enumerate(alg.bivector_pairs):
            sigmas_np[alpha] = 0.5 * (self.gammas_np[i] @ self.gammas_np[j])
        self.sigmas_np = sigmas_np
        self.sigmas_t = torch.tensor(sigmas_np, dtype=torch.complex128, device=self.device)

        # 3. Exact diagonal chirality matrix Gamma_chi & Weyl slices (even n only)
        if self.is_even_dim:
            self.gamma_chi_np: np.ndarray | None = _kron_list([s3] * self.r)
            self.gamma_chi_t: torch.Tensor | None = torch.tensor(
                self.gamma_chi_np, dtype=torch.complex128, device=self.device
            )
            self.s_plus_idx = np.array(
                [b for b in range(self.dirac_dim) if b.bit_count() % 2 == 0], dtype=np.int64
            )
            self.s_minus_idx = np.array(
                [b for b in range(self.dirac_dim) if b.bit_count() % 2 == 1], dtype=np.int64
            )
            self.sigmas_plus_t = self.sigmas_t[:, self.s_plus_idx, :][:, :, self.s_plus_idx].contiguous()
            self.sigmas_minus_t = self.sigmas_t[:, self.s_minus_idx, :][:, :, self.s_minus_idx].contiguous()
        else:
            self.gamma_chi_np = None
            self.gamma_chi_t = None
            self.s_plus_idx = np.arange(self.dirac_dim, dtype=np.int64)
            self.s_minus_idx = np.arange(self.dirac_dim, dtype=np.int64)
            self.sigmas_plus_t = self.sigmas_t
            self.sigmas_minus_t = self.sigmas_t

        # 4. Exact Dirac adjoint intertwiner A satisfying Sigma_alpha^H A = -A Sigma_alpha
        #    Phase (-i)^(q(q+1)/2) guarantees exact Hermiticity A^H = A for all q >= 0.
        A_np = np.eye(self.dirac_dim, dtype=np.complex128)
        for k, eta_k in enumerate(alg.eta):
            if eta_k == -1:
                A_np = A_np @ self.gammas_np[k]
        phase_pow = (self.q * (self.q + 1)) // 2
        A_np = ((-1.0j) ** phase_pow) * A_np
        self.dirac_A_np = A_np
        self.dirac_A_t = torch.tensor(A_np, dtype=torch.complex128, device=self.device)
        # Note: A preserves Weyl sectors iff q is even
        self.weyl_A_preserves_chirality = (self.q % 2 == 0)

    def sector_sigmas(self, sector: SpinorSector = "S+") -> torch.Tensor:
        if sector == "Dirac" or not self.is_even_dim:
            return self.sigmas_t
        if sector == "S+":
            return self.sigmas_plus_t
        if sector == "S-":
            return self.sigmas_minus_t
        raise ValueError(f"Unknown spinor sector: {sector!r}")

    def spin_rotor(self, theta: torch.Tensor, sector: SpinorSector = "Dirac") -> torch.Tensor:
        """
        Spin(p, q) rotor R = exp(sum_alpha theta_alpha * Sigma_alpha) acting on `sector`.
        Satisfies R * (X^a Sigma_a) * R^{-1} == (Ad_R X)^a Sigma_a identically.
        """
        sig = self.sector_sigmas(sector)
        gen = torch.einsum("a,aij->ij", theta.to(device=self.device, dtype=torch.complex128), sig)
        res: torch.Tensor = torch.linalg.matrix_exp(gen)
        return res

    def lift_bivectors(
        self,
        W: torch.Tensor | np.ndarray | Sequence[Sequence[Fraction]],
        sector: SpinorSector = "S+",
    ) -> torch.Tensor:
        """Lift bivector coordinates W of shape (d, m) into spinor matrices (d, dim_s, dim_s)."""
        if isinstance(W, torch.Tensor):
            W_t = W.to(device=self.device, dtype=torch.complex128)
        else:
            W_arr = np.array([[float(x) for x in row] for row in W], dtype=np.float64)
            if W_arr.size == 0:
                W_arr = np.zeros((0, self.alg.m), dtype=np.float64)
            W_t = torch.tensor(W_arr, dtype=torch.complex128, device=self.device)
        sig = self.sector_sigmas(sector)
        return torch.einsum("da,aij->dij", W_t, sig)

    def verify_clifford_axioms(self) -> dict[str, float]:
        """Return max numerical residuals for Clifford, Spin bracket, Weyl, and Dirac-A identities."""
        I_D = torch.eye(self.dirac_dim, dtype=torch.complex128, device=self.device)
        # 1. {Gamma_j, Gamma_k} = 2 eta_jk I
        max_cl = 0.0
        for j in range(self.n):
            for k in range(self.n):
                anti = self.gammas_t[j] @ self.gammas_t[k] + self.gammas_t[k] @ self.gammas_t[j]
                target = (2.0 * self.alg.eta[j] * I_D) if j == k else torch.zeros_like(I_D)
                max_cl = max(max_cl, float(torch.max(torch.abs(anti - target)).item()))

        # 2. [Sigma_a, Sigma_b] = S^c_{ab} Sigma_c
        comm = torch.einsum("aik,bkj->abij", self.sigmas_t, self.sigmas_t) - torch.einsum(
            "bik,akj->abij", self.sigmas_t, self.sigmas_t
        )
        rhs = torch.einsum("abc,cij->abij", self.alg.S_t.to(torch.complex128), self.sigmas_t)
        max_spin = float(torch.max(torch.abs(comm - rhs)).item())

        # 3. Sigma_a^H A + A Sigma_a = 0 and A^H = A
        adj_res = (
            self.sigmas_t.conj().transpose(-1, -2) @ self.dirac_A_t
            + self.dirac_A_t @ self.sigmas_t
        )
        max_dirac_A = float(torch.max(torch.abs(adj_res)).item())
        max_A_herm = float(torch.max(torch.abs(self.dirac_A_t - self.dirac_A_t.conj().T)).item())

        # 4. [Gamma_chi, Sigma_a] = 0, Gamma_chi^2 = I, {Gamma_chi, Gamma_j} = 0 (even n)
        max_chi = 0.0
        max_chi_sq = 0.0
        max_chi_anti = 0.0
        if self.gamma_chi_t is not None:
            chi_comm = self.gamma_chi_t @ self.sigmas_t - self.sigmas_t @ self.gamma_chi_t
            max_chi = float(torch.max(torch.abs(chi_comm)).item())
            max_chi_sq = float(torch.max(torch.abs(self.gamma_chi_t @ self.gamma_chi_t - I_D)).item())
            chi_anti = self.gamma_chi_t @ self.gammas_t + self.gammas_t @ self.gamma_chi_t
            max_chi_anti = float(torch.max(torch.abs(chi_anti)).item())

        return {
            "clifford_anticommutator_err": max_cl,
            "spin_bracket_err": max_spin,
            "dirac_adjoint_err": max_dirac_A,
            "dirac_A_hermiticity_err": max_A_herm,
            "weyl_chirality_err": max_chi,
            "gamma_chi_involution_err": max_chi_sq,
            "gamma_chi_anticommutator_err": max_chi_anti,
        }

# =============================================================================
# 2. Exact Spin(p, q)-Equivariant Spinor-Bivector PyTorch Layer
# =============================================================================

class SpinEquivariantSpinorBilinearLayer(nn.Module):
    """
    Exact Spin(p, q)-equivariant neural layer coupling spinors and bivectors:
      - forward_spinor(psi, B): maps (C_s spinors, C_b bivectors) -> C_out spinors
        via psi_out = W_lin(psi) + sum W_act (B^a Sigma_a) psi.
      - spinor_to_bivector(psi_1, psi_2): maps spinor pairs -> covariant bivectors
        B^alpha = grade0_diag[alpha] * (psi_1^H A Sigma_alpha psi_2), transforming
        exactly as B -> Ad_R B for ALL signatures (p, q).
    """

    _sig_sec: torch.Tensor
    _grade0_diag: torch.Tensor
    _A_sig_sec: torch.Tensor | None

    def __init__(
        self,
        spinor_rep: CliffordSpinorRepresentation,
        c_spin_in: int,
        c_biv_in: int,
        c_spin_out: int,
        sector: SpinorSector = "Dirac",
    ) -> None:
        super().__init__()
        self.rep = spinor_rep
        self.sector = sector
        dev = spinor_rep.device
        self.w_lin = nn.Parameter(
            torch.randn(c_spin_out, c_spin_in, dtype=torch.complex128, device=dev)
            * (1.0 / math.sqrt(c_spin_in))
        )
        self.w_act = nn.Parameter(
            torch.randn(c_spin_out, c_biv_in, c_spin_in, dtype=torch.complex128, device=dev)
            * (1.0 / math.sqrt(max(1, c_biv_in * c_spin_in)))
        )
        sig_sec = spinor_rep.sector_sigmas(sector)
        self.register_buffer("_sig_sec", sig_sec, persistent=False)
        self.register_buffer(
            "_grade0_diag",
            spinor_rep.alg.grade0_diag_t.to(device=dev, dtype=torch.complex128),
            persistent=False,
        )
        if sector == "Dirac" or not spinor_rep.is_even_dim:
            A_sec = spinor_rep.dirac_A_t
            A_sig: torch.Tensor | None = torch.einsum("ij,ajk->aik", A_sec, spinor_rep.sigmas_t)
        elif spinor_rep.weyl_A_preserves_chirality:
            idx = spinor_rep.s_plus_idx if sector == "S+" else spinor_rep.s_minus_idx
            A_sec = spinor_rep.dirac_A_t[idx][:, idx]
            A_sig = torch.einsum("ij,ajk->aik", A_sec, sig_sec)
        else:
            A_sig = None
        self.register_buffer("_A_sig_sec", A_sig, persistent=False)

    def forward_spinor(self, psi: torch.Tensor, bivectors: torch.Tensor) -> torch.Tensor:
        """
        psi:       (..., C_spin_in, dim_s) complex128
        bivectors: (..., C_biv_in, m)      float64 or complex128
        returns:   (..., C_spin_out, dim_s) complex128
        """
        dev = self.w_lin.device
        psi_c = psi.to(device=dev, dtype=torch.complex128)
        biv_c = bivectors.to(device=dev, dtype=torch.complex128)
        y_lin = torch.einsum("oi,...id->...od", self.w_lin, psi_c)
        # B_op[..., b, d, e] = sum_a B[..., b, a] * Sigma[a, d, e]
        B_op = torch.einsum("...ba,ade->...bde", biv_c, self._sig_sec)
        acted = torch.einsum("...bde,...ie->...bid", B_op, psi_c)
        y_act = torch.einsum("obi,...bid->...od", self.w_act, acted)
        return y_lin + y_act

    def spinor_to_bivector(self, psi_1: torch.Tensor, psi_2: torch.Tensor) -> torch.Tensor:
        """
        Covariant Spin(p, q) bilinear: B^alpha = grade0_diag[alpha] * (psi_1^H A Sigma_alpha psi_2).
        Note: A * Sigma_alpha is anti-Hermitian, so diagonal bilinears (psi_1 == psi_2) are purely imaginary
        (multiply by -i to obtain real-valued bivector expectation values).
        For even q, supports sector='S+'/'S-' directly; for odd q, use sector='Dirac'.
        """
        if self._A_sig_sec is None:
            raise ValueError(
                f"Cl({self.rep.p},{self.rep.q}) has odd q; Dirac intertwiner A mixes S+ and S-. "
                "Use sector='Dirac' for covariant spinor_to_bivector bilinears."
            )
        dev = self._A_sig_sec.device
        p1 = psi_1.to(device=dev, dtype=torch.complex128)
        p2 = psi_2.to(device=dev, dtype=torch.complex128)
        raw = torch.einsum("...i,aij,...j->...a", p1.conj(), self._A_sig_sec, p2)
        return raw * self._grade0_diag
