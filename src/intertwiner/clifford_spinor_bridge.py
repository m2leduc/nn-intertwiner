from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from intertwiner.blackboard_ast import (
    ExactRational,
    ExprAST,
    Rat,
    ast_to_gap,
)
from intertwiner.clifford_bridge_proposer import (
    BridgeMorphism,
    BridgeProposalReport,
    CliffordBivectorAlgebra,
    CliffordEmbeddingResult,
    CommutingCheck,
    hash_bridge_morphism,
    propose_clifford_bridge_morphism,
)
from intertwiner.gap_lie_verifier import normalize_structure_constants
from intertwiner.jet_sindy_poincare import DynamicalInvariantSpec, hash_dynamical_spec

SpinorSector = Literal["S+", "S-", "Dirac"]
IrrepReality = Literal["complex_chiral", "real", "pseudoreal"]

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
            self.gamma_chi_np: Optional[np.ndarray] = _kron_list([s3] * self.r)
            self.gamma_chi_t: Optional[torch.Tensor] = torch.tensor(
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
        A_np = np.eye(self.dirac_dim, dtype=np.complex128)
        for k, eta_k in enumerate(alg.eta):
            if eta_k == -1:
                A_np = A_np @ self.gammas_np[k]
        # Phase-adjust so A is Hermitian (A^H = A)
        phase_pow = (self.q * (self.q + 1)) // 2
        A_np = ((-1.0j) ** phase_pow) * A_np
        # Ensure exact Hermiticity up to sign
        if np.max(np.abs(A_np - A_np.conj().T)) > 1e-12:
            A_np = 1.0j * A_np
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
        gen = torch.einsum("a,aij->ij", theta.to(dtype=torch.complex128), sig)
        return torch.linalg.matrix_exp(gen)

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

        # 3. Sigma_a^H A + A Sigma_a = 0
        adj_res = (
            self.sigmas_t.conj().transpose(-1, -2) @ self.dirac_A_t
            + self.dirac_A_t @ self.sigmas_t
        )
        max_dirac_A = float(torch.max(torch.abs(adj_res)).item())

        # 4. [Gamma_chi, Sigma_a] = 0 (even n)
        max_chi = 0.0
        if self.gamma_chi_t is not None:
            chi_comm = self.gamma_chi_t @ self.sigmas_t - self.sigmas_t @ self.gamma_chi_t
            max_chi = float(torch.max(torch.abs(chi_comm)).item())

        return {
            "clifford_anticommutator_err": max_cl,
            "spin_bracket_err": max_spin,
            "dirac_adjoint_err": max_dirac_A,
            "weyl_chirality_err": max_chi,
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

    def forward_spinor(self, psi: torch.Tensor, bivectors: torch.Tensor) -> torch.Tensor:
        """
        psi:       (..., C_spin_in, dim_s) complex128
        bivectors: (..., C_biv_in, m)      float64 or complex128
        returns:   (..., C_spin_out, dim_s) complex128
        """
        sig = self.rep.sector_sigmas(self.sector)  # (m, D, D)
        y_lin = torch.einsum("oi,...id->...od", self.w_lin, psi)
        # B_op[..., b, d, e] = sum_a B[..., b, a] * Sigma[a, d, e]
        B_op = torch.einsum("...ba,ade->...bde", bivectors.to(torch.complex128), sig)
        acted = torch.einsum("...bde,...ie->...bid", B_op, psi)
        y_act = torch.einsum("obi,...bid->...od", self.w_act, acted)
        return y_lin + y_act

    def spinor_to_bivector(self, psi_1: torch.Tensor, psi_2: torch.Tensor) -> torch.Tensor:
        """
        Covariant Spin(p, q) bilinear: B^alpha = grade0_diag[alpha] * (psi_1^H A Sigma_alpha psi_2).
        For even q, supports sector='S+'/'S-' directly; for odd q, use sector='Dirac'.
        """
        if self.sector != "Dirac" and not self.rep.weyl_A_preserves_chirality:
            raise ValueError(
                f"Cl({self.rep.p},{self.rep.q}) has odd q; Dirac intertwiner A mixes S+ and S-. "
                "Use sector='Dirac' for covariant spinor_to_bivector bilinears."
            )
        if self.sector == "Dirac" or not self.rep.is_even_dim:
            A_sec = self.rep.dirac_A_t
            sig = self.rep.sigmas_t
        elif self.sector == "S+":
            idx = self.rep.s_plus_idx
            A_sec = self.rep.dirac_A_t[idx][:, idx]
            sig = self.rep.sigmas_plus_t
        else:
            idx = self.rep.s_minus_idx
            A_sec = self.rep.dirac_A_t[idx][:, idx]
            sig = self.rep.sigmas_minus_t

        A_sig = torch.einsum("ij,ajk->aik", A_sec, sig)  # (m, D, D)
        raw = torch.einsum("...i,aij,...j->...a", psi_1.conj(), A_sig, psi_2)
        return raw * self.rep.alg.grade0_diag_t.to(torch.complex128)

# =============================================================================
# 3. Schur Commutant Irrep Decomposition, Chirality & All-Channel Anomaly Engine
# =============================================================================

@dataclass(frozen=True)
class SpinorIrrepComponent:
    index: int
    dim: int
    reality: IrrepReality
    is_schur_irreducible: bool
    central_u1_charges: dict[str, ExactRational]
    quadratic_trace_norm: float
    conjugate_partner_index: Optional[int]  # Another component V_j ~= V_i^* if present

@dataclass(frozen=True)
class SpinorEmbeddingReport:
    signature: tuple[int, int, int]
    sector: SpinorSector
    sector_dim: int
    homomorphism_err: float
    weyl_commutator_err: float
    is_unitary_compact: bool
    irrep_components: tuple[SpinorIrrepComponent, ...]
    irrep_dims_sorted: tuple[int, ...]
    is_net_chiral: bool
    anomaly_grav_max: float
    anomaly_cubic_max: float
    is_anomaly_free: bool
    checks: tuple[CommutingCheck, ...]

def _snap_rational_clean(val: float, tol: float = 1e-5, max_den: int = 120) -> ExactRational:
    if abs(val) < 1e-9:
        return ExactRational(p=0, q=1)
    try:
        return ExactRational.from_float(val, tol=tol, max_denominator=max_den)
    except ValueError:
        return ExactRational.from_fraction(Fraction(val).limit_denominator(10**4))

def _commutant_nullspace(
    reps: np.ndarray, *, eig_tol: float = 1e-10
) -> np.ndarray:
    """
    Compute an orthonormal basis of End_g(V) = {X : X rho_a - rho_a X = 0}
    using the exact Hermitian Gram matrix G = sum_a M_a^H M_a in row-major order.
    Returns shape (k_comm, d_s, d_s).
    """
    d_gen, d_s, _ = reps.shape
    I_s = np.eye(d_s, dtype=np.complex128)
    n_sq = d_s * d_s
    G = np.zeros((n_sq, n_sq), dtype=np.complex128)
    for a in range(d_gen):
        # Row-major: vec(X rho - rho X) = (I (x) rho^T - rho (x) I) vec(X)
        M_a = np.kron(I_s, reps[a].T) - np.kron(reps[a], I_s)
        G += M_a.conj().T @ M_a

    evals, evecs = np.linalg.eigh(G)
    scale = max(float(evals[-1]), 1.0)
    null_idx = np.flatnonzero(evals < eig_tol * scale)
    return np.stack([evecs[:, idx].reshape(d_s, d_s) for idx in null_idx], axis=0)

def _intertwiner_conjugate_nullspace(
    rho_1: np.ndarray, rho_2: np.ndarray, *, eig_tol: float = 1e-10
) -> np.ndarray:
    """
    Solve rho_2(L_a) J - J rho_1(L_a)^* = 0 for J of shape (d_2, d_1).
    Row-major: (rho_2 (x) I_{d1} - I_{d2} (x) rho_1^H) vec(J) = 0.
    """
    d_gen, d1, _ = rho_1.shape
    _, d2, _ = rho_2.shape
    if d1 != d2:
        return np.zeros((0, d2, d1), dtype=np.complex128)
    I_d = np.eye(d1, dtype=np.complex128)
    n_sq = d1 * d1
    G = np.zeros((n_sq, n_sq), dtype=np.complex128)
    for a in range(d_gen):
        M_a = np.kron(rho_2[a], I_d) - np.kron(I_d, rho_1[a].conj().T)
        G += M_a.conj().T @ M_a

    evals, evecs = np.linalg.eigh(G)
    scale = max(float(evals[-1]), 1.0)
    null_idx = np.flatnonzero(evals < eig_tol * scale)
    if len(null_idx) == 0:
        return np.zeros((0, d1, d1), dtype=np.complex128)
    return np.stack([evecs[:, idx].reshape(d1, d1) for idx in null_idx], axis=0)

def _classify_irrep_reality(rho_sub: np.ndarray) -> IrrepReality:
    """Exact Frobenius-Schur classification via J rho^* = rho J and sign of J J^*."""
    null_J = _intertwiner_conjugate_nullspace(rho_sub, rho_sub)
    if null_J.shape[0] == 0:
        return "complex_chiral"
    # Pick first invertible J in nullspace (for an irrep dim == 1)
    J = null_J[0]
    if np.linalg.matrix_rank(J) < rho_sub.shape[1]:
        return "complex_chiral"
    JJstar = J @ J.conj()
    # By Schur's lemma, J J^* = c * I with real nonzero c
    c_real = float(np.real(np.trace(JJstar)) / rho_sub.shape[1])
    return "real" if c_real > 0 else "pseudoreal"

def analyze_spinor_embedding(
    spinor_rep: CliffordSpinorRepresentation,
    generator_names: Sequence[str],
    W_bivectors: torch.Tensor | np.ndarray | Sequence[Sequence[Fraction]],
    tensor_1based: dict[tuple[int, int, int], Fraction],
    *,
    sector: SpinorSector = "S+",
    tol: float = 1e-7,
    seed: int = 123,
) -> SpinorEmbeddingReport:
    """
    Lift a bivector embedding W: g_IR -> Lambda^2 Cl(p, q) onto a Dirac or Weyl
    spinor sector and verify:
      1. Exact spinor representation homomorphism & Weyl chirality commutativity.
      2. Basis-free Schur-commutant decomposition into irreducible submodules.
      3. Per-irrep reality (complex_chiral / real / pseudoreal), central U(1)
         charges, and net-chirality (absence of complete conjugate pairing).
      4. Vectorized 4D gravitational Tr(T_a) and cubic Tr(T_a {T_b, T_c}) anomalies.
    """
    rng = np.random.default_rng(seed)
    d = len(generator_names)

    # 1. Lift generators onto target spinor sector (and Dirac for Weyl check)
    rho_sec_t = spinor_rep.lift_bivectors(W_bivectors, sector=sector)  # (d, D_s, D_s)
    D_s = int(rho_sec_t.shape[1])

    # Check exact spinor homomorphism: [rho(La), rho(Lb)] = sum_c f^c_{ab} rho(Lc)
    f_np = np.zeros((d, d, d), dtype=np.float64)
    for (a1, b1, c1), val in tensor_1based.items():
        f_np[a1 - 1, b1 - 1, c1 - 1] = float(val)
    f_t = torch.tensor(f_np, dtype=torch.complex128, device=spinor_rep.device)

    comm_lhs = torch.einsum("aik,bkj->abij", rho_sec_t, rho_sec_t) - torch.einsum(
        "bik,akj->abij", rho_sec_t, rho_sec_t
    )
    comm_rhs = torch.einsum("abc,cij->abij", f_t, rho_sec_t)
    hom_err = float(torch.max(torch.abs(comm_lhs - comm_rhs)).item()) if d > 1 else 0.0

    # Check Weyl chirality commutativity on full Dirac space (even n)
    weyl_err = 0.0
    if spinor_rep.gamma_chi_t is not None:
        rho_dirac_t = spinor_rep.lift_bivectors(W_bivectors, sector="Dirac")
        chi_c = spinor_rep.gamma_chi_t @ rho_dirac_t - rho_dirac_t @ spinor_rep.gamma_chi_t
        weyl_err = float(torch.max(torch.abs(chi_c)).item())

    # Check whether lifted representation is anti-Hermitian (compact unitary real form)
    rho_np = rho_sec_t.detach().cpu().numpy()
    unitary_err = float(np.max(np.abs(rho_np + rho_np.conj().transpose(0, 2, 1))))
    is_unitary = unitary_err < 1e-8

    # 2. Vectorized 4D anomaly traces on Hermitian T_a = -i * rho(L_a)
    T_t = -1.0j * rho_sec_t  # (d, D_s, D_s)
    grav_traces = torch.einsum("aii->a", T_t)
    anom_grav_max = float(torch.max(torch.abs(grav_traces)).item())

    AB = torch.einsum("aij,bjk->abik", T_t, T_t)
    D_raw = torch.einsum("abik,cki->abc", AB, T_t)
    D_sym = D_raw + D_raw.transpose(1, 2)
    anom_cubic_max = float(torch.max(torch.abs(D_sym)).item())
    is_anom_free = (anom_grav_max < tol) and (anom_cubic_max < tol)

    # 3. Identify central / abelian U(1) generator indices (zero bracket with all others)
    central_indices = [
        a for a in range(d) if np.max(np.abs(f_np[a])) < 1e-12
    ]

    # 4. Decompose S_chi into irreducible submodules via Schur commutant
    comm_basis = _commutant_nullspace(rho_np, eig_tol=1e-10)
    subspaces: list[np.ndarray] = []  # Orthonormal columns P_i of shape (D_s, dim_i)

    if comm_basis.shape[0] <= 1:
        subspaces = [np.eye(D_s, dtype=np.complex128)]
    else:
        if is_unitary:
            # Build a generic Hermitian element in End_g(S_chi)
            weights = rng.normal(size=comm_basis.shape[0]) + 1.0j * rng.normal(size=comm_basis.shape[0])
            X_rand = np.tensordot(weights, comm_basis, axes=(0, 0))
            H_comm = 0.5 * (X_rand + X_rand.conj().T)
            evals, evecs = np.linalg.eigh(H_comm)
            # Group identical eigenvalues (tolerance scaled to spectrum spread)
            spread = max(float(evals[-1] - evals[0]), 1.0)
            cluster_tol = 1e-7 * spread
            start = 0
            while start < D_s:
                end = start
                while end + 1 < D_s and abs(evals[end + 1] - evals[start]) < cluster_tol:
                    end += 1
                subspaces.append(evecs[:, start : end + 1])
                start = end + 1
        else:
            # Non-unitary (e.g., Lorentz): use general eigendecomposition on random commutant element
            weights = rng.normal(size=comm_basis.shape[0]) + 1.0j * rng.normal(size=comm_basis.shape[0])
            C_rand = np.tensordot(weights, comm_basis, axes=(0, 0))
            evals, evecs = np.linalg.eig(C_rand)
            used = np.zeros(D_s, dtype=bool)
            spread = max(float(np.max(np.abs(evals))), 1.0)
            for i in range(D_s):
                if used[i]:
                    continue
                grp = [j for j in range(D_s) if (not used[j]) and abs(evals[j] - evals[i]) < 1e-7 * spread]
                for j in grp:
                    used[j] = True
                Q, _ = np.linalg.qr(evecs[:, grp])
                subspaces.append(Q)

    # Sort subspaces by descending dimension, then canonical U(1) charges
    sub_reps: list[np.ndarray] = []
    raw_meta: list[tuple[int, IrrepReality, bool, dict[str, ExactRational], float]] = []

    for P_i in subspaces:
        d_i = P_i.shape[1]
        rho_i = np.einsum("ji,ajk,kl->ail", P_i.conj(), rho_np, P_i)
        sub_comm = _commutant_nullspace(rho_i, eig_tol=1e-9)
        is_irred = (sub_comm.shape[0] == 1)
        reality = _classify_irrep_reality(rho_i)

        # Extract scalar eigenvalues of central U(1) generators (T_a = -i rho_i(L_a))
        u1_charges: dict[str, ExactRational] = {}
        for a in central_indices:
            T_sub = -1.0j * rho_i[a]
            q_val = float(np.real(np.trace(T_sub)) / d_i)
            u1_charges[generator_names[a]] = _snap_rational_clean(q_val)

        q_trace = float(np.sum(np.abs(rho_i) ** 2))
        sub_reps.append(rho_i)
        raw_meta.append((d_i, reality, is_irred, u1_charges, q_trace))

    # Stable canonical ordering of irreps: dim DESC, then sorted U(1) charges
    order = sorted(
        range(len(sub_reps)),
        key=lambda idx: (
            -raw_meta[idx][0],
            tuple(raw_meta[idx][3][generator_names[a]].to_fraction() for a in central_indices),
            -round(raw_meta[idx][4], 6),
        ),
    )
    sub_reps = [sub_reps[i] for i in order]
    raw_meta = [raw_meta[i] for i in order]

    # 5. Pair mutually conjugate complex irreps to determine net chirality
    n_comp = len(sub_reps)
    partner: list[Optional[int]] = [None] * n_comp
    for i in range(n_comp):
        if raw_meta[i][1] != "complex_chiral" or partner[i] is not None:
            continue
        for j in range(i + 1, n_comp):
            if raw_meta[j][1] != "complex_chiral" or partner[j] is not None:
                continue
            if raw_meta[i][0] != raw_meta[j][0]:
                continue
            inter = _intertwiner_conjugate_nullspace(sub_reps[i], sub_reps[j])
            if inter.shape[0] > 0 and np.linalg.matrix_rank(inter[0]) == raw_meta[i][0]:
                partner[i] = j
                partner[j] = i
                break

    components = tuple(
        SpinorIrrepComponent(
            index=i,
            dim=raw_meta[i][0],
            reality=raw_meta[i][1],
            is_schur_irreducible=raw_meta[i][2],
            central_u1_charges=raw_meta[i][3],
            quadratic_trace_norm=raw_meta[i][4],
            conjugate_partner_index=partner[i],
        )
        for i in range(n_comp)
    )

    is_net_chiral = any(
        c.reality == "complex_chiral" and c.conjugate_partner_index is None
        for c in components
    )

    checks = (
        CommutingCheck(
            source_op=f"spinor_{sector}_homomorphism",
            target_op=f"[rho(La), rho(Lb)] = f^c_ab rho(Lc)",
            discrepancy_norm=0.0 if hom_err < tol else hom_err,
            exact_symbolic_match=(hom_err < tol),
        ),
        CommutingCheck(
            source_op=f"weyl_chirality_commutator_{sector}",
            target_op="[Gamma_chi, rho(La)] = 0",
            discrepancy_norm=0.0 if weyl_err < tol else weyl_err,
            exact_symbolic_match=(weyl_err < tol),
        ),
        CommutingCheck(
            source_op=f"spinor_{sector}_grav_anomaly",
            target_op="Tr(T_a) = 0",
            discrepancy_norm=0.0 if anom_grav_max < tol else anom_grav_max,
            exact_symbolic_match=(anom_grav_max < tol),
        ),
        CommutingCheck(
            source_op=f"spinor_{sector}_cubic_anomaly",
            target_op="Tr(T_a {T_b, T_c}) = 0",
            discrepancy_norm=0.0 if anom_cubic_max < tol else anom_cubic_max,
            exact_symbolic_match=(anom_cubic_max < tol),
        ),
    )

    return SpinorEmbeddingReport(
        signature=(spinor_rep.p, spinor_rep.q, 0),
        sector=sector,
        sector_dim=D_s,
        homomorphism_err=hom_err,
        weyl_commutator_err=weyl_err,
        is_unitary_compact=is_unitary,
        irrep_components=components,
        irrep_dims_sorted=tuple(c.dim for c in components),
        is_net_chiral=is_net_chiral,
        anomaly_grav_max=anom_grav_max,
        anomaly_cubic_max=anom_cubic_max,
        is_anomaly_free=is_anom_free,
        checks=checks,
    )

# =============================================================================
# 4. BridgeMorphism Integration: Chiral Fermion Proposal & Verification Gate
# =============================================================================

@dataclass(frozen=True)
class ChiralBridgeProposalReport:
    bridge: BridgeMorphism
    bridge_hash: str
    bivector_report: BridgeProposalReport
    spinor_report: SpinorEmbeddingReport
    accepted: bool

def propose_chiral_clifford_bridge(
    dynamical_spec: DynamicalInvariantSpec,
    target_clifford_signature: tuple[int, int, int],
    *,
    sector: SpinorSector = "S+",
    require_net_chiral: bool = False,
    require_anomaly_free: bool = True,
    source_hash: Optional[str] = None,
    target_algebraic_hash: Optional[str] = None,
    num_restarts: int = 12,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> ChiralBridgeProposalReport:
    """
    End-to-end chiral BridgeMorphism proposer:
      1. Runs clifford_bridge_proposer.propose_clifford_bridge_morphism to find
         Phi: g_IR -> Lambda^2 Cl(p, q) and synthesize Clifford Casimirs.
      2. Lifts Phi into Cl(p, q)'s Dirac/Weyl spinor representation S_chi.
      3. Runs Schur-commutant irrep decomposition, chirality & anomaly gates.
      4. Appends exact spinor CommutingChecks and returns a re-hashed BridgeMorphism.
    """
    biv_rep = propose_clifford_bridge_morphism(
        dynamical_spec,
        target_clifford_signature,
        source_hash=source_hash,
        target_algebraic_hash=target_algebraic_hash,
        num_restarts=num_restarts,
        seed=seed,
        device=device,
    )
    p, q, _ = target_clifford_signature
    alg = CliffordBivectorAlgebra(p, q, device=device)
    spin_rep = CliffordSpinorRepresentation(alg)

    gen_names_opt = (
        [g.name for g in dynamical_spec.symmetry_generators]
        if dynamical_spec.symmetry_generators
        else None
    )
    gen_names, tensor_1b, _ = normalize_structure_constants(
        dynamical_spec.structure_constants or {}, generator_names=gen_names_opt
    )

    W_use = biv_rep.embedding.W_rational if biv_rep.embedding.W_rational is not None else biv_rep.embedding.W_float
    spinor_report = analyze_spinor_embedding(
        spin_rep, gen_names, W_use, tensor_1b, sector=sector, seed=seed
    )

    # Enrich BridgeMorphism with spinor checks & canonical sector dimension
    sym_dict = dict(biv_rep.bridge.symbol_dictionary)
    sym_dict[f"Spinor_{sector}_Dim"] = Rat(spinor_report.sector_dim)
    sym_dict[f"Spinor_{sector}_Irrep_Count"] = Rat(len(spinor_report.irrep_components))

    enriched_bridge = BridgeMorphism(
        source_hash=biv_rep.bridge.source_hash,
        target_hash=biv_rep.bridge.target_hash,
        morphism_kind=biv_rep.bridge.morphism_kind,
        symbol_dictionary=sym_dict,
        commuting_checks=list(biv_rep.bridge.commuting_checks) + list(spinor_report.checks),
        validity_constraints=list(biv_rep.bridge.validity_constraints),
    )

    accepted = (
        biv_rep.accepted
        and all(c.exact_symbolic_match for c in spinor_report.checks[:2])
        and (not require_anomaly_free or spinor_report.is_anomaly_free)
        and (not require_net_chiral or spinor_report.is_net_chiral)
    )
    return ChiralBridgeProposalReport(
        bridge=enriched_bridge,
        bridge_hash=hash_bridge_morphism(enriched_bridge),
        bivector_report=biv_rep,
        spinor_report=spinor_report,
        accepted=accepted,
    )

# =============================================================================
# 5. Canonical Cl(10, 0) Builders for Spin(10) -> SU(5)xU(1)_X & SMxU(1)_X
# =============================================================================

def _extract_exact_subalgebra_tensor(
    alg: CliffordBivectorAlgebra,
    W_rat: Sequence[Sequence[Fraction]],
) -> dict[tuple[int, int, int], Fraction]:
    """Compute exact 1-based structure constants f^c_{ab} for a closed bivector subalgebra."""
    d = len(W_rat)
    # Build (m x d) basis matrix in float64 to solve rational coordinates, then verify exactly
    B_np = np.array([[float(x) for x in row] for row in W_rat], dtype=np.float64).T  # (m, d)
    tensor: dict[tuple[int, int, int], Fraction] = {}
    for a in range(d):
        for b in range(a + 1, d):
            br = alg.exact_rational_bracket(W_rat[a], W_rat[b])
            if all(x == 0 for x in br):
                continue
            br_np = np.array([float(x) for x in br], dtype=np.float64)
            coords_f, _, _, _ = np.linalg.lstsq(B_np, br_np, rcond=None)
            coords_q = [_snap_rational_clean(float(c)).to_fraction() for c in coords_f]
            # Exact rational closure verification
            recon = [Fraction(0)] * alg.m
            for c, fc in enumerate(coords_q):
                if fc != 0:
                    for idx in range(alg.m):
                        recon[idx] += fc * W_rat[c][idx]
            if recon != br:
                raise ValueError(f"Subalgebra failed exact closure on pair ({a}, {b}).")
            for c, fc in enumerate(coords_q):
                if fc != 0:
                    tensor[(a + 1, b + 1, c + 1)] = fc
                    tensor[(b + 1, a + 1, c + 1)] = -fc
    return tensor

def build_spin10_u5_or_sm_bivectors(
    mode: Literal["su5_u1x", "sm_u1x"],
) -> tuple[CliffordBivectorAlgebra, list[str], list[list[Fraction]], dict[tuple[int, int, int], Fraction]]:
    """
    Construct exact rational bivectors inside Cl(10, 0) for:
      - mode="su5_u1x": SU(5) x U(1)_X  (25 generators; branches 16 -> 10_{-1} + 5bar_{+3} + 1_{-5})
      - mode="sm_u1x" : SU(3)_C x SU(2)_L x U(1)_Y x U(1)_X
                        (13 generators; branches 16 -> 1 full SM generation + nu_R)
    """
    alg = CliffordBivectorAlgebra(10, 0)
    F = Fraction

    def _biv(terms: dict[tuple[int, int], Fraction]) -> list[Fraction]:
        vec = [F(0)] * alg.m
        for (i, j), val in terms.items():
            vec[alg.pair_to_idx[(i, j)]] += val
        return vec

    names: list[str] = []
    W_rat: list[list[Fraction]] = []

    def _add_pair_ops(a: int, b: int, prefix: str) -> None:
        names.append(f"{prefix}_R{a}{b}")
        W_rat.append(_biv({(2 * a, 2 * b): F(1, 2), (2 * a + 1, 2 * b + 1): F(1, 2)}))
        names.append(f"{prefix}_I{a}{b}")
        W_rat.append(_biv({(2 * a, 2 * b + 1): F(1, 2), (2 * a + 1, 2 * b): F(-1, 2)}))

    if mode == "su5_u1x":
        for a in range(5):
            for b in range(a + 1, 5):
                _add_pair_ops(a, b, "SU5")
        for a in range(4):
            names.append(f"SU5_H{a}")
            W_rat.append(_biv({(2 * a, 2 * a + 1): F(1, 2), (2 * a + 2, 2 * a + 3): F(-1, 2)}))
        names.append("U1_X")
        W_rat.append(_biv({(2 * a, 2 * a + 1): F(-2, 1) for a in range(5)}))
    else:
        # SU(3)_C on complex planes {0, 1, 2}
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            _add_pair_ops(a, b, "SU3")
        names.extend(["SU3_H0", "SU3_H1"])
        W_rat.append(_biv({(0, 1): F(1, 2), (2, 3): F(-1, 2)}))
        W_rat.append(_biv({(2, 3): F(1, 2), (4, 5): F(-1, 2)}))
        # SU(2)_L on complex planes {3, 4}
        _add_pair_ops(3, 4, "SU2")
        names.append("SU2_H0")
        W_rat.append(_biv({(6, 7): F(1, 2), (8, 9): F(-1, 2)}))
        # Orthogonal U(1)_Y and U(1)_X
        names.append("U1_Y")
        W_rat.append(
            _biv({(0, 1): F(1, 3), (2, 3): F(1, 3), (4, 5): F(1, 3), (6, 7): F(-1, 2), (8, 9): F(-1, 2)})
        )
        names.append("U1_X")
        W_rat.append(_biv({(2 * a, 2 * a + 1): F(-2, 1) for a in range(5)}))

    tensor = _extract_exact_subalgebra_tensor(alg, W_rat)
    return alg, names, W_rat, tensor

# =============================================================================
# 6. Self-Test: Spin(3,1) Equivariance, Spin(10) 16 -> SU(5) & SM, End-to-End
# =============================================================================

if __name__ == "__main__":
    from intertwiner.jet_sindy_poincare import SymbolDecl

    # --- Test 1: Clifford Axioms + Spin(3,1) & Spin(10,0) Equivariant Layer ---
    for sig in [(3, 1), (10, 0)]:
        alg_s = CliffordBivectorAlgebra(*sig)
        rep_s = CliffordSpinorRepresentation(alg_s)
        ax = rep_s.verify_clifford_axioms()
        assert max(ax.values()) < 1e-14, (sig, ax)

        sec: SpinorSector = "Dirac" if sig == (3, 1) else "S+"
        layer = SpinEquivariantSpinorBilinearLayer(rep_s, c_spin_in=3, c_biv_in=2, c_spin_out=2, sector=sec)
        torch.manual_seed(42)
        D_sec = rep_s.dirac_dim if sec == "Dirac" else rep_s.weyl_dim
        psi_in = torch.randn(4, 3, D_sec, dtype=torch.complex128, device=alg_s.device)
        biv_in = torch.randn(4, 2, alg_s.m, dtype=torch.float64, device=alg_s.device)
        theta = torch.randn(alg_s.m, dtype=torch.float64, device=alg_s.device) * 0.25

        Ad_R = alg_s.spin_adjoint_matrix(theta)
        R_spin = rep_s.spin_rotor(theta, sector=sec)
        with torch.no_grad():
            # Equivariance of spinor-bivector action
            lhs_sp = layer.forward_spinor(
                torch.einsum("ij,...cj->...ci", R_spin, psi_in),
                biv_in @ Ad_R.T,
            )
            rhs_sp = torch.einsum("ij,...cj->...ci", R_spin, layer.forward_spinor(psi_in, biv_in))
            err_sp = float(torch.max(torch.abs(lhs_sp - rhs_sp)).item())

            # Equivariance of covariant spinor bilinear -> bivector
            p1, p2 = psi_in[:, 0, :], psi_in[:, 1, :]
            lhs_bi = layer.spinor_to_bivector(p1 @ R_spin.T, p2 @ R_spin.T)
            rhs_bi = layer.spinor_to_bivector(p1, p2) @ Ad_R.T.to(torch.complex128)
            err_bi = float(torch.max(torch.abs(lhs_bi - rhs_bi)).item())

        assert err_sp < 1e-12 and err_bi < 1e-12, (sig, err_sp, err_bi)
        print(
            f"[PASS] Cl{sig} Spinor ({sec}, dim={D_sec}): axioms<{max(ax.values()):.1e}, "
            f"action_eq={err_sp:.1e}, bilinear_eq={err_bi:.1e}"
        )

    # --- Test 2: Chiral 16 of Spin(10) -> SU(5) x U(1)_X ---
    alg10, su5_names, su5_W, su5_sc = build_spin10_u5_or_sm_bivectors("su5_u1x")
    spin10 = CliffordSpinorRepresentation(alg10)

    rep_su5_plus = analyze_spinor_embedding(spin10, su5_names, su5_W, su5_sc, sector="S+")
    rep_su5_dirac = analyze_spinor_embedding(spin10, su5_names, su5_W, su5_sc, sector="Dirac")

    assert rep_su5_plus.irrep_dims_sorted == (10, 5, 1), rep_su5_plus.irrep_dims_sorted
    assert rep_su5_plus.is_net_chiral and rep_su5_plus.is_anomaly_free
    assert not rep_su5_dirac.is_net_chiral, "Dirac 32 = 16 + 16bar must be vector-like!"
    print("\n[PASS] Spin(10) Weyl 16 (S+) -> SU(5) x U(1)_X verified directly in PyTorch:")
    for comp in rep_su5_plus.irrep_components:
        q_str = {k: f"{v.p}/{v.q}" for k, v in comp.central_u1_charges.items()}
        print(f"       dim={comp.dim:2d} | {comp.reality:14s} | U1={q_str} | schur_irred={comp.is_schur_irreducible}")
    print(f"       anomalies: grav={rep_su5_plus.anomaly_grav_max:.1e}, cubic={rep_su5_plus.anomaly_cubic_max:.1e}, "
          f"net_chiral(16)={rep_su5_plus.is_net_chiral}, net_chiral(32)={rep_su5_dirac.is_net_chiral}")

    # --- Test 3: Chiral 16 of Spin(10) -> Standard Model x U(1)_X ---
    _, sm_names, sm_W, sm_sc = build_spin10_u5_or_sm_bivectors("sm_u1x")
    rep_sm_plus = analyze_spinor_embedding(spin10, sm_names, sm_W, sm_sc, sector="S+")
    assert rep_sm_plus.irrep_dims_sorted == (6, 3, 3, 2, 1, 1), rep_sm_plus.irrep_dims_sorted
    assert rep_sm_plus.is_net_chiral and rep_sm_plus.is_anomaly_free
    print("\n[PASS] Spin(10) Weyl 16 (S+) -> SU(3)_C x SU(2)_L x U(1)_Y x U(1)_X verified:")
    for comp in rep_sm_plus.irrep_components:
        q_str = {k: f"{v.p}/{v.q}" for k, v in comp.central_u1_charges.items()}
        print(f"       dim={comp.dim:2d} | {comp.reality:14s} | charges={q_str}")
    print(f"       all 13^3 cubic & grav anomaly traces vanish: max_cubic={rep_sm_plus.anomaly_cubic_max:.1e}")

    # --- Test 4: End-to-End Chiral BridgeMorphism from DynamicalInvariantSpec ---
    ew_spec = DynamicalInvariantSpec(
        source_complex_hash="ir_su2_u1_attractor",
        phase_symbols=[SymbolDecl(name="x")],
        jet_order=1,
        ambient_dim=1,
        intrinsic_dim_est=1.0,
        invariant_count_gap=0,
        noise_scale_plateau=(0.01, 0.1),
        structure_constants={
            "T1,T2->T3": ExactRational(p=1, q=1),
            "T2,T3->T1": ExactRational(p=1, q=1),
            "T3,T1->T2": ExactRational(p=1, q=1),
            "Y,Y->Y": ExactRational(p=0, q=1),
        },
    )
    chiral_prop = propose_chiral_clifford_bridge(
        ew_spec,
        (4, 0, 0),
        sector="S+",
        require_anomaly_free=True,
        num_restarts=10,
        seed=5,
    )
    assert chiral_prop.accepted, chiral_prop.bridge.commuting_checks
    print(
        f"\n[PASS] End-to-end BridgeMorphism into Cl(4,0) S+ accepted: "
        f"irrep_dims={chiral_prop.spinor_report.irrep_dims_sorted}, "
        f"checks={len(chiral_prop.bridge.commuting_checks)}, "
        f"hash={chiral_prop.bridge_hash[:12]}..."
    )

