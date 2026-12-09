from __future__ import annotations

import numpy as np
import torch

from intertwiner.clifford_spinor_bridge import (
    CliffordSpinorRepresentation,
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
