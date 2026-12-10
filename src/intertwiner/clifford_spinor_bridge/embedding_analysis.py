"""Spinor embedding analysis combining Schur decomposition and exact commutators."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

import numpy as np
import torch

from intertwiner.clifford_bridge_proposer import CommutingCheck

from .decomposition import (
    SpinorEmbeddingReport,
    decompose_and_analyze_spinor_rep,
)
from .spinor_rep import CliffordSpinorRepresentation, SpinorSector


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
      4. Vectorized 4D gravitational Tr(T_a), cubic Tr(T_a {T_b, T_c}), and
         non-perturbative Witten SU(2) global anomalies.
    """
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
    if d > 0 and spinor_rep.gamma_chi_t is not None:
        rho_dirac_t = spinor_rep.lift_bivectors(W_bivectors, sector="Dirac")
        chi_c = spinor_rep.gamma_chi_t @ rho_dirac_t - rho_dirac_t @ spinor_rep.gamma_chi_t
        weyl_err = float(torch.max(torch.abs(chi_c)).item())

    # 2. Run shared Schur decomposition & local + global anomaly checks
    decomp = decompose_and_analyze_spinor_rep(
        rho_sec_t, generator_names, f_np, tol=tol, seed=seed
    )

    checks_list = [
        CommutingCheck(
            source_op=f"spinor_{sector}_homomorphism",
            target_op="[rho(La), rho(Lb)] = f^c_ab rho(Lc)",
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
            discrepancy_norm=0.0 if decomp.anomaly_grav_max < decomp.grav_tol else decomp.anomaly_grav_max,
            exact_symbolic_match=(decomp.anomaly_grav_max < decomp.grav_tol),
        ),
        CommutingCheck(
            source_op=f"spinor_{sector}_cubic_anomaly",
            target_op="Tr(T_a {T_b, T_c}) = 0",
            discrepancy_norm=0.0 if decomp.anomaly_cubic_max < decomp.cubic_tol else decomp.anomaly_cubic_max,
            exact_symbolic_match=(decomp.anomaly_cubic_max < decomp.cubic_tol),
        ),
        CommutingCheck(
            source_op=f"spinor_{sector}_witten_su2_anomaly",
            target_op="pi_4(SU(2)) doublet parity = 0 (mod 2)",
            discrepancy_norm=float(abs(decomp.witten_su2_parity)),
            exact_symbolic_match=(decomp.witten_su2_parity == 0),
        ),
    ]
    if not decomp.schur_completeness_ok:
        checks_list.append(
            CommutingCheck(
                source_op=f"spinor_{sector}_schur_decomposition",
                target_op="complete invariant Schur decomposition",
                discrepancy_norm=max(decomp.schur_invariance_err, 1e-3),
                exact_symbolic_match=False,
            )
        )

    return SpinorEmbeddingReport(
        signature=(spinor_rep.p, spinor_rep.q, 0),
        sector=sector,
        sector_dim=D_s,
        homomorphism_err=hom_err,
        weyl_commutator_err=weyl_err,
        is_unitary_compact=decomp.is_unitary_compact,
        irrep_components=decomp.irrep_components,
        irrep_dims_sorted=decomp.irrep_dims_sorted,
        is_net_chiral=decomp.is_net_chiral,
        anomaly_grav_max=decomp.anomaly_grav_max,
        anomaly_cubic_max=decomp.anomaly_cubic_max,
        is_anomaly_free=decomp.is_anomaly_free,
        checks=tuple(checks_list),
        witten_su2_parity=decomp.witten_su2_parity,
        schur_completeness_ok=decomp.schur_completeness_ok,
    )
