"""Reviewed exceptions to the physics lint rules.

Every entry documents *why* the flagged construct is mathematically correct at that site.
Entries are keyed by ``(rule_id, path, scope, detail)`` (no line numbers, so they survive
unrelated edits). Entries that no longer match any finding are reported as stale and fail
the gate, so this list can never silently outlive the code it justifies.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["ALLOWLIST", "AllowEntry"]


@dataclass(frozen=True)
class AllowEntry:
    rule_id: str
    path: str
    scope: str
    detail: str
    reason: str

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.rule_id, self.path, self.scope, self.detail)


_CSB = "src/intertwiner/clifford_spinor_bridge"

ALLOWLIST: tuple[AllowEntry, ...] = (
    # --- PL001: nullspaces of provably real matrices (conj() is the identity) -------------
    AllowEntry(
        "PL001", f"{_CSB}/decomposition.py", "decompose_and_analyze_spinor_rep", "Vt_c",
        "M_center is reshaped from the real float64 structure-constant tensor f_np; real SVD.",
    ),
    AllowEntry(
        "PL001", f"{_CSB}/witten.py", "_decompose_semisimple_real_ideals", "Vt_a",
        "A_x = tensordot(real x, real ad_ss) is real; the Cartan basis ker(A_x) is a real SVD nullspace.",
    ),
    AllowEntry(
        "PL001", "src/intertwiner/clifford_yukawa_higgs/higgs_breaking.py",
        "analyze_higgs_breaking_pattern", "Vt",
        "C_sys stacks real (45, 45) commutator matrices built from real S_np; real SVD nullspace.",
    ),
    # --- PL002: U-only SVDs that are range bases / left rotations, never Takagi factors ----
    AllowEntry(
        "PL002", f"{_CSB}/decomposition.py", "decompose_and_analyze_spinor_rep", "evecs[:, grp]",
        "Left singular vectors only orthonormalize the span of a degenerate eigenvector group.",
    ),
    AllowEntry(
        "PL002", f"{_CSB}/witten.py", "_decompose_semisimple_real_ideals", "M_comp",
        "Real column span basis of a simple ideal (range of M_comp); not a mass matrix.",
    ),
    AllowEntry(
        "PL002", f"{_CSB}/witten.py", "_compute_witten_su2_parity", "M_br",
        "Real basis of the derived algebra [g, g] = im(M_br); not a mass matrix.",
    ),
    AllowEntry(
        "PL002", f"{_CSB}/witten.py", "_compute_witten_su2_parity", "K_der",
        "Real symmetric Killing form: complement of rad(K_der) via its range basis.",
    ),
    AllowEntry(
        "PL002", "src/intertwiner/rg_gauge_yukawa/observables.py",
        "extract_low_energy_observables._svd_asc", "M",
        "Applied only to Dirac mass matrices M_u, M_d, M_e (left-handed rotations); M_nu uses Takagi.",
    ),
    AllowEntry(
        "PL002", "src/intertwiner/rg_gauge_yukawa/takagi.py", "takagi_factorization", "M_sym",
        "Initial SVD inside the canonical Autonne-Takagi algorithm; phases are fixed afterwards.",
    ),
    AllowEntry(
        "PL002", "src/intertwiner/spin10_leptogenesis_cosmo/cosmo.py",
        "evaluate_cosmology_and_0nubb", "boundary.Y_e",
        "Charged-lepton left rotation from Dirac Y_e, matching the canonical observables extractor.",
    ),
    AllowEntry(
        "PL002", "src/intertwiner/spin10_leptogenesis_cosmo/cp_asymmetry.py",
        "compute_active_rhn_cp_block", "Y_e.astype(np.complex128)",
        "Charged-lepton left rotation from Dirac Y_e, matching the canonical observables extractor.",
    ),
    AllowEntry(
        "PL002", "src/intertwiner/spin10_yukawa_observables/takagi_torch.py", "_svd_ascending", "M",
        "Used for Dirac M_u/M_d/M_e rotations, singular values of M_R, and as the Takagi seed whose "
        "phases are fixed by U^H M U^* in the batched Takagi forward pass.",
    ),
    # --- PL003: explicit inverses on verified non-degenerate small matrices ---------------
    AllowEntry(
        "PL003", f"{_CSB}/witten.py", "_decompose_semisimple_real_ideals", "K_h",
        "K_h is the symmetrized r x r Killing form on a Cartan candidate, accepted only after its "
        "smallest singular value passes a relative non-degeneracy threshold; K_h^{-1} is reused.",
    ),
)
