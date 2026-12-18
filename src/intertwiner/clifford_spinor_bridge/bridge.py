from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np
import torch

from intertwiner.blackboard_ast import (
    Rat,
)
from intertwiner.clifford_bridge_proposer import (
    BridgeMorphism,
    BridgeProposalReport,
    CliffordBivectorAlgebra,
    CommutingCheck,
    hash_bridge_morphism,
    propose_clifford_bridge_morphism,
)
from intertwiner.gap_lie_verifier import normalize_structure_constants
from intertwiner.jet_sindy_poincare import DynamicalInvariantSpec

from .decomposition import SpinorEmbeddingReport, _snap_rational_clean
from .embedding_analysis import analyze_spinor_embedding
from .spinor_rep import CliffordSpinorRepresentation, SpinorSector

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
    source_hash: str | None = None,
    target_algebraic_hash: str | None = None,
    num_restarts: int = 12,
    seed: int = 42,
    device: torch.device | None = None,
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

    if (
        not biv_rep.accepted
        and biv_rep.embedding.W_rational is None
        and (biv_rep.embedding.W_float.size == 0 or float(np.linalg.norm(biv_rep.embedding.W_float)) < 1e-12)
    ):
        D_s = spin_rep.dirac_dim if (sector == "Dirac" or not spin_rep.is_even_dim) else spin_rep.weyl_dim
        spinor_report = SpinorEmbeddingReport(
            signature=(p, q, 0),
            sector=sector,
            sector_dim=D_s,
            homomorphism_err=float("inf"),
            weyl_commutator_err=0.0,
            is_unitary_compact=(q == 0),
            irrep_components=(),
            irrep_dims_sorted=(),
            is_net_chiral=False,
            anomaly_grav_max=0.0,
            anomaly_cubic_max=0.0,
            is_anomaly_free=False,
            checks=(
                CommutingCheck(
                    source_op=f"spinor_{sector}_homomorphism",
                    target_op="requires non-trivial bivector embedding",
                    discrepancy_norm=1.0,
                    exact_symbolic_match=False,
                ),
            ),
            witten_su2_parity=0,
            schur_completeness_ok=False,
        )
    else:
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
        metric_axioms=list(biv_rep.bridge.metric_axioms),
    )

    structural_ops = {f"spinor_{sector}_homomorphism", f"weyl_chirality_commutator_{sector}"}
    structural_checks = [c for c in spinor_report.checks if c.source_op in structural_ops]
    # Guard against vacuous truth: with no structural checks emitted, all() would be
    # True and a missing homomorphism/chirality check would silently pass.
    structural_ok = bool(structural_checks) and all(c.exact_symbolic_match for c in structural_checks)
    accepted = (
        biv_rep.accepted
        and structural_ok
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
    elif mode == "sm_u1x":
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
    else:
        raise ValueError(f"Unknown mode {mode!r}; expected 'su5_u1x' or 'sm_u1x'.")

    tensor = _extract_exact_subalgebra_tensor(alg, W_rat)
    return alg, names, W_rat, tensor
