from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from pydantic import BaseModel, model_validator

from intertwiner.blackboard_ast import (
    ExactRational,
    ExprAST,
)
from intertwiner.gap_sla_branching import (
    BranchingTerm,
)

# =============================================================================
# 1. Blackboard Output Schemas (RGFlowSample, JetSpaceSample, Matter Specs)
# =============================================================================

FieldKind = Literal["weyl_fermion", "complex_scalar", "real_scalar"]


def conjugate_dynkin_weight(family: str, rank: int, weight: Sequence[int]) -> tuple[int, ...]:
    """Return the conjugate Dynkin weight -w_0(weight) for simple compact Lie algebra (family, rank)."""
    w = tuple(int(x) for x in weight)
    if len(w) != rank:
        raise ValueError(f"Weight {w} has length {len(w)}, expected rank {rank} for {family}{rank}.")
    if family == "A":
        return tuple(reversed(w))
    if family == "D" and (rank % 2 == 1) and rank >= 3:
        return (*w[:-2], w[-1], w[-2])
    if family == "E" and rank == 6:
        # Bourbaki E6 diagram involution swaps (1<->6) and (3<->5), fixing (2, 4).
        return (w[5], w[1], w[4], w[3], w[2], w[0])
    if family in ("B", "C", "D", "E", "F", "G"):
        return w
    raise ValueError(f"Unsupported simple Lie algebra family {family!r} (rank {rank}).")


def _simple_frobenius_schur(family: str, rank: int, weight: Sequence[int]) -> int:
    """
    Frobenius-Schur indicator for an irreducible representation of (family, rank):
      +1 = real (orthogonal), -1 = pseudoreal (symplectic), 0 = strictly complex.
    """
    w = tuple(int(x) for x in weight)
    if conjugate_dynkin_weight(family, rank, w) != w:
        return 0
    if family == "A":
        if rank % 4 == 1:
            return -1 if (w[rank // 2] % 2 == 1) else 1
        return 1
    if family == "B":
        if ((rank * (rank + 1)) // 2) % 2 == 1 and (w[-1] % 2 == 1):
            return -1
        return 1
    if family == "C":
        odd_sum = sum(w[i] for i in range(0, rank, 2))
        return -1 if (odd_sum % 2 == 1) else 1
    if family == "D":
        if rank % 4 == 2 and ((w[-2] + w[-1]) % 2 == 1):
            return -1
        return 1
    if family == "E" and rank == 7:
        # Bourbaki E7 Z_2 center acts nontrivially on nodes (2, 5, 7) -> indices (1, 4, 6).
        return -1 if ((w[1] + w[4] + w[6]) % 2 == 1) else 1
    return 1


def frobenius_schur_indicator(
    simple_factors: Sequence[tuple[str, int]],
    factor_weights: Sequence[Sequence[int]],
    u1_charges: Sequence[Fraction] = (),
) -> int:
    """
    Frobenius-Schur indicator of a product gauge representation (simple factors + U(1)s):
      +1 = strictly real, -1 = pseudoreal (symplectic), 0 = strictly complex.
    """
    if any(q != 0 for q in u1_charges):
        return 0
    if len(simple_factors) != len(factor_weights):
        raise ValueError(
            f"simple_factors length ({len(simple_factors)}) must match "
            f"factor_weights length ({len(factor_weights)})."
        )
    prod = 1
    for (fam, rk), w in zip(simple_factors, factor_weights, strict=True):
        fs = _simple_frobenius_schur(fam, rk, w)
        if fs == 0:
            return 0
        prod *= fs
    return prod


class MatterMultiplet(BaseModel):
    """One matter irrep under a ChainStageReport's active gauge group."""
    field_kind: FieldKind
    factor_weights: tuple[tuple[int, ...], ...]
    factor_dims: tuple[int, ...]
    u1_charges: tuple[ExactRational, ...] = ()
    multiplicity: int = 1
    label: str | None = None
    factor_families: tuple[tuple[str, int], ...] | None = None

    @model_validator(mode="after")
    def _validate_multiplet(self) -> MatterMultiplet:
        if len(self.factor_weights) != len(self.factor_dims):
            raise ValueError(
                f"MatterMultiplet factor_weights length ({len(self.factor_weights)}) "
                f"must match factor_dims length ({len(self.factor_dims)})."
            )
        for idx_w, w_tup in enumerate(self.factor_weights):
            if any(x < 0 for x in w_tup):
                raise ValueError(
                    f"MatterMultiplet factor_weights[{idx_w}] must be non-negative, got {w_tup}."
                )
        if any(d < 1 for d in self.factor_dims):
            raise ValueError(
                f"MatterMultiplet factor_dims must all be >= 1, got {self.factor_dims}."
            )
        if self.multiplicity < 0:
            raise ValueError(
                f"MatterMultiplet multiplicity must be >= 0, got {self.multiplicity}."
            )
        if self.field_kind == "real_scalar" and any(q.p != 0 for q in self.u1_charges):
            raise ValueError(
                "A real_scalar multiplet must be self-conjugate and cannot carry nonzero "
                f"U(1) charges (got {self.u1_charges}); use field_kind='complex_scalar'."
            )
        if self.factor_families is not None:
            if len(self.factor_families) != len(self.factor_weights):
                raise ValueError(
                    f"MatterMultiplet factor_families length ({len(self.factor_families)}) "
                    f"must match factor_weights length ({len(self.factor_weights)})."
                )
            if self.field_kind == "real_scalar":
                fs = frobenius_schur_indicator(
                    self.factor_families,
                    self.factor_weights,
                    [q.to_fraction() for q in self.u1_charges],
                )
                if fs != 1:
                    kind_str = "complex" if fs == 0 else "pseudoreal (symplectic)"
                    raise ValueError(
                        f"A real_scalar multiplet must be strictly real (Frobenius-Schur +1), "
                        f"got {kind_str} representation {self.factor_weights} under "
                        f"{self.factor_families}; use field_kind='complex_scalar'."
                    )
        return self

    @property
    def total_dim(self) -> int:
        d = 1
        for x in self.factor_dims:
            d *= x
        return d

    @classmethod
    def from_branching_term(
        cls, term: BranchingTerm, field_kind: FieldKind = "weyl_fermion", scale_mult: int = 1
    ) -> MatterMultiplet:
        return cls(
            field_kind=field_kind,
            factor_weights=term.factor_weights,
            factor_dims=term.factor_dims,
            u1_charges=tuple(
                ExactRational.from_fraction(q) for q in term.u1_charges
            ),
            multiplicity=term.multiplicity * scale_mult,
        )


def split_real_uv_scalar_terms(
    terms: Sequence[BranchingTerm],
    simple_factors: Sequence[tuple[str, int]],
    scale_mult: int,
    scalar_filter: Callable[[BranchingTerm], bool] | None,
) -> list[MatterMultiplet]:
    """
    Split a real UV scalar multiplet's branched irreps into real_scalar (Frobenius-Schur +1)
    and complex_scalar (conjugate pairs counted once, or paired pseudoreal irreps) with zero
    double-counting.
    """
    agg: dict[tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...]], tuple[int, BranchingTerm]] = {}
    for term in terms:
        key = (term.factor_weights, term.u1_charges)
        add_m = term.multiplicity * scale_mult
        if key in agg:
            agg[key] = (agg[key][0] + add_m, agg[key][1])
        else:
            agg[key] = (add_m, term)

    out: list[MatterMultiplet] = []
    visited: set[tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...]]] = set()
    for key, (mult_k, term_k) in agg.items():
        if key in visited:
            continue
        weights_k, qs_k = key
        conj_w = tuple(
            conjugate_dynkin_weight(fam, rk, w)
            for (fam, rk), w in zip(simple_factors, weights_k, strict=True)
        )
        conj_q = tuple(-q for q in qs_k)
        conj_key = (conj_w, conj_q)
        if conj_key == key:
            visited.add(key)
            if scalar_filter is not None and not scalar_filter(term_k):
                continue
            fs = frobenius_schur_indicator(simple_factors, weights_k, qs_k)
            if fs == 1:
                out.append(
                    MatterMultiplet(
                        field_kind="real_scalar",
                        factor_weights=term_k.factor_weights,
                        factor_dims=term_k.factor_dims,
                        u1_charges=tuple(ExactRational.from_fraction(q) for q in qs_k),
                        multiplicity=mult_k,
                        factor_families=tuple(simple_factors),
                    )
                )
            elif fs == -1:
                if mult_k % 2 != 0:
                    raise ValueError(
                        f"Pseudoreal branched irrep {weights_k} in uv_real_scalar_spectrum "
                        f"has odd multiplicity {mult_k}; cannot form a real scalar representation."
                    )
                out.append(
                    MatterMultiplet(
                        field_kind="complex_scalar",
                        factor_weights=term_k.factor_weights,
                        factor_dims=term_k.factor_dims,
                        u1_charges=tuple(ExactRational.from_fraction(q) for q in qs_k),
                        multiplicity=mult_k // 2,
                        factor_families=tuple(simple_factors),
                    )
                )
            else:  # pragma: no cover
                raise ValueError(f"Unexpected Frobenius-Schur indicator {fs} for self-conjugate irrep.")
        else:
            if conj_key not in agg or agg[conj_key][0] != mult_k:
                raise ValueError(
                    f"UV scalar branching term {key} lacks matching conjugate {conj_key} "
                    "with equal multiplicity; cannot treat as uv_real_scalar_spectrum."
                )
            visited.add(key)
            visited.add(conj_key)
            term_conj = agg[conj_key][1]
            keep_k = scalar_filter is None or scalar_filter(term_k)
            keep_c = scalar_filter is None or scalar_filter(term_conj)
            if not (keep_k or keep_c):
                continue
            chosen = term_k if keep_k else term_conj
            out.append(
                MatterMultiplet(
                    field_kind="complex_scalar",
                    factor_weights=chosen.factor_weights,
                    factor_dims=chosen.factor_dims,
                    u1_charges=tuple(ExactRational.from_fraction(q) for q in chosen.u1_charges),
                    multiplicity=mult_k,
                    factor_families=tuple(simple_factors),
                )
            )
    return out

class CouplingSymbolDecl(BaseModel):
    """Blackboard SymbolDecl for a gauge loop-coupling a_i = g_i^2 / (16 pi^2)."""
    name: str
    factor_kind: Literal["simple", "u1"]
    cartan_label: str
    gut_normalization_k: ExactRational | None = None
    dynkin_embedding_index: ExactRational | None = None

class RGFlowSample(BaseModel):
    """Matches DiscreteComplexSpec.rg_trajectory schema."""
    scale_log_mu: float
    couplings: dict[str, float]
    beta_estimates: dict[str, float] | None = None

class JetSpaceSample(BaseModel):
    """Exact FP64 jet prolongation (a, da/dt, d2a/dt2, ..., d^k a/dt^k) for SINDy."""
    scale_log_mu: float
    jet_order: int
    jets: dict[str, list[float]]  # jets[sym][r] == d^r a_sym / dt^r

class FixedPointCandidate(BaseModel):
    """Exact rational 2-loop gauge fixed point solving b_i + sum_j B_ij a_j^* = 0."""
    active_couplings: list[str]
    a_star: dict[str, ExactRational]
    g_star_approx: dict[str, float | None]
    is_physical_positive: bool
    is_perturbative: bool = False
    jacobian_eigenvalues_real: list[float] | None = None
    stability: Literal["IR_ATTRACTIVE", "UV_ATTRACTIVE", "SADDLE", "MARGINAL", "UNPHYSICAL"] | None = None

# =============================================================================
# 3. Exact 1-Loop & 2-Loop Machacek-Vaughn Beta-Function Generator
# =============================================================================

@dataclass(frozen=True)
class U1KineticMixingTensors:
    """
    GUT-normalized 1-loop and pure-gauge 2-loop multi-U(1) kinetic mixing tensors
    for Fonseca-Malinsky-Porod-Staub (2012) matrix evolution of A = G G^T / (16 pi^2).
    """

    simple_names: tuple[str, ...]
    u1_names: tuple[str, ...]
    b1_u1_norm: tuple[tuple[float, ...], ...]
    b2_simple_from_u1_norm: tuple[tuple[tuple[float, ...], ...], ...]
    b2_u1_from_simple_norm: tuple[tuple[tuple[float, ...], ...], ...]
    b2_u1_quartic_norm: tuple[tuple[tuple[tuple[float, ...], ...], ...], ...]


@dataclass(frozen=True)
class RGSystemSpec:
    stage_name: str
    couplings: tuple[CouplingSymbolDecl, ...]
    one_loop_b: dict[str, Fraction]
    two_loop_B: dict[str, dict[str, Fraction]]
    # Exact rational UNNORMALIZED 1-loop U(1) kinetic mixing trace
    # sum_R w_R * d_R * Q_a(R) * Q_b(R) (before dividing by sqrt(k_a * k_b),
    # which may be irrational). Use `kinetic_mixing_1loop_normalized` for the
    # GUT-normalized off-diagonal 1-loop beta coefficient b_{ab} / sqrt(k_a k_b).
    kinetic_mixing_1loop: dict[tuple[str, str], Fraction]
    has_kinetic_mixing: bool
    beta_asts_1loop: dict[str, ExprAST]
    beta_hashes_1loop: dict[str, str]
    beta_asts_2loop: dict[str, ExprAST]
    beta_hashes_2loop: dict[str, str]
    has_scalars: bool = False
    two_loop_yukawa_note: str | None = None
    u1_kinetic_mixing_tensors: U1KineticMixingTensors | None = None

    @property
    def coupling_names(self) -> list[str]:
        return [c.name for c in self.couplings]

    @property
    def kinetic_mixing_1loop_normalized(self) -> dict[tuple[str, str], float]:
        """Return GUT-normalized 1-loop U(1) kinetic mixing b_{ab}^{raw} / sqrt(k_a k_b)."""
        k_by_name = {
            c.name: float(c.gut_normalization_k.to_fraction())
            for c in self.couplings
            if c.factor_kind == "u1" and c.gut_normalization_k is not None
        }
        out: dict[tuple[str, str], float] = {}
        for (na, nb), raw_val in self.kinetic_mixing_1loop.items():
            ka = k_by_name.get(na, 1.0)
            kb = k_by_name.get(nb, 1.0)
            out[(na, nb)] = float(raw_val) / math.sqrt(ka * kb)
        return out

    def gut_boundary_a(self, alpha_gut: float) -> dict[str, float]:
        """
        Convert a unified UV fine-structure constant alpha_GUT = g_GUT^2 / (4 pi)
        into initial GUT-normalized loop couplings a_i = g_i^2 / (16 pi^2).
        """
        a_gut = alpha_gut / (4.0 * math.pi)
        out: dict[str, float] = {}
        for c in self.couplings:
            if c.factor_kind == "simple" and c.dynkin_embedding_index is not None:
                j_val = float(c.dynkin_embedding_index.to_fraction())
                if j_val <= 0.0:
                    raise ValueError(f"Non-positive Dynkin embedding index {j_val} for {c.name}.")
                out[c.name] = a_gut / j_val
            else:
                out[c.name] = a_gut
        return out

    def raw_gauge_couplings_g(self, a_map: dict[str, float]) -> dict[str, float]:
        """Convert GUT-normalized a_i back to physical g_i (undoing sqrt(k_alpha) on U(1))."""
        out: dict[str, float] = {}
        for c in self.couplings:
            a_val = float(a_map[c.name])
            if (not math.isfinite(a_val)) or a_val < 0.0:
                raise ValueError(
                    f"Unphysical loop coupling {c.name}={a_val}; must be finite and >= 0."
                )
            g_gut = math.sqrt(16.0 * (math.pi**2) * a_val)
            if c.factor_kind == "u1" and c.gut_normalization_k is not None:
                k_val = float(c.gut_normalization_k.to_fraction())
                out[c.name] = g_gut / math.sqrt(k_val)
            else:
                out[c.name] = g_gut
        return out
