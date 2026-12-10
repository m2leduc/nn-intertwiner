from __future__ import annotations

import math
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

class MatterMultiplet(BaseModel):
    """One matter irrep under a ChainStageReport's active gauge group."""
    field_kind: FieldKind
    factor_weights: tuple[tuple[int, ...], ...]
    factor_dims: tuple[int, ...]
    u1_charges: tuple[ExactRational, ...] = ()
    multiplicity: int = 1
    label: str | None = None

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
