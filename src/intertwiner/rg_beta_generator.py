from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

from pydantic import BaseModel, model_validator

from intertwiner.blackboard_ast import (
    ExactRational,
    ExprAST,
    Op,
    Rat,
    Sym,
    ast_to_gap,
    canonicalize_ast,
    hash_expr_ast,
)
from intertwiner.gap_sla_branching import (
    BranchingTerm,
    ChiralMultiplet,
    exact_dynkin_index,
    fundamental_weight_gram_matrix,
    invert_rational_matrix,
)
from intertwiner.gap_sla_chain import (
    ChainStageReport,
    matvec_q,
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
    jacobian_eigenvalues_real: list[float] | None = None
    stability: Literal["IR_ATTRACTIVE", "UV_ATTRACTIVE", "SADDLE", "MARGINAL", "UNPHYSICAL"] | None = None

# =============================================================================
# 2. Exact Bourbaki Bilinear Forms & Lie Group Invariants (C2(G), C2(R), T(R))
# =============================================================================

def dual_coxeter_number(family: str, rank: int) -> int:
    """Exact C2(adj) = h^vee normalized to long roots squared length (theta, theta) = 2."""
    fam = family.upper()
    if fam == "A":
        if rank < 1:
            raise ValueError(f"Unsupported simple Lie algebra {family}{rank}.")
        return rank + 1
    if fam == "B":
        if rank < 1:
            raise ValueError(f"Unsupported simple Lie algebra {family}{rank}.")
        if rank == 1:
            return 2  # B_1 ~= A_1 ~= su(2)
        return 2 * rank - 1
    if fam == "C":
        if rank < 1:
            raise ValueError(f"Unsupported simple Lie algebra {family}{rank}.")
        return rank + 1
    if fam == "D":
        if rank < 3:
            raise ValueError(f"D_{rank} is not simple; decompose into A1/U1 first.")
        return 2 * rank - 2
    exceptional = {("E", 6): 12, ("E", 7): 18, ("E", 8): 30, ("F", 4): 9, ("G", 2): 4}
    if (fam, rank) in exceptional:
        return exceptional[(fam, rank)]
    raise ValueError(f"Unsupported simple Lie algebra {family}{rank}.")

def bourbaki_bilinear_matrix(family: str, rank: int) -> list[list[Fraction]]:
    """
    Canonical Bourbaki simple-root inner-product matrix B_ij = (alpha_i, alpha_j)
    normalized so long roots have squared length 2.
    """
    fam = family.upper()
    F = Fraction
    if rank < 1:
        raise ValueError(f"Unsupported simple Lie algebra {family}{rank}.")
    mat = [[F(0) for _ in range(rank)] for _ in range(rank)]

    if fam == "A":
        for i in range(rank):
            mat[i][i] = F(2)
            if i + 1 < rank:
                mat[i][i + 1] = mat[i + 1][i] = F(-1)
    elif fam == "B":
        if rank == 1:
            mat[0][0] = F(2)  # B_1 ~= A_1: sole root has squared length 2
        else:
            for i in range(rank):
                mat[i][i] = F(1) if i == rank - 1 else F(2)
                if i + 1 < rank:
                    mat[i][i + 1] = mat[i + 1][i] = F(-1)
    elif fam == "C":
        for i in range(rank):
            mat[i][i] = F(2) if i == rank - 1 else F(1)
            if i + 1 < rank:
                edge = F(-1) if i == rank - 2 else F(-1, 2)
                mat[i][i + 1] = mat[i + 1][i] = edge
    elif fam == "D":
        if rank < 3:
            raise ValueError(f"D_{rank} is not simple; decompose into A1/U1 first.")
        for i in range(rank):
            mat[i][i] = F(2)
        for i in range(rank - 3):
            mat[i][i + 1] = mat[i + 1][i] = F(-1)
        mat[rank - 3][rank - 2] = mat[rank - 2][rank - 3] = F(-1)
        mat[rank - 3][rank - 1] = mat[rank - 1][rank - 3] = F(-1)
    elif fam == "E" and rank in {6, 7, 8}:
        for i in range(rank):
            mat[i][i] = F(2)
        # Bourbaki E_n edges: (1,3), (2,4), (3,4), (4,5), ..., (n-1,n) [0-indexed]
        edges = [(0, 2), (1, 3), (2, 3)] + [(i, i + 1) for i in range(3, rank - 1)]
        for u, v in edges:
            mat[u][v] = mat[v][u] = F(-1)
    elif fam == "F" and rank == 4:
        mat = [
            [F(2), F(-1), F(0), F(0)],
            [F(-1), F(2), F(-1), F(0)],
            [F(0), F(-1), F(1), F(-1, 2)],
            [F(0), F(0), F(-1, 2), F(1)],
        ]
    elif fam == "G" and rank == 2:
        mat = [[F(2, 3), F(-1)], [F(-1), F(2)]]
    else:
        raise ValueError(f"Unsupported simple Lie algebra {family}{rank}.")

    return mat

def exact_quadratic_casimir(
    dynkin_labels: Sequence[int], weight_gram: Sequence[Sequence[Fraction]]
) -> Fraction:
    """Exact C2(lambda) = 1/2 * (lambda, lambda + 2*rho) with (theta, theta) = 2."""
    if all(x == 0 for x in dynkin_labels):
        return Fraction(0, 1)
    r = len(dynkin_labels)
    lam = [Fraction(x) for x in dynkin_labels]
    lam_plus_2rho = [Fraction(x + 2) for x in dynkin_labels]
    total = Fraction(0, 1)
    for i in range(r):
        if lam[i] == 0:
            continue
        total += lam[i] * sum(weight_gram[i][j] * lam_plus_2rho[j] for j in range(r))
    return total / 2

# =============================================================================
# 3. Exact 1-Loop & 2-Loop Machacek-Vaughn Beta-Function Generator
# =============================================================================

@dataclass(frozen=True)
class RGSystemSpec:
    stage_name: str
    couplings: tuple[CouplingSymbolDecl, ...]
    one_loop_b: dict[str, Fraction]
    two_loop_B: dict[str, dict[str, Fraction]]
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

def _build_beta_ast(
    sym_name: str,
    b_i: Fraction,
    B_row: dict[str, Fraction] | None,
    all_names: Sequence[str],
) -> tuple[ExprAST, str]:
    """
    Build exact ExprAST for:
        d(a_i)/dt = 2*b_i*a_i^2 + sum_j 2*B_ij * a_i^2 * a_j
    Canonicalized with make_monic=False so physical rational prefactors survive.
    """
    a_i = Sym(sym_name)
    a_i_sq = Op("pow", a_i, Rat(2))
    terms: list[ExprAST] = []

    c1 = Fraction(2, 1) * b_i
    if c1 != 0:
        terms.append(Op("mul", ExprAST(op="rat", value=ExactRational.from_fraction(c1)), a_i_sq))

    if B_row is not None:
        for other in all_names:
            c2 = Fraction(2, 1) * B_row.get(other, Fraction(0))
            if c2 == 0:
                continue
            r_ast = ExprAST(op="rat", value=ExactRational.from_fraction(c2))
            if other == sym_name:
                terms.append(Op("mul", r_ast, Op("pow", a_i, Rat(3))))
            else:
                terms.append(Op("mul", r_ast, a_i_sq, Sym(other)))

    raw_ast = Rat(0) if not terms else (terms[0] if len(terms) == 1 else ExprAST(op="add", args=terms))
    canon = canonicalize_ast(raw_ast, make_monic=False)
    _, digest = hash_expr_ast(canon, make_monic=False)
    return canon, digest

def build_rg_system_from_stage(
    stage: ChainStageReport,
    uv_fermion_spectrum: Sequence[ChiralMultiplet] = (),
    *,
    uv_scalar_spectrum: Sequence[ChiralMultiplet] = (),
    extra_ir_matter: Sequence[MatterMultiplet] = (),
    fermion_filter: Callable[[BranchingTerm], bool] | None = None,
    scalar_filter: Callable[[BranchingTerm], bool] | None = None,
    coupling_name_prefix: str = "a_",
) -> RGSystemSpec:
    """
    Consume a verified ChainStageReport and compute exact 1-loop & pure-gauge
    (zero-Yukawa) 2-loop Machacek-Vaughn gauge coupling beta functions in
    GUT-normalized loop variables a_i = g_i^2 / (16 pi^2).

    Scope note: When scalar multiplets are present (e.g., Higgs fields), 2-loop
    Yukawa feedback terms ``-C_{ak} Y_k^2`` are omitted because Yukawa matrices
    are not part of the pure-gauge spectrum specification. For coupled 2-loop
    gauge-Yukawa-quartic running, use ``rg_gauge_yukawa.py``.
    """
    simple_factors = stage.active_simple_factors
    u1_labels = stage.u1_labels
    n_simple = len(simple_factors)
    n_u1 = len(u1_labels)

    # 1. Assemble canonical coupling declarations
    couplings: list[CouplingSymbolDecl] = []
    stage_d_idx = stage.active_dynkin_embedding_indices
    for idx, (fam, rk) in enumerate(simple_factors):
        j_rat: ExactRational | None = None
        if len(stage_d_idx) == n_simple:
            j_frac = stage_d_idx[idx]
            if j_frac <= 0:
                raise ValueError(f"Non-positive Dynkin embedding index {j_frac} for {fam}{rk}_{idx}.")
            j_rat = ExactRational.from_fraction(j_frac)
        couplings.append(
            CouplingSymbolDecl(
                name=f"{coupling_name_prefix}{fam}{rk}_{idx}",
                factor_kind="simple",
                cartan_label=f"{fam}{rk}",
                dynkin_embedding_index=j_rat,
            )
        )
    u1_k_fracs: list[Fraction] = []
    for lbl in u1_labels:
        k_val = stage.u1_gut_normalizations[lbl]
        if k_val <= 0:
            raise ValueError(f"Non-positive GUT normalization k={k_val} for {lbl}.")
        u1_k_fracs.append(k_val)
        couplings.append(
            CouplingSymbolDecl(
                name=f"{coupling_name_prefix}{lbl}",
                factor_kind="u1",
                cartan_label=lbl,
                gut_normalization_k=ExactRational.from_fraction(k_val),
            )
        )

    all_names = [c.name for c in couplings]
    n_total = len(couplings)

    # 2. Collect matter multiplets from branched UV spectra + optional IR additions
    matter: list[MatterMultiplet] = []
    for spec_m in uv_fermion_spectrum:
        hw = tuple(spec_m.parent_irrep)
        for term in stage.branching_by_uv_hw[hw]:
            if fermion_filter is None or fermion_filter(term):
                matter.append(
                    MatterMultiplet.from_branching_term(
                        term, field_kind="weyl_fermion", scale_mult=spec_m.multiplicity
                    )
                )
    for spec_m in uv_scalar_spectrum:
        hw = tuple(spec_m.parent_irrep)
        for term in stage.branching_by_uv_hw[hw]:
            if scalar_filter is None or scalar_filter(term):
                matter.append(
                    MatterMultiplet.from_branching_term(
                        term, field_kind="complex_scalar", scale_mult=spec_m.multiplicity
                    )
                )
    matter.extend(extra_ir_matter)

    # 3. Precompute fundamental-weight Gram matrices & adjoint Casimirs
    weight_grams = [
        fundamental_weight_gram_matrix(bourbaki_bilinear_matrix(fam, rk))
        for fam, rk in simple_factors
    ]
    c2_adj: list[Fraction] = [
        Fraction(dual_coxeter_number(fam, rk)) for fam, rk in simple_factors
    ] + [Fraction(0) for _ in range(n_u1)]

    # 4. Accumulate exact 1-loop (b_a) and 2-loop (B_ab) coefficients
    b_vec = [Fraction(0) for _ in range(n_total)]
    B_mat = [[Fraction(0) for _ in range(n_total)] for _ in range(n_total)]
    s_ferm = [Fraction(0) for _ in range(n_total)]
    s_scal = [Fraction(0) for _ in range(n_total)]  # Effective complex-scalar Dynkin sum

    for a in range(n_total):
        b_vec[a] = Fraction(-11, 3) * c2_adj[a]
        B_mat[a][a] = Fraction(-34, 3) * (c2_adj[a] ** 2)

    # Track off-diagonal 1-loop U(1) kinetic mixing traces (unnormalized by sqrt(k_a k_b))
    km_raw: dict[tuple[int, int], Fraction] = {
        (u1, u2): Fraction(0)
        for u1 in range(n_u1)
        for u2 in range(u1 + 1, n_u1)
    }

    has_scalars = False
    for m_irrep in matter:
        if len(m_irrep.factor_weights) != n_simple or len(m_irrep.factor_dims) != n_simple:
            raise ValueError(
                f"MatterMultiplet {m_irrep.label or ''} has {len(m_irrep.factor_weights)} "
                f"simple-factor weights/dims, expected {n_simple} for stage {stage.step_name}."
            )
        if len(m_irrep.u1_charges) != n_u1:
            raise ValueError(
                f"MatterMultiplet {m_irrep.label or ''} has {len(m_irrep.u1_charges)} "
                f"U(1) charges, expected {n_u1} for stage {stage.step_name}."
            )
        if m_irrep.field_kind in ("complex_scalar", "real_scalar") and m_irrep.multiplicity > 0:
            has_scalars = True

        mult = Fraction(m_irrep.multiplicity)
        tot_dim = m_irrep.total_dim

        # Per-factor (d_not_a * T_a, C2_a) for every simple + U(1) gauge factor
        dt_list: list[Fraction] = []
        c2_list: list[Fraction] = []

        for idx, (fam, rk) in enumerate(simple_factors):
            w_idx = m_irrep.factor_weights[idx]
            if len(w_idx) != rk:
                raise ValueError(
                    f"MatterMultiplet {m_irrep.label or ''} weight {w_idx} has length "
                    f"{len(w_idx)}, expected rank {rk} for factor {fam}{rk}."
                )
            dim_idx = m_irrep.factor_dims[idx]
            other_dim = tot_dim // dim_idx
            t_val = exact_dynkin_index(fam, rk, w_idx, dim_idx, weight_grams[idx])
            c2_val = exact_quadratic_casimir(w_idx, weight_grams[idx])
            dt_list.append(Fraction(other_dim) * t_val)
            c2_list.append(c2_val)

        q_fracs = [q.to_fraction() for q in m_irrep.u1_charges]
        for u in range(n_u1):
            c2_u = (q_fracs[u] ** 2) / u1_k_fracs[u]
            dt_list.append(Fraction(tot_dim) * c2_u)
            c2_list.append(c2_u)

        if m_irrep.field_kind == "weyl_fermion":
            w1, w2_cas, km_w = Fraction(2, 3), Fraction(2, 1), Fraction(2, 3)
        elif m_irrep.field_kind == "complex_scalar":
            w1, w2_cas, km_w = Fraction(1, 3), Fraction(4, 1), Fraction(1, 3)
        else:  # real_scalar == 1/2 complex_scalar
            w1, w2_cas, km_w = Fraction(1, 6), Fraction(2, 1), Fraction(1, 6)

        for a in range(n_total):
            contrib_dt = mult * dt_list[a]
            b_vec[a] += w1 * contrib_dt
            if m_irrep.field_kind == "weyl_fermion":
                s_ferm[a] += contrib_dt
            elif m_irrep.field_kind == "complex_scalar":
                s_scal[a] += contrib_dt
            else:
                s_scal[a] += Fraction(1, 2) * contrib_dt

            for b in range(n_total):
                B_mat[a][b] += w2_cas * contrib_dt * c2_list[b]

        for (u1, u2) in km_raw:
            km_raw[(u1, u2)] += km_w * mult * Fraction(tot_dim) * q_fracs[u1] * q_fracs[u2]

    # Add 2-loop gauge-vertex terms on the diagonal
    for a in range(n_total):
        B_mat[a][a] += Fraction(10, 3) * c2_adj[a] * s_ferm[a] + Fraction(2, 3) * c2_adj[a] * s_scal[a]

    one_loop_map = {all_names[a]: b_vec[a] for a in range(n_total)}
    two_loop_map = {
        all_names[a]: {all_names[b]: B_mat[a][b] for b in range(n_total)}
        for a in range(n_total)
    }
    km_map = {
        (all_names[n_simple + u1], all_names[n_simple + u2]): val
        for (u1, u2), val in km_raw.items()
    }
    has_km = (not stage.is_u1_orthogonal) or any(v != 0 for v in km_map.values())

    # 5. Emit canonical ExprAST & SHA-256 content hashes for 1-loop and 2-loop betas
    asts_1l: dict[str, ExprAST] = {}
    hashes_1l: dict[str, str] = {}
    asts_2l: dict[str, ExprAST] = {}
    hashes_2l: dict[str, str] = {}

    for name in all_names:
        a1, h1 = _build_beta_ast(name, one_loop_map[name], None, all_names)
        a2, h2 = _build_beta_ast(name, one_loop_map[name], two_loop_map[name], all_names)
        asts_1l[name], hashes_1l[name] = a1, h1
        asts_2l[name], hashes_2l[name] = a2, h2

    yukawa_note = (
        "Pure-gauge / zero-Yukawa 2-loop Machacek-Vaughn beta functions: "
        "scalar multiplets are present, so 2-loop Yukawa contributions (-C_ak Y_k^2) "
        "are omitted. Use rg_gauge_yukawa.py for coupled gauge-Yukawa evolution."
        if has_scalars
        else None
    )

    return RGSystemSpec(
        stage_name=stage.step_name,
        couplings=tuple(couplings),
        one_loop_b=one_loop_map,
        two_loop_B=two_loop_map,
        kinetic_mixing_1loop=km_map,
        has_kinetic_mixing=has_km,
        beta_asts_1loop=asts_1l,
        beta_hashes_1loop=hashes_1l,
        beta_asts_2loop=asts_2l,
        beta_hashes_2loop=hashes_2l,
        has_scalars=has_scalars,
        two_loop_yukawa_note=yukawa_note,
    )

# =============================================================================
# 4. Exact Rational 2-Loop Fixed-Point Solver (Banks-Zaks / IR Attractors)
# =============================================================================

def _classify_fixed_point_stability(
    subset: Sequence[str],
    sol: Sequence[Fraction],
    sub_B: Sequence[Sequence[Fraction]],
    all_pos: bool,
    *,
    inactive_b_eff: Sequence[Fraction] = (),
) -> tuple[
    list[float],
    Literal["IR_ATTRACTIVE", "UV_ATTRACTIVE", "SADDLE", "MARGINAL", "UNPHYSICAL"],
]:
    """
    Compute real parts of eigenvalues of the active-subspace 2-loop Jacobian
    J_ij = d(beta_i)/d(a_j)|_{a*} = 2 (a_i*)^2 B_ij and classify full-space stability
    including inactive couplings' effective 1-loop slopes b_k^eff = b_k + sum_j B_kj a_j*
    (for t = ln(mu): Re(lambda), b_k^eff > 0 => IR-attractive; < 0 => UV-attractive).
    """
    m = len(subset)
    J = [
        [2.0 * (float(sol[i]) ** 2) * float(sub_B[i][j]) for j in range(m)]
        for i in range(m)
    ]
    if m == 1:
        eig_reals = [J[0][0]]
        if not all_pos:
            return eig_reals, "UNPHYSICAL"
        exact_j = Fraction(2, 1) * (sol[0] ** 2) * sub_B[0][0]
        has_ir = exact_j > 0
        has_uv = exact_j < 0
        has_zero = exact_j == 0
    else:
        import numpy as np

        eigs = np.linalg.eigvals(np.array(J, dtype=np.float64))
        eig_reals = sorted(float(ev.real) for ev in eigs)
        if not all_pos:
            return eig_reals, "UNPHYSICAL"
        max_eig = max(abs(x) for x in eig_reals)
        tol = 1e-12 * max_eig if max_eig > 0.0 else 0.0
        has_ir = any(x > tol for x in eig_reals)
        has_uv = any(x < -tol for x in eig_reals)
        has_zero = any(abs(x) <= tol for x in eig_reals)

    for b_k in inactive_b_eff:
        if b_k > 0:
            has_ir = True
        elif b_k < 0:
            has_uv = True
        else:
            has_zero = True

    if has_ir and has_uv:
        return eig_reals, "SADDLE"
    if has_zero:
        return eig_reals, "MARGINAL"
    if has_ir:
        return eig_reals, "IR_ATTRACTIVE"
    if has_uv:
        return eig_reals, "UV_ATTRACTIVE"
    return eig_reals, "MARGINAL"


def find_exact_2loop_fixed_points(
    rg: RGSystemSpec,
    *,
    allow_diagonal_approximation: bool = False,
) -> list[FixedPointCandidate]:
    """
    Enumerate all non-trivial pure-gauge / zero-Yukawa 2-loop fixed points solving
    B_S a_S^* = -b_S over every non-empty active coupling subset S (setting couplings
    outside S to 0), including physical U(1) 1/sqrt(k_alpha) rescaling and active-subspace
    Jacobian eigenvalue stability classification.
    """
    if rg.has_kinetic_mixing and not allow_diagonal_approximation:
        raise NotImplementedError(
            f"Stage '{rg.stage_name}' has nonzero 1-loop U(1) kinetic mixing "
            f"({rg.kinetic_mixing_1loop}); solving diagonal 2-loop fixed-point equations "
            "is invalid without the full matrix-coupling beta system. "
            "Pass allow_diagonal_approximation=True to explicitly force the diagonal approximation."
        )
    names = rg.coupling_names
    if len(names) > 12:
        raise ValueError(
            f"find_exact_2loop_fixed_points refuses 2^{len(names)} subset enumeration (max 12 couplings)."
        )
    coupling_by_name = {c.name: c for c in rg.couplings}
    results: list[FixedPointCandidate] = []

    for r in range(1, len(names) + 1):
        for subset in itertools.combinations(names, r):
            sub_B = [[rg.two_loop_B[i][j] for j in subset] for i in subset]
            neg_b = [-rg.one_loop_b[i] for i in subset]
            try:
                inv_B = invert_rational_matrix(sub_B)
            except ValueError:
                continue
            sol = matvec_q(inv_B, neg_b)
            a_star_map = {n: ExactRational(p=0, q=1) for n in names}
            g_star_map: dict[str, float | None] = {n: 0.0 for n in names}
            all_pos = True
            for n, val in zip(subset, sol, strict=True):
                if val <= 0:
                    all_pos = False
                a_star_map[n] = ExactRational.from_fraction(val)
                if val > 0:
                    g_gut = math.sqrt(16.0 * (math.pi**2) * float(val))
                    c_decl = coupling_by_name[n]
                    if c_decl.factor_kind == "u1" and c_decl.gut_normalization_k is not None:
                        k_val = float(c_decl.gut_normalization_k.to_fraction())
                        g_star_map[n] = g_gut / math.sqrt(k_val)
                    else:
                        g_star_map[n] = g_gut
                else:
                    g_star_map[n] = None
            active_set = set(subset)
            inactive_b_eff = [
                rg.one_loop_b[k]
                + sum(
                    (rg.two_loop_B[k][j] * val for j, val in zip(subset, sol, strict=True)),
                    Fraction(0),
                )
                for k in names
                if k not in active_set
            ]
            eig_reals, stability = _classify_fixed_point_stability(
                subset, sol, sub_B, all_pos, inactive_b_eff=inactive_b_eff
            )
            results.append(
                FixedPointCandidate(
                    active_couplings=list(subset),
                    a_star=a_star_map,
                    g_star_approx=g_star_map,
                    is_physical_positive=all_pos,
                    jacobian_eigenvalues_real=eig_reals,
                    stability=stability,
                )
            )
    return results

# =============================================================================
# 5. FP64 Trajectory Integrator + Exact Analytical Jet-Space Prolongation
# =============================================================================

def evaluate_beta_fp64(
    a_vec: Sequence[float],
    b_fp64: Sequence[float],
    B_fp64: Sequence[Sequence[float]],
    loop_order: Literal[1, 2],
) -> list[float]:
    n = len(a_vec)
    out = [0.0] * n
    for i in range(n):
        ai_sq = a_vec[i] * a_vec[i]
        val = 2.0 * b_fp64[i] * ai_sq
        if loop_order == 2:
            row = B_fp64[i]
            dot = 0.0
            for j in range(n):
                dot += row[j] * a_vec[j]
            val += 2.0 * ai_sq * dot
        out[i] = val
    return out

def compute_exact_jet_prolongation(
    a_vec: Sequence[float],
    b_fp64: Sequence[float],
    B_fp64: Sequence[Sequence[float]],
    *,
    jet_order: int = 3,
    loop_order: Literal[1, 2] = 2,
) -> list[list[float]]:
    """
    Compute exact FP64 jet derivatives d^r a_i / dt^r for r = 0..jet_order
    via recursive binomial Leibniz differentiation of the polynomial beta vector field.
    Zero finite-difference truncation error.
    """
    if jet_order < 0:
        raise ValueError(f"jet_order must be >= 0, got {jet_order}.")
    n = len(a_vec)
    jets: list[list[float]] = [[float(a_vec[i])] for i in range(n)]
    if jet_order == 0:
        return jets

    # Cache derivatives of a_i^2 at order m: sq_deriv[i][m] == d^m(a_i^2)/dt^m
    sq_deriv: list[list[float]] = [[] for _ in range(n)]

    for m in range(jet_order):
        # Compute d^m(a_i^2)/dt^m from jets[i][0..m]
        for i in range(n):
            acc = 0.0
            for r in range(m + 1):
                acc += math.comb(m, r) * jets[i][r] * jets[i][m - r]
            sq_deriv[i].append(acc)

        # Compute jets[i][m + 1] = d^m(da_i/dt)/dt^m
        for i in range(n):
            next_d = 2.0 * b_fp64[i] * sq_deriv[i][m]
            if loop_order == 2:
                row = B_fp64[i]
                for j in range(n):
                    coeff = row[j]
                    if coeff == 0.0:
                        continue
                    prod_m = 0.0
                    for r in range(m + 1):
                        prod_m += math.comb(m, r) * sq_deriv[i][r] * jets[j][m - r]
                    next_d += 2.0 * coeff * prod_m
            jets[i].append(next_d)

    return jets

def _rk4_integrate_fp64(
    y0: list[float],
    t_grid: Sequence[float],
    rhs: Callable[[list[float]], list[float]],
    substeps_per_interval: int = 16,
    blowup_cap: float = 1e2,
) -> tuple[list[tuple[float, list[float]]], bool]:
    """Dependency-free FP64 classical RK4 integrator with Landau-pole guard."""
    if substeps_per_interval <= 0:
        raise ValueError(f"substeps_per_interval must be >= 1, got {substeps_per_interval}.")
    y = list(y0)
    out: list[tuple[float, list[float]]] = [(float(t_grid[0]), list(y))]
    if any((not math.isfinite(v)) or abs(v) >= blowup_cap for v in y):
        return out, True
    hit_landau = False

    for idx in range(len(t_grid) - 1):
        t0, t1 = float(t_grid[idx]), float(t_grid[idx + 1])
        h = (t1 - t0) / substeps_per_interval
        diverged = False
        for _ in range(substeps_per_interval):
            k1 = rhs(y)
            k2 = rhs([y[i] + 0.5 * h * k1[i] for i in range(len(y))])
            k3 = rhs([y[i] + 0.5 * h * k2[i] for i in range(len(y))])
            k4 = rhs([y[i] + h * k3[i] for i in range(len(y))])
            y = [
                y[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
                for i in range(len(y))
            ]
            if any((not math.isfinite(v)) or abs(v) > blowup_cap for v in y):
                diverged = True
                break
        if diverged:
            hit_landau = True
            break
        out.append((t1, list(y)))
    return out, hit_landau

def simulate_rg_trajectories(
    rg: RGSystemSpec,
    initial_a: dict[str, float],
    t_span: tuple[float, float],
    *,
    num_points: int = 200,
    loop_order: Literal[1, 2] = 2,
    jet_order: int = 3,
    substeps_per_interval: int = 16,
    blowup_cap: float = 1e2,
    allow_diagonal_approximation: bool = False,
    raise_on_landau_pole: bool = False,
) -> tuple[list[RGFlowSample], list[JetSpaceSample]]:
    """
    Integrate the 1-loop or pure-gauge 2-loop gauge RG system in FP64 (supports both
    UV->IR when t_span[1] < t_span[0] and IR->UV when t_span[1] > t_span[0]) and return:
      1. RGFlowSample list for DiscreteComplexSpec.rg_trajectory
      2. Exact analytical JetSpaceSample list for Jet-Space SINDy / AI Poincare

    Raises NotImplementedError if ``rg.has_kinetic_mixing`` is True unless
    ``allow_diagonal_approximation=True`` is explicitly passed.
    """
    if rg.has_kinetic_mixing and not allow_diagonal_approximation:
        raise NotImplementedError(
            f"Stage '{rg.stage_name}' has nonzero 1-loop U(1) kinetic mixing "
            f"({rg.kinetic_mixing_1loop}); integrating diagonal gauge beta equations "
            "is invalid without evolving the upper-triangular gauge-coupling matrix G. "
            "Pass allow_diagonal_approximation=True to explicitly force the diagonal approximation."
        )
    if jet_order < 0:
        raise ValueError(f"jet_order must be >= 0, got {jet_order}.")
    if substeps_per_interval <= 0:
        raise ValueError(f"substeps_per_interval must be >= 1, got {substeps_per_interval}.")

    names = rg.coupling_names
    b_fp64 = [float(rg.one_loop_b[n]) for n in names]
    B_fp64 = [[float(rg.two_loop_B[i][j]) for j in names] for i in names]
    y0 = [float(initial_a[n]) for n in names]

    t_start, t_end = float(t_span[0]), float(t_span[1])
    if num_points < 2:
        raise ValueError("num_points must be >= 2.")
    dt = (t_end - t_start) / (num_points - 1)
    t_grid = [t_start + k * dt for k in range(num_points)]

    def rhs(y: list[float]) -> list[float]:
        return evaluate_beta_fp64(y, b_fp64, B_fp64, loop_order)

    # Prefer SciPy DOP853 if available; fall back to pure-Python FP64 RK4
    states: list[tuple[float, list[float]]]
    hit_landau = False
    landau_t: float | None = None
    if any((not math.isfinite(v)) or abs(v) >= blowup_cap for v in y0):
        states = [(t_start, list(y0))]
        hit_landau = True
        landau_t = t_start
    else:
        try:
            from scipy.integrate import solve_ivp

            def landau_event(_t: float, y: Any) -> float:
                return blowup_cap - max(abs(float(v)) for v in y)

            landau_event.terminal = True  # type: ignore[attr-defined]
            landau_event.direction = -1  # type: ignore[attr-defined]

            sol = solve_ivp(
                lambda _t, y: rhs([float(v) for v in y]),
                (t_start, t_end),
                y0,
                method="DOP853",
                t_eval=t_grid,
                rtol=1e-12,
                atol=1e-14,
                events=landau_event,
            )
            hit_landau = bool(sol.t_events and len(sol.t_events[0]) > 0)
            if hit_landau:
                landau_t = float(sol.t_events[0][0])
            if (not sol.success) and (not hit_landau):
                raise RuntimeError(f"RG trajectory integration failed: {sol.message}")
            states = [
                (float(sol.t[col]), [float(sol.y[row, col]) for row in range(len(names))])
                for col in range(len(sol.t))
            ]
        except ImportError:
            states, hit_landau = _rk4_integrate_fp64(
                y0, t_grid, rhs, substeps_per_interval=substeps_per_interval, blowup_cap=blowup_cap
            )
            if hit_landau and states:
                landau_t = states[-1][0]

    if hit_landau:
        msg = (
            f"RG integration for stage '{rg.stage_name}' hit Landau pole "
            f"(|a| >= {blowup_cap}) near t={landau_t:.4f}."
            if landau_t is not None
            else f"RG integration for stage '{rg.stage_name}' hit Landau pole (|a| >= {blowup_cap})."
        )
        if raise_on_landau_pole:
            raise RuntimeError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)

    rg_samples: list[RGFlowSample] = []
    jet_samples: list[JetSpaceSample] = []

    for t_val, y_vec in states:
        jets_raw = compute_exact_jet_prolongation(
            y_vec, b_fp64, B_fp64, jet_order=max(1, jet_order), loop_order=loop_order
        )
        rg_samples.append(
            RGFlowSample(
                scale_log_mu=t_val,
                couplings={names[i]: y_vec[i] for i in range(len(names))},
                beta_estimates={names[i]: jets_raw[i][1] for i in range(len(names))},
            )
        )
        jet_samples.append(
            JetSpaceSample(
                scale_log_mu=t_val,
                jet_order=jet_order,
                jets={names[i]: jets_raw[i][: jet_order + 1] for i in range(len(names))},
            )
        )

    return rg_samples, jet_samples

# =============================================================================
# 6. Self-Test: Exact SM 1-Loop/2-Loop, E6 Chain Stage, Jet Accuracy & Banks-Zaks
# =============================================================================

if __name__ == "__main__":
    from intertwiner.gap_sla_branching import CosetEmbeddingSpec
    from intertwiner.gap_sla_chain import (
        ChainStepSpec,
        SymmetryBreakingChainSpec,
        _make_offline_e6_chain_steps,
        verify_symmetry_breaking_chain,
    )

    F = Fraction

    # --- Test 1: Exact Standard Model 1-loop & 2-loop Machacek-Vaughn Matrix ---
    sm_stage = ChainStageReport(
        step_index=1,
        step_name="SM_exact_check",
        active_simple_factors=(("A", 2), ("A", 1)),
        u1_labels=("U1_Y",),
        step_lifted_matrix=[],
        composed_projection_matrix=[],
        u1_killing_gram=[[F(5, 6)]],
        u1_gut_normalizations={"U1_Y": F(5, 3)},
        u1_semisimple_cross_gram=[],
        is_u1_orthogonal=True,
        is_u1_centralizing=True,
        branching_by_uv_hw={
            (1,): [
                BranchingTerm(((1, 0), (1,)), (3, 2), (F(1, 6),), 1),   # Q_L
                BranchingTerm(((0, 1), (0,)), (3, 1), (F(-2, 3),), 1),  # u^c
                BranchingTerm(((0, 1), (0,)), (3, 1), (F(1, 3),), 1),   # d^c
                BranchingTerm(((0, 0), (1,)), (1, 2), (F(-1, 2),), 1),  # L_L
                BranchingTerm(((0, 0), (0,)), (1, 1), (F(1, 1),), 1),   # e^c
            ]
        },
        anomaly_report=None,
    )
    sm_higgs = MatterMultiplet(
        field_kind="complex_scalar",
        factor_weights=((0, 0), (1,)),
        factor_dims=(1, 2),
        u1_charges=(ExactRational(p=1, q=2),),
        multiplicity=1,
        label="Higgs",
    )
    sm_rg = build_rg_system_from_stage(
        sm_stage,
        uv_fermion_spectrum=[ChiralMultiplet(parent_irrep=[1], multiplicity=3)],
        extra_ir_matter=[sm_higgs],
    )

    assert sm_rg.one_loop_b == {
        "a_A2_0": F(-7, 1),
        "a_A1_1": F(-19, 6),
        "a_U1_Y": F(41, 10),
    }, sm_rg.one_loop_b

    expected_sm_B = {
        "a_U1_Y": {"a_U1_Y": F(199, 50), "a_A1_1": F(27, 10), "a_A2_0": F(44, 5)},
        "a_A1_1": {"a_U1_Y": F(9, 10),   "a_A1_1": F(35, 6),  "a_A2_0": F(12, 1)},
        "a_A2_0": {"a_U1_Y": F(11, 10),  "a_A1_1": F(9, 2),   "a_A2_0": F(-26, 1)},
    }
    assert sm_rg.two_loop_B == expected_sm_B, sm_rg.two_loop_B
    print("[PASS] Exact Standard Model 1-loop & 2-loop Machacek-Vaughn matrices verified.")
    for name in sm_rg.coupling_names:
        print(
            f"       d({name})/dt = {ast_to_gap(sm_rg.beta_asts_2loop[name])} "
            f"| sha256={sm_rg.beta_hashes_2loop[name][:12]}..."
        )

    # --- Test 2: Consume ChainStageReport from E6 -> SO(10) -> SU(5) -> SM x U(1)^2 ---
    e6_spec = SymmetryBreakingChainSpec(
        canonical_hash="chain_e6_to_sm_rg",
        uv_cartan_type="E6",
        steps=[
            ChainStepSpec(
                step_name="E6_to_SO10_x_U1psi",
                target_factor_index=0,
                target_subgroup_cartan="D5 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[6]),
                u1_labels=["U1_psi"],
            ),
            ChainStepSpec(
                step_name="SO10_to_SU5_x_U1chi",
                target_factor_index=0,
                target_subgroup_cartan="A4 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[5]),
                u1_labels=["U1_chi"],
            ),
            ChainStepSpec(
                step_name="SU5_to_SM",
                target_factor_index=0,
                target_subgroup_cartan="A2 + A1 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[3]),
                u1_labels=["U1_Y"],
            ),
        ],
        chiral_spectrum=[ChiralMultiplet(parent_irrep=[1, 0, 0, 0, 0, 0], multiplicity=3)],
    )
    cert, chain_analysis = verify_symmetry_breaking_chain(
        e6_spec, step_results_override=_make_offline_e6_chain_steps()
    )
    assert cert.verdict == "PASS" and chain_analysis is not None

    ir_stage = chain_analysis.stages[-1]
    e6_ir_rg = build_rg_system_from_stage(
        ir_stage,
        uv_fermion_spectrum=e6_spec.chiral_spectrum,
    )
    # Complete E6 27 multiplets MUST have identically zero 1-loop U(1) kinetic mixing
    assert not e6_ir_rg.has_kinetic_mixing, e6_ir_rg.kinetic_mixing_1loop

    # Run UV (log(1e16)) -> IR (log(91.2)) FP64 trajectory & check exact jet order-2 derivative
    a_uv = e6_ir_rg.gut_boundary_a(alpha_gut=1.0 / 25.0)
    rg_traj, jet_traj = simulate_rg_trajectories(
        e6_ir_rg,
        a_uv,
        t_span=(math.log(1e16), math.log(91.2)),
        num_points=120,
        loop_order=2,
        jet_order=3,
    )
    # Cross-check analytical d^2 a / dt^2 against central finite difference of da/dt
    mid = len(jet_traj) // 2
    dt_step = jet_traj[mid + 1].scale_log_mu - jet_traj[mid - 1].scale_log_mu
    for name in e6_ir_rg.coupling_names:
        num_d2 = (jet_traj[mid + 1].jets[name][1] - jet_traj[mid - 1].jets[name][1]) / dt_step
        ana_d2 = jet_traj[mid].jets[name][2]
        assert abs(num_d2 - ana_d2) < 1e-6 * max(1.0, abs(ana_d2)), (name, num_d2, ana_d2)
    print(
        f"[PASS] E6 IR stage (5 gauge couplings): zero kinetic mixing confirmed, "
        f"{len(rg_traj)} RGFlowSamples & order-3 analytical jets verified."
    )

    # --- Test 3: Exact Caswell-Banks-Zaks IR Fixed Point (SU(3), Nf=16 Dirac flavors) ---
    bz_stage = ChainStageReport(
        step_index=1,
        step_name="SU3_Nf16_BZ",
        active_simple_factors=(("A", 2),),
        u1_labels=(),
        step_lifted_matrix=[],
        composed_projection_matrix=[],
        u1_killing_gram=[],
        u1_gut_normalizations={},
        u1_semisimple_cross_gram=[],
        is_u1_orthogonal=True,
        is_u1_centralizing=True,
        branching_by_uv_hw={
            (1, 0): [
                BranchingTerm(((1, 0),), (3,), (), 1),  # 3
                BranchingTerm(((0, 1),), (3,), (), 1),  # 3bar
            ]
        },
        anomaly_report=None,
    )
    bz_rg = build_rg_system_from_stage(
        bz_stage, uv_fermion_spectrum=[ChiralMultiplet(parent_irrep=[1, 0], multiplicity=16)]
    )
    fps = find_exact_2loop_fixed_points(bz_rg)
    assert len(fps) == 1 and fps[0].is_physical_positive
    # SU(3), Nf=16: b0 = -1/3, B00 = -102 + (38/3)*16 = 302/3 => a* = 1/302 (IR-attractive)
    assert fps[0].a_star["a_A2_0"] == ExactRational(p=1, q=302), fps[0]
    assert fps[0].stability == "IR_ATTRACTIVE", fps[0]
    print(f"[PASS] Exact Banks-Zaks IR fixed point verified: a* = {fps[0].a_star['a_A2_0'].p}/{fps[0].a_star['a_A2_0'].q}")

