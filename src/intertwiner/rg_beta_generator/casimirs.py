from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction

from intertwiner.blackboard_ast import (
    ExactRational,
    ExprAST,
    Op,
    Rat,
    Sym,
    canonicalize_ast,
    hash_expr_ast,
)
from intertwiner.gap_sla_branching import (
    BranchingTerm,
    ChiralMultiplet,
    exact_dynkin_index,
    fundamental_weight_gram_matrix,
)
from intertwiner.gap_sla_chain import (
    ChainStageReport,
)

from .kinetic_mixing import build_u1_kinetic_mixing_tensors
from .models import (
    CouplingSymbolDecl,
    FieldKind,
    MatterMultiplet,
    RGSystemSpec,
    frobenius_schur_indicator,
    split_real_uv_scalar_terms,
)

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

def accumulate_machacek_vaughn_gauge_betas(
    c2_adj: Sequence[Fraction],
    matter_terms: Sequence[
        tuple[FieldKind, int, Sequence[Fraction], Sequence[Fraction]]
    ],
) -> tuple[list[Fraction], list[list[Fraction]]]:
    """
    Canonical exact rational Machacek-Vaughn 1-loop (b_a) and pure-gauge
    2-loop (B_ab) gauge beta-function accumulator.

    Each entry in ``matter_terms`` is ``(field_kind, multiplicity, dt_list, c2_list)``
    where ``dt_list[a] = d_perp_a * T_a(R)`` and ``c2_list[a] = C_2(R_a)``
    (for a GUT-normalized U(1) factor, ``T_a = C_2 = Q_norm^2`` and ``d_perp_a = d_total``).
    """
    n_total = len(c2_adj)
    b_vec = [Fraction(-11, 3) * c2_adj[a] for a in range(n_total)]
    B_mat = [[Fraction(0) for _ in range(n_total)] for _ in range(n_total)]
    for a in range(n_total):
        B_mat[a][a] = Fraction(-34, 3) * (c2_adj[a] ** 2)

    for field_kind, multiplicity, dt_list, c2_list in matter_terms:
        if len(dt_list) != n_total or len(c2_list) != n_total:
            raise ValueError(
                f"Expected {n_total} gauge factors in Machacek-Vaughn term, "
                f"got len(dt_list)={len(dt_list)}, len(c2_list)={len(c2_list)}."
            )
        if multiplicity == 0:
            continue
        mult = Fraction(multiplicity)
        if field_kind == "weyl_fermion":
            w1, w2_cas, w2_g = Fraction(2, 3), Fraction(2, 1), Fraction(10, 3)
        elif field_kind == "complex_scalar":
            w1, w2_cas, w2_g = Fraction(1, 3), Fraction(4, 1), Fraction(2, 3)
        else:  # real_scalar == 1/2 complex_scalar
            w1, w2_cas, w2_g = Fraction(1, 6), Fraction(2, 1), Fraction(1, 3)

        for a in range(n_total):
            contrib_dt = mult * dt_list[a]
            if contrib_dt == 0:
                continue
            b_vec[a] += w1 * contrib_dt
            B_mat[a][a] += w2_g * c2_adj[a] * contrib_dt
            for b_idx in range(n_total):
                c2_b = c2_list[b_idx]
                if c2_b != 0:
                    B_mat[a][b_idx] += w2_cas * contrib_dt * c2_b

    return b_vec, B_mat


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
    uv_real_scalar_spectrum: Sequence[ChiralMultiplet] = (),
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
    for spec_m in uv_real_scalar_spectrum:
        hw = tuple(spec_m.parent_irrep)
        matter.extend(
            split_real_uv_scalar_terms(
                stage.branching_by_uv_hw[hw],
                simple_factors,
                spec_m.multiplicity,
                scalar_filter,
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

    # 4. Accumulate exact 1-loop (b_a) and 2-loop (B_ab) coefficients via canonical helper
    # Track off-diagonal 1-loop U(1) kinetic mixing traces (unnormalized by sqrt(k_a k_b))
    km_raw: dict[tuple[int, int], Fraction] = {
        (u1, u2): Fraction(0)
        for u1 in range(n_u1)
        for u2 in range(u1 + 1, n_u1)
    }
    mv_terms: list[tuple[FieldKind, int, list[Fraction], list[Fraction]]] = []
    km_terms: list[
        tuple[FieldKind, int, int, list[Fraction], list[Fraction], list[Fraction]]
    ] = []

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
        if m_irrep.field_kind == "real_scalar":
            fs = frobenius_schur_indicator(simple_factors, m_irrep.factor_weights, q_fracs)
            if fs != 1:
                kind_str = "complex" if fs == 0 else "pseudoreal (symplectic)"
                raise ValueError(
                    f"MatterMultiplet {m_irrep.label or ''} marked real_scalar is {kind_str} "
                    f"(Frobenius-Schur {fs}) under {simple_factors}; use complex_scalar."
                )
        for u in range(n_u1):
            c2_u = (q_fracs[u] ** 2) / u1_k_fracs[u]
            dt_list.append(Fraction(tot_dim) * c2_u)
            c2_list.append(c2_u)

        mv_terms.append((m_irrep.field_kind, m_irrep.multiplicity, dt_list, c2_list))
        if n_u1 >= 2:
            km_terms.append(
                (m_irrep.field_kind, m_irrep.multiplicity, tot_dim, dt_list[:n_simple], c2_list[:n_simple], q_fracs)
            )

        if m_irrep.field_kind == "weyl_fermion":
            km_w = Fraction(2, 3)
        elif m_irrep.field_kind == "complex_scalar":
            km_w = Fraction(1, 3)
        else:  # real_scalar == 1/2 complex_scalar
            km_w = Fraction(1, 6)

        for (u1, u2) in km_raw:
            km_raw[(u1, u2)] += km_w * mult * Fraction(tot_dim) * q_fracs[u1] * q_fracs[u2]

    b_vec, B_mat = accumulate_machacek_vaughn_gauge_betas(c2_adj, mv_terms)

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

    u1_km_tensors = build_u1_kinetic_mixing_tensors(
        all_names[:n_simple], all_names[n_simple:], u1_k_fracs, km_terms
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
        u1_kinetic_mixing_tensors=u1_km_tensors,
    )
