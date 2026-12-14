from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Literal

import numpy as np
import sympy as sp
import torch
from sympy.polys.matrices import DomainMatrix

from intertwiner.blackboard_ast import (
    ExprAST,
    Rat,
    ast_to_sympy,
    hash_expr_ast,
    sympy_to_ast,
)
from intertwiner.gap_lie_verifier import compute_jacobiator, normalize_structure_constants
from intertwiner.jet_sindy_poincare import DynamicalInvariantSpec, hash_dynamical_spec

from .algebra import CliffordBivectorAlgebra
from .embedding import find_clifford_bivector_embedding
from .models import (
    BridgeMorphism,
    BridgeProposalReport,
    CliffordEmbeddingResult,
    CommutingCheck,
    InvariantBridgeSynthesis,
    hash_bridge_morphism,
)

_MAX_INTERTWINER_VARS = 400


def _solve_intertwiner_nullspace_exact(
    rho_mats: Sequence[sp.Matrix],
    ad_mats: Sequence[sp.Matrix],
    d: int,
    n_indep: int,
) -> list[sp.Matrix]:
    """
    Solve the exact rational intertwining system
        (I_d (x) rho_a + ad_a (x) I_{n_indep}) vec(U) = 0   for a = 0..d-1
    using incremental sparse DomainMatrix nullspace intersection over QQ,
    avoiding dense (d^2 * n_indep) x (d * n_indep) SymPy matrix blowup.
    """
    n_vars = d * n_indep
    if n_vars == 0 or n_vars > _MAX_INTERTWINER_VARS:
        return []

    V = DomainMatrix.eye(n_vars, sp.QQ)
    for a in range(d):
        if V.shape[1] == 0:
            return []
        rho_a = rho_mats[a]
        ad_a = ad_mats[a]
        rows_dict: dict[int, dict[int, object]] = {}
        # Collect sparse non-zero entries of I_d (x) rho_a + ad_a (x) I_{n_indep}
        for c in range(d):
            base_r = c * n_indep
            for r_idx in range(n_indep):
                row_idx = base_r + r_idx
                row_map: dict[int, object] = {}
                for j in range(n_indep):
                    val_rho = rho_a[r_idx, j]
                    if val_rho != 0:
                        col_idx = base_r + j
                        row_map[col_idx] = sp.QQ(int(val_rho.p), int(val_rho.q))
                for k in range(d):
                    val_ad = ad_a[c, k]
                    if val_ad != 0:
                        col_idx = k * n_indep + r_idx
                        prev = row_map.get(col_idx)
                        q_val = sp.QQ(int(val_ad.p), int(val_ad.q))
                        updated = q_val if prev is None else prev + q_val
                        if updated == 0:
                            row_map.pop(col_idx, None)
                        else:
                            row_map[col_idx] = updated
                if row_map:
                    rows_dict[row_idx] = row_map
        if not rows_dict:
            continue
        B_a = DomainMatrix(rows_dict, (n_vars, n_vars), sp.QQ)
        M_a = B_a * V
        K_a = M_a.nullspace().transpose()
        V = V * K_a

    if V.shape[1] == 0:
        return []
    V_mat = V.to_Matrix()
    return [V_mat.col(j) for j in range(V_mat.cols)]


def _poly_to_monomial_dict(expr: sp.Expr, syms: Sequence[sp.Symbol]) -> dict[tuple[int, ...], Fraction]:
    poly = sp.Poly(sp.expand(expr), *syms, domain=sp.QQ)
    return {
        exp: Fraction(int(c.numerator), int(c.denominator))
        for exp, c in poly.as_dict().items()
    }

def synthesize_clifford_casimirs(
    spec: DynamicalInvariantSpec,
    alg: CliffordBivectorAlgebra,
    embedding: CliffordEmbeddingResult,
    tensor_1based: dict[tuple[int, int, int], Fraction],
) -> InvariantBridgeSynthesis:
    """
    Analyze DynamicalInvariantSpec.conserved_invariants under symmetry_generators:
      1. Classify strict G_IR-scalars (L_a(h_k) == 0) and prune dependent invariants.
      2. Solve rho(L_a) U = -U ad(L_a)^T in exact rational arithmetic to align any
         adjoint-covariant invariant multiplet h~_b(x) (so L_a(M) = -[Phi(L_a), M]).
      3. Form Clifford moment bivector M(x) = sum_b h~_b(x) Phi(L_b) and extract
         exact grade-0 quadratic Casimir <M(x), M(x)>_0 and invariant grade-4 Pfaffian <M(x), M(x)>_4.
      4. Verify L_a(Cl_Casimir_2) == 0 and check hash equality against strict scalars.
    """
    if (
        not embedding.exact_symbolic_verified
        or embedding.W_rational is None
        or not spec.conserved_invariants
        or not spec.symmetry_generators
    ):
        return InvariantBridgeSynthesis((), False, None, None, None, {}, [])

    syms = [sp.Symbol(s.name) for s in spec.phase_symbols]
    d = len(spec.symmetry_generators)
    n_inv = len(spec.conserved_invariants)

    # Convert generator vector fields and candidate invariants to SymPy
    gen_vfs: list[list[sp.Expr]] = [
        [sp.expand(ast_to_sympy(g.vector_field_ast.get(s.name, Rat(0)))) for s in spec.phase_symbols]
        for g in spec.symmetry_generators
    ]
    inv_exprs: list[sp.Expr] = [
        sp.expand(ast_to_sympy(inv.expr)) for inv in spec.conserved_invariants
    ]

    def _lie_deriv(gen_idx: int, expr: sp.Expr) -> sp.Expr:
        vf = gen_vfs[gen_idx]
        return sp.expand(sum(vf[i] * sp.diff(expr, syms[i]) for i in range(len(syms))))

    # 1. Identify strict scalars across all original invariants
    strict_scalars: list[int] = [
        k for k in range(n_inv) if all(_lie_deriv(a, inv_exprs[k]) == 0 for a in range(d))
    ]

    # Build monomial matrix and prune linearly dependent invariants via exact RREF
    try:
        inv_dicts = [_poly_to_monomial_dict(e, syms) for e in inv_exprs]
    except sp.PolynomialError:
        return InvariantBridgeSynthesis(tuple(strict_scalars), False, None, None, None, {}, [])
    all_monoms = sorted({m_exp for d_m in inv_dicts for m_exp in d_m})
    if not all_monoms:
        return InvariantBridgeSynthesis(tuple(strict_scalars), False, None, None, None, {}, [])

    H_full = sp.Matrix([
        [
            sp.Rational(
                inv_dicts[k].get(mon, Fraction(0)).numerator,
                inv_dicts[k].get(mon, Fraction(0)).denominator,
            )
            for k in range(n_inv)
        ]
        for mon in all_monoms
    ])
    _, pivot_cols = H_full.rref()
    pivot_list = list(pivot_cols)
    n_indep = len(pivot_list)
    if n_indep < d:
        return InvariantBridgeSynthesis(tuple(strict_scalars), False, None, None, None, {}, [])

    indep_exprs = [inv_exprs[idx] for idx in pivot_list]
    H_mat = H_full[:, pivot_list]  # Full column rank (n_monoms x n_indep)

    rho_mats: list[sp.Matrix] = []
    closed_on_invariants = True

    for a in range(d):
        cols_a: list[sp.Matrix] = []
        for k in range(n_indep):
            lh = _lie_deriv(a, indep_exprs[k])
            if lh == 0:
                cols_a.append(sp.zeros(n_indep, 1))
                continue
            try:
                lh_dict = _poly_to_monomial_dict(lh, syms)
            except sp.PolynomialError:
                closed_on_invariants = False
                break
            if not set(lh_dict.keys()).issubset(set(all_monoms)):
                closed_on_invariants = False
                break
            rhs_vec = sp.Matrix([
                sp.Rational(
                    lh_dict.get(mon, Fraction(0)).numerator,
                    lh_dict.get(mon, Fraction(0)).denominator,
                )
                for mon in all_monoms
            ])
            # Exact linear solve H_mat * c = rhs_vec (unique since H_mat has full column rank)
            sol_set = sp.linsolve((H_mat, rhs_vec))
            if not sol_set:
                closed_on_invariants = False
                break
            sol_tuple = next(iter(sol_set))
            if any(entry.free_symbols for entry in sol_tuple):
                closed_on_invariants = False
                break
            cols_a.append(sp.Matrix(list(sol_tuple)))
        if not closed_on_invariants:
            break
        rho_mats.append(sp.Matrix.hstack(*cols_a))

    # 2. Solve exact intertwining equation: rho(L_a) U + U ad(L_a)^T = 0 for U (n_indep x d)
    #    Because L_a(h~_c) = sum_j (rho_a U)_{j,c} h_j = -sum_b ad(L_a)_{c,b} h~_b,
    #    the moment bivector M(x) = sum_c h~_c(x) Phi(L_c) satisfies L_a(M) = -[Phi(L_a), M],
    #    guaranteeing L_a(<M, M>_0) = 0 for both compact and non-compact algebras.
    if not closed_on_invariants:
        return InvariantBridgeSynthesis(tuple(strict_scalars), False, None, None, None, {}, [])

    ad_mats: list[sp.Matrix] = []
    for a in range(d):
        M_ad = sp.zeros(d, d)
        for b in range(d):
            for c in range(d):
                val = tensor_1based.get((a + 1, b + 1, c + 1), Fraction(0))
                if val != 0:
                    M_ad[c, b] = sp.Rational(val.numerator, val.denominator)
        ad_mats.append(M_ad)

    # Vectorize U (col-major, length n_indep * d):
    # vec(rho_a U + U ad_a^T) = (I_d (x) rho_a + ad_a (x) I_{n_indep}) vec(U) = 0
    null_vecs = _solve_intertwiner_nullspace_exact(rho_mats, ad_mats, d, n_indep)

    def _unvec(vec: sp.Matrix) -> sp.Matrix:
        return sp.Matrix(n_indep, d, lambda r, c: vec[c * n_indep + r])

    # Search single basis vectors first, then integer linear combinations (for reducible/semisimple algebras)
    chosen_U: sp.Matrix | None = None
    basis_Us = [_unvec(v) for v in null_vecs]
    for U_cand in basis_Us:
        if U_cand.rank() == d:
            chosen_U = U_cand
            break

    if chosen_U is None and len(basis_Us) > 1:
        k_null = len(basis_Us)
        candidate_weights: list[list[int]] = [
            [1] * k_null,
            [i + 1 for i in range(k_null)],
            [((-1) ** i) * (i + 1) for i in range(k_null)],
            [2**i for i in range(k_null)],
        ]
        rng_comb = np.random.default_rng(0)
        for _ in range(8):
            w_rand = [int(x) for x in rng_comb.integers(-5, 6, size=k_null)]
            if any(w != 0 for w in w_rand):
                candidate_weights.append(w_rand)
        for weights in candidate_weights:
            U_comb = sp.zeros(n_indep, d)
            for w_i, U_i in zip(weights, basis_Us, strict=True):
                if w_i != 0:
                    U_comb += w_i * U_i
            if U_comb.rank() == d:
                chosen_U = U_comb
                break

    if chosen_U is None:
        return InvariantBridgeSynthesis(tuple(strict_scalars), False, None, None, None, {}, [])

    # 3. Form aligned adjoint multiplet h~_b(x) = sum_k U_{k,b} h_k(x) and moment bivector M(x)
    h_aligned = [
        sp.expand(sum(chosen_U[k, b] * indep_exprs[k] for k in range(n_indep)))
        for b in range(d)
    ]

    W_rat = embedding.W_rational
    # M_alpha(x) = sum_b h~_b(x) * W_rat[b][alpha]
    M_components: list[sp.Expr] = [
        sp.expand(
            sum(
                sp.Rational(W_rat[b][alpha].numerator, W_rat[b][alpha].denominator) * h_aligned[b]
                for b in range(d)
                if W_rat[b][alpha] != 0
            )
        )
        for alpha in range(alg.m)
    ]

    # Exact grade-0 quadratic Casimir: <M(x), M(x)>_0 = sum_alpha grade0_diag[alpha] * M_alpha(x)^2
    c2_expr = sp.expand(
        sum(alg.grade0_diag_int[alpha] * (M_components[alpha] ** 2) for alpha in range(alg.m))
    )

    checks: list[CommutingCheck] = []
    c2_ast: ExprAST | None = None
    c2_hash: str | None = None
    matched_idx: int | None = None

    if c2_expr != 0:
        c2_ast, c2_hash = hash_expr_ast(sympy_to_ast(c2_expr), make_monic=True)
        c2_inv_ok = all(_lie_deriv(a, c2_expr) == 0 for a in range(d))
        checks.append(
            CommutingCheck(
                source_op="L_a(Cl_Casimir_2)",
                target_op="0",
                discrepancy_norm=0.0 if c2_inv_ok else 1.0,
                exact_symbolic_match=c2_inv_ok,
            )
        )
        # Check if any strict scalar invariant in DynamicalInvariantSpec matches Cl_Casimir_2
        for idx in strict_scalars:
            _, h_sc = hash_expr_ast(spec.conserved_invariants[idx].expr, make_monic=True)
            if h_sc == c2_hash:
                matched_idx = idx
                checks.append(
                    CommutingCheck(
                        source_op=f"conserved_invariants[{idx}]",
                        target_op="Cl_Casimir_2",
                        discrepancy_norm=0.0,
                        exact_symbolic_match=True,
                    )
                )
                break

    # Exact grade-4 Pfaffian components: <M(x), M(x)>_4 (emit only G_IR-invariant components)
    pfaffian_asts: dict[str, ExprAST] = {}
    if alg.four_blades:
        quad_exprs = [sp.Integer(0) for _ in range(len(alg.four_blades))]
        for a_idx, b_idx, q_idx, sgn in alg.grade4_sparse:
            if M_components[a_idx] != 0 and M_components[b_idx] != 0:
                quad_exprs[q_idx] += sgn * M_components[a_idx] * M_components[b_idx]
        for q_idx, expr_q in enumerate(quad_exprs):
            exp_q = sp.expand(expr_q)
            if exp_q != 0 and all(_lie_deriv(a, exp_q) == 0 for a in range(d)):
                quad = alg.four_blades[q_idx]
                lbl = "Cl_Pf4_" + "_".join(str(x + 1) for x in quad)
                pf_ast, _ = hash_expr_ast(sympy_to_ast(exp_q), make_monic=True)
                pfaffian_asts[lbl] = pf_ast

    return InvariantBridgeSynthesis(
        strict_scalar_indices=tuple(strict_scalars),
        has_adjoint_multiplet=True,
        casimir_2_ast=c2_ast,
        casimir_2_hash=c2_hash,
        matched_scalar_invariant_index=matched_idx,
        pfaffian_4_asts=pfaffian_asts,
        invariant_checks=checks,
    )

def propose_clifford_bridge_morphism(
    dynamical_spec: DynamicalInvariantSpec,
    target_clifford_signature: tuple[int, int, int],
    *,
    source_hash: str | None = None,
    target_algebraic_hash: str | None = None,
    num_restarts: int = 12,
    seed: int = 42,
    device: torch.device | None = None,
) -> BridgeProposalReport:
    """
    Consume DynamicalInvariantSpec.structure_constants and conserved_invariants
    to propose and symbolically check a candidate UV-to-IR BridgeMorphism into Cl(p, q).
    """
    p, q, r = target_clifford_signature
    if r != 0:
        raise ValueError("Degenerate Clifford signatures (r != 0) are not supported in spin(p, q).")

    src_h = source_hash or hash_dynamical_spec(dynamical_spec)
    tgt_h = target_algebraic_hash or f"cl_{p}_{q}_0_spin"

    if dynamical_spec.structure_constants is None:
        raise ValueError("DynamicalInvariantSpec.structure_constants is None.")

    gen_names_opt = (
        [g.name for g in dynamical_spec.symmetry_generators]
        if dynamical_spec.symmetry_generators
        else None
    )
    if not dynamical_spec.structure_constants and not gen_names_opt:
        raise ValueError(
            "DynamicalInvariantSpec.structure_constants is empty and no symmetry_generators are declared."
        )
    gen_names, tensor_1b, antisym_witness = normalize_structure_constants(
        dynamical_spec.structure_constants, generator_names=gen_names_opt
    )
    if gen_names_opt is not None and list(gen_names) != list(gen_names_opt):
        raise ValueError(
            f"normalize_structure_constants generator order {gen_names!r} != "
            f"symmetry_generators order {gen_names_opt!r}."
        )
    if antisym_witness is not None:
        raise ValueError(f"Invalid structure_constants (antisymmetry error): {antisym_witness}")

    # Verify exact Jacobi identity before spending optimizer budget
    d_gen = len(gen_names)
    for a in range(1, d_gen + 1):
        for b in range(a + 1, d_gen + 1):
            for c in range(b + 1, d_gen + 1):
                jac = compute_jacobiator(tensor_1b, d_gen, a, b, c)
                if jac:
                    raise ValueError(
                        f"Invalid structure_constants (Jacobi identity failed on "
                        f"({gen_names[a - 1]}, {gen_names[b - 1]}, {gen_names[c - 1]})): {jac}"
                    )

    alg = CliffordBivectorAlgebra(p, q, device=device)
    emb = find_clifford_bivector_embedding(
        alg, gen_names, tensor_1b, num_restarts=num_restarts, seed=seed
    )
    inv_synth = synthesize_clifford_casimirs(dynamical_spec, alg, emb, tensor_1b)

    # Assemble canonical symbol_dictionary
    sym_dict: dict[str, ExprAST] = {}
    if emb.W_rational is not None:
        for a, g_name in enumerate(emb.generator_names):
            sym_dict[g_name] = alg.bivector_to_ast(emb.W_rational[a], make_monic=False)

    if inv_synth.casimir_2_ast is not None:
        sym_dict["Cl_Casimir_2"] = inv_synth.casimir_2_ast
    for pf_lbl, pf_ast in inv_synth.pfaffian_4_asts.items():
        sym_dict[pf_lbl] = pf_ast

    kind: Literal["IR_SYMMETRY_ENHANCEMENT", "DUALITY_INTERTWINER"] = (
        "IR_SYMMETRY_ENHANCEMENT" if alg.m > len(gen_names) else "DUALITY_INTERTWINER"
    )
    all_checks = emb.bracket_checks + inv_synth.invariant_checks

    bridge = BridgeMorphism(
        source_hash=src_h,
        target_hash=tgt_h,
        morphism_kind=kind,
        symbol_dictionary=sym_dict,
        commuting_checks=all_checks,
        validity_constraints=[],
        metric_axioms=alg.metric_validity_constraints(),
    )
    accepted = emb.exact_symbolic_verified and all(c.exact_symbolic_match for c in all_checks)
    return BridgeProposalReport(
        bridge=bridge,
        bridge_hash=hash_bridge_morphism(bridge),
        embedding=emb,
        invariants=inv_synth,
        accepted=accepted,
    )

def scan_candidate_clifford_signatures(
    dynamical_spec: DynamicalInvariantSpec,
    candidate_signatures: Sequence[tuple[int, int, int]],
    *,
    source_hash: str | None = None,
    num_restarts: int = 12,
    seed: int = 42,
    device: torch.device | None = None,
) -> list[BridgeProposalReport]:
    """Screen multiple UV Clifford algebras Cl(p, q) and rank valid BridgeMorphisms first."""
    reports = [
        propose_clifford_bridge_morphism(
            dynamical_spec,
            sig,
            source_hash=source_hash,
            num_restarts=num_restarts,
            seed=seed,
            device=device,
        )
        for sig in candidate_signatures
    ]
    reports.sort(
        key=lambda r: (
            0 if r.accepted else 1,
            (
                r.embedding.homomorphism_loss_float
                if math.isfinite(r.embedding.homomorphism_loss_float)
                else float("inf")
            ),
            r.embedding.coset_complement_dim,
        )
    )
    return reports
