from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

from intertwiner.blackboard_ast import (
    ExactRational,
    ExprAST,
)
from intertwiner.gap_lie_verifier import normalize_structure_constants
from intertwiner.jet_sindy_poincare import (
    CandidateInvariant,
    SymmetryGenerator,
)
from intertwiner.lean4_verifier_plugin import (
    LEAN4_CORE_PRELUDE,
    LeanObligationBundle,
    _build_unique_lean_var_index,
    _collect_ast_symbols,
    _is_poly_expr_ast,
    _LeanPExprTree,
    _p_add,
    _p_const,
    _sanitize_lean_ident,
)

from .ast_compiler import (
    _compile_laurent_ast_structural,
    _compile_vector_field_common_denom,
    _env_expr_lean,
    _is_laurent_expr_ast,
    _p_is_one,
    _p_mul_clean,
)
from .prelude import (
    LEAN4_CONSERVATION_PRELUDE,
    MAX_INT_BITS,
    MAX_LEAN_BUNDLE_CHARS,
    MAX_LEAN_THEOREMS,
    MAX_PEXPR_SRC_LEN,
)
from .witnesses import (
    find_jacobian_independence_witness,
    find_nonzero_witness,
    find_poly_nonconstant_witness,
    find_quot_nonconstant_witness,
    find_vf_nonzero_witness,
    format_lean_int_env,
)

_MAX_INDEPENDENCE_INVS = 6

# =============================================================================
# 3. SINDy Conservation & Symmetry-Commutator Lean 4 Bundle Compiler
# =============================================================================

def compile_sindy_conservation_bundle(
    vector_field_asts: dict[str, ExprAST],
    conserved_invariants: Sequence[CandidateInvariant | ExprAST],
    *,
    phase_symbol_order: Sequence[str] | None = None,
    symmetry_generators: Sequence[SymmetryGenerator] = (),
    verify_symmetries: bool = True,
    structure_constants: dict[str, ExactRational] | None = None,
    extra_tail_blocks: Sequence[str] = (),
    extra_theorems: Sequence[str] = (),
    extra_axioms: Sequence[str] = (),
) -> LeanObligationBundle:
    """
    Generate a standalone Lean 4 obligation bundle proving algebraic polynomial/Laurent
    Lie-derivative cancellation over Z (NOT analytic ODE conservation over R):
      1. Universal algebraic cancellation sum_i (dh/dx_i) * F_i(x) = 0 over Int for
         every polynomial invariant h(x) (and den * L_F(num) = num * L_F(den) for
         Laurent invariants h = num/den), paired with non-vacuity proofs that every
         denominator is algebraically non-zero (den.norm != []) and every invariant
         is algebraically non-constant.
      2. Optional universal algebraic symmetry commutation [L_a, F]^j = 0 over Int
         for polynomial symmetry generators L_a, paired with D_L > 0.
    Refuses partial verification: fails if any invariant is non-Laurent or any
    symmetry generator has non-polynomial components.
    """
    declared_syms: set[str] = set(vector_field_asts.keys())
    if not declared_syms:
        raise ValueError("Cannot emit conservation proofs for an empty phase space.")
    if "I" in declared_syms:
        raise ValueError(
            "Imaginary unit symbol 'I' cannot enter integer Lean 4 conservation obligations."
        )

    # Reject any undeclared symbol in vector_field_ast, conserved_invariants, or symmetry_generators
    # so typos can never silently default to d(v)/dt = 0 and pass Lean 4.
    vf_val_syms: set[str] = set()
    for ast_i in vector_field_asts.values():
        _collect_ast_symbols(ast_i, vf_val_syms)
    if "I" in vf_val_syms:
        raise ValueError(
            "Imaginary unit symbol 'I' cannot enter integer Lean 4 conservation obligations."
        )
    if vf_val_syms - declared_syms:
        raise ValueError(
            f"vector_field_ast references undeclared symbol(s): {sorted(vf_val_syms - declared_syms)}"
        )

    inv_asts: list[ExprAST] = [
        inv.expr if isinstance(inv, CandidateInvariant) else inv for inv in conserved_invariants
    ]
    for idx, h_ast in enumerate(inv_asts):
        h_syms: set[str] = set()
        _collect_ast_symbols(h_ast, h_syms)
        if "I" in h_syms:
            raise ValueError(
                "Imaginary unit symbol 'I' cannot enter integer Lean 4 conservation obligations."
            )
        if h_syms - declared_syms:
            raise ValueError(
                f"Invariant #{idx} references undeclared symbol(s) not in vector_field_ast: "
                f"{sorted(h_syms - declared_syms)}"
            )

    if not verify_symmetries and symmetry_generators:
        raise ValueError(
            "verify_symmetries=False with non-empty symmetry_generators is disallowed; "
            "refusing partial FORMALLY_PROVEN."
        )

    if verify_symmetries:
        for g_idx, gen in enumerate(symmetry_generators):
            g_keys = set(gen.vector_field_ast.keys())
            g_syms: set[str] = set(g_keys)
            for g_ast in gen.vector_field_ast.values():
                _collect_ast_symbols(g_ast, g_syms)
            if g_syms - declared_syms:
                raise ValueError(
                    f"Symmetry generator #{g_idx} ({gen.name!r}) references undeclared symbol(s): "
                    f"{sorted(g_syms - declared_syms)}"
                )

    if phase_symbol_order is not None:
        if len(set(phase_symbol_order)) != len(phase_symbol_order):
            raise ValueError(
                f"phase_symbol_order contains duplicate symbol names: {list(phase_symbol_order)}"
            )
        undeclared_order = set(phase_symbol_order) - declared_syms
        if undeclared_order:
            raise ValueError(
                f"phase_symbol_order references undeclared symbol(s): {sorted(undeclared_order)}"
            )
        ordered_syms = list(phase_symbol_order) + sorted(declared_syms - set(phase_symbol_order))
    else:
        ordered_syms = sorted(declared_syms)

    n_vars = len(ordered_syms)
    var_index = _build_unique_lean_var_index(ordered_syms)
    binders, intros, env_fn = _env_expr_lean(ordered_syms, var_index)

    # Compile SINDy vector field F(x) with positive common denominator D_F
    vf_trees, D_F = _compile_vector_field_common_denom(ordered_syms, vector_field_asts, var_index)
    vf_entries = ",\n  ".join(f"({i}, {t.pexpr_src})" for i, t in enumerate(vf_trees))

    blocks: list[str] = [
        f"-- Cleared common denominator for vector field F(x) over Z: D_F = {D_F}",
        f"def sindy_vf : List (Nat × PExpr) := [\n  {vf_entries}\n]",
    ]
    theorems: list[str] = list(extra_theorems)
    axioms: list[str] = list(extra_axioms)

    # Verify D_F > 0 and existential non-vanishing of sindy_vf over Int
    thm_df = "sindy_vf_common_denom_pos"
    thm_vfnz = "sindy_vf_nonzero"
    vf_srcs = [t.pexpr_src for t in vf_trees]
    vf_wit = find_vf_nonzero_witness(vf_srcs, n_vars)
    if vf_wit is None:
        raise ValueError("Unable to find non-zero witness for vector field F(x) over Int.")
    vf_comp_idx, vf_env_w = vf_wit
    vf_env_lit = format_lean_int_env(vf_env_w)
    vf_pair_lit = f"({vf_comp_idx}, {vf_trees[vf_comp_idx].pexpr_src})"
    blocks.extend([
        f"theorem {thm_df} : ({D_F} : Int) > 0 := by decide",
        f"#print axioms {thm_df}",
        (
            f"theorem {thm_vfnz} : PExpr.vfExistsNonZero sindy_vf :=\n"
            f"  ⟨{vf_env_lit}, {vf_pair_lit}, by decide, by decide⟩"
        ),
        f"#print axioms {thm_vfnz}",
    ])
    theorems.extend([thm_df, thm_vfnz])
    axioms.extend(["LEAN4_ALGEBRAIC_Z_VF_DENOM_POS", "LEAN4_ALGEBRAIC_Z_VF_NONZERO"])

    # 1. Emit algebraic Lie-derivative cancellation + existential non-vacuity theorems for EVERY invariant
    n_inv_emitted = 0
    inv_pair_defs: list[tuple[str, str, str, str]] = []  # (num_ref, den_ref, num_src, den_src)
    for idx, h_ast in enumerate(inv_asts):
        if not _is_laurent_expr_ast(h_ast):
            raise ValueError(
                f"Invariant #{idx} is not a polynomial/Laurent ExprAST; "
                "refusing silent skip / partial FORMALLY_PROVEN."
            )
        req_dens: list[_LeanPExprTree] = []
        budget = [0]
        num_tree, den_tree, _ = _compile_laurent_ast_structural(h_ast, var_index, req_dens, budget)
        n_inv_emitted += 1

        # Emit existential non-vanishing obligations for every intermediate denominator (blocks ((x-x)^-1)^-1 / ^0)
        seen_dens: set[str] = set()
        if not _p_is_one(den_tree):
            seen_dens.add(den_tree.pexpr_src)
        subden_idx = 0
        for d_tree in req_dens:
            if _p_is_one(d_tree) or d_tree.pexpr_src in seen_dens:
                continue
            seen_dens.add(d_tree.pexpr_src)
            thm_sd = f"sindy_inv_{idx}_subden_{subden_idx}_nonzero"
            sd_env = find_nonzero_witness(d_tree.pexpr_src, n_vars)
            if sd_env is None:
                raise ValueError(
                    f"Unable to find non-zero witness for intermediate denominator #{subden_idx} of invariant #{idx}."
                )
            blocks.extend([
                (
                    f"theorem {thm_sd} : PExpr.existsNonZero ({d_tree.pexpr_src}) :=\n"
                    f"  ⟨{format_lean_int_env(sd_env)}, by decide⟩"
                ),
                f"#print axioms {thm_sd}",
            ])
            theorems.append(thm_sd)
            axioms.append(f"LEAN4_ALGEBRAIC_Z_NONZERO_SUBDEN_INV_{idx}_{subden_idx}")
            subden_idx += 1

        if _p_is_one(den_tree):
            # Pure polynomial invariant: sum_i (dh/dx_i)(x) * F_i(x) = 0 over Int + existential non-constant
            def_h = f"sindy_inv_{idx}"
            thm = f"sindy_conservation_inv_{idx}"
            thm_nc = f"sindy_inv_{idx}_nonconstant"
            nc_pair = find_poly_nonconstant_witness(num_tree.pexpr_src, n_vars)
            if nc_pair is None:
                raise ValueError(f"Unable to find non-constant witness for polynomial invariant #{idx}.")
            e1, e2 = nc_pair
            blocks.extend([
                f"def {def_h} : PExpr := {num_tree.pexpr_src}",
                (
                    f"theorem {thm_nc} : PExpr.existsNonConstant {def_h} :=\n"
                    f"  ⟨{format_lean_int_env(e1)}, {format_lean_int_env(e2)}, by decide⟩"
                ),
                f"#print axioms {thm_nc}",
                f"theorem {thm} : ∀ {binders}, evalLieDeriv {env_fn} sindy_vf {def_h} = 0 := by",
                f"  intro {intros}",
                f"  exact conservation_of_norm sindy_vf {def_h} (by decide) {env_fn}",
                f"#print axioms {thm}",
            ])
            theorems.extend([thm_nc, thm])
            axioms.extend([
                f"LEAN4_ALGEBRAIC_Z_NONCONSTANT_INV_{idx}",
                f"LEAN4_ALGEBRAIC_Z_LIE_DERIV_ZERO_POLY_INV_{idx}",
            ])
            inv_pair_defs.append((def_h, "(PExpr.c 1)", num_tree.pexpr_src, "(PExpr.c 1)"))
        else:
            # Laurent / inverse-coupling invariant h = num / den:
            # proves existential non-zero den, existential non-constancy, and den * L_F(num) = num * L_F(den)
            def_num = f"sindy_inv_{idx}_num"
            def_den = f"sindy_inv_{idx}_den"
            thm = f"sindy_quot_conservation_inv_{idx}"
            thm_den_nz = f"sindy_inv_{idx}_den_nonzero"
            thm_nc = f"sindy_inv_{idx}_nonconstant"
            den_env = find_nonzero_witness(den_tree.pexpr_src, n_vars)
            if den_env is None:
                raise ValueError(f"Unable to find non-zero denominator witness for Laurent invariant #{idx}.")
            qnc_pair = find_quot_nonconstant_witness(num_tree.pexpr_src, den_tree.pexpr_src, n_vars)
            if qnc_pair is None:
                raise ValueError(f"Unable to find non-constant witness for Laurent invariant #{idx}.")
            qe1, qe2 = qnc_pair
            blocks.extend([
                f"def {def_num} : PExpr := {num_tree.pexpr_src}",
                f"def {def_den} : PExpr := {den_tree.pexpr_src}",
                (
                    f"theorem {thm_den_nz} : PExpr.existsNonZero {def_den} :=\n"
                    f"  ⟨{format_lean_int_env(den_env)}, by decide⟩"
                ),
                f"#print axioms {thm_den_nz}",
                (
                    f"theorem {thm_nc} : PExpr.quotExistsNonConstant {def_num} {def_den} :=\n"
                    f"  ⟨{format_lean_int_env(qe1)}, {format_lean_int_env(qe2)}, by decide⟩"
                ),
                f"#print axioms {thm_nc}",
                f"theorem {thm} : ∀ {binders},",
                f"    {def_den}.eval {env_fn} * evalLieDeriv {env_fn} sindy_vf {def_num}",
                f"    = {def_num}.eval {env_fn} * evalLieDeriv {env_fn} sindy_vf {def_den} := by",
                f"  intro {intros}",
                f"  exact quot_conservation_of_norm sindy_vf {def_num} {def_den} (by decide) {env_fn}",
                f"#print axioms {thm}",
            ])
            theorems.extend([thm_den_nz, thm_nc, thm])
            axioms.extend([
                f"LEAN4_ALGEBRAIC_Z_NONZERO_DENOM_INV_{idx}",
                f"LEAN4_ALGEBRAIC_Z_NONCONSTANT_INV_{idx}",
                f"LEAN4_ALGEBRAIC_Z_LIE_DERIV_ZERO_LAURENT_INV_{idx}",
            ])
            inv_pair_defs.append((def_num, def_den, num_tree.pexpr_src, den_tree.pexpr_src))

    # 1b. Functional independence via cleared Jacobian minor non-vanishing when >= 2 invariants claimed
    if len(inv_pair_defs) >= 2:
        k_inv = len(inv_pair_defs)
        if k_inv > n_vars:
            raise ValueError(
                f"Claimed {k_inv} conserved invariants in {n_vars}-dimensional phase space "
                "cannot be functionally independent."
            )
        if k_inv > _MAX_INDEPENDENCE_INVS:
            raise ValueError(
                f"Functional independence Jacobian minor check supports at most {_MAX_INDEPENDENCE_INVS} "
                f"simultaneous invariants in Lean 4 kernel, got {k_inv}."
            )
        ind_wit = find_jacobian_independence_witness(
            [(ns, ds) for _, _, ns, ds in inv_pair_defs], n_vars
        )
        if ind_wit is None:
            raise ValueError("Unable to find Jacobian functional-independence witness over Int.")
        cols_w, env_ind = ind_wit
        pairs_lean = "[" + ", ".join(f"({nr}, {dr})" for nr, dr, _, _ in inv_pair_defs) + "]"
        dens_lean = "[" + ", ".join(dr for _, dr, _, _ in inv_pair_defs) + "]"
        cols_lean = "[" + ", ".join(str(c) for c in cols_w) + "]"
        thm_ind = "sindy_invariants_functionally_independent"
        blocks.extend([
            (
                f"theorem {thm_ind} :\n"
                f"    ∃ env, allDensNonZero env {dens_lean} ∧ "
                f"detInt (jacobianMinor env {pairs_lean} {cols_lean}) ≠ 0 :=\n"
                f"  ⟨{format_lean_int_env(env_ind)}, by decide⟩"
            ),
            f"#print axioms {thm_ind}",
        ])
        theorems.append(thm_ind)
        axioms.append("LEAN4_ALGEBRAIC_Z_FUNCTIONAL_INDEPENDENCE")

    # 2. Emit universal algebraic symmetry-commutation theorems [L_a, F]^j = 0 over Int
    n_sym_emitted = 0
    compiled_gens: list[tuple[str, str, str, list[_LeanPExprTree], int]] = []
    if not verify_symmetries and symmetry_generators:
        raise ValueError(
            "verify_symmetries=False with non-empty symmetry_generators is disallowed; "
            "refusing partial FORMALLY_PROVEN."
        )

    if verify_symmetries:
        used_gen_ids: set[str] = set()
        for g_idx, gen in enumerate(symmetry_generators):
            if not all(_is_poly_expr_ast(a) for a in gen.vector_field_ast.values()):
                raise ValueError(
                    f"Symmetry generator #{g_idx} has non-polynomial components; "
                    "refusing silent skip / partial FORMALLY_PROVEN."
                )
            base_g = _sanitize_lean_ident(gen.name, prefix=f"L{g_idx}_")
            safe_g = base_g
            suffix = 1
            while safe_g in used_gen_ids:
                safe_g = f"{base_g}_{suffix}"
                suffix += 1
            used_gen_ids.add(safe_g)

            g_trees, D_L = _compile_vector_field_common_denom(
                ordered_syms, gen.vector_field_ast, var_index, require_all_keys=False
            )
            g_entries = ",\n  ".join(f"({i}, {t.pexpr_src})" for i, t in enumerate(g_trees))
            vf_g_def = f"sindy_sym_vf_{g_idx}_{safe_g}"
            thm_dl = f"sindy_sym_{g_idx}_{safe_g}_denom_pos"
            thm_nz = f"sindy_sym_{g_idx}_{safe_g}_nonzero"
            g_wit = find_vf_nonzero_witness([t.pexpr_src for t in g_trees], n_vars)
            if g_wit is None:
                raise ValueError(f"Unable to find non-zero witness for symmetry generator #{g_idx} ({safe_g}).")
            g_cidx, g_env_w = g_wit
            g_pair_lit = f"({g_cidx}, {g_trees[g_cidx].pexpr_src})"
            blocks.extend([
                f"-- Symmetry generator {safe_g} (D_L = {D_L})",
                f"def {vf_g_def} : List (Nat × PExpr) := [\n  {g_entries}\n]",
                f"theorem {thm_dl} : ({D_L} : Int) > 0 := by decide",
                f"#print axioms {thm_dl}",
                (
                    f"theorem {thm_nz} : PExpr.vfExistsNonZero {vf_g_def} :=\n"
                    f"  ⟨{format_lean_int_env(g_env_w)}, {g_pair_lit}, by decide, by decide⟩"
                ),
                f"#print axioms {thm_nz}",
            ])
            theorems.extend([thm_dl, thm_nz])
            axioms.append(f"LEAN4_ALGEBRAIC_Z_SYMMETRY_NONZERO_{safe_g.upper()}")
            compiled_gens.append((gen.name, safe_g, vf_g_def, g_trees, D_L))

            for comp_i, sym_name in enumerate(ordered_syms):
                safe_c = _sanitize_lean_ident(sym_name, prefix=f"c{comp_i}_")
                thm_c = f"sindy_sym_comm_{g_idx}_{safe_g}_comp_{comp_i}_{safe_c}"
                compL_src = g_trees[comp_i].pexpr_src
                compF_src = vf_trees[comp_i].pexpr_src
                blocks.extend([
                    f"theorem {thm_c} : ∀ {binders},",
                    f"    evalLieDeriv {env_fn} {vf_g_def} ({compF_src})",
                    f"    = evalLieDeriv {env_fn} sindy_vf ({compL_src}) := by",
                    f"  intro {intros}",
                    f"  exact symmetry_commutator_of_norm {vf_g_def} sindy_vf ({compL_src}) ({compF_src}) (by decide) {env_fn}",
                    f"#print axioms {thm_c}",
                ])
                theorems.append(thm_c)
                n_sym_emitted += 1
            axioms.append(f"LEAN4_ALGEBRAIC_Z_SYMMETRY_COMMUTATOR_{safe_g.upper()}")

    # 3. Prove [L_a, L_b] = f^c_{ab} L_c directly linking symmetry_generators to structure_constants
    if structure_constants is not None and (bool(structure_constants) or bool(symmetry_generators)):
        if not verify_symmetries or not compiled_gens:
            raise ValueError(
                "Cannot certify structure_constants alongside vector_field_ast without matching "
                "symmetry_generators (refusing decoupled abstract Lie certification)."
            )
        gen_orig_names = [g[0] for g in compiled_gens]
        sc_names, sc_tensor, antisym_w = normalize_structure_constants(
            structure_constants, generator_names=gen_orig_names
        )
        if antisym_w is not None:
            raise ValueError(f"Invalid structure_constants: {antisym_w}")
        if sc_names != gen_orig_names:
            raise ValueError(
                f"structure_constants generators {sc_names} do not match symmetry_generators {gen_orig_names}."
            )
        n_gen = len(compiled_gens)
        for a in range(n_gen):
            _, safe_a, vf_a, trees_a, D_a = compiled_gens[a]
            for b in range(a + 1, n_gen):
                _, safe_b, vf_b, trees_b, D_b = compiled_gens[b]
                coeffs_ab: list[tuple[int, Fraction]] = []
                M_ab = D_a * D_b
                for c in range(n_gen):
                    f_abc = sc_tensor.get((a + 1, b + 1, c + 1))
                    if f_abc is not None and f_abc != 0:
                        coeffs_ab.append((c, f_abc))
                        M_ab = math.lcm(M_ab, compiled_gens[c][4] * f_abc.denominator)
                        if M_ab.bit_length() > MAX_INT_BITS:
                            raise ValueError(f"Cleared Lie-closure scale exceeds {MAX_INT_BITS}-bit cap.")
                scale_ab = M_ab // (D_a * D_b)
                if scale_ab <= 0 or M_ab.bit_length() > MAX_INT_BITS:
                    raise ValueError(f"Invalid cleared Lie-closure scale for ({safe_a}, {safe_b}).")
                for comp_i, sym_name in enumerate(ordered_syms):
                    safe_c_name = _sanitize_lean_ident(sym_name, prefix=f"c{comp_i}_")
                    rhs_terms: list[_LeanPExprTree] = []
                    for c_idx, f_abc in coeffs_ab:
                        D_c = compiled_gens[c_idx][4]
                        num_w = M_ab * f_abc.numerator
                        den_w = D_c * f_abc.denominator
                        if num_w % den_w != 0:
                            raise ValueError(
                                f"Non-exact Lie-closure scaling for ({safe_a}, {safe_b}) -> {c_idx}: "
                                f"{num_w} is not divisible by {den_w}."
                            )
                        w_c = num_w // den_w
                        if w_c != 0:
                            rhs_terms.append(_p_mul_clean(_p_const(w_c), compiled_gens[c_idx][3][comp_i]))
                    if not rhs_terms:
                        rhs_tree = _p_const(0)
                    else:
                        rhs_tree = rhs_terms[0]
                        for t in rhs_terms[1:]:
                            rhs_tree = _p_add(rhs_tree, t)
                        if len(rhs_tree.pexpr_src) > MAX_PEXPR_SRC_LEN or len(rhs_tree.int_src) > MAX_PEXPR_SRC_LEN:
                            raise ValueError("Lie-closure RHS PExpr exceeds source size budget.")
                    rhs_def = f"sindy_lie_rhs_{a}_{b}_c{comp_i}"
                    thm_cl = f"sindy_lie_closure_{a}_{b}_{safe_a}_{safe_b}_c{comp_i}_{safe_c_name}"
                    compA_src = trees_a[comp_i].pexpr_src
                    compB_src = trees_b[comp_i].pexpr_src
                    blocks.extend([
                        f"def {rhs_def} : PExpr := {rhs_tree.pexpr_src}",
                        f"theorem {thm_cl} : ∀ {binders},",
                        f"    ({scale_ab} : Int) * evalLieDeriv {env_fn} {vf_a} ({compB_src})",
                        f"    = ({scale_ab} : Int) * evalLieDeriv {env_fn} {vf_b} ({compA_src}) + {rhs_def}.eval {env_fn} := by",
                        f"  intro {intros}",
                        f"  exact lie_bracket_closure_of_norm {scale_ab} {vf_a} {vf_b} ({compA_src}) ({compB_src}) {rhs_def} (by decide) {env_fn}",
                        f"#print axioms {thm_cl}",
                    ])
                    theorems.append(thm_cl)
                axioms.append(f"LEAN4_ALGEBRAIC_Z_LIE_CLOSURE_{safe_a.upper()}_{safe_b.upper()}")

    if n_inv_emitted == 0 and n_sym_emitted == 0 and not extra_theorems:
        raise ValueError("No formalizable polynomial/Laurent invariants or symmetries found.")

    blocks.extend(extra_tail_blocks)

    src = (
        LEAN4_CORE_PRELUDE
        + "\n"
        + LEAN4_CONSERVATION_PRELUDE
        + "\nopen PhysicsBlackboard\n\n"
        + "\n\n".join(blocks)
        + "\n"
    )
    if len(theorems) > MAX_LEAN_THEOREMS:
        raise ValueError(
            f"Lean 4 conservation bundle has {len(theorems)} theorems, exceeding cap {MAX_LEAN_THEOREMS}."
        )
    if len(src) > MAX_LEAN_BUNDLE_CHARS:
        raise ValueError(
            f"Lean 4 conservation bundle size ({len(src)} chars) exceeds cap {MAX_LEAN_BUNDLE_CHARS}."
        )
    return LeanObligationBundle(src, tuple(theorems), tuple(axioms))
