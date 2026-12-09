from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

from intertwiner.blackboard_ast import (
    ExactRational,
    ExprAST,
    Rat,
)
from intertwiner.gap_lie_verifier import normalize_structure_constants
from intertwiner.jet_sindy_poincare import (
    CandidateInvariant,
    SymmetryGenerator,
)
from intertwiner.lean4_verifier_plugin import (
    LEAN4_CORE_PRELUDE,
    MAX_PEXPR_EXPONENT,
    LeanObligationBundle,
    _build_unique_lean_var_index,
    _collect_ast_symbols,
    _compile_ast_structural,
    _is_poly_expr_ast,
    _LeanPExprTree,
    _p_add,
    _p_const,
    _p_mul,
    _p_var,
    _sanitize_lean_ident,
)

from .prelude import (
    LEAN4_CONSERVATION_PRELUDE,
    MAX_INT_BITS,
    MAX_LEAN_BUNDLE_CHARS,
    MAX_LEAN_THEOREMS,
    MAX_PEXPR_NODES,
    MAX_PEXPR_SRC_LEN,
)


def _is_laurent_expr_ast(node: ExprAST) -> bool:
    """True for polynomial or rational/Laurent ExprASTs (allowing negative integer powers)."""
    if node.op in {"sym", "rat"}:
        return True
    if node.op in {"add", "mul"}:
        return all(_is_laurent_expr_ast(a) for a in node.args)
    if node.op == "pow":
        base, exp = node.args
        return (
            exp.op == "rat"
            and isinstance(exp.value, ExactRational)
            and exp.value.q == 1
            and _is_laurent_expr_ast(base)
        )
    return False

def _p_is_one(tree: _LeanPExprTree) -> bool:
    return tree.pexpr_src in {"PExpr.c 1", "(PExpr.c 1)"}

def _p_mul_clean(a: _LeanPExprTree, b: _LeanPExprTree) -> _LeanPExprTree:
    if _p_is_one(a):
        return b
    if _p_is_one(b):
        return a
    return _p_mul(a, b)

def _charge_pexpr_budget(tree: _LeanPExprTree, budget: list[int], denom: int = 1) -> _LeanPExprTree:
    budget[0] += 1
    if budget[0] > MAX_PEXPR_NODES or len(tree.pexpr_src) > MAX_PEXPR_SRC_LEN:
        raise ValueError(
            f"PExpr size budget exceeded (nodes={budget[0]}/{MAX_PEXPR_NODES}, "
            f"chars={len(tree.pexpr_src)}/{MAX_PEXPR_SRC_LEN}); refusing exponential expansion."
        )
    if abs(denom).bit_length() > MAX_INT_BITS:
        raise ValueError(f"Cleared integer denominator exceeds {MAX_INT_BITS}-bit cap.")
    return tree

def _p_pow_clean(base: _LeanPExprTree, exp: int, budget: list[int]) -> _LeanPExprTree:
    if exp < 0 or exp > MAX_PEXPR_EXPONENT:
        raise ValueError(
            f"Exponent {exp} outside allowed Laurent PExpr range [0, {MAX_PEXPR_EXPONENT}]."
        )
    if exp == 0:
        return _p_const(1)
    acc = base
    for _ in range(exp - 1):
        acc = _charge_pexpr_budget(_p_mul_clean(acc, base), budget)
    return acc

def _compile_laurent_ast_structural(
    node: ExprAST,
    var_index: dict[str, tuple[int, str]],
    required_nonzero_dens: list[_LeanPExprTree],
    budget: list[int],
) -> tuple[_LeanPExprTree, _LeanPExprTree, int]:
    """
    Structurally represent a polynomial or Laurent ExprAST as:
        node == num_tree / (int_denom * den_tree)
    with zero algebraic expansion. Pure polynomials always yield den_tree == PExpr.c 1.
    Appends every denominator encountered (including inside nested negative/zero powers)
    into ``required_nonzero_dens`` so zero-denominator expressions cannot be cancelled away.
    """
    if node.op == "sym":
        assert isinstance(node.value, str)
        if node.value == "I":
            raise ValueError(
                "Imaginary unit symbol 'I' cannot be compiled into integer Lean 4 PExpr obligations."
            )
        idx, lvar = var_index[node.value]
        return _charge_pexpr_budget(_p_var(idx, lvar), budget), _p_const(1), 1

    if node.op == "rat":
        assert isinstance(node.value, ExactRational)
        if abs(node.value.p).bit_length() > MAX_INT_BITS or abs(node.value.q).bit_length() > MAX_INT_BITS:
            raise ValueError(f"Rational literal exceeds {MAX_INT_BITS}-bit cap.")
        return _charge_pexpr_budget(_p_const(node.value.p), budget, node.value.q), _p_const(1), node.value.q

    if node.op == "mul":
        if not node.args:
            return _p_const(1), _p_const(1), 1
        num, den, q = _compile_laurent_ast_structural(node.args[0], var_index, required_nonzero_dens, budget)
        for arg in node.args[1:]:
            n_i, d_i, q_i = _compile_laurent_ast_structural(arg, var_index, required_nonzero_dens, budget)
            q *= q_i
            num = _charge_pexpr_budget(_p_mul_clean(num, n_i), budget, q)
            den = _charge_pexpr_budget(_p_mul_clean(den, d_i), budget, q)
        return num, den, q

    if node.op == "add":
        if not node.args:
            return _p_const(0), _p_const(1), 1
        num, den, q = _compile_laurent_ast_structural(node.args[0], var_index, required_nonzero_dens, budget)
        for arg in node.args[1:]:
            n_i, d_i, q_i = _compile_laurent_ast_structural(arg, var_index, required_nonzero_dens, budget)
            q_lcm = math.lcm(q, q_i)
            s1 = q_lcm // q
            s2 = q_lcm // q_i
            lhs_scaled = _charge_pexpr_budget(_p_mul_clean(_p_const(s1), num), budget, q_lcm)
            rhs_scaled = _charge_pexpr_budget(_p_mul_clean(_p_const(s2), n_i), budget, q_lcm)
            if den.pexpr_src == d_i.pexpr_src:
                num = _charge_pexpr_budget(_p_add(lhs_scaled, rhs_scaled), budget, q_lcm)
                q = q_lcm
            else:
                num = _charge_pexpr_budget(
                    _p_add(_p_mul_clean(lhs_scaled, d_i), _p_mul_clean(rhs_scaled, den)), budget, q_lcm
                )
                den = _charge_pexpr_budget(_p_mul_clean(den, d_i), budget, q_lcm)
                q = q_lcm
        return num, den, q

    if node.op == "pow":
        base, exp = node.args
        assert exp.op == "rat" and isinstance(exp.value, ExactRational) and exp.value.q == 1
        k = exp.value.p
        if abs(k) > MAX_PEXPR_EXPONENT:
            raise ValueError(
                f"Exponent {k} outside allowed Laurent PExpr range [-{MAX_PEXPR_EXPONENT}, {MAX_PEXPR_EXPONENT}]."
            )
        # Always compile base first (even when k == 0) so inner negative-power denominators
        # such as ((x - x)^(-1))^0 are still recorded in required_nonzero_dens.
        bn, bd, bq = _compile_laurent_ast_structural(base, var_index, required_nonzero_dens, budget)
        if k == 0:
            return _p_const(1), _p_const(1), 1
        if k > 0:
            if bq > 1 and k * bq.bit_length() > MAX_INT_BITS:
                raise ValueError(
                    f"Power denominator exceeds {MAX_INT_BITS}-bit cap (base_denom_bits={bq.bit_length()}, exp={k})."
                )
            q_pow = bq ** k
            return (
                _charge_pexpr_budget(_p_pow_clean(bn, k, budget), budget, q_pow),
                _charge_pexpr_budget(_p_pow_clean(bd, k, budget), budget, q_pow),
                q_pow,
            )
        # Negative power: (bn / (bq * bd))^{-|k|} = (bq^{|k|} * bd^{|k|}) / bn^{|k|}
        if bn.pexpr_src in {"PExpr.c 0", "(PExpr.c 0)"}:
            raise ValueError("Division by zero literal in negative power ExprAST.")
        if not _p_is_one(bn):
            required_nonzero_dens.append(bn)
        ak = -k
        if bq > 1 and ak * bq.bit_length() > MAX_INT_BITS:
            raise ValueError(
                f"Negative-power numerator scale exceeds {MAX_INT_BITS}-bit cap (base_denom_bits={bq.bit_length()}, exp={k})."
            )
        q_ak = bq ** ak
        new_num = _charge_pexpr_budget(_p_mul_clean(_p_const(q_ak), _p_pow_clean(bd, ak, budget)), budget, q_ak)
        new_den = _charge_pexpr_budget(_p_pow_clean(bn, ak, budget), budget)
        return new_num, new_den, 1

    raise ValueError(f"Unsupported ExprAST op for Laurent PExpr compilation: {node.op!r}")

def _compile_vector_field_common_denom(
    ordered_syms: Sequence[str],
    vf_asts: dict[str, ExprAST],
    var_index: dict[str, tuple[int, str]],
    *,
    require_all_keys: bool = True,
) -> tuple[list[_LeanPExprTree], int]:
    """
    Compile a polynomial vector field F(x) into integer PExpr components
    sharing a single positive common denominator D_F: F_i = scaled_i / D_F.
    """
    raw_compiled: list[tuple[_LeanPExprTree, int]] = []
    for sym in ordered_syms:
        if require_all_keys and sym not in vf_asts:
            raise ValueError(
                f"Phase symbol {sym!r} is missing from vector_field_ast; refusing silent zero derivative."
            )
        ast_i = vf_asts.get(sym, Rat(0))
        if not _is_poly_expr_ast(ast_i):
            raise ValueError(f"Vector field component F[{sym!r}] must be polynomial for Lean 4 PExpr reflection.")
        tree_i, d_i = _compile_ast_structural(ast_i, var_index)
        if len(tree_i.pexpr_src) > MAX_PEXPR_SRC_LEN or abs(d_i).bit_length() > MAX_INT_BITS:
            raise ValueError(f"Vector field component F[{sym!r}] exceeds Lean 4 PExpr size/bit budget.")
        raw_compiled.append((tree_i, d_i))

    D_F = 1
    for _, d_i in raw_compiled:
        D_F = math.lcm(D_F, d_i)
        if D_F.bit_length() > MAX_INT_BITS:
            raise ValueError(f"Vector field common denominator exceeds {MAX_INT_BITS}-bit cap.")

    scaled = [
        _p_mul_clean(_p_const(D_F // d_i), tree_i) for tree_i, d_i in raw_compiled
    ]
    return scaled, D_F

def _env_expr_lean(
    ordered_syms: Sequence[str],
    var_index: dict[str, tuple[int, str]],
) -> tuple[str, str, str]:
    binders = " ".join(f"({var_index[s][1]} : Int)" for s in ordered_syms)
    intros = " ".join(var_index[s][1] for s in ordered_syms)
    arms = " ".join(f"| {var_index[s][0]} => {var_index[s][1]}" for s in ordered_syms)
    env_fn = f"(fun idx => match idx with {arms} | _ => 0)"
    return binders, intros, env_fn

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

    # Verify D_F > 0 and sindy_vf != 0 so clearing denominator is non-vacuous over Z
    thm_df = "sindy_vf_common_denom_pos"
    thm_vfnz = "sindy_vf_nonzero"
    blocks.extend([
        f"theorem {thm_df} : ({D_F} : Int) > 0 := by decide",
        f"#print axioms {thm_df}",
        f"theorem {thm_vfnz} : PExpr.vfIsNonZero sindy_vf = true := by decide",
        f"#print axioms {thm_vfnz}",
    ])
    theorems.extend([thm_df, thm_vfnz])
    axioms.extend(["LEAN4_ALGEBRAIC_Z_VF_DENOM_POS", "LEAN4_ALGEBRAIC_Z_VF_NONZERO"])

    # 1. Emit algebraic Lie-derivative cancellation + non-vacuity theorems for EVERY invariant
    n_inv_emitted = 0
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

        # Emit PExpr.isNonZero obligations for every intermediate denominator (blocks ((x-x)^-1)^-1 / ^0)
        seen_dens: set[str] = set()
        if not _p_is_one(den_tree):
            seen_dens.add(den_tree.pexpr_src)
        subden_idx = 0
        for d_tree in req_dens:
            if _p_is_one(d_tree) or d_tree.pexpr_src in seen_dens:
                continue
            seen_dens.add(d_tree.pexpr_src)
            thm_sd = f"sindy_inv_{idx}_subden_{subden_idx}_nonzero"
            blocks.extend([
                f"theorem {thm_sd} : PExpr.isNonZero ({d_tree.pexpr_src}) = true := by decide",
                f"#print axioms {thm_sd}",
            ])
            theorems.append(thm_sd)
            axioms.append(f"LEAN4_ALGEBRAIC_Z_NONZERO_SUBDEN_INV_{idx}_{subden_idx}")
            subden_idx += 1

        if _p_is_one(den_tree):
            # Pure polynomial invariant: sum_i (dh/dx_i)(x) * F_i(x) = 0 over Int + non-constant
            def_h = f"sindy_inv_{idx}"
            thm = f"sindy_conservation_inv_{idx}"
            thm_nc = f"sindy_inv_{idx}_nonconstant"
            blocks.extend([
                f"def {def_h} : PExpr := {num_tree.pexpr_src}",
                f"theorem {thm_nc} : PExpr.isNonConstant {n_vars} {def_h} = true := by decide",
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
        else:
            # Laurent / inverse-coupling invariant h = num / den:
            # proves den.norm != [], non-constant, and den * L_F(num) = num * L_F(den) over Int
            def_num = f"sindy_inv_{idx}_num"
            def_den = f"sindy_inv_{idx}_den"
            thm = f"sindy_quot_conservation_inv_{idx}"
            thm_den_nz = f"sindy_inv_{idx}_den_nonzero"
            thm_nc = f"sindy_inv_{idx}_nonconstant"
            blocks.extend([
                f"def {def_num} : PExpr := {num_tree.pexpr_src}",
                f"def {def_den} : PExpr := {den_tree.pexpr_src}",
                f"theorem {thm_den_nz} : PExpr.isNonZero {def_den} = true := by decide",
                f"#print axioms {thm_den_nz}",
                f"theorem {thm_nc} : PExpr.quotIsNonConstant {n_vars} {def_num} {def_den} = true := by decide",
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

    # 2. Emit universal algebraic symmetry-commutation theorems [L_a, F]^j = 0 over Int
    n_sym_emitted = 0
    compiled_gens: list[tuple[str, str, str, list[_LeanPExprTree], int]] = []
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
            blocks.extend([
                f"-- Symmetry generator {safe_g} (D_L = {D_L})",
                f"def {vf_g_def} : List (Nat × PExpr) := [\n  {g_entries}\n]",
                f"theorem {thm_dl} : ({D_L} : Int) > 0 := by decide",
                f"#print axioms {thm_dl}",
                f"theorem {thm_nz} : PExpr.vfIsNonZero {vf_g_def} = true := by decide",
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
    if structure_constants:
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
                        w_c = int((M_ab * f_abc) // D_c)
                        if w_c != 0:
                            rhs_terms.append(_p_mul_clean(_p_const(w_c), compiled_gens[c_idx][3][comp_i]))
                    if not rhs_terms:
                        rhs_tree = _p_const(0)
                    else:
                        rhs_tree = rhs_terms[0]
                        for t in rhs_terms[1:]:
                            rhs_tree = _p_add(rhs_tree, t)
                        if len(rhs_tree.pexpr_src) > MAX_PEXPR_SRC_LEN:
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
