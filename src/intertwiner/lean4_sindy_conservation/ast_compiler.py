from __future__ import annotations

import math
from collections.abc import Sequence

from intertwiner.blackboard_ast import (
    ExactRational,
    ExprAST,
    Rat,
)
from intertwiner.lean4_verifier_plugin import (
    MAX_PEXPR_EXPONENT,
    _compile_ast_structural,
    _is_poly_expr_ast,
    _LeanPExprTree,
    _p_add,
    _p_const,
    _p_mul,
    _p_pow,
    _p_var,
)

from .prelude import (
    MAX_INT_BITS,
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
    if (
        budget[0] > MAX_PEXPR_NODES
        or len(tree.pexpr_src) > MAX_PEXPR_SRC_LEN
        or len(tree.int_src) > MAX_PEXPR_SRC_LEN
    ):
        raise ValueError(
            f"PExpr size budget exceeded (nodes={budget[0]}/{MAX_PEXPR_NODES}, "
            f"pexpr_chars={len(tree.pexpr_src)}/{MAX_PEXPR_SRC_LEN}, "
            f"int_chars={len(tree.int_src)}/{MAX_PEXPR_SRC_LEN}); refusing exponential expansion."
        )
    if abs(denom).bit_length() > MAX_INT_BITS:
        raise ValueError(f"Cleared integer denominator exceeds {MAX_INT_BITS}-bit cap.")
    return tree

def _p_pow_clean(base: _LeanPExprTree, exp: int, budget: list[int]) -> _LeanPExprTree:
    if exp < 0 or exp > MAX_PEXPR_EXPONENT:
        raise ValueError(
            f"Exponent {exp} outside allowed Laurent PExpr range [0, {MAX_PEXPR_EXPONENT}]."
        )
    if exp == 0 or _p_is_one(base):
        return _p_const(1)
    if exp == 1:
        return base
    return _charge_pexpr_budget(_p_pow(base, exp), budget)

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
        if (
            len(tree_i.pexpr_src) > MAX_PEXPR_SRC_LEN
            or len(tree_i.int_src) > MAX_PEXPR_SRC_LEN
            or abs(d_i).bit_length() > MAX_INT_BITS
        ):
            raise ValueError(f"Vector field component F[{sym!r}] exceeds Lean 4 PExpr size/bit budget.")
        raw_compiled.append((tree_i, d_i))

    D_F = 1
    for _, d_i in raw_compiled:
        D_F = math.lcm(D_F, d_i)
        if D_F.bit_length() > MAX_INT_BITS:
            raise ValueError(f"Vector field common denominator exceeds {MAX_INT_BITS}-bit cap.")

    scaled: list[_LeanPExprTree] = []
    for sym, (tree_i, d_i) in zip(ordered_syms, raw_compiled, strict=True):
        s_tree = _p_mul_clean(_p_const(D_F // d_i), tree_i)
        if len(s_tree.pexpr_src) > MAX_PEXPR_SRC_LEN or len(s_tree.int_src) > MAX_PEXPR_SRC_LEN:
            raise ValueError(
                f"Vector field component F[{sym!r}] exceeds Lean 4 PExpr source budget after denominator clearing."
            )
        scaled.append(s_tree)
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


def _env_expr_lean_ring(
    ordered_syms: Sequence[str],
    var_index: dict[str, tuple[int, str]],
) -> tuple[str, str, str]:
    """Polymorphic commutative-ring binders and environment function over `{α : Type} [CommRingLaw α]`."""
    binders = " ".join(f"({var_index[s][1]} : α)" for s in ordered_syms)
    intros = " ".join(var_index[s][1] for s in ordered_syms)
    arms = " ".join(f"| {var_index[s][0]} => {var_index[s][1]}" for s in ordered_syms)
    env_fn = f"(fun idx => match idx with {arms} | _ => CommRingLaw.zero)"
    return binders, intros, env_fn
