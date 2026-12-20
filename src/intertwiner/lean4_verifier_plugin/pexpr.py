from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from intertwiner.blackboard_ast import (
    ExactRational,
    ExprAST,
)

from .prelude import MAX_INT_BITS, MAX_PEXPR_EXPONENT, MAX_PEXPR_NODES, MAX_PEXPR_SRC_LEN

# =============================================================================
# 2. Structural ExprAST -> Lean 4 PExpr Compiler (SymPy Outside the TCB)
# =============================================================================

_IDENT_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_]")
_LEAN4_RESERVED_KEYWORDS = frozenset({
    "abbrev", "admit", "Array", "attribute", "axiom", "Bool", "by", "calc",
    "class", "def", "deriving", "do", "else", "end", "example", "false",
    "fun", "have", "if", "import", "in", "inductive", "instance", "Int",
    "lemma", "let", "List", "macro", "match", "mutual", "namespace", "Nat",
    "noncomputable", "notation", "opaque", "open", "partial", "PExpr",
    "PhysicsBlackboard", "private", "Prop", "protected", "return", "section",
    "set_option", "show", "sorry", "Sort", "structure", "suffices", "syntax",
    "then", "theorem", "true", "Type", "universe", "unsafe", "variable",
    "where", "with",
})

def _sanitize_lean_ident(name: str, *, prefix: str = "id_") -> str:
    """Strictly sanitize an arbitrary string into a safe Lean 4 [A-Za-z0-9_] identifier."""
    cleaned = _IDENT_SANITIZE_RE.sub("_", name).strip("_")
    if not cleaned or not (cleaned[0].isalpha() or cleaned[0] == "_"):
        return prefix + (cleaned if cleaned else "0")
    if cleaned in _LEAN4_RESERVED_KEYWORDS:
        return prefix + cleaned
    return cleaned

def _safe_lean_var(name: str) -> str:
    return "v_" + _IDENT_SANITIZE_RE.sub("_", name)

def _build_unique_lean_var_index(ordered_syms: Sequence[str]) -> dict[str, tuple[int, str]]:
    """
    Map each distinct symbol name to (index, unique_lean_identifier),
    preventing binder shadowing when distinct names sanitize to the same string
    (e.g. 'x-1' vs 'x_1').
    """
    used: set[str] = set()
    var_index: dict[str, tuple[int, str]] = {}
    for idx, sym in enumerate(ordered_syms):
        base = _safe_lean_var(sym)
        cand = base
        suffix = 1
        while cand in used:
            cand = f"{base}_{suffix}"
            suffix += 1
        used.add(cand)
        var_index[sym] = (idx, cand)
    return var_index

def _collect_ast_symbols(node: ExprAST, out: set[str]) -> None:
    if node.op == "sym" and isinstance(node.value, str):
        out.add(node.value)
    for a in node.args:
        _collect_ast_symbols(a, out)

def _is_poly_expr_ast(node: ExprAST) -> bool:
    if node.op in {"sym", "rat"}:
        return True
    if node.op in {"add", "mul"}:
        return all(_is_poly_expr_ast(a) for a in node.args)
    if node.op == "pow":
        base, exp = node.args
        return (
            exp.op == "rat"
            and isinstance(exp.value, ExactRational)
            and exp.value.q == 1
            and exp.value.p >= 0
            and _is_poly_expr_ast(base)
        )
    return False

@dataclass(frozen=True)
class _LeanPExprTree:
    """Dual representation: reflective PExpr constructor string + human-readable Int expression."""
    pexpr_src: str
    int_src: str

def _check_len_before_concat(a_len: int, b_len: int, overhead: int, label: str) -> None:
    if a_len + b_len + overhead > MAX_PEXPR_SRC_LEN:
        raise ValueError(
            f"PExpr {label} length ({a_len + b_len + overhead}/{MAX_PEXPR_SRC_LEN}) "
            "would exceed source budget; refusing exponential expansion."
        )


def _p_const(n: int) -> _LeanPExprTree:
    s = f"({n})" if n < 0 else str(n)
    return _LeanPExprTree(pexpr_src=f"(PExpr.c {s})", int_src=f"({n} : Int)")

def _p_var(idx: int, lean_var: str) -> _LeanPExprTree:
    return _LeanPExprTree(pexpr_src=f"(PExpr.v {idx})", int_src=lean_var)

def _p_add(a: _LeanPExprTree, b: _LeanPExprTree) -> _LeanPExprTree:
    _check_len_before_concat(len(a.pexpr_src), len(b.pexpr_src), 13, "pexpr_src")
    _check_len_before_concat(len(a.int_src), len(b.int_src), 5, "int_src")
    return _LeanPExprTree(
        pexpr_src=f"(PExpr.add {a.pexpr_src} {b.pexpr_src})",
        int_src=f"({a.int_src} + {b.int_src})",
    )

def _p_mul(a: _LeanPExprTree, b: _LeanPExprTree) -> _LeanPExprTree:
    _check_len_before_concat(len(a.pexpr_src), len(b.pexpr_src), 13, "pexpr_src")
    _check_len_before_concat(len(a.int_src), len(b.int_src), 5, "int_src")
    return _LeanPExprTree(
        pexpr_src=f"(PExpr.mul {a.pexpr_src} {b.pexpr_src})",
        int_src=f"({a.int_src} * {b.int_src})",
    )

def _p_pow(a: _LeanPExprTree, k: int) -> _LeanPExprTree:
    k_str = str(k)
    _check_len_before_concat(len(a.pexpr_src), len(k_str), 13, "pexpr_src")
    _check_len_before_concat(len(a.int_src), len(k_str), 6, "int_src")
    return _LeanPExprTree(
        pexpr_src=f"(PExpr.pow {a.pexpr_src} {k_str})",
        int_src=f"({a.int_src} ^ {k_str})",
    )

def _check_pexpr_budget(tree: _LeanPExprTree, budget: list[int], denom: int = 1) -> _LeanPExprTree:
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


def _simplify_trivial_poly_ast(node: ExprAST) -> ExprAST:
    """
    Strip trivial syntactic wrappers (x + 0, 1 * x, 0 * x, x^1, x^0, nested add/mul)
    and fold constant rational subexpressions (e.g. `2 + 2 -> 4`, `2 * 3 -> 6`, `2^3 -> 8`)
    without performing algebraic expansion or variable commutation, so trivial
    non-reflexive identities like `x + 0 = x`, `1 * x = x`, or `x + (2 + 2) = x + 4`
    are detected as tautological.
    """
    if node.op in {"sym", "rat"}:
        return node
    if node.op == "add":
        flat: list[ExprAST] = []
        const_acc = Fraction(0, 1)
        for a in node.args:
            sa = _simplify_trivial_poly_ast(a)
            if sa.op == "rat" and isinstance(sa.value, ExactRational):
                const_acc += sa.value.to_fraction()
                continue
            if sa.op == "add":
                for sub in sa.args:
                    if sub.op == "rat" and isinstance(sub.value, ExactRational):
                        const_acc += sub.value.to_fraction()
                    else:
                        flat.append(sub)
            else:
                flat.append(sa)
        if const_acc != 0:
            flat.append(ExprAST(op="rat", value=ExactRational.from_fraction(const_acc)))
        if not flat:
            return ExprAST(op="rat", value=ExactRational(p=0, q=1))
        if len(flat) == 1:
            return flat[0]
        return ExprAST(op="add", args=flat)
    if node.op == "mul":
        flat_m: list[ExprAST] = []
        const_acc = Fraction(1, 1)
        for a in node.args:
            sa = _simplify_trivial_poly_ast(a)
            if sa.op == "rat" and isinstance(sa.value, ExactRational):
                if sa.value.p == 0:
                    return ExprAST(op="rat", value=ExactRational(p=0, q=1))
                const_acc *= sa.value.to_fraction()
                continue
            if sa.op == "mul":
                for sub in sa.args:
                    if sub.op == "rat" and isinstance(sub.value, ExactRational):
                        if sub.value.p == 0:
                            return ExprAST(op="rat", value=ExactRational(p=0, q=1))
                        const_acc *= sub.value.to_fraction()
                    else:
                        flat_m.append(sub)
            else:
                flat_m.append(sa)
        if const_acc == 0:
            return ExprAST(op="rat", value=ExactRational(p=0, q=1))
        if not flat_m:
            return ExprAST(op="rat", value=ExactRational.from_fraction(const_acc))
        if const_acc != 1:
            flat_m.insert(0, ExprAST(op="rat", value=ExactRational.from_fraction(const_acc)))
        if len(flat_m) == 1:
            return flat_m[0]
        return ExprAST(op="mul", args=flat_m)
    if node.op == "pow":
        base_s = _simplify_trivial_poly_ast(node.args[0])
        exp_s = _simplify_trivial_poly_ast(node.args[1])
        if exp_s.op == "rat" and isinstance(exp_s.value, ExactRational) and exp_s.value.q == 1:
            k = exp_s.value.p
            if k == 0:
                return ExprAST(op="rat", value=ExactRational(p=1, q=1))
            if k == 1:
                return base_s
            if (
                base_s.op == "rat"
                and isinstance(base_s.value, ExactRational)
                and 0 < k <= MAX_PEXPR_EXPONENT
                and k * max(1, abs(base_s.value.p).bit_length(), base_s.value.q.bit_length()) <= MAX_INT_BITS
            ):
                folded = base_s.value.to_fraction() ** k
                return ExprAST(op="rat", value=ExactRational.from_fraction(folded))
        return ExprAST(op="pow", args=[base_s, exp_s])
    return node


def _is_trivial_identity(lhs_ast: ExprAST, rhs_ast: ExprAST) -> bool:
    """Return True if lhs_ast == rhs_ast syntactically or after stripping trivial 0/1 wrappers."""
    if lhs_ast == rhs_ast:
        return True
    return _simplify_trivial_poly_ast(lhs_ast) == _simplify_trivial_poly_ast(rhs_ast)


def _substitute_poly_symbols(node: ExprAST, mapping: dict[str, ExprAST]) -> ExprAST:
    """Simultaneous single-pass substitution of symbol_dictionary polynomial bindings."""
    if node.op == "sym" and isinstance(node.value, str):
        return mapping.get(node.value, node)
    if not node.args:
        return node
    return ExprAST(
        op=node.op,
        value=node.value,
        args=[_substitute_poly_symbols(a, mapping) for a in node.args],
    )

def _compile_ast_structural(
    node: ExprAST,
    var_index: dict[str, tuple[int, str]],
    _budget: list[int] | None = None,
) -> tuple[_LeanPExprTree, int]:
    """
    Structurally lift a polynomial ExprAST over Q into (PExpr over Z, positive denom D)
    with ZERO algebraic expansion so Lean 4 performs all simplification inside its kernel.
    """
    budget = _budget if _budget is not None else [0]
    if node.op == "sym":
        assert isinstance(node.value, str)
        if node.value == "I":
            raise ValueError(
                "Imaginary unit symbol 'I' cannot be compiled into integer Lean 4 PExpr obligations."
            )
        idx, lvar = var_index[node.value]
        return _check_pexpr_budget(_p_var(idx, lvar), budget), 1

    if node.op == "rat":
        assert isinstance(node.value, ExactRational)
        if abs(node.value.p).bit_length() > MAX_INT_BITS or abs(node.value.q).bit_length() > MAX_INT_BITS:
            raise ValueError(f"Rational literal exceeds {MAX_INT_BITS}-bit cap.")
        return _check_pexpr_budget(_p_const(node.value.p), budget, node.value.q), node.value.q

    if node.op == "add":
        if not node.args:
            return _p_const(0), 1
        compiled = [_compile_ast_structural(a, var_index, budget) for a in node.args]
        D = 1
        for _, d_i in compiled:
            D = math.lcm(D, d_i)
            if D.bit_length() > MAX_INT_BITS:
                raise ValueError(f"Cleared integer denominator exceeds {MAX_INT_BITS}-bit cap.")
        terms: list[_LeanPExprTree] = []
        for tree_i, d_i in compiled:
            scale = D // d_i
            terms.append(tree_i if scale == 1 else _check_pexpr_budget(_p_mul(_p_const(scale), tree_i), budget, D))
        acc = terms[0]
        for t in terms[1:]:
            acc = _check_pexpr_budget(_p_add(acc, t), budget, D)
        return acc, D

    if node.op == "mul":
        if not node.args:
            return _p_const(1), 1
        compiled = [_compile_ast_structural(a, var_index, budget) for a in node.args]
        acc, D = compiled[0]
        for tree_i, d_i in compiled[1:]:
            D *= d_i
            acc = _check_pexpr_budget(_p_mul(acc, tree_i), budget, D)
        return acc, D

    if node.op == "pow":
        base, exp = node.args
        assert exp.op == "rat" and isinstance(exp.value, ExactRational) and exp.value.q == 1
        k = exp.value.p
        if k < 0 or k > MAX_PEXPR_EXPONENT:
            raise ValueError(
                f"Exponent {k} outside allowed PExpr range [0, {MAX_PEXPR_EXPONENT}]."
            )
        # Always compile base first (even when k == 0) so Sym('I') or oversized
        # subexpressions inside base^0 are never silently bypassed.
        b_tree, b_den = _compile_ast_structural(base, var_index, budget)
        if k == 0:
            return _check_pexpr_budget(_p_const(1), budget), 1
        if k == 1:
            return b_tree, b_den
        if b_den > 1 and k * b_den.bit_length() > MAX_INT_BITS:
            raise ValueError(f"Power denominator exceeds {MAX_INT_BITS}-bit cap.")
        pow_den = b_den ** k
        return _check_pexpr_budget(_p_pow(b_tree, k), budget, pow_den), pow_den

    raise ValueError(f"Non-polynomial ExprAST op cannot enter PExpr compiler: {node.op!r}")

def emit_lean_expr_identity_obligation(
    theorem_name: str,
    lhs_ast: ExprAST,
    rhs_ast: ExprAST,
) -> str:
    """
    Emit a universally quantified Lean 4 theorem proving lhs_ast == rhs_ast
    over Int (after clearing positive common denominator D) via kernel reflection.
    """
    safe_thm = _sanitize_lean_ident(theorem_name, prefix="thm_")
    if not (_is_poly_expr_ast(lhs_ast) and _is_poly_expr_ast(rhs_ast)):
        raise ValueError(f"Theorem {safe_thm} requires polynomial ExprAST operands.")

    syms: set[str] = set()
    _collect_ast_symbols(lhs_ast, syms)
    _collect_ast_symbols(rhs_ast, syms)
    ordered_syms = sorted(syms)
    if not ordered_syms:
        raise ValueError(
            f"Theorem {safe_thm} has no symbolic variables; refusing closed-numeral tautology."
        )
    var_index = _build_unique_lean_var_index(ordered_syms)

    lhs_tree, d_l = _compile_ast_structural(lhs_ast, var_index)
    rhs_tree, d_r = _compile_ast_structural(rhs_ast, var_index)
    D = math.lcm(d_l, d_r)
    if D.bit_length() > MAX_INT_BITS:
        raise ValueError(f"Cleared common denominator exceeds {MAX_INT_BITS}-bit cap.")
    if D // d_l != 1:
        lhs_tree = _p_mul(_p_const(D // d_l), lhs_tree)
    if D // d_r != 1:
        rhs_tree = _p_mul(_p_const(D // d_r), rhs_tree)
    if (
        len(lhs_tree.pexpr_src) > MAX_PEXPR_SRC_LEN
        or len(rhs_tree.pexpr_src) > MAX_PEXPR_SRC_LEN
        or len(lhs_tree.int_src) > MAX_PEXPR_SRC_LEN
        or len(rhs_tree.int_src) > MAX_PEXPR_SRC_LEN
    ):
        raise ValueError(
            f"PExpr source exceeds {MAX_PEXPR_SRC_LEN}-char budget after denominator clearing."
        )

    lines = [
        f"def {safe_thm}_lhs : PExpr := {lhs_tree.pexpr_src}",
        f"def {safe_thm}_rhs : PExpr := {rhs_tree.pexpr_src}",
    ]

    binders = " ".join(f"({var_index[s][1]} : α)" for s in ordered_syms)
    intros = " ".join(var_index[s][1] for s in ordered_syms)
    arms = " ".join(f"| {var_index[s][0]} => {var_index[s][1]}" for s in ordered_syms)
    env_fn = f"(fun idx => match idx with {arms} | _ => CommRingLaw.zero)"
    lines.extend([
        f"theorem {safe_thm} {{α : Type}} [CommRingLaw α] : ∀ {binders},",
        f"    {safe_thm}_lhs.evalRing {env_fn} = {safe_thm}_rhs.evalRing {env_fn} := by",
        f"  intro {intros}",
        f"  exact peq_of_norm_ring {safe_thm}_lhs {safe_thm}_rhs (by decide) {env_fn}",
    ])

    lines.append(f"#print axioms {safe_thm}")
    return "\n".join(lines)
