from __future__ import annotations

import hashlib
import json
from fractions import Fraction

import sympy as sp

from .models import (
    ANTISYMMETRIC_OPS,
    COMMUTATIVE_OPS,
    MULTILINEAR_OPS,
    POLYNOMIAL_OPS,
    ExactRational,
    ExprAST,
    Op,
    Rat,
    Sym,
)
from .sympy_bridge import _RESERVED_SYMPY_CONSTANTS, _collect_nc_symbols, ast_to_sympy

# =============================================================================
# 2. Monic Graded-Lex Canonicalizer & SHA-256 Content Hashing
# =============================================================================

def _canonical_json_bytes(node: ExprAST) -> bytes:
    payload = node.model_dump(mode="json")
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")

def _sort_key(node: ExprAST) -> str:
    return _canonical_json_bytes(node).decode("ascii")

def _is_commutative_polynomial(node: ExprAST) -> bool:
    if node.op not in POLYNOMIAL_OPS:
        return False
    if node.op == "sym":
        return node.value not in {"I", "pi", "EulerE"}
    if node.op == "rat":
        return True
    if node.op == "pow":
        base, exp = node.args
        if exp.op != "rat" or not isinstance(exp.value, ExactRational):
            return False
        if exp.value.q != 1:
            return False
        if exp.value.p < 0:
            return (
                base.op == "rat"
                and isinstance(base.value, ExactRational)
                and not base.value.is_zero()
            )
        return _is_commutative_polynomial(base)
    return all(_is_commutative_polynomial(a) for a in node.args)

def _pull_scalar(node: ExprAST) -> tuple[Fraction, ExprAST]:
    """Extract leading rational factor from a node: node == coeff * core."""
    if node.op == "rat" and isinstance(node.value, ExactRational):
        return node.value.to_fraction(), Rat(1)
    if node.op == "mul" and node.args:
        first = node.args[0]
        if first.op == "rat" and isinstance(first.value, ExactRational):
            rest = node.args[1:]
            if not rest:
                return first.value.to_fraction(), Rat(1)
            core = rest[0] if len(rest) == 1 else ExprAST(op="mul", args=rest)
            return first.value.to_fraction(), core
    return Fraction(1, 1), node


def _is_nc_factor(node: ExprAST, nc_symbols: frozenset[str]) -> bool:
    """Return True iff node is non-commutative in the AST context (matching sympy_bridge)."""
    op = node.op
    if op == "rat":
        return False
    if op == "sym":
        return isinstance(node.value, str) and node.value in nc_symbols
    if op == "ncmul":
        return any(
            not (a.op == "rat" or (a.op == "sym" and a.value in _RESERVED_SYMPY_CONSTANTS))
            for a in node.args
        )
    if op in {"pow", "diff"}:
        return _is_nc_factor(node.args[0], nc_symbols)
    if op in {"add", "mul"}:
        return any(_is_nc_factor(a, nc_symbols) for a in node.args)
    return False


def _normalize_residual_monic(
    norm_residual: ExprAST,
    *,
    positive_only: bool,
    nc_symbols: frozenset[str],
) -> ExprAST:
    """Scale a non-constant relational zero-residual (eq/le/lt) by its leading scalar."""
    if norm_residual.op == "rat":
        return norm_residual
    if norm_residual.op == "add" and norm_residual.args:
        c, _ = _pull_scalar(norm_residual.args[0])
        denom = abs(c) if positive_only else c
        if denom != 0 and denom != 1:
            inv_c = Fraction(1, 1) / denom
            return _canonicalize_ast_inner(
                ExprAST(
                    op="add",
                    args=[_scale_ast(inv_c, term) for term in norm_residual.args],
                ),
                make_monic=False,
                nc_symbols=nc_symbols,
            )
        return norm_residual
    c, _ = _pull_scalar(norm_residual)
    denom = abs(c) if positive_only else c
    if denom != 0 and denom != 1:
        return _scale_ast(Fraction(1, 1) / denom, norm_residual)
    return norm_residual

def _scale_ast(coeff: Fraction, node: ExprAST) -> ExprAST:
    if coeff == 0 or (node.op == "rat" and isinstance(node.value, ExactRational) and node.value.is_zero()):
        return Rat(0)
    if coeff == 1:
        return node
    if node.op == "rat" and isinstance(node.value, ExactRational):
        return ExprAST(op="rat", value=ExactRational.from_fraction(coeff * node.value.to_fraction()))
    if node.op == "mul":
        c0, core = _pull_scalar(node)
        if core is not node:
            return _scale_ast(coeff * c0, core)
        return ExprAST(
            op="mul",
            args=[ExprAST(op="rat", value=ExactRational.from_fraction(coeff)), *node.args],
        )
    return ExprAST(op="mul", args=[ExprAST(op="rat", value=ExactRational.from_fraction(coeff)), node])

def _canonicalize_polynomial(node: ExprAST, *, make_monic: bool) -> ExprAST:
    """Reduce a commutative Q-polynomial to exact graded-lex (grlex) normal form."""
    sp_expr = sp.expand(ast_to_sympy(node))
    free_syms = sorted(sp_expr.free_symbols, key=lambda s: s.name)

    if not free_syms:
        val = sp.Rational(sp_expr)
        if val == 0:
            return Rat(0)
        return Rat(int(val.p), int(val.q))

    poly = sp.Poly(sp_expr, *free_syms, domain=sp.QQ)
    term_dict = poly.as_dict()
    if not term_dict:
        return Rat(0)

    # Graded lexicographic order: total degree DESC, then exponent tuple DESC.
    # For (x, y): x^2 > x*y > y^2 > x > y > 1.
    sorted_terms = sorted(
        term_dict.items(),
        key=lambda item: (sum(item[0]), item[0]),
        reverse=True,
    )

    lead_coeff = sorted_terms[0][1]
    scale = (sp.QQ(1) / lead_coeff) if make_monic else sp.QQ(1)

    term_asts: list[ExprAST] = []
    for exp_tuple, raw_coeff in sorted_terms:
        coeff = raw_coeff * scale
        rat_coeff = ExactRational(p=int(coeff.numerator), q=int(coeff.denominator))

        factors: list[ExprAST] = []
        for sym, exp in zip(free_syms, exp_tuple, strict=True):
            if exp == 1:
                factors.append(Sym(sym.name))
            elif exp > 1:
                factors.append(Op("pow", Sym(sym.name), Rat(exp)))

        if not factors:
            term_asts.append(ExprAST(op="rat", value=rat_coeff))
        else:
            if not rat_coeff.is_one():
                factors.insert(0, ExprAST(op="rat", value=rat_coeff))
            term_asts.append(factors[0] if len(factors) == 1 else ExprAST(op="mul", args=factors))

    return term_asts[0] if len(term_asts) == 1 else ExprAST(op="add", args=term_asts)

def canonicalize_ast(node: ExprAST, *, make_monic: bool = True) -> ExprAST:
    """
    Canonicalize an ExprAST:
      - Commutative polynomials over Q -> exact graded-lex normal form (monic if make_monic=True).
      - Equations eq(lhs, rhs) -> eq(canonical(lhs - rhs), 0) (monic residual if make_monic=True).
      - Inequalities le/lt(lhs, rhs) -> zero-residual form (positive-scaled if make_monic=True).
      - Non-commutative / operator ASTs -> flattened, scalar-pulled, antisymmetry-reduced,
        and lexicographically sorted while ALWAYS preserving exact rational scalars and signs.
    """
    nc_symbols = frozenset(_collect_nc_symbols(node))
    return _canonicalize_ast_inner(node, make_monic=make_monic, nc_symbols=nc_symbols)


def _canonicalize_ast_inner(
    node: ExprAST,
    *,
    make_monic: bool,
    nc_symbols: frozenset[str],
) -> ExprAST:
    # Fast path for exact commutative polynomials
    if _is_commutative_polynomial(node):
        return _canonicalize_polynomial(node, make_monic=make_monic)

    # Normalize equations to canonical zero-residual form: eq(lhs - rhs, 0)
    if node.op == "eq":
        diff_expr = Op("add", node.args[0], Op("mul", Rat(-1), node.args[1]))
        if _is_commutative_polynomial(diff_expr):
            norm_residual = _canonicalize_polynomial(diff_expr, make_monic=make_monic)
        else:
            norm_residual = _canonicalize_ast_inner(diff_expr, make_monic=False, nc_symbols=nc_symbols)
            if make_monic:
                norm_residual = _normalize_residual_monic(
                    norm_residual, positive_only=False, nc_symbols=nc_symbols
                )
        return Op("eq", norm_residual, Rat(0))

    if node.op in {"le", "lt"}:
        # Preserve inequality direction: only divide by positive leading scalar
        diff_expr = Op("add", node.args[0], Op("mul", Rat(-1), node.args[1]))
        norm_residual = _canonicalize_ast_inner(diff_expr, make_monic=False, nc_symbols=nc_symbols)
        if make_monic:
            norm_residual = _normalize_residual_monic(
                norm_residual, positive_only=True, nc_symbols=nc_symbols
            )
        return Op(node.op, norm_residual, Rat(0))

    # Recursively canonicalize children WITHOUT top-level monic rescaling
    args = [_canonicalize_ast_inner(a, make_monic=False, nc_symbols=nc_symbols) for a in node.args]

    if node.op in {"sym", "rat"}:
        return node

    if node.op == "pow":
        base, exp = args
        if exp.op == "rat" and isinstance(exp.value, ExactRational):
            if exp.value.is_zero():
                return Rat(1)
            if exp.value.is_one():
                return base
            if base.op == "rat" and isinstance(base.value, ExactRational):
                if base.value.is_zero() and exp.value.p < 0:
                    raise ValueError("Division by zero in AST power: 0 raised to negative exponent.")
                if exp.value.q == 1:
                    f = base.value.to_fraction() ** exp.value.p
                    return ExprAST(op="rat", value=ExactRational.from_fraction(f))
        return Op("pow", base, exp)

    if node.op == "mul":
        flat: list[ExprAST] = []
        coeff = Fraction(1, 1)
        for a in args:
            items = a.args if a.op == "mul" else [a]
            for item in items:
                if item.op == "rat" and isinstance(item.value, ExactRational):
                    coeff *= item.value.to_fraction()
                else:
                    flat.append(item)
        nc_factors = [item for item in flat if _is_nc_factor(item, nc_symbols)]
        if len(nc_factors) >= 2:
            raise ValueError(
                "Commutative 'mul' cannot combine multiple non-commutative operands; "
                "use 'ncmul' explicitly."
            )
        if coeff == 0:
            return Rat(0)
        if not flat:
            return ExprAST(op="rat", value=ExactRational.from_fraction(coeff))
        # Fold repeated positive-exponent factors (e.g. Trace(F) * Trace(F) -> pow(Trace(F), 2))
        pow_bucket: dict[str, tuple[ExprAST, int]] = {}
        other_factors: list[ExprAST] = []
        for item in flat:
            if (
                item.op == "pow"
                and item.args[1].op == "rat"
                and isinstance(item.args[1].value, ExactRational)
                and item.args[1].value.q == 1
                and item.args[1].value.p > 0
            ):
                base = item.args[0]
                exp_i = item.args[1].value.p
            elif item.op != "pow":
                base = item
                exp_i = 1
            else:
                other_factors.append(item)
                continue
            bkey = _sort_key(base)
            if bkey in pow_bucket:
                prev_base, prev_exp = pow_bucket[bkey]
                pow_bucket[bkey] = (prev_base, prev_exp + exp_i)
            else:
                pow_bucket[bkey] = (base, exp_i)

        folded: list[ExprAST] = list(other_factors)
        for base, total_exp in pow_bucket.values():
            folded.append(base if total_exp == 1 else Op("pow", base, Rat(total_exp)))
        folded.sort(key=_sort_key)
        # Option A: never drop nonzero rational scalars on non-polynomial products
        core = folded[0] if len(folded) == 1 else ExprAST(op="mul", args=folded)
        return _scale_ast(coeff, core)

    if node.op == "ncmul":
        # Non-commutative associative product: pull rational scalars out, preserve factor order & scale
        nc_flat: list[ExprAST] = []
        coeff = Fraction(1, 1)
        for a in args:
            items = a.args if a.op == "ncmul" else [a]
            for item in items:
                c_item, core_item = _pull_scalar(item)
                coeff *= c_item
                if core_item.op == "rat" and isinstance(core_item.value, ExactRational):
                    coeff *= core_item.value.to_fraction()
                elif core_item.op == "ncmul":
                    nc_flat.extend(core_item.args)
                else:
                    nc_flat.append(core_item)
        if coeff == 0:
            return Rat(0)
        if not nc_flat:
            return ExprAST(op="rat", value=ExactRational.from_fraction(coeff))
        core = nc_flat[0] if len(nc_flat) == 1 else ExprAST(op="ncmul", args=nc_flat)
        return _scale_ast(coeff, core)

    if node.op == "add":
        # Flatten and combine like symbolic terms by exact canonical key (preserving exact scalars)
        bucket: dict[str, tuple[Fraction, ExprAST]] = {}
        const_sum = Fraction(0, 1)
        for a in args:
            items = a.args if a.op == "add" else [a]
            for item in items:
                if item.op == "rat" and isinstance(item.value, ExactRational):
                    const_sum += item.value.to_fraction()
                else:
                    c, core = _pull_scalar(item)
                    key = _sort_key(core)
                    if key in bucket:
                        prev_c, prev_core = bucket[key]
                        bucket[key] = (prev_c + c, prev_core)
                    else:
                        bucket[key] = (c, core)

        terms: list[tuple[str, Fraction, ExprAST]] = [
            (k, c, core) for k, (c, core) in bucket.items() if c != 0
        ]
        terms.sort(key=lambda t: t[0])

        if const_sum != 0:
            terms.append(("~const", const_sum, Rat(1)))
        if not terms:
            return Rat(0)

        out_terms = [
            ExprAST(op="rat", value=ExactRational.from_fraction(c))
            if k == "~const"
            else _scale_ast(c, core)
            for k, c, core in terms
        ]
        return out_terms[0] if len(out_terms) == 1 else ExprAST(op="add", args=out_terms)

    if node.op in MULTILINEAR_OPS:
        # Pull rational scalars out of linear/bilinear physics operators (preserving exact scalars & sign)
        total_coeff = Fraction(1, 1)
        stripped: list[ExprAST] = []
        for a in args:
            c, core = _pull_scalar(a)
            total_coeff *= c
            stripped.append(core)
        if total_coeff == 0:
            return Rat(0)

        if node.op in ANTISYMMETRIC_OPS:
            k0, k1 = _sort_key(stripped[0]), _sort_key(stripped[1])
            if k0 == k1:
                return Rat(0)  # [A, A] = 0
            if k0 > k1:
                stripped = [stripped[1], stripped[0]]
                total_coeff = -total_coeff
        elif node.op in COMMUTATIVE_OPS:
            stripped.sort(key=_sort_key)

        return _scale_ast(total_coeff, ExprAST(op=node.op, args=stripped))

    if node.op == "diff":
        expr, var = args
        c, core = _pull_scalar(expr)
        if c == 0 or core.op == "rat":
            return Rat(0)
        return _scale_ast(c, Op("diff", core, var))

    return ExprAST(op=node.op, value=node.value, args=args)

def hash_expr_ast(node: ExprAST, *, make_monic: bool = True) -> tuple[ExprAST, str]:
    """Return (canonical_ast, sha256_hex) with versioned domain separation."""
    canonical = canonicalize_ast(node, make_monic=make_monic)
    digest = hashlib.sha256(b"exprast:v1:" + _canonical_json_bytes(canonical)).hexdigest()
    return canonical, digest
