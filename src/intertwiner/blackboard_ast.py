from __future__ import annotations

import hashlib
import json
import math
import re
from fractions import Fraction
from typing import Any, Literal

import sympy as sp
from pydantic import BaseModel, Field, model_validator

# =============================================================================
# 1. Canonical Schema Primitives
# =============================================================================

AstOp = Literal[
    "sym", "rat", "add", "mul", "ncmul", "pow",
    "wedge", "inner", "commutator", "anticommutator",
    "trace", "diff", "eq", "le", "lt",
]

COMMUTATIVE_OPS = frozenset({"add", "mul", "inner", "anticommutator", "eq"})
ANTISYMMETRIC_OPS = frozenset({"commutator"})
MULTILINEAR_OPS = frozenset({"wedge", "inner", "commutator", "anticommutator", "trace"})
POLYNOMIAL_OPS = frozenset({"sym", "rat", "add", "mul", "pow"})

class ExactRational(BaseModel):
    p: int
    q: int = 1

    @model_validator(mode="after")
    def _normalize(self) -> ExactRational:
        if self.q == 0:
            raise ValueError("Denominator cannot be zero.")
        if self.p == 0:
            self.q = 1
            return self
        if self.q < 0:
            self.p = -self.p
            self.q = -self.q
        g = math.gcd(abs(self.p), self.q)
        self.p //= g
        self.q //= g
        return self

    @classmethod
    def from_fraction(cls, f: Fraction) -> ExactRational:
        return cls(p=f.numerator, q=f.denominator)

    @classmethod
    def from_float(
        cls,
        val: float,
        *,
        tol: float = 1e-9,
        max_denominator: int = 10**6,
        zero_tol: float = 1e-15,
    ) -> ExactRational:
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float cannot enter blackboard: {val}")
        if val == 0.0 or abs(val) <= zero_tol:
            return cls(p=0, q=1)
        frac = Fraction(val).limit_denominator(max_denominator)
        if frac == 0 or abs(float(frac) - val) > tol * abs(val):
            # Preserve legitimate small nonzero physics quantities (e.g. 1e-10)
            # instead of silently snapping them to 0 when |val| < 1/max_denominator.
            if abs(val) < 1.0 / max_denominator:
                scale_exp = math.ceil(-math.log10(abs(val)))
                scaled_den = min(10 ** (scale_exp + 6), 10**18)
                frac = Fraction(val).limit_denominator(scaled_den)
            if frac == 0 or abs(float(frac) - val) > tol * abs(val):
                raise ValueError(
                    f"Float {val!r} failed exact rational snapping within tol={tol}."
                )
        return cls(p=frac.numerator, q=frac.denominator)

    def to_fraction(self) -> Fraction:
        return Fraction(self.p, self.q)

    def to_sympy(self) -> sp.Rational:
        return sp.Rational(self.p, self.q)

    def is_zero(self) -> bool:
        return self.p == 0

    def is_one(self) -> bool:
        return self.p == 1 and self.q == 1

class ExprAST(BaseModel):
    """Canonical S-expression AST for cross-module symbolic invariants."""
    op: AstOp
    value: str | ExactRational | None = None
    args: list[ExprAST] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_arity(self) -> ExprAST:
        if self.op == "sym":
            if not isinstance(self.value, str) or not self.value:
                raise ValueError("op='sym' requires a non-empty string symbol name.")
            if self.args:
                raise ValueError("op='sym' must not have child args.")
        elif self.op == "rat":
            if not isinstance(self.value, ExactRational):
                raise ValueError("op='rat' requires an ExactRational value.")
            if self.args:
                raise ValueError("op='rat' must not have child args.")
        elif self.op in {"add", "mul", "ncmul"}:
            if len(self.args) < 1:
                raise ValueError(f"op={self.op!r} requires at least 1 arg.")
        elif self.op in {
            "pow", "wedge", "inner", "commutator", "anticommutator", "diff", "eq", "le", "lt"
        }:
            if len(self.args) != 2:
                raise ValueError(f"op={self.op!r} requires exactly 2 args.")
            if self.op == "diff" and self.args[1].op != "sym":
                raise ValueError("op='diff' requires its second arg (variable) to have op='sym'.")
        elif self.op == "trace":
            if len(self.args) != 1:
                raise ValueError("op='trace' requires exactly 1 arg.")
        if self.op not in {"sym", "rat"} and self.value is not None:
            raise ValueError(f"op={self.op!r} must not carry a literal value (got {self.value!r}).")
        return self

# Convenience constructors
def Sym(name: str) -> ExprAST:
    return ExprAST(op="sym", value=name)

def Rat(p: int, q: int = 1) -> ExprAST:
    return ExprAST(op="rat", value=ExactRational(p=p, q=q))

def Op(op: AstOp, *args: ExprAST) -> ExprAST:
    return ExprAST(op=op, args=list(args))

def rat_ast_bounded(
    val: float,
    max_denom: int = 10**6,
    bound: float = 1e12,
    allow_nonfinite: bool = False,
    zero_tol: float = 1e-15,
) -> ExprAST:
    """
    Convert a float to a bounded ExactRational ExprAST with explicit non-finite policy.
    Automatically scales denominator precision for small nonzero floats (< 1/max_denom)
    so physical scales like eta_B ~ 6e-10 are not silently snapped to 0.
    """
    fval = float(val)
    if not math.isfinite(fval):
        if allow_nonfinite:
            return Rat(0)
        raise ValueError(f"Non-finite float cannot be quantized to ExprAST: {val!r}")
    if bound > 0.0:
        fval = max(-bound, min(bound, fval))
    if abs(fval) <= zero_tol:
        return Rat(0)
    frac = Fraction(fval).limit_denominator(max_denom)
    if frac == 0 or (abs(fval) < 1.0 and abs(float(frac) - fval) > 1e-3 * abs(fval)):
        scale_exp = max(0, math.ceil(-math.log10(abs(fval))))
        scaled_den = min(max(max_denom, 10 ** (scale_exp + 4)), 10**18)
        frac = Fraction(fval).limit_denominator(scaled_den)
    return ExprAST(op="rat", value=ExactRational.from_fraction(frac))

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
        return node.value != "I"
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
            core = rest[0] if len(rest) == 1 else ExprAST(op="mul", args=rest)
            return first.value.to_fraction(), core
    return Fraction(1, 1), node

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
      - Commutative polynomials over Q -> exact monic graded-lex normal form.
      - Equations eq(lhs, rhs) -> eq(monic_canonical(lhs - rhs), 0).
      - Non-commutative / operator ASTs -> flattened, scalar-pulled,
        antisymmetry-reduced, and lexicographically sorted.
    """
    # Fast path for exact commutative polynomials
    if _is_commutative_polynomial(node):
        return _canonicalize_polynomial(node, make_monic=make_monic)

    # Normalize equations to canonical zero-residual form: eq(lhs - rhs, 0)
    if node.op == "eq":
        diff_expr = Op("add", node.args[0], Op("mul", Rat(-1), node.args[1]))
        norm_residual = canonicalize_ast(diff_expr, make_monic=make_monic)
        return Op("eq", norm_residual, Rat(0))

    if node.op in {"le", "lt"}:
        # Preserve inequality direction: only divide by positive leading scalar
        diff_expr = Op("add", node.args[0], Op("mul", Rat(-1), node.args[1]))
        norm_residual = canonicalize_ast(diff_expr, make_monic=False)
        if make_monic and norm_residual.op != "rat":
            if norm_residual.op == "add" and norm_residual.args:
                c, _ = _pull_scalar(norm_residual.args[0])
                if c != 0 and abs(c) != 1:
                    inv_c = Fraction(1, 1) / abs(c)
                    norm_residual = canonicalize_ast(
                        ExprAST(
                            op="add",
                            args=[_scale_ast(inv_c, term) for term in norm_residual.args],
                        ),
                        make_monic=False,
                    )
            else:
                c, _ = _pull_scalar(norm_residual)
                if c != 0 and abs(c) != 1:
                    norm_residual = _scale_ast(Fraction(1, 1) / abs(c), norm_residual)
        return Op(node.op, norm_residual, Rat(0))

    # Recursively canonicalize children WITHOUT top-level monic rescaling
    args = [canonicalize_ast(a, make_monic=False) for a in node.args]

    if node.op in {"sym", "rat"}:
        return node

    if node.op == "pow":
        base, exp = args
        if exp.op == "rat" and isinstance(exp.value, ExactRational):
            if exp.value.is_zero():
                return Rat(1)
            if exp.value.is_one():
                return base
            if base.op == "rat" and isinstance(base.value, ExactRational) and exp.value.q == 1:
                if base.value.is_zero() and exp.value.p < 0:
                    raise ValueError("Division by zero in AST power: 0 raised to negative exponent.")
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
        if len(folded) == 1:
            if make_monic:
                return canonicalize_ast(folded[0], make_monic=True)
            return _scale_ast(coeff, folded[0])
        if make_monic:
            coeff = Fraction(1, 1)
        return _scale_ast(coeff, ExprAST(op="mul", args=folded))

    if node.op == "ncmul":
        # Non-commutative associative product: pull rational scalars out, preserve factor order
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
        if make_monic:
            coeff = Fraction(1, 1)
        core = nc_flat[0] if len(nc_flat) == 1 else ExprAST(op="ncmul", args=nc_flat)
        return _scale_ast(coeff, core)

    if node.op == "add":
        # Flatten and combine like symbolic terms by exact canonical key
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

        scale = Fraction(1, 1)
        if make_monic and not (len(terms) == 1 and terms[0][0] == "~const"):
            scale = Fraction(1, 1) / terms[0][1]

        out_terms = [
            ExprAST(op="rat", value=ExactRational.from_fraction(c * scale))
            if k == "~const"
            else _scale_ast(c * scale, core)
            for k, c, core in terms
        ]
        return out_terms[0] if len(out_terms) == 1 else ExprAST(op="add", args=out_terms)

    if node.op in MULTILINEAR_OPS:
        # Pull rational scalars out of linear/bilinear physics operators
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

        if make_monic:
            total_coeff = Fraction(1, 1)
        return _scale_ast(total_coeff, ExprAST(op=node.op, args=stripped))

    if node.op == "diff":
        expr, var = args
        c, core = _pull_scalar(expr)
        if c == 0 or core.op == "rat":
            return Rat(0)
        if make_monic:
            c = Fraction(1, 1)
        return _scale_ast(c, Op("diff", core, var))

    return ExprAST(op=node.op, value=node.value, args=args)

def hash_expr_ast(node: ExprAST, *, make_monic: bool = True) -> tuple[ExprAST, str]:
    """Return (canonical_ast, sha256_hex) with versioned domain separation."""
    canonical = canonicalize_ast(node, make_monic=make_monic)
    digest = hashlib.sha256(b"exprast:v1:" + _canonical_json_bytes(canonical)).hexdigest()
    return canonical, digest

# =============================================================================
# 3. Bidirectional SymPy Adapter
# =============================================================================

WedgeFn = sp.Function("Wedge")
InnerFn = sp.Function("Inner")
CommutatorFn = sp.Function("LieBracket")
AntiCommutatorFn = sp.Function("AntiCommutator")
TraceFn = sp.Function("Trace")

_SYMPY_FN_TO_OP: dict[Any, AstOp] = {
    WedgeFn: "wedge",
    InnerFn: "inner",
    CommutatorFn: "commutator",
    AntiCommutatorFn: "anticommutator",
    TraceFn: "trace",
}

def ast_to_sympy(node: ExprAST, *, noncommutative: bool = False) -> sp.Basic:
    op = node.op
    if op == "sym":
        if node.value == "I":
            return sp.I
        return sp.Symbol(str(node.value), commutative=not noncommutative)
    if op == "rat":
        assert isinstance(node.value, ExactRational)
        return node.value.to_sympy()
    if op == "add":
        return sp.Add(*(ast_to_sympy(a, noncommutative=noncommutative) for a in node.args))
    if op == "mul":
        return sp.Mul(*(ast_to_sympy(a, noncommutative=noncommutative) for a in node.args))
    if op == "ncmul":
        return sp.Mul(*(ast_to_sympy(a, noncommutative=True) for a in node.args))
    if op == "pow":
        return sp.Pow(
            ast_to_sympy(node.args[0], noncommutative=noncommutative),
            ast_to_sympy(node.args[1], noncommutative=False),
        )
    if op == "wedge":
        return WedgeFn(
            ast_to_sympy(node.args[0], noncommutative=noncommutative),
            ast_to_sympy(node.args[1], noncommutative=noncommutative),
        )
    if op == "inner":
        return InnerFn(
            ast_to_sympy(node.args[0], noncommutative=noncommutative),
            ast_to_sympy(node.args[1], noncommutative=noncommutative),
        )
    if op == "commutator":
        return CommutatorFn(
            ast_to_sympy(node.args[0], noncommutative=True),
            ast_to_sympy(node.args[1], noncommutative=True),
        )
    if op == "anticommutator":
        return AntiCommutatorFn(
            ast_to_sympy(node.args[0], noncommutative=True),
            ast_to_sympy(node.args[1], noncommutative=True),
        )
    if op == "trace":
        return TraceFn(ast_to_sympy(node.args[0], noncommutative=True))
    if op == "diff":
        return sp.Derivative(
            ast_to_sympy(node.args[0], noncommutative=noncommutative),
            ast_to_sympy(node.args[1], noncommutative=False),
            evaluate=False,
        )
    if op == "eq":
        return sp.Eq(
            ast_to_sympy(node.args[0], noncommutative=noncommutative),
            ast_to_sympy(node.args[1], noncommutative=noncommutative),
            evaluate=False,
        )
    if op == "le":
        return sp.Le(
            ast_to_sympy(node.args[0], noncommutative=noncommutative),
            ast_to_sympy(node.args[1], noncommutative=noncommutative),
            evaluate=False,
        )
    if op == "lt":
        return sp.Lt(
            ast_to_sympy(node.args[0], noncommutative=noncommutative),
            ast_to_sympy(node.args[1], noncommutative=noncommutative),
            evaluate=False,
        )
    raise ValueError(f"Unsupported AST op: {op}")

def sympy_to_ast(
    expr: sp.Basic, *, float_tol: float = 1e-9, max_denominator: int = 10**6
) -> ExprAST:
    if isinstance(expr, sp.Symbol):
        return Sym(expr.name)
    if expr is sp.I:
        return Sym("I")
    if expr is sp.pi:
        return Sym("pi")
    if expr is sp.E:
        return Sym("E")
    if isinstance(expr, sp.Integer):
        return Rat(int(expr), 1)
    if isinstance(expr, sp.Rational):
        return Rat(int(expr.p), int(expr.q))
    if isinstance(expr, sp.Float):
        return ExprAST(
            op="rat",
            value=ExactRational.from_float(
                float(expr), tol=float_tol, max_denominator=max_denominator
            ),
        )
    if isinstance(expr, sp.Add):
        return ExprAST(
            op="add",
            args=[sympy_to_ast(a, float_tol=float_tol, max_denominator=max_denominator) for a in expr.args],
        )
    if isinstance(expr, sp.Mul):
        is_nc = any(not a.is_commutative for a in expr.args)
        return ExprAST(
            op="ncmul" if is_nc else "mul",
            args=[sympy_to_ast(a, float_tol=float_tol, max_denominator=max_denominator) for a in expr.args],
        )
    if isinstance(expr, sp.Pow):
        return Op(
            "pow",
            sympy_to_ast(expr.args[0], float_tol=float_tol, max_denominator=max_denominator),
            sympy_to_ast(expr.args[1], float_tol=float_tol, max_denominator=max_denominator),
        )
    if isinstance(expr, sp.Derivative):
        result = sympy_to_ast(expr.expr, float_tol=float_tol, max_denominator=max_denominator)
        for var, count in expr.variable_count:
            var_ast = sympy_to_ast(var, float_tol=float_tol, max_denominator=max_denominator)
            for _ in range(int(count)):
                result = Op("diff", result, var_ast)
        return result
    if isinstance(expr, sp.Eq):
        return Op(
            "eq",
            sympy_to_ast(expr.lhs, float_tol=float_tol, max_denominator=max_denominator),
            sympy_to_ast(expr.rhs, float_tol=float_tol, max_denominator=max_denominator),
        )
    if isinstance(expr, sp.Le):
        return Op(
            "le",
            sympy_to_ast(expr.lhs, float_tol=float_tol, max_denominator=max_denominator),
            sympy_to_ast(expr.rhs, float_tol=float_tol, max_denominator=max_denominator),
        )
    if isinstance(expr, sp.Ge):
        return Op(
            "le",
            sympy_to_ast(expr.rhs, float_tol=float_tol, max_denominator=max_denominator),
            sympy_to_ast(expr.lhs, float_tol=float_tol, max_denominator=max_denominator),
        )
    if isinstance(expr, sp.Lt):
        return Op(
            "lt",
            sympy_to_ast(expr.lhs, float_tol=float_tol, max_denominator=max_denominator),
            sympy_to_ast(expr.rhs, float_tol=float_tol, max_denominator=max_denominator),
        )
    if isinstance(expr, sp.Gt):
        return Op(
            "lt",
            sympy_to_ast(expr.rhs, float_tol=float_tol, max_denominator=max_denominator),
            sympy_to_ast(expr.lhs, float_tol=float_tol, max_denominator=max_denominator),
        )
    if expr.func in _SYMPY_FN_TO_OP:
        return ExprAST(
            op=_SYMPY_FN_TO_OP[expr.func],
            args=[sympy_to_ast(a, float_tol=float_tol, max_denominator=max_denominator) for a in expr.args],
        )
    raise TypeError(f"Unsupported SymPy node type: {type(expr).__name__} ({expr})")

# =============================================================================
# 4. Bidirectional GAP & SageMath Adapters (Emitter + Recursive-Descent Parser)
# =============================================================================

_PREC = {"eq": 1, "le": 1, "lt": 1, "add": 2, "mul": 3, "ncmul": 3, "pow": 4, "atom": 5}

_FUNC_ALIASES: dict[str, AstOp] = {
    "wedge": "wedge",
    "inner": "inner",
    "liebracket": "commutator",
    "commutator": "commutator",
    "anticommutator": "anticommutator",
    "trace": "trace",
    "tracemat": "trace",
    "diff": "diff",
    "ncmul": "ncmul",
}

def _emit_cas(node: ExprAST, dialect: Literal["gap", "sage"], parent_prec: int = 0) -> str:
    op = node.op
    pow_sym = "^" if dialect == "gap" else "**"
    eq_sym = "=" if dialect == "gap" else "=="

    if op == "sym":
        return str(node.value)
    if op == "rat":
        assert isinstance(node.value, ExactRational)
        if node.value.q == 1:
            s = str(node.value.p)
            return f"({s})" if node.value.p < 0 and parent_prec > _PREC["add"] else s
        if dialect == "gap":
            s = f"{node.value.p}/{node.value.q}"
            return f"({s})" if parent_prec >= _PREC["mul"] else s
        return f"Rational(({node.value.p}, {node.value.q}))"

    if op == "add":
        parts = []
        for idx, arg in enumerate(node.args):
            c, core = _pull_scalar(arg)
            if idx > 0 and c < 0:
                pos_arg = _scale_ast(-c, core) if not (arg.op == "rat") else ExprAST(
                    op="rat", value=ExactRational.from_fraction(-c)
                )
                parts.append(f" - {_emit_cas(pos_arg, dialect, _PREC['add'] + 1)}")
            else:
                prefix = " + " if idx > 0 else ""
                parts.append(prefix + _emit_cas(arg, dialect, _PREC["add"]))
        s = "".join(parts)
        return f"({s})" if parent_prec > _PREC["add"] else s

    if op == "mul":
        # Render -1 * x cleanly as -x
        if (
            len(node.args) >= 2
            and node.args[0].op == "rat"
            and isinstance(node.args[0].value, ExactRational)
            and node.args[0].value.p == -1
            and node.args[0].value.q == 1
        ):
            rest = node.args[1:]
            inner = rest[0] if len(rest) == 1 else ExprAST(op="mul", args=rest)
            s = f"-{_emit_cas(inner, dialect, _PREC['mul'])}"
            return f"({s})" if parent_prec > _PREC["add"] else s
        s = "*".join(_emit_cas(a, dialect, _PREC["mul"]) for a in node.args)
        return f"({s})" if parent_prec > _PREC["mul"] else s

    if op == "pow":
        lhs = _emit_cas(node.args[0], dialect, _PREC["pow"] + 1)
        rhs_prec = _PREC["pow"] + 1 if dialect == "gap" else _PREC["pow"]
        rhs = _emit_cas(node.args[1], dialect, rhs_prec)
        s = f"{lhs}{pow_sym}{rhs}"
        return f"({s})" if parent_prec > _PREC["pow"] else s

    if op in {"eq", "le", "lt"}:
        sym = eq_sym if op == "eq" else ("<=" if op == "le" else "<")
        s = f"{_emit_cas(node.args[0], dialect, _PREC['eq'] + 1)} {sym} {_emit_cas(node.args[1], dialect, _PREC['eq'] + 1)}"
        return f"({s})" if parent_prec > _PREC["eq"] else s

    fn_names = {
        "ncmul": "NCMul",
        "wedge": "Wedge",
        "inner": "Inner",
        "commutator": "LieBracket",
        "anticommutator": "AntiCommutator",
        "trace": "Trace",
        "diff": "Diff" if dialect == "gap" else "diff",
    }
    rendered_args = ", ".join(_emit_cas(a, dialect, 0) for a in node.args)
    return f"{fn_names[op]}({rendered_args})"

def ast_to_gap(node: ExprAST) -> str:
    return _emit_cas(node, dialect="gap")

def ast_to_sage(node: ExprAST) -> str:
    return _emit_cas(node, dialect="sage")

# --- Zero-dependency recursive-descent parser for GAP & SageMath strings ---

_TOKEN_RE = re.compile(
    r"""
    \s*(?:
        (?P<FLOAT>\d+\.\d+(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)
      | (?P<INT>\d+)
      | (?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)
      | (?P<OP>\*\*|==|<=|>=|[+\-*/^=<>(),])
    )
    """,
    re.VERBOSE,
)

class _CASParser:
    def __init__(self, text: str, *, float_tol: float = 1e-9) -> None:
        self.tokens: list[tuple[str, str]] = []
        self.float_tol = float_tol
        pos = 0
        while pos < len(text):
            m = _TOKEN_RE.match(text, pos)
            if not m:
                if text[pos:].strip() == "":
                    break
                raise ValueError(f"Unexpected token at position {pos}: {text[pos:pos+16]!r}")
            kind = m.lastgroup
            assert kind is not None
            self.tokens.append((kind, m.group(kind)))
            pos = m.end()
        self.pos = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self, expected: str | None = None) -> tuple[str, str]:
        tok = self.peek()
        if tok is None:
            raise ValueError("Unexpected end of expression.")
        if expected is not None and tok[1] != expected:
            raise ValueError(f"Expected {expected!r}, got {tok[1]!r}.")
        self.pos += 1
        return tok

    def parse(self) -> ExprAST:
        node = self._parse_comparison()
        if self.peek() is not None:
            raise ValueError(f"Trailing unparsed tokens: {self.tokens[self.pos:]}")
        return node

    def _parse_comparison(self) -> ExprAST:
        left = self._parse_additive()
        tok = self.peek()
        if tok and tok[1] in {"=", "==", "<=", ">=", "<", ">"}:
            op_str = self.consume()[1]
            right = self._parse_additive()
            if op_str in {"=", "=="}:
                return Op("eq", left, right)
            if op_str == "<=":
                return Op("le", left, right)
            if op_str == ">=":
                return Op("le", right, left)
            if op_str == "<":
                return Op("lt", left, right)
            return Op("lt", right, left)
        return left

    def _parse_additive(self) -> ExprAST:
        terms = [self._parse_multiplicative()]
        while (tok := self.peek()) and tok[1] in {"+", "-"}:
            sign = self.consume()[1]
            rhs = self._parse_multiplicative()
            terms.append(rhs if sign == "+" else Op("mul", Rat(-1), rhs))
        return terms[0] if len(terms) == 1 else ExprAST(op="add", args=terms)

    def _parse_multiplicative(self) -> ExprAST:
        left = self._parse_unary()
        while (tok := self.peek()) and tok[1] in {"*", "/"}:
            op_str = self.consume()[1]
            right = self._parse_unary()
            if op_str == "*":
                left = Op("mul", left, right)
            else:
                if right.op == "rat" and isinstance(right.value, ExactRational):
                    if right.value.is_zero():
                        raise ValueError("Division by zero in CAS expression.")
                    if left.op == "rat" and isinstance(left.value, ExactRational):
                        left = ExprAST(
                            op="rat",
                            value=ExactRational.from_fraction(
                                left.value.to_fraction() / right.value.to_fraction()
                            ),
                        )
                    else:
                        inv_right = ExprAST(
                            op="rat",
                            value=ExactRational.from_fraction(Fraction(1, 1) / right.value.to_fraction()),
                        )
                        left = Op("mul", left, inv_right)
                else:
                    left = Op("mul", left, Op("pow", right, Rat(-1)))
        return left

    def _parse_unary(self) -> ExprAST:
        tok = self.peek()
        if tok and tok[1] == "+":
            self.consume()
            return self._parse_unary()
        if tok and tok[1] == "-":
            self.consume()
            inner = self._parse_unary()
            if inner.op == "rat" and isinstance(inner.value, ExactRational):
                return Rat(-inner.value.p, inner.value.q)
            return Op("mul", Rat(-1), inner)
        return self._parse_power()

    def _parse_power(self) -> ExprAST:
        base = self._parse_primary()
        tok = self.peek()
        if tok and tok[1] in {"^", "**"}:
            self.consume()
            exp = self._parse_unary()  # Right-associative & allows x^-2
            return Op("pow", base, exp)
        return base

    def _parse_primary(self) -> ExprAST:
        tok = self.peek()
        if tok is None:
            raise ValueError("Unexpected end of input while parsing primary.")
        kind, val = tok

        if kind == "INT":
            self.consume()
            return Rat(int(val), 1)
        if kind == "FLOAT":
            self.consume()
            return ExprAST(
                op="rat", value=ExactRational.from_float(float(val), tol=self.float_tol)
            )
        if val == "(":
            self.consume("(")
            inner = self._parse_comparison()
            self.consume(")")
            return inner
        if kind == "IDENT":
            name = self.consume()[1]
            # Function call
            next_tok = self.peek()
            if next_tok is not None and next_tok[1] == "(":
                self.consume("(")
                # Special case: Sage Rational((p, q)), Rational(p, q), or QQ(p)
                if name == "Rational":
                    inner_tok = self.peek()
                    if inner_tok is not None and inner_tok[1] == "(":
                        self.consume("(")
                        num = self._parse_unary()
                        self.consume(",")
                        den = self._parse_unary()
                        self.consume(")")
                        self.consume(")")
                    else:
                        num = self._parse_unary()
                        self.consume(",")
                        den = self._parse_unary()
                        self.consume(")")
                    if (
                        num.op == "rat" and den.op == "rat"
                        and isinstance(num.value, ExactRational)
                        and isinstance(den.value, ExactRational)
                    ):
                        if den.value.is_zero():
                            raise ValueError("Division by zero in Rational(p, q).")
                        return ExprAST(
                            op="rat",
                            value=ExactRational.from_fraction(
                                num.value.to_fraction() / den.value.to_fraction()
                            ),
                        )
                    raise ValueError("Rational(p, q) requires integer/rational arguments.")
                if name == "QQ":
                    inner = self._parse_additive()
                    self.consume(")")
                    return inner

                call_args: list[ExprAST] = []
                arg_tok = self.peek()
                if arg_tok is not None and arg_tok[1] != ")":
                    call_args.append(self._parse_comparison())
                    while (sep_tok := self.peek()) is not None and sep_tok[1] == ",":
                        self.consume(",")
                        call_args.append(self._parse_comparison())
                self.consume(")")

                lower = name.lower()
                if lower not in _FUNC_ALIASES:
                    raise ValueError(f"Unsupported CAS function in ExprAST: {name!r}")
                return ExprAST(op=_FUNC_ALIASES[lower], args=call_args)
            return Sym(name)

        raise ValueError(f"Unexpected token: {tok}")

def gap_to_ast(gap_expr: str, *, float_tol: float = 1e-9) -> ExprAST:
    """Parse a GAP expression string into an ExprAST."""
    return _CASParser(gap_expr, float_tol=float_tol).parse()

def sage_to_ast(sage_obj: Any, *, float_tol: float = 1e-9) -> ExprAST:
    """
    Convert either a live SageMath symbolic/polynomial object (via ._sympy_())
    or a SageMath expression string into an ExprAST.
    """
    if not isinstance(sage_obj, str) and hasattr(sage_obj, "_sympy_"):
        return sympy_to_ast(sage_obj._sympy_(), float_tol=float_tol)
    return _CASParser(str(sage_obj), float_tol=float_tol).parse()

# =============================================================================
# 5. Self-Test: Cross-Model Deduplication & Bidirectional Round-Trips
# =============================================================================

if __name__ == "__main__":
    # 1. Clifford/GATr vs. Jet-Space SINDy (different ordering + float scaling)
    x, y = sp.symbols("x y")
    clifford_ast = sympy_to_ast(2 * y**2 + 2 * x**2 + 4 * x * y)
    sindy_ast = sympy_to_ast(0.3333333333 * x**2 + 0.6666666667 * x * y + 0.3333333333 * y**2)

    c1, h1 = hash_expr_ast(clifford_ast, make_monic=True)
    c2, h2 = hash_expr_ast(sindy_ast, make_monic=True)
    assert h1 == h2, "Clifford and SINDy invariants failed to deduplicate!"
    print(f"[PASS] Cross-model monic grlex match: {ast_to_gap(c1)}  | sha256={h1[:16]}...")

    # 2. Antisymmetry & multilinearity: [2*T2, T1] == -[T1, T2] -> monic [T1, T2]
    nc_raw = Op("commutator", Op("mul", Rat(2), Sym("T2")), Sym("T1"))
    nc_ref = Op("commutator", Sym("T1"), Sym("T2"))
    nc_canon, h_nc1 = hash_expr_ast(nc_raw, make_monic=True)
    _, h_nc2 = hash_expr_ast(nc_ref, make_monic=True)
    assert h_nc1 == h_nc2
    assert canonicalize_ast(Op("commutator", Sym("T1"), Sym("T1"))) == Rat(0)
    assert canonicalize_ast(Op("wedge", Sym("F"), Sym("F"))) == Op("wedge", Sym("F"), Sym("F"))
    print(f"[PASS] Lie bracket antisymmetry + collapse: {ast_to_gap(nc_canon)} | sha256={h_nc1[:16]}...")

    # 3. SymPy, GAP, and SageMath bidirectional round-trip hash preservation
    eq_ast = gap_to_ast("3*x^2 - 6*y = 3*x*y - 9")
    canon_eq, h_eq = hash_expr_ast(eq_ast, make_monic=True)

    sp_rt = sympy_to_ast(ast_to_sympy(canon_eq))
    gap_str = ast_to_gap(canon_eq)
    sage_str = ast_to_sage(canon_eq)
    gap_rt = gap_to_ast(gap_str)
    sage_rt = sage_to_ast(sage_str)

    assert hash_expr_ast(sp_rt)[1] == h_eq
    assert hash_expr_ast(gap_rt)[1] == h_eq
    assert hash_expr_ast(sage_rt)[1] == h_eq
    print(f"[PASS] GAP round-trip : {gap_str}")
    print(f"[PASS] Sage round-trip: {sage_str}")

