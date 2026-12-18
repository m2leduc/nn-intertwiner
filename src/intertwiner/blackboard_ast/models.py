from __future__ import annotations

import math
from fractions import Fraction
from typing import Literal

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
    zero_tol: float = 1e-15,
) -> ExprAST:
    """
    Convert a float to a bounded ExactRational ExprAST. Non-finite inputs always raise
    (fail closed: NaN/Inf must never be silently quantized, e.g. to Rat(0)).
    Automatically scales denominator precision for small nonzero floats (< 1/max_denom)
    so physical scales like eta_B ~ 6e-10 are not silently snapped to 0.
    """
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite float cannot be quantized to ExprAST: {val!r}")
    if bound > 0.0 and abs(fval) > bound:
        raise ValueError(
            f"Float magnitude {abs(fval)!r} exceeds bound {bound!r}; refusing to silently clamp."
        )
    if abs(fval) <= zero_tol:
        return Rat(0)
    frac = Fraction(fval).limit_denominator(max_denom)
    if frac == 0 or (abs(fval) < 1.0 and abs(float(frac) - fval) > 1e-3 * abs(fval)):
        scale_exp = max(0, math.ceil(-math.log10(abs(fval))))
        scaled_den = min(max(max_denom, 10 ** (scale_exp + 4)), 10**18)
        frac = Fraction(fval).limit_denominator(scaled_den)
    return ExprAST(op="rat", value=ExactRational.from_fraction(frac))
