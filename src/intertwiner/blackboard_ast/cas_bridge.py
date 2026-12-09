from __future__ import annotations

import re
from fractions import Fraction
from typing import Any, Literal

from .canonical import _pull_scalar, _scale_ast
from .models import AstOp, ExactRational, ExprAST, Op, Rat, Sym
from .sympy_bridge import sympy_to_ast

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
