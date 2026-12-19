"""Small polynomial grammar shared by the natural-unit and flow checks."""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping

import sympy as sp

from intertwiner.blackboard_ast import ExprAST, Op, Rat, Sym, ast_to_sympy


def validate_names(names: Mapping[str, object]) -> None:
    if not 1 <= len(names) <= 8 or any(not re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,31}", n) for n in names):
        raise ValueError("expected 1 to 8 simple identifiers")


def _parse(source: str, dimensions: dict[str, int], *, units: bool = False) -> tuple[ExprAST, int]:
    if len(source) > 256 or not re.fullmatch(r"[A-Za-z0-9_ +*/()-]+", source):
        raise ValueError("invalid characters or length")
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError("invalid expression") from exc
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("too many nodes")

    def visit(node: ast.expr) -> tuple[ExprAST, int]:
        if isinstance(node, ast.Name) and node.id in dimensions:
            return Sym(node.id), dimensions[node.id]
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value <= 10**6:
            return Rat(node.value), 0
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            term, d = visit(node.operand)
            return Op("mul", Rat(-1), term), d
        if not isinstance(node, ast.BinOp):
            raise ValueError("unknown name or unsupported expression")
        a, x = visit(node.left)
        if isinstance(node.op, ast.Pow):
            b = node.right
            if not isinstance(b, ast.Constant) or type(b.value) is not int or not 1 <= b.value <= 6:
                raise ValueError("power must be an integer from 1 to 6")
            return Op("pow", a, Rat(b.value)), x * b.value
        c, y = visit(node.right)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if units and x != y:
                raise ValueError(f"inhomogeneous sum of Mass^{x} and Mass^{y}")
            return Op("add", a, c if isinstance(node.op, ast.Add) else Op("mul", Rat(-1), c)), max(x, y)
        if isinstance(node.op, ast.Mult):
            return Op("mul", a, c), x + y
        if isinstance(node.op, ast.Div) and units:
            return Op("mul", a, Op("pow", c, Rat(-1))), x - y
        raise ValueError("unsupported operator")

    if sum(isinstance(n, ast.Pow) for n in ast.walk(tree)) > 2:
        raise ValueError("too many powers")
    return visit(tree.body)


def check_dimensions(expression: str, dimensions: dict[str, int]) -> dict[str, int]:
    """Check each sum before cancellation and return the integer natural mass dimension."""
    validate_names(dimensions)
    if any(type(d) is not int or abs(d) > 100 for d in dimensions.values()):
        raise ValueError("invalid mass dimension")
    return {"mass_power": _parse(expression, dimensions, units=True)[1]}


def check_conservation(quantity: str, flow: dict[str, str]) -> dict[str, str | bool]:
    """Compute the exact Lie derivative for an autonomous polynomial flow."""
    validate_names(flow)
    dimensions = dict.fromkeys(flow, 1)

    def polynomial(source: str) -> sp.Expr:
        node, degree = _parse(source, dimensions)
        if degree > 6:
            raise ValueError("degree exceeds six")
        return ast_to_sympy(node)

    symbols = tuple(map(sp.Symbol, flow))
    q = polynomial(quantity)
    q = sp.expand(q)
    if not q.free_symbols:
        raise ValueError("quantity must be nonconstant")
    derivative = sp.expand(
        sum(sp.diff(q, x) * polynomial(f) for x, f in zip(symbols, flow.values(), strict=True))
    )
    return {"derivative": str(derivative), "conserved": derivative == 0}
