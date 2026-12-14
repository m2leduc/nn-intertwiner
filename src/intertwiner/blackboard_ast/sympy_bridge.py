from __future__ import annotations

from typing import Any

import sympy as sp

from .models import AstOp, ExactRational, ExprAST, Op, Rat, Sym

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

_NC_CONTEXT_OPS = frozenset({"ncmul", "commutator", "anticommutator", "trace"})
_RESERVED_SYMPY_CONSTANTS: dict[str, sp.Basic] = {
    "I": sp.I,
    "pi": sp.pi,
    "EulerE": sp.E,
}


def _collect_nc_symbols(node: ExprAST, *, in_nc: bool = False) -> set[str]:
    """Collect symbol names appearing inside any non-commutative operator context."""
    op = node.op
    if op == "sym":
        name = str(node.value)
        if in_nc and name not in _RESERVED_SYMPY_CONSTANTS:
            return {name}
        return set()
    if op == "rat":
        return set()
    if op in _NC_CONTEXT_OPS:
        out: set[str] = set()
        for a in node.args:
            out.update(_collect_nc_symbols(a, in_nc=True))
        return out
    if op in ("pow", "diff"):
        return _collect_nc_symbols(node.args[0], in_nc=in_nc)
    out = set()
    for a in node.args:
        out.update(_collect_nc_symbols(a, in_nc=in_nc))
    return out


def _ast_to_sympy_inner(
    node: ExprAST, *, noncommutative: bool, nc_symbols: frozenset[str]
) -> sp.Basic:
    op = node.op
    if op == "sym":
        name = str(node.value)
        if name in _RESERVED_SYMPY_CONSTANTS:
            return _RESERVED_SYMPY_CONSTANTS[name]
        is_nc = noncommutative or (name in nc_symbols)
        return sp.Symbol(name, commutative=not is_nc)
    if op == "rat":
        assert isinstance(node.value, ExactRational)
        return node.value.to_sympy()
    if op == "add":
        return sp.Add(
            *(_ast_to_sympy_inner(a, noncommutative=noncommutative, nc_symbols=nc_symbols) for a in node.args)
        )
    if op == "mul":
        factors = [
            _ast_to_sympy_inner(a, noncommutative=False, nc_symbols=nc_symbols)
            for a in node.args
        ]
        nc_factors = [f for f in factors if not f.is_commutative]
        if len(nc_factors) >= 2:
            raise ValueError(
                "Commutative 'mul' cannot combine multiple non-commutative operands "
                f"({nc_factors}); use 'ncmul' explicitly."
            )
        return sp.Mul(*factors)
    if op == "ncmul":
        return sp.Mul(*(_ast_to_sympy_inner(a, noncommutative=True, nc_symbols=nc_symbols) for a in node.args))
    if op == "pow":
        return sp.Pow(
            _ast_to_sympy_inner(node.args[0], noncommutative=noncommutative, nc_symbols=nc_symbols),
            _ast_to_sympy_inner(node.args[1], noncommutative=False, nc_symbols=frozenset()),
        )
    if op == "wedge":
        return WedgeFn(
            _ast_to_sympy_inner(node.args[0], noncommutative=noncommutative, nc_symbols=nc_symbols),
            _ast_to_sympy_inner(node.args[1], noncommutative=noncommutative, nc_symbols=nc_symbols),
        )
    if op == "inner":
        return InnerFn(
            _ast_to_sympy_inner(node.args[0], noncommutative=noncommutative, nc_symbols=nc_symbols),
            _ast_to_sympy_inner(node.args[1], noncommutative=noncommutative, nc_symbols=nc_symbols),
        )
    if op == "commutator":
        return CommutatorFn(
            _ast_to_sympy_inner(node.args[0], noncommutative=True, nc_symbols=nc_symbols),
            _ast_to_sympy_inner(node.args[1], noncommutative=True, nc_symbols=nc_symbols),
        )
    if op == "anticommutator":
        return AntiCommutatorFn(
            _ast_to_sympy_inner(node.args[0], noncommutative=True, nc_symbols=nc_symbols),
            _ast_to_sympy_inner(node.args[1], noncommutative=True, nc_symbols=nc_symbols),
        )
    if op == "trace":
        return TraceFn(_ast_to_sympy_inner(node.args[0], noncommutative=True, nc_symbols=nc_symbols))
    if op == "diff":
        return sp.Derivative(
            _ast_to_sympy_inner(node.args[0], noncommutative=noncommutative, nc_symbols=nc_symbols),
            _ast_to_sympy_inner(node.args[1], noncommutative=noncommutative, nc_symbols=nc_symbols),
            evaluate=False,
        )
    if op == "eq":
        return sp.Eq(
            _ast_to_sympy_inner(node.args[0], noncommutative=noncommutative, nc_symbols=nc_symbols),
            _ast_to_sympy_inner(node.args[1], noncommutative=noncommutative, nc_symbols=nc_symbols),
            evaluate=False,
        )
    if op == "le":
        return sp.Le(
            _ast_to_sympy_inner(node.args[0], noncommutative=noncommutative, nc_symbols=nc_symbols),
            _ast_to_sympy_inner(node.args[1], noncommutative=noncommutative, nc_symbols=nc_symbols),
            evaluate=False,
        )
    if op == "lt":
        return sp.Lt(
            _ast_to_sympy_inner(node.args[0], noncommutative=noncommutative, nc_symbols=nc_symbols),
            _ast_to_sympy_inner(node.args[1], noncommutative=noncommutative, nc_symbols=nc_symbols),
            evaluate=False,
        )
    raise ValueError(f"Unsupported AST op: {op}")


def ast_to_sympy(node: ExprAST, *, noncommutative: bool = False) -> sp.Basic:
    nc_symbols = frozenset(_collect_nc_symbols(node, in_nc=noncommutative))
    return _ast_to_sympy_inner(node, noncommutative=noncommutative, nc_symbols=nc_symbols)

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
        return Sym("EulerE")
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
        nc_count = sum(1 for a in expr.args if not a.is_commutative)
        return ExprAST(
            op="ncmul" if nc_count >= 2 else "mul",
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
