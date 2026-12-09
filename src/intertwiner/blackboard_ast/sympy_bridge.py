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
