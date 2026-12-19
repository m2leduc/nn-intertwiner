"""Bounded arithmetic predicates represented by prefix JSON arrays."""

from __future__ import annotations

import operator
from typing import Any

from .algebra import validate_names


def check_smt(variables: dict[str, str], predicate: list[Any]) -> dict[str, Any]:
    """Test universal Int/Real predicates. Modulo requires a positive integer literal."""
    try:
        import z3
    except ImportError:
        raise ValueError("z3-solver is required for check_smt; install the [review] extra") from None

    validate_names(variables)
    if any(sort not in ("Int", "Real") for sort in variables.values()):
        raise ValueError("invalid sort")
    ctx = z3.Context()
    symbols = {n: (z3.Int if sort == "Int" else z3.Real)(n, ctx) for n, sort in variables.items()}
    arithmetic = {"+": operator.add, "-": operator.sub, "*": operator.mul, "%": operator.mod}
    comparisons = {"=": operator.eq, "<": operator.lt, ">": operator.gt, "<=": operator.le, ">=": operator.ge}
    budget = 64

    def build(node: Any, depth: int) -> Any:
        nonlocal budget
        budget -= 1
        if budget < 0 or depth > 10:
            raise ValueError("predicate too large")
        if type(node) is int and abs(node) <= 10**6:
            return z3.IntVal(node, ctx)
        if isinstance(node, str) and node in symbols:
            return symbols[node]
        if not isinstance(node, list) or len(node) != 3 or not isinstance(node[0], str):
            raise ValueError("invalid predicate node")
        op, left, right = node
        a, b = build(left, depth + 1), build(right, depth + 1)
        if op in ("and", "or", "implies") and z3.is_bool(a) and z3.is_bool(b):
            return {"and": z3.And, "or": z3.Or, "implies": z3.Implies}[op](a, b)
        if not z3.is_arith(a) or not z3.is_arith(b):
            raise ValueError("expected arithmetic operands")
        if op == "%" and (not z3.is_int(a) or type(right) is not int or right <= 0):
            raise ValueError("modulo requires integer and positive literal modulus")
        if op in comparisons:
            return comparisons[op](a, b)
        if op in arithmetic:
            return arithmetic[op](a, b)
        raise ValueError("unsupported operator")

    formula = build(predicate, 0)
    if not z3.is_bool(formula):
        raise ValueError("expected Boolean predicate")
    solver = z3.Solver(ctx=ctx)
    solver.set(timeout=2000)
    solver.add(z3.Not(formula))
    status = solver.check()
    if status == z3.unsat:
        return {"result": "valid"}
    if status == z3.unknown:
        return {"result": "unknown", "reason": solver.reason_unknown()}
    model = solver.model()
    return {
        "result": "counterexample",
        "values": {n: str(model.eval(x, model_completion=True)) for n, x in symbols.items()},
    }
