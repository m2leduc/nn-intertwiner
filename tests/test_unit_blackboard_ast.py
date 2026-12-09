from __future__ import annotations

import pytest
import sympy as sp

from intertwiner.blackboard_ast import (
    AntiCommutatorFn,
    CommutatorFn,
    InnerFn,
    Op,
    Rat,
    Sym,
    TraceFn,
    WedgeFn,
    ast_to_gap,
    ast_to_sage,
    ast_to_sympy,
    gap_to_ast,
    sage_to_ast,
    sympy_to_ast,
)


def test_sympy_bridge_all_operators_and_constants() -> None:
    x, y, t = sp.symbols("x y t")
    a_nc, b_nc = sp.symbols("A B", commutative=False)

    assert sympy_to_ast(sp.I) == Sym("I")
    assert sympy_to_ast(sp.pi) == Sym("pi")
    assert sympy_to_ast(sp.E) == Sym("E")
    assert sympy_to_ast(sp.Float("0.5")) == Rat(1, 2)
    assert ast_to_sympy(Sym("I")) is sp.I

    # Non-commutative mul, commutator, anticommutator, trace, inner, wedge, diff
    assert sympy_to_ast(a_nc * b_nc).op == "ncmul"
    assert sympy_to_ast(CommutatorFn(a_nc, b_nc)) == Op("commutator", Sym("A"), Sym("B"))
    assert sympy_to_ast(AntiCommutatorFn(a_nc, b_nc)) == Op("anticommutator", Sym("A"), Sym("B"))
    assert sympy_to_ast(TraceFn(a_nc)) == Op("trace", Sym("A"))
    assert sympy_to_ast(InnerFn(x, y)) == Op("inner", Sym("x"), Sym("y"))
    assert sympy_to_ast(WedgeFn(x, y)) == Op("wedge", Sym("x"), Sym("y"))
    assert sympy_to_ast(sp.Derivative(x**2, (t, 2))) == Op(
        "diff", Op("diff", Op("pow", Sym("x"), Rat(2)), Sym("t")), Sym("t")
    )

    # Inequalities & equations (Ge/Gt flip operands into le/lt)
    assert sympy_to_ast(sp.Eq(x, y, evaluate=False)) == Op("eq", Sym("x"), Sym("y"))
    assert sympy_to_ast(sp.Le(x, y, evaluate=False)) == Op("le", Sym("x"), Sym("y"))
    assert sympy_to_ast(sp.Ge(x, y, evaluate=False)) == Op("le", Sym("y"), Sym("x"))
    assert sympy_to_ast(sp.Lt(x, y, evaluate=False)) == Op("lt", Sym("x"), Sym("y"))
    assert sympy_to_ast(sp.Gt(x, y, evaluate=False)) == Op("lt", Sym("y"), Sym("x"))

    # Round-trip back to SymPy for all ops
    for node in [
        Op("ncmul", Sym("A"), Sym("B")),
        Op("commutator", Sym("A"), Sym("B")),
        Op("anticommutator", Sym("A"), Sym("B")),
        Op("trace", Sym("A")),
        Op("inner", Sym("x"), Sym("y")),
        Op("wedge", Sym("x"), Sym("y")),
        Op("diff", Sym("x"), Sym("t")),
        Op("eq", Sym("x"), Sym("y")),
        Op("le", Sym("x"), Sym("y")),
        Op("lt", Sym("x"), Sym("y")),
    ]:
        assert sympy_to_ast(ast_to_sympy(node)) == node


def test_sympy_bridge_rejects_unsupported_nodes() -> None:
    x = sp.Symbol("x")
    with pytest.raises(TypeError, match="Unsupported SymPy node type"):
        sympy_to_ast(sp.sin(x))


def test_cas_bridge_gap_and_sage_roundtrips_and_errors() -> None:
    expr = Op("add", Op("mul", Rat(-1), Sym("x")), Op("pow", Sym("y"), Rat(2)))
    gap_str = ast_to_gap(expr)
    sage_str = ast_to_sage(expr)
    assert "-x" in gap_str
    assert "^" in gap_str
    assert "**" in sage_str
    assert gap_to_ast(gap_str) == expr
    assert sage_to_ast(sage_str) == expr

    # Sage Rational((p, q)), Rational(p, q), QQ(p)
    assert sage_to_ast("Rational((-3, 4))") == Rat(-3, 4)
    assert sage_to_ast("Rational(6, 4)") == Rat(3, 2)
    assert sage_to_ast("QQ(5)") == Rat(5, 1)

    # Duck-typed Sage object with _sympy_()
    class _FakeSageObj:
        def _sympy_(self) -> sp.Basic:
            return sp.Symbol("z") + sp.Rational(1, 3)

    assert sage_to_ast(_FakeSageObj()).op == "add"

    # Comparisons, unary +/-, division, and floats
    assert gap_to_ast("x >= y") == Op("le", Sym("y"), Sym("x"))
    assert gap_to_ast("x > y") == Op("lt", Sym("y"), Sym("x"))
    assert gap_to_ast("x <= y") == Op("le", Sym("x"), Sym("y"))
    assert gap_to_ast("x < y") == Op("lt", Sym("x"), Sym("y"))
    assert gap_to_ast("x = y") == Op("eq", Sym("x"), Sym("y"))
    assert gap_to_ast("+3 / 6") == Rat(1, 2)
    assert gap_to_ast("x / 2") == Op("mul", Sym("x"), Rat(1, 2))
    assert gap_to_ast("x / y") == Op("mul", Sym("x"), Op("pow", Sym("y"), Rat(-1)))
    assert gap_to_ast("0.25") == Rat(1, 4)
    assert gap_to_ast("TraceMat(NCMul(A, B))") == Op("trace", Op("ncmul", Sym("A"), Sym("B")))

    # Error paths
    for bad, msg in [
        ("1 / 0", "Division by zero"),
        ("Rational(1, 0)", "Division by zero"),
        ("Rational(x, 2)", "requires integer/rational"),
        ("UnknownFn(x)", "Unsupported CAS function"),
        ("x +", "Unexpected end of input"),
        ("x @ y", "Unexpected token"),
        ("x y", "Trailing unparsed tokens"),
    ]:
        with pytest.raises(ValueError, match=msg):
            gap_to_ast(bad)
