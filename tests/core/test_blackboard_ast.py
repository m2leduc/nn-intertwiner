from __future__ import annotations

from fractions import Fraction

import pytest
import sympy as sp
from pydantic import ValidationError

from intertwiner.blackboard_ast import (
    AntiCommutatorFn,
    CommutatorFn,
    ExactRational,
    ExprAST,
    InnerFn,
    Op,
    Rat,
    Sym,
    TraceFn,
    WedgeFn,
    _scale_ast,
    ast_to_gap,
    ast_to_sage,
    ast_to_sympy,
    canonicalize_ast,
    gap_to_ast,
    hash_expr_ast,
    rat_ast_bounded,
    sage_to_ast,
    sympy_to_ast,
)


def test_sympy_bridge_all_operators_and_constants() -> None:
    x, y, t = sp.symbols("x y t")
    a_nc, b_nc = sp.symbols("A B", commutative=False)

    assert sympy_to_ast(sp.I) == Sym("I")
    assert sympy_to_ast(sp.pi) == Sym("pi")
    assert sympy_to_ast(sp.E) == Sym("EulerE")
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
    assert gap_str == "-x + y^2"
    assert sage_str == "-x + y**2"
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


def test_ast_scale_ncmul_wedge_and_monic_constants() -> None:
    scaled = _scale_ast(Fraction(3, 2), Op("mul", Sym("a"), Sym("b")))
    assert canonicalize_ast(scaled, make_monic=False) == Op("mul", Rat(3, 2), Sym("a"), Sym("b"))

    ab = canonicalize_ast(Op("ncmul", Sym("A"), Sym("B")))
    ba = canonicalize_ast(Op("ncmul", Sym("B"), Sym("A")))
    assert ab != ba
    assert ab == Op("ncmul", Sym("A"), Sym("B"))
    assert ba == Op("ncmul", Sym("B"), Sym("A"))

    assert canonicalize_ast(Op("wedge", Sym("F"), Sym("F"))) == Op("wedge", Sym("F"), Sym("F"))

    canon_const, h_41_10 = hash_expr_ast(Rat(41, 10), make_monic=True)
    _, h_1 = hash_expr_ast(Rat(1, 1), make_monic=True)
    assert canon_const == Rat(41, 10)
    assert h_41_10 != h_1


def test_ast_canonicalization_idempotence_and_bounded_rationals() -> None:
    assert hash_expr_ast(Sym("I"))[0] == Sym("I")
    assert len(hash_expr_ast(Op("mul", Sym("I"), Sym("x")))[1]) == 64
    assert ast_to_sympy(Op("pow", sympy_to_ast(sp.I), Rat(2))) == -1
    assert (
        hash_expr_ast(gap_to_ast("x/2 + y^2/2"))[1]
        == hash_expr_ast(gap_to_ast("(1/2)*x + (1/2)*y^2"))[1]
    )

    e_le = Op("le", Op("mul", Rat(2), Op("trace", Sym("A"))), Op("mul", Rat(-2), Op("trace", Sym("B"))))
    c_le = canonicalize_ast(e_le, make_monic=True)
    assert canonicalize_ast(c_le, make_monic=True) == c_le

    e_mul = Op("mul", Rat(2), Op("add", Op("mul", Rat(3), Op("trace", Sym("A"))), Op("mul", Rat(3), Sym("x"))))
    c_mul = canonicalize_ast(e_mul, make_monic=True)
    assert canonicalize_ast(c_mul, make_monic=True) == c_mul

    assert (
        hash_expr_ast(Op("mul", Op("trace", Sym("F")), Op("trace", Sym("F"))))[1]
        == hash_expr_ast(Op("pow", Op("trace", Sym("F")), Rat(2)))[1]
    )

    for val in (1.2e-11, 6.12e-10, 4.9e-7, 5.1e-7, 9.9e-7, 2.5e-5):
        node = rat_ast_bounded(val)
        assert isinstance(node.value, ExactRational)
        assert node.value.p != 0
        approx = node.value.p / node.value.q
        assert approx == pytest.approx(val, rel=1e-3), (val, approx)

    # Non-finite floats must always raise (fail closed): never silently quantized to Rat(0).
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="Non-finite"):
            rat_ast_bounded(bad)

    # Out-of-bound magnitudes must raise too: no silent clamping to +/-1e12.
    with pytest.raises(ValueError, match="exceeds bound"):
        rat_ast_bounded(1e15)
    with pytest.raises(ValueError, match="exceeds bound"):
        rat_ast_bounded(-2e12)
    assert rat_ast_bounded(1e12).value.p == 10**12  # exactly at the bound is fine

    with pytest.raises(ValidationError, match="value"):
        ExprAST(op="add", value="bogus", args=[Sym("x")])


def test_sympy_bridge_consistent_nc_symbols_and_pi_e_roundtrip() -> None:
    # A symbol appearing inside ncmul must be non-commutative everywhere in the same expression
    # so mixed add/mul/ncmul expressions cancel cleanly without creating two unequal symbols.
    mixed = Op("add", Op("ncmul", Sym("A"), Rat(1)), Op("mul", Rat(-1), Sym("A")))
    assert sp.expand(ast_to_sympy(mixed)) == 0

    mixed_b = Op("add", Op("ncmul", Sym("A"), Sym("B")), Op("mul", Sym("c"), Sym("A")))
    sym_b = ast_to_sympy(mixed_b)
    a_syms = [s for s in sym_b.free_symbols if s.name == "A"]
    assert len(a_syms) == 1 and not a_syms[0].is_commutative
    c_syms = [s for s in sym_b.free_symbols if s.name == "c"]
    assert len(c_syms) == 1 and c_syms[0].is_commutative

    # pi and E round-trip losslessly between SymPy and ExprAST, while Sym("E") remains a free variable
    expr_const = 2 * sp.pi + sp.E
    assert ast_to_sympy(sympy_to_ast(expr_const)) == expr_const
    e_var = ast_to_sympy(Sym("E"))
    assert e_var == sp.Symbol("E")
    assert sp.diff(e_var**2, sp.Symbol("E")) == 2 * sp.Symbol("E")

    # canonicalize_ast & hash_expr_ast handle Sym("pi") and Sym("EulerE") without crashing
    assert canonicalize_ast(Sym("pi")) == Sym("pi")
    _, h_pi_e = hash_expr_ast(sympy_to_ast(2 * sp.pi + sp.E))
    assert len(h_pi_e) == 64
    canon_x_e = canonicalize_ast(Op("add", Sym("x"), Sym("EulerE")))
    assert sp.simplify(ast_to_sympy(canon_x_e) - (sp.Symbol("x") + sp.E)) == 0
    # 0 raised to negative fractional power raises division by zero
    with pytest.raises(ValueError, match="Division by zero"):
        canonicalize_ast(Op("pow", Rat(0), Rat(-1, 2)))


def test_sympy_bridge_nc_diff_and_no_silent_mul_to_ncmul_coercion() -> None:
    # Non-commutative diff matches symbol commutativity across operand and variable
    nc_diff = Op("diff", Op("ncmul", Sym("A"), Sym("x")), Sym("x"))
    sym_diff = ast_to_sympy(nc_diff)
    assert isinstance(sym_diff, sp.Derivative)
    assert sym_diff.doit() == sp.Symbol("A", commutative=False)

    # Scalar * non-commutative symbol stays `mul`, not silently coerced to `ncmul`
    a_nc = sp.Symbol("A", commutative=False)
    c_comm = sp.Symbol("c", commutative=True)
    assert sympy_to_ast(2 * a_nc).op == "mul"
    assert sympy_to_ast(c_comm * a_nc).op == "mul"

    # Commutative `mul` combining >=2 non-commutative symbols raises instead of silently coercing
    bad_mixed = Op("add", Op("ncmul", Sym("A"), Sym("B")), Op("mul", Sym("A"), Sym("B")))
    with pytest.raises(ValueError, match="multiple non-commutative operands"):
        ast_to_sympy(bad_mixed)


def test_cp2_option_a_monic_preserves_operator_scalars_and_signs() -> None:
    # CR-2 Option A: non-polynomial operators preserve exact rational scalars & antisymmetry
    c_tr5, h_tr5 = hash_expr_ast(Op("mul", Rat(5), Op("trace", Sym("F"))), make_monic=True)
    c_tr1, h_tr1 = hash_expr_ast(Op("trace", Sym("F")), make_monic=True)
    assert c_tr5 == Op("mul", Rat(5), Op("trace", Sym("F")))
    assert h_tr5 != h_tr1

    c_tr_rat5, h_tr_rat5 = hash_expr_ast(Op("trace", Rat(5)), make_monic=True)
    _, h_tr_rat1 = hash_expr_ast(Op("trace", Rat(1)), make_monic=True)
    assert c_tr_rat5 == Op("mul", Rat(5), Op("trace", Rat(1)))
    assert h_tr_rat5 != h_tr_rat1

    c_nc7, h_nc7 = hash_expr_ast(Op("ncmul", Rat(7), Sym("A"), Sym("B")), make_monic=True)
    _, h_nc1 = hash_expr_ast(Op("ncmul", Sym("A"), Sym("B")), make_monic=True)
    assert c_nc7 == Op("mul", Rat(7), Op("ncmul", Sym("A"), Sym("B")))
    assert h_nc7 != h_nc1

    c_diff3, h_diff3 = hash_expr_ast(Op("diff", Op("mul", Rat(3), Sym("x")), Sym("t")), make_monic=True)
    _, h_diff1 = hash_expr_ast(Op("diff", Sym("x"), Sym("t")), make_monic=True)
    assert c_diff3 == Op("mul", Rat(3), Op("diff", Sym("x"), Sym("t")))
    assert h_diff3 != h_diff1

    c_w2, h_w2 = hash_expr_ast(Op("wedge", Op("mul", Rat(2), Sym("F")), Sym("G")), make_monic=True)
    _, h_w1 = hash_expr_ast(Op("wedge", Sym("F"), Sym("G")), make_monic=True)
    assert c_w2 == Op("mul", Rat(2), Op("wedge", Sym("F"), Sym("G")))
    assert h_w2 != h_w1

    # Non-polynomial add preserves relative and overall scale
    sum_36 = Op("add", Op("mul", Rat(3), Op("trace", Sym("A"))), Op("mul", Rat(6), Op("trace", Sym("B"))))
    sum_12 = Op("add", Op("trace", Sym("A")), Op("mul", Rat(2), Op("trace", Sym("B"))))
    assert canonicalize_ast(sum_36, make_monic=True) == sum_36
    assert hash_expr_ast(sum_36, make_monic=True)[1] != hash_expr_ast(sum_12, make_monic=True)[1]

    # Antisymmetric commutator preserves minus sign under make_monic=True
    c_ba, h_ba = hash_expr_ast(Op("commutator", Sym("T2"), Sym("T1")), make_monic=True)
    c_ab, h_ab = hash_expr_ast(Op("commutator", Sym("T1"), Sym("T2")), make_monic=True)
    assert c_ba == Op("mul", Rat(-1), Op("commutator", Sym("T1"), Sym("T2")))
    assert c_ab == Op("commutator", Sym("T1"), Sym("T2"))
    assert h_ba != h_ab

    # Preservation: pure constants, commutative polynomials, eq/le/lt zero-residuals
    assert canonicalize_ast(Rat(5), make_monic=True) == Rat(5)
    assert canonicalize_ast(Op("eq", Op("mul", Rat(5), Sym("x")), Op("mul", Rat(10), Sym("x"))), make_monic=True) == Op(
        "eq", Sym("x"), Rat(0)
    )
    assert canonicalize_ast(
        Op("le", Op("mul", Rat(-2), Sym("x")), Op("mul", Rat(4), Sym("y"))), make_monic=True
    ) == Op("le", Op("add", Op("mul", Rat(-1), Sym("x")), Op("mul", Rat(-2), Sym("y"))), Rat(0))
    assert canonicalize_ast(Op("eq", Op("mul", Rat(5), Op("trace", Sym("F"))), Rat(0)), make_monic=True) == Op(
        "eq", Op("trace", Sym("F")), Rat(0)
    )
    assert canonicalize_ast(Op("eq", sum_36, Rat(0)), make_monic=True) == Op("eq", sum_12, Rat(0))
    assert canonicalize_ast(Op("eq", Rat(5), Rat(0)), make_monic=True) == Op("eq", Rat(5), Rat(0))

    # MN-A4: schema-valid unary mul(Rat(5)) does not raise ValidationError in _pull_scalar
    from intertwiner.blackboard_ast.canonical import _pull_scalar

    assert _pull_scalar(ExprAST(op="mul", args=[Rat(5)])) == (Fraction(5, 1), Rat(1))


def test_cp2_mul_rejects_multiple_nc_operands_at_canonical_and_hash_layer() -> None:
    # MJ-6: swapped NC products under commutative `mul` must fail closed before hashing
    swapped_1 = Op("mul", Op("ncmul", Sym("A"), Sym("B")), Op("ncmul", Sym("C"), Sym("D")))
    swapped_2 = Op("mul", Op("ncmul", Sym("C"), Sym("D")), Op("ncmul", Sym("A"), Sym("B")))
    with pytest.raises(ValueError, match="multiple non-commutative operands"):
        hash_expr_ast(swapped_1)
    with pytest.raises(ValueError, match="multiple non-commutative operands"):
        canonicalize_ast(swapped_2, make_monic=False)

    # Single-arg ncmul unwrapped during child canonicalization still stays NC
    with pytest.raises(ValueError, match="multiple non-commutative operands"):
        canonicalize_ast(Op("mul", Op("ncmul", Sym("A")), Op("ncmul", Sym("B"))))

    # Valid scalar * single NC factor still works
    valid_nc = Op("mul", Sym("c"), Op("ncmul", Sym("A"), Sym("B")))
    assert canonicalize_ast(valid_nc, make_monic=True) == valid_nc

