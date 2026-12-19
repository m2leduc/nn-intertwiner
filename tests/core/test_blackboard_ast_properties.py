from fractions import Fraction

from hypothesis import given, settings
from hypothesis import strategies as st

from intertwiner.blackboard_ast import Op, Rat, Sym, canonicalize_ast


@settings(derandomize=True, max_examples=40)
@given(st.permutations(("A", "B", "C", "D")))
def test_product_preserves_order(names: list[str]) -> None:
    product = Op("ncmul", *map(Sym, names))
    assert canonicalize_ast(product) == product


@settings(derandomize=True, max_examples=40)
@given(st.fractions(-100, 100, max_denominator=1000).filter(bool))
def test_monic_preserves_constant(value: Fraction) -> None:
    constant = Rat(value.numerator, value.denominator)
    assert canonicalize_ast(constant, make_monic=True) == constant
