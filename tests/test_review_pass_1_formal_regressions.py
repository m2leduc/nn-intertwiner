from __future__ import annotations

import pytest
import sympy as sp


@pytest.mark.lean4
def test_live_lean4_rejects_vacuous_zero_denom_and_passes_harmonic_oscillator() -> None:
    from intertwiner.blackboard_ast import Op, Rat, Sym, sympy_to_ast
    from intertwiner.lean4_sindy_conservation import (
        Lean4ConservationPlugin,
        compile_sindy_conservation_bundle,
    )

    plugin = Lean4ConservationPlugin()

    # 1. Valid harmonic oscillator conservation: dx/dt = p, dp/dt = -x, H = x^2 + p^2
    x, p = sp.symbols("x p")
    valid_bundle = compile_sindy_conservation_bundle(
        vector_field_asts={"x": sympy_to_ast(p), "p": sympy_to_ast(-x)},
        conserved_invariants=[sympy_to_ast(x**2 + p**2)],
        phase_symbol_order=["x", "p"],
    )
    valid_rep = plugin.run_lean_bundle(valid_bundle)
    assert valid_rep.ok, f"Expected valid harmonic oscillator proof to pass: {valid_rep.stderr}"

    # 2. Vacuous zero-denominator (x - x)^-1 must be rejected (either at compile time or by Lean 4)
    vacuous_inv = Op("pow", Op("add", Sym("x"), Op("mul", Rat(-1), Sym("x"))), Rat(-1))
    try:
        bad_bundle = compile_sindy_conservation_bundle(
            vector_field_asts={"x": sympy_to_ast(p), "p": sympy_to_ast(-x)},
            conserved_invariants=[vacuous_inv],
            phase_symbol_order=["x", "p"],
        )
    except ValueError:
        return
    bad_rep = plugin.run_lean_bundle(bad_bundle)
    assert not bad_rep.ok, "Lean 4 must reject vacuous (x - x)^-1 denominator conservation proof"
