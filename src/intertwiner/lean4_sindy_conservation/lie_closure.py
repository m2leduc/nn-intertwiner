from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

from intertwiner.blackboard_ast import ExactRational
from intertwiner.gap_lie_verifier import normalize_structure_constants
from intertwiner.lean4_verifier_plugin import (
    _LeanPExprTree,
    _p_add,
    _p_const,
    _sanitize_lean_ident,
)

from .ast_compiler import _p_mul_clean
from .prelude import MAX_INT_BITS, MAX_PEXPR_SRC_LEN


def emit_lie_closure_blocks(
    *,
    structure_constants: dict[str, ExactRational],
    compiled_gens: Sequence[tuple[str, str, str, list[_LeanPExprTree], int]],
    ordered_syms: Sequence[str],
    binders: str,
    intros: str,
    env_fn: str,
) -> tuple[list[str], list[str], list[str]]:
    """
    Emit polymorphic `{α : Type} [CommRingLaw α]` Lean 4 theorems proving
    [L_a, L_b] = f^c_{ab} L_c directly linking symmetry_generators to structure_constants.
    """
    gen_orig_names = [g[0] for g in compiled_gens]
    sc_names, sc_tensor, antisym_w = normalize_structure_constants(
        structure_constants, generator_names=gen_orig_names
    )
    if antisym_w is not None:
        raise ValueError(f"Invalid structure_constants: {antisym_w}")
    if sc_names != gen_orig_names:
        raise ValueError(
            f"structure_constants generators {sc_names} do not match symmetry_generators {gen_orig_names}."
        )

    blocks: list[str] = []
    theorems: list[str] = []
    axioms: list[str] = []
    n_gen = len(compiled_gens)

    for a in range(n_gen):
        _, safe_a, vf_a, trees_a, D_a = compiled_gens[a]
        for b in range(a + 1, n_gen):
            _, safe_b, vf_b, trees_b, D_b = compiled_gens[b]
            coeffs_ab: list[tuple[int, Fraction]] = []
            M_ab = D_a * D_b
            for c in range(n_gen):
                f_abc = sc_tensor.get((a + 1, b + 1, c + 1))
                if f_abc is not None and f_abc != 0:
                    coeffs_ab.append((c, f_abc))
                    M_ab = math.lcm(M_ab, compiled_gens[c][4] * f_abc.denominator)
                    if M_ab.bit_length() > MAX_INT_BITS:
                        raise ValueError(f"Cleared Lie-closure scale exceeds {MAX_INT_BITS}-bit cap.")
            scale_ab = M_ab // (D_a * D_b)
            if scale_ab <= 0 or M_ab.bit_length() > MAX_INT_BITS:
                raise ValueError(f"Invalid cleared Lie-closure scale for ({safe_a}, {safe_b}).")

            for comp_i, sym_name in enumerate(ordered_syms):
                safe_c_name = _sanitize_lean_ident(sym_name, prefix=f"c{comp_i}_")
                rhs_terms: list[_LeanPExprTree] = []
                for c_idx, f_abc in coeffs_ab:
                    D_c = compiled_gens[c_idx][4]
                    num_w = M_ab * f_abc.numerator
                    den_w = D_c * f_abc.denominator
                    if num_w % den_w != 0:
                        raise ValueError(
                            f"Non-exact Lie-closure scaling for ({safe_a}, {safe_b}) -> {c_idx}: "
                            f"{num_w} is not divisible by {den_w}."
                        )
                    w_c = num_w // den_w
                    if w_c != 0:
                        rhs_terms.append(_p_mul_clean(_p_const(w_c), compiled_gens[c_idx][3][comp_i]))
                if not rhs_terms:
                    rhs_tree = _p_const(0)
                else:
                    rhs_tree = rhs_terms[0]
                    for t in rhs_terms[1:]:
                        rhs_tree = _p_add(rhs_tree, t)
                    if len(rhs_tree.pexpr_src) > MAX_PEXPR_SRC_LEN or len(rhs_tree.int_src) > MAX_PEXPR_SRC_LEN:
                        raise ValueError("Lie-closure RHS PExpr exceeds source size budget.")

                rhs_def = f"sindy_lie_rhs_{a}_{b}_c{comp_i}"
                thm_cl = f"sindy_lie_closure_{a}_{b}_{safe_a}_{safe_b}_c{comp_i}_{safe_c_name}"
                compA_src = trees_a[comp_i].pexpr_src
                compB_src = trees_b[comp_i].pexpr_src
                blocks.extend([
                    f"def {rhs_def} : PExpr := {rhs_tree.pexpr_src}",
                    f"theorem {thm_cl} {{α : Type}} [CommRingLaw α] : ∀ {binders},",
                    f"    CommRingLaw.mul (CommRingLaw.ofInt ({scale_ab} : Int)) (evalLieDerivRing {env_fn} {vf_a} ({compB_src}))",
                    f"    = CommRingLaw.add (CommRingLaw.mul (CommRingLaw.ofInt ({scale_ab} : Int)) (evalLieDerivRing {env_fn} {vf_b} ({compA_src}))) ({rhs_def}.evalRing {env_fn}) := by",
                    f"  intro {intros}",
                    f"  exact lie_bracket_closure_of_norm_ring {scale_ab} {vf_a} {vf_b} ({compA_src}) ({compB_src}) {rhs_def} (by decide) {env_fn}",
                    f"#print axioms {thm_cl}",
                ])
                theorems.append(thm_cl)
            axioms.append(f"LEAN4_ALGEBRAIC_Z_LIE_CLOSURE_{safe_a.upper()}_{safe_b.upper()}")

    return blocks, theorems, axioms


__all__ = ["emit_lie_closure_blocks"]
