from __future__ import annotations

import math
from typing import Any

from intertwiner.blackboard_ast import ExprAST

from .compilers import LeanObligationBundle, compile_expr_identities_bundle
from .pexpr import (
    _collect_ast_symbols,
    _is_poly_expr_ast,
    _is_trivial_identity,
    _substitute_poly_symbols,
)


def compile_bridge_morphism_bundle(payload: dict[str, Any]) -> LeanObligationBundle:
    """
    Compile formal Lean 4 obligations for a BRIDGE_MORPHISM.
    Refuses epistemic scope inflation:
      - Every commuting_check must pass tolerance AND carry a formal polynomial
        `formal_equation` AST proved inside Lean 4 (never rubber-stamping
        unverified producer-reported booleans).
      - Every symbol_dictionary key must be referenced by at least one formally
        proved obligation, and polynomial symbol_dictionary definitions are
        substituted directly into the Lean 4 theorems.
      - Trivial identities (including `x + 0 = x`, `1 * x = x`) are rejected.
    """
    raw_checks = payload.get("commuting_checks")
    if not isinstance(raw_checks, list) or not raw_checks:
        raise ValueError(
            "BridgeMorphism must carry non-empty commuting_checks before Lean 4 certification."
        )

    raw_syms = payload.get("symbol_dictionary", {})
    if not isinstance(raw_syms, dict) or not raw_syms:
        raise ValueError(
            "BridgeMorphism symbol_dictionary must be a non-empty dict before Lean 4 certification."
        )
    poly_bindings: dict[str, ExprAST] = {}
    declared_keys: set[str] = set()
    for s_lbl, s_raw in raw_syms.items():
        if not isinstance(s_lbl, str) or not s_lbl:
            raise ValueError("BridgeMorphism symbol_dictionary keys must be non-empty strings.")
        declared_keys.add(s_lbl)
        s_ast = ExprAST.model_validate(s_raw)
        if not _is_poly_expr_ast(s_ast):
            raise ValueError(
                f"BridgeMorphism symbol_dictionary[{s_lbl!r}] is non-polynomial; "
                "refusing partial FORMALLY_PROVEN that ignores its definition."
            )
        poly_bindings[s_lbl] = s_ast

    id_list: list[tuple[str, ExprAST, ExprAST]] = []
    covered_keys: set[str] = set()

    for c_idx, chk in enumerate(raw_checks):
        if not isinstance(chk, dict):
            raise ValueError(f"BridgeMorphism commuting_checks[{c_idx}] must be a dict.")
        norm_val = chk.get("discrepancy_norm")
        if (
            chk.get("exact_symbolic_match") is not True
            or not isinstance(norm_val, (int, float))
            or isinstance(norm_val, bool)
            or not math.isfinite(float(norm_val))
            or not (0.0 <= float(norm_val) <= 1e-7)
        ):
            raise ValueError(f"BridgeMorphism commuting_checks[{c_idx}] did not pass tolerance.")
        raw_eq = chk.get("formal_equation")
        if raw_eq is None:
            raise ValueError(
                f"BridgeMorphism commuting_checks[{c_idx}] lacks a 'formal_equation' AST; "
                "refusing to award FORMALLY_PROVEN on unverified producer-reported checks."
            )
        eq_ast = ExprAST.model_validate(raw_eq)
        if eq_ast.op != "eq" or len(eq_ast.args) != 2:
            raise ValueError(f"BridgeMorphism commuting_checks[{c_idx}].formal_equation must be an 'eq' AST.")
        eq_syms: set[str] = set()
        _collect_ast_symbols(eq_ast, eq_syms)
        covered_keys.update(eq_syms & declared_keys)
        lhs_sub = _substitute_poly_symbols(eq_ast.args[0], poly_bindings)
        rhs_sub = _substitute_poly_symbols(eq_ast.args[1], poly_bindings)
        if not (_is_poly_expr_ast(lhs_sub) and _is_poly_expr_ast(rhs_sub)):
            raise ValueError(
                f"BridgeMorphism commuting_checks[{c_idx}].formal_equation is non-polynomial after symbol binding."
            )
        sub_syms: set[str] = set()
        _collect_ast_symbols(lhs_sub, sub_syms)
        _collect_ast_symbols(rhs_sub, sub_syms)
        if not sub_syms:
            raise ValueError(
                f"BridgeMorphism commuting_checks[{c_idx}].formal_equation reduces to a closed-numeral "
                "identity with no symbolic variables after substitution; refusing vacuous FORMALLY_PROVEN."
            )
        if _is_trivial_identity(eq_ast.args[0], eq_ast.args[1]) or _is_trivial_identity(lhs_sub, rhs_sub):
            raise ValueError(
                f"BridgeMorphism commuting_checks[{c_idx}].formal_equation is syntactically trivial; "
                "refusing tautological FORMALLY_PROVEN."
            )
        id_list.append((f"commuting_check_{c_idx}", lhs_sub, rhs_sub))

    raw_constraints = payload.get("validity_constraints", [])
    if not isinstance(raw_constraints, list):
        raise ValueError("BridgeMorphism validity_constraints must be a list.")
    for idx, raw_c in enumerate(raw_constraints):
        c_ast = ExprAST.model_validate(raw_c)
        if c_ast.op != "eq" or len(c_ast.args) != 2:
            raise ValueError(
                f"BridgeMorphism validity_constraints[{idx}] is not an equality; "
                "refusing partial FORMALLY_PROVEN."
            )
        c_syms: set[str] = set()
        _collect_ast_symbols(c_ast, c_syms)
        if not (c_syms & declared_keys):
            raise ValueError(
                f"BridgeMorphism validity_constraints[{idx}] shares no symbols with "
                "symbol_dictionary; refusing decoupled FORMALLY_PROVEN."
            )
        lhs_sub = _substitute_poly_symbols(c_ast.args[0], poly_bindings)
        rhs_sub = _substitute_poly_symbols(c_ast.args[1], poly_bindings)
        if not (_is_poly_expr_ast(lhs_sub) and _is_poly_expr_ast(rhs_sub)):
            raise ValueError(
                f"BridgeMorphism validity_constraints[{idx}] is not a polynomial equality; "
                "refusing partial FORMALLY_PROVEN."
            )
        vc_sub_syms: set[str] = set()
        _collect_ast_symbols(lhs_sub, vc_sub_syms)
        _collect_ast_symbols(rhs_sub, vc_sub_syms)
        if not vc_sub_syms:
            raise ValueError(
                f"BridgeMorphism validity_constraints[{idx}] reduces to a closed-numeral "
                "identity with no symbolic variables after substitution; refusing vacuous FORMALLY_PROVEN."
            )
        if _is_trivial_identity(c_ast.args[0], c_ast.args[1]) or _is_trivial_identity(lhs_sub, rhs_sub):
            raise ValueError(
                f"BridgeMorphism validity_constraints[{idx}] is syntactically trivial; "
                "refusing tautological coverage in FORMALLY_PROVEN."
            )
        covered_keys.update(c_syms & declared_keys)
        id_list.append((f"constraint_{idx}", lhs_sub, rhs_sub))

    uncovered = sorted(declared_keys - covered_keys)
    if uncovered:
        raise ValueError(
            f"BridgeMorphism symbol_dictionary contains unverified observable(s) {uncovered} "
            "not bound by any formal Lean 4 obligation; refusing scope-inflated FORMALLY_PROVEN."
        )
    if not id_list:
        raise ValueError(
            "BridgeMorphism has no non-trivial formal polynomial obligations; "
            "refusing tautological FORMALLY_PROVEN."
        )
    return compile_expr_identities_bundle(id_list)


__all__ = ["compile_bridge_morphism_bundle"]
