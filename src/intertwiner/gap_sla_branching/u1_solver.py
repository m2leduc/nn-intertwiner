from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Sequence
from fractions import Fraction
from typing import Any, Literal

from .models import BranchingTerm, ReductiveBranchingRule
from .u1_gl_solver import _solve_global_u1_gl

# =============================================================================
# 4. Global Stage-Wide Branching-Rule Comparator (Single U(1) Scale per Stage)
# =============================================================================

_D4_TRIALITY_PERMS: tuple[tuple[int, int, int], ...] = (
    (0, 2, 3),
    (0, 3, 2),
    (2, 0, 3),
    (2, 3, 0),
    (3, 0, 2),
    (3, 2, 0),
)

def _d_outer_automorphism_choices(
    simple_factors: Sequence[tuple[str, int]],
) -> list[tuple[tuple[int, ...], ...]]:
    """Return outer-automorphism node permutations for D_4 (S_3 triality) and D_{n>=5} (Z_2)."""
    per_factor: list[tuple[tuple[int, ...], ...]] = []
    for fam, rk in simple_factors:
        if fam == "D" and rk == 4:
            per_factor.append(_D4_TRIALITY_PERMS)
        elif fam == "D" and rk >= 5:
            per_factor.append(((rk - 2, rk - 1), (rk - 1, rk - 2)))
    if not per_factor:
        return [()]
    return list(itertools.product(*per_factor))

def _apply_d_outer_automorphism(
    flat_dynkin: tuple[int, ...],
    simple_factors: Sequence[tuple[str, int]],
    perm_tuple: tuple[tuple[int, ...], ...],
) -> tuple[int, ...]:
    if not perm_tuple or not simple_factors:
        return flat_dynkin
    out = list(flat_dynkin)
    off = 0
    d_idx = 0
    for fam, rk in simple_factors:
        if fam == "D" and rk == 4:
            p = perm_tuple[d_idx]
            orig = (flat_dynkin[off], flat_dynkin[off + 2], flat_dynkin[off + 3])
            out[off], out[off + 2], out[off + 3] = orig[0 if p[0] == 0 else (1 if p[0] == 2 else 2)], orig[0 if p[1] == 0 else (1 if p[1] == 2 else 2)], orig[0 if p[2] == 0 else (1 if p[2] == 2 else 2)]
            d_idx += 1
        elif fam == "D" and rk >= 5:
            p = perm_tuple[d_idx]
            out[off + rk - 2] = flat_dynkin[off + p[0]]
            out[off + rk - 1] = flat_dynkin[off + p[1]]
            d_idx += 1
        off += rk
    return tuple(out)

def _solve_global_u1_scales(
    rule_pairs: Sequence[
        tuple[
            ReductiveBranchingRule,
            Counter[tuple[tuple[int, ...], tuple[Fraction, ...]]],
            Sequence[tuple[tuple[int, ...], tuple[Fraction, ...], int]],
        ]
    ],
    n_u1: int,
) -> tuple[tuple[Fraction, ...] | None, dict[str, Any] | None]:
    """
    Solve for a SINGLE global nonzero diagonal scale vector (s_0, ..., s_{t-1})
    in (Q^x)^t that matches EVERY branching rule in the stage simultaneously.
    Uses coordinate-wise intersection + incremental prefix pruning to avoid
    O(2^t) blowup.
    """
    if n_u1 == 0:
        return (), None

    # Step 1: For each U(1) coordinate u, intersect valid scales across ALL rules
    per_coord_valid: list[list[Fraction]] = []
    for u in range(n_u1):
        global_valid: set[Fraction] | None = None
        any_constrained = False

        for expected_rule, exp_counter, act_items in rule_pairs:
            exp_marg: Counter[tuple[tuple[int, ...], Fraction]] = Counter()
            exp_by_dynk: dict[tuple[int, ...], set[Fraction]] = {}
            exp_has_nz = False
            for (dynk, q_tup), mult in exp_counter.items():
                qu = q_tup[u] if u < len(q_tup) else Fraction(0)
                exp_marg[(dynk, qu)] += mult
                if qu != 0:
                    exp_has_nz = True
                    exp_by_dynk.setdefault(dynk, set()).add(qu)

            act_has_nz = any(q_act[u] != 0 for _, q_act, _ in act_items)
            if not exp_has_nz and not act_has_nz:
                # Rule has identically zero U(1)_u charge: check Dynkin marginal only
                act_zero: Counter[tuple[tuple[int, ...], Fraction]] = Counter()
                for dynk, _q_act, mult in act_items:
                    act_zero[(dynk, Fraction(0))] += mult
                if act_zero != exp_marg:
                    return None, {
                        "violation": "BRANCHING_RULE_MISMATCH",
                        "parent_irrep": expected_rule.parent_irrep,
                        "failing_u1_index": u,
                    }
                continue

            if exp_has_nz != act_has_nz:
                return None, {
                    "violation": "BRANCHING_GLOBAL_U1_SCALE_MISMATCH",
                    "parent_irrep": expected_rule.parent_irrep,
                    "failing_u1_index": u,
                }

            any_constrained = True
            raw_cands: set[Fraction] = set()
            for dynk, q_act, _mult in act_items:
                qa = q_act[u]
                if qa != 0 and dynk in exp_by_dynk:
                    for qe in exp_by_dynk[dynk]:
                        raw_cands.add(qe / qa)

            rule_valid: set[Fraction] = set()
            for s in raw_cands:
                if s == 0:
                    continue
                act_marg: Counter[tuple[tuple[int, ...], Fraction]] = Counter()
                for dynk, q_act, mult in act_items:
                    act_marg[(dynk, q_act[u] * s)] += mult
                if act_marg == exp_marg:
                    rule_valid.add(s)

            if global_valid is None:
                global_valid = rule_valid
            else:
                global_valid &= rule_valid

            if not global_valid:
                return None, {
                    "violation": "BRANCHING_GLOBAL_U1_SCALE_MISMATCH",
                    "parent_irrep": expected_rule.parent_irrep,
                    "failing_u1_index": u,
                    "detail": (
                        f"No single nonzero global U(1) scale for coordinate {u} satisfies "
                        "all branching rules simultaneously."
                    ),
                }

        per_coord_valid.append(sorted(global_valid) if any_constrained and global_valid else [Fraction(1)])

    # Step 2: Incremental prefix-pruned backtracking across coordinates 0..n_u1-1
    def _backtrack(u: int, prefix: tuple[Fraction, ...]) -> tuple[Fraction, ...] | None:
        if u == n_u1:
            return prefix
        for s in per_coord_valid[u]:
            cand = (*prefix, s)
            # Verify prefix marginal (dynk, q_0*s_0, ..., q_u*s_u) on EVERY rule
            ok = True
            for _rule, exp_counter, act_items in rule_pairs:
                exp_pref: Counter[tuple[tuple[int, ...], tuple[Fraction, ...]]] = Counter()
                for (dynk, q_tup), mult in exp_counter.items():
                    exp_pref[(dynk, q_tup[: u + 1])] += mult
                act_pref: Counter[tuple[tuple[int, ...], tuple[Fraction, ...]]] = Counter()
                for dynk, q_act, mult in act_items:
                    q_sc = tuple(q_act[j] * cand[j] for j in range(u + 1))
                    act_pref[(dynk, q_sc)] += mult
                if act_pref != exp_pref:
                    ok = False
                    break
            if ok:
                res = _backtrack(u + 1, cand)
                if res is not None:
                    return res
        return None

    solved = _backtrack(0, ())
    if solved is not None:
        return solved, None
    return None, {
        "violation": "BRANCHING_GLOBAL_U1_SCALE_MISMATCH",
        "detail": "Marginal per-coordinate U(1) scales do not jointly satisfy all branching rules.",
    }


def compare_branching_rules_global(
    expected_rules: Sequence[ReductiveBranchingRule],
    actual_by_parent_hw: dict[tuple[int, ...], list[BranchingTerm]],
    *,
    u1_matching: Literal[
        "exact", "up_to_diagonal_scale", "up_to_nonzero_scale", "up_to_gl_basis", "ignore_u1"
    ] = "up_to_diagonal_scale",
    simple_factors: Sequence[tuple[str, int]] = (),
    allow_d_spinor_automorphism: bool = True,
) -> list[dict[str, Any]]:
    """
    Compare ALL expected branching rules in a stage simultaneously against GAP SLA
    ground truth, enforcing:
      1. A SINGLE global U(1) scale vector across all rules in the stage.
      2. A SINGLE global D_n (n >= 4) spinor outer-automorphism parity per D_n
         factor across all rules in the stage (when allow_d_spinor_automorphism=True).
    Returns an empty list on exact match, or a list of counterexample diff dicts.
    """
    if not expected_rules:
        return []

    # Determine expected U(1) dimensionality from actual terms
    n_u1 = 0
    if u1_matching != "ignore_u1":
        for rule in expected_rules:
            terms = actual_by_parent_hw.get(tuple(rule.parent_irrep), [])
            if terms:
                n_u1 = len(terms[0].u1_charges)
                break

    # Pre-validate expected rules (multiplicities and U(1) charge vector length)
    exp_counters: list[tuple[ReductiveBranchingRule, Counter[tuple[tuple[int, ...], tuple[Fraction, ...]]]]] = []
    for rule in expected_rules:
        p_hw = tuple(rule.parent_irrep)
        if p_hw not in actual_by_parent_hw:
            return [{
                "violation": "MISSING_PARENT_IRREP_BRANCHING",
                "parent_irrep": rule.parent_irrep,
            }]
        c: Counter[tuple[tuple[int, ...], tuple[Fraction, ...]]] = Counter()
        for child, mult in rule.children:
            if mult <= 0:
                return [{
                    "violation": "NON_POSITIVE_MULTIPLICITY",
                    "parent_irrep": rule.parent_irrep,
                    "multiplicity": mult,
                }]
            if u1_matching == "ignore_u1":
                q_tup: tuple[Fraction, ...] = ()
            else:
                if len(child.u1_charges) != n_u1:
                    return [{
                        "violation": "U1_CHARGE_DIM_MISMATCH",
                        "parent_irrep": rule.parent_irrep,
                        "expected_u1_dim": n_u1,
                        "got_u1_dim": len(child.u1_charges),
                    }]
                q_tup = tuple(q.to_fraction() for q in child.u1_charges)
            c[(tuple(child.dynkin_labels), q_tup)] += mult
        exp_counters.append((rule, c))

    aut_choices = (
        _d_outer_automorphism_choices(simple_factors)
        if allow_d_spinor_automorphism
        else [()]
    )

    best_failures: list[dict[str, Any]] | None = None
    budget_exhausted_err: dict[str, Any] | None = None
    for perm_choice in aut_choices:
        rule_pairs: list[
            tuple[
                ReductiveBranchingRule,
                Counter[tuple[tuple[int, ...], tuple[Fraction, ...]]],
                list[tuple[tuple[int, ...], tuple[Fraction, ...], int]],
            ]
        ] = []
        for rule, exp_c in exp_counters:
            act_terms = actual_by_parent_hw[tuple(rule.parent_irrep)]
            act_items = [
                (
                    _apply_d_outer_automorphism(t.flat_dynkin, simple_factors, perm_choice),
                    () if u1_matching == "ignore_u1" else t.u1_charges,
                    t.multiplicity,
                )
                for t in act_terms
            ]
            rule_pairs.append((rule, exp_c, act_items))

        if u1_matching in {"up_to_nonzero_scale", "up_to_diagonal_scale", "up_to_gl_basis"} and n_u1 > 0:
            scales, scale_err = _solve_global_u1_scales(rule_pairs, n_u1)
            if scales is not None:
                cand_failures = []
                for rule, exp_c, act_items in rule_pairs:
                    act_c: Counter[tuple[tuple[int, ...], tuple[Fraction, ...]]] = Counter()
                    for dynk, q_act, mult in act_items:
                        q_sc = tuple(q_act[u] * scales[u] for u in range(n_u1))
                        act_c[(dynk, q_sc)] += mult
                    if act_c != exp_c:
                        cand_failures.append({
                            "violation": "BRANCHING_RULE_MISMATCH",
                            "parent_irrep": rule.parent_irrep,
                            "tested_u1_scales": [str(s) for s in scales],
                            "expected_not_in_gap": {
                                f"{list(k[0])}|{[str(q) for q in k[1]]}": v
                                for k, v in (exp_c - act_c).items()
                            },
                            "gap_not_in_expected": {
                                f"{list(k[0])}|{[str(q) for q in k[1]]}": v
                                for k, v in (act_c - exp_c).items()
                            },
                        })
            elif u1_matching == "up_to_gl_basis" and n_u1 >= 2:
                gl_mat, gl_err = _solve_global_u1_gl(rule_pairs, n_u1)
                if gl_mat is not None:
                    cand_failures = []
                else:
                    if gl_err is not None and gl_err.get("violation") == "U1_GL_SEARCH_BUDGET_EXHAUSTED":
                        budget_exhausted_err = gl_err
                    cand_failures = [gl_err] if gl_err is not None else []
            else:
                cand_failures = [scale_err] if scale_err is not None else []
        else:
            cand_failures = []
            for rule, exp_c, act_items in rule_pairs:
                act_c = Counter()
                for dynk, q_act, mult in act_items:
                    act_c[(dynk, q_act)] += mult
                if act_c != exp_c:
                    cand_failures.append({
                        "violation": "BRANCHING_RULE_MISMATCH",
                        "parent_irrep": rule.parent_irrep,
                        "expected_not_in_gap": {
                            f"{list(k[0])}|{[str(q) for q in k[1]]}": v
                            for k, v in (exp_c - act_c).items()
                        },
                        "gap_not_in_expected": {
                            f"{list(k[0])}|{[str(q) for q in k[1]]}": v
                            for k, v in (act_c - exp_c).items()
                        },
                    })

        if not cand_failures:
            return []
        if best_failures is None or len(cand_failures) < len(best_failures):
            best_failures = cand_failures

    if budget_exhausted_err is not None:
        return [budget_exhausted_err]
    return best_failures or []
