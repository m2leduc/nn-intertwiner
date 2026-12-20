from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from .anomalies import invert_rational_matrix
from .models import ReductiveBranchingRule


def _rational_row_rank(vecs: Sequence[Sequence[Fraction]]) -> int:
    """Exact rank over Q of a list of rational row vectors."""
    basis: list[list[Fraction]] = []
    pivots: list[int] = []
    for raw in vecs:
        row = list(raw)
        for b_row, p_col in zip(basis, pivots, strict=True):
            fac = row[p_col]
            if fac != 0:
                row = [row[j] - fac * b_row[j] for j in range(len(row))]
        p_new = next((j for j, v in enumerate(row) if v != 0), None)
        if p_new is not None:
            pv = row[p_new]
            basis.append([v / pv for v in row])
            pivots.append(p_new)
    return len(basis)


def _extend_to_rational_basis(
    vecs: Sequence[tuple[Fraction, ...]], dim: int
) -> list[tuple[Fraction, ...]]:
    """Extend linearly independent vectors in Q^dim to a full basis of Q^dim using unit vectors."""
    out = list(vecs)
    rank = len(out)
    for j in range(dim):
        if rank == dim:
            break
        ej = tuple(Fraction(1) if k == j else Fraction(0) for k in range(dim))
        if _rational_row_rank([*out, ej]) > rank:
            out.append(ej)
            rank += 1
    return out


def _apply_gl_matrix(
    mat: Sequence[Sequence[Fraction]], vec: Sequence[Fraction]
) -> tuple[Fraction, ...]:
    return tuple(
        sum((mat[i][j] * vec[j] for j in range(len(vec))), Fraction(0))
        for i in range(len(mat))
    )


def _solve_global_u1_gl(
    rule_pairs: Sequence[
        tuple[
            ReductiveBranchingRule,
            Counter[tuple[tuple[int, ...], tuple[Fraction, ...]]],
            Sequence[tuple[tuple[int, ...], tuple[Fraction, ...], int]],
        ]
    ],
    n_u1: int,
    *,
    max_trials: int = 5000,
) -> tuple[list[list[Fraction]] | None, dict[str, Any] | None]:
    """
    Solve for a SINGLE global invertible matrix M in GL(t, Q) (det(M) != 0)
    mapping q_exp = M @ q_act across EVERY branching rule in the stage simultaneously.
    """
    if n_u1 == 0:
        return [], None
    zero_vec = tuple(Fraction(0) for _ in range(n_u1))

    candidates: list[tuple[int, tuple[Fraction, ...], list[tuple[Fraction, ...]]]] = []
    all_act_nz: list[tuple[Fraction, ...]] = []
    all_exp_nz: list[tuple[Fraction, ...]] = []

    for expected_rule, exp_counter, act_items in rule_pairs:
        exp_by_dynk: dict[tuple[int, ...], dict[tuple[Fraction, ...], int]] = {}
        for (dynk, q_exp), mult in exp_counter.items():
            d_map = exp_by_dynk.setdefault(dynk, {})
            d_map[q_exp] = d_map.get(q_exp, 0) + mult

        act_by_dynk: dict[tuple[int, ...], dict[tuple[Fraction, ...], int]] = {}
        for dynk, q_act, mult in act_items:
            d_map = act_by_dynk.setdefault(dynk, {})
            d_map[q_act] = d_map.get(q_act, 0) + mult

        if set(exp_by_dynk.keys()) != set(act_by_dynk.keys()):
            return None, {
                "violation": "BRANCHING_RULE_MISMATCH",
                "parent_irrep": expected_rule.parent_irrep,
            }

        for dynk, act_map in act_by_dynk.items():
            exp_map = exp_by_dynk[dynk]
            if act_map.get(zero_vec, 0) != exp_map.get(zero_vec, 0):
                return None, {
                    "violation": "BRANCHING_GLOBAL_U1_GL_MISMATCH",
                    "parent_irrep": expected_rule.parent_irrep,
                    "detail": "Zero-charge multiplicity mismatch precludes any GL(t, Q) basis change.",
                }
            if Counter(act_map.values()) != Counter(exp_map.values()):
                return None, {
                    "violation": "BRANCHING_GLOBAL_U1_GL_MISMATCH",
                    "parent_irrep": expected_rule.parent_irrep,
                    "detail": "Charge multiplicity profile mismatch precludes any invertible GL(t, Q) map.",
                }
            for q_act, m_act in act_map.items():
                if q_act == zero_vec:
                    continue
                all_act_nz.append(q_act)
                tgts = [qe for qe, me in exp_map.items() if me == m_act and qe != zero_vec]
                if not tgts:
                    return None, {
                        "violation": "BRANCHING_GLOBAL_U1_GL_MISMATCH",
                        "parent_irrep": expected_rule.parent_irrep,
                    }
                candidates.append((len(tgts), q_act, tgts))
            for q_exp in exp_map:
                if q_exp != zero_vec:
                    all_exp_nz.append(q_exp)

    r_act = _rational_row_rank(all_act_nz)
    r_exp = _rational_row_rank(all_exp_nz)
    if r_act != r_exp:
        return None, {
            "violation": "BRANCHING_GLOBAL_U1_GL_MISMATCH",
            "detail": f"U(1) charge subspace rank mismatch: actual rank {r_act} vs expected rank {r_exp}.",
        }
    if r_act == 0:
        eye = [[Fraction(1) if i == j else Fraction(0) for j in range(n_u1)] for i in range(n_u1)]
        return eye, None

    candidates.sort(key=lambda item: (item[0], item[1]))
    basis_v: list[tuple[Fraction, ...]] = []
    basis_targets: list[list[tuple[Fraction, ...]]] = []
    for _nt, v_vec, tgts in candidates:
        if _rational_row_rank([*basis_v, v_vec]) > len(basis_v):
            basis_v.append(v_vec)
            basis_targets.append(tgts)
            if len(basis_v) == r_act:
                break

    full_v = _extend_to_rational_basis(basis_v, n_u1)
    v_mat = [[full_v[c][r] for c in range(n_u1)] for r in range(n_u1)]
    v_inv = invert_rational_matrix(v_mat)

    trials = 0
    budget_exhausted = False

    def _verify_matrix(mat: list[list[Fraction]]) -> bool:
        for _rule, exp_c, act_items in rule_pairs:
            act_c: Counter[tuple[tuple[int, ...], tuple[Fraction, ...]]] = Counter()
            for dynk, q_act, mult in act_items:
                act_c[(dynk, _apply_gl_matrix(mat, q_act))] += mult
            if act_c != exp_c:
                return False
        return True

    def _search(depth: int, chosen_w: list[tuple[Fraction, ...]]) -> list[list[Fraction]] | None:
        nonlocal trials, budget_exhausted
        if trials >= max_trials:
            budget_exhausted = True
            return None
        if depth == r_act:
            trials += 1
            full_w = _extend_to_rational_basis(chosen_w, n_u1)
            w_mat = [[full_w[c][r] for c in range(n_u1)] for r in range(n_u1)]
            m_mat = [
                [
                    sum((w_mat[r][k] * v_inv[k][c] for k in range(n_u1)), Fraction(0))
                    for c in range(n_u1)
                ]
                for r in range(n_u1)
            ]
            return m_mat if _verify_matrix(m_mat) else None

        for w_cand in basis_targets[depth]:
            if _rational_row_rank([*chosen_w, w_cand]) > len(chosen_w):
                res = _search(depth + 1, [*chosen_w, w_cand])
                if res is not None:
                    return res
                if budget_exhausted:
                    return None
        return None

    solved_mat = _search(0, [])
    if solved_mat is not None:
        return solved_mat, None
    if budget_exhausted:
        return None, {
            "violation": "U1_GL_SEARCH_BUDGET_EXHAUSTED",
            "max_trials": max_trials,
            "trials": trials,
            "detail": (
                f"GL({n_u1}, Q) U(1) basis search exhausted max_trials={max_trials} "
                "before ruling out all candidate basis transformations."
            ),
        }
    return None, {
        "violation": "BRANCHING_GLOBAL_U1_GL_MISMATCH",
        "detail": (
            f"No single invertible GL({n_u1}, Q) U(1) basis transformation satisfies "
            "all branching rules in the stage simultaneously."
        ),
    }
