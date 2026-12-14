from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import numpy as np

# Lightweight AST mirroring Lean 4 PExpr:
#   ("c", int) | ("v", int) | ("add", a, b) | ("mul", a, b) | ("pow", a, int)
PExprNode = tuple[Any, ...]


def _parse_pexpr_src(src: str) -> PExprNode:
    """Parse Lean 4 PExpr constructor source into an exact Python AST for witness search."""
    tokens: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
        elif ch in "()":
            tokens.append(ch)
            i += 1
        else:
            j = i
            while j < n and (not src[j].isspace()) and src[j] not in "()":
                j += 1
            tokens.append(src[i:j])
            i = j

    pos = 0

    def _parse_int() -> int:
        nonlocal pos
        if tokens[pos] == "(":
            pos += 1
            val = int(tokens[pos])
            pos += 1
            if tokens[pos] != ")":
                raise ValueError(f"Expected ')' in PExpr int literal, got {tokens[pos]!r}")
            pos += 1
            return val
        val = int(tokens[pos])
        pos += 1
        return val

    def _parse_node() -> PExprNode:
        nonlocal pos
        if tokens[pos] == "(":
            pos += 1
            node = _parse_node()
            if tokens[pos] != ")":
                raise ValueError(f"Expected ')' in PExpr, got {tokens[pos]!r}")
            pos += 1
            return node
        tag = tokens[pos]
        pos += 1
        if tag == "PExpr.c":
            return ("c", _parse_int())
        if tag == "PExpr.v":
            return ("v", _parse_int())
        if tag == "PExpr.add":
            a = _parse_node()
            b = _parse_node()
            return ("add", a, b)
        if tag == "PExpr.mul":
            a = _parse_node()
            b = _parse_node()
            return ("mul", a, b)
        if tag == "PExpr.pow":
            a = _parse_node()
            k = _parse_int()
            return ("pow", a, k)
        raise ValueError(f"Unexpected PExpr token: {tag!r}")

    node = _parse_node()
    if pos != len(tokens):
        raise ValueError(f"Trailing tokens in PExpr source: {tokens[pos:]}")
    return node


def _eval_pexpr(node: PExprNode, env: Sequence[int]) -> int:
    tag = node[0]
    if tag == "c":
        return int(node[1])
    if tag == "v":
        idx = int(node[1])
        return int(env[idx]) if 0 <= idx < len(env) else 0
    if tag == "add":
        return _eval_pexpr(node[1], env) + _eval_pexpr(node[2], env)
    if tag == "mul":
        return _eval_pexpr(node[1], env) * _eval_pexpr(node[2], env)
    if tag == "pow":
        return int(_eval_pexpr(node[1], env) ** int(node[2]))
    raise ValueError(f"Unknown PExprNode tag: {tag!r}")


def _deriv_pexpr(node: PExprNode, var_idx: int) -> PExprNode:
    tag = node[0]
    if tag == "c":
        return ("c", 0)
    if tag == "v":
        return ("c", 1) if int(node[1]) == var_idx else ("c", 0)
    if tag == "add":
        return ("add", _deriv_pexpr(node[1], var_idx), _deriv_pexpr(node[2], var_idx))
    if tag == "mul":
        return (
            "add",
            ("mul", _deriv_pexpr(node[1], var_idx), node[2]),
            ("mul", node[1], _deriv_pexpr(node[2], var_idx)),
        )
    if tag == "pow":
        k = int(node[2])
        if k == 0:
            return ("c", 0)
        return ("mul", ("c", k), ("mul", ("pow", node[1], k - 1), _deriv_pexpr(node[1], var_idx)))
    raise ValueError(f"Unknown PExprNode tag: {tag!r}")


def _candidate_points(n_vars: int, *, n_random: int = 48) -> list[tuple[int, ...]]:
    pts: list[tuple[int, ...]] = [
        tuple(0 for _ in range(n_vars)),
        tuple(1 for _ in range(n_vars)),
        tuple(-1 for _ in range(n_vars)),
        tuple(2 for _ in range(n_vars)),
        tuple(i + 1 for i in range(n_vars)),
        tuple(((-1) ** i) * (i + 1) for i in range(n_vars)),
    ]
    for i in range(n_vars):
        unit = [0] * n_vars
        unit[i] = 1
        pts.append(tuple(unit))
        unit2 = [1] * n_vars
        unit2[i] = 2
        pts.append(tuple(unit2))
    rng = np.random.default_rng(1337 + n_vars)
    for _ in range(n_random):
        pts.append(tuple(int(v) for v in rng.integers(-4, 5, size=n_vars)))
    return pts


def format_lean_int_env(env: Sequence[int]) -> str:
    """Render an integer assignment as a Lean 4 `(Nat → Int)` function literal."""
    if not env:
        return "(fun _ => (0 : Int))"
    arms = " ".join(f"| {i} => ({int(v)} : Int)" for i, v in enumerate(env))
    return f"(fun idx => match idx with {arms} | _ => 0)"


def find_nonzero_witness(pexpr_src: str, n_vars: int) -> tuple[int, ...] | None:
    node = _parse_pexpr_src(pexpr_src)
    for pt in _candidate_points(n_vars):
        if _eval_pexpr(node, pt) != 0:
            return pt
    return None


def find_poly_nonconstant_witness(
    pexpr_src: str, n_vars: int
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    node = _parse_pexpr_src(pexpr_src)
    pts = _candidate_points(n_vars)
    p0 = pts[0]
    v0 = _eval_pexpr(node, p0)
    for pt in pts[1:]:
        if _eval_pexpr(node, pt) != v0:
            return (p0, pt)
    return None


def find_quot_nonconstant_witness(
    num_src: str, den_src: str, n_vars: int
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    num = _parse_pexpr_src(num_src)
    den = _parse_pexpr_src(den_src)
    first_valid: tuple[tuple[int, ...], int, int] | None = None
    for pt in _candidate_points(n_vars):
        d_val = _eval_pexpr(den, pt)
        if d_val == 0:
            continue
        n_val = _eval_pexpr(num, pt)
        if first_valid is None:
            first_valid = (pt, n_val, d_val)
        else:
            p0, n0, d0 = first_valid
            if n0 * d_val != n_val * d0:
                return (p0, pt)
    return None


def find_vf_nonzero_witness(
    vf_pexpr_srcs: Sequence[str], n_vars: int
) -> tuple[int, tuple[int, ...]] | None:
    nodes = [_parse_pexpr_src(s) for s in vf_pexpr_srcs]
    for pt in _candidate_points(n_vars):
        for comp_idx, node in enumerate(nodes):
            if _eval_pexpr(node, pt) != 0:
                return (comp_idx, pt)
    return None


def find_joint_nonzero_witness(
    pexpr_srcs: Sequence[str], n_vars: int
) -> tuple[int, ...] | None:
    """Find a single integer environment where every listed PExpr evaluates to nonzero."""
    nodes = [_parse_pexpr_src(s) for s in pexpr_srcs]
    for pt in _candidate_points(n_vars, n_random=64):
        if all(_eval_pexpr(node, pt) != 0 for node in nodes):
            return pt
    return None


def _exact_pivot_columns(mat: list[list[int]]) -> list[int]:
    """Return linearly independent pivot column indices via exact Fraction RREF."""
    n_rows = len(mat)
    n_cols = len(mat[0]) if n_rows > 0 else 0
    work = [[Fraction(v) for v in row] for row in mat]
    pivots: list[int] = []
    r = 0
    for c in range(n_cols):
        if r >= n_rows:
            break
        piv_r = None
        for cand in range(r, n_rows):
            if work[cand][c] != 0:
                piv_r = cand
                break
        if piv_r is None:
            continue
        work[r], work[piv_r] = work[piv_r], work[r]
        piv_val = work[r][c]
        work[r] = [v / piv_val for v in work[r]]
        for row_i in range(n_rows):
            if row_i != r and work[row_i][c] != 0:
                fac = work[row_i][c]
                work[row_i] = [work[row_i][j] - fac * work[r][j] for j in range(n_cols)]
        pivots.append(c)
        r += 1
    return pivots


def find_jacobian_independence_witness(
    inv_pairs_src: Sequence[tuple[str, str]],
    n_vars: int,
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """
    Search for an integer point `env` (where every denominator is nonzero) and a
    k-column subset `cols` whose exact integer cleared Jacobian minor has det != 0.
    Returns (cols, env) or None if the invariants appear functionally dependent.
    """
    k = len(inv_pairs_src)
    if k < 2 or k > n_vars:
        return None
    parsed = [(_parse_pexpr_src(ns), _parse_pexpr_src(ds)) for ns, ds in inv_pairs_src]
    derivs = [
        [(_deriv_pexpr(num, c), _deriv_pexpr(den, c)) for c in range(n_vars)]
        for num, den in parsed
    ]
    for pt in _candidate_points(n_vars, n_random=64):
        den_vals = [_eval_pexpr(den, pt) for _, den in parsed]
        if any(dv == 0 for dv in den_vals):
            continue
        num_vals = [_eval_pexpr(num, pt) for num, _ in parsed]
        jac_mat: list[list[int]] = []
        for r in range(k):
            d_r = den_vals[r]
            n_r = num_vals[r]
            row = [
                d_r * _eval_pexpr(derivs[r][c][0], pt) - n_r * _eval_pexpr(derivs[r][c][1], pt)
                for c in range(n_vars)
            ]
            jac_mat.append(row)
        pivs = _exact_pivot_columns(jac_mat)
        if len(pivs) == k:
            return (tuple(pivs), pt)
    return None


def find_symmetry_independence_witness(
    vf_srcs: Sequence[Sequence[str]],
    n_vars: int,
) -> list[tuple[int, tuple[int, ...]]] | None:
    """
    Search for m = len(vf_srcs) evaluation probes ``(comp_j, env_j)`` such that
    the m x m integer evaluation matrix ``M_{a,j} = (L_a)_{comp_j}(env_j)`` has
    ``det(M) != 0``, certifying Q/R-linear independence of the symmetry generators
    even when m exceeds the orbit dimension at any single point (e.g. SO(3) in R^3).
    """
    m = len(vf_srcs)
    if m < 2 or n_vars <= 0:
        return None
    parsed = [[_parse_pexpr_src(src) for src in vf] for vf in vf_srcs]
    selected: list[tuple[int, tuple[int, ...]]] = []
    cols_mat: list[list[int]] = [[] for _ in range(m)]
    for pt in _candidate_points(n_vars, n_random=96):
        for comp in range(n_vars):
            col = [_eval_pexpr(parsed[a][comp], pt) for a in range(m)]
            if all(v == 0 for v in col):
                continue
            trial = [cols_mat[a] + [col[a]] for a in range(m)]
            if len(_exact_pivot_columns(trial)) > len(selected):
                selected.append((comp, pt))
                cols_mat = trial
                if len(selected) == m:
                    return selected
    return None
