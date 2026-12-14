from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Any, Literal

from intertwiner.gap_sla_branching import (
    BranchingTerm,
    ReductiveBranchingRule,
    compare_branching_rules_global,
)

# =============================================================================
# 2. Exact Rational Linear Algebra for Projection Composition & Orthogonality
# =============================================================================

def coroot_metric_matrix(
    simple_root_bilinear_mat: Sequence[Sequence[Fraction]],
) -> list[list[Fraction]]:
    """
    Exact UV Cartan coroot metric G_coroot[i][j] = (h_i, h_j) normalized so
    long roots have squared length 2:
        G_coroot[i][j] = 4 * B_norm[i][j] / (B_norm[i][i] * B_norm[j][j]).
    Satisfies G_coroot == fundamental_weight_gram_matrix(B)^(-1).
    """
    r = len(simple_root_bilinear_mat)
    max_sq = max(Fraction(simple_root_bilinear_mat[i][i]) for i in range(r))
    scale = Fraction(2, 1) / max_sq
    b_norm = [
        [Fraction(simple_root_bilinear_mat[i][j]) * scale for j in range(r)]
        for i in range(r)
    ]
    return [
        [
            Fraction(4, 1) * b_norm[i][j] / (b_norm[i][i] * b_norm[j][j])
            for j in range(r)
        ]
        for i in range(r)
    ]

def matmul_q(
    A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]
) -> list[list[Fraction]]:
    if not A or not B:
        return []
    m, k_a = len(A), len(A[0])
    k_b, n = len(B), len(B[0])
    if k_a != k_b:
        raise ValueError(f"Matrix dimension mismatch: ({m}x{k_a}) @ ({k_b}x{n})")
    return [
        [sum((A[i][k] * B[k][j] for k in range(k_a)), Fraction(0)) for j in range(n)]
        for i in range(m)
    ]

def matvec_q(A: Sequence[Sequence[Fraction]], v: Sequence[Fraction]) -> list[Fraction]:
    n_v = len(v)
    for r_idx, row in enumerate(A):
        if len(row) != n_v:
            raise ValueError(f"matvec_q row {r_idx} length {len(row)} != vector length {n_v}.")
    return [
        sum((A[i][j] * v[j] for j in range(n_v)), Fraction(0))
        for i in range(len(A))
    ]

def transpose_q(A: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    if not A:
        return []
    return [[A[r][c] for r in range(len(A))] for c in range(len(A[0]))]

def bilinear_inner_q(
    u: Sequence[Fraction], v: Sequence[Fraction], metric: Sequence[Sequence[Fraction]]
) -> Fraction:
    mv = matvec_q(metric, v)
    return sum((u[i] * mv[i] for i in range(len(u))), Fraction(0))

def bilinear_gram_q(
    rows_a: Sequence[Sequence[Fraction]],
    rows_b: Sequence[Sequence[Fraction]],
    metric: Sequence[Sequence[Fraction]],
) -> list[list[Fraction]]:
    """Compute rows_a @ metric @ rows_b^T in exact rational arithmetic."""
    if not rows_a or not rows_b:
        return []
    return matmul_q(matmul_q(rows_a, metric), transpose_q(rows_b))

def primitive_integer_scale(vec: Sequence[Fraction]) -> Fraction:
    """Return a nonzero rational factor s making s*vec a primitive integer vector."""
    if all(x == 0 for x in vec):
        return Fraction(1, 1)
    lcm_den = 1
    for x in vec:
        lcm_den = math.lcm(lcm_den, x.denominator)
    ints = [int(x * lcm_den) for x in vec]
    g = 0
    for val in ints:
        g = math.gcd(g, abs(val))
    first_nz = next(val for val in ints if val != 0)
    sign = -1 if first_nz < 0 else 1
    return Fraction(sign * lcm_den, g)

def orthogonalize_and_scale_new_u1_rows(
    new_u1_uv_rows: Sequence[Sequence[Fraction]],
    uv_coroot_metric: Sequence[Sequence[Fraction]],
    *,
    orthogonalize: bool = True,
    scale_factors: Sequence[Fraction] | None = None,
    normalize_primitive: bool = False,
) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
    """
    Apply exact rational Gram-Schmidt (if orthogonalize=True) and optional scalar
    normalization to newly spawned U(1) rows expressed in the UV coroot basis.

    Returns (transformed_uv_rows, transform_matrix_T) where:
        transformed_uv_rows == transform_matrix_T @ new_u1_uv_rows
    Applying the same transform_matrix_T to local U(1) charges preserves exact
    consistency with P_total.
    """
    dt = len(new_u1_uv_rows)
    if dt == 0:
        return [], []

    rows = [list(r) for r in new_u1_uv_rows]
    T = [[Fraction(1 if i == j else 0) for j in range(dt)] for i in range(dt)]

    if orthogonalize and dt > 1:
        for i in range(dt):
            for j in range(i):
                denom = bilinear_inner_q(rows[j], rows[j], uv_coroot_metric)
                if denom <= 0:
                    raise ValueError("Degenerate U(1) generator with non-positive Killing norm.")
                coeff = bilinear_inner_q(rows[i], rows[j], uv_coroot_metric) / denom
                if coeff != 0:
                    rows[i] = [rows[i][c] - coeff * rows[j][c] for c in range(len(rows[i]))]
                    T[i] = [T[i][c] - coeff * T[j][c] for c in range(dt)]

    # Verify every U(1) generator (including dt==1 and the final row) has positive Killing norm
    for i in range(dt):
        if bilinear_inner_q(rows[i], rows[i], uv_coroot_metric) <= 0:
            raise ValueError(
                f"Degenerate or linearly dependent U(1) generator at index {i} (non-positive Killing norm)."
            )

    if scale_factors is not None:
        if len(scale_factors) != dt:
            raise ValueError(f"Expected {dt} u1_scale_factors, got {len(scale_factors)}.")
        scales = list(scale_factors)
    elif normalize_primitive:
        scales = [primitive_integer_scale(r) for r in rows]
    else:
        scales = [Fraction(1, 1) for _ in range(dt)]

    for i, s in enumerate(scales):
        if s == 0:
            raise ValueError("U(1) scale factor cannot be zero.")
        if s != 1:
            rows[i] = [x * s for x in rows[i]]
            T[i] = [x * s for x in T[i]]

    return rows, T

def build_lifted_step_matrix(
    active_factors: Sequence[tuple[str, int]],
    target_factor_index: int,
    existing_u1_dim: int,
    local_proj_k: Sequence[Sequence[Fraction]],
    local_proj_u1: Sequence[Sequence[Fraction]],
) -> list[list[Fraction]]:
    """
    Lift a local (r_K + dt) x r_a projection matrix for factor `target_factor_index`
    into a block matrix P_hat of shape (R_new + t_new) x (R_old + t_old).
    Row order: [left spectators, broken-factor children, right spectators,
                existing U(1)s, newly spawned U(1)s].
    """
    r_old = sum(rk for _, rk in active_factors)
    off = sum(rk for _, rk in active_factors[:target_factor_index])
    r_a = active_factors[target_factor_index][1]
    r_k = len(local_proj_k)
    dt = len(local_proj_u1)
    total_cols = r_old + existing_u1_dim

    def _zero_row() -> list[Fraction]:
        return [Fraction(0)] * total_cols

    rows: list[list[Fraction]] = []
    # 1. Left spectator simple factors
    for c in range(off):
        row = _zero_row()
        row[c] = Fraction(1)
        rows.append(row)
    # 2. Child simple factors of target_factor_index
    for r in range(r_k):
        row = _zero_row()
        for c in range(r_a):
            row[off + c] = local_proj_k[r][c]
        rows.append(row)
    # 3. Right spectator simple factors
    for c in range(off + r_a, r_old):
        row = _zero_row()
        row[c] = Fraction(1)
        rows.append(row)
    # 4. Existing U(1) factors (spectators)
    for u in range(existing_u1_dim):
        row = _zero_row()
        row[r_old + u] = Fraction(1)
        rows.append(row)
    # 5. Newly spawned U(1) factors
    for u in range(dt):
        row = _zero_row()
        for c in range(r_a):
            row[off + c] = local_proj_u1[u][c]
        rows.append(row)

    return rows

def compose_branching_terms(
    prev_terms: Sequence[BranchingTerm],
    target_factor_index: int,
    step_branching_map: dict[tuple[int, ...], list[BranchingTerm]],
    u1_transform_T: Sequence[Sequence[Fraction]],
) -> list[BranchingTerm]:
    """Inductively branch `prev_terms` on `target_factor_index` and merge duplicates."""
    merged: dict[
        tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...]],
        tuple[tuple[int, ...], int],
    ] = {}
    a = target_factor_index

    for term in prev_terms:
        w_a = term.factor_weights[a]
        for child in step_branching_map[w_a]:
            new_fw = term.factor_weights[:a] + child.factor_weights + term.factor_weights[a + 1 :]
            new_fd = term.factor_dims[:a] + child.factor_dims + term.factor_dims[a + 1 :]
            q_new_transformed = (
                tuple(matvec_q(u1_transform_T, child.u1_charges))
                if u1_transform_T
                else ()
            )
            new_q = term.u1_charges + q_new_transformed
            key = (new_fw, new_q)
            add_mult = term.multiplicity * child.multiplicity
            if key in merged:
                prev_fd, prev_m = merged[key]
                merged[key] = (prev_fd, prev_m + add_mult)
            else:
                merged[key] = (new_fd, add_mult)

    return [
        BranchingTerm(
            factor_weights=fw,
            factor_dims=fd,
            u1_charges=q,
            multiplicity=mult,
        )
        for (fw, q), (fd, mult) in sorted(merged.items())
    ]

def compare_multi_u1_branching_rule(
    expected_rule: ReductiveBranchingRule,
    actual_terms: Sequence[BranchingTerm],
    *,
    u1_matching: Literal["exact", "up_to_diagonal_scale", "up_to_gl_basis", "ignore_u1"] = "up_to_diagonal_scale",
    simple_factors: Sequence[tuple[str, int]] = (),
    allow_d_spinor_automorphism: bool = True,
) -> dict[str, Any] | None:
    """Single-rule convenience wrapper around ``compare_branching_rules_global``."""
    diffs = compare_branching_rules_global(
        [expected_rule],
        {tuple(expected_rule.parent_irrep): list(actual_terms)},
        u1_matching=u1_matching,
        simple_factors=simple_factors,
        allow_d_spinor_automorphism=allow_d_spinor_automorphism,
    )
    return diffs[0] if diffs else None
