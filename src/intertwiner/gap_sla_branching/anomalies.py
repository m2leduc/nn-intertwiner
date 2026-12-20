from __future__ import annotations

import re
from collections.abc import Sequence
from fractions import Fraction

from .models import AnomalyReport, BranchingTerm

# =============================================================================
# 2. Exact Rational Linear Algebra & 5-Channel 4D Anomaly Engine
# =============================================================================

_SIMPLE_TYPE_RE = re.compile(r"^\s*([A-Ga-g])\s*(\d+)\s*$")
_VALID_SIMPLE_FAMILIES = frozenset({"A", "B", "C", "D", "E", "F", "G"})
MAX_CLASSICAL_CARTAN_RANK = 64


def validate_simple_cartan(
    family: str,
    rank: int,
    *,
    max_rank: int | None = MAX_CLASSICAL_CARTAN_RANK,
) -> tuple[str, int]:
    """Validate simple Cartan family in {A..G} and its mathematical rank domain."""
    if not isinstance(family, str):
        raise ValueError(f"Cartan family must be a string, got {type(family).__name__}.")
    fam = family.strip().upper()
    if fam not in _VALID_SIMPLE_FAMILIES:
        raise ValueError(
            f"Invalid simple Cartan family {family!r}; expected one of A, B, C, D, E, F, G."
        )
    if not isinstance(rank, int) or isinstance(rank, bool):
        raise ValueError(f"Cartan rank must be an integer, got {rank!r}.")
    if fam == "A" and rank < 1:
        raise ValueError(f"Invalid rank for A{rank}: expected rank >= 1.")
    if fam == "B" and rank < 1:
        raise ValueError(f"Invalid rank for B{rank}: expected rank >= 1.")
    if fam == "C" and rank < 1:
        raise ValueError(f"Invalid rank for C{rank}: expected rank >= 1.")
    if fam == "D" and rank < 3:
        raise ValueError(
            f"Invalid simple Cartan type D{rank}: D1 is abelian and D2 = A1 + A1 is not simple; "
            "expected rank >= 3."
        )
    if fam in {"A", "B", "C", "D"} and max_rank is not None and rank > max_rank:
        raise ValueError(
            f"Classical Cartan rank for {fam}{rank} exceeds safety cap {max_rank}."
        )
    if fam == "E" and rank not in {6, 7, 8}:
        raise ValueError(f"Invalid rank for E{rank}: expected 6, 7, or 8.")
    if fam == "F" and rank != 4:
        raise ValueError(f"Invalid rank for F{rank}: expected F4.")
    if fam == "G" and rank != 2:
        raise ValueError(f"Invalid rank for G{rank}: expected G2.")
    return fam, rank

def parse_simple_cartan(cartan_str: str) -> tuple[str, int]:
    m = _SIMPLE_TYPE_RE.match(cartan_str)
    if not m:
        raise ValueError(f"Expected simple Cartan type (e.g. 'E6', 'A4'), got {cartan_str!r}.")
    return validate_simple_cartan(m.group(1), int(m.group(2)))

def simple_algebra_dim(family: str, rank: int) -> int:
    fam, rk = validate_simple_cartan(family, rank)
    if fam == "A":
        return rk * (rk + 2)
    if fam in {"B", "C"}:
        return rk * (2 * rk + 1)
    if fam == "D":
        return rk * (2 * rk - 1)
    exceptional = {("E", 6): 78, ("E", 7): 133, ("E", 8): 248, ("F", 4): 52, ("G", 2): 14}
    return exceptional[(fam, rk)]

def invert_rational_matrix(mat: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    """Exact Gauss-Jordan inverse over Q."""
    n = len(mat)
    aug = [
        [Fraction(mat[r][c]) for c in range(n)]
        + [Fraction(1 if r == c else 0) for c in range(n)]
        for r in range(n)
    ]
    for col in range(n):
        piv = next((r for r in range(col, n) if aug[r][col] != 0), None)
        if piv is None:
            raise ValueError("Singular rational matrix encountered.")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        scale = aug[col][col]
        aug[col] = [x / scale for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]

def fundamental_weight_gram_matrix(
    simple_root_bilinear_mat: Sequence[Sequence[Fraction]],
) -> list[list[Fraction]]:
    """
    Build exact fundamental-weight Gram matrix G_{ij} = (omega_i, omega_j)
    normalized so long roots have squared length (theta, theta) = 2:
        G = D * B_norm^{-1} * D,   D_ii = B_norm[i][i] / 2.
    Convention-independent across all A, B, C, D, E, F, G types.
    """
    r = len(simple_root_bilinear_mat)
    max_sq = max(Fraction(simple_root_bilinear_mat[i][i]) for i in range(r))
    scale = Fraction(2, 1) / max_sq
    b_norm = [
        [Fraction(simple_root_bilinear_mat[i][j]) * scale for j in range(r)]
        for i in range(r)
    ]
    b_inv = invert_rational_matrix(b_norm)
    diag_half = [b_norm[i][i] / 2 for i in range(r)]
    return [
        [diag_half[i] * b_inv[i][j] * diag_half[j] for j in range(r)]
        for i in range(r)
    ]

def exact_dynkin_index(
    family: str,
    rank: int,
    dynkin_labels: Sequence[int],
    rep_dim: int,
    weight_gram: Sequence[Sequence[Fraction]],
) -> Fraction:
    """
    Exact Dynkin index T(R) normalized to T(fundamental of SU(N)) = 1/2:
        T(lambda) = (dim(lambda) / dim(g)) * (lambda, lambda + 2*rho) / 2.
    """
    if all(x == 0 for x in dynkin_labels):
        return Fraction(0, 1)
    r = len(dynkin_labels)
    lam = [Fraction(x) for x in dynkin_labels]
    lam_plus_2rho = [Fraction(x + 2) for x in dynkin_labels]
    c2 = Fraction(0, 1)
    for i in range(r):
        if lam[i] == 0:
            continue
        row_dot = sum(weight_gram[i][j] * lam_plus_2rho[j] for j in range(r))
        c2 += lam[i] * row_dot
    return Fraction(rep_dim, simple_algebra_dim(family, rank)) * (c2 / 2)

def exact_cubic_anomaly_su_n(dynkin_labels: Sequence[int], rep_dim: int) -> Fraction:
    """
    Exact O(N) Okubo / Banks-Georgi cubic anomaly A(lambda) for A_n = SU(N),
    N = n + 1 >= 3, normalized to A(fundamental) = +1, A(anti-fundamental) = -1:
        A(lambda) = (2 N * dim(lambda)) / ((N^2 - 1)(N^2 - 4)) * sum_i (l_i - l_bar)^3
    where l_i = sum_{k=i}^{N-1} lambda_k + (N - i) for i = 1..N (l_N = 0).
    """
    n = len(dynkin_labels)
    N = n + 1
    if N < 3 or all(x == 0 for x in dynkin_labels):
        return Fraction(0, 1)

    # Partition row lengths p_1 >= ... >= p_N = 0
    p = [0] * N
    running = 0
    for i in range(n - 1, -1, -1):
        running += dynkin_labels[i]
        p[i] = running

    l_vals = [Fraction(p[i] + (N - 1 - i)) for i in range(N)]
    l_bar = sum(l_vals, Fraction(0)) / N
    s3 = sum((x - l_bar) ** 3 for x in l_vals)
    denom = Fraction((N * N - 1) * (N * N - 4), 2 * N)
    return (Fraction(rep_dim) * s3) / denom

def _has_cubic_nonabelian_anomaly(fam: str, rk: int) -> bool:
    """Only A_n (n >= 2) and D_3 (= A_3 = SU(4)) have a non-trivial 4D cubic gauge anomaly."""
    return (fam == "A" and rk >= 2) or (fam == "D" and rk == 3)

def _has_witten_z2_anomaly(fam: str, rk: int) -> bool:
    """
    4D Witten Z2 global anomaly (pi_4(G) = Z2) occurs for Sp(2n):
      A1 = SU(2) = Sp(2), B1 = SU(2), B2 = Spin(5) = Sp(4), and C_n = Sp(2n).
    """
    return (fam == "A" and rk == 1) or (fam == "B" and rk in {1, 2}) or fam == "C"

def compute_reductive_anomalies(
    simple_factors: Sequence[tuple[str, int]],
    factor_weight_grams: Sequence[Sequence[Sequence[Fraction]]],
    n_u1: int,
    spectrum_terms: Sequence[BranchingTerm],
) -> AnomalyReport:
    """Evaluate all 5 exact 4D anomaly channels on a branched chiral spectrum."""
    factor_labels = [f"{fam}{rk}_{idx}" for idx, (fam, rk) in enumerate(simple_factors)]

    cubic_na: dict[str, Fraction] = {}
    mixed_gu1: dict[str, Fraction] = {}
    cubic_u1: dict[str, Fraction] = {}
    grav_u1: dict[str, Fraction] = {}
    witten_raw: dict[str, int] = {}

    for a, (fam, rk) in enumerate(simple_factors):
        lbl = factor_labels[a]
        if _has_cubic_nonabelian_anomaly(fam, rk):
            cubic_na[f"[{lbl}]^3"] = Fraction(0)
        for u in range(n_u1):
            mixed_gu1[f"[{lbl}]^2 U1_{u}"] = Fraction(0)
        if _has_witten_z2_anomaly(fam, rk):
            witten_raw[lbl] = 0

    for u in range(n_u1):
        grav_u1[f"[Grav]^2 U1_{u}"] = Fraction(0)
    for u1 in range(n_u1):
        for u2 in range(u1, n_u1):
            for u3 in range(u2, n_u1):
                cubic_u1[f"U1_{u1}*U1_{u2}*U1_{u3}"] = Fraction(0)

    if n_u1 < 0:
        raise ValueError(f"n_u1 must be non-negative, got {n_u1}.")
    n_factors = len(simple_factors)
    if len(factor_weight_grams) != n_factors:
        raise ValueError(
            f"factor_weight_grams length ({len(factor_weight_grams)}) must match "
            f"simple_factors length ({n_factors})."
        )

    for term in spectrum_terms:
        if len(term.factor_weights) != n_factors or len(term.factor_dims) != n_factors:
            raise ValueError(
                f"BranchingTerm factor count mismatch: expected {n_factors} simple factors, "
                f"got {len(term.factor_weights)} weights and {len(term.factor_dims)} dims."
            )
        if len(term.u1_charges) != n_u1:
            raise ValueError(
                f"BranchingTerm U(1) charge length mismatch: expected {n_u1}, "
                f"got {len(term.u1_charges)}."
            )
        if any(d <= 0 for d in term.factor_dims):
            raise ValueError(
                f"BranchingTerm factor_dims must all be positive, got {term.factor_dims}."
            )
        mult = term.multiplicity
        tot_dim = term.total_dim

        for a, (fam, rk) in enumerate(simple_factors):
            lbl = factor_labels[a]
            w_a = term.factor_weights[a]
            dim_a = term.factor_dims[a]
            other_dim, rem = divmod(tot_dim, dim_a)
            if rem != 0:
                raise ValueError(
                    f"BranchingTerm total_dim={tot_dim} is not evenly divisible by "
                    f"factor_dims[{a}]={dim_a}."
                )

            # 1. Pure non-abelian cubic [G_a]^3 (A_{n>=2} and D_3 = A_3)
            if fam == "A" and rk >= 2:
                a3 = exact_cubic_anomaly_su_n(w_a, dim_a)
                cubic_na[f"[{lbl}]^3"] += mult * other_dim * a3
            elif fam == "D" and rk == 3:
                # Bourbaki D_3 -> A_3 isomorphism: (w1_vec, w2_spin, w3_cospin) -> (w2, w1, w3)
                a3 = exact_cubic_anomaly_su_n((w_a[1], w_a[0], w_a[2]), dim_a)
                cubic_na[f"[{lbl}]^3"] += mult * other_dim * a3

            # 2. Mixed [G_a]^2 U(1)_u and 5. Witten Z2 parity (A1 / B1 / B2 / C_n)
            t_idx = exact_dynkin_index(fam, rk, w_a, dim_a, factor_weight_grams[a])
            for u in range(n_u1):
                mixed_gu1[f"[{lbl}]^2 U1_{u}"] += mult * other_dim * t_idx * term.u1_charges[u]

            if _has_witten_z2_anomaly(fam, rk):
                two_t = 2 * t_idx
                if two_t.denominator != 1:
                    raise ValueError(f"Expected integer 2*T(R) for {fam}{rk}, got {two_t}")
                witten_raw[lbl] = (witten_raw[lbl] + mult * other_dim * int(two_t)) % 2

        # 3. Pure & mixed U(1)^3
        for u1 in range(n_u1):
            q1 = term.u1_charges[u1]
            # 4. Mixed gravitational [Grav]^2 U(1)_u1
            grav_u1[f"[Grav]^2 U1_{u1}"] += mult * tot_dim * q1
            for u2 in range(u1, n_u1):
                q12 = q1 * term.u1_charges[u2]
                for u3 in range(u2, n_u1):
                    cubic_u1[f"U1_{u1}*U1_{u2}*U1_{u3}"] += mult * tot_dim * q12 * term.u1_charges[u3]

    all_local = (
        all(v == 0 for v in cubic_na.values())
        and all(v == 0 for v in mixed_gu1.values())
        and all(v == 0 for v in cubic_u1.values())
        and all(v == 0 for v in grav_u1.values())
    )
    all_global = all(v == 0 for v in witten_raw.values())

    return AnomalyReport(
        cubic_nonabelian=cubic_na,
        mixed_gauge_u1=mixed_gu1,
        cubic_u1=cubic_u1,
        mixed_grav_u1=grav_u1,
        witten_z2_by_factor=witten_raw,
        all_local_vanish=all_local,
        all_global_vanish=all_global,
    )
