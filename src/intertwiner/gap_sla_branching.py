from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from intertwiner.gap_lie_verifier import (
    ExactRational,
    VerificationCertificate,
    canonicalize_cartan_spec,
    validate_and_escape_gap_path,
)

# =============================================================================
# 1. Extended Blackboard Models for Coset Embeddings, Branching & Anomalies
# =============================================================================

class CosetEmbeddingSpec(BaseModel):
    """
    Specifies how H = K (+) u(1)^t embeds inside a simple Lie algebra G.
      - mode="regular_levi": Omit 1-based Bourbaki simple root(s) of G to form
        the Levi subalgebra K and its commuting Cartan u(1)^t centralizer
        (e.g., E6 omit [6] -> D5 x U(1); A4 omit [3] -> A2 x A1 x U(1)).
      - mode="sla_database": Look up K in SLA's LieAlgebraAndSubalgebras(G)
        database by subgroup_cartan (and optional sla_subalg_index or
        expected_embedding_indices), covering equal-rank maximal and special
        S-subalgebras (e.g., E8 -> E6 x A2, D5 -> A3 x A1 x A1, E6 -> F4).
    """
    mode: Literal["regular_levi", "sla_database"] = "regular_levi"
    omit_bourbaki_roots: list[int] = Field(default_factory=list)
    sla_subalg_index: int | None = None
    expected_embedding_indices: list[ExactRational] | None = None

class ReductiveIrrep(BaseModel):
    """Canonical Bourbaki Dynkin labels for K plus exact rational u(1)^t charges."""
    dynkin_labels: list[int]
    u1_charges: list[ExactRational] = Field(default_factory=list)

    @field_validator("dynkin_labels")
    @classmethod
    def _validate_nonneg_dynkin(cls, value: list[int]) -> list[int]:
        if any(x < 0 for x in value):
            raise ValueError(f"Dynkin labels must be non-negative, got {value}.")
        return value

class ReductiveBranchingRule(BaseModel):
    """Expected decomposition of one parent G-irrep under H = K (+) u(1)^t."""
    parent_irrep: list[int]  # Bourbaki Dynkin labels of G
    children: list[tuple[ReductiveIrrep, int]]  # (child_irrep, multiplicity)

    @field_validator("parent_irrep")
    @classmethod
    def _validate_nonneg_parent(cls, value: list[int]) -> list[int]:
        if any(x < 0 for x in value):
            raise ValueError(f"Parent Dynkin labels must be non-negative, got {value}.")
        return value

    @field_validator("children")
    @classmethod
    def _validate_positive_multiplicities(
        cls, value: list[tuple[ReductiveIrrep, int]]
    ) -> list[tuple[ReductiveIrrep, int]]:
        for idx, (_child, mult) in enumerate(value):
            if mult <= 0:
                raise ValueError(
                    f"Branching rule child at index {idx} has non-positive multiplicity {mult}; "
                    "expected a positive integer."
                )
        return value

class ChiralMultiplet(BaseModel):
    """Left-handed Weyl fermion multiplet in parent G to test for H-anomalies."""
    parent_irrep: list[int]
    multiplicity: int = 1

    @field_validator("parent_irrep")
    @classmethod
    def _validate_nonneg_parent(cls, value: list[int]) -> list[int]:
        if any(x < 0 for x in value):
            raise ValueError(f"Parent Dynkin labels must be non-negative, got {value}.")
        return value

    @field_validator("multiplicity")
    @classmethod
    def _validate_positive_multiplicity(cls, value: int) -> int:
        if value <= 0:
            raise ValueError(
                f"ChiralMultiplet multiplicity must be positive, got {value}."
            )
        return value

class CosetAlgebraicSpec(BaseModel):
    """AlgebraicSpec slice verified by GAP SLA branching + anomaly gates."""
    canonical_hash: str
    cartan_type: str               # Parent simple algebra G, e.g., "E6", "A4"
    subgroup_cartan: str           # Target reductive H, e.g., "D5 + U1", "A2 + A1 + U1"
    embedding: CosetEmbeddingSpec
    branching_rules: list[ReductiveBranchingRule] = Field(default_factory=list)
    chiral_spectrum: list[ChiralMultiplet] = Field(default_factory=list)
    anomaly_cubic_gauge: ExactRational = Field(default_factory=lambda: ExactRational(p=0, q=1))
    anomaly_mixed_grav: ExactRational = Field(default_factory=lambda: ExactRational(p=0, q=1))
    witten_su2_parity: Literal[0, 1] = 0

# =============================================================================
# 2. Exact Rational Linear Algebra & 5-Channel 4D Anomaly Engine
# =============================================================================

_SIMPLE_TYPE_RE = re.compile(r"^\s*([A-Ga-g])\s*(\d+)\s*$")
_VALID_SIMPLE_FAMILIES = frozenset({"A", "B", "C", "D", "E", "F", "G"})

def validate_simple_cartan(family: str, rank: int) -> tuple[str, int]:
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

@dataclass(frozen=True)
class BranchingTerm:
    factor_weights: tuple[tuple[int, ...], ...]   # One Bourbaki Dynkin tuple per simple factor of K
    factor_dims: tuple[int, ...]                  # Exact dim of each simple factor irrep
    u1_charges: tuple[Fraction, ...]              # Exact rational eigenvalues of cc
    multiplicity: int

    @property
    def flat_dynkin(self) -> tuple[int, ...]:
        return tuple(x for w in self.factor_weights for x in w)

    @property
    def total_dim(self) -> int:
        d = 1
        for x in self.factor_dims:
            d *= x
        return d

@dataclass(frozen=True)
class AnomalyReport:
    cubic_nonabelian: dict[str, Fraction]         # [G_a]^3 (A_{n>=2}, D_3 = A_3)
    mixed_gauge_u1: dict[str, Fraction]           # [G_a]^2 U(1)_alpha
    cubic_u1: dict[str, Fraction]                 # U(1)_a U(1)_b U(1)_c
    mixed_grav_u1: dict[str, Fraction]            # [Grav]^2 U(1)_alpha
    witten_z2_by_factor: dict[str, int]           # mod 2 parity for A1 / B1 / B2 / C_n factors
    all_local_vanish: bool
    all_global_vanish: bool

    def to_witness_dict(self) -> dict[str, Any]:
        return {
            "cubic_nonabelian": {k: str(v) for k, v in self.cubic_nonabelian.items() if v != 0},
            "mixed_gauge_u1": {k: str(v) for k, v in self.mixed_gauge_u1.items() if v != 0},
            "cubic_u1": {k: str(v) for k, v in self.cubic_u1.items() if v != 0},
            "mixed_grav_u1": {k: str(v) for k, v in self.mixed_grav_u1.items() if v != 0},
            "witten_z2_by_factor": {k: v for k, v in self.witten_z2_by_factor.items() if v != 0},
        }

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

    for term in spectrum_terms:
        mult = term.multiplicity
        tot_dim = term.total_dim

        for a, (fam, rk) in enumerate(simple_factors):
            lbl = factor_labels[a]
            w_a = term.factor_weights[a]
            dim_a = term.factor_dims[a]
            other_dim = tot_dim // dim_a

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

# =============================================================================
# 3. Unified GAP SLA Script Generator & Subprocess Driver (Shared with Chain)
# =============================================================================

class GapSlaDefinitiveRejectionError(RuntimeError):
    """Raised when GAP SLA's complete subalgebra database definitively refutes an embedding."""

    def __init__(self, violation: str, detail: dict[str, Any] | None = None) -> None:
        self.violation = violation
        self.detail = dict(detail or {})
        super().__init__(f"GAP SLA definitive rejection: {violation}")

def _canonical_factor_index_pairs(
    simple_factors: Sequence[tuple[str, int]],
    indices: Sequence[Fraction],
) -> list[tuple[str, Fraction]]:
    """Return sorted (canonical_factor_str, dynkin_index) pairs for order-safe comparison."""
    pairs: list[tuple[str, Fraction]] = []
    for (fam, rk), idx_val in zip(simple_factors, indices, strict=True):
        if fam in {"B", "C"} and rk == 1:
            label = "A1"
        elif fam == "C" and rk == 2:
            label = "B2"
        elif fam == "D" and rk == 3:
            label = "A3"
        else:
            label = f"{fam}{rk}"
        pairs.append((label, idx_val))
    pairs.sort(key=lambda item: (item[0], item[1]))
    return pairs


@dataclass(frozen=True)
class StepGapResult:
    """Canonical Bourbaki-ordered GAP SLA output for a single symmetry-breaking step."""
    parent_type: str
    parent_bilinear_mat: list[list[Fraction]]
    parent_dims_by_hw: dict[tuple[int, ...], int]
    subgroup_semisimple_type_raw: str
    child_simple_factors: tuple[tuple[str, int], ...]
    child_u1_dim: int
    dynkin_embedding_indices: tuple[Fraction, ...]
    local_projection_matrix: list[list[Fraction]]  # (rank(K) + dt) x rank(L)
    child_bilinear_mats: tuple[list[list[Fraction]], ...]
    branching_by_parent_hw: dict[tuple[int, ...], list[BranchingTerm]]
    raw_json: str
    gap_script: str

@dataclass(frozen=True)
class SlaBranchingAnalysis:
    parent_type: str
    subgroup_semisimple_type_raw: str
    simple_factors: tuple[tuple[str, int], ...]
    u1_dim: int
    dynkin_embedding_indices: tuple[Fraction, ...]
    projection_matrix_bourbaki: list[list[Fraction]]  # (rank(K) + t) x rank(G)
    factor_bilinear_mats: tuple[list[list[Fraction]], ...]
    branching_by_parent_hw: dict[tuple[int, ...], list[BranchingTerm]]
    raw_json: str
    gap_script: str

def _canonicalize_step_factor_order(
    child_factors: tuple[tuple[str, int], ...],
    dynkin_indices: tuple[Fraction, ...],
    proj_mat: list[list[Fraction]],
    child_b_mats: tuple[list[list[Fraction]], ...],
    branching_map: dict[tuple[int, ...], list[BranchingTerm]],
) -> tuple[
    tuple[tuple[str, int], ...],
    tuple[Fraction, ...],
    list[list[Fraction]],
    tuple[list[list[Fraction]], ...],
    dict[tuple[int, ...], list[BranchingTerm]],
]:
    """
    Sort child simple factors deterministically by (-rank, family) (larger rank
    first, e.g. A2 before A1, A3 before A1, E6 before A2), permuting Dynkin
    embedding indices, projection rows, bilinear blocks, and branching terms
    consistently.
    """
    n_factors = len(child_factors)
    if n_factors <= 1:
        return child_factors, dynkin_indices, proj_mat, child_b_mats, branching_map

    # Compute row slices of proj_mat for each semisimple factor before sorting
    offsets: list[tuple[int, int]] = []
    cur = 0
    for _fam, rk in child_factors:
        offsets.append((cur, cur + rk))
        cur += rk
    rk_total = cur

    # Tie-break identical factor types deterministically by descending parent Bourbaki projection rows
    def _factor_sort_key(idx: int) -> tuple[int, str, tuple[tuple[Fraction, ...], ...], int]:
        lo, hi = offsets[idx]
        neg_rows = tuple(tuple(-x for x in row) for row in proj_mat[lo:hi])
        return (-child_factors[idx][1], child_factors[idx][0], neg_rows, idx)

    perm = sorted(range(n_factors), key=_factor_sort_key)
    if perm == list(range(n_factors)):
        return child_factors, dynkin_indices, proj_mat, child_b_mats, branching_map

    new_factors = tuple(child_factors[i] for i in perm)
    new_d_idx = (
        tuple(dynkin_indices[i] for i in perm)
        if len(dynkin_indices) == n_factors
        else dynkin_indices
    )
    new_b_mats = tuple(child_b_mats[i] for i in perm)
    new_proj: list[list[Fraction]] = []
    for i in perm:
        lo, hi = offsets[i]
        new_proj.extend(proj_mat[lo:hi])
    new_proj.extend(proj_mat[rk_total:])  # Preserve U(1) rows at the bottom

    new_branching: dict[tuple[int, ...], list[BranchingTerm]] = {}
    for p_hw, terms in branching_map.items():
        new_branching[p_hw] = [
            BranchingTerm(
                factor_weights=tuple(t.factor_weights[i] for i in perm),
                factor_dims=tuple(t.factor_dims[i] for i in perm),
                u1_charges=t.u1_charges,
                multiplicity=t.multiplicity,
            )
            for t in terms
        ]

    return new_factors, new_d_idx, new_proj, new_b_mats, new_branching

def build_gap_sla_step_script(
    parent_family: str,
    parent_rank: int,
    embedding: CosetEmbeddingSpec,
    target_semisimple_factors: tuple[str, ...],
    parent_hws_bourbaki: Sequence[Sequence[int]],
    out_json_path: str,
) -> str:
    """
    Build a batch GAP SLA script for one symmetry-breaking step.
    Validates and sanitizes all interpolated arguments to prevent GAP script
    injection, enforces Cartan alignment via SetCartanSubalgebra(K, H_K) in
    regular_levi mode, disambiguates sla_database matches by Dynkin embedding
    indices, resolves ProjectionMatrix(L, K) orientation via coroots P_coroot
    (handling equal-rank embeddings), and canonically orders D_n (n >= 4)
    spinor fork nodes.
    """
    fam, rk = validate_simple_cartan(parent_family, parent_rank)
    parent_code = f"{fam}{rk}"
    escaped_path = validate_and_escape_gap_path(out_json_path)

    # Validate & canonicalize target_semisimple_factors (C2->B2, D3->A3, B1/C1->A1)
    # in (-rank, family) order matching _canonicalize_step_factor_order.
    parsed_targets: list[tuple[str, int]] = []
    for tok in target_semisimple_factors:
        tfam, trk = parse_simple_cartan(tok)
        if tfam in {"B", "C"} and trk == 1:
            tfam, trk = "A", 1
        elif tfam == "C" and trk == 2:
            tfam, trk = "B", 2
        elif tfam == "D" and trk == 3:
            tfam, trk = "A", 3
        parsed_targets.append((tfam, trk))
    parsed_targets.sort(key=lambda t: (-t[1], t[0]))
    validated_targets = [f"{tf}{tr}" for tf, tr in parsed_targets]

    # Validate parent highest weights strictly (no silent truncation)
    unique_hws: list[tuple[int, ...]] = []
    seen_hws: set[tuple[int, ...]] = set()
    for hw in parent_hws_bourbaki:
        if len(hw) != rk:
            raise ValueError(
                f"Parent highest weight {list(hw)} has length {len(hw)}, "
                f"expected rank {rk} for {parent_code}."
            )
        hw_tup = tuple(int(x) for x in hw)
        if any(x < 0 for x in hw_tup):
            raise ValueError(
                f"Parent highest weight {list(hw_tup)} contains negative Dynkin labels."
            )
        if hw_tup not in seen_hws:
            seen_hws.add(hw_tup)
            unique_hws.append(hw_tup)
    unique_hws.sort()

    lines: list[str] = [
        'if LoadPackage("sla") <> true then',
        '  Error("GAP SLA package is not installed or failed to load.");',
        "fi;;",
        f'out := OutputTextFile("{escaped_path}", false);;',
        "SetPrintFormattingStatus(out, false);;",
        "WriteRat := function(stream, r)",
        '  AppendTo(stream, "[", NumeratorRat(r), ",", DenominatorRat(r), "]");',
        "end;;",
        "CorootMetricMat := function(B)",
        "  local n, max_sq;",
        "  n := Length(B);",
        "  max_sq := Maximum(List([1..n], k -> B[k][k]));",
        "  return List([1..n], r -> List([1..n], c -> 2 * max_sq * B[r][c] / (B[r][r] * B[c][c])));",
        "end;;",
    ]

    if embedding.mode == "regular_levi":
        omit_ints: list[int] = []
        for r_idx in embedding.omit_bourbaki_roots:
            ri = int(r_idx)
            if not (1 <= ri <= rk):
                raise ValueError(
                    f"omit_bourbaki_roots entry {ri} out of range 1..{rk} for {parent_code}."
                )
            omit_ints.append(ri)
        if len(set(omit_ints)) >= rk:
            raise ValueError(
                f"Cannot omit all {rk} simple roots of {parent_code} in regular_levi mode."
            )
        omit_list = ", ".join(str(i) for i in omit_ints)
        lines.extend([
            f'L := SimpleLieAlgebra("{fam}", {rk}, Rationals);;',
            "R_L := RootSystem(L);;",
            "ct_L := CartanType(CartanMatrix(R_L));;",
            "enum_L := Concatenation(ct_L.enumeration);;",
            "cg_L := CanonicalGenerators(R_L);;",
            "H_L := CartanSubalgebra(L);;",
            f"omit_b := [{omit_list}];;",
            f"keep_b := Filtered([1..{rk}], i -> not (i in omit_b));;",
            "keep_gap := List(keep_b, b -> enum_L[b]);;",
            "gens_K := Concatenation(List(keep_gap, i -> cg_L[1][i]), List(keep_gap, i -> cg_L[2][i]));;",
            "K := Subalgebra(L, gens_K);;",
            "H_K := Subalgebra(K, List(keep_gap, i -> cg_L[3][i]));;",
            "SetCartanSubalgebra(K, H_K);;",
            "h_basis_L := Basis(H_L, cg_L[3]);;",
            "B_L := BilinearFormMat(R_L);;",
            "G_coroot_L := CorootMetricMat(B_L);;",
        ])
    else:
        if (fam in {"B", "C"} and rk == 1) or (fam == "C" and rk == 2) or (fam == "D" and rk == 3):
            canon_hint = "A1" if rk == 1 else ("B2" if fam == "C" else "A3")
            raise ValueError(
                f"sla_database mode requires canonical SLA parent type {canon_hint!r} "
                f"instead of alias {parent_code!r} to preserve Bourbaki highest-weight ordering."
            )
        lines.extend([
            f'db := LieAlgebraAndSubalgebras("{parent_code}");;',
            "L := db.liealg;;",
            "R_L := RootSystem(L);;",
            "ct_L := CartanType(CartanMatrix(R_L));;",
            "enum_L := Concatenation(ct_L.enumeration);;",
            "cg_L := CanonicalGenerators(R_L);;",
            "H_L := CartanSubalgebra(L);;",
            "h_basis_L := Basis(H_L, cg_L[3]);;",
            "B_L := BilinearFormMat(R_L);;",
            "G_coroot_L := CorootMetricMat(B_L);;",
        ])
        if embedding.sla_subalg_index is not None:
            idx = int(embedding.sla_subalg_index)
            if idx < 1:
                raise ValueError(f"sla_subalg_index must be >= 1, got {idx}.")
            lines.append(f"K := db.subalgs[{idx}];;")
        else:
            target_tokens = ", ".join(f'"{t}"' for t in validated_targets)
            lines.extend([
                "CanonFactor := function(t)",
                '  if t[1] = "B" and t[2] = 1 then return "A1"; fi;',
                '  if t[1] = "C" and t[2] = 1 then return "A1"; fi;',
                '  if t[1] = "C" and t[2] = 2 then return "B2"; fi;',
                '  if t[1] = "D" and t[2] = 3 then return "A3"; fi;',
                "  return Concatenation(t[1], String(t[2]));",
                "end;;",
                f"want_factors := [{target_tokens}];;",
                "Sort(want_factors);;",
                "matches := [];;",
                "for cand in db.subalgs do",
                "  if Dimension(cand) > 0 then",
                "    ct_c := CartanType(CartanMatrix(RootSystem(cand)));;",
                "    got_f := [];;",
                "    for tf in ct_c.types do",
                '      if tf[1] = "D" and tf[2] = 2 then Append(got_f, ["A1", "A1"]);',
                "      else Add(got_f, CanonFactor(tf)); fi;",
                "    od;",
                "    Sort(got_f);;",
                "    if got_f = want_factors then Add(matches, cand); fi;",
                "  fi;",
                "od;;",
                "if Length(matches) = 0 then",
                '  AppendTo(out, "{\\"ok\\":false,\\"error\\":\\"SUBALGEBRA_NOT_FOUND_IN_SLA_DB\\"}");',
                "  CloseStream(out);; QuitGap(0);",
                "fi;;",
            ])
            if embedding.expected_embedding_indices is not None:
                if len(embedding.expected_embedding_indices) != len(validated_targets):
                    raise ValueError(
                        f"expected_embedding_indices length {len(embedding.expected_embedding_indices)} "
                        f"!= number of target simple factors {len(validated_targets)}."
                    )
                want_pairs = ", ".join(
                    f'["{t}", {x.p}/{x.q}]'
                    for t, x in zip(validated_targets, embedding.expected_embedding_indices, strict=True)
                )
                lines.extend([
                    f"want_pairs := SortedList([{want_pairs}]);;",
                    "idx_matches := [];;",
                    "for cand in matches do",
                    "  R_c := RootSystem(cand);;",
                    "  ct_c := CartanType(CartanMatrix(R_c));;",
                    "  cg_c := CanonicalGenerators(R_c);;",
                    "  B_c := BilinearFormMat(R_c);;",
                    "  P_c := List(cg_c[3], hk -> Coefficients(h_basis_L, hk));;",
                    "  if ForAll(P_c, row -> row <> fail) then",
                    "    got_pairs := [];;",
                    "    for a in [1..Length(ct_c.types)] do",
                    "      en_c := ct_c.enumeration[a];;",
                    "      B_ca := List(en_c, r -> List(en_c, c -> B_c[r][c]));;",
                    "      G_ca := CorootMetricMat(B_ca);;",
                    "      p_c := P_c[en_c[1]];;",
                    "      j_ca := (p_c * (G_coroot_L * p_c)) / G_ca[1][1];;",
                    "      Add(got_pairs, [CanonFactor(ct_c.types[a]), j_ca]);;",
                    "    od;;",
                    "    Sort(got_pairs);;",
                    "    if got_pairs = want_pairs then Add(idx_matches, cand); fi;;",
                    "  fi;;",
                    "od;;",
                    "if Length(idx_matches) = 0 then",
                    '  AppendTo(out, "{\\"ok\\":false,\\"error\\":\\"SUBALGEBRA_DYNKIN_INDEX_NOT_FOUND_IN_SLA_DB\\"}");',
                    "  CloseStream(out);; QuitGap(0);",
                    "fi;;",
                    "matches := idx_matches;;",
                ])
            lines.extend([
                "if Length(matches) > 1 then",
                '  AppendTo(out, "{\\"ok\\":false,\\"error\\":\\"AMBIGUOUS_SUBALGEBRA_IN_SLA_DB\\",\\"match_count\\":", Length(matches), "}");',
                "  CloseStream(out);; QuitGap(0);",
                "fi;;",
            ])
            lines.append("K := matches[1];;")

    # Extract K's CartanType, BilinearFormMat, centralizing u(1)^t torus cc,
    # resolve ProjectionMatrix orientation unambiguously via coroots, and
    # canonically orient D_4 triality / D_{n>=5} spinor fork nodes.
    lines.extend([
        "Z_K := Intersection(H_L, LieCentralizer(L, K));;",
        "cc := BasisVectors(Basis(Z_K));;",
        "n_u1 := Length(cc);;",
        "R_K := RootSystem(K);;",
        "ct_K := CartanType(CartanMatrix(R_K));;",
        "enum_K_blocks := List(ct_K.enumeration, ShallowCopy);;",
        "rk_K := Length(Concatenation(enum_K_blocks));;",
        "cg_K := CanonicalGenerators(R_K);;",
        "B_K := BilinearFormMat(R_K);;",
        "ss_type_K := SemiSimpleType(K);;",
        "if ss_type_K = fail then",
        '  AppendTo(out, "{\\"ok\\":false,\\"error\\":\\"SEMISIMPLE_TYPE_IDENTIFICATION_FAILED\\"}");',
        "  CloseStream(out);; QuitGap(0);",
        "fi;;",
        "P_sla := ProjectionMatrix(L, K);;",
        "P_coroot := List(cg_K[3], hk -> Coefficients(h_basis_L, hk));;",
        "if not ForAll(P_coroot, row -> row <> fail) then",
        '  AppendTo(out, "{\\"ok\\":false,\\"error\\":\\"CARTAN_SUBALGEBRA_NOT_ALIGNED\\"}");',
        "  CloseStream(out);; QuitGap(0);",
        "fi;;",
        "if P_sla = P_coroot then",
        "  P_raw := P_sla;;",
        "elif TransposedMat(P_sla) = P_coroot then",
        "  P_raw := TransposedMat(P_sla);;",
        "else",
        '  AppendTo(out, "{\\"ok\\":false,\\"error\\":\\"PROJECTION_MATRIX_COROOT_MISMATCH\\"}");',
        "  CloseStream(out);; QuitGap(0);",
        "fi;;",
        "# Compute exact per-factor Dynkin embedding indices directly in enum_K_blocks order",
        "d_idx := [];;",
        "for a in [1..Length(enum_K_blocks)] do",
        "  en := enum_K_blocks[a];;",
        "  B_Ka := List(en, r -> List(en, c -> B_K[r][c]));;",
        "  G_Ka := CorootMetricMat(B_Ka);;",
        "  p_row := P_raw[en[1]];;",
        "  Add(d_idx, (p_row * (G_coroot_L * p_row)) / G_Ka[1][1]);;",
        "od;;",
        "# Canonicalize D_4 triality {1, 3, 4} and D_n (n >= 5) spinor fork {n-1, n}",
        "for a in [1..Length(ct_K.types)] do",
        '  if ct_K.types[a][1] = "D" and ct_K.types[a][2] = 4 then',
        "    en_a := enum_K_blocks[a];;",
        "    tri_nodes := [en_a[1], en_a[3], en_a[4]];;",
        "    Sort(tri_nodes, function(u, v)",
        "      return List(enum_L, c_idx -> P_raw[u][c_idx]) > List(enum_L, c_idx -> P_raw[v][c_idx]);",
        "    end);;",
        "    en_a[1] := tri_nodes[1];;",
        "    en_a[3] := tri_nodes[2];;",
        "    en_a[4] := tri_nodes[3];;",
        '  elif ct_K.types[a][1] = "D" and ct_K.types[a][2] >= 5 then',
        "    rk_a := ct_K.types[a][2];;",
        "    en_a := enum_K_blocks[a];;",
        "    row_1 := List(enum_L, c_idx -> P_raw[en_a[rk_a - 1]][c_idx]);;",
        "    row_2 := List(enum_L, c_idx -> P_raw[en_a[rk_a]][c_idx]);;",
        "    if row_1 < row_2 then",
        "      tmp_node := en_a[rk_a - 1];;",
        "      en_a[rk_a - 1] := en_a[rk_a];;",
        "      en_a[rk_a] := tmp_node;;",
        "    fi;;",
        "  fi;;",
        "od;;",
        "enum_K_flat := Concatenation(enum_K_blocks);;",
        "P_bourb := List(enum_K_flat, r_idx -> List(enum_L, c_idx -> P_raw[r_idx][c_idx]));;",
        "for c_elem in cc do",
        "  coords_gap := Coefficients(h_basis_L, c_elem);;",
        "  Add(P_bourb, List(enum_L, c_idx -> coords_gap[c_idx]));;",
        "od;;",
    ])

    hw_literals = ", ".join("[" + ", ".join(str(x) for x in hw) + "]" for hw in unique_hws)
    lines.extend([
        f"req_hws_bourb := [{hw_literals}];;",
        'AppendTo(out, "{\\"ok\\":true");',
        f'AppendTo(out, ",\\"parent_type\\":\\"{parent_code}\\"");',
        'AppendTo(out, ",\\"subgroup_semisimple_type\\":\\"", ss_type_K, "\\"");',
        'AppendTo(out, ",\\"u1_dim\\":", n_u1);',
        # Emit parent Bourbaki BilinearFormMat
        'AppendTo(out, ",\\"parent_bilinear_mat\\":[");',
        "for r in [1..Length(enum_L)] do",
        '  if r > 1 then AppendTo(out, ","); fi;',
        '  AppendTo(out, "[");',
        "  for c in [1..Length(enum_L)] do",
        '    if c > 1 then AppendTo(out, ","); fi;',
        "    WriteRat(out, B_L[enum_L[r]][enum_L[c]]);",
        "  od;",
        '  AppendTo(out, "]");',
        "od;",
        'AppendTo(out, "]");',
        # Emit child simple factors
        'AppendTo(out, ",\\"simple_factors\\":[");',
        "for a in [1..Length(ct_K.types)] do",
        '  if a > 1 then AppendTo(out, ","); fi;',
        '  AppendTo(out, "[\\"", ct_K.types[a][1], "\\",", ct_K.types[a][2], "]");',
        "od;",
        'AppendTo(out, "]");',
        # Emit Dynkin embedding indices
        'AppendTo(out, ",\\"dynkin_indices\\":[");',
        "for i in [1..Length(d_idx)] do",
        '  if i > 1 then AppendTo(out, ","); fi;',
        "  WriteRat(out, d_idx[i]);",
        "od;",
        'AppendTo(out, "]");',
        # Emit Bourbaki-reindexed ProjectionMatrix (semisimple + u(1)^t rows)
        'AppendTo(out, ",\\"projection_matrix\\":[");',
        "for r in [1..Length(P_bourb)] do",
        '  if r > 1 then AppendTo(out, ","); fi;',
        '  AppendTo(out, "[");',
        "  for c in [1..Length(P_bourb[r])] do",
        '    if c > 1 then AppendTo(out, ","); fi;',
        "    WriteRat(out, P_bourb[r][c]);",
        "  od;",
        '  AppendTo(out, "]");',
        "od;",
        'AppendTo(out, "]");',
        # Emit per-factor Bourbaki simple-root BilinearFormMat blocks
        'AppendTo(out, ",\\"factor_bilinear_mats\\":[");',
        "for a in [1..Length(enum_K_blocks)] do",
        '  if a > 1 then AppendTo(out, ","); fi;',
        "  en := enum_K_blocks[a];;",
        '  AppendTo(out, "[");',
        "  for r in [1..Length(en)] do",
        '    if r > 1 then AppendTo(out, ","); fi;',
        '    AppendTo(out, "[");',
        "    for c in [1..Length(en)] do",
        '      if c > 1 then AppendTo(out, ","); fi;',
        "      WriteRat(out, B_K[en[r]][en[c]]);",
        "    od;",
        '    AppendTo(out, "]");',
        "  od;",
        '  AppendTo(out, "]");',
        "od;",
        'AppendTo(out, "]");',
        # Execute SLA Branching + exact parent module dimension for each requested HW
        'AppendTo(out, ",\\"branchings\\":[");',
        "for h_idx in [1..Length(req_hws_bourb)] do",
        '  if h_idx > 1 then AppendTo(out, ","); fi;',
        "  hw_b := req_hws_bourb[h_idx];;",
        f"  hw_gap := List([1..{rk}], i -> 0);;",
        f"  for b in [1..{rk}] do hw_gap[enum_L[b]] := hw_b[b]; od;;",
        "  p_dim := DimensionOfHighestWeightModule(L, hw_gap);;",
        "  if n_u1 = 0 then",
        "    br := Branching(L, K, hw_gap);;",
        "  else",
        "    br := Branching(L, K, cc, hw_gap);;",
        "  fi;;",
        '  AppendTo(out, "{\\"parent_hw\\":[");',
        "  for j in [1..Length(hw_b)] do",
        '    if j > 1 then AppendTo(out, ","); fi;',
        "    AppendTo(out, hw_b[j]);",
        "  od;",
        '  AppendTo(out, "],\\"parent_dim\\":", p_dim, ",\\"terms\\":[");',
        "  for t_idx in [1..Length(br[1])] do",
        '    if t_idx > 1 then AppendTo(out, ","); fi;',
        "    w_raw := br[1][t_idx];;",
        "    mult := br[2][t_idx];;",
        '    AppendTo(out, "{\\"mult\\":", mult, ",\\"factor_weights\\":[");',
        "    for a in [1..Length(enum_K_blocks)] do",
        '      if a > 1 then AppendTo(out, ","); fi;',
        "      en := enum_K_blocks[a];;",
        '      AppendTo(out, "[");',
        "      for j in [1..Length(en)] do",
        '        if j > 1 then AppendTo(out, ","); fi;',
        "        AppendTo(out, w_raw[en[j]]);",
        "      od;",
        '      AppendTo(out, "]");',
        "    od;",
        '    AppendTo(out, "],\\"factor_dims\\":[");',
        "    for a in [1..Length(enum_K_blocks)] do",
        '      if a > 1 then AppendTo(out, ","); fi;',
        "      en := enum_K_blocks[a];;",
        "      w_mask := List([1..rk_K], i -> 0);;",
        "      for idx_k in en do w_mask[idx_k] := w_raw[idx_k]; od;;",
        "      AppendTo(out, DimensionOfHighestWeightModule(K, w_mask));",
        "    od;",
        '    AppendTo(out, "],\\"u1_charges\\":[");',
        "    for u in [1..n_u1] do",
        '      if u > 1 then AppendTo(out, ","); fi;',
        "      WriteRat(out, w_raw[rk_K + u]);",
        "    od;",
        '    AppendTo(out, "]}");',
        "  od;",
        '  AppendTo(out, "]}");',
        "od;",
        'AppendTo(out, "]}");',
        "CloseStream(out);;",
        "QUIT;",
    ])
    return "\n".join(lines) + "\n"

def build_gap_sla_branching_script(
    parent_family: str,
    parent_rank: int,
    embedding: CosetEmbeddingSpec,
    target_semisimple_factors: tuple[str, ...],
    parent_hws_bourbaki: Sequence[Sequence[int]],
    out_json_path: str,
) -> str:
    """Alias for unified ``build_gap_sla_step_script``."""
    return build_gap_sla_step_script(
        parent_family,
        parent_rank,
        embedding,
        target_semisimple_factors,
        parent_hws_bourbaki,
        out_json_path,
    )

def _pair_to_frac(pair: Sequence[int]) -> Fraction:
    return Fraction(int(pair[0]), int(pair[1]))

def run_gap_sla_step(
    parent_family: str,
    parent_rank: int,
    subgroup_cartan_type: str,
    embedding: CosetEmbeddingSpec,
    parent_hws_bourbaki: Sequence[Sequence[int]],
    *,
    gap_binary: str = "gap",
    timeout_sec: float = 60.0,
) -> StepGapResult:
    """Run GAP SLA in batch mode for one breaking step and return canonical Bourbaki data."""
    fam, rk = validate_simple_cartan(parent_family, parent_rank)
    resolved_bin = shutil.which(gap_binary)
    if resolved_bin is None:
        raise FileNotFoundError(
            f"GAP executable {gap_binary!r} not found on PATH. "
            "Install GAP with the SLA package."
        )

    target_simple, _ = canonicalize_cartan_spec(subgroup_cartan_type)

    with tempfile.TemporaryDirectory(prefix="gap_sla_step_") as tmpdir:
        out_path = Path(tmpdir) / "step_result.json"
        script_path = Path(tmpdir) / "step.g"
        script_text = build_gap_sla_step_script(
            fam,
            rk,
            embedding,
            target_simple,
            parent_hws_bourbaki,
            str(out_path),
        )
        script_path.write_text(script_text, encoding="utf-8")

        proc = subprocess.Popen(
            [resolved_bin, "-q", "-b", "--quitonbreak", str(script_path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            raise
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
        if proc.returncode != 0 or not out_path.exists():
            combined_out = f"{stdout.strip()}\n{stderr.strip()}".strip()
            if "SLA package" in combined_out:
                raise RuntimeError(
                    "GAP SLA package is not installed or failed to load.\n" + combined_out
                )
            raise RuntimeError(
                f"GAP SLA exited with code {proc.returncode}.\n"
                f"STDOUT: {stdout.strip()}\nSTDERR: {stderr.strip()}"
            )
        raw_json = out_path.read_text(encoding="utf-8")
        data = json.loads(raw_json)

    if not data.get("ok", False):
        err_code = str(data.get("error") or "GAP_SLA_SCRIPT_ERROR")
        if err_code in {
            "SUBALGEBRA_NOT_FOUND_IN_SLA_DB",
            "SUBALGEBRA_DYNKIN_INDEX_NOT_FOUND_IN_SLA_DB",
        }:
            raise GapSlaDefinitiveRejectionError(err_code, detail=data)
        raise RuntimeError(f"GAP SLA script reported error: {err_code}")

    parent_b_mat = [[_pair_to_frac(c) for c in row] for row in data["parent_bilinear_mat"]]
    child_factors = tuple((str(f[0]), int(f[1])) for f in data["simple_factors"])
    dynkin_indices = tuple(_pair_to_frac(p) for p in data["dynkin_indices"])
    proj_mat = [[_pair_to_frac(c) for c in row] for row in data["projection_matrix"]]
    child_b_mats = tuple(
        [[_pair_to_frac(c) for c in row] for row in mat]
        for mat in data["factor_bilinear_mats"]
    )

    branching_map: dict[tuple[int, ...], list[BranchingTerm]] = {}
    parent_dims: dict[tuple[int, ...], int] = {}
    for entry in data["branchings"]:
        p_hw = tuple(int(x) for x in entry["parent_hw"])
        parent_dims[p_hw] = int(entry["parent_dim"])
        branching_map[p_hw] = [
            BranchingTerm(
                factor_weights=tuple(tuple(int(x) for x in fw) for fw in t["factor_weights"]),
                factor_dims=tuple(int(d) for d in t["factor_dims"]),
                u1_charges=tuple(_pair_to_frac(q) for q in t["u1_charges"]),
                multiplicity=int(t["mult"]),
            )
            for t in entry["terms"]
        ]

    (
        child_factors,
        dynkin_indices,
        proj_mat,
        child_b_mats,
        branching_map,
    ) = _canonicalize_step_factor_order(
        child_factors, dynkin_indices, proj_mat, child_b_mats, branching_map
    )

    return StepGapResult(
        parent_type=str(data["parent_type"]),
        parent_bilinear_mat=parent_b_mat,
        parent_dims_by_hw=parent_dims,
        subgroup_semisimple_type_raw=str(data["subgroup_semisimple_type"]),
        child_simple_factors=child_factors,
        child_u1_dim=int(data["u1_dim"]),
        dynkin_embedding_indices=dynkin_indices,
        local_projection_matrix=proj_mat,
        child_bilinear_mats=child_b_mats,
        branching_by_parent_hw=branching_map,
        raw_json=raw_json,
        gap_script=script_text,
    )

def run_gap_sla_branching(
    parent_cartan_type: str,
    subgroup_cartan_type: str,
    embedding: CosetEmbeddingSpec,
    parent_hws_bourbaki: Sequence[Sequence[int]],
    *,
    gap_binary: str = "gap",
    timeout_sec: float = 60.0,
) -> SlaBranchingAnalysis:
    """Run GAP SLA in batch mode and parse Bourbaki-canonical branching & projection data."""
    parent_fam, parent_rk = parse_simple_cartan(parent_cartan_type)
    step = run_gap_sla_step(
        parent_fam,
        parent_rk,
        subgroup_cartan_type,
        embedding,
        parent_hws_bourbaki,
        gap_binary=gap_binary,
        timeout_sec=timeout_sec,
    )
    return SlaBranchingAnalysis(
        parent_type=step.parent_type,
        subgroup_semisimple_type_raw=step.subgroup_semisimple_type_raw,
        simple_factors=step.child_simple_factors,
        u1_dim=step.child_u1_dim,
        dynkin_embedding_indices=step.dynkin_embedding_indices,
        projection_matrix_bourbaki=step.local_projection_matrix,
        factor_bilinear_mats=step.child_bilinear_mats,
        branching_by_parent_hw=step.branching_by_parent_hw,
        raw_json=step.raw_json,
        gap_script=step.gap_script,
    )

# =============================================================================
# 4. Global Stage-Wide Branching-Rule Comparator (Single U(1) Scale per Stage)
# =============================================================================

def _apply_d_spinor_swap(
    flat_dynkin: tuple[int, ...],
    simple_factors: Sequence[tuple[str, int]],
    swap_mask: int,
) -> tuple[int, ...]:
    """Swap spinor fork nodes (rk-2, rk-1) for selected D_{n>=4} factors."""
    if swap_mask == 0 or not simple_factors:
        return flat_dynkin
    out = list(flat_dynkin)
    off = 0
    d_bit = 0
    for fam, rk in simple_factors:
        if fam == "D" and rk >= 4:
            if (swap_mask >> d_bit) & 1:
                out[off + rk - 2], out[off + rk - 1] = out[off + rk - 1], out[off + rk - 2]
            d_bit += 1
        off += rk
    return tuple(out)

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
    u1_matching: Literal["exact", "up_to_nonzero_scale", "up_to_diagonal_scale", "ignore_u1"] = "up_to_nonzero_scale",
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

        if u1_matching in {"up_to_nonzero_scale", "up_to_diagonal_scale"} and n_u1 > 0:
            scales, scale_err = _solve_global_u1_scales(rule_pairs, n_u1)
            if scales is None:
                cand_failures = [scale_err] if scale_err is not None else []
            else:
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

    return best_failures or []

def _compare_branching_rule(
    expected_rule: ReductiveBranchingRule,
    actual_terms: Sequence[BranchingTerm],
    *,
    u1_matching: Literal["exact", "up_to_nonzero_scale", "ignore_u1"] = "up_to_nonzero_scale",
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

# =============================================================================
# 5. Blackboard Verification Gate: Coset Branching + Anomaly Cancellation
# =============================================================================

def verify_coset_branching_and_anomalies(
    spec: CosetAlgebraicSpec,
    *,
    u1_matching: Literal["exact", "up_to_nonzero_scale", "ignore_u1"] = "up_to_nonzero_scale",
    require_anomaly_free: bool = True,
    gap_binary: str = "gap",
    timeout_sec: float = 60.0,
) -> tuple[VerificationCertificate, SlaBranchingAnalysis | None, AnomalyReport | None]:
    """
    Verify an AlgebraicSpec coset embedding G -> H = K (+) u(1)^t using GAP SLA:
      1. Subalgebra Cartan classification & U(1) centralizer rank match.
      2. Optional Dynkin embedding index verification.
      3. Exact Branching(L, K, [cc,] hw) match against spec.branching_rules
         under a single global U(1) scale across all rules.
      4. Exact 5-channel 4D gauge/gravitational/Witten anomaly cancellation and
         declared-anomaly consistency on the branched chiral_spectrum (only
         claimed in checked_axioms when chiral_spectrum is non-empty).
    """
    checked_axioms = ["SLA_SUBALGEBRA_CARTAN_MATCH"]
    if spec.branching_rules or spec.chiral_spectrum:
        checked_axioms.append("SLA_PROJECTION_AND_BRANCHING")
    if spec.chiral_spectrum and require_anomaly_free:
        checked_axioms.extend([
            "GAUGE_CUBIC_ANOMALY_FREE",
            "MIXED_GRAV_U1_ANOMALY_FREE",
            "WITTEN_Z2_GLOBAL_ANOMALY_FREE",
        ])
    elif spec.chiral_spectrum:
        checked_axioms.append("DECLARED_ANOMALY_CONSISTENCY")

    all_hws = [r.parent_irrep for r in spec.branching_rules] + [
        m.parent_irrep for m in spec.chiral_spectrum
    ]

    try:
        analysis = run_gap_sla_branching(
            spec.cartan_type,
            spec.subgroup_cartan,
            spec.embedding,
            all_hws,
            gap_binary=gap_binary,
            timeout_sec=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        return (
            VerificationCertificate(
                target_hash=spec.canonical_hash,
                verifier_engine="GAP_SLA",
                verdict="TIMEOUT",
                checked_axioms=[],
                proof_or_log_hash=hashlib.sha256(
                    f"sla_timeout:{spec.canonical_hash}:{timeout_sec}".encode()
                ).hexdigest(),
                counterexample_witness={"violation": "GAP_SLA_TIMEOUT", "timeout_sec": timeout_sec},
            ),
            None,
            None,
        )
    except GapSlaDefinitiveRejectionError as exc:
        witness_def = {"violation": exc.violation, "failures": [{"violation": exc.violation, **exc.detail}]}
        return (
            VerificationCertificate(
                target_hash=spec.canonical_hash,
                verifier_engine="GAP_SLA",
                verdict="FAIL",
                checked_axioms=["SLA_SUBALGEBRA_CARTAN_MATCH"],
                proof_or_log_hash=hashlib.sha256(
                    f"sla_reject:{spec.canonical_hash}:{exc.violation}".encode()
                ).hexdigest(),
                counterexample_witness=witness_def,
            ),
            None,
            None,
        )
    except ValueError as exc:
        witness_val = {"violation": "INVALID_COSET_SPEC", "error": str(exc)}
        return (
            VerificationCertificate(
                target_hash=spec.canonical_hash,
                verifier_engine="GAP_SLA",
                verdict="FAIL",
                checked_axioms=["SLA_SUBALGEBRA_CARTAN_MATCH"],
                proof_or_log_hash=hashlib.sha256(
                    f"sla_invalid:{spec.canonical_hash}:{exc}".encode()
                ).hexdigest(),
                counterexample_witness=witness_val,
            ),
            None,
            None,
        )
    except (FileNotFoundError, RuntimeError, json.JSONDecodeError) as exc:
        err_msg = str(exc)
        violation = (
            "GAP_SLA_PACKAGE_MISSING"
            if "SLA package" in err_msg
            else "GAP_SLA_EXECUTION_ERROR"
        )
        return (
            VerificationCertificate(
                target_hash=spec.canonical_hash,
                verifier_engine="GAP_SLA",
                verdict="UNDECIDED",
                checked_axioms=[],
                proof_or_log_hash=hashlib.sha256(
                    f"sla_error:{spec.canonical_hash}:{err_msg}".encode()
                ).hexdigest(),
                counterexample_witness={
                    "violation": violation,
                    "error_type": type(exc).__name__,
                    "detail": err_msg,
                },
            ),
            None,
            None,
        )

    log_hash = hashlib.sha256(
        (analysis.gap_script + "\n---\n" + analysis.raw_json).encode("utf-8")
    ).hexdigest()

    failures: list[dict[str, Any]] = []

    # 1. Verify subgroup Cartan type and U(1) centralizer rank
    exp_simple, exp_u1 = canonicalize_cartan_spec(spec.subgroup_cartan)
    try:
        got_simple, _ = canonicalize_cartan_spec(analysis.subgroup_semisimple_type_raw)
    except ValueError as exc:
        failures.append({
            "violation": "SEMISIMPLE_TYPE_IDENTIFICATION_FAILED",
            "raw": analysis.subgroup_semisimple_type_raw,
            "error": str(exc),
        })
    else:
        if got_simple != exp_simple or analysis.u1_dim != exp_u1:
            failures.append({
                "violation": "SUBGROUP_CARTAN_MISMATCH",
                "expected_simple_factors": list(exp_simple),
                "expected_u1_dim": exp_u1,
                "discovered_simple_factors": list(got_simple),
                "discovered_u1_dim": analysis.u1_dim,
            })

    # 2. Verify optional Dynkin embedding indices
    if spec.embedding.expected_embedding_indices is not None:
        exp_factors_parsed = sorted(
            (parse_simple_cartan(t) for t in exp_simple),
            key=lambda t: (-t[1], t[0]),
        )
        exp_idx = tuple(x.to_fraction() for x in spec.embedding.expected_embedding_indices)
        if len(exp_idx) != len(analysis.simple_factors) or (
            _canonical_factor_index_pairs(analysis.simple_factors, analysis.dynkin_embedding_indices)
            != _canonical_factor_index_pairs(exp_factors_parsed, exp_idx)
        ):
            failures.append({
                "violation": "DYNKIN_INDEX_MISMATCH",
                "expected_indices": [str(x) for x in exp_idx],
                "discovered_indices": [str(x) for x in analysis.dynkin_embedding_indices],
            })

    # 3. Verify all declared branching rules globally (single U(1) scale across all rules)
    branch_failures = compare_branching_rules_global(
        spec.branching_rules,
        analysis.branching_by_parent_hw,
        u1_matching=u1_matching,
        simple_factors=analysis.simple_factors,
    )
    failures.extend(branch_failures)

    # 4. Evaluate exact 5-channel anomalies on the branched chiral fermion spectrum
    anomaly_report: AnomalyReport | None = None
    if spec.chiral_spectrum:
        grams = [
            fundamental_weight_gram_matrix(b_mat) for b_mat in analysis.factor_bilinear_mats
        ]
        branched_spectrum: list[BranchingTerm] = []
        for mult_spec in spec.chiral_spectrum:
            for term in analysis.branching_by_parent_hw[tuple(mult_spec.parent_irrep)]:
                branched_spectrum.append(
                    BranchingTerm(
                        factor_weights=term.factor_weights,
                        factor_dims=term.factor_dims,
                        u1_charges=term.u1_charges,
                        multiplicity=term.multiplicity * mult_spec.multiplicity,
                    )
                )

        anomaly_report = compute_reductive_anomalies(
            analysis.simple_factors, grams, analysis.u1_dim, branched_spectrum
        )
        if require_anomaly_free and not (
            anomaly_report.all_local_vanish and anomaly_report.all_global_vanish
        ):
            failures.append({
                "violation": "ANOMALY_CANCELLATION_FAILED",
                "nonzero_anomalies": anomaly_report.to_witness_dict(),
            })

        # Cross-check declared scalar anomaly fields on CosetAlgebraicSpec
        declared_cubic = spec.anomaly_cubic_gauge.to_fraction()
        local_gauge_nonzero = (
            any(v != 0 for v in anomaly_report.cubic_nonabelian.values())
            or any(v != 0 for v in anomaly_report.mixed_gauge_u1.values())
            or any(v != 0 for v in anomaly_report.cubic_u1.values())
        )
        if (declared_cubic == 0 and local_gauge_nonzero) or (
            declared_cubic != 0 and not local_gauge_nonzero
        ):
            failures.append({
                "violation": "DECLARED_CUBIC_ANOMALY_MISMATCH",
                "declared_anomaly_cubic_gauge": str(declared_cubic),
                "nonzero_anomalies": anomaly_report.to_witness_dict(),
            })

        declared_grav = spec.anomaly_mixed_grav.to_fraction()
        grav_nonzero = any(v != 0 for v in anomaly_report.mixed_grav_u1.values())
        if (declared_grav == 0 and grav_nonzero) or (
            declared_grav != 0 and not grav_nonzero
        ):
            failures.append({
                "violation": "DECLARED_GRAV_ANOMALY_MISMATCH",
                "declared_anomaly_mixed_grav": str(declared_grav),
                "nonzero_anomalies": anomaly_report.to_witness_dict(),
            })

        discovered_witten = (
            1 if any(v != 0 for v in anomaly_report.witten_z2_by_factor.values()) else 0
        )
        if discovered_witten != spec.witten_su2_parity:
            failures.append({
                "violation": "DECLARED_WITTEN_PARITY_MISMATCH",
                "declared_witten_su2_parity": spec.witten_su2_parity,
                "discovered_witten_su2_parity": discovered_witten,
                "witten_z2_by_factor": dict(anomaly_report.witten_z2_by_factor),
            })
    elif require_anomaly_free:
        if (
            spec.anomaly_cubic_gauge.p != 0
            or spec.anomaly_mixed_grav.p != 0
            or spec.witten_su2_parity != 0
        ):
            failures.append({
                "violation": "NONZERO_DECLARED_ANOMALY_EMPTY_SPECTRUM",
                "declared_anomaly_cubic_gauge": str(spec.anomaly_cubic_gauge.to_fraction()),
                "declared_anomaly_mixed_grav": str(spec.anomaly_mixed_grav.to_fraction()),
                "declared_witten_su2_parity": spec.witten_su2_parity,
            })

    if failures:
        return (
            VerificationCertificate(
                target_hash=spec.canonical_hash,
                verifier_engine="GAP_SLA",
                verdict="FAIL",
                checked_axioms=checked_axioms,
                proof_or_log_hash=log_hash,
                counterexample_witness={"failures": failures},
            ),
            analysis,
            anomaly_report,
        )

    return (
        VerificationCertificate(
            target_hash=spec.canonical_hash,
            verifier_engine="GAP_SLA",
            verdict="PASS",
            checked_axioms=checked_axioms,
            proof_or_log_hash=log_hash,
            counterexample_witness=None,
        ),
        analysis,
        anomaly_report,
    )

# =============================================================================
# 6. Self-Test: E6 -> SO(10) x U(1) and SU(5) -> SM (Valid & Anomalous)
# =============================================================================

if __name__ == "__main__":
    # --- Offline exact anomaly engine unit checks (run without GAP) ---
    # 1. Standard Model 1 generation: SU(3) x SU(2) x U(1)_Y
    b_a2 = [[Fraction(2), Fraction(-1)], [Fraction(-1), Fraction(2)]]
    b_a1 = [[Fraction(2)]]
    sm_grams = [fundamental_weight_gram_matrix(b_a2), fundamental_weight_gram_matrix(b_a1)]
    sm_gen = [
        BranchingTerm(((1, 0), (1,)), (3, 2), (Fraction(1, 6),), 1),   # Q_L: (3, 2)_{+1/6}
        BranchingTerm(((0, 1), (0,)), (3, 1), (Fraction(-2, 3),), 1),  # u_R^c: (3bar, 1)_{-2/3}
        BranchingTerm(((0, 1), (0,)), (3, 1), (Fraction(1, 3),), 1),   # d_R^c: (3bar, 1)_{+1/3}
        BranchingTerm(((0, 0), (1,)), (1, 2), (Fraction(-1, 2),), 1),  # L_L: (1, 2)_{-1/2}
        BranchingTerm(((0, 0), (0,)), (1, 1), (Fraction(1, 1),), 1),   # e_R^c: (1, 1)_{+1}
    ]
    sm_anom = compute_reductive_anomalies([("A", 2), ("A", 1)], sm_grams, 1, sm_gen)
    assert sm_anom.all_local_vanish and sm_anom.all_global_vanish, sm_anom
    print("[PASS] Offline SM 1-generation 5-channel anomaly cancellation verified.")

    # 2. E6 27 -> SO(10) x U(1)_psi: 16_{+1} + 10_{-2} + 1_{+4}
    b_d5 = [
        [2, -1, 0, 0, 0],
        [-1, 2, -1, 0, 0],
        [0, -1, 2, -1, -1],
        [0, 0, -1, 2, 0],
        [0, 0, -1, 0, 2],
    ]
    d5_gram = [fundamental_weight_gram_matrix([[Fraction(x) for x in r] for r in b_d5])]
    e6_27_terms = [
        BranchingTerm(((0, 0, 0, 1, 0),), (16,), (Fraction(1),), 1),
        BranchingTerm(((1, 0, 0, 0, 0),), (10,), (Fraction(-2),), 1),
        BranchingTerm(((0, 0, 0, 0, 0),), (1,), (Fraction(4),), 1),
    ]
    e6_anom = compute_reductive_anomalies([("D", 5)], d5_gram, 1, e6_27_terms)
    assert e6_anom.all_local_vanish and e6_anom.all_global_vanish, e6_anom
    print("[PASS] Offline E6 27 -> SO(10) x U(1)_psi anomaly cancellation verified.")

    # --- Live GAP SLA Tests ---
    su5_to_sm = CosetAlgebraicSpec(
        canonical_hash="alg_su5_to_sm_gen1",
        cartan_type="A4",
        subgroup_cartan="A2 + A1 + U1",
        embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[3]),
        branching_rules=[
            ReductiveBranchingRule(
                parent_irrep=[0, 0, 0, 1],  # 5bar
                children=[
                    (ReductiveIrrep(dynkin_labels=[0, 1, 0], u1_charges=[ExactRational(p=1, q=3)]), 1),
                    (ReductiveIrrep(dynkin_labels=[0, 0, 1], u1_charges=[ExactRational(p=-1, q=2)]), 1),
                ],
            ),
            ReductiveBranchingRule(
                parent_irrep=[0, 1, 0, 0],  # 10
                children=[
                    (ReductiveIrrep(dynkin_labels=[1, 0, 1], u1_charges=[ExactRational(p=1, q=6)]), 1),
                    (ReductiveIrrep(dynkin_labels=[0, 1, 0], u1_charges=[ExactRational(p=-2, q=3)]), 1),
                    (ReductiveIrrep(dynkin_labels=[0, 0, 0], u1_charges=[ExactRational(p=1, q=1)]), 1),
                ],
            ),
        ],
        chiral_spectrum=[
            ChiralMultiplet(parent_irrep=[0, 0, 0, 1], multiplicity=1),  # 5bar
            ChiralMultiplet(parent_irrep=[0, 1, 0, 0], multiplicity=1),  # 10
        ],
    )

    e6_to_so10 = CosetAlgebraicSpec(
        canonical_hash="alg_e6_to_so10_u1",
        cartan_type="E6",
        subgroup_cartan="D5 + U1",
        embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[6]),
        branching_rules=[
            ReductiveBranchingRule(
                parent_irrep=[1, 0, 0, 0, 0, 0],  # 27
                children=[
                    (ReductiveIrrep(dynkin_labels=[0, 0, 0, 1, 0], u1_charges=[ExactRational(p=1, q=1)]), 1),
                    (ReductiveIrrep(dynkin_labels=[1, 0, 0, 0, 0], u1_charges=[ExactRational(p=-2, q=1)]), 1),
                    (ReductiveIrrep(dynkin_labels=[0, 0, 0, 0, 0], u1_charges=[ExactRational(p=4, q=1)]), 1),
                ],
            ),
        ],
        chiral_spectrum=[ChiralMultiplet(parent_irrep=[1, 0, 0, 0, 0, 0], multiplicity=1)],
    )

    # Deliberately anomalous spectrum: SU(5) 10 alone (missing 5bar)
    su5_anomalous = su5_to_sm.model_copy(
        update={
            "canonical_hash": "alg_su5_anomalous_10_only",
            "chiral_spectrum": [ChiralMultiplet(parent_irrep=[0, 1, 0, 0], multiplicity=1)],
        }
    )

    if shutil.which("gap") is None:
        print("[INFO] `gap` binary not found on PATH; printing E6 -> D5 x U(1) SLA script preview:")
        print(
            build_gap_sla_branching_script(
                "E", 6, e6_to_so10.embedding, ("D5",), [[1, 0, 0, 0, 0, 0]], "/tmp/sla.json"
            )
        )
    else:
        cert_sm, an_sm, _anom_sm = verify_coset_branching_and_anomalies(su5_to_sm)
        assert cert_sm.verdict == "PASS" and an_sm is not None, cert_sm.counterexample_witness
        print(f"[PASS] SU(5) -> SM verified via SLA. P_bourbaki={an_sm.projection_matrix_bourbaki}")

        cert_e6, an_e6, _anom_e6 = verify_coset_branching_and_anomalies(e6_to_so10)
        assert cert_e6.verdict == "PASS" and an_e6 is not None, cert_e6.counterexample_witness
        print(f"[PASS] E6 -> SO(10) x U(1) verified via SLA. DynkinIndex={an_e6.dynkin_embedding_indices}")

        cert_bad, _an_bad, _anom_bad = verify_coset_branching_and_anomalies(su5_anomalous)
        assert cert_bad.verdict == "FAIL"
        print(f"[PASS] Anomalous SU(5) 10-only rejected: witness={cert_bad.counterexample_witness}")
