from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, Field

from intertwiner.gap_lie_verifier import (
    ExactRational,
    VerificationCertificate,
    canonicalize_cartan_spec,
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
        embedding_index), covering equal-rank maximal and special S-subalgebras
        (e.g., E8 -> E6 x A2, D5 -> A3 x A1 x A1, E6 -> F4).
    """
    mode: Literal["regular_levi", "sla_database"] = "regular_levi"
    omit_bourbaki_roots: list[int] = Field(default_factory=list)
    sla_subalg_index: Optional[int] = None
    expected_embedding_indices: Optional[list[ExactRational]] = None

class ReductiveIrrep(BaseModel):
    """Canonical Bourbaki Dynkin labels for K plus exact rational u(1)^t charges."""
    dynkin_labels: list[int]
    u1_charges: list[ExactRational] = Field(default_factory=list)

class ReductiveBranchingRule(BaseModel):
    """Expected decomposition of one parent G-irrep under H = K (+) u(1)^t."""
    parent_irrep: list[int]  # Bourbaki Dynkin labels of G
    children: list[tuple[ReductiveIrrep, int]]  # (child_irrep, multiplicity)

class ChiralMultiplet(BaseModel):
    """Left-handed Weyl fermion multiplet in parent G to test for H-anomalies."""
    parent_irrep: list[int]
    multiplicity: int = 1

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

def parse_simple_cartan(cartan_str: str) -> tuple[str, int]:
    m = _SIMPLE_TYPE_RE.match(cartan_str)
    if not m:
        raise ValueError(f"Expected simple Cartan type (e.g. 'E6', 'A4'), got {cartan_str!r}.")
    return m.group(1).upper(), int(m.group(2))

def simple_algebra_dim(family: str, rank: int) -> int:
    fam = family.upper()
    if fam == "A":
        return rank * (rank + 2)
    if fam in {"B", "C"}:
        return rank * (2 * rank + 1)
    if fam == "D":
        return rank * (2 * rank - 1)
    exceptional = {("E", 6): 78, ("E", 7): 133, ("E", 8): 248, ("F", 4): 52, ("G", 2): 14}
    if (fam, rank) in exceptional:
        return exceptional[(fam, rank)]
    raise ValueError(f"Unsupported simple Lie algebra type {family}{rank}.")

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
    cubic_nonabelian: dict[str, Fraction]         # [G_a]^3
    mixed_gauge_u1: dict[str, Fraction]           # [G_a]^2 U(1)_alpha
    cubic_u1: dict[str, Fraction]                 # U(1)_a U(1)_b U(1)_c
    mixed_grav_u1: dict[str, Fraction]            # [Grav]^2 U(1)_alpha
    witten_z2_by_factor: dict[str, int]           # mod 2 parity for A1 / C_n factors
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

def compute_reductive_anomalies(
    simple_factors: Sequence[tuple[str, int]],
    factor_weight_grams: Sequence[Sequence[Sequence[Fraction]]],
    n_u1: int,
    spectrum_terms: Sequence[BranchingTerm],
) -> AnomalyReport:
    """Evaluate all 5 exact 4D anomaly channels on a branched chiral spectrum."""
    m = len(simple_factors)
    factor_labels = [f"{fam}{rk}_{idx}" for idx, (fam, rk) in enumerate(simple_factors)]

    cubic_na: dict[str, Fraction] = {}
    mixed_gu1: dict[str, Fraction] = {}
    cubic_u1: dict[str, Fraction] = {}
    grav_u1: dict[str, Fraction] = {}
    witten_raw: dict[str, int] = {}

    for a, (fam, rk) in enumerate(simple_factors):
        lbl = factor_labels[a]
        if fam == "A" and rk >= 2:
            cubic_na[f"[{lbl}]^3"] = Fraction(0)
        for u in range(n_u1):
            mixed_gu1[f"[{lbl}]^2 U1_{u}"] = Fraction(0)
        if (fam == "A" and rk == 1) or fam == "C":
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

            # 1. Pure non-abelian cubic [G_a]^3 (only A_n, n >= 2)
            if fam == "A" and rk >= 2:
                a3 = exact_cubic_anomaly_su_n(w_a, dim_a)
                cubic_na[f"[{lbl}]^3"] += mult * other_dim * a3

            # 2. Mixed [G_a]^2 U(1)_u and 5. Witten Z2 parity (A1 / C_n)
            t_idx = exact_dynkin_index(fam, rk, w_a, dim_a, factor_weight_grams[a])
            for u in range(n_u1):
                mixed_gu1[f"[{lbl}]^2 U1_{u}"] += mult * other_dim * t_idx * term.u1_charges[u]

            if (fam == "A" and rk == 1) or fam == "C":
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
# 3. GAP SLA Script Generator & Subprocess Driver
# =============================================================================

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

def build_gap_sla_branching_script(
    parent_family: str,
    parent_rank: int,
    embedding: CosetEmbeddingSpec,
    target_semisimple_factors: tuple[str, ...],
    parent_hws_bourbaki: Sequence[Sequence[int]],
    out_json_path: str,
) -> str:
    """
    Emit a batch GAP script using SLA's ProjectionMatrix, Branching,
    CartanType, DynkinIndex, and LieAlgebraAndSubalgebras.
    All inputs/outputs are canonically reindexed into Bourbaki root ordering.
    """
    parent_code = f"{parent_family}{parent_rank}"
    escaped_path = out_json_path.replace("\\", "\\\\").replace('"', '\\"')

    lines: list[str] = [
        'if LoadPackage("sla") <> true then',
        '  Error("GAP SLA package is not installed or failed to load.");',
        "fi;;",
        f'out := OutputTextFile("{escaped_path}", false);;',
        "SetPrintFormattingStatus(out, false);;",
        "WriteRat := function(stream, r)",
        '  AppendTo(stream, "[", NumeratorRat(r), ",", DenominatorRat(r), "]");',
        "end;;",
    ]

    # Construct L and K while ensuring CartanSubalgebra(K) <= CartanSubalgebra(L)
    if embedding.mode == "regular_levi":
        omit_list = ", ".join(str(int(i)) for i in embedding.omit_bourbaki_roots)
        lines.extend([
            f'L := SimpleLieAlgebra("{parent_family}", {parent_rank}, Rationals);;',
            "R_L := RootSystem(L);;",
            "ct_L := CartanType(CartanMatrix(R_L));;",
            "enum_L := Concatenation(ct_L.enumeration);;",
            "cg_L := CanonicalGenerators(R_L);;",
            f"omit_b := [{omit_list}];;",
            f"keep_b := Filtered([1..{parent_rank}], i -> not (i in omit_b));;",
            "keep_gap := List(keep_b, b -> enum_L[b]);;",
            "gens_K := Concatenation(List(keep_gap, i -> cg_L[1][i]), List(keep_gap, i -> cg_L[2][i]));;",
            "K := Subalgebra(L, gens_K);;",
        ])
    else:
        # Lookup K inside SLA's precomputed database (already Cartan-aligned)
        lines.extend([
            f'db := LieAlgebraAndSubalgebras("{parent_code}");;',
            "L := db.liealg;;",
            "R_L := RootSystem(L);;",
            "ct_L := CartanType(CartanMatrix(R_L));;",
            "enum_L := Concatenation(ct_L.enumeration);;",
            "cg_L := CanonicalGenerators(R_L);;",
        ])
        if embedding.sla_subalg_index is not None:
            idx = int(embedding.sla_subalg_index)
            lines.append(f"K := db.subalgs[{idx}];;")
        else:
            # Match canonicalized semisimple factor multiset inside GAP
            target_tokens = ", ".join(f'"{t}"' for t in target_semisimple_factors)
            lines.extend([
                "CanonFactor := function(t)",
                '  if t[1] = "B" and t[2] = 1 then return "A1"; fi;',
                '  if t[1] = "C" and t[2] = 1 then return "A1"; fi;',
                '  if t[1] = "C" and t[2] = 2 then return "B2"; fi;',
                '  if t[1] = "D" and t[2] = 3 then return "A3"; fi;',
                '  return Concatenation(t[1], String(t[2]));',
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
                "  CloseStream(out);; QUIT;",
                "fi;;",
                "K := matches[1];;",
            ])

    # Extract K's CartanType, BilinearFormMat, centralizing u(1)^t torus cc, and ProjectionMatrix
    lines.extend([
        "H_L := CartanSubalgebra(L);;",
        "Z_K := Intersection(H_L, LieCentralizer(L, K));;",
        "cc := BasisVectors(Basis(Z_K));;",
        "n_u1 := Length(cc);;",
        "R_K := RootSystem(K);;",
        "ct_K := CartanType(CartanMatrix(R_K));;",
        "enum_K_flat := Concatenation(ct_K.enumeration);;",
        "rk_K := Length(enum_K_flat);;",
        "B_K := BilinearFormMat(R_K);;",
        "ss_type_K := SemiSimpleType(K);;",
        "d_idx := DynkinIndex(K, L);;",
        "P_raw := ProjectionMatrix(L, K);;",
        "if Length(P_raw) <> rk_K and Length(P_raw[1]) = rk_K then",
        "  P_raw := TransposedMat(P_raw);;",
        "fi;;",
        "# Reindex P_raw into canonical Bourbaki order and append u(1)^t rows",
        "P_bourb := List(enum_K_flat, r_idx -> List(enum_L, c_idx -> P_raw[r_idx][c_idx]));;",
        "h_basis_L := Basis(H_L, cg_L[3]);;",
        "for c_elem in cc do",
        "  coords_gap := Coefficients(h_basis_L, c_elem);;",
        "  Add(P_bourb, List(enum_L, c_idx -> coords_gap[c_idx]));;",
        "od;;",
    ])

    # Deduplicate requested parent highest weights (in Bourbaki order)
    unique_hws = sorted({tuple(int(x) for x in hw) for hw in parent_hws_bourbaki})
    hw_literals = ", ".join(
        "[" + ", ".join(str(x) for x in hw) + "]" for hw in unique_hws
    )
    lines.extend([
        f"req_hws_bourb := [{hw_literals}];;",
        'AppendTo(out, "{\\"ok\\":true");',
        f'AppendTo(out, ",\\"parent_type\\":\\"{parent_code}\\"");',
        'AppendTo(out, ",\\"subgroup_semisimple_type\\":\\"", ss_type_K, "\\"");',
        'AppendTo(out, ",\\"u1_dim\\":", n_u1);',
        # Emit simple factors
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
        "for a in [1..Length(ct_K.enumeration)] do",
        '  if a > 1 then AppendTo(out, ","); fi;',
        "  en := ct_K.enumeration[a];;",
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
        # Execute SLA Branching for each requested parent highest weight
        'AppendTo(out, ",\\"branchings\\":[");',
        "for h_idx in [1..Length(req_hws_bourb)] do",
        '  if h_idx > 1 then AppendTo(out, ","); fi;',
        "  hw_b := req_hws_bourb[h_idx];;",
        f"  hw_gap := List([1..{parent_rank}], i -> 0);;",
        f"  for b in [1..{parent_rank}] do hw_gap[enum_L[b]] := hw_b[b]; od;;",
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
        '  AppendTo(out, "],\\"terms\\":[");',
        "  for t_idx in [1..Length(br[1])] do",
        '    if t_idx > 1 then AppendTo(out, ","); fi;',
        "    w_raw := br[1][t_idx];;",
        "    mult := br[2][t_idx];;",
        '    AppendTo(out, "{\\"mult\\":", mult, ",\\"factor_weights\\":[");',
        "    for a in [1..Length(ct_K.enumeration)] do",
        '      if a > 1 then AppendTo(out, ","); fi;',
        "      en := ct_K.enumeration[a];;",
        '      AppendTo(out, "[");',
        "      for j in [1..Length(en)] do",
        '        if j > 1 then AppendTo(out, ","); fi;',
        "        AppendTo(out, w_raw[en[j]]);",
        "      od;",
        '      AppendTo(out, "]");',
        "    od;",
        '    AppendTo(out, "],\\"factor_dims\\":[");',
        "    for a in [1..Length(ct_K.enumeration)] do",
        '      if a > 1 then AppendTo(out, ","); fi;',
        "      en := ct_K.enumeration[a];;",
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

def _pair_to_frac(pair: Sequence[int]) -> Fraction:
    return Fraction(int(pair[0]), int(pair[1]))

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
    resolved_bin = shutil.which(gap_binary)
    if resolved_bin is None:
        raise FileNotFoundError(
            f"GAP executable {gap_binary!r} not found on PATH. "
            "Install GAP with the SLA package."
        )

    parent_fam, parent_rk = parse_simple_cartan(parent_cartan_type)
    target_simple, _ = canonicalize_cartan_spec(subgroup_cartan_type)

    with tempfile.TemporaryDirectory(prefix="gap_sla_branch_") as tmpdir:
        out_path = Path(tmpdir) / "sla_result.json"
        script_path = Path(tmpdir) / "sla_branch.g"
        script_text = build_gap_sla_branching_script(
            parent_fam,
            parent_rk,
            embedding,
            target_simple,
            parent_hws_bourbaki,
            str(out_path),
        )
        script_path.write_text(script_text, encoding="utf-8")

        proc = subprocess.run(
            [resolved_bin, "-q", "-b", "--quitonbreak", str(script_path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0 or not out_path.exists():
            raise RuntimeError(
                f"GAP SLA exited with code {proc.returncode}.\n"
                f"STDOUT: {proc.stdout.strip()}\nSTDERR: {proc.stderr.strip()}"
            )
        raw_json = out_path.read_text(encoding="utf-8")
        data = json.loads(raw_json)

    if not data.get("ok", False):
        raise RuntimeError(f"GAP SLA script reported error: {data.get('error')}")

    simple_factors = tuple((str(f[0]), int(f[1])) for f in data["simple_factors"])
    dynkin_indices = tuple(_pair_to_frac(p) for p in data["dynkin_indices"])
    proj_mat = [[_pair_to_frac(cell) for cell in row] for row in data["projection_matrix"]]
    bilinear_mats = tuple(
        [[_pair_to_frac(cell) for cell in row] for row in mat]
        for mat in data["factor_bilinear_mats"]
    )

    branching_map: dict[tuple[int, ...], list[BranchingTerm]] = {}
    for entry in data["branchings"]:
        p_hw = tuple(int(x) for x in entry["parent_hw"])
        terms = [
            BranchingTerm(
                factor_weights=tuple(tuple(int(x) for x in fw) for fw in t["factor_weights"]),
                factor_dims=tuple(int(d) for d in t["factor_dims"]),
                u1_charges=tuple(_pair_to_frac(q) for q in t["u1_charges"]),
                multiplicity=int(t["mult"]),
            )
            for t in entry["terms"]
        ]
        branching_map[p_hw] = terms

    return SlaBranchingAnalysis(
        parent_type=str(data["parent_type"]),
        subgroup_semisimple_type_raw=str(data["subgroup_semisimple_type"]),
        simple_factors=simple_factors,
        u1_dim=int(data["u1_dim"]),
        dynkin_embedding_indices=dynkin_indices,
        projection_matrix_bourbaki=proj_mat,
        factor_bilinear_mats=bilinear_mats,
        branching_by_parent_hw=branching_map,
        raw_json=raw_json,
        gap_script=script_text,
    )

# =============================================================================
# 4. Branching-Rule Comparator (with Optional 1D U(1) Normalization Alignment)
# =============================================================================

def _compare_branching_rule(
    expected_rule: ReductiveBranchingRule,
    actual_terms: Sequence[BranchingTerm],
    *,
    u1_matching: Literal["exact", "up_to_nonzero_scale", "ignore_u1"] = "up_to_nonzero_scale",
) -> Optional[dict[str, Any]]:
    """
    Compare a proposed AlgebraicSpec branching rule against GAP SLA ground truth.
    Returns None on exact match, or a minimal counterexample diff dict on mismatch.
    """
    exp_counter: Counter[tuple[tuple[int, ...], tuple[Fraction, ...]]] = Counter()
    for child, mult in expected_rule.children:
        q_tup = (
            ()
            if u1_matching == "ignore_u1"
            else tuple(q.to_fraction() for q in child.u1_charges)
        )
        exp_counter[(tuple(child.dynkin_labels), q_tup)] += mult

    # If u1_matching == "up_to_nonzero_scale" and t == 1, align GAP's arbitrary
    # rational U(1) basis vector to the proposal's normalization using a single
    # consistent nonzero scale factor s in Q^\times.
    scale_candidates: list[Optional[Fraction]] = [Fraction(1, 1)]
    if u1_matching == "up_to_nonzero_scale" and actual_terms and len(actual_terms[0].u1_charges) == 1:
        exp_by_dynkin: dict[tuple[int, ...], list[Fraction]] = {}
        for (dynk, q_tup), _ in exp_counter.items():
            if q_tup and q_tup[0] != 0:
                exp_by_dynkin.setdefault(dynk, []).append(q_tup[0])

        found_scales: set[Fraction] = set()
        for t in actual_terms:
            q_act = t.u1_charges[0]
            if q_act != 0 and t.flat_dynkin in exp_by_dynkin:
                for q_exp in exp_by_dynkin[t.flat_dynkin]:
                    found_scales.add(q_exp / q_act)
        if found_scales:
            scale_candidates = sorted(found_scales)

    best_diff: Optional[dict[str, Any]] = None
    for scale in scale_candidates:
        act_counter: Counter[tuple[tuple[int, ...], tuple[Fraction, ...]]] = Counter()
        for t in actual_terms:
            if u1_matching == "ignore_u1":
                q_tup: tuple[Fraction, ...] = ()
            elif scale is not None and len(t.u1_charges) == 1:
                q_tup = (t.u1_charges[0] * scale,)
            else:
                q_tup = t.u1_charges
            act_counter[(t.flat_dynkin, q_tup)] += t.multiplicity

        if act_counter == exp_counter:
            return None

        missing = {
            f"{list(k[0])}|{[str(q) for q in k[1]]}": v
            for k, v in (exp_counter - act_counter).items()
        }
        extra = {
            f"{list(k[0])}|{[str(q) for q in k[1]]}": v
            for k, v in (act_counter - exp_counter).items()
        }
        diff = {
            "violation": "BRANCHING_RULE_MISMATCH",
            "parent_irrep": expected_rule.parent_irrep,
            "tested_u1_scale": str(scale),
            "expected_not_in_gap": missing,
            "gap_not_in_expected": extra,
        }
        if best_diff is None or (len(missing) + len(extra)) < (
            len(best_diff["expected_not_in_gap"]) + len(best_diff["gap_not_in_expected"])
        ):
            best_diff = diff

    return best_diff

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
) -> tuple[VerificationCertificate, Optional[SlaBranchingAnalysis], Optional[AnomalyReport]]:
    """
    Verify an AlgebraicSpec coset embedding G -> H = K (+) u(1)^t using GAP SLA:
      1. Subalgebra Cartan classification & U(1) centralizer rank match.
      2. Optional Dynkin embedding index verification.
      3. Exact Branching(L, K, [cc,] hw) match against spec.branching_rules.
      4. Exact 5-channel 4D gauge/gravitational/Witten anomaly cancellation on
         the branched chiral_spectrum.
    """
    checked_axioms = [
        "SLA_SUBALGEBRA_CARTAN_MATCH",
        "SLA_PROJECTION_AND_BRANCHING",
        "GAUGE_CUBIC_ANOMALY_FREE",
        "MIXED_GRAV_U1_ANOMALY_FREE",
        "WITTEN_Z2_GLOBAL_ANOMALY_FREE",
    ]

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
                verdict="TIMEOUT",
                checked_axioms=checked_axioms,
                proof_or_log_hash=hashlib.sha256(
                    f"sla_timeout:{spec.canonical_hash}:{timeout_sec}".encode("utf-8")
                ).hexdigest(),
                counterexample_witness={"violation": "GAP_SLA_TIMEOUT", "timeout_sec": timeout_sec},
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
    got_simple, _ = canonicalize_cartan_spec(analysis.subgroup_semisimple_type_raw)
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
        exp_idx = tuple(x.to_fraction() for x in spec.embedding.expected_embedding_indices)
        if analysis.dynkin_embedding_indices != exp_idx:
            failures.append({
                "violation": "DYNKIN_INDEX_MISMATCH",
                "expected_indices": [str(x) for x in exp_idx],
                "discovered_indices": [str(x) for x in analysis.dynkin_embedding_indices],
            })

    # 3. Verify every declared branching rule against GAP SLA
    for rule in spec.branching_rules:
        actual_terms = analysis.branching_by_parent_hw[tuple(rule.parent_irrep)]
        diff = _compare_branching_rule(rule, actual_terms, u1_matching=u1_matching)
        if diff is not None:
            failures.append(diff)

    # 4. Evaluate exact 5-channel anomalies on the branched chiral fermion spectrum
    anomaly_report: Optional[AnomalyReport] = None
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

    if failures:
        return (
            VerificationCertificate(
                target_hash=spec.canonical_hash,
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
        BranchingTerm(((0, 0, 0, 0, 1),), (16,), (Fraction(1),), 1),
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
                    (ReductiveIrrep(dynkin_labels=[0, 0, 0, 0, 1], u1_charges=[ExactRational(p=1, q=1)]), 1),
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
        cert_sm, an_sm, anom_sm = verify_coset_branching_and_anomalies(su5_to_sm)
        assert cert_sm.verdict == "PASS", cert_sm.counterexample_witness
        print(f"[PASS] SU(5) -> SM verified via SLA. P_bourbaki={an_sm.projection_matrix_bourbaki}")

        cert_e6, an_e6, anom_e6 = verify_coset_branching_and_anomalies(e6_to_so10)
        assert cert_e6.verdict == "PASS", cert_e6.counterexample_witness
        print(f"[PASS] E6 -> SO(10) x U(1) verified via SLA. DynkinIndex={an_e6.dynkin_embedding_indices}")

        cert_bad, _, _ = verify_coset_branching_and_anomalies(su5_anomalous)
        assert cert_bad.verdict == "FAIL"
        print(f"[PASS] Anomalous SU(5) 10-only rejected: witness={cert_bad.counterexample_witness}")

