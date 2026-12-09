from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

# Reuse ExactRational if blackboard_ast.py is alongside; otherwise define inline.
try:
    from intertwiner.blackboard_ast import ExactRational
except ImportError:
    import math

    from pydantic import model_validator

    class ExactRational(BaseModel):  # type: ignore[no-redef]
        p: int
        q: int = 1

        @model_validator(mode="after")
        def _normalize(self) -> Any:
            if self.q == 0:
                raise ValueError("Denominator cannot be zero.")
            if self.p == 0:
                self.q = 1
                return self
            if self.q < 0:
                self.p, self.q = -self.p, -self.q
            g = math.gcd(abs(self.p), self.q)
            self.p //= g
            self.q //= g
            return self

        def to_fraction(self) -> Fraction:
            return Fraction(self.p, self.q)

# =============================================================================
# 1. Minimal Blackboard Interface Models (Compatible with Schema Definitions)
# =============================================================================

class AlgebraicSpecRef(BaseModel):
    """Subset of AlgebraicSpec fields required by the GAP Lie verifier."""
    canonical_hash: str
    clifford_signature: tuple[int, int, int] = (0, 0, 0)
    cartan_type: str
    subgroup_cartan: str | None = None

class DynamicalSpecRef(BaseModel):
    """Subset of DynamicalInvariantSpec fields required by the GAP Lie verifier."""
    canonical_hash: str
    generator_names: list[str] | None = None
    structure_constants: dict[str, ExactRational] = Field(default_factory=dict)

class VerificationCertificate(BaseModel):
    target_hash: str
    verifier_engine: Literal[
        "SYMPY",
        "GAP",
        "GAP_SLA",
        "GAP_SLA_CHAIN",
        "CHAIN_COMPLEX",
        "FP64_INTEGRATOR",
        "PYTORCH_SPINOR",
        "STIM_OOD",
        "LEAN4",
        "SAGEMATH",
    ] = "GAP"
    verdict: Literal["PASS", "FAIL", "TIMEOUT", "UNDECIDED"]
    checked_axioms: list[str]
    proof_or_log_hash: str
    counterexample_witness: dict[str, Any] | None = None

# =============================================================================
# 2. Structure-Constant Parsing & Exact Mathematical Helpers
# =============================================================================

# Accepts keys like "1,2->3", "0,1->2", "T1,T2->T3", "E+,E-->H", "(1,2,3)", or "f^3_{1,2}"
_ARROW_KEY_RE = re.compile(r"^\s*([^,\s]+)\s*,\s*([^,\s]+?)\s*->\s*([^\s]+)\s*$")
_TUPLE_KEY_RE = re.compile(r"^\s*\(?\s*([^,\s()]+)\s*,\s*([^,\s()]+)\s*,\s*([^,\s()]+)\s*\)?\s*$")
_LATEX_KEY_RE = re.compile(
    r"^\s*f\^\{?([^\s{}]+)\}?\s*_\{\s*"
    r"(?:([^,\s{}]+)\s*(?:,|\s+)\s*([^,\s{}]+)|([^\s,{}])([^\s,{}]))"
    r"\s*\}\s*$"
)

def _parse_sc_key(key: str) -> tuple[str, str, str]:
    """Parse a structure constant key into (a, b, c) representing f^c_{a,b}."""
    if m := _ARROW_KEY_RE.match(key):
        return m.group(1), m.group(2), m.group(3)
    if m := _LATEX_KEY_RE.match(key):
        if m.group(2) is not None and m.group(3) is not None:
            return m.group(2), m.group(3), m.group(1)
        return m.group(4), m.group(5), m.group(1)
    if m := _TUPLE_KEY_RE.match(key):
        return m.group(1), m.group(2), m.group(3)
    raise ValueError(
        f"Unrecognized structure_constants key {key!r}. "
        "Expected 'a,b->c', '(a,b,c)', or 'f^c_{{a,b}}'."
    )

def normalize_structure_constants(
    raw_sc: dict[str, ExactRational],
    generator_names: Sequence[str] | None = None,
) -> tuple[list[str], dict[tuple[int, int, int], Fraction], dict[str, Any] | None]:
    """
    Convert string-keyed f^c_{a,b} into 1-indexed GAP coordinates and verify
    exact antisymmetry (f^c_{a,a} == 0 and f^c_{a,b} + f^c_{b,a} == 0).

    Note:
        GAP's ``LieAlgebraByStructureConstants(Rationals, T)`` operates strictly
        over ``Q``. Structure constants with irrational coefficients (such as
        standard Gell-Mann ``su(3)`` containing ``sqrt(3)/2``) must be
        transformed to a rational/Chevalley basis before calling this verifier.

    Returns (ordered_generator_names, tensor_dict, antisymmetry_witness_or_None).
    """
    parsed: list[tuple[str, str, str, Fraction]] = []
    seen_tokens: list[str] = []

    for k, val in raw_sc.items():
        a_tok, b_tok, c_tok = _parse_sc_key(k)
        frac = val.to_fraction() if isinstance(val, ExactRational) else Fraction(val)
        parsed.append((a_tok, b_tok, c_tok, frac))
        for tok in (a_tok, b_tok, c_tok):
            if tok not in seen_tokens:
                seen_tokens.append(tok)

    if generator_names is not None:
        names = list(generator_names)
        if len(set(names)) != len(names):
            seen_gen: set[str] = set()
            dups: list[str] = []
            for name in names:
                if name in seen_gen and name not in dups:
                    dups.append(name)
                seen_gen.add(name)
            raise ValueError(f"Duplicate generator_names are not allowed: {dups}")
        missing = [t for t in seen_tokens if t not in names]
        if missing:
            raise ValueError(f"Structure constants reference undeclared generators: {missing}")
    else:
        # Sort numerically only for canonical non-negative integers (no leading zeros)
        # with compact index span (avoid fabricating phantom central U(1)s on sparse IDs).
        if seen_tokens and all(re.fullmatch(r"0|[1-9]\d*", t) for t in seen_tokens):
            int_tokens = sorted({int(t) for t in seen_tokens})
            # Only fill contiguous indices when the numbering actually starts at 0 or 1
            if int_tokens[0] in (0, 1):
                start = int_tokens[0]
                span = int_tokens[-1] - start + 1
                if span <= max(32, 2 * len(int_tokens)):
                    names = [str(i) for i in range(start, int_tokens[-1] + 1)]
                else:
                    names = [str(i) for i in int_tokens]
            else:
                names = [str(i) for i in int_tokens]
        else:
            names = sorted(seen_tokens)

    idx_of = {name: i + 1 for i, name in enumerate(names)}  # 1-based for GAP

    # Accumulate explicit entries and verify antisymmetry before passing to GAP
    explicit: dict[tuple[int, int, int], Fraction] = {}
    for a_s, b_s, c_s, frac in parsed:
        ai, bi, ci = idx_of[a_s], idx_of[b_s], idx_of[c_s]
        if ai == bi and frac != 0:
            return names, {}, {
                "violation": "ANTISYMMETRY_DIAGONAL",
                "generator": a_s,
                "output_generator": c_s,
                "value": str(frac),
            }
        if (ai, bi, ci) in explicit and explicit[(ai, bi, ci)] != frac:
            return names, {}, {
                "violation": "DUPLICATE_CONFLICTING_ENTRY",
                "a": a_s, "b": b_s, "c": c_s,
                "first": str(explicit[(ai, bi, ci)]),
                "second": str(frac),
            }
        explicit[(ai, bi, ci)] = frac

    full_tensor: dict[tuple[int, int, int], Fraction] = {}
    for (ai, bi, ci), frac in explicit.items():
        if ai == bi:
            continue
        if (bi, ai, ci) in explicit:
            if explicit[(bi, ai, ci)] + frac != 0:
                return names, {}, {
                    "violation": "ANTISYMMETRY_PAIR",
                    "a": names[ai - 1], "b": names[bi - 1], "c": names[ci - 1],
                    "f_ab_c": str(frac),
                    "f_ba_c": str(explicit[(bi, ai, ci)]),
                    "sum": str(frac + explicit[(bi, ai, ci)]),
                }
        if frac != 0:
            full_tensor[(ai, bi, ci)] = frac
            full_tensor[(bi, ai, ci)] = -frac

    return names, full_tensor, None

def compute_jacobiator(
    tensor: dict[tuple[int, int, int], Fraction],
    dim: int,
    i: int,
    j: int,
    k: int,
) -> dict[int, Fraction]:
    """
    Compute exact Jacobiator coordinates:
        J^m_{ijk} = sum_r ( f^r_{jk} f^m_{ir} + f^r_{ki} f^m_{jr} + f^r_{ij} f^m_{kr} )
    for 1-based indices (i, j, k). Returns nonzero {m: value}.
    """
    nonzero: dict[int, Fraction] = {}
    for m in range(1, dim + 1):
        acc = Fraction(0, 1)
        for r in range(1, dim + 1):
            acc += tensor.get((j, k, r), Fraction(0)) * tensor.get((i, r, m), Fraction(0))
            acc += tensor.get((k, i, r), Fraction(0)) * tensor.get((j, r, m), Fraction(0))
            acc += tensor.get((i, j, r), Fraction(0)) * tensor.get((k, r, m), Fraction(0))
        if acc != 0:
            nonzero[m] = acc
    return nonzero

def exact_symmetric_inertia(matrix: Sequence[Sequence[Fraction]]) -> tuple[int, int, int]:
    """
    Compute exact real Sylvester inertia (n_pos, n_neg, n_zero) of a symmetric
    rational matrix via exact Q-congruence diagonalization (P^T K P = D).
    Zero floating-point error; invariant under all GL(n, R) basis changes.
    """
    n = len(matrix)
    for r, row in enumerate(matrix):
        if len(row) != n:
            raise ValueError(
                f"Expected square {n}x{n} matrix for exact_symmetric_inertia, "
                f"got row {r} of length {len(row)}."
            )
    M = [[Fraction(matrix[r][c]) for c in range(n)] for r in range(n)]
    for r in range(n):
        for c in range(r + 1, n):
            if M[r][c] != M[c][r]:
                raise ValueError(
                    f"Matrix is not symmetric at ({r}, {c}): {M[r][c]} != {M[c][r]}."
                )
    n_pos = n_neg = n_zero = 0

    for k in range(n):
        # 1. Search for a nonzero diagonal pivot in trailing submatrix
        piv = next((i for i in range(k, n) if M[i][i] != 0), None)

        if piv is None:
            # 2. All trailing diagonals are 0: find any nonzero off-diagonal (i, j)
            pair: tuple[int, int] | None = None
            for i in range(k, n):
                for j in range(i + 1, n):
                    if M[i][j] != 0:
                        pair = (i, j)
                        break
                if pair is not None:
                    break

            if pair is None:
                n_zero += n - k
                break

            # Congruence C = I + E_{j,i} maps M[i][i] -> M[i][i] + 2*M[i][j] + M[j][j] = 2*M[i][j] != 0
            i, j = pair
            for c in range(k, n):
                M[i][c] += M[j][c]
            for r in range(k, n):
                M[r][i] += M[r][j]
            piv = i

        # Swap pivot row/col into position k
        if piv != k:
            M[k], M[piv] = M[piv], M[k]
            for r in range(n):
                M[r][k], M[r][piv] = M[r][piv], M[r][k]

        d = M[k][k]
        if d > 0:
            n_pos += 1
        else:
            n_neg += 1

        # Symmetric Schur complement update on trailing submatrix
        for r in range(k + 1, n):
            if M[r][k] == 0:
                continue
            factor = M[r][k] / d
            for c in range(r, n):
                val = M[r][c] - factor * M[k][c]
                M[r][c] = val
                M[c][r] = val
            M[r][k] = Fraction(0)
            M[k][r] = Fraction(0)

    return (n_pos, n_neg, n_zero)

def so_killing_signature(p: int, q: int) -> tuple[int, int, int]:
    """
    Exact Killing form inertia (n_pos, n_neg, n_zero) of so(p, q) = spin(p, q):
      - Maximal compact subalgebra so(p) + so(q): negative-definite, dim C(p,2) + C(q,2)
      - Non-compact boost sector: positive-definite, dim p * q
    """
    if p < 0 or q < 0:
        raise ValueError(f"Clifford signature (p, q) must be non-negative, got ({p}, {q}).")
    if p + q < 2:
        return (0, 0, 0)
    if p + q == 2:
        return (0, 0, 1)  # Abelian so(2) or so(1,1)
    n_pos = p * q
    n_neg = (p * (p - 1)) // 2 + (q * (q - 1)) // 2
    return (n_pos, n_neg, 0)

# =============================================================================
# 3. Canonical Cartan Type Normalization (Low-Rank Isomorphisms + U(1) Factors)
# =============================================================================

_CARTAN_TOKEN_RE = re.compile(
    r"(?P<fam>[A-Za-z]+)\s*(?:\(\s*(?P<rk_p>\d+)\s*\)|(?P<rk>\d+))(?:\s*\^\s*(?P<exp>\d+))?"
)
_CARTAN_SEP_RE = re.compile(r"^(?:\s*(?:\(\+\)|\+|,|⊕|×|\*)\s*|\s+[xX]\s+|\s+)$")

def canonicalize_cartan_spec(spec_str: str) -> tuple[tuple[str, ...], int]:
    """
    Normalize Cartan strings like 'A2 + A1 + U1', 'D3', 'B2 A1', 'D2',
    'U(1)^2', 'A1^3', 'U(2)' into:
      (sorted_simple_factors, abelian_u1_dim)
    Applies exact low-rank Lie-algebra isomorphisms over C:
      B1 = C1 = A1, D1 = U1, D2 = A1 + A1, C2 = B2, D3 = A3,
      U(n) = A_{n-1} + U(1) for n >= 2.

    Raises ValueError on empty, 'fail', malformed, or out-of-domain specs.
    """
    stripped = spec_str.strip()
    if not stripped:
        raise ValueError("Cartan specification cannot be empty.")
    if stripped.lower() == "fail":
        raise ValueError("Invalid Cartan specification: 'fail'.")

    simple: list[str] = []
    abelian_dim = 0
    pos = 0
    n_tokens = 0

    while pos < len(stripped):
        m = _CARTAN_TOKEN_RE.match(stripped, pos)
        if m is None:
            raise ValueError(
                f"Unparseable Cartan specification {spec_str!r} near {stripped[pos:]!r}."
            )
        n_tokens += 1
        fam_raw = m.group("fam")
        fam = fam_raw.upper()
        rank_s = m.group("rk_p") if m.group("rk_p") is not None else m.group("rk")
        rank = int(rank_s)
        exp_s = m.group("exp")
        exp = int(exp_s) if exp_s is not None else 1
        if exp < 1 or exp > 1024:
            raise ValueError(
                f"Cartan factor exponent must be in [1, 1024] in {spec_str!r}, got {exp}."
            )

        if fam == "U":
            if rank < 1:
                raise ValueError(f"Invalid U(n) rank {rank} in {spec_str!r}; expected n >= 1.")
            if rank == 1:
                abelian_dim += exp
            else:
                # u(n) = su(n) (+) u(1) = A_{n-1} (+) u(1)
                simple.extend([f"A{rank - 1}"] * exp)
                abelian_dim += exp
        elif fam == "T":
            if rank < 1:
                raise ValueError(f"Invalid torus rank T{rank} in {spec_str!r}; expected rank >= 1.")
            abelian_dim += rank * exp
        elif fam == "A":
            if rank < 1:
                raise ValueError(f"Invalid Cartan rank A{rank} in {spec_str!r}; expected rank >= 1.")
            simple.extend([f"A{rank}"] * exp)
        elif fam == "B":
            if rank < 1:
                raise ValueError(f"Invalid Cartan rank B{rank} in {spec_str!r}; expected rank >= 1.")
            simple.extend((["A1"] if rank == 1 else [f"B{rank}"]) * exp)
        elif fam == "C":
            if rank < 1:
                raise ValueError(f"Invalid Cartan rank C{rank} in {spec_str!r}; expected rank >= 1.")
            if rank == 1:
                simple.extend(["A1"] * exp)
            elif rank == 2:
                simple.extend(["B2"] * exp)
            else:
                simple.extend([f"C{rank}"] * exp)
        elif fam == "D":
            if rank < 1:
                raise ValueError(f"Invalid Cartan rank D{rank} in {spec_str!r}; expected rank >= 1.")
            if rank == 1:
                abelian_dim += exp
            elif rank == 2:
                simple.extend(["A1", "A1"] * exp)
            elif rank == 3:
                simple.extend(["A3"] * exp)
            else:
                simple.extend([f"D{rank}"] * exp)
        elif fam == "E":
            if rank not in {6, 7, 8}:
                raise ValueError(f"Invalid Cartan rank E{rank} in {spec_str!r}; expected 6, 7, or 8.")
            simple.extend([f"E{rank}"] * exp)
        elif fam == "F":
            if rank != 4:
                raise ValueError(f"Invalid Cartan rank F{rank} in {spec_str!r}; expected F4.")
            simple.extend(["F4"] * exp)
        elif fam == "G":
            if rank != 2:
                raise ValueError(f"Invalid Cartan rank G{rank} in {spec_str!r}; expected G2.")
            simple.extend(["G2"] * exp)
        else:
            raise ValueError(f"Unknown Cartan family token {fam_raw}{rank_s!r} in {spec_str!r}.")

        pos = m.end()
        if pos < len(stripped):
            next_m = _CARTAN_TOKEN_RE.search(stripped, pos)
            if next_m is None:
                raise ValueError(
                    f"Trailing unparseable characters {stripped[pos:]!r} in {spec_str!r}."
                )
            sep = stripped[pos : next_m.start()]
            if not _CARTAN_SEP_RE.match(sep):
                raise ValueError(
                    f"Invalid separator {sep!r} between Cartan factors in {spec_str!r}."
                )
            pos = next_m.start()

    if n_tokens == 0:
        raise ValueError(f"No valid Cartan tokens found in {spec_str!r}.")

    return (tuple(sorted(simple)), abelian_dim)

# =============================================================================
# 4. GAP Script Generator & Subprocess Driver
# =============================================================================

def validate_and_escape_gap_path(path: str) -> str:
    """Reject control characters and quotes, and escape backslashes for GAP string literals."""
    if not path:
        raise ValueError("GAP output path cannot be empty.")
    for ch in path:
        if ord(ch) < 32 or ord(ch) == 127:
            raise ValueError(
                f"GAP path contains forbidden control character {ch!r} (code {ord(ch)})."
            )
        if ch in {'"', "'"}:
            raise ValueError(
                f"GAP path contains forbidden quote character {ch!r}."
            )
    return path.replace("\\", "\\\\")

@dataclass(frozen=True)
class GapLieAnalysis:
    dim: int
    jacobi_ok: bool
    jacobi_counterexample: tuple[int, int, int] | None
    killing_matrix: list[list[Fraction]]
    killing_signature: tuple[int, int, int]
    radical_dim: int
    center_dim: int
    is_abelian: bool
    is_solvable: bool
    is_reductive: bool
    semisimple_dim: int
    semisimple_type_raw: str
    canonical_simple_factors: tuple[str, ...]
    raw_json: str
    gap_script: str
    semisimple_type_failed: bool = False

def build_gap_verification_script(
    dim: int,
    tensor: dict[tuple[int, int, int], Fraction],
    out_json_path: str,
) -> str:
    """
    Generate a side-effect-free GAP script from validated integers/rationals only.
    No raw user strings are interpolated into GAP source code.
    """
    if dim < 0:
        raise ValueError(f"Lie algebra dimension must be non-negative, got {dim}.")

    # Group upper-triangular pairs (i < j) for SetEntrySCTable
    pair_entries: dict[tuple[int, int], list[tuple[Fraction, int]]] = {}
    for (i, j, k), coeff in sorted(tensor.items()):
        if not (1 <= i <= dim and 1 <= j <= dim and 1 <= k <= dim):
            raise ValueError(
                f"Structure constant index {(i, j, k)} out of bounds 1..{dim}."
            )
        if i < j and coeff != 0:
            pair_entries.setdefault((i, j), []).append((coeff, k))

    lines: list[str] = [
        f"T := EmptySCTable({int(dim)}, 0, \"antisymmetric\");;",
    ]
    for (i, j), terms in sorted(pair_entries.items()):
        flat_args = ", ".join(f"{c.numerator}/{c.denominator}, {k}" for c, k in terms)
        lines.append(f"SetEntrySCTable(T, {i}, {j}, [{flat_args}]);;")

    escaped_path = validate_and_escape_gap_path(out_json_path)
    lines.extend([
        f'out := OutputTextFile("{escaped_path}", false);;',
        "SetPrintFormattingStatus(out, false);;",
        "jac := TestJacobi(T);;",
        "if jac <> true then",
        '  AppendTo(out, "{\\"jacobi_ok\\":false,\\"jacobi_triple\\":[", jac[1], ",", jac[2], ",", jac[3], "]}");',
        "else",
        "  L := LieAlgebraByStructureConstants(Rationals, T);;",
        "  B := Basis(L);;",
        "  K := KillingMatrix(B);;",
        "  R := LieSolvableRadical(L);;",
        "  Zc := LieCentre(L);;",
        "  rad_dim := Dimension(R);;",
        "  ctr_dim := Dimension(Zc);;",
        "  is_ab := IsLieAbelian(L);;",
        "  is_solv := IsLieSolvable(L);;",
        "  is_red := (rad_dim = ctr_dim);;",
        "  ss_type_failed := false;;",
        "  if is_solv then",
        "    ss_dim := 0;;",
        '    ss_type := "";;',
        "  else",
        "    lev := LeviMalcevDecomposition(L);;",
        "    S := lev[1];;",
        "    ss_dim := Dimension(S);;",
        "    if ss_dim > 0 then",
        "      ss_type := SemiSimpleType(S);;",
        "      if ss_type = fail then",
        "        ss_type_failed := true;;",
        '        ss_type := "fail";;',
        "      fi;;",
        "    else",
        '      ss_type := "";;',
        "    fi;;",
        "  fi;;",
        '  AppendTo(out, "{\\"jacobi_ok\\":true,\\"dim\\":", Dimension(L));',
        '  AppendTo(out, ",\\"radical_dim\\":", rad_dim);',
        '  AppendTo(out, ",\\"center_dim\\":", ctr_dim);',
        '  AppendTo(out, ",\\"is_abelian\\":", is_ab);',
        '  AppendTo(out, ",\\"is_solvable\\":", is_solv);',
        '  AppendTo(out, ",\\"is_reductive\\":", is_red);',
        '  AppendTo(out, ",\\"semisimple_dim\\":", ss_dim);',
        '  AppendTo(out, ",\\"semisimple_type_failed\\":", ss_type_failed);',
        '  AppendTo(out, ",\\"semisimple_type\\":\\"", ss_type, "\\"");',
        '  AppendTo(out, ",\\"killing_matrix\\":[");',
        "  for r in [1..Length(K)] do",
        '    if r > 1 then AppendTo(out, ","); fi;',
        '    AppendTo(out, "[");',
        "    for c in [1..Length(K[r])] do",
        '      if c > 1 then AppendTo(out, ","); fi;',
        '      AppendTo(out, "[", NumeratorRat(K[r][c]), ",", DenominatorRat(K[r][c]), "]");',
        "    od;",
        '    AppendTo(out, "]");',
        "  od;",
        '  AppendTo(out, "]}");',
        "fi;;",
        "CloseStream(out);;",
        "QUIT;",
    ])
    return "\n".join(lines) + "\n"

def run_gap_lie_analysis(
    dim: int,
    tensor: dict[tuple[int, int, int], Fraction],
    *,
    gap_binary: str = "gap",
    timeout_sec: float = 30.0,
) -> GapLieAnalysis:
    """
    Execute GAP in quiet batch mode and parse the exact rational analysis.

    Requires rational structure constants over ``Q`` (GAP's
    ``LieAlgebraByStructureConstants(Rationals, T)``).
    """
    resolved_bin = shutil.which(gap_binary)
    if resolved_bin is None:
        raise FileNotFoundError(
            f"GAP executable {gap_binary!r} not found on PATH. "
            "Install GAP (e.g., `sudo apt install gap` or `conda install -c conda-forge gap`)."
        )

    with tempfile.TemporaryDirectory(prefix="gap_lie_verify_") as tmpdir:
        out_path = Path(tmpdir) / "result.json"
        script_path = Path(tmpdir) / "verify.g"
        script_text = build_gap_verification_script(dim, tensor, str(out_path))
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
            raise RuntimeError(
                f"GAP exited with code {proc.returncode}.\n"
                f"STDOUT: {stdout.strip()}\nSTDERR: {stderr.strip()}"
            )

        raw_json = out_path.read_text(encoding="utf-8")
        data = json.loads(raw_json)

    if not data["jacobi_ok"]:
        t = data["jacobi_triple"]
        return GapLieAnalysis(
            dim=dim,
            jacobi_ok=False,
            jacobi_counterexample=(int(t[0]), int(t[1]), int(t[2])),
            killing_matrix=[],
            killing_signature=(0, 0, dim),
            radical_dim=0,
            center_dim=0,
            is_abelian=False,
            is_solvable=False,
            is_reductive=False,
            semisimple_dim=0,
            semisimple_type_raw="",
            canonical_simple_factors=(),
            raw_json=raw_json,
            gap_script=script_text,
            semisimple_type_failed=False,
        )

    killing_mat = [
        [Fraction(int(num), int(den)) for num, den in row]
        for row in data["killing_matrix"]
    ]
    signature = exact_symmetric_inertia(killing_mat)
    ss_dim = int(data["semisimple_dim"])
    ss_raw = str(data["semisimple_type"]).strip()
    ss_failed = bool(data.get("semisimple_type_failed", False)) or (
        ss_raw.lower() == "fail"
    ) or (ss_dim > 0 and not ss_raw)

    if ss_failed:
        simple_factors: tuple[str, ...] = ()
    elif ss_raw:
        simple_factors, _ = canonicalize_cartan_spec(ss_raw)
    else:
        simple_factors = ()

    return GapLieAnalysis(
        dim=int(data["dim"]),
        jacobi_ok=True,
        jacobi_counterexample=None,
        killing_matrix=killing_mat,
        killing_signature=signature,
        radical_dim=int(data["radical_dim"]),
        center_dim=int(data["center_dim"]),
        is_abelian=bool(data["is_abelian"]),
        is_solvable=bool(data["is_solvable"]),
        is_reductive=bool(data["is_reductive"]),
        semisimple_dim=ss_dim,
        semisimple_type_raw=ss_raw,
        canonical_simple_factors=simple_factors,
        raw_json=raw_json,
        gap_script=script_text,
        semisimple_type_failed=ss_failed,
    )

# =============================================================================
# 5. Blackboard Verification Gate: DynamicalInvariantSpec vs AlgebraicSpec
# =============================================================================

def verify_structure_constants_against_algebraic_spec(
    dynamical_spec: DynamicalSpecRef,
    algebraic_spec: AlgebraicSpecRef,
    *,
    compare_against: Literal["cartan_type", "subgroup_cartan"] = "cartan_type",
    expected_killing_signature: tuple[int, int, int] | None = None,
    real_form_policy: Literal[
        "compact", "lorentzian_clifford", "semisimple_any", "reductive_any"
    ] = "compact",
    gap_binary: str = "gap",
    timeout_sec: float = 30.0,
) -> tuple[VerificationCertificate, GapLieAnalysis | None]:
    """
    Verify DynamicalInvariantSpec.structure_constants against AlgebraicSpec via GAP.

    Note:
        Structure constants must be exact rationals over ``Q`` (irrational bases
        such as Gell-Mann ``su(3)`` must be transformed to a rational basis).

    Checks:
      1. Exact bracket antisymmetry (f^c_{ab} = -f^c_{ba}, f^c_{aa} = 0).
      2. Exact Jacobi identity via GAP TestJacobi(T).
      3. Reductivity / semisimplicity & exact Killing form inertia (n_+, n_-, n_0),
         when required by ``real_form_policy`` or ``expected_killing_signature``.
      4. Canonicalized Cartan classification match (incl. low-rank isomorphisms and U(1) center).
    """
    checks_killing = (
        expected_killing_signature is not None or real_form_policy != "reductive_any"
    )
    checked_axioms = [
        "LIE_ANTISYMMETRY",
        "JACOBI_IDENTITY",
        *(["KILLING_FORM_SIGNATURE"] if checks_killing else []),
        "CARTAN_CLASSIFICATION_MATCH",
    ]

    if (
        expected_killing_signature is None
        and real_form_policy == "lorentzian_clifford"
        and compare_against == "subgroup_cartan"
    ):
        raise ValueError(
            "real_form_policy='lorentzian_clifford' compares against the parent "
            "clifford_signature and cannot be used with compare_against='subgroup_cartan' "
            "unless expected_killing_signature is explicitly provided."
        )

    target_cartan_str = (
        algebraic_spec.subgroup_cartan
        if compare_against == "subgroup_cartan"
        else algebraic_spec.cartan_type
    )
    if not target_cartan_str:
        raise ValueError(f"AlgebraicSpec.{compare_against} is empty or None.")

    expected_simple, expected_u1_dim = canonicalize_cartan_spec(target_cartan_str)

    # Step 1: Normalize and check antisymmetry before invoking GAP
    names, tensor, antisym_witness = normalize_structure_constants(
        dynamical_spec.structure_constants,
        generator_names=dynamical_spec.generator_names,
    )
    dim = len(names)

    if antisym_witness is not None:
        log_hash = hashlib.sha256(
            json.dumps(antisym_witness, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return VerificationCertificate(
            target_hash=dynamical_spec.canonical_hash,
            verdict="FAIL",
            checked_axioms=["LIE_ANTISYMMETRY"],
            proof_or_log_hash=log_hash,
            counterexample_witness=antisym_witness,
        ), None

    if dim == 0:
        empty_witness: dict[str, Any] = {
            "violation": "EMPTY_ALGEBRA",
            "expected_cartan": target_cartan_str,
        }
        return VerificationCertificate(
            target_hash=dynamical_spec.canonical_hash,
            verdict="FAIL",
            checked_axioms=["LIE_ANTISYMMETRY"],
            proof_or_log_hash=hashlib.sha256(b"empty").hexdigest(),
            counterexample_witness=empty_witness,
        ), None

    # Step 2: Execute GAP subprocess
    try:
        analysis = run_gap_lie_analysis(
            dim, tensor, gap_binary=gap_binary, timeout_sec=timeout_sec
        )
    except subprocess.TimeoutExpired:
        return VerificationCertificate(
            target_hash=dynamical_spec.canonical_hash,
            verdict="TIMEOUT",
            checked_axioms=["LIE_ANTISYMMETRY"],
            proof_or_log_hash=hashlib.sha256(
                f"timeout:{dynamical_spec.canonical_hash}:{timeout_sec}".encode()
            ).hexdigest(),
            counterexample_witness={"violation": "GAP_TIMEOUT", "timeout_sec": timeout_sec},
        ), None
    except (FileNotFoundError, RuntimeError, json.JSONDecodeError) as exc:
        err_witness: dict[str, Any] = {
            "violation": "GAP_EXECUTION_OR_PARSE_ERROR",
            "error_type": type(exc).__name__,
            "detail": str(exc),
        }
        return VerificationCertificate(
            target_hash=dynamical_spec.canonical_hash,
            verdict="UNDECIDED",
            checked_axioms=["LIE_ANTISYMMETRY"],
            proof_or_log_hash=hashlib.sha256(
                f"gap_error:{dynamical_spec.canonical_hash}:{exc}".encode()
            ).hexdigest(),
            counterexample_witness=err_witness,
        ), None

    log_hash = hashlib.sha256(
        (analysis.gap_script + "\n---\n" + analysis.raw_json).encode("utf-8")
    ).hexdigest()

    # Step 3: Gate on Jacobi identity
    if not analysis.jacobi_ok:
        assert analysis.jacobi_counterexample is not None
        i, j, k = analysis.jacobi_counterexample
        jac_vec = compute_jacobiator(tensor, dim, i, j, k)
        jac_witness: dict[str, Any] = {
            "violation": "JACOBI_IDENTITY_FAILED",
            "failing_triple_1based": [i, j, k],
            "failing_generators": [names[i - 1], names[j - 1], names[k - 1]],
            "jacobiator_nonzero_components": {
                names[m - 1]: str(val) for m, val in jac_vec.items()
            },
        }
        return VerificationCertificate(
            target_hash=dynamical_spec.canonical_hash,
            verdict="FAIL",
            checked_axioms=["LIE_ANTISYMMETRY", "JACOBI_IDENTITY"],
            proof_or_log_hash=log_hash,
            counterexample_witness=jac_witness,
        ), analysis

    # Step 3b: Handle GAP SemiSimpleType(S) = fail (e.g. non-split rational real form)
    if analysis.semisimple_type_failed:
        if not analysis.is_reductive:
            return VerificationCertificate(
                target_hash=dynamical_spec.canonical_hash,
                verdict="FAIL",
                checked_axioms=["LIE_ANTISYMMETRY", "JACOBI_IDENTITY"],
                proof_or_log_hash=log_hash,
                counterexample_witness={
                    "algebraic_spec_hash": algebraic_spec.canonical_hash,
                    "discovered_killing_signature": list(analysis.killing_signature),
                    "failures": [{
                        "violation": "NON_REDUCTIVE_RADICAL",
                        "radical_dim": analysis.radical_dim,
                        "center_dim": analysis.center_dim,
                        "semisimple_type": analysis.semisimple_type_raw,
                    }],
                },
            ), analysis
        undecided_witness: dict[str, Any] = {
            "violation": "GAP_SEMISIMPLE_TYPE_UNDECIDED",
            "semisimple_dim": analysis.semisimple_dim,
            "gap_semisimple_type_raw": analysis.semisimple_type_raw,
            "discovered_killing_signature": list(analysis.killing_signature),
            "detail": (
                "GAP SemiSimpleType(S) returned fail (non-split rational real form); "
                "cannot certify Cartan classification."
            ),
        }
        return VerificationCertificate(
            target_hash=dynamical_spec.canonical_hash,
            verdict="UNDECIDED",
            checked_axioms=["LIE_ANTISYMMETRY", "JACOBI_IDENTITY"],
            proof_or_log_hash=log_hash,
            counterexample_witness=undecided_witness,
        ), analysis

    # Step 4: Gate on Cartan classification & reductivity (Levi decomposition)
    failures: list[dict[str, Any]] = []

    if not analysis.is_reductive:
        failures.append({
            "violation": "NON_REDUCTIVE_RADICAL",
            "radical_dim": analysis.radical_dim,
            "center_dim": analysis.center_dim,
            "semisimple_type": analysis.semisimple_type_raw,
        })

    if (
        analysis.canonical_simple_factors != expected_simple
        or analysis.center_dim != expected_u1_dim
    ):
        failures.append({
            "violation": "CARTAN_TYPE_MISMATCH",
            "expected_simple_factors": list(expected_simple),
            "expected_u1_dim": expected_u1_dim,
            "discovered_simple_factors": list(analysis.canonical_simple_factors),
            "discovered_center_dim": analysis.center_dim,
            "discovered_radical_dim": analysis.radical_dim,
            "gap_semisimple_type_raw": analysis.semisimple_type_raw,
        })

    # Step 5: Gate on Killing form signature (real-form discrimination)
    n_pos, n_neg, n_zero = analysis.killing_signature
    target_sig = expected_killing_signature

    if target_sig is None and real_form_policy == "lorentzian_clifford":
        p, q, r = algebraic_spec.clifford_signature
        if r != 0:
            failures.append({
                "violation": "DEGENERATE_CLIFFORD_SIGNATURE",
                "clifford_signature": [p, q, r],
            })
        else:
            target_sig = so_killing_signature(p, q)

    if target_sig is not None:
        if analysis.killing_signature != target_sig:
            failures.append({
                "violation": "KILLING_SIGNATURE_MISMATCH",
                "expected_signature": list(target_sig),
                "discovered_signature": [n_pos, n_neg, n_zero],
            })
    elif real_form_policy == "compact":
        # Compact reductive Lie algebra: Killing form is negative-definite on S and 0 on Z(L)
        if n_pos != 0 or n_zero != expected_u1_dim:
            failures.append({
                "violation": "NON_COMPACT_REAL_FORM",
                "policy": "compact",
                "discovered_signature": [n_pos, n_neg, n_zero],
                "expected_n_pos": 0,
                "expected_n_zero": expected_u1_dim,
            })
    elif real_form_policy == "semisimple_any":
        if n_zero != 0:
            failures.append({
                "violation": "DEGENERATE_KILLING_FORM",
                "discovered_signature": [n_pos, n_neg, n_zero],
            })

    if failures:
        return VerificationCertificate(
            target_hash=dynamical_spec.canonical_hash,
            verdict="FAIL",
            checked_axioms=checked_axioms,
            proof_or_log_hash=log_hash,
            counterexample_witness={
                "algebraic_spec_hash": algebraic_spec.canonical_hash,
                "discovered_killing_signature": [n_pos, n_neg, n_zero],
                "failures": failures,
            },
        ), analysis

    return VerificationCertificate(
        target_hash=dynamical_spec.canonical_hash,
        verdict="PASS",
        checked_axioms=checked_axioms,
        proof_or_log_hash=log_hash,
        counterexample_witness=None,
    ), analysis

# =============================================================================
# 6. Self-Test: so(3) vs sl(2,R), Broken Jacobi, and so(3,1) Lorentz
# =============================================================================

if __name__ == "__main__":
    # Exact offline checks (run even without GAP installed)
    assert exact_symmetric_inertia([
        [Fraction(0), Fraction(4), Fraction(0)],
        [Fraction(4), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(8)],
    ]) == (2, 1, 0), "sl(2,R) Chevalley Killing inertia failed"
    assert so_killing_signature(3, 1) == (3, 3, 0)
    assert canonicalize_cartan_spec("D2") == (("A1", "A1"), 0)
    assert canonicalize_cartan_spec("A2 + A1 + U1") == (("A1", "A2"), 1)
    assert canonicalize_cartan_spec("D3") == (("A3",), 0)
    assert canonicalize_cartan_spec("U(2)") == (("A1",), 1)
    assert canonicalize_cartan_spec("U(1)^2") == ((), 2)
    assert canonicalize_cartan_spec("A1^3") == (("A1", "A1", "A1"), 0)
    print("[PASS] Exact rational inertia and Cartan isomorphism normalizer verified.")

    # Test cases for live GAP verification
    su2_sc = {
        "T1,T2->T3": ExactRational(p=1, q=1),
        "T2,T3->T1": ExactRational(p=1, q=1),
        "T3,T1->T2": ExactRational(p=1, q=1),
    }
    sl2r_sc = {
        "H,E->E": ExactRational(p=2, q=1),
        "H,F->F": ExactRational(p=-2, q=1),
        "E,F->H": ExactRational(p=1, q=1),
    }
    broken_jacobi_sc = {
        "T1,T2->T3": ExactRational(p=1, q=1),
        "T2,T3->T1": ExactRational(p=1, q=1),
        "T3,T1->T1": ExactRational(p=1, q=1),  # Deliberate Jacobi defect
    }

    alg_su2 = AlgebraicSpecRef(canonical_hash="alg_a1_compact", cartan_type="A1")

    if shutil.which("gap") is None:
        print("[INFO] `gap` binary not found on PATH; printing generated GAP script preview:")
        _names_preview, tensor_preview, _antisym_preview = normalize_structure_constants(
            su2_sc, ["T1", "T2", "T3"]
        )
        print(build_gap_verification_script(3, tensor_preview, "/tmp/result.json"))
    else:
        # 1. Compact su(2) == A1 with Killing signature (0, 3, 0) -> PASS
        cert1, an1 = verify_structure_constants_against_algebraic_spec(
            DynamicalSpecRef(canonical_hash="dyn_su2", generator_names=["T1", "T2", "T3"], structure_constants=su2_sc),
            alg_su2,
            real_form_policy="compact",
        )
        assert cert1.verdict == "PASS" and an1 is not None and an1.killing_signature == (0, 3, 0)
        print(f"[PASS] su(2) verified: Cartan={an1.semisimple_type_raw}, Killing={an1.killing_signature}")

        # 2. Split sl(2,R) == A1 but Killing signature (2, 1, 0) -> FAIL compact policy
        cert2, an2 = verify_structure_constants_against_algebraic_spec(
            DynamicalSpecRef(canonical_hash="dyn_sl2r", generator_names=["H", "E", "F"], structure_constants=sl2r_sc),
            alg_su2,
            real_form_policy="compact",
        )
        assert cert2.verdict == "FAIL" and an2 is not None and an2.killing_signature == (2, 1, 0)
        print(f"[PASS] sl(2,R) rejected under compact policy: witness={cert2.counterexample_witness}")

        # 3. Broken Jacobi -> FAIL with exact triple & Jacobiator residual
        cert3, _an3 = verify_structure_constants_against_algebraic_spec(
            DynamicalSpecRef(canonical_hash="dyn_bad", generator_names=["T1", "T2", "T3"], structure_constants=broken_jacobi_sc),
            alg_su2,
        )
        assert cert3.verdict == "FAIL"
        print(f"[PASS] Broken Jacobi caught: witness={cert3.counterexample_witness}")

