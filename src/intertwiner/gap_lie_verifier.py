from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, Optional, Sequence, Union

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
        def _normalize(self) -> "ExactRational":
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
    subgroup_cartan: Optional[str] = None

class DynamicalSpecRef(BaseModel):
    """Subset of DynamicalInvariantSpec fields required by the GAP Lie verifier."""
    canonical_hash: str
    generator_names: Optional[list[str]] = None
    structure_constants: dict[str, ExactRational] = Field(default_factory=dict)

class VerificationCertificate(BaseModel):
    target_hash: str
    verifier_engine: Literal["SYMPY", "GAP", "SAGEMATH", "FP64_INTEGRATOR", "STIM_OOD", "LEAN4"] = "GAP"
    verdict: Literal["PASS", "FAIL", "TIMEOUT", "UNDECIDED"]
    checked_axioms: list[str]
    proof_or_log_hash: str
    counterexample_witness: Optional[dict[str, Any]] = None

# =============================================================================
# 2. Structure-Constant Parsing & Exact Mathematical Helpers
# =============================================================================

# Accepts keys like "1,2->3", "0,1->2", "T1,T2->T3", "(1,2,3)", or "f^3_{1,2}"
_ARROW_KEY_RE = re.compile(r"^\s*([^,\s]+)\s*,\s*([^,\s->]+)\s*->\s*([^\s]+)\s*$")
_TUPLE_KEY_RE = re.compile(r"^\s*\(?\s*([^,\s()]+)\s*,\s*([^,\s()]+)\s*,\s*([^,\s()]+)\s*\)?\s*$")
_LATEX_KEY_RE = re.compile(r"^\s*f\^\{?([^\s{}]+)\}?\s*_\{\s*([^,\s{}]+)\s*,?\s*([^,\s{}]+)\s*\}\s*$")

def _parse_sc_key(key: str) -> tuple[str, str, str]:
    """Parse a structure constant key into (a, b, c) representing f^c_{a,b}."""
    if m := _ARROW_KEY_RE.match(key):
        return m.group(1), m.group(2), m.group(3)
    if m := _LATEX_KEY_RE.match(key):
        return m.group(2), m.group(3), m.group(1)
    if m := _TUPLE_KEY_RE.match(key):
        return m.group(1), m.group(2), m.group(3)
    raise ValueError(
        f"Unrecognized structure_constants key {key!r}. "
        "Expected 'a,b->c', '(a,b,c)', or 'f^c_{{a,b}}'."
    )

def normalize_structure_constants(
    raw_sc: dict[str, ExactRational],
    generator_names: Optional[Sequence[str]] = None,
) -> tuple[list[str], dict[tuple[int, int, int], Fraction], Optional[dict[str, Any]]]:
    """
    Convert string-keyed f^c_{a,b} into 1-indexed GAP coordinates and verify
    exact antisymmetry (f^c_{a,a} == 0 and f^c_{a,b} + f^c_{b,a} == 0).

    Returns (ordered_generator_names, tensor_dict, antisymmetry_witness_or_None).
    """
    parsed: list[tuple[str, str, str, Fraction]] = []
    seen_tokens: list[str] = []

    for k, val in raw_sc.items():
        a, b, c = _parse_sc_key(k)
        frac = val.to_fraction() if isinstance(val, ExactRational) else Fraction(val)
        parsed.append((a, b, c, frac))
        for tok in (a, b, c):
            if tok not in seen_tokens:
                seen_tokens.append(tok)

    if generator_names is not None:
        names = list(generator_names)
        missing = [t for t in seen_tokens if t not in names]
        if missing:
            raise ValueError(f"Structure constants reference undeclared generators: {missing}")
    else:
        # Sort numerically if all tokens are integer indices, else lexicographically
        if seen_tokens and all(re.fullmatch(r"\d+", t) for t in seen_tokens):
            int_tokens = sorted({int(t) for t in seen_tokens})
            # Support 0-indexed (0..d-1) or 1-indexed (1..d) contiguous generators
            start = 0 if int_tokens[0] == 0 else 1
            names = [str(i) for i in range(start, int_tokens[-1] + 1)]
        else:
            names = sorted(seen_tokens)

    idx_of = {name: i + 1 for i, name in enumerate(names)}  # 1-based for GAP

    # Accumulate explicit entries and verify antisymmetry before passing to GAP
    explicit: dict[tuple[int, int, int], Fraction] = {}
    for a_s, b_s, c_s, frac in parsed:
        a, b, c = idx_of[a_s], idx_of[b_s], idx_of[c_s]
        if a == b and frac != 0:
            return names, {}, {
                "violation": "ANTISYMMETRY_DIAGONAL",
                "generator": a_s,
                "output_generator": c_s,
                "value": str(frac),
            }
        if (a, b, c) in explicit and explicit[(a, b, c)] != frac:
            return names, {}, {
                "violation": "DUPLICATE_CONFLICTING_ENTRY",
                "a": a_s, "b": b_s, "c": c_s,
                "first": str(explicit[(a, b, c)]),
                "second": str(frac),
            }
        explicit[(a, b, c)] = frac

    full_tensor: dict[tuple[int, int, int], Fraction] = {}
    for (a, b, c), frac in explicit.items():
        if a == b:
            continue
        if (b, a, c) in explicit:
            if explicit[(b, a, c)] + frac != 0:
                return names, {}, {
                    "violation": "ANTISYMMETRY_PAIR",
                    "a": names[a - 1], "b": names[b - 1], "c": names[c - 1],
                    "f_ab_c": str(frac),
                    "f_ba_c": str(explicit[(b, a, c)]),
                    "sum": str(frac + explicit[(b, a, c)]),
                }
        if frac != 0:
            full_tensor[(a, b, c)] = frac
            full_tensor[(b, a, c)] = -frac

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
    M = [[Fraction(matrix[r][c]) for c in range(n)] for r in range(n)]
    n_pos = n_neg = n_zero = 0

    for k in range(n):
        # 1. Search for a nonzero diagonal pivot in trailing submatrix
        piv = next((i for i in range(k, n) if M[i][i] != 0), None)

        if piv is None:
            # 2. All trailing diagonals are 0: find any nonzero off-diagonal (i, j)
            pair: Optional[tuple[int, int]] = None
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

_CARTAN_TOKEN_RE = re.compile(r"([A-Za-z]+)\s*\(?(\d+)\)?")

def canonicalize_cartan_spec(spec_str: str) -> tuple[tuple[str, ...], int]:
    """
    Normalize Cartan strings like 'A2 + A1 + U1', 'D3', 'B2 A1', 'D2' into:
      (sorted_simple_factors, abelian_u1_dim)
    Applies exact low-rank Lie-algebra isomorphisms over C:
      B1 = C1 = A1, D1 = U1, D2 = A1 + A1, C2 = B2, D3 = A3.
    """
    simple: list[str] = []
    abelian_dim = 0

    for family_raw, rank_s in _CARTAN_TOKEN_RE.findall(spec_str):
        fam = family_raw.upper()
        rank = int(rank_s)

        if fam in {"U", "T"}:
            # U1 -> 1 abelian dim; T3 -> 3-torus abelian dim
            abelian_dim += rank
        elif fam == "A":
            simple.append(f"A{rank}")
        elif fam == "B":
            simple.append("A1" if rank == 1 else f"B{rank}")
        elif fam == "C":
            if rank == 1:
                simple.append("A1")
            elif rank == 2:
                simple.append("B2")
            else:
                simple.append(f"C{rank}")
        elif fam == "D":
            if rank == 1:
                abelian_dim += 1
            elif rank == 2:
                simple.extend(["A1", "A1"])
            elif rank == 3:
                simple.append("A3")
            else:
                simple.append(f"D{rank}")
        elif fam in {"E", "F", "G"}:
            simple.append(f"{fam}{rank}")
        else:
            raise ValueError(f"Unknown Cartan family token {family_raw}{rank_s!r} in {spec_str!r}")

    return (tuple(sorted(simple)), abelian_dim)

# =============================================================================
# 4. GAP Script Generator & Subprocess Driver
# =============================================================================

@dataclass(frozen=True)
class GapLieAnalysis:
    dim: int
    jacobi_ok: bool
    jacobi_counterexample: Optional[tuple[int, int, int]]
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

def build_gap_verification_script(
    dim: int,
    tensor: dict[tuple[int, int, int], Fraction],
    out_json_path: str,
) -> str:
    """
    Generate a side-effect-free GAP script from validated integers/rationals only.
    No raw user strings are interpolated into GAP source code.
    """
    # Group upper-triangular pairs (i < j) for SetEntrySCTable
    pair_entries: dict[tuple[int, int], list[tuple[Fraction, int]]] = {}
    for (i, j, k), coeff in sorted(tensor.items()):
        if i < j and coeff != 0:
            pair_entries.setdefault((i, j), []).append((coeff, k))

    lines: list[str] = [
        f"T := EmptySCTable({dim}, 0, \"antisymmetric\");;",
    ]
    for (i, j), terms in sorted(pair_entries.items()):
        flat_args = ", ".join(f"{c.numerator}/{c.denominator}, {k}" for c, k in terms)
        lines.append(f"SetEntrySCTable(T, {i}, {j}, [{flat_args}]);;")

    escaped_path = out_json_path.replace("\\", "\\\\").replace('"', '\\"')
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
        "  Z := LieCentre(L);;",
        "  rad_dim := Dimension(R);;",
        "  ctr_dim := Dimension(Z);;",
        "  is_ab := IsLieAbelian(L);;",
        "  is_solv := IsLieSolvable(L);;",
        "  is_red := (rad_dim = ctr_dim);;",
        "  if is_solv then",
        "    ss_dim := 0;;",
        '    ss_type := "";;',
        "  else",
        "    lev := LeviMalcevDecomposition(L);;",
        "    S := lev[1];;",
        "    ss_dim := Dimension(S);;",
        "    if ss_dim > 0 then",
        "      ss_type := SemiSimpleType(S);;",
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
    """Execute GAP in quiet batch mode and parse the exact rational analysis."""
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

        proc = subprocess.run(
            [resolved_bin, "-q", "-b", "--quitonbreak", str(script_path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )

        if proc.returncode != 0 or not out_path.exists():
            raise RuntimeError(
                f"GAP exited with code {proc.returncode}.\n"
                f"STDOUT: {proc.stdout.strip()}\nSTDERR: {proc.stderr.strip()}"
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
        )

    killing_mat = [
        [Fraction(int(num), int(den)) for num, den in row]
        for row in data["killing_matrix"]
    ]
    signature = exact_symmetric_inertia(killing_mat)
    ss_raw = str(data["semisimple_type"]).strip()
    simple_factors, _ = canonicalize_cartan_spec(ss_raw) if ss_raw else ((), 0)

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
        semisimple_dim=int(data["semisimple_dim"]),
        semisimple_type_raw=ss_raw,
        canonical_simple_factors=simple_factors,
        raw_json=raw_json,
        gap_script=script_text,
    )

# =============================================================================
# 5. Blackboard Verification Gate: DynamicalInvariantSpec vs AlgebraicSpec
# =============================================================================

def verify_structure_constants_against_algebraic_spec(
    dynamical_spec: DynamicalSpecRef,
    algebraic_spec: AlgebraicSpecRef,
    *,
    compare_against: Literal["cartan_type", "subgroup_cartan"] = "cartan_type",
    expected_killing_signature: Optional[tuple[int, int, int]] = None,
    real_form_policy: Literal[
        "compact", "lorentzian_clifford", "semisimple_any", "reductive_any"
    ] = "compact",
    gap_binary: str = "gap",
    timeout_sec: float = 30.0,
) -> tuple[VerificationCertificate, Optional[GapLieAnalysis]]:
    """
    Verify DynamicalInvariantSpec.structure_constants against AlgebraicSpec via GAP.

    Checks:
      1. Exact bracket antisymmetry (f^c_{ab} = -f^c_{ba}, f^c_{aa} = 0).
      2. Exact Jacobi identity via GAP TestJacobi(T).
      3. Reductivity / semisimplicity & exact Killing form inertia (n_+, n_-, n_0).
      4. Canonicalized Cartan classification match (incl. low-rank isomorphisms and U(1) center).
    """
    checked_axioms = [
        "LIE_ANTISYMMETRY",
        "JACOBI_IDENTITY",
        "KILLING_FORM_SIGNATURE",
        "CARTAN_CLASSIFICATION_MATCH",
    ]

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
        witness = {"violation": "EMPTY_ALGEBRA", "expected_cartan": target_cartan_str}
        return VerificationCertificate(
            target_hash=dynamical_spec.canonical_hash,
            verdict="FAIL",
            checked_axioms=["LIE_ANTISYMMETRY"],
            proof_or_log_hash=hashlib.sha256(b"empty").hexdigest(),
            counterexample_witness=witness,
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
            checked_axioms=checked_axioms,
            proof_or_log_hash=hashlib.sha256(
                f"timeout:{dynamical_spec.canonical_hash}:{timeout_sec}".encode("utf-8")
            ).hexdigest(),
            counterexample_witness={"violation": "GAP_TIMEOUT", "timeout_sec": timeout_sec},
        ), None

    log_hash = hashlib.sha256(
        (analysis.gap_script + "\n---\n" + analysis.raw_json).encode("utf-8")
    ).hexdigest()

    # Step 3: Gate on Jacobi identity
    if not analysis.jacobi_ok:
        assert analysis.jacobi_counterexample is not None
        i, j, k = analysis.jacobi_counterexample
        jac_vec = compute_jacobiator(tensor, dim, i, j, k)
        witness = {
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
            counterexample_witness=witness,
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
        _, tensor, _ = normalize_structure_constants(su2_sc, ["T1", "T2", "T3"])
        print(build_gap_verification_script(3, tensor, "/tmp/result.json"))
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
        cert3, _ = verify_structure_constants_against_algebraic_spec(
            DynamicalSpecRef(canonical_hash="dyn_bad", generator_names=["T1", "T2", "T3"], structure_constants=broken_jacobi_sc),
            alg_su2,
        )
        assert cert3.verdict == "FAIL"
        print(f"[PASS] Broken Jacobi caught: witness={cert3.counterexample_witness}")

