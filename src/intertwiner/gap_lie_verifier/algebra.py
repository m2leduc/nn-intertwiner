from __future__ import annotations

import re
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from intertwiner.blackboard_ast import ExactRational

# =============================================================================
# 2. Structure-Constant Parsing & Exact Mathematical Helpers
# =============================================================================

# Accepts keys like "1,2->3", "0,1->2", "T1,T2->T3", "E+,E-->H", "(1,2,3)", or "f^3_{1,2}"
_ARROW_KEY_RE = re.compile(r"^\s*([^,\s]+)\s*,\s*([^,\s]+?)\s*->\s*([^\s]+)\s*$")
_TUPLE_KEY_RE = re.compile(
    r"^\s*(?:"
    r"\(\s*([^,\s()]+)\s*,\s*([^,\s()]+)\s*,\s*([^,\s()]+)\s*\)"
    r"|([^,\s()]+)\s*,\s*([^,\s()]+)\s*,\s*([^,\s()]+)"
    r")\s*$"
)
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
        if m.group(1) is not None:
            return m.group(1), m.group(2), m.group(3)
        return m.group(4), m.group(5), m.group(6)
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


def simple_cartan_dim(token: str) -> int:
    """Return exact Lie algebra dimension for a canonical simple Cartan token like 'A2', 'D5', 'E6'."""
    fam = token[0].upper()
    rk = int(token[1:])
    if fam == "A":
        return rk * (rk + 2)
    if fam in {"B", "C"}:
        return rk * (2 * rk + 1)
    if fam == "D":
        return rk * (2 * rk - 1)
    exceptional = {("E", 6): 78, ("E", 7): 133, ("E", 8): 248, ("F", 4): 52, ("G", 2): 14}
    if (fam, rk) in exceptional:
        return exceptional[(fam, rk)]
    raise ValueError(f"Unsupported simple Cartan token {token!r}.")
