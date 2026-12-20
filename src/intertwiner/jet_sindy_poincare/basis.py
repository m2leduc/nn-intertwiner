from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from intertwiner.blackboard_ast import (
    ExactRational,
    ExprAST,
    Op,
    Rat,
    Sym,
    canonicalize_ast,
)


@dataclass(frozen=True)
class BasisTerm:
    """Exponents tuple (integer powers, supporting -1 for inverse RG couplings)."""
    exponents: tuple[int, ...]

    @property
    def total_degree(self) -> int:
        return sum(abs(e) for e in self.exponents)

    def to_ast(self, names: Sequence[str]) -> ExprAST:
        factors: list[ExprAST] = []
        for name, exp in zip(names, self.exponents, strict=True):
            if exp == 1:
                factors.append(Sym(name))
            elif exp != 0:
                factors.append(Op("pow", Sym(name), Rat(exp)))
        if not factors:
            return Rat(1)
        return factors[0] if len(factors) == 1 else ExprAST(op="mul", args=factors)

def build_basis_terms(
    n_vars: int,
    max_poly_degree: int,
    *,
    include_constant: bool = True,
    include_inverse: bool = False,
    x_data: np.ndarray | None = None,
) -> list[BasisTerm]:
    """Generate graded-lex ordered polynomial terms + optional single-variable inverse terms x_i^{-1}.

    Note: ``include_inverse=True`` generates only single-variable Laurent terms
    ``x_i^{-1}`` (when ``min(|x_i|) > 1e-8``), not mixed rational monomials such
    as ``x_i^{-1} x_j`` or higher negative powers ``x_i^{-k}`` (``k >= 2``).
    """
    terms: list[BasisTerm] = []
    start_deg = 0 if include_constant else 1

    # Optionally include single-variable inverse powers x_i^{-1} (crucial for RG flows)
    if include_inverse and x_data is not None:
        min_abs = np.min(np.abs(x_data), axis=0)
        for i in range(n_vars):
            if min_abs[i] > 1e-8:
                exp = [0] * n_vars
                exp[i] = -1
                terms.append(BasisTerm(tuple(exp)))

    for deg in range(start_deg, max_poly_degree + 1):
        # Generate all non-negative integer tuples summing to deg
        for combo in itertools.combinations_with_replacement(range(n_vars), deg):
            exp = [0] * n_vars
            for idx in combo:
                exp[idx] += 1
            terms.append(BasisTerm(tuple(exp)))
    return terms

def eval_basis_and_jacobian(
    X: np.ndarray, terms: Sequence[BasisTerm]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluate basis matrix Phi(X) of shape (M, P) and exact partial derivatives
    dPhi(X) of shape (M, P, N) where dPhi[m, p, j] = d(phi_p)/d(x_j) at X[m].
    """
    M, N = X.shape
    P = len(terms)
    Phi = np.ones((M, P), dtype=np.float64)
    dPhi = np.zeros((M, P, N), dtype=np.float64)

    for p, term in enumerate(terms):
        exps = term.exponents
        val = np.ones(M, dtype=np.float64)
        for j, e in enumerate(exps):
            if e != 0:
                val = val * np.power(X[:, j], e)
        Phi[:, p] = val

        for j, e in enumerate(exps):
            if e == 0:
                continue
            deriv = np.full(M, float(e), dtype=np.float64)
            for k, ek in enumerate(exps):
                ek_eff = ek - 1 if k == j else ek
                if ek_eff != 0:
                    deriv = deriv * np.power(X[:, k], ek_eff)
            dPhi[:, p, j] = deriv

    return Phi, dPhi

def rref_sparsify(mat: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """
    Row-reduce a nullspace basis matrix (r x P) to Gauss-Jordan RREF so each
    extracted invariant or symmetry generator is maximally sparse and readable.
    Uses scale-aware tolerances by normalizing rows to unit infinity norm first.
    """
    A = mat.astype(np.float64).copy()
    if A.size == 0:
        return A
    rows, cols = A.shape
    # Normalize each nonzero row by its L-inf norm so tolerance is scale-invariant
    row_max = np.max(np.abs(A), axis=1)
    nz_rows = row_max > 0.0
    if not np.any(nz_rows):
        return A[:0]
    A = A[nz_rows] / row_max[nz_rows, None]
    rows = A.shape[0]

    r = 0
    for c in range(cols):
        if r >= rows:
            break
        piv_rel = int(np.argmax(np.abs(A[r:, c])))
        piv = r + piv_rel
        row_scale = max(float(np.max(np.abs(A[piv]))), 1.0)
        if abs(A[piv, c]) < tol * row_scale:
            continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        A[r] = A[r] / A[r, c]
        for i in range(rows):
            if i != r and abs(A[i, c]) > tol * max(float(np.max(np.abs(A[i]))), 1.0):
                A[i] -= A[i, c] * A[r]
        r += 1

    # Scale-aware zeroing per row
    for i in range(rows):
        r_max = float(np.max(np.abs(A[i])))
        if r_max > 0.0:
            A[i, np.abs(A[i]) < tol * r_max] = 0.0
    keep = np.linalg.norm(A, axis=1) > tol
    return np.asarray(A[keep], dtype=np.float64)

def float_to_rational_safe(
    val: float,
    *,
    strict_tol: float = 1e-6,
    max_denom: int = 10**4,
    zero_tol: float = 1e-15,
) -> ExactRational:
    """Preserve nonzero coefficients above zero_tol within the requested relative tolerance."""
    return ExactRational.quantize(val, tol=strict_tol, max_denominator=max_denom, zero_tol=zero_tol)


def _snap_coeffs_to_rationals_with_residual(
    coeffs: Sequence[float],
    *,
    terms: Sequence[BasisTerm] | None = None,
    make_monic: bool = True,
    coeff_tol: float = 1e-8,
    rat_tol: float = 1e-6,
    max_denom: int = 10**4,
    active_mask: Sequence[bool] | None = None,
) -> tuple[list[ExactRational], np.ndarray, float]:
    """Snap coefficients to ExactRationals and return (rationals, floats, max_rel_snapping_residual)."""
    if not math.isfinite(coeff_tol) or coeff_tol < 0:
        raise ValueError("coeff_tol must be finite and non-negative.")
    if not all(math.isfinite(c) for c in coeffs):
        raise ValueError("Non-finite SINDy coefficient before support selection.")
    if terms is not None and len(coeffs) != len(terms):
        raise ValueError("SINDy terms must match the coefficient count.")
    if active_mask is not None and len(active_mask) != len(coeffs):
        raise ValueError("SINDy active mask must match the coefficient count.")
    nz_indices = [
        i for i, c in enumerate(coeffs)
        if (active_mask is None or active_mask[i]) and abs(c) > coeff_tol
    ]
    rats = [ExactRational(p=0, q=1) for _ in coeffs]
    snapped = np.zeros(len(coeffs), dtype=np.float64)
    if not nz_indices:
        # Validate quantization parameters even when the entire row was dropped.
        float_to_rational_safe(0.0, strict_tol=rat_tol, max_denom=max_denom)
        return rats, snapped, 0.0

    # Monic normalization of a pure constant would destroy its magnitude.
    normalize = make_monic and (terms is None or any(any(terms[i].exponents) for i in nz_indices))
    scale = float(coeffs[nz_indices[0]]) if normalize else 1.0
    max_rel_err = 0.0
    for i in nz_indices:
        c_scaled = float(coeffs[i]) / scale
        if not math.isfinite(c_scaled) or c_scaled == 0:
            raise ValueError("Unrepresentable scaled SINDy coefficient.")
        rat = float_to_rational_safe(
            c_scaled, strict_tol=rat_tol, max_denom=max_denom, zero_tol=0.0
        )
        rats[i] = rat
        val_snapped = float(rat.to_fraction())
        snapped[i] = val_snapped
        max_rel_err = max(max_rel_err, abs(val_snapped - c_scaled) / abs(c_scaled))
    return rats, snapped, max_rel_err


def _snap_coeffs_to_rationals(
    coeffs: Sequence[float],
    *,
    terms: Sequence[BasisTerm] | None = None,
    make_monic: bool = True,
    coeff_tol: float = 1e-8,
    rat_tol: float = 1e-6,
    max_denom: int = 10**4,
    active_mask: Sequence[bool] | None = None,
) -> tuple[list[ExactRational], np.ndarray]:
    """Snap a coefficient vector to ExactRationals and return both rationals and float values."""
    rats, snapped, _ = _snap_coeffs_to_rationals_with_residual(
        coeffs,
        terms=terms,
        make_monic=make_monic,
        coeff_tol=coeff_tol,
        rat_tol=rat_tol,
        max_denom=max_denom,
        active_mask=active_mask,
    )
    return rats, snapped

def linear_combo_to_ast(
    coeffs: Sequence[float],
    terms: Sequence[BasisTerm],
    names: Sequence[str],
    *,
    make_monic: bool = True,
    coeff_tol: float = 1e-8,
    rat_tol: float = 1e-6,
    max_denom: int = 10**4,
    active_mask: Sequence[bool] | None = None,
) -> tuple[ExprAST, int]:
    """Convert a sparse linear combination of BasisTerms into a canonical ExprAST."""
    rats, _ = _snap_coeffs_to_rationals(
        coeffs,
        terms=terms,
        make_monic=make_monic,
        coeff_tol=coeff_tol,
        rat_tol=rat_tol,
        max_denom=max_denom,
        active_mask=active_mask,
    )
    canon = _rational_combo_to_ast(rats, terms, names, make_monic=make_monic)
    return canon, _count_ast_nodes(canon)


def _vector_field_component_with_residual(
    coeffs: np.ndarray, terms: Sequence[BasisTerm], names: Sequence[str], active_mask: np.ndarray
) -> tuple[ExprAST, np.ndarray, float]:
    """Build numeric, symbolic, and max snapping residual from the same rational coefficients."""
    rats, snapped, max_rel_err = _snap_coeffs_to_rationals_with_residual(
        coeffs.tolist(), terms=terms, make_monic=False, coeff_tol=0.0, active_mask=active_mask.tolist()
    )
    return _rational_combo_to_ast(rats, terms, names, make_monic=False), snapped, max_rel_err


def _vector_field_component(
    coeffs: np.ndarray, terms: Sequence[BasisTerm], names: Sequence[str], active_mask: np.ndarray
) -> tuple[ExprAST, np.ndarray]:
    """Build numeric and symbolic outputs from the very same rational coefficients."""
    ast, snapped, _ = _vector_field_component_with_residual(coeffs, terms, names, active_mask)
    return ast, snapped


def _rational_combo_to_ast(
    rats: Sequence[ExactRational], terms: Sequence[BasisTerm], names: Sequence[str], *, make_monic: bool
) -> ExprAST:
    ast_terms: list[ExprAST] = []

    for i, rat in enumerate(rats):
        if rat.is_zero():
            continue
        term_ast = terms[i].to_ast(names)
        if term_ast.op == "rat" and isinstance(term_ast.value, ExactRational) and term_ast.value.is_one():
            ast_terms.append(ExprAST(op="rat", value=rat))
        elif rat.is_one():
            ast_terms.append(term_ast)
        else:
            ast_terms.append(Op("mul", ExprAST(op="rat", value=rat), term_ast))

    raw = Rat(0) if not ast_terms else (ast_terms[0] if len(ast_terms) == 1 else ExprAST(op="add", args=ast_terms))
    return canonicalize_ast(raw, make_monic=make_monic)

def _count_ast_nodes(node: ExprAST) -> int:
    return 1 + sum(_count_ast_nodes(a) for a in node.args)

def _eval_ast_and_grad(
    node: ExprAST,
    names: Sequence[str],
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate an algebraic ExprAST and its exact gradient d(expr)/dx_j on X (M, N)."""
    name_to_idx = {n: i for i, n in enumerate(names)}
    M, N = X.shape

    def _rec(cur: ExprAST) -> tuple[np.ndarray, np.ndarray]:
        if cur.op == "rat":
            assert isinstance(cur.value, ExactRational)
            v = float(Fraction(cur.value.p, cur.value.q))
            return np.full(M, v, dtype=np.float64), np.zeros((M, N), dtype=np.float64)
        if cur.op == "sym":
            assert isinstance(cur.value, str)
            j = name_to_idx[cur.value]
            g = np.zeros((M, N), dtype=np.float64)
            g[:, j] = 1.0
            return X[:, j].copy(), g
        if cur.op == "add":
            val = np.zeros(M, dtype=np.float64)
            grad = np.zeros((M, N), dtype=np.float64)
            for a in cur.args:
                va, ga = _rec(a)
                val += va
                grad += ga
            return val, grad
        if cur.op == "mul":
            val = np.ones(M, dtype=np.float64)
            grad = np.zeros((M, N), dtype=np.float64)
            for a in cur.args:
                va, ga = _rec(a)
                grad = grad * va[:, None] + val[:, None] * ga
                val = val * va
            return val, grad
        if cur.op == "pow":
            base, exp = cur.args
            assert exp.op == "rat" and isinstance(exp.value, ExactRational)
            k = float(Fraction(exp.value.p, exp.value.q))
            vb, gb = _rec(base)
            if k == 0.0:
                return np.ones(M, dtype=np.float64), np.zeros((M, N), dtype=np.float64)
            val = np.power(vb, k)
            grad = (k * np.power(vb, k - 1.0))[:, None] * gb
            return val, grad
        raise ValueError(f"Unsupported ExprAST op {cur.op!r} in _eval_ast_and_grad.")

    return _rec(node)
