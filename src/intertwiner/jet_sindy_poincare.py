from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
from pydantic import BaseModel, Field

from intertwiner.blackboard_ast import (
    ExactRational,
    ExprAST,
    Op,
    Rat,
    Sym,
    ast_to_gap,
    canonicalize_ast,
    hash_expr_ast,
)
from intertwiner.rg_beta_generator import JetSpaceSample

# Optional integrations (clean pure-NumPy/PyTorch fallbacks included)
ps: Any = None
try:
    import pysindy as _pysindy_mod
    ps = _pysindy_mod
except ImportError:
    pass

_ripser_fn: Any = None
try:
    from ripser import ripser as _ripser_imported
    _ripser_fn = _ripser_imported
except ImportError:
    pass

# =============================================================================
# 1. Blackboard DynamicalInvariantSpec Schema (Matches Shared Blackboard)
# =============================================================================

class SymbolDecl(BaseModel):
    name: str
    domain: Literal["real", "complex", "integer", "gf2", "clifford_blade", "pauli", "lie_gen"] = "real"
    grade: int | None = None
    group_ref: str | None = None
    irrep_dynkin: list[int] | None = None
    scaling_dim: ExactRational | None = None

class SymmetryGenerator(BaseModel):
    name: str
    vector_field_ast: dict[str, ExprAST]
    commutator_residual_inf: float

class CandidateInvariant(BaseModel):
    expr: ExprAST
    complexity_nodes: int
    max_drift_dh_dt: float
    is_hilbert_weyl_basis: bool = False

class DynamicalInvariantSpec(BaseModel):
    source_complex_hash: str | None = None
    phase_symbols: list[SymbolDecl]
    jet_order: int
    ambient_dim: int
    intrinsic_dim_est: float
    invariant_count_gap: int
    noise_scale_plateau: tuple[float, float]
    vector_field_ast: dict[str, ExprAST] | None = None
    symmetry_generators: list[SymmetryGenerator] = Field(default_factory=list)
    structure_constants: dict[str, ExactRational] | None = None
    conserved_invariants: list[CandidateInvariant] = Field(default_factory=list)
    lyapunov_spectrum: list[float] = Field(default_factory=list)
    koopman_eigenvalues: list[tuple[float, float]] = Field(default_factory=list)
    betti_numbers: list[int] = Field(default_factory=list)

def hash_dynamical_spec(spec: DynamicalInvariantSpec) -> str:
    payload = spec.model_dump(mode="json")
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(b"dynspec:v1:" + raw).hexdigest()

# =============================================================================
# 2. JetSpaceSample Dataset Packing & Monomial/Laurent Feature Library
# =============================================================================

@dataclass(frozen=True)
class JetDataset:
    symbol_names: tuple[str, ...]
    jet_order: int
    t_list: tuple[np.ndarray, ...]      # Per-trajectory scale_log_mu arrays
    x_list: tuple[np.ndarray, ...]      # Per-trajectory (T_i, N) FP64 arrays
    xdot_list: tuple[np.ndarray, ...]   # Per-trajectory (T_i, N) FP64 arrays
    x_all: np.ndarray                   # Stacked (M, N)
    xdot_all: np.ndarray                # Stacked (M, N)

    @property
    def ambient_dim(self) -> int:
        return len(self.symbol_names)

def pack_jet_trajectories(
    trajectories: Sequence[Sequence[JetSpaceSample]],
    symbol_order: Sequence[str] | None = None,
) -> JetDataset:
    """Convert one or more JetSpaceSample trajectories into aligned FP64 arrays."""
    if not trajectories or not trajectories[0]:
        raise ValueError("At least one non-empty JetSpaceSample trajectory is required.")

    first = trajectories[0][0]
    names = tuple(symbol_order) if symbol_order is not None else tuple(sorted(first.jets.keys()))
    jet_order = min(s.jet_order for traj in trajectories for s in traj)
    if jet_order < 1:
        raise ValueError("JetSpaceSample trajectories require jet_order >= 1 (x and dx/dt).")

    t_list: list[np.ndarray] = []
    x_list: list[np.ndarray] = []
    xdot_list: list[np.ndarray] = []

    for traj in trajectories:
        if not traj:
            continue
        t_arr = np.array([s.scale_log_mu for s in traj], dtype=np.float64)
        x_arr = np.array([[s.jets[n][0] for n in names] for s in traj], dtype=np.float64)
        xdot_arr = np.array([[s.jets[n][1] for n in names] for s in traj], dtype=np.float64)
        if not (np.all(np.isfinite(t_arr)) and np.all(np.isfinite(x_arr)) and np.all(np.isfinite(xdot_arr))):
            raise ValueError("JetSpaceSample trajectory contains non-finite values (NaN/Inf).")
        t_list.append(t_arr)
        x_list.append(x_arr)
        xdot_list.append(xdot_arr)

    return JetDataset(
        symbol_names=names,
        jet_order=jet_order,
        t_list=tuple(t_list),
        x_list=tuple(x_list),
        xdot_list=tuple(xdot_list),
        x_all=np.vstack(x_list),
        xdot_all=np.vstack(xdot_list),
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
    """Generate graded-lex ordered polynomial terms + optional safe inverse terms x_i^{-1}."""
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
    return A[keep]

def float_to_rational_safe(
    val: float, *, strict_tol: float = 1e-6, max_denom: int = 10**4
) -> ExactRational:
    """Snap to exact small-denominator rational if close; else bounded by max_denom."""
    if not math.isfinite(val):
        raise ValueError(f"Cannot convert non-finite float {val!r} to ExactRational.")
    if abs(val) < 1e-12:
        return ExactRational(p=0, q=1)
    try:
        return ExactRational.from_float(val, tol=strict_tol, max_denominator=max_denom)
    except ValueError:
        frac = Fraction(val).limit_denominator(max_denom)
        return ExactRational.from_fraction(frac)

def _snap_coeffs_to_rationals(
    coeffs: Sequence[float],
    *,
    make_monic: bool = True,
    coeff_tol: float = 1e-8,
    rat_tol: float = 1e-6,
    max_denom: int = 10**4,
) -> tuple[list[ExactRational], np.ndarray]:
    """Snap a coefficient vector to ExactRationals and return both rationals and float values."""
    nz_indices = [i for i, c in enumerate(coeffs) if abs(c) > coeff_tol]
    rats = [ExactRational(p=0, q=1) for _ in coeffs]
    snapped = np.zeros(len(coeffs), dtype=np.float64)
    if not nz_indices:
        return rats, snapped

    scale = float(coeffs[nz_indices[0]]) if make_monic else 1.0
    for i in nz_indices:
        c_scaled = float(coeffs[i] / scale)
        rat = float_to_rational_safe(c_scaled, strict_tol=rat_tol, max_denom=max_denom)
        rats[i] = rat
        snapped[i] = float(rat.p) / float(rat.q)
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
) -> tuple[ExprAST, int]:
    """Convert a sparse linear combination of BasisTerms into a canonical ExprAST."""
    rats, _ = _snap_coeffs_to_rationals(
        coeffs,
        make_monic=make_monic,
        coeff_tol=coeff_tol,
        rat_tol=rat_tol,
        max_denom=max_denom,
    )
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
    canon = canonicalize_ast(raw, make_monic=make_monic)
    return canon, _count_ast_nodes(canon)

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

# =============================================================================
# 3. AI Poincare: FP64 PyTorch Noise-Conditioned Denoiser & Dimension Sweep
# =============================================================================

class NoiseConditionedDenoiser(nn.Module):
    """Residual FP64 denoiser pulling perturbed phase points back onto the manifold."""

    def __init__(self, dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x_noisy: torch.Tensor, log10_L: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([x_noisy, log10_L], dim=-1)
        return x_noisy + self.net(inp)

@dataclass(frozen=True)
class AIPoincareResult:
    ambient_dim: int
    intrinsic_dim_est: float
    invariant_count_gap: int
    noise_scale_plateau: tuple[float, float]
    sweep_L: list[float]
    sweep_dim_soft: list[float]
    sweep_dim_hard: list[int]

def estimate_intrinsic_dimension_ai_poincare(
    X_manifold: np.ndarray,
    *,
    train_steps: int = 1500,
    batch_size: int = 256,
    hidden_dim: int = 128,
    lr: float = 3e-3,
    log10_L_range: tuple[float, float] = (-2.2, -0.1),
    n_sweep: int = 14,
    n_anchors: int = 32,
    n_probes: int = 128,
    seed: int = 42,
    device: torch.device | None = None,
) -> AIPoincareResult:
    """
    AI Poincare (Liu & Tegmark) intrinsic manifold dimension estimator in FP64:
      1. Standardizes active coordinates of X_manifold.
      2. Trains a noise-conditioned residual denoiser over log-uniform L.
      3. Evaluates pulled-back probe covariance eigenvalues (eig / L^2) across L.
      4. Finds the widest stable integer plateau to emit (d_est, gap, plateau).
    """
    rng = np.random.default_rng(seed)

    M, N = X_manifold.shape
    train_steps = max(0, int(train_steps))
    n_sweep = max(1, int(n_sweep))
    n_probes = max(2, int(n_probes))
    n_anchors = max(1, int(n_anchors))
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Standardize active coordinates; constant coordinates stay 0
    mean = np.mean(X_manifold, axis=0)
    std = np.std(X_manifold, axis=0)
    active_mask = std > 1e-10
    n_active = int(np.sum(active_mask))

    if M == 0 or n_active == 0:
        return AIPoincareResult(
            ambient_dim=N,
            intrinsic_dim_est=0.0,
            invariant_count_gap=N,
            noise_scale_plateau=(10.0 ** log10_L_range[0], 10.0 ** log10_L_range[1]),
            sweep_L=[],
            sweep_dim_soft=[],
            sweep_dim_hard=[],
        )

    Z_act = (X_manifold[:, active_mask] - mean[active_mask]) / std[active_mask]
    Z_t = torch.tensor(Z_act, dtype=torch.float64, device=dev)

    fork_devices = [dev] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(seed)
        model = NoiseConditionedDenoiser(n_active, hidden_dim=hidden_dim).to(
            device=dev, dtype=torch.float64
        )
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, train_steps))

        lo_log, hi_log = log10_L_range
        model.train()
        for _ in range(train_steps):
            idx = torch.randint(0, M, (batch_size,), device=dev)
            z_clean = Z_t[idx]
            logL = torch.empty((batch_size, 1), dtype=torch.float64, device=dev).uniform_(lo_log, hi_log)
            L = torch.pow(10.0, logL)
            z_noisy = z_clean + L * torch.randn_like(z_clean)

            z_pred = model(z_noisy, logL)
            # Scale-invariant MSE so small-L and large-L regimes train with equal weight
            loss = torch.mean(((z_pred - z_clean) / L) ** 2)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

        # Sweep noise scales and measure pulled-back local covariance eigenvalues / L^2
        model.eval()
        anchor_indices = rng.choice(M, size=min(n_anchors, M), replace=False)
        anchors = Z_t[anchor_indices]  # (A, n_active)
        A = anchors.shape[0]

        log_grid = np.linspace(lo_log + 0.15, hi_log - 0.05, n_sweep)
        sweep_L: list[float] = []
        sweep_soft: list[float] = []
        sweep_hard: list[int] = []

        with torch.no_grad():
            for log_l_val in log_grid:
                L_val = float(10.0 ** log_l_val)
                eps = torch.randn((A, n_probes, n_active), dtype=torch.float64, device=dev)
                z_probe = anchors.unsqueeze(1) + L_val * eps  # (A, P, n_active)
                logL_in = torch.full((A * n_probes, 1), log_l_val, dtype=torch.float64, device=dev)

                z_pulled = model(z_probe.reshape(A * n_probes, n_active), logL_in).reshape(A, n_probes, n_active)
                z_centered = z_pulled - z_pulled.mean(dim=1, keepdim=True)
                cov = torch.matmul(z_centered.transpose(1, 2), z_centered) / float(n_probes - 1)
                eigvals = torch.linalg.eigvalsh(cov) / (L_val ** 2)  # (A, n_active)
                eigvals_clipped = torch.clamp(eigvals, min=0.0, max=1.0)

                d_soft_per_anchor = eigvals_clipped.sum(dim=-1).cpu().numpy()
                d_hard_per_anchor = (eigvals > 0.25).sum(dim=-1).cpu().numpy()

                sweep_L.append(L_val)
                sweep_soft.append(float(np.median(d_soft_per_anchor)))
                sweep_hard.append(int(np.round(np.median(d_hard_per_anchor))))

    # Identify widest stable integer plateau (breaking ties by minimum soft-dim variance)
    best_run: tuple[int, int] = (0, len(sweep_hard) - 1)
    best_score: tuple[int, float] = (-1, -1e9)
    start = 0
    while start < len(sweep_hard):
        end = start
        while end + 1 < len(sweep_hard) and sweep_hard[end + 1] == sweep_hard[start]:
            end += 1
        run_len = end - start + 1
        run_var = float(np.var(sweep_soft[start : end + 1]))
        score = (run_len, -run_var)
        if score > best_score:
            best_score = score
            best_run = (start, end)
        start = end + 1

    i0, i1 = best_run
    d_est = float(np.median(sweep_soft[i0 : i1 + 1]))
    d_round = int(np.clip(round(d_est), 0, N))
    gap = N - d_round

    return AIPoincareResult(
        ambient_dim=N,
        intrinsic_dim_est=d_est,
        invariant_count_gap=gap,
        noise_scale_plateau=(sweep_L[i0], sweep_L[i1]),
        sweep_L=sweep_L,
        sweep_dim_soft=sweep_soft,
        sweep_dim_hard=sweep_hard,
    )

# =============================================================================
# 4. Jet-Space SINDy (Column-Normalized FP64 STLSQ + Optional PySINDy Backend)
# =============================================================================

@dataclass(frozen=True)
class SINDyVectorField:
    symbol_names: tuple[str, ...]
    terms: tuple[BasisTerm, ...]
    coefficients: np.ndarray         # Shape (N, P): F_i(x) = sum_p coeff[i, p] * term_p(x)
    residual_l2: float
    vector_field_asts: dict[str, ExprAST]
    vector_field_hashes: dict[str, str]

    def eval_F_and_J(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate F(X) of shape (M, N) and exact Jacobian J_F(X) of shape (M, N, N)."""
        Phi, dPhi = eval_basis_and_jacobian(X, self.terms)
        F = Phi @ self.coefficients.T                                  # (M, N)
        J = np.einsum("np,mpj->mnj", self.coefficients, dPhi)          # (M, N, N)
        return F, J

def _solve_ridge_lstsq(A: np.ndarray, b: np.ndarray, ridge_alpha: float) -> np.ndarray:
    """Solve min ||A w - b||_2^2 + ridge_alpha ||w||_2^2 via direct SVD lstsq (no normal equations)."""
    if ridge_alpha > 0.0:
        n_cols = A.shape[1]
        A_aug = np.vstack([A, math.sqrt(ridge_alpha) * np.eye(n_cols, dtype=np.float64)])
        b_aug = np.concatenate([b, np.zeros(n_cols, dtype=np.float64)])
        return np.linalg.lstsq(A_aug, b_aug, rcond=None)[0]
    return np.linalg.lstsq(A, b, rcond=None)[0]

def fit_jet_sindy(
    dataset: JetDataset,
    *,
    poly_degree: int = 3,
    threshold: float = 1e-3,
    ridge_alpha: float = 0.0,
    max_iter: int = 20,
    backend: Literal["numpy_stlsq", "pysindy"] = "numpy_stlsq",
) -> SINDyVectorField:
    """
    Recover sparse polynomial ODE dx/dt = F(x) directly from exact JetSpaceSample
    (x, dx/dt) pairs without finite-difference noise.
    Uses column-normalized FP64 STLSQ (direct lstsq, no normal equations) so small
    couplings (a_i ~ 1e-2) never lose cubic 2-loop terms to thresholding.
    """
    X, Xdot = dataset.x_all, dataset.xdot_all
    N = dataset.ambient_dim
    terms = build_basis_terms(N, poly_degree, include_constant=True, include_inverse=False)
    P = len(terms)
    Phi, _ = eval_basis_and_jacobian(X, terms)
    xdot_global_norm = float(np.linalg.norm(Xdot))

    if backend == "pysindy":
        if ps is None:
            raise ImportError("pysindy is not installed; use backend='numpy_stlsq'.")
        poly_lib = ps.PolynomialLibrary(degree=poly_degree, include_bias=True)
        model = ps.SINDy(
            feature_library=poly_lib,
            optimizer=ps.STLSQ(threshold=threshold, alpha=ridge_alpha, normalize_columns=True),
        )
        model.fit(X, x_dot=Xdot)
        # Preserve PySINDy sparsity by mapping library exponents directly to our canonical BasisTerms
        ps_coeffs = np.asarray(model.coefficients(), dtype=np.float64)
        term_to_idx = {t.exponents: idx for idx, t in enumerate(terms)}
        coeffs = np.zeros((N, P), dtype=np.float64)
        powers = getattr(model.feature_library, "powers_", None)
        if powers is not None and len(powers) == ps_coeffs.shape[1]:
            for ps_j, pwr in enumerate(powers):
                exp_tup = tuple(int(e) for e in pwr)
                if exp_tup in term_to_idx:
                    coeffs[:, term_to_idx[exp_tup]] = ps_coeffs[:, ps_j]
        else:
            # Sparse fallback: threshold dense re-projection
            pred = model.predict(X)
            coeffs = np.linalg.lstsq(Phi, pred, rcond=None)[0].T
            coeffs[np.abs(coeffs) < threshold] = 0.0
    else:
        col_norms = np.linalg.norm(Phi, axis=0)
        col_norms[col_norms < 1e-15] = 1.0
        Phi_norm = Phi / col_norms

        coeffs = np.zeros((N, P), dtype=np.float64)
        zero_coord_tol = 1e-12 * max(xdot_global_norm, 1.0)
        for i in range(N):
            y = Xdot[:, i]
            y_norm = float(np.linalg.norm(y))
            # Guard conserved coordinates (dx_i/dt == 0) against amplifying roundoff noise
            if y_norm <= zero_coord_tol:
                coeffs[i] = 0.0
                continue
            y_scaled = y / y_norm

            # Initial least squares in normalized space via direct SVD lstsq
            w = _solve_ridge_lstsq(Phi_norm, y_scaled, ridge_alpha)

            active = np.ones(P, dtype=bool)
            for _ in range(max_iter):
                contrib = np.abs(w)
                new_active = contrib >= threshold
                if not np.any(new_active):
                    w = np.zeros(P, dtype=np.float64)
                    break
                if np.array_equal(new_active, active):
                    break
                active = new_active
                w = np.zeros(P, dtype=np.float64)
                Phi_sub = Phi_norm[:, active]
                w[active] = _solve_ridge_lstsq(Phi_sub, y_scaled, ridge_alpha)

            coeffs[i] = (w * y_norm) / col_norms

    # Snap to exact rationals first, then measure residual_l2 on the snapped coefficients
    asts: dict[str, ExprAST] = {}
    hashes: dict[str, str] = {}
    coeffs_snapped = np.zeros_like(coeffs)
    for i, name in enumerate(dataset.symbol_names):
        _, snapped_i = _snap_coeffs_to_rationals(
            coeffs[i], make_monic=False, coeff_tol=1e-7
        )
        coeffs_snapped[i] = snapped_i
        ast_i, _ = linear_combo_to_ast(
            coeffs[i], terms, dataset.symbol_names, make_monic=False, coeff_tol=1e-7
        )
        canon_i, h_i = hash_expr_ast(ast_i, make_monic=False)
        asts[name] = canon_i
        hashes[name] = h_i

    pred_xdot = Phi @ coeffs_snapped.T
    residual_l2 = float(np.linalg.norm(pred_xdot - Xdot) / max(xdot_global_norm, 1e-15))

    return SINDyVectorField(
        symbol_names=dataset.symbol_names,
        terms=tuple(terms),
        coefficients=coeffs_snapped,
        residual_l2=residual_l2,
        vector_field_asts=asts,
        vector_field_hashes=hashes,
    )

# =============================================================================
# 5. Unnamed Conserved Invariant Discovery (dh/dt = 0 + Independence Filter)
# =============================================================================

def discover_unnamed_invariants(
    dataset: JetDataset,
    *,
    max_poly_degree: int = 2,
    include_inverse_couplings: bool = True,
    null_sv_tol: float = 1e-6,
    max_invariants: int | None = None,
    eval_trajectories_xdot: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[CandidateInvariant]:
    """
    Discover functionally independent conserved invariants h(x) with dh/dt = 0:
      1. Build velocity-weighted gradient-RMS normalized Lie-derivative matrix
         D_mp = (grad phi_p . xdot) / scale_p so multi-scale flows avoid false positives.
      2. Extract right nullspace via FP64 SVD and run RREF BEFORE unscaling.
      3. Filter out functionally dependent duplicates via gradient Jacobian rank.
      4. Evaluate max_drift_dh_dt directly on the emitted monic canonical ExprAST.
    """
    X, Xdot = dataset.x_all, dataset.xdot_all
    N = dataset.ambient_dim

    terms = build_basis_terms(
        N,
        max_poly_degree,
        include_constant=False,
        include_inverse=include_inverse_couplings,
        x_data=X,
    )
    if not terms:
        return []

    Phi, dPhi = eval_basis_and_jacobian(X, terms)
    # Normalize each basis column by velocity-weighted gradient RMS so both
    # multi-scale coordinates (x1 ~ 1, x2 ~ 1e7) and conserved single monomials
    # (xdot_k == 0) are conditioned accurately without false positives.
    grad_rms = np.sqrt(np.mean(np.sum(dPhi ** 2, axis=2), axis=0))
    phi_rms = np.sqrt(np.mean(Phi ** 2, axis=0))
    # Only drop basis functions with identically zero gradient across the dataset
    nonconst_mask = grad_rms > 1e-15
    if not np.any(nonconst_mask):
        return []

    terms_eff = [t for t, keep in zip(terms, nonconst_mask, strict=True) if keep]
    dPhi_eff = dPhi[:, nonconst_mask, :]
    coord_vel_rms = np.sqrt(np.mean(Xdot ** 2, axis=0))
    max_vel = max(float(np.max(coord_vel_rms)) if coord_vel_rms.size else 1.0, 1.0)
    eff_vel_rms = np.where(coord_vel_rms > 1e-15 * max_vel, coord_vel_rms, max_vel)
    weighted_grad_rms = np.sqrt(np.mean(np.sum((dPhi_eff * eff_vel_rms[None, None, :]) ** 2, axis=2), axis=0))
    scales = np.maximum(weighted_grad_rms, np.maximum(phi_rms[nonconst_mask] * 1e-12, 1e-12))

    # Exact Lie derivative along JetSpaceSample velocity: D[m, p] = (grad phi_p . xdot) / scale_p
    D_raw = np.einsum("mpj,mj->mp", dPhi_eff, Xdot)
    D_norm = D_raw / scales

    # Use full_matrices=True so the right nullspace is never truncated when M < P_eff
    _, svals, Vt = np.linalg.svd(D_norm, full_matrices=True)
    P_eff = D_norm.shape[1]
    svals_full = np.zeros(P_eff, dtype=np.float64)
    svals_full[: len(svals)] = svals
    s_ref = max(float(svals_full[0]), 1e-15) if P_eff > 0 else 1e-15
    null_mask = svals_full < (null_sv_tol * s_ref)
    if not np.any(null_mask):
        return []

    V_null_norm = Vt[null_mask]  # (r, P_eff)
    # Sparsify via RREF strictly in normalized space BEFORE unscaling so multi-scale
    # terms (e.g. x1 + 1e8 x2 = 0) are never zeroed by unscaled magnitude ratios.
    sparse_norm_rows = rref_sparsify(V_null_norm, tol=1e-7)

    # Sort candidates by number of nonzero terms, then maximum term degree (simplest first)
    def _row_complexity(norm_row: np.ndarray) -> tuple[int, int]:
        r_max = max(float(np.max(np.abs(norm_row))), 1e-15)
        nz = [i for i, v in enumerate(norm_row) if abs(v) > 1e-7 * r_max]
        max_d = max((terms_eff[i].total_degree for i in nz), default=0)
        return (len(nz), max_d)

    ordered_norm_rows = sorted(sparse_norm_rows, key=_row_complexity)

    # Filter for functional independence via gradient Jacobian at sampled anchor points
    probe_idx = np.linspace(0, X.shape[0] - 1, min(24, X.shape[0]), dtype=int)
    accepted_grads: list[np.ndarray] = []  # Each shape (n_probe, N)
    candidates: list[CandidateInvariant] = []
    max_rel_drift_tol = max(1e-2, 100.0 * null_sv_tol)

    X_eval, Xdot_eval = eval_trajectories_xdot if eval_trajectories_xdot is not None else (X, Xdot)

    for norm_row in ordered_norm_rows:
        if max_invariants is not None and len(candidates) >= max_invariants:
            break

        n_max = max(float(np.max(np.abs(norm_row))), 1e-15)
        nz_idx = [i for i, v in enumerate(norm_row) if abs(v) > 1e-7 * n_max]
        if not nz_idx:
            continue
        row = np.zeros_like(norm_row)
        row[nz_idx] = norm_row[nz_idx] / scales[nz_idx]

        # Gradient of candidate h at probe points: grad_h[m, j] = sum_p row[p] * dPhi[m, p, j]
        grad_probe = np.einsum("p,mpj->mj", row, dPhi_eff[probe_idx])
        grad_norm = np.linalg.norm(grad_probe, axis=1, keepdims=True)
        if float(np.median(grad_norm)) < 1e-12:
            continue

        # Project grad_probe orthogonal to already-accepted invariant gradients pointwise
        if accepted_grads:
            is_indep = False
            for m_idx in range(grad_probe.shape[0]):
                G_prev = np.stack([g[m_idx] for g in accepted_grads], axis=1)  # (N, k)
                g_cur = grad_probe[m_idx]
                g_c_norm = float(np.linalg.norm(g_cur))
                if g_c_norm < 1e-12:
                    continue
                proj_coef, _, _, _ = np.linalg.lstsq(G_prev, g_cur, rcond=None)
                resid = float(np.linalg.norm(g_cur - G_prev @ proj_coef))
                if resid > 1e-4 * g_c_norm:
                    is_indep = True
                    break
            if not is_indep:
                continue

        # Rescale active entries by min(|row[nz]|) so every active term has |c| >= 1.0
        # before rational snapping with make_monic=False (preventing multi-scale terms like 1e-8 from being dropped),
        # then let canonicalize_ast(..., make_monic=True) divide by the exact grlex-leading term.
        min_active = min(abs(float(row[i])) for i in nz_idx)
        if min_active <= 0.0:
            continue
        row_prescaled = np.zeros_like(row)
        row_prescaled[nz_idx] = row[nz_idx] / min_active

        raw_expr_ast, _ = linear_combo_to_ast(
            row_prescaled, terms_eff, dataset.symbol_names, make_monic=False, coeff_tol=1e-7
        )
        expr_ast = canonicalize_ast(raw_expr_ast, make_monic=True)
        n_nodes = _count_ast_nodes(expr_ast)
        if expr_ast.op == "rat":
            continue

        # Evaluate drift directly on the emitted canonical monic ExprAST (zero scale mismatch)
        _, grad_ast = _eval_ast_and_grad(expr_ast, dataset.symbol_names, X_eval)
        dh_dt = np.sum(grad_ast * Xdot_eval, axis=-1)
        max_drift = float(np.max(np.abs(dh_dt)))
        term_scale = np.sum(np.abs(grad_ast * Xdot_eval), axis=-1)
        max_term_scale = float(np.max(term_scale)) if term_scale.size else 0.0
        rel_drift = (max_drift / max_term_scale) if max_term_scale > 1e-15 else 0.0
        if not math.isfinite(max_drift) or rel_drift > max_rel_drift_tol:
            continue

        accepted_grads.append(grad_probe)
        candidates.append(
            CandidateInvariant(
                expr=expr_ast,
                complexity_nodes=n_nodes,
                max_drift_dh_dt=max_drift,
                is_hilbert_weyl_basis=all(e >= 0 for i in nz_idx for e in terms_eff[i].exponents),
            )
        )

    return candidates

# =============================================================================
# 6. Infinitesimal Symmetry Discovery ([L, F] = 0) & Exact Structure Constants
# =============================================================================

def discover_symmetries_and_structure_constants(
    dataset: JetDataset,
    sindy_field: SINDyVectorField,
    *,
    max_sym_degree: int = 1,
    include_constant_translations: bool = False,
    sym_sv_tol: float = 1e-6,
    closure_tol: float = 1e-5,
    max_probe_points: int = 256,
) -> tuple[list[SymmetryGenerator], dict[str, ExactRational] | None]:
    """
    Solve [L, F] = 0 over polynomial vector fields up to degree `max_sym_degree`:
      [E_{k,a}, F]^j = m_a * dF^j/dx_k - delta_{jk} * (grad m_a . F).
    Sparsifies the nullspace via RREF, computes exact Lie brackets [L_a, L_b],
    and extracts ExactRational structure constants f^c_{ab} for gap_lie_verifier.py.
    """
    X_full = dataset.x_all
    M_full, N = X_full.shape
    probe_idx = np.linspace(0, M_full - 1, min(max_probe_points, M_full), dtype=int)
    X = X_full[probe_idx]
    M = X.shape[0]

    F_vals, J_F = sindy_field.eval_F_and_J(X)  # (M, N), (M, N, N)

    monoms = build_basis_terms(
        N, max_sym_degree, include_constant=include_constant_translations, include_inverse=False
    )
    P = len(monoms)
    if P == 0:
        return [], None

    Phi_m, dPhi_m = eval_basis_and_jacobian(X, monoms)  # (M, P), (M, P, N)
    # Lie derivative of each monomial along F: (grad m_a . F) -> shape (M, P)
    F_dot_grad_m = np.einsum("mpj,mj->mp", dPhi_m, F_vals)

    # Basis index b = k * P + p corresponds to E_{k, p} = m_p(x) * d/dx_k
    K_basis = N * P
    C_mat = np.zeros((M * N, K_basis), dtype=np.float64)
    col_scales = np.ones(K_basis, dtype=np.float64)

    for k in range(N):
        for p in range(P):
            b_idx = k * P + p
            rms_m = float(np.sqrt(np.mean(Phi_m[:, p] ** 2)))
            scale = max(rms_m, 1e-12)
            col_scales[b_idx] = scale

            # [E_{k,p}, F]^j(x_m) = m_p(x_m) * J_F[m, j, k] - delta_{jk} * F_dot_grad_m[m, p]
            bracket = Phi_m[:, p : p + 1] * J_F[:, :, k]  # (M, N)
            bracket[:, k] -= F_dot_grad_m[:, p]
            C_mat[:, b_idx] = (bracket / scale).reshape(M * N)

    # Use full_matrices=True so the right nullspace is never truncated when M*N < K_basis
    _, svals, Vt = np.linalg.svd(C_mat, full_matrices=True)
    svals_full = np.zeros(K_basis, dtype=np.float64)
    svals_full[: len(svals)] = svals
    s_ref = max(float(svals_full[0]), 1e-15) if K_basis > 0 else 1e-15
    null_mask = svals_full < (sym_sv_tol * s_ref)
    if not np.any(null_mask):
        return [], None

    # Sparsify via RREF in normalized space BEFORE unscaling
    sparse_gens_norm = rref_sparsify(Vt[null_mask], tol=1e-7)
    sparse_gens = sparse_gens_norm / col_scales
    n_gens = sparse_gens.shape[0]

    # Precompute vector-field values V_a(X) and exact Jacobians J_a(X) AFTER rational snapping
    gen_V: list[np.ndarray] = []
    gen_J: list[np.ndarray] = []
    generators: list[SymmetryGenerator] = []
    f_scale = max(1.0, float(np.max(np.abs(F_vals)))) if F_vals.size else 1.0
    max_snapped_comm_tol = max(closure_tol, 1e-3) * f_scale

    for g_idx in range(n_gens):
        coeff_mat = sparse_gens[g_idx].reshape(N, P)  # (N, P)
        # Normalize each generator so its largest coefficient magnitude is 1
        max_abs = float(np.max(np.abs(coeff_mat)))
        if max_abs > 1e-12:
            coeff_mat = coeff_mat / max_abs

        coeff_snapped = np.zeros_like(coeff_mat)
        vf_ast: dict[str, ExprAST] = {}
        for k, sym_name in enumerate(dataset.symbol_names):
            _, snapped_k = _snap_coeffs_to_rationals(
                coeff_mat[k], make_monic=False, coeff_tol=1e-7
            )
            coeff_snapped[k] = snapped_k
            ast_k, _ = linear_combo_to_ast(
                coeff_mat[k], monoms, dataset.symbol_names, make_monic=False, coeff_tol=1e-7
            )
            vf_ast[sym_name] = ast_k

        if float(np.max(np.abs(coeff_snapped))) <= 1e-12:
            continue

        V_a = Phi_m @ coeff_snapped.T                           # (M, N)
        if float(np.max(np.abs(V_a))) <= 1e-12:
            continue
        J_a = np.einsum("kp,mpj->mkj", coeff_snapped, dPhi_m)   # (M, N, N)
        comm_a = np.einsum("mj,mkj->mk", V_a, J_F) - np.einsum("mj,mkj->mk", F_vals, J_a)
        res_inf = float(np.max(np.abs(comm_a)))
        if not math.isfinite(res_inf) or res_inf > max_snapped_comm_tol:
            continue

        gen_V.append(V_a)
        gen_J.append(J_a)

        generators.append(
            SymmetryGenerator(
                name=f"L{len(generators) + 1}",
                vector_field_ast=vf_ast,
                commutator_residual_inf=res_inf,
            )
        )

    n_gens = len(generators)
    # Compute exact structure constants [L_a, L_b] = sum_c f^c_{ab} L_c.
    # Note: returns {} (empty dict, not None) for a closed abelian Lie algebra,
    # and None only when the generators fail to close under the Lie bracket.
    if n_gens == 0:
        return generators, None

    basis_flat = np.column_stack([V.reshape(M * N) for V in gen_V])  # (MN, n_gens)
    s_basis = np.linalg.svd(basis_flat, compute_uv=False)
    if s_basis.size < n_gens or float(s_basis[-1]) <= 1e-8 * max(float(s_basis[0]), 1e-15):
        return generators, None
    sc_dict: dict[str, ExactRational] = {}
    is_closed = True

    for a in range(n_gens):
        for b in range(a + 1, n_gens):
            br_ab = (
                np.einsum("mj,mkj->mk", gen_V[a], gen_J[b])
                - np.einsum("mj,mkj->mk", gen_V[b], gen_J[a])
            ).reshape(M * N)

            br_norm = float(np.linalg.norm(br_ab))
            if br_norm < 1e-10:
                continue  # Commuting pair

            f_vec, _, _, _ = np.linalg.lstsq(basis_flat, br_ab, rcond=None)
            fit_resid = float(np.linalg.norm(basis_flat @ f_vec - br_ab))
            if fit_resid > closure_tol * max(1.0, br_norm):
                is_closed = False
                continue

            for c in range(n_gens):
                if abs(f_vec[c]) > 1e-6:
                    sc_dict[f"L{a + 1},L{b + 1}->L{c + 1}"] = float_to_rational_safe(
                        float(f_vec[c]), strict_tol=1e-5
                    )

    return generators, (sc_dict if is_closed else None)

# =============================================================================
# 7. Dynamical & Topological Fingerprints (Lyapunov, Koopman EDMD, Betti)
# =============================================================================

def estimate_lyapunov_spectrum(
    t_arr: np.ndarray,
    x_arr: np.ndarray,
    sindy_field: SINDyVectorField,
) -> list[float]:
    """Benettin QR tangent-space Lyapunov spectrum in FP64 along one trajectory."""
    T, N = x_arr.shape
    if T < 3:
        return [0.0] * N

    _, J_seq = sindy_field.eval_F_and_J(x_arr)
    Q = np.eye(N, dtype=np.float64)
    log_sum = np.zeros(N, dtype=np.float64)
    total_time = 0.0

    for k in range(T - 1):
        dt = float(t_arr[k + 1] - t_arr[k])
        if abs(dt) < 1e-15:
            continue
        # Midpoint RK2 tangent propagator for dQ/dt = J(t) Q
        J0, J1 = J_seq[k], J_seq[k + 1]
        Q_mid = Q + 0.5 * dt * (J0 @ Q)
        Q_next = Q + dt * (0.5 * (J0 + J1) @ Q_mid)
        Q, R = np.linalg.qr(Q_next)
        diag = np.abs(np.diag(R))
        diag = np.maximum(diag, 1e-300)
        log_sum += np.log(diag)
        total_time += abs(dt)

    if total_time < 1e-12:
        return [0.0] * N
    # Sign follows flow direction (t_end - t_start)
    direction = 1.0 if (t_arr[-1] >= t_arr[0]) else -1.0
    spec = sorted((direction * log_sum / total_time).tolist(), reverse=True)
    return [float(v) for v in spec]

def estimate_koopman_eigenvalues_edmd(
    t_arr: np.ndarray,
    x_arr: np.ndarray,
    *,
    obs_degree: int = 2,
    ridge_alpha: float = 1e-8,
    max_modes: int = 8,
) -> list[tuple[float, float]]:
    """
    Extended Dynamic Mode Decomposition (EDMD) in FP64 on lifted polynomial
    observables to extract continuous-time Koopman eigenvalues (re, im).
    """
    T, N = x_arr.shape
    if T < 5:
        return []
    dts = np.diff(t_arr)
    dt_mean = float(np.mean(dts))
    if abs(dt_mean) < 1e-15:
        return []

    # Resample onto a uniform time grid when trajectory spacing is non-uniform
    if float(np.std(dts)) > 1e-3 * abs(dt_mean):
        t_uni = np.linspace(float(t_arr[0]), float(t_arr[-1]), T, dtype=np.float64)
        if t_arr[-1] >= t_arr[0]:
            x_eval = np.column_stack([np.interp(t_uni, t_arr, x_arr[:, j]) for j in range(N)])
        else:
            t_rev = t_arr[::-1]
            x_eval = np.column_stack([np.interp(t_uni, t_rev, x_arr[::-1, j]) for j in range(N)])
        dt_mean = float(t_uni[1] - t_uni[0])
    else:
        x_eval = x_arr

    # Standardize state before polynomial lifting for numerical conditioning
    mu = np.mean(x_eval, axis=0)
    sd = np.std(x_eval, axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (x_eval - mu) / sd

    terms = build_basis_terms(N, obs_degree, include_constant=True, include_inverse=False)
    Psi, _ = eval_basis_and_jacobian(Z, terms)
    Psi_0, Psi_1 = Psi[:-1], Psi[1:]

    # Koopman operator K solving Psi_1 ~= Psi_0 @ K via direct SVD lstsq (no normal equations)
    n_obs = Psi_0.shape[1]
    if ridge_alpha > 0.0:
        A_aug = np.vstack([Psi_0, math.sqrt(ridge_alpha) * np.eye(n_obs, dtype=np.float64)])
        B_aug = np.vstack([Psi_1, np.zeros((n_obs, n_obs), dtype=np.float64)])
        K = np.linalg.lstsq(A_aug, B_aug, rcond=None)[0]
    else:
        K = np.linalg.lstsq(Psi_0, Psi_1, rcond=None)[0]

    eigs_disc = np.linalg.eigvals(K)
    cont: list[tuple[float, float]] = []
    for mu_k in eigs_disc:
        if abs(mu_k) < 1e-12:
            continue
        # Signed dt_mean preserves continuous-time eigenvalue sign on backward-time RG flows;
        # complex(mu_k) prevents NaN on negative real eigenvalues.
        lam = np.log(complex(mu_k)) / dt_mean
        re_val = 0.0 if abs(lam.real) < 1e-10 else float(lam.real)
        im_val = 0.0 if abs(lam.imag) < 1e-10 else float(lam.imag)
        cont.append((re_val, im_val))

    # Sort canonically by |re| ascending (slowest/conserved modes first), then |im|
    cont.sort(key=lambda z: (round(abs(z[0]), 6), round(abs(z[1]), 6), -z[1]))
    return cont[:max_modes]

def estimate_betti_numbers(
    X_manifold: np.ndarray, *, max_points: int = 160
) -> list[int]:
    """
    Compute Betti numbers [beta_0, beta_1(, beta_2)] on standardized manifold points.
    Uses `ripser` if installed; otherwise computes exact Vietoris-Rips beta_0 & beta_1
    on the adaptive k-NN radius complex in pure NumPy.
    """
    M = X_manifold.shape[0]
    idx = np.linspace(0, M - 1, min(max_points, M), dtype=int)
    pts = X_manifold[idx]
    std = np.std(pts, axis=0)
    active = std > 1e-10
    if not np.any(active):
        return [1, 0]
    Z = (pts[:, active] - np.mean(pts[:, active], axis=0)) / std[active]

    if _ripser_fn is not None:
        res = _ripser_fn(Z, maxdim=2)
        dgms = res["dgms"]
        bettis: list[int] = []
        for dim_k, dgm in enumerate(dgms):
            if dgm.size == 0:
                bettis.append(0)
                continue
            finite = dgm[np.isfinite(dgm[:, 1])]
            inf_count = int(np.sum(~np.isfinite(dgm[:, 1])))
            if dim_k == 0:
                # Count connected components surviving past median nearest-neighbor scale
                lifetimes = finite[:, 1] - finite[:, 0] if finite.size else np.array([])
                thresh = float(np.percentile(lifetimes, 95)) if lifetimes.size else 0.0
                bettis.append(inf_count + int(np.sum(lifetimes > 2.5 * max(thresh, 1e-6))))
            else:
                lifetimes = finite[:, 1] - finite[:, 0] if finite.size else np.array([])
                if lifetimes.size == 0:
                    bettis.append(0)
                else:
                    scale_ref = float(np.max(lifetimes))
                    bettis.append(int(np.sum(lifetimes > 0.35 * scale_ref)) if scale_ref > 0.2 else 0)
        return bettis

    # Pure-NumPy Vietoris-Rips fallback for beta_0 (connected components)
    dists = np.linalg.norm(Z[:, None, :] - Z[None, :, :], axis=-1)
    np.fill_diagonal(dists, np.inf)
    nn_radius = float(np.percentile(np.min(dists, axis=1), 90)) * 2.2
    adj = dists <= nn_radius

    visited = np.zeros(Z.shape[0], dtype=bool)
    beta_0 = 0
    for i in range(Z.shape[0]):
        if not visited[i]:
            beta_0 += 1
            stack = [i]
            visited[i] = True
            while stack:
                u = stack.pop()
                for v in np.flatnonzero(adj[u]):
                    if not visited[v]:
                        visited[v] = True
                        stack.append(int(v))

    # Exact F_2 boundary-rank computation for beta_1 = dim(ker d_1) - rank_{F_2}(d_2)
    # where dim(ker d_1) = E - V + beta_0 for any finite undirected graph.
    V = Z.shape[0]
    edge_idx: dict[tuple[int, int], int] = {}
    for u in range(V):
        for v_arr in np.flatnonzero(adj[u, u + 1 :]) + (u + 1):
            edge_idx[(u, int(v_arr))] = len(edge_idx)
    E = len(edge_idx)

    # Incremental XOR Gaussian elimination over F_2 on 2-simplex boundaries (triangles)
    d2_basis: dict[int, int] = {}
    for u in range(V):
        nbrs_u = np.flatnonzero(adj[u, u + 1 :]) + (u + 1)
        n_nbrs = len(nbrs_u)
        for iv in range(n_nbrs):
            v_i = int(nbrs_u[iv])
            e_uv = edge_idx[(u, v_i)]
            for iw in range(iv + 1, n_nbrs):
                w_i = int(nbrs_u[iw])
                if not adj[v_i, w_i]:
                    continue
                row_mask = (1 << e_uv) | (1 << edge_idx[(u, w_i)]) | (1 << edge_idx[(v_i, w_i)])
                while row_mask:
                    piv = row_mask.bit_length() - 1
                    existing = d2_basis.get(piv)
                    if existing is not None:
                        row_mask ^= existing
                    else:
                        d2_basis[piv] = row_mask
                        break

    rank_d2 = len(d2_basis)
    dim_ker_d1 = E - V + beta_0
    beta_1_exact = max(0, dim_ker_d1 - rank_d2)
    return [beta_0, beta_1_exact]

# =============================================================================
# 8. Unified Orchestrator: JetSpaceSample -> DynamicalInvariantSpec
# =============================================================================

@dataclass(frozen=True)
class JetDiscoveryArtifacts:
    spec: DynamicalInvariantSpec
    canonical_hash: str
    ai_poincare: AIPoincareResult
    sindy_field: SINDyVectorField

def analyze_jet_trajectories(
    trajectories: Sequence[Sequence[JetSpaceSample]],
    *,
    source_complex_hash: str | None = None,
    symbol_order: Sequence[str] | None = None,
    manifold_traj_index: int | None = 0,
    sindy_poly_degree: int = 3,
    sindy_threshold: float = 1e-3,
    sindy_backend: Literal["numpy_stlsq", "pysindy"] = "numpy_stlsq",
    invariant_poly_degree: int = 2,
    include_inverse_invariants: bool = True,
    sym_poly_degree: int = 1,
    ai_poincare_steps: int = 1500,
    seed: int = 42,
    device: torch.device | None = None,
) -> JetDiscoveryArtifacts:
    """
    Full single-GPU Jet-Space discovery pipeline:
      1. Packs JetSpaceSample trajectories in FP64.
      2. Runs AI Poincare on a single trajectory (manifold_traj_index=0) or all
         trajectories (manifold_traj_index=None) to measure intrinsic dim & gap.
      3. Fits sparse polynomial vector field via Jet-Space SINDy.
      4. Discovers functionally independent unnamed invariants (dh/dt = 0).
      5. Discovers continuous symmetry generators ([L, F] = 0) & structure constants.
      6. Computes Lyapunov spectrum, Koopman EDMD eigenvalues, and Betti numbers.
      7. Emits a validated, content-hashed DynamicalInvariantSpec record.
    """
    dataset = pack_jet_trajectories(trajectories, symbol_order=symbol_order)

    X_manifold = (
        dataset.x_list[manifold_traj_index]
        if manifold_traj_index is not None
        else dataset.x_all
    )

    poincare = estimate_intrinsic_dimension_ai_poincare(
        X_manifold,
        train_steps=ai_poincare_steps,
        seed=seed,
        device=device,
    )

    sindy_field = fit_jet_sindy(
        dataset,
        poly_degree=sindy_poly_degree,
        threshold=sindy_threshold,
        backend=sindy_backend,
    )

    invariants = discover_unnamed_invariants(
        dataset,
        max_poly_degree=invariant_poly_degree,
        include_inverse_couplings=include_inverse_invariants,
        max_invariants=max(1, poincare.invariant_count_gap),
    )

    sym_gens, struct_consts = discover_symmetries_and_structure_constants(
        dataset,
        sindy_field,
        max_sym_degree=sym_poly_degree,
    )

    traj_idx = manifold_traj_index if manifold_traj_index is not None else 0
    lyap = estimate_lyapunov_spectrum(dataset.t_list[traj_idx], dataset.x_list[traj_idx], sindy_field)
    koop = estimate_koopman_eigenvalues_edmd(dataset.t_list[traj_idx], dataset.x_list[traj_idx])
    betti = estimate_betti_numbers(X_manifold)

    spec = DynamicalInvariantSpec(
        source_complex_hash=source_complex_hash,
        phase_symbols=[SymbolDecl(name=n, domain="real") for n in dataset.symbol_names],
        jet_order=dataset.jet_order,
        ambient_dim=dataset.ambient_dim,
        intrinsic_dim_est=poincare.intrinsic_dim_est,
        invariant_count_gap=poincare.invariant_count_gap,
        noise_scale_plateau=poincare.noise_scale_plateau,
        vector_field_ast=dict(sindy_field.vector_field_asts),
        symmetry_generators=sym_gens,
        structure_constants=struct_consts,
        conserved_invariants=invariants,
        lyapunov_spectrum=lyap,
        koopman_eigenvalues=koop,
        betti_numbers=betti,
    )
    return JetDiscoveryArtifacts(
        spec=spec,
        canonical_hash=hash_dynamical_spec(spec),
        ai_poincare=poincare,
        sindy_field=sindy_field,
    )

# =============================================================================
# 9. End-to-End Benchmarks: (A) SM RG Flow from rg_beta_generator.py
#                           (B) Unnamed 6D SO(3) Attractor -> gap_lie_verifier.py
# =============================================================================

if __name__ == "__main__":
    import shutil

    from intertwiner.gap_lie_verifier import (
        AlgebraicSpecRef,
        DynamicalSpecRef,
        verify_structure_constants_against_algebraic_spec,
    )
    from intertwiner.gap_sla_branching import BranchingTerm, ChiralMultiplet
    from intertwiner.gap_sla_chain import ChainStageReport
    from intertwiner.rg_beta_generator import (
        MatterMultiplet,
        build_rg_system_from_stage,
        simulate_rg_trajectories,
    )

    F = Fraction

    # -------------------------------------------------------------------------
    # Benchmark A: Standard Model RG Trajectories from rg_beta_generator.py
    # -------------------------------------------------------------------------
    sm_stage = ChainStageReport(
        step_index=1,
        step_name="SM_1loop_2loop_jet_test",
        active_simple_factors=(("A", 2), ("A", 1)),
        u1_labels=("U1_Y",),
        step_lifted_matrix=[],
        composed_projection_matrix=[],
        u1_killing_gram=[[F(5, 6)]],
        u1_gut_normalizations={"U1_Y": F(5, 3)},
        u1_semisimple_cross_gram=[],
        is_u1_orthogonal=True,
        is_u1_centralizing=True,
        branching_by_uv_hw={
            (1,): [
                BranchingTerm(((1, 0), (1,)), (3, 2), (F(1, 6),), 1),
                BranchingTerm(((0, 1), (0,)), (3, 1), (F(-2, 3),), 1),
                BranchingTerm(((0, 1), (0,)), (3, 1), (F(1, 3),), 1),
                BranchingTerm(((0, 0), (1,)), (1, 2), (F(-1, 2),), 1),
                BranchingTerm(((0, 0), (0,)), (1, 1), (F(1, 1),), 1),
            ]
        },
        anomaly_report=None,
    )
    sm_higgs = MatterMultiplet(
        field_kind="complex_scalar",
        factor_weights=((0, 0), (1,)),
        factor_dims=(1, 2),
        u1_charges=(ExactRational(p=1, q=2),),
        multiplicity=1,
    )
    sm_rg = build_rg_system_from_stage(
        sm_stage,
        uv_fermion_spectrum=[ChiralMultiplet(parent_irrep=[1], multiplicity=3)],
        extra_ir_matter=[sm_higgs],
    )

    # Sample an ensemble of 12 1-loop RG trajectories across varied UV basins
    rng = np.random.default_rng(7)
    sm_1l_trajs: list[list[JetSpaceSample]] = []
    for _ in range(12):
        init_a = {
            "a_A2_0": float(rng.uniform(0.0020, 0.0040)),
            "a_A1_1": float(rng.uniform(0.0025, 0.0045)),
            "a_U1_Y": float(rng.uniform(0.0025, 0.0045)),
        }
        _rg_samples, jets_1l = simulate_rg_trajectories(
            sm_rg, init_a, t_span=(math.log(1e16), math.log(1e3)), num_points=80, loop_order=1, jet_order=2
        )
        sm_1l_trajs.append(jets_1l)

    rg_art = analyze_jet_trajectories(
        sm_1l_trajs,
        source_complex_hash="sm_rg_1loop_ensemble",
        symbol_order=sm_rg.coupling_names,
        manifold_traj_index=0,       # Single RG flow line -> intrinsic dim ~ 1, gap = 2
        sindy_poly_degree=3,
        invariant_poly_degree=1,
        include_inverse_invariants=True,
        sym_poly_degree=2,           # Recovers a_k^2 * d/da_k symmetries
        ai_poincare_steps=1200,
    )

    # 1. Verify SINDy AST hashes match rg_beta_generator exact 1-loop hashes!
    assert rg_art.sindy_field.vector_field_hashes == sm_rg.beta_hashes_1loop, (
        rg_art.sindy_field.vector_field_hashes,
        sm_rg.beta_hashes_1loop,
    )
    # 2. Verify AI Poincare detects 1D flow curve (gap == 2 invariants in 3D)
    assert rg_art.spec.invariant_count_gap == 2, rg_art.ai_poincare
    assert len(rg_art.spec.conserved_invariants) == 2
    assert all(inv.max_drift_dh_dt < 1e-11 for inv in rg_art.spec.conserved_invariants)

    print("[PASS] Benchmark A (Standard Model RG from rg_beta_generator.py):")
    print(f"       AI Poincare dim={rg_art.spec.intrinsic_dim_est:.2f} (gap={rg_art.spec.invariant_count_gap}), "
          f"plateau={[round(v, 4) for v in rg_art.spec.noise_scale_plateau]}")
    print(f"       Exact SINDy == 1-loop AST hash match for all 3 couplings (res={rg_art.sindy_field.residual_l2:.2e})")
    for inv in rg_art.spec.conserved_invariants:
        print(f"       Discovered RG invariant: {ast_to_gap(inv.expr)}  | max |dh/dt|={inv.max_drift_dh_dt:.2e}")
    print(f"       Discovered symmetries  : {len(rg_art.spec.symmetry_generators)} generators "
          f"(max |[L,F]|={max(g.commutator_residual_inf for g in rg_art.spec.symmetry_generators):.2e})")

    # -------------------------------------------------------------------------
    # Benchmark B: Unnamed 6D Nonlinear Attractor (Isotropic Anharmonic Oscillator)
    #              T^2 torus (dim=2, gap=4) + Hidden SO(3) -> gap_lie_verifier.py
    # -------------------------------------------------------------------------
    def _osc_rhs(y: np.ndarray) -> np.ndarray:
        q, p = y[:3], y[3:]
        r2 = float(np.dot(q, q))
        return np.concatenate([p, -(1.0 + r2) * q])

    def _sim_osc_traj(y0: np.ndarray, t_end: float = 40.0, n_pts: int = 400) -> list[JetSpaceSample]:
        names = ["q1", "q2", "q3", "p1", "p2", "p3"]
        dt = t_end / (n_pts - 1)
        sub = 10
        h = dt / sub
        y = y0.astype(np.float64).copy()
        out: list[JetSpaceSample] = []
        for k in range(n_pts):
            ydot = _osc_rhs(y)
            out.append(
                JetSpaceSample(
                    scale_log_mu=k * dt,
                    jet_order=1,
                    jets={names[i]: [float(y[i]), float(ydot[i])] for i in range(6)},
                )
            )
            if k < n_pts - 1:
                for _ in range(sub):
                    k1 = _osc_rhs(y)
                    k2 = _osc_rhs(y + 0.5 * h * k1)
                    k3 = _osc_rhs(y + 0.5 * h * k2)
                    k4 = _osc_rhs(y + h * k3)
                    y = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return out

    osc_trajs = [
        _sim_osc_traj(np.array([1.1, 0.2, -0.3, 0.1, 0.85, 0.4])),
        _sim_osc_traj(np.array([0.5, -1.0, 0.6, -0.7, 0.3, 0.5])),
        _sim_osc_traj(np.array([-0.8, 0.4, 0.9, 0.4, 0.6, -0.5])),
    ]

    osc_art = analyze_jet_trajectories(
        osc_trajs,
        source_complex_hash="unnamed_6d_attractor",
        symbol_order=["q1", "q2", "q3", "p1", "p2", "p3"],
        manifold_traj_index=0,       # Single generic orbit fills a 2-torus T^2 in R^6
        sindy_poly_degree=3,
        invariant_poly_degree=2,     # Recovers all 3 independent angular-momentum invariants
        include_inverse_invariants=False,
        sym_poly_degree=1,           # Recovers exact 3D so(3) symmetry algebra
        ai_poincare_steps=1500,
    )

    assert len(osc_art.spec.symmetry_generators) == 3, osc_art.spec.symmetry_generators
    assert osc_art.spec.structure_constants is not None and len(osc_art.spec.structure_constants) == 3
    assert len(osc_art.spec.conserved_invariants) == 3

    print("\n[PASS] Benchmark B (Unnamed 6D Nonlinear Attractor):")
    print(f"       AI Poincare dim={osc_art.spec.intrinsic_dim_est:.2f} (gap={osc_art.spec.invariant_count_gap}), "
          f"plateau={[round(v, 4) for v in osc_art.spec.noise_scale_plateau]}")
    print(f"       Discovered degree-2 invariants ({len(osc_art.spec.conserved_invariants)}):")
    for inv in osc_art.spec.conserved_invariants:
        print(f"         {ast_to_gap(inv.expr)}  | max |dh/dt|={inv.max_drift_dh_dt:.2e}")
    print(f"       Discovered symmetry algebra (dim={len(osc_art.spec.symmetry_generators)}): "
          f"{ {k: f'{v.p}/{v.q}' for k, v in osc_art.spec.structure_constants.items()} }")

    # Hand off discovered structure_constants directly to gap_lie_verifier.py!
    if shutil.which("gap") is not None:
        dyn_ref = DynamicalSpecRef(
            canonical_hash=osc_art.canonical_hash,
            generator_names=[g.name for g in osc_art.spec.symmetry_generators],
            structure_constants=osc_art.spec.structure_constants,
        )
        alg_ref = AlgebraicSpecRef(canonical_hash="alg_so3_target", cartan_type="A1")
        cert, gap_an = verify_structure_constants_against_algebraic_spec(
            dyn_ref, alg_ref, real_form_policy="compact"
        )
        assert cert.verdict == "PASS" and gap_an is not None
        print(f"[PASS] GAP Lie Verifier closed the loop: Cartan={gap_an.semisimple_type_raw}, "
              f"Killing={gap_an.killing_signature}, verdict={cert.verdict}")
    else:
        print("[INFO] `gap` binary not found on PATH; structure_constants ready for gap_lie_verifier.py.")

