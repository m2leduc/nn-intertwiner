from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np
import sympy as sp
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
    ast_to_sympy,
    canonicalize_ast,
    hash_expr_ast,
    sympy_to_ast,
)
from intertwiner.gap_lie_verifier import compute_jacobiator, normalize_structure_constants
from intertwiner.jet_sindy_poincare import DynamicalInvariantSpec, hash_dynamical_spec

# =============================================================================
# 1. Blackboard BridgeMorphism Schema (Matches Shared Blackboard Definition)
# =============================================================================

class CommutingCheck(BaseModel):
    source_op: str
    target_op: str
    discrepancy_norm: float
    exact_symbolic_match: bool

class BridgeMorphism(BaseModel):
    source_hash: str
    target_hash: str
    morphism_kind: Literal[
        "COSET_TO_LATTICE",
        "RG_FLOW_LIFT",
        "CONTINUUM_LIMIT",
        "IR_SYMMETRY_ENHANCEMENT",
        "UV_TO_IR_SYMMETRY_BREAKING",
        "DUALITY_INTERTWINER",
    ]
    symbol_dictionary: dict[str, ExprAST]
    commuting_checks: list[CommutingCheck]
    validity_constraints: list[ExprAST] = Field(default_factory=list)

def hash_bridge_morphism(bridge: BridgeMorphism) -> str:
    payload = bridge.model_dump(mode="json")
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(b"bridge:v1:" + raw).hexdigest()

# =============================================================================
# 2. Grade-Resolved Clifford Algebra Cl(p, q) Engine & Equivariant PyTorch Layer
# =============================================================================

def _permutation_parity(seq: Sequence[int]) -> int:
    inversions = 0
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                inversions += 1
    return -1 if (inversions % 2) else 1

class CliffordBivectorAlgebra:
    """
    Exact grade-resolved Cl(p, q) bivector algebra (spin(p, q) = Lambda^2 Cl(p, q)):
      - Basis bivectors: B_alpha = e_i * e_j for 0 <= i < j < n = p + q.
      - Metric: e_k^2 = eta_k (+1 for k < p, -1 for p <= k < p + q).
      - Lie bracket: [B_a, B_b]_spin = 1/2 (B_a B_b - B_b B_a) = sum_c S^c_{ab} B_c.
      - Grade-0 contraction: <B_a, B_b>_0 = -eta_i * eta_j * delta_{ab}.
      - Grade-4 exterior product: <B_a, B_b>_4 on disjoint index pairs.
    """

    def __init__(self, p: int, q: int, device: torch.device | None = None) -> None:
        if p < 0 or q < 0 or (p + q) < 2:
            raise ValueError(f"Invalid Clifford signature Cl({p}, {q}): need p,q >= 0 and p+q >= 2.")
        self.p = p
        self.q = q
        self.n = p + q
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.eta: tuple[int, ...] = tuple([1] * p + [-1] * q)
        self.bivector_pairs: tuple[tuple[int, int], ...] = tuple(
            (i, j) for i in range(self.n) for j in range(i + 1, self.n)
        )
        self.m = len(self.bivector_pairs)  # dim(spin(p, q)) = C(n, 2)
        self.pair_to_idx: dict[tuple[int, int], int] = {
            pair: idx for idx, pair in enumerate(self.bivector_pairs)
        }
        self.bivector_labels: tuple[str, ...] = tuple(
            f"e{i + 1}^e{j + 1}" for i, j in self.bivector_pairs
        )

        # Compact vs boost masks (compact blades satisfy eta_i * eta_j == +1)
        self.is_compact_blade: tuple[bool, ...] = tuple(
            (self.eta[i] * self.eta[j] == 1) for i, j in self.bivector_pairs
        )
        self.boost_mask_t = torch.tensor(
            [0.0 if c else 1.0 for c in self.is_compact_blade],
            dtype=torch.float64,
            device=self.device,
        )

        # Grade-0 inner product diagonal: <B_a, B_a>_0 = -eta_i * eta_j
        self.grade0_diag_int: tuple[int, ...] = tuple(
            -self.eta[i] * self.eta[j] for i, j in self.bivector_pairs
        )
        self.grade0_diag_t = torch.tensor(
            self.grade0_diag_int, dtype=torch.float64, device=self.device
        )

        # Exact sparse & dense bivector commutator tensor S[a, b, c] = S^c_{ab}
        self.bracket_sparse: dict[tuple[int, int], tuple[int, int]] = {}
        S_np = np.zeros((self.m, self.m, self.m), dtype=np.float64)

        for a, (i1, j1) in enumerate(self.bivector_pairs):
            for b, (i2, j2) in enumerate(self.bivector_pairs):
                if a == b:
                    continue
                res = self._bivector_half_commutator(i1, j1, i2, j2)
                if res is not None:
                    c_idx, sign = res
                    self.bracket_sparse[(a, b)] = (c_idx, sign)
                    S_np[a, b, c_idx] = float(sign)

        self.S_t = torch.tensor(S_np, dtype=torch.float64, device=self.device)

        # Exact grade-4 4-blade table (for Pfaffian / Pontryagin invariants when n >= 4)
        self.four_blades: tuple[tuple[int, int, int, int], ...] = tuple(
            (i, j, k, l_idx)
            for i in range(self.n)
            for j in range(i + 1, self.n)
            for k in range(j + 1, self.n)
            for l_idx in range(k + 1, self.n)
        )
        self.four_blade_to_idx: dict[tuple[int, int, int, int], int] = {
            quad: idx for idx, quad in enumerate(self.four_blades)
        }
        self.grade4_sparse: list[tuple[int, int, int, int]] = []  # (a, b, blade4_idx, sign)
        for a, (i1, j1) in enumerate(self.bivector_pairs):
            for b, (i2, j2) in enumerate(self.bivector_pairs):
                if len({i1, j1, i2, j2}) == 4:
                    raw = (i1, j1, i2, j2)
                    s_raw = sorted(raw)
                    quad = (s_raw[0], s_raw[1], s_raw[2], s_raw[3])
                    sgn = _permutation_parity(raw)
                    self.grade4_sparse.append((a, b, self.four_blade_to_idx[quad], sgn))

    def _bivector_half_commutator(
        self, i1: int, j1: int, i2: int, j2: int
    ) -> tuple[int, int] | None:
        """Compute 1/2 (e_{i1}e_{j1} e_{i2}e_{j2} - e_{i2}e_{j2} e_{i1}e_{j1})."""
        shared = {i1, j1}.intersection({i2, j2})
        if len(shared) != 1:
            return None  # Disjoint or identical bivectors commute
        # Contract shared index in (e_{i1} e_{j1})(e_{i2} e_{j2})
        seq = [i1, j1, i2, j2]
        s_idx = next(iter(shared))
        pos = [idx for idx, val in enumerate(seq) if val == s_idx]
        # Move second occurrence adjacent to first occurrence
        swaps = pos[1] - pos[0] - 1
        sign = (-1 if (swaps % 2) else 1) * self.eta[s_idx]
        rem = [val for idx, val in enumerate(seq) if idx not in pos]
        if rem[0] > rem[1]:
            rem = [rem[1], rem[0]]
            sign = -sign
        return self.pair_to_idx[(rem[0], rem[1])], sign

    def bivector_bracket(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Compute [u, v]_spin for tensors of shape (..., m)."""
        return torch.einsum("...a,...b,abc->...c", u, v, self.S_t)

    def grade0_inner(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Compute <u, v>_0 for tensors of shape (..., m)."""
        return torch.sum(u * v * self.grade0_diag_t, dim=-1)

    def spin_adjoint_matrix(self, theta: torch.Tensor) -> torch.Tensor:
        """
        Exact Lie-algebra automorphism Ad_R = exp(ad_theta) of shape (m, m),
        representing R X R~ for R = exp(1/2 * sum_a theta_a B_a) in Spin(p, q).
        """
        th = theta.to(device=self.device, dtype=torch.float64)
        # (ad_theta)[c, b] = sum_a theta[a] * S[a, b, c]
        ad_mat = torch.einsum("a,abc->cb", th, self.S_t)
        return torch.linalg.matrix_exp(ad_mat)

    def exact_rational_bracket(
        self, u: Sequence[Fraction], v: Sequence[Fraction]
    ) -> list[Fraction]:
        """Exact Fraction computation of [u, v]_spin with zero floating-point drift."""
        out = [Fraction(0)] * self.m
        for (a, b), (c_idx, sgn) in self.bracket_sparse.items():
            if u[a] != 0 and v[b] != 0:
                out[c_idx] += Fraction(sgn) * u[a] * v[b]
        return out

    def bivector_to_ast(
        self, coeffs: Sequence[Fraction], *, make_monic: bool = False
    ) -> ExprAST:
        """Convert an exact rational bivector vector into a canonical ExprAST."""
        terms: list[ExprAST] = []
        for idx, c in enumerate(coeffs):
            if c == 0:
                continue
            i, j = self.bivector_pairs[idx]
            blade_ast = Op("wedge", Sym(f"e{i + 1}"), Sym(f"e{j + 1}"))
            rat = ExactRational.from_fraction(c)
            if rat.is_one():
                terms.append(blade_ast)
            else:
                terms.append(Op("mul", ExprAST(op="rat", value=rat), blade_ast))
        raw = Rat(0) if not terms else (terms[0] if len(terms) == 1 else ExprAST(op="add", args=terms))
        return canonicalize_ast(raw, make_monic=make_monic)

    def metric_validity_constraints(self) -> list[ExprAST]:
        """Emit exact Clifford metric identities e_k . e_k = eta_k as canonical ExprASTs."""
        return [
            canonicalize_ast(
                Op("eq", Op("inner", Sym(f"e{k + 1}"), Sym(f"e{k + 1}")), Rat(self.eta[k])),
                make_monic=False,
            )
            for k in range(self.n)
        ]

class SpinEquivariantBivectorLayer(nn.Module):
    """
    Minimal exact Spin(p, q)-equivariant geometric-algebra layer on bivector
    channels X of shape (..., C_in, m):
      Y = W_lin(X) + Gate_MLP(<X, X>_0) * W_prod([U(X), V(X)]_spin)
    Guarantees f(Ad_R X) == Ad_R f(X) to FP64 machine precision for all R in Spin(p, q).
    """

    _S_t: torch.Tensor
    _grade0_diag_t: torch.Tensor

    def __init__(self, alg: CliffordBivectorAlgebra, c_in: int, c_out: int) -> None:
        super().__init__()
        self.alg = alg
        self.c_in = c_in
        self.c_out = c_out
        self.lin = nn.Parameter(torch.randn(c_out, c_in, dtype=torch.float64, device=alg.device) * (1.0 / math.sqrt(c_in)))
        self.u_proj = nn.Parameter(torch.randn(c_out, c_in, dtype=torch.float64, device=alg.device) * (1.0 / math.sqrt(c_in)))
        self.v_proj = nn.Parameter(torch.randn(c_out, c_in, dtype=torch.float64, device=alg.device) * (1.0 / math.sqrt(c_in)))
        self.gate_mlp = nn.Sequential(
            nn.Linear(c_in * c_in, max(8, c_out), dtype=torch.float64, device=alg.device),
            nn.SiLU(),
            nn.Linear(max(8, c_out), c_out, dtype=torch.float64, device=alg.device),
            nn.Tanh(),
        )
        self.register_buffer("_S_t", alg.S_t, persistent=False)
        self.register_buffer("_grade0_diag_t", alg.grade0_diag_t, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev = self.lin.device
        x_t = x.to(device=dev, dtype=torch.float64)
        # Linear channel mix: equivariant
        y_lin = torch.einsum("oi,...im->...om", self.lin, x_t)
        # Grade-0 scalar Gram matrix <X, X>_0: strictly Spin(p, q)-invariant
        gram = torch.einsum("...im,...jm,m->...ij", x_t, x_t, self._grade0_diag_t)
        gates = self.gate_mlp(gram.reshape(*x_t.shape[:-2], self.c_in * self.c_in)).unsqueeze(-1)
        # Equivariant bilinear Clifford commutator product
        u = torch.einsum("oi,...im->...om", self.u_proj, x_t)
        v = torch.einsum("oi,...im->...om", self.v_proj, x_t)
        comm = torch.einsum("...a,...b,abc->...c", u, v, self._S_t)
        return y_lin + gates * comm

# =============================================================================
# 3. Functorial Homomorphism Optimizer & Rotor Sparsifier
# =============================================================================

@dataclass(frozen=True)
class CliffordEmbeddingResult:
    signature: tuple[int, int, int]
    generator_names: tuple[str, ...]
    W_float: np.ndarray                         # Shape (d, m)
    W_rational: list[list[Fraction]] | None     # Exact snapped bivector coords
    homomorphism_loss_float: float
    exact_symbolic_verified: bool
    bracket_checks: list[CommutingCheck]
    centralizer_dim: int                        # Dim of commuting partner in spin(p, q)
    coset_complement_dim: int                   # m - d

def find_clifford_bivector_embedding(
    alg: CliffordBivectorAlgebra,
    generator_names: Sequence[str],
    tensor_1based: dict[tuple[int, int, int], Fraction],
    *,
    num_restarts: int = 12,
    adam_steps: int = 450,
    lbfgs_steps: int = 80,
    rotor_align_steps: int = 350,
    hom_tol: float = 1e-8,
    rat_tol: float = 1e-5,
    seed: int = 42,
) -> CliffordEmbeddingResult:
    """
    Search for an injective Lie-algebra homomorphism Phi: g_IR -> Lambda^2 Cl(p, q):
      1. Batched multi-start FP64 Adam minimizing ||[Phi(La), Phi(Lb)] - sum f^c_{ab} Phi(Lc)||^2
         with singular-value non-degeneracy guard.
      2. L-BFGS polish of the best candidate to ~1e-15 precision.
      3. Spin(p, q) adjoint rotor alignment (W' = W @ exp(ad_theta)^T) with L1 sparsity
         and unregularized boost-scale balancing to snap onto canonical rational Clifford blades.
      4. Exact Fraction verification of every commutation relation + rank & centralizer check.
    """
    rng_gen = torch.Generator(device="cpu").manual_seed(seed)
    d = len(generator_names)
    m = alg.m
    dev = alg.device

    if d == 0:
        return CliffordEmbeddingResult(
            signature=(alg.p, alg.q, 0),
            generator_names=(),
            W_float=np.zeros((0, m), dtype=np.float64),
            W_rational=None,
            homomorphism_loss_float=0.0,
            exact_symbolic_verified=False,
            bracket_checks=[],
            centralizer_dim=m,
            coset_complement_dim=m,
        )

    if d > m:
        return CliffordEmbeddingResult(
            signature=(alg.p, alg.q, 0),
            generator_names=tuple(generator_names),
            W_float=np.zeros((d, m), dtype=np.float64),
            W_rational=None,
            homomorphism_loss_float=float("inf"),
            exact_symbolic_verified=False,
            bracket_checks=[
                CommutingCheck(
                    source_op="dim(g_IR)",
                    target_op=f"dim(spin({alg.p},{alg.q}))",
                    discrepancy_norm=float(d - m),
                    exact_symbolic_match=False,
                )
            ],
            centralizer_dim=0,
            coset_complement_dim=m - d,
        )

    # Build FP64 structure-constant tensor f[a, b, c] = f^c_{ab} (0-indexed)
    f_np = np.zeros((d, d, d), dtype=np.float64)
    for (a1, b1, c1), val in tensor_1based.items():
        f_np[a1 - 1, b1 - 1, c1 - 1] = float(val)
    f_t = torch.tensor(f_np, dtype=torch.float64, device=dev)
    f_max = float(np.max(np.abs(f_np))) if f_np.size > 0 else 0.0
    # Only rescale extreme structure-constant scales (preserving exact unit/integer behavior)
    w_scale = f_max if (f_max > 0.0 and (f_max < 0.5 or f_max > 5.0)) else 1.0
    f_opt_t = f_t / w_scale
    hom_tol_eff = hom_tol * (w_scale * w_scale)
    min_sv_floor = 0.1 * w_scale
    rat_zero_tol = rat_tol * min(1.0, w_scale)
    rat_max_den = min(10**6, max(120, int(math.ceil(120.0 / max(w_scale, 1e-4)))))

    # Pairs a < b for loss evaluation (explicit torch.long avoids float32 IndexError when d == 1)
    pair_a = torch.tensor(
        [a for a in range(d) for b in range(a + 1, d)], dtype=torch.long, device=dev
    )
    pair_b = torch.tensor(
        [b for a in range(d) for b in range(a + 1, d)], dtype=torch.long, device=dev
    )

    def _hom_residual_opt(W_batch: torch.Tensor) -> torch.Tensor:
        # Residual in rescaled coordinates W_tilde = W / w_scale against f_opt = f / w_scale
        # W_batch: (..., d, m)
        Wa = W_batch[..., pair_a, :]                                       # (..., P, m)
        Wb = W_batch[..., pair_b, :]                                       # (..., P, m)
        lhs = alg.bivector_bracket(Wa, Wb)                                 # (..., P, m)
        f_pairs = f_opt_t[pair_a, pair_b, :]                               # (P, d)
        rhs = torch.einsum("pc,...cm->...pm", f_pairs, W_batch)            # (..., P, m)
        return lhs - rhs

    # Identify generators whose independent positive rescaling W_k -> lambda_k W_k is
    # an exact Lie-algebra automorphism (e.g. d=1 U(1), central U(1)s, or nilpotent E in [H,E]=2E).
    free_scale_gens: list[int] = []
    for k in range(d):
        is_free = True
        for (a1, b1, c1), val in tensor_1based.items():
            if val == 0:
                continue
            net = (
                (1 if (a1 - 1) == k else 0)
                + (1 if (b1 - 1) == k else 0)
                - (1 if (c1 - 1) == k else 0)
            )
            if net != 0:
                is_free = False
                break
        if is_free:
            free_scale_gens.append(k)

    def _normalize_free_scales(W_arr: np.ndarray) -> np.ndarray:
        if not free_scale_gens or not np.all(np.isfinite(W_arr)):
            return W_arr
        W_out = W_arr.copy()
        for k in free_scale_gens:
            row = W_out[k]
            max_abs = float(np.max(np.abs(row))) if row.size > 0 else 0.0
            if max_abs > 1e-12:
                dom_idx = int(np.argmax(np.abs(row)))
                sgn = -1.0 if row[dom_idx] < 0.0 else 1.0
                W_out[k] = row / (sgn * max_abs)
        return W_out

    def _try_snap_exact(W_arr: np.ndarray) -> list[list[Fraction]] | None:
        if not np.all(np.isfinite(W_arr)):
            return None
        try:
            snapped = [
                [
                    Fraction(0)
                    if abs(float(W_arr[a, idx])) < rat_zero_tol
                    else ExactRational.from_float(
                        float(W_arr[a, idx]), tol=rat_tol, max_denominator=rat_max_den
                    ).to_fraction()
                    for idx in range(m)
                ]
                for a in range(d)
            ]
        except ValueError:
            return None
        W_rat_np = np.array([[float(x) for x in row] for row in snapped], dtype=np.float64)
        svals_rat = np.linalg.svd(W_rat_np, compute_uv=False)
        if svals_rat.size != d or float(svals_rat[-1]) <= min_sv_floor:
            return None
        for a in range(d):
            for b in range(a + 1, d):
                lhs_q = alg.exact_rational_bracket(snapped[a], snapped[b])
                rhs_q = [Fraction(0)] * m
                for c in range(d):
                    fc = tensor_1based.get((a + 1, b + 1, c + 1), Fraction(0))
                    if fc != 0:
                        for idx in range(m):
                            rhs_q[idx] += fc * snapped[c][idx]
                if lhs_q != rhs_q:
                    return None
        return snapped

    # --- Stage 1: Batched Multi-Start Adam ---
    W_init = torch.randn(
        (num_restarts, d, m), generator=rng_gen, dtype=torch.float64
    ).to(dev) * 0.8
    W_batch = nn.Parameter(W_init)
    opt = torch.optim.Adam([W_batch], lr=0.05)

    for _step in range(adam_steps):
        opt.zero_grad(set_to_none=True)
        res = _hom_residual_opt(W_batch)
        hom_per_b = torch.sum(res * res, dim=(-2, -1))
        # Guard against collapse to the trivial 0 homomorphism or rank deficiency
        svals = torch.linalg.svdvals(W_batch)  # (B, d)
        rank_pen = torch.relu(0.75 - svals[:, -1]) ** 2 + 0.05 * torch.relu(svals[:, 0] - 4.0) ** 2
        loss = torch.sum(hom_per_b + 0.5 * rank_pen)
        loss.backward()
        opt.step()

    with torch.no_grad():
        res_all = _hom_residual_opt(W_batch)
        hom_scores = torch.sum(res_all * res_all, dim=(-2, -1))
        svals_all = torch.linalg.svdvals(W_batch)
        # Prefer full-rank embeddings
        valid_scores = hom_scores + 1e3 * torch.relu(0.25 - svals_all[:, -1]) ** 2
        best_idx = int(torch.argmin(valid_scores).item())
        W_best_init = W_batch[best_idx].detach().clone()

    # --- Stage 2: L-BFGS Polish to Machine Precision ---
    W_single = nn.Parameter(W_best_init)
    lbfgs = torch.optim.LBFGS(
        [W_single], lr=1.0, max_iter=lbfgs_steps, tolerance_grad=1e-15, tolerance_change=1e-15,
        line_search_fn="strong_wolfe",
    )

    def _lbfgs_closure() -> torch.Tensor:
        lbfgs.zero_grad(set_to_none=True)
        res = _hom_residual_opt(W_single)
        hom_l = torch.sum(res * res)
        sv = torch.linalg.svdvals(W_single)
        # Keep rank protected without biasing valid embeddings away from zero residual
        pen = 10.0 * (torch.relu(0.3 - sv[-1]) ** 2)
        tot = hom_l + pen
        tot.backward()
        return tot

    try:
        lbfgs.step(_lbfgs_closure)
    except RuntimeError:
        pass

    with torch.no_grad():
        W_polished = W_single.detach().clone()
        if not torch.isfinite(W_polished).all():
            W_polished = W_best_init.clone()
        if torch.isfinite(W_polished).all():
            hom_loss_val = float(torch.sqrt(torch.sum(_hom_residual_opt(W_polished) ** 2)).item())
            min_sv = float(torch.linalg.svdvals(W_polished)[-1].item())
        else:
            hom_loss_val = float("inf")
            min_sv = 0.0
        if not math.isfinite(hom_loss_val):
            hom_loss_val = float("inf")

    # --- Stage 3: Spin(p, q) Rotor Alignment for Canonical Rational Sparsity ---
    if hom_loss_val < hom_tol and min_sv > 0.1:
        free_set = set(free_scale_gens)
        non_free_idx = [k for k in range(d) if k not in free_set]

        def _scale_invariant_rows(W_mat: torch.Tensor) -> torch.Tensor:
            if not free_scale_gens:
                return W_mat
            rows_out = [
                W_mat[k] / torch.sqrt(torch.sum(W_mat[k] * W_mat[k]) + 1e-12)
                if k in free_set
                else W_mat[k]
                for k in range(d)
            ]
            return torch.stack(rows_out, dim=0)

        theta = nn.Parameter(torch.zeros(m, dtype=torch.float64, device=dev))
        opt_r = torch.optim.Adam([theta], lr=0.05)
        for _ in range(rotor_align_steps):
            opt_r.zero_grad(set_to_none=True)
            Ad = alg.spin_adjoint_matrix(theta)
            W_rot = _scale_invariant_rows(W_polished @ Ad.T)
            l1_smooth = torch.sum(torch.sqrt(W_rot * W_rot + 1e-10))
            # Mild damping on hyperbolic boost angles keeps non-compact frames finite
            boost_reg = 1e-4 * torch.sum((theta * alg.boost_mask_t) ** 2)
            (l1_smooth + boost_reg).backward()
            opt_r.step()

        # L-BFGS sharpening of the alignment rotor (with gentle boost damping)
        lbfgs_r = torch.optim.LBFGS(
            [theta], lr=1.0, max_iter=40, line_search_fn="strong_wolfe"
        )

        def _rotor_closure() -> torch.Tensor:
            lbfgs_r.zero_grad(set_to_none=True)
            Ad = alg.spin_adjoint_matrix(theta)
            W_rot = _scale_invariant_rows(W_polished @ Ad.T)
            loss_r = torch.sum(torch.sqrt(W_rot * W_rot + 1e-12)) + 1e-5 * torch.sum(
                (theta * alg.boost_mask_t) ** 2
            )
            loss_r.backward()
            return loss_r

        try:
            lbfgs_r.step(_rotor_closure)
        except RuntimeError:
            pass

        # Smooth boost-only Frobenius balancing to eliminate continuous Cartan/boost scale drift
        # (e.g. E -> lambda E, F -> lambda^{-1} F in sl(2,R) -> Cl(2,1) where boost_reg pulls lambda != 1).
        # Skip boost balancing when W_sparse (after free-scale normalization) already snaps cleanly.
        with torch.no_grad():
            W_sparse = (W_polished @ alg.spin_adjoint_matrix(theta).T).detach()
            if not torch.isfinite(W_sparse).all():
                W_sparse = W_polished.clone()
            if free_scale_gens:
                W_sparse = torch.tensor(
                    _normalize_free_scales(W_sparse.cpu().numpy()), dtype=torch.float64, device=dev
                )
            sparse_snaps = _try_snap_exact(W_sparse.cpu().numpy() * w_scale) is not None
        if alg.q > 0 and alg.p > 0 and not sparse_snaps and non_free_idx:
            theta_b = nn.Parameter(torch.zeros(m, dtype=torch.float64, device=dev))
            lbfgs_bal = torch.optim.LBFGS(
                [theta_b],
                lr=1.0,
                max_iter=50,
                tolerance_grad=1e-15,
                tolerance_change=1e-15,
                line_search_fn="strong_wolfe",
            )

            def _boost_balance_closure() -> torch.Tensor:
                lbfgs_bal.zero_grad(set_to_none=True)
                Ad_b = alg.spin_adjoint_matrix(theta_b * alg.boost_mask_t)
                W_bal = W_sparse @ Ad_b.T
                W_bal_nf = W_bal[non_free_idx]
                loss_b = torch.sum(W_bal_nf * W_bal_nf)
                loss_b.backward()
                return loss_b

            try:
                lbfgs_bal.step(_boost_balance_closure)
            except RuntimeError:
                pass
            with torch.no_grad():
                W_bal_cand = (
                    W_sparse @ alg.spin_adjoint_matrix(theta_b * alg.boost_mask_t).T
                ).detach()
                if torch.isfinite(W_bal_cand).all():
                    if free_scale_gens:
                        W_bal_cand = torch.tensor(
                            _normalize_free_scales(W_bal_cand.cpu().numpy()), dtype=torch.float64, device=dev
                        )
                    bal_hom = float(torch.sqrt(torch.sum(_hom_residual_opt(W_bal_cand) ** 2)).item())
                    bal_svals = torch.linalg.svdvals(W_bal_cand)
                    if (
                        math.isfinite(bal_hom)
                        and bal_hom <= max(hom_tol, 10.0 * hom_loss_val)
                        and float(bal_svals[-1].item()) > 0.1
                        and float(bal_svals[0].item()) < 1e3
                    ):
                        W_sparse = W_bal_cand

            # Compact-only L1 alignment after boost balancing aligns remaining spatial axes
            # without disturbing the balanced boost norm (e.g. H -> [0, 2, 0] in Cl(2, 1)).
            compact_mask = 1.0 - alg.boost_mask_t
            if float(torch.sum(compact_mask).item()) > 0.0 and _try_snap_exact(W_sparse.cpu().numpy() * w_scale) is None:
                theta_c = nn.Parameter(torch.zeros(m, dtype=torch.float64, device=dev))
                lbfgs_c = torch.optim.LBFGS(
                    [theta_c], lr=1.0, max_iter=40, line_search_fn="strong_wolfe"
                )

                def _compact_closure() -> torch.Tensor:
                    lbfgs_c.zero_grad(set_to_none=True)
                    Ad_c = alg.spin_adjoint_matrix(theta_c * compact_mask)
                    W_c = _scale_invariant_rows(W_sparse @ Ad_c.T)
                    loss_c = torch.sum(torch.sqrt(W_c * W_c + 1e-12))
                    loss_c.backward()
                    return loss_c

                try:
                    lbfgs_c.step(_compact_closure)
                except RuntimeError:
                    pass
                with torch.no_grad():
                    W_c_cand = (W_sparse @ alg.spin_adjoint_matrix(theta_c * compact_mask).T).detach()
                    if torch.isfinite(W_c_cand).all():
                        if free_scale_gens:
                            W_c_cand = torch.tensor(
                                _normalize_free_scales(W_c_cand.cpu().numpy()), dtype=torch.float64, device=dev
                            )
                        c_hom = float(torch.sqrt(torch.sum(_hom_residual_opt(W_c_cand) ** 2)).item())
                        c_svals = torch.linalg.svdvals(W_c_cand)
                        if math.isfinite(c_hom) and c_hom <= max(hom_tol, 10.0 * hom_loss_val) and float(c_svals[-1].item()) > 0.1:
                            W_sparse = W_c_cand

        with torch.no_grad():
            W_aligned = W_sparse
            if torch.isfinite(W_aligned).all():
                aligned_hom = float(torch.sqrt(torch.sum(_hom_residual_opt(W_aligned) ** 2)).item())
                aligned_svals = torch.linalg.svdvals(W_aligned)
                aligned_min_sv = float(aligned_svals[-1].item())
                aligned_max_sv = float(aligned_svals[0].item())
                if (
                    math.isfinite(aligned_hom)
                    and aligned_hom <= max(hom_tol, 10.0 * hom_loss_val)
                    and aligned_min_sv > 0.1
                    and aligned_max_sv < 1e3
                ):
                    W_polished = W_aligned
                    hom_loss_val = aligned_hom
                    min_sv = aligned_min_sv

    # Apply exact free-scale normalization on abelian / nilpotent generators before snapping
    if hom_loss_val < hom_tol and min_sv > 0.1 and free_scale_gens:
        W_norm_np = _normalize_free_scales(W_polished.cpu().numpy())
        W_norm_t = torch.tensor(W_norm_np, dtype=torch.float64, device=dev)
        with torch.no_grad():
            norm_hom = float(torch.sqrt(torch.sum(_hom_residual_opt(W_norm_t) ** 2)).item())
            norm_min_sv = float(torch.linalg.svdvals(W_norm_t)[-1].item())
            if math.isfinite(norm_hom) and norm_hom <= max(hom_tol, 10.0 * hom_loss_val) and norm_min_sv > 0.1:
                W_polished = W_norm_t
                hom_loss_val = norm_hom
                min_sv = norm_min_sv

    # Unscale back to original structure-constant coordinates W = w_scale * W_tilde
    if w_scale != 1.0:
        W_polished = W_polished * w_scale
        hom_loss_val = hom_loss_val * (w_scale * w_scale)
        min_sv = min_sv * w_scale

    W_np = W_polished.cpu().numpy()

    # --- Stage 4: Exact Rational Snapping & Commutation Verification ---
    W_rat: list[list[Fraction]] | None = None
    exact_ok = False
    if hom_loss_val < hom_tol_eff and min_sv > min_sv_floor:
        W_rat = _try_snap_exact(W_np)

    checks: list[CommutingCheck] = []
    all_brackets_exact = (W_rat is not None) and (min_sv > min_sv_floor)

    for a in range(d):
        for b in range(a + 1, d):
            # Float discrepancy
            lhs_f = alg.bivector_bracket(W_polished[a], W_polished[b])
            rhs_f = torch.einsum("c,cm->m", f_t[a, b, :], W_polished)
            disc_f = float(torch.linalg.norm(lhs_f - rhs_f).item())
            safe_disc = disc_f if math.isfinite(disc_f) else 1e12

            exact_pair = False
            if W_rat is not None:
                lhs_q = alg.exact_rational_bracket(W_rat[a], W_rat[b])
                rhs_q = [Fraction(0)] * m
                for c in range(d):
                    fc = tensor_1based.get((a + 1, b + 1, c + 1), Fraction(0))
                    if fc != 0:
                        for idx in range(m):
                            rhs_q[idx] += fc * W_rat[c][idx]
                exact_pair = (lhs_q == rhs_q)
            if not exact_pair:
                all_brackets_exact = False

            checks.append(
                CommutingCheck(
                    source_op=f"[{generator_names[a]}, {generator_names[b]}]",
                    target_op=f"[Phi({generator_names[a]}), Phi({generator_names[b]})]_Cl({alg.p},{alg.q})",
                    discrepancy_norm=0.0 if exact_pair else safe_disc,
                    exact_symbolic_match=exact_pair,
                )
            )

    if d == 1:
        exact_single = (W_rat is not None) and (min_sv > min_sv_floor)
        checks.append(
            CommutingCheck(
                source_op=f"[{generator_names[0]}, {generator_names[0]}]",
                target_op=f"injective Phi({generator_names[0]}) in Cl({alg.p},{alg.q})",
                discrepancy_norm=0.0 if exact_single else (1.0 if min_sv <= min_sv_floor else rat_tol),
                exact_symbolic_match=exact_single,
            )
        )

    exact_ok = all_brackets_exact and len(checks) > 0

    # Compute dimension of the centralizer Z_{spin(p,q)}(Phi(g_IR)) = {X in Lambda^2 : [Phi(La), X] = 0}
    cent_dim = 0
    if hom_loss_val < hom_tol_eff and min_sv > min_sv_floor:
        # Stack ad(Phi(L_a)) of shape (d*m, m)
        ad_stack = torch.einsum("da,abc->dcb", W_polished, alg.S_t).reshape(d * m, m)
        svals_c = torch.linalg.svdvals(ad_stack).cpu().numpy()
        s_ref = max(float(svals_c[0]), 1e-15) if svals_c.size else 1.0
        cent_dim = int(np.sum(svals_c < 1e-7 * s_ref)) + max(0, m - len(svals_c))

    return CliffordEmbeddingResult(
        signature=(alg.p, alg.q, 0),
        generator_names=tuple(generator_names),
        W_float=W_np,
        W_rational=W_rat if exact_ok else None,
        homomorphism_loss_float=hom_loss_val,
        exact_symbolic_verified=exact_ok,
        bracket_checks=checks,
        centralizer_dim=cent_dim,
        coset_complement_dim=m - d,
    )

# =============================================================================
# 4. Exact SymPy Covariant Invariant & Clifford Casimir/Pfaffian Synthesizer
# =============================================================================

@dataclass(frozen=True)
class InvariantBridgeSynthesis:
    strict_scalar_indices: tuple[int, ...]
    has_adjoint_multiplet: bool
    casimir_2_ast: ExprAST | None
    casimir_2_hash: str | None
    matched_scalar_invariant_index: int | None
    pfaffian_4_asts: dict[str, ExprAST]
    invariant_checks: list[CommutingCheck]

def _poly_to_monomial_dict(expr: sp.Expr, syms: Sequence[sp.Symbol]) -> dict[tuple[int, ...], Fraction]:
    poly = sp.Poly(sp.expand(expr), *syms, domain=sp.QQ)
    return {
        exp: Fraction(int(c.numerator), int(c.denominator))
        for exp, c in poly.as_dict().items()
    }

def synthesize_clifford_casimirs(
    spec: DynamicalInvariantSpec,
    alg: CliffordBivectorAlgebra,
    embedding: CliffordEmbeddingResult,
    tensor_1based: dict[tuple[int, int, int], Fraction],
) -> InvariantBridgeSynthesis:
    """
    Analyze DynamicalInvariantSpec.conserved_invariants under symmetry_generators:
      1. Classify strict G_IR-scalars (L_a(h_k) == 0) and prune dependent invariants.
      2. Solve rho(L_a) U = -U ad(L_a)^T in exact rational arithmetic to align any
         adjoint-covariant invariant multiplet h~_b(x) (so L_a(M) = -[Phi(L_a), M]).
      3. Form Clifford moment bivector M(x) = sum_b h~_b(x) Phi(L_b) and extract
         exact grade-0 quadratic Casimir <M(x), M(x)>_0 and invariant grade-4 Pfaffian <M(x), M(x)>_4.
      4. Verify L_a(Cl_Casimir_2) == 0 and check hash equality against strict scalars.
    """
    if (
        not embedding.exact_symbolic_verified
        or embedding.W_rational is None
        or not spec.conserved_invariants
        or not spec.symmetry_generators
    ):
        return InvariantBridgeSynthesis((), False, None, None, None, {}, [])

    syms = [sp.Symbol(s.name) for s in spec.phase_symbols]
    d = len(spec.symmetry_generators)
    n_inv = len(spec.conserved_invariants)

    # Convert generator vector fields and candidate invariants to SymPy
    gen_vfs: list[list[sp.Expr]] = [
        [sp.expand(ast_to_sympy(g.vector_field_ast.get(s.name, Rat(0)))) for s in spec.phase_symbols]
        for g in spec.symmetry_generators
    ]
    inv_exprs: list[sp.Expr] = [
        sp.expand(ast_to_sympy(inv.expr)) for inv in spec.conserved_invariants
    ]

    def _lie_deriv(gen_idx: int, expr: sp.Expr) -> sp.Expr:
        vf = gen_vfs[gen_idx]
        return sp.expand(sum(vf[i] * sp.diff(expr, syms[i]) for i in range(len(syms))))

    # 1. Identify strict scalars across all original invariants
    strict_scalars: list[int] = [
        k for k in range(n_inv) if all(_lie_deriv(a, inv_exprs[k]) == 0 for a in range(d))
    ]

    # Build monomial matrix and prune linearly dependent invariants via exact RREF
    try:
        inv_dicts = [_poly_to_monomial_dict(e, syms) for e in inv_exprs]
    except sp.PolynomialError:
        return InvariantBridgeSynthesis(tuple(strict_scalars), False, None, None, None, {}, [])
    all_monoms = sorted({m_exp for d_m in inv_dicts for m_exp in d_m})
    if not all_monoms:
        return InvariantBridgeSynthesis(tuple(strict_scalars), False, None, None, None, {}, [])

    H_full = sp.Matrix([
        [
            sp.Rational(
                inv_dicts[k].get(mon, Fraction(0)).numerator,
                inv_dicts[k].get(mon, Fraction(0)).denominator,
            )
            for k in range(n_inv)
        ]
        for mon in all_monoms
    ])
    _, pivot_cols = H_full.rref()
    pivot_list = list(pivot_cols)
    n_indep = len(pivot_list)
    if n_indep < d:
        return InvariantBridgeSynthesis(tuple(strict_scalars), False, None, None, None, {}, [])

    indep_exprs = [inv_exprs[idx] for idx in pivot_list]
    H_mat = H_full[:, pivot_list]  # Full column rank (n_monoms x n_indep)

    rho_mats: list[sp.Matrix] = []
    closed_on_invariants = True

    for a in range(d):
        cols_a: list[sp.Matrix] = []
        for k in range(n_indep):
            lh = _lie_deriv(a, indep_exprs[k])
            if lh == 0:
                cols_a.append(sp.zeros(n_indep, 1))
                continue
            try:
                lh_dict = _poly_to_monomial_dict(lh, syms)
            except sp.PolynomialError:
                closed_on_invariants = False
                break
            if not set(lh_dict.keys()).issubset(set(all_monoms)):
                closed_on_invariants = False
                break
            rhs_vec = sp.Matrix([
                sp.Rational(
                    lh_dict.get(mon, Fraction(0)).numerator,
                    lh_dict.get(mon, Fraction(0)).denominator,
                )
                for mon in all_monoms
            ])
            # Exact linear solve H_mat * c = rhs_vec (unique since H_mat has full column rank)
            sol_set = sp.linsolve((H_mat, rhs_vec))
            if not sol_set:
                closed_on_invariants = False
                break
            sol_tuple = next(iter(sol_set))
            if any(entry.free_symbols for entry in sol_tuple):
                closed_on_invariants = False
                break
            cols_a.append(sp.Matrix(list(sol_tuple)))
        if not closed_on_invariants:
            break
        rho_mats.append(sp.Matrix.hstack(*cols_a))

    # 2. Solve exact intertwining equation: rho(L_a) U + U ad(L_a)^T = 0 for U (n_indep x d)
    #    Because L_a(h~_c) = sum_j (rho_a U)_{j,c} h_j = -sum_b ad(L_a)_{c,b} h~_b,
    #    the moment bivector M(x) = sum_c h~_c(x) Phi(L_c) satisfies L_a(M) = -[Phi(L_a), M],
    #    guaranteeing L_a(<M, M>_0) = 0 for both compact and non-compact algebras.
    if not closed_on_invariants:
        return InvariantBridgeSynthesis(tuple(strict_scalars), False, None, None, None, {}, [])

    ad_mats: list[sp.Matrix] = []
    for a in range(d):
        M_ad = sp.zeros(d, d)
        for b in range(d):
            for c in range(d):
                val = tensor_1based.get((a + 1, b + 1, c + 1), Fraction(0))
                if val != 0:
                    M_ad[c, b] = sp.Rational(val.numerator, val.denominator)
        ad_mats.append(M_ad)

    # Vectorize U (col-major, length n_indep * d):
    # vec(rho_a U + U ad_a^T) = (I_d (x) rho_a + ad_a (x) I_{n_indep}) vec(U) = 0
    I_d = sp.eye(d)
    I_inv = sp.eye(n_indep)
    eq_blocks = [
        sp.kronecker_product(I_d, rho_mats[a]) + sp.kronecker_product(ad_mats[a], I_inv)
        for a in range(d)
    ]
    intertwiner_sys = sp.Matrix.vstack(*eq_blocks)
    null_vecs = intertwiner_sys.nullspace()

    def _unvec(vec: sp.Matrix) -> sp.Matrix:
        return sp.Matrix(n_indep, d, lambda r, c: vec[c * n_indep + r])

    # Search single basis vectors first, then integer linear combinations (for reducible/semisimple algebras)
    chosen_U: sp.Matrix | None = None
    basis_Us = [_unvec(v) for v in null_vecs]
    for U_cand in basis_Us:
        if U_cand.rank() == d:
            chosen_U = U_cand
            break

    if chosen_U is None and len(basis_Us) > 1:
        k_null = len(basis_Us)
        candidate_weights: list[list[int]] = [
            [1] * k_null,
            [i + 1 for i in range(k_null)],
            [((-1) ** i) * (i + 1) for i in range(k_null)],
            [2**i for i in range(k_null)],
        ]
        rng_comb = np.random.default_rng(0)
        for _ in range(8):
            w_rand = [int(x) for x in rng_comb.integers(-5, 6, size=k_null)]
            if any(w != 0 for w in w_rand):
                candidate_weights.append(w_rand)
        for weights in candidate_weights:
            U_comb = sp.zeros(n_indep, d)
            for w_i, U_i in zip(weights, basis_Us, strict=True):
                if w_i != 0:
                    U_comb += w_i * U_i
            if U_comb.rank() == d:
                chosen_U = U_comb
                break

    if chosen_U is None:
        return InvariantBridgeSynthesis(tuple(strict_scalars), False, None, None, None, {}, [])

    # 3. Form aligned adjoint multiplet h~_b(x) = sum_k U_{k,b} h_k(x) and moment bivector M(x)
    h_aligned = [
        sp.expand(sum(chosen_U[k, b] * indep_exprs[k] for k in range(n_indep)))
        for b in range(d)
    ]

    W_rat = embedding.W_rational
    # M_alpha(x) = sum_b h~_b(x) * W_rat[b][alpha]
    M_components: list[sp.Expr] = [
        sp.expand(
            sum(
                sp.Rational(W_rat[b][alpha].numerator, W_rat[b][alpha].denominator) * h_aligned[b]
                for b in range(d)
                if W_rat[b][alpha] != 0
            )
        )
        for alpha in range(alg.m)
    ]

    # Exact grade-0 quadratic Casimir: <M(x), M(x)>_0 = sum_alpha grade0_diag[alpha] * M_alpha(x)^2
    c2_expr = sp.expand(
        sum(alg.grade0_diag_int[alpha] * (M_components[alpha] ** 2) for alpha in range(alg.m))
    )

    checks: list[CommutingCheck] = []
    c2_ast: ExprAST | None = None
    c2_hash: str | None = None
    matched_idx: int | None = None

    if c2_expr != 0:
        c2_ast, c2_hash = hash_expr_ast(sympy_to_ast(c2_expr), make_monic=True)
        c2_inv_ok = all(_lie_deriv(a, c2_expr) == 0 for a in range(d))
        checks.append(
            CommutingCheck(
                source_op="L_a(Cl_Casimir_2)",
                target_op="0",
                discrepancy_norm=0.0 if c2_inv_ok else 1.0,
                exact_symbolic_match=c2_inv_ok,
            )
        )
        # Check if any strict scalar invariant in DynamicalInvariantSpec matches Cl_Casimir_2
        for idx in strict_scalars:
            _, h_sc = hash_expr_ast(spec.conserved_invariants[idx].expr, make_monic=True)
            if h_sc == c2_hash:
                matched_idx = idx
                checks.append(
                    CommutingCheck(
                        source_op=f"conserved_invariants[{idx}]",
                        target_op="Cl_Casimir_2",
                        discrepancy_norm=0.0,
                        exact_symbolic_match=True,
                    )
                )
                break

    # Exact grade-4 Pfaffian components: <M(x), M(x)>_4 (emit only G_IR-invariant components)
    pfaffian_asts: dict[str, ExprAST] = {}
    if alg.four_blades:
        quad_exprs = [sp.Integer(0) for _ in range(len(alg.four_blades))]
        for a_idx, b_idx, q_idx, sgn in alg.grade4_sparse:
            if M_components[a_idx] != 0 and M_components[b_idx] != 0:
                quad_exprs[q_idx] += sgn * M_components[a_idx] * M_components[b_idx]
        for q_idx, expr_q in enumerate(quad_exprs):
            exp_q = sp.expand(expr_q)
            if exp_q != 0 and all(_lie_deriv(a, exp_q) == 0 for a in range(d)):
                quad = alg.four_blades[q_idx]
                lbl = "Cl_Pf4_" + "".join(str(x + 1) for x in quad)
                pf_ast, _ = hash_expr_ast(sympy_to_ast(exp_q), make_monic=True)
                pfaffian_asts[lbl] = pf_ast

    return InvariantBridgeSynthesis(
        strict_scalar_indices=tuple(strict_scalars),
        has_adjoint_multiplet=True,
        casimir_2_ast=c2_ast,
        casimir_2_hash=c2_hash,
        matched_scalar_invariant_index=matched_idx,
        pfaffian_4_asts=pfaffian_asts,
        invariant_checks=checks,
    )

# =============================================================================
# 5. Unified Proposer: DynamicalInvariantSpec -> Candidate BridgeMorphism
# =============================================================================

@dataclass(frozen=True)
class BridgeProposalReport:
    bridge: BridgeMorphism
    bridge_hash: str
    embedding: CliffordEmbeddingResult
    invariants: InvariantBridgeSynthesis
    accepted: bool

def propose_clifford_bridge_morphism(
    dynamical_spec: DynamicalInvariantSpec,
    target_clifford_signature: tuple[int, int, int],
    *,
    source_hash: str | None = None,
    target_algebraic_hash: str | None = None,
    num_restarts: int = 12,
    seed: int = 42,
    device: torch.device | None = None,
) -> BridgeProposalReport:
    """
    Consume DynamicalInvariantSpec.structure_constants and conserved_invariants
    to propose and symbolically check a candidate UV-to-IR BridgeMorphism into Cl(p, q).
    """
    p, q, r = target_clifford_signature
    if r != 0:
        raise ValueError("Degenerate Clifford signatures (r != 0) are not supported in spin(p, q).")

    src_h = source_hash or hash_dynamical_spec(dynamical_spec)
    tgt_h = target_algebraic_hash or f"cl_{p}_{q}_0_spin"

    if not dynamical_spec.structure_constants:
        raise ValueError("DynamicalInvariantSpec.structure_constants is empty or None.")

    gen_names_opt = (
        [g.name for g in dynamical_spec.symmetry_generators]
        if dynamical_spec.symmetry_generators
        else None
    )
    gen_names, tensor_1b, antisym_witness = normalize_structure_constants(
        dynamical_spec.structure_constants, generator_names=gen_names_opt
    )
    if antisym_witness is not None:
        raise ValueError(f"Invalid structure_constants (antisymmetry error): {antisym_witness}")

    # Verify exact Jacobi identity before spending optimizer budget
    d_gen = len(gen_names)
    for a in range(1, d_gen + 1):
        for b in range(a + 1, d_gen + 1):
            for c in range(b + 1, d_gen + 1):
                jac = compute_jacobiator(tensor_1b, d_gen, a, b, c)
                if jac:
                    raise ValueError(
                        f"Invalid structure_constants (Jacobi identity failed on "
                        f"({gen_names[a - 1]}, {gen_names[b - 1]}, {gen_names[c - 1]})): {jac}"
                    )

    alg = CliffordBivectorAlgebra(p, q, device=device)
    emb = find_clifford_bivector_embedding(
        alg, gen_names, tensor_1b, num_restarts=num_restarts, seed=seed
    )
    inv_synth = synthesize_clifford_casimirs(dynamical_spec, alg, emb, tensor_1b)

    # Assemble canonical symbol_dictionary
    sym_dict: dict[str, ExprAST] = {}
    if emb.W_rational is not None:
        for a, g_name in enumerate(emb.generator_names):
            sym_dict[g_name] = alg.bivector_to_ast(emb.W_rational[a], make_monic=False)

    if inv_synth.casimir_2_ast is not None:
        sym_dict["Cl_Casimir_2"] = inv_synth.casimir_2_ast
    for pf_lbl, pf_ast in inv_synth.pfaffian_4_asts.items():
        sym_dict[pf_lbl] = pf_ast

    kind: Literal["IR_SYMMETRY_ENHANCEMENT", "DUALITY_INTERTWINER"] = (
        "IR_SYMMETRY_ENHANCEMENT" if alg.m > len(gen_names) else "DUALITY_INTERTWINER"
    )
    all_checks = emb.bracket_checks + inv_synth.invariant_checks

    bridge = BridgeMorphism(
        source_hash=src_h,
        target_hash=tgt_h,
        morphism_kind=kind,
        symbol_dictionary=sym_dict,
        commuting_checks=all_checks,
        validity_constraints=alg.metric_validity_constraints(),
    )
    accepted = emb.exact_symbolic_verified and all(c.exact_symbolic_match for c in all_checks)
    return BridgeProposalReport(
        bridge=bridge,
        bridge_hash=hash_bridge_morphism(bridge),
        embedding=emb,
        invariants=inv_synth,
        accepted=accepted,
    )

def scan_candidate_clifford_signatures(
    dynamical_spec: DynamicalInvariantSpec,
    candidate_signatures: Sequence[tuple[int, int, int]],
    *,
    source_hash: str | None = None,
    num_restarts: int = 12,
    seed: int = 42,
    device: torch.device | None = None,
) -> list[BridgeProposalReport]:
    """Screen multiple UV Clifford algebras Cl(p, q) and rank valid BridgeMorphisms first."""
    reports = [
        propose_clifford_bridge_morphism(
            dynamical_spec,
            sig,
            source_hash=source_hash,
            num_restarts=num_restarts,
            seed=seed,
            device=device,
        )
        for sig in candidate_signatures
    ]
    reports.sort(
        key=lambda r: (
            0 if r.accepted else 1,
            (
                r.embedding.homomorphism_loss_float
                if math.isfinite(r.embedding.homomorphism_loss_float)
                else float("inf")
            ),
            r.embedding.coset_complement_dim,
        )
    )
    return reports

# =============================================================================
# 6. Self-Test: 6D Attractor -> Cl(3,0), Cl(3,1), Cl(4,0) + sl(2,R) Obstruction
# =============================================================================

if __name__ == "__main__":
    from intertwiner.jet_sindy_poincare import CandidateInvariant, SymbolDecl, SymmetryGenerator

    # --- Test 1: Exact Spin(3, 1) Equivariance Check on SpinEquivariantBivectorLayer ---
    alg_lorentz = CliffordBivectorAlgebra(3, 1)
    layer = SpinEquivariantBivectorLayer(alg_lorentz, c_in=4, c_out=3)
    torch.manual_seed(0)
    x_in = torch.randn(5, 4, alg_lorentz.m, dtype=torch.float64, device=alg_lorentz.device)
    theta_rand = torch.randn(alg_lorentz.m, dtype=torch.float64, device=alg_lorentz.device) * 0.4
    Ad_R = alg_lorentz.spin_adjoint_matrix(theta_rand)
    with torch.no_grad():
        lhs_eq = layer(x_in @ Ad_R.T)
        rhs_eq = layer(x_in) @ Ad_R.T
        eq_err = float(torch.max(torch.abs(lhs_eq - rhs_eq)).item())
    assert eq_err < 1e-13, f"Spin(3,1) equivariance failed: {eq_err}"
    print(f"[PASS] SpinEquivariantBivectorLayer exact Spin(3,1) equivariance: max err = {eq_err:.2e}")

    # --- Test 2: Unnamed 6D SO(3) Attractor Spec (from jet_sindy_poincare.py) ---
    q1, q2, q3, p1, p2, p3 = sp.symbols("q1 q2 q3 p1 p2 p3")
    # Adjoint angular momentum invariants + strict scalar Casimir J^2
    J1 = q2 * p3 - q3 * p2
    J2 = q3 * p1 - q1 * p3
    J3 = q1 * p2 - q2 * p1
    J_sq = sp.expand(J1**2 + J2**2 + J3**2)

    so3_dyn_spec = DynamicalInvariantSpec(
        source_complex_hash="unnamed_6d_attractor",
        phase_symbols=[SymbolDecl(name=n) for n in ["q1", "q2", "q3", "p1", "p2", "p3"]],
        jet_order=1,
        ambient_dim=6,
        intrinsic_dim_est=2.0,
        invariant_count_gap=4,
        noise_scale_plateau=(0.02, 0.25),
        symmetry_generators=[
            SymmetryGenerator(
                name="L1",
                vector_field_ast={
                    "q1": Rat(0), "q2": Sym("q3"), "q3": Op("mul", Rat(-1), Sym("q2")),
                    "p1": Rat(0), "p2": Sym("p3"), "p3": Op("mul", Rat(-1), Sym("p2")),
                },
                commutator_residual_inf=0.0,
            ),
            SymmetryGenerator(
                name="L2",
                vector_field_ast={
                    "q1": Op("mul", Rat(-1), Sym("q3")), "q2": Rat(0), "q3": Sym("q1"),
                    "p1": Op("mul", Rat(-1), Sym("p3")), "p2": Rat(0), "p3": Sym("p1"),
                },
                commutator_residual_inf=0.0,
            ),
            SymmetryGenerator(
                name="L3",
                vector_field_ast={
                    "q1": Sym("q2"), "q2": Op("mul", Rat(-1), Sym("q1")), "q3": Rat(0),
                    "p1": Sym("p2"), "p2": Op("mul", Rat(-1), Sym("p1")), "p3": Rat(0),
                },
                commutator_residual_inf=0.0,
            ),
        ],
        structure_constants={
            "L1,L2->L3": ExactRational(p=1, q=1),
            "L2,L3->L1": ExactRational(p=1, q=1),
            "L3,L1->L2": ExactRational(p=1, q=1),
        },
        conserved_invariants=[
            CandidateInvariant(expr=sympy_to_ast(J1), complexity_nodes=7, max_drift_dh_dt=0.0, is_hilbert_weyl_basis=True),
            CandidateInvariant(expr=sympy_to_ast(J2), complexity_nodes=7, max_drift_dh_dt=0.0, is_hilbert_weyl_basis=True),
            CandidateInvariant(expr=sympy_to_ast(J3), complexity_nodes=7, max_drift_dh_dt=0.0, is_hilbert_weyl_basis=True),
            CandidateInvariant(expr=sympy_to_ast(J_sq), complexity_nodes=20, max_drift_dh_dt=0.0, is_hilbert_weyl_basis=True),
        ],
    )

    # Scan UV Clifford candidates Cl(3,0), Cl(3,1), Cl(4,0)
    reports = scan_candidate_clifford_signatures(
        so3_dyn_spec, [(3, 0, 0), (3, 1, 0), (4, 0, 0)], num_restarts=10, seed=7
    )
    for rep in reports:
        assert rep.accepted, f"Expected valid bridge for Cl{rep.embedding.signature}: {rep.bridge.commuting_checks}"
        assert rep.invariants.matched_scalar_invariant_index == 3
        b = rep.bridge
        print(
            f"[PASS] Bridge into Cl{rep.embedding.signature} ({b.morphism_kind}): "
            f"coset_dim={rep.embedding.coset_complement_dim}, centralizer_dim={rep.embedding.centralizer_dim}, "
            f"hash={rep.bridge_hash[:12]}..."
        )
        for k in ["L1", "L2", "L3"]:
            print(f"         {k} -> {ast_to_gap(b.symbol_dictionary[k])}")
        print("         Cl_Casimir_2 matched conserved_invariants[3] exactly!")

    # --- Test 3: Real-Form Obstruction (sl(2,R) cannot embed in Cl(3,0), succeeds in Cl(2,1)) ---
    sl2r_spec = DynamicalInvariantSpec(
        source_complex_hash="sl2r_conformal_ir",
        phase_symbols=[SymbolDecl(name="x")],
        jet_order=1,
        ambient_dim=1,
        intrinsic_dim_est=1.0,
        invariant_count_gap=0,
        noise_scale_plateau=(0.01, 0.1),
        structure_constants={
            "H,E->E": ExactRational(p=2, q=1),
            "H,F->F": ExactRational(p=-2, q=1),
            "E,F->H": ExactRational(p=1, q=1),
        },
    )
    rep_compact = propose_clifford_bridge_morphism(sl2r_spec, (3, 0, 0), num_restarts=8, seed=11)
    rep_lorentz = propose_clifford_bridge_morphism(sl2r_spec, (2, 1, 0), num_restarts=12, seed=11)

    assert not rep_compact.accepted, "sl(2,R) must NOT embed into compact Cl(3,0)!"
    assert rep_lorentz.accepted, f"sl(2,R) failed to embed into Cl(2,1): {rep_lorentz.embedding.homomorphism_loss_float}"
    print(
        f"\n[PASS] Real-form obstruction enforced: sl(2,R) -> Cl(3,0) rejected "
        f"(loss={rep_compact.embedding.homomorphism_loss_float:.3f}); "
        f"sl(2,R) -> Cl(2,1) accepted exactly:"
    )
    for k in ["E", "F", "H"]:
        print(f"         {k} -> {ast_to_gap(rep_lorentz.bridge.symbol_dictionary[k])}")

