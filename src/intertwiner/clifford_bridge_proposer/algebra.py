from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

import numpy as np
import torch
import torch.nn as nn

from intertwiner.blackboard_ast import (
    ExactRational,
    ExprAST,
    Op,
    Rat,
    Sym,
    canonicalize_ast,
)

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
        res: torch.Tensor = torch.linalg.matrix_exp(ad_mat)
        return res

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
        out: torch.Tensor = y_lin + gates * comm
        return out
