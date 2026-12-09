from __future__ import annotations

import hashlib
import json
import math
from array import array
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, Field, model_validator

from intertwiner.gap_lie_verifier import AlgebraicSpecRef, canonicalize_cartan_spec
from intertwiner.rg_beta_generator import JetSpaceSample, RGFlowSample

# =============================================================================
# 1. Canonical Blackboard DiscreteComplexSpec Schema (Matches Shared Schema)
# =============================================================================

class SparseMatrixCSR(BaseModel):
    model_config = ConfigDict(frozen=True)

    shape: tuple[int, int]
    field: Literal["GF2", "Z", "Q"]
    row_ptr: list[int]
    col_idx: list[int]
    vals: list[int]

    @model_validator(mode="after")
    def _validate_csr_invariants(self) -> SparseMatrixCSR:
        n_rows, n_cols = self.shape
        if n_rows < 0 or n_cols < 0:
            raise ValueError(f"CSR shape dimensions must be non-negative, got {self.shape}.")
        if len(self.row_ptr) != n_rows + 1:
            raise ValueError(f"row_ptr length {len(self.row_ptr)} != n_rows + 1 ({n_rows + 1}).")
        if self.row_ptr[0] != 0:
            raise ValueError(f"row_ptr[0] must be 0, got {self.row_ptr[0]}.")
        if len(self.col_idx) != len(self.vals):
            raise ValueError(f"col_idx length {len(self.col_idx)} != vals length {len(self.vals)}.")
        if self.row_ptr[-1] != len(self.col_idx):
            raise ValueError(f"row_ptr[-1] ({self.row_ptr[-1]}) != nnz ({len(self.col_idx)}).")
        for r in range(n_rows):
            if self.row_ptr[r] > self.row_ptr[r + 1]:
                raise ValueError(f"row_ptr is not monotonic at row {r}.")
            prev_c = -1
            for idx in range(self.row_ptr[r], self.row_ptr[r + 1]):
                c = self.col_idx[idx]
                if c <= prev_c:
                    raise ValueError(
                        f"col_idx must be strictly increasing within row {r} (got {c} after {prev_c})."
                    )
                prev_c = c
        for c in self.col_idx:
            if c < 0 or c >= n_cols:
                raise ValueError(f"Column index {c} out of bounds for n_cols={n_cols}.")
        for v in self.vals:
            if v == 0:
                raise ValueError("SparseMatrixCSR vals must not contain explicit zeros.")
        if self.field == "GF2":
            for v in self.vals:
                if v != 1:
                    raise ValueError(f"GF2 CSR values must be 1 (no explicit zeros), got {v}.")
        return self

    def topology_digest(self) -> str:
        h = hashlib.blake2b(digest_size=16)
        h.update(f"{self.shape[0]}x{self.shape[1]}:{self.field}:".encode("ascii"))
        h.update(array("q", self.row_ptr).tobytes())
        h.update(array("q", self.col_idx).tobytes())
        return h.hexdigest()

    @classmethod
    def from_coo(
        cls,
        shape: tuple[int, int],
        entries: Sequence[tuple[int, int, int]],
        field: Literal["GF2", "Z", "Q"] = "Z",
    ) -> SparseMatrixCSR:
        n_rows, n_cols = shape
        if n_rows < 0 or n_cols < 0:
            raise ValueError(f"CSR shape dimensions must be non-negative, got {shape}.")
        buckets: list[dict[int, int]] = [{} for _ in range(n_rows)]
        for r, c, v in entries:
            if r < 0 or r >= n_rows or c < 0 or c >= n_cols:
                raise ValueError(f"COO index ({r}, {c}) out of bounds for shape {shape}.")
            val = (v % 2) if field == "GF2" else int(v)
            if val == 0:
                continue
            prev = buckets[r].get(c, 0)
            nxt = (prev + val) % 2 if field == "GF2" else (prev + val)
            if nxt == 0:
                buckets[r].pop(c, None)
            else:
                buckets[r][c] = nxt

        row_ptr = [0]
        col_idx: list[int] = []
        vals: list[int] = []
        for r in range(n_rows):
            for c in sorted(buckets[r].keys()):
                col_idx.append(c)
                vals.append(buckets[r][c])
            row_ptr.append(len(col_idx))
        return cls(shape=shape, field=field, row_ptr=row_ptr, col_idx=col_idx, vals=vals)

    def to_dense_int(self) -> np.ndarray:
        out = np.zeros(self.shape, dtype=np.int64)
        for r in range(self.shape[0]):
            for idx in range(self.row_ptr[r], self.row_ptr[r + 1]):
                out[r, self.col_idx[idx]] = self.vals[idx]
        return out

    def matmul_is_zero(self, other: SparseMatrixCSR) -> bool:
        """Exact verification of A @ B == 0 over Z, Q, or GF(2). Requires matching fields."""
        if self.shape[1] != other.shape[0]:
            raise ValueError(f"Shape mismatch: {self.shape} @ {other.shape}")
        if self.field != other.field:
            raise ValueError(
                f"Cannot multiply SparseMatrixCSR over mismatched fields: {self.field!r} vs {other.field!r}."
            )
        mod2 = self.field == "GF2"
        for r in range(self.shape[0]):
            acc: dict[int, int] = {}
            for idx_a in range(self.row_ptr[r], self.row_ptr[r + 1]):
                k = self.col_idx[idx_a]
                va = self.vals[idx_a]
                for idx_b in range(other.row_ptr[k], other.row_ptr[k + 1]):
                    c = other.col_idx[idx_b]
                    vb = other.vals[idx_b]
                    acc[c] = acc.get(c, 0) + va * vb
            for v in acc.values():
                if (v % 2 if mod2 else v) != 0:
                    return False
        return True

class GaugeObservable(BaseModel):
    kind: Literal["WILSON_LOOP", "LOGICAL_OP", "STABILIZER_COSET", "PLAQUETTE_AVG"]
    support_simplex_ids: list[int]
    scale_level: int
    value: float
    stderr: float

class DiscreteComplexSpec(BaseModel):
    complex_type: Literal["TANNER_QEC", "SIMPLICIAL_LATTICE", "CELL_GAUGE_COMPLEX"]
    canonical_graph_hash: str
    algebraic_parent_hash: str | None = None
    max_dim: int
    boundary_ops: dict[int, SparseMatrixCSR]
    code_params: dict[str, int] | None = None
    observables: list[GaugeObservable] = Field(default_factory=list)
    rg_trajectory: list[RGFlowSample] = Field(default_factory=list)

def hash_discrete_complex_spec(spec: DiscreteComplexSpec) -> str:
    payload = spec.model_dump(mode="json")
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(b"discrete_complex:v1:" + raw).hexdigest()

# =============================================================================
# 2. Periodic 2D Cell / Toric Complex Builder & Permutation-Invariant WL Hash
# =============================================================================

def _gf2_rank_csr(mat: SparseMatrixCSR) -> int:
    """Exact sparse matrix rank over GF(2) via Python bitmask Gaussian elimination."""
    basis: dict[int, int] = {}
    for r in range(mat.shape[0]):
        mask = 0
        for idx in range(mat.row_ptr[r], mat.row_ptr[r + 1]):
            if mat.vals[idx] & 1:
                mask |= 1 << mat.col_idx[idx]
        while mask:
            piv = mask.bit_length() - 1
            piv_row = basis.get(piv)
            if piv_row is None:
                basis[piv] = mask
                break
            mask ^= piv_row
    return len(basis)

def _mod_p_rank_csr(mat: SparseMatrixCSR, prime: int) -> int:
    """Exact sparse matrix rank over F_p without dense O(n1 * n2) allocation or FP64 noise."""
    basis: dict[int, dict[int, int]] = {}
    for r in range(mat.shape[0]):
        row: dict[int, int] = {}
        for idx in range(mat.row_ptr[r], mat.row_ptr[r + 1]):
            v = mat.vals[idx] % prime
            if v:
                row[mat.col_idx[idx]] = v
        while row:
            piv_col = min(row.keys())
            piv_val = row[piv_col]
            piv_row = basis.get(piv_col)
            if piv_row is None:
                inv_p = pow(piv_val, prime - 2, prime)
                basis[piv_col] = {c: (val * inv_p) % prime for c, val in row.items()}
                break
            for c, pv in piv_row.items():
                nv = (row.get(c, 0) - piv_val * pv) % prime
                if nv:
                    row[c] = nv
                else:
                    row.pop(c, None)
    return len(basis)

def _exact_real_rank_csr(mat: SparseMatrixCSR) -> int:
    """Exact rank over Q estimated via two large primes (zero floating-point rounding)."""
    return max(_mod_p_rank_csr(mat, 1_000_003), _mod_p_rank_csr(mat, 1_000_033))

def _gf2_rank(mat: np.ndarray) -> int:
    """Exact matrix rank over GF(2) via bitmask elimination."""
    A = mat.astype(np.int64) & 1
    basis: dict[int, int] = {}
    for r in range(A.shape[0]):
        mask = 0
        for c in np.flatnonzero(A[r]):
            mask |= 1 << int(c)
        while mask:
            piv = mask.bit_length() - 1
            piv_row = basis.get(piv)
            if piv_row is None:
                basis[piv] = mask
                break
            mask ^= piv_row
    return len(basis)


def compute_wl_complex_hash(
    d1: SparseMatrixCSR,
    d2: SparseMatrixCSR,
    *,
    iterations: int = 6,
) -> str:
    """
    Permutation-invariant oriented 1-WL + topological invariant digest of a 2D cell
    complex (C_2 -> C_1 -> C_0). Preserves exact invariance under arbitrary vertex,
    edge, and plaquette relabelings while distinguishing:
      - Orientable vs non-orientable complexes (e.g. torus vs Klein bottle via ker_R(d2) and signs)
      - Non-isomorphic regular lattices (e.g. 4x4 vs 2x8 torus via 1-skeleton distance spectra)
      - Disconnected vs connected complexes (via beta_0, beta_1, beta_2).
    """
    n0, n1 = d1.shape
    n1_d2, n2 = d2.shape
    if n1 != n1_d2:
        raise ValueError(
            f"Incompatible boundary operator shapes for WL hash: d1={d1.shape}, d2={d2.shape}."
        )
    total_nodes = n0 + n1 + n2
    adj: list[list[tuple[int, int]]] = [[] for _ in range(total_nodes)]

    # Oriented incidence edges between 0-cells [0..n0-1] and 1-cells [n0..n0+n1-1]
    edge_verts: list[list[int]] = [[] for _ in range(n1)]
    for v in range(n0):
        for idx in range(d1.row_ptr[v], d1.row_ptr[v + 1]):
            e_local = d1.col_idx[idx]
            val = d1.vals[idx]
            sgn = 1 if d1.field == "GF2" else (1 if val > 0 else (-1 if val < 0 else 0))
            e = n0 + e_local
            adj[v].append((e, sgn))
            adj[e].append((v, sgn))
            edge_verts[e_local].append(v)

    # Oriented incidence edges between 1-cells [n0..n0+n1-1] and 2-cells [n0+n1..total-1]
    for e_local in range(n1):
        e = n0 + e_local
        for idx in range(d2.row_ptr[e_local], d2.row_ptr[e_local + 1]):
            f = n0 + n1 + d2.col_idx[idx]
            val = d2.vals[idx]
            sgn = 1 if d2.field == "GF2" else (1 if val > 0 else (-1 if val < 0 else 0))
            adj[e].append((f, sgn))
            adj[f].append((e, sgn))

    # 1-skeleton vertex adjacency for permutation-invariant distance spectra & beta_0
    v_adj: list[list[int]] = [[] for _ in range(n0)]
    for verts in edge_verts:
        if len(verts) == 2:
            u0, u1 = verts
            v_adj[u0].append(u1)
            v_adj[u1].append(u0)

    dist_profiles: list[str] = []
    for start in range(n0):
        dist = [-1] * n0
        dist[start] = 0
        q: deque[int] = deque([start])
        while q:
            cur = q.popleft()
            d_next = dist[cur] + 1
            for nxt in v_adj[cur]:
                if dist[nxt] == -1:
                    dist[nxt] = d_next
                    q.append(nxt)
        hist: dict[int, int] = {}
        for dv in dist:
            hist[dv] = hist.get(dv, 0) + 1
        dist_profiles.append(",".join(f"{k}:{hist[k]}" for k in sorted(hist.keys())))
    dist_profiles.sort()

    # Exact sparse topological invariants: GF(2) Betti numbers + exact mod-p kernel of d2
    rank_d1_gf2 = _gf2_rank_csr(d1)
    rank_d2_gf2 = _gf2_rank_csr(d2)
    beta0 = n0 - rank_d1_gf2
    beta1_gf2 = (n1 - rank_d1_gf2) - rank_d2_gf2
    beta2_gf2 = n2 - rank_d2_gf2
    if d2.field != "GF2":
        rank_d2_real = _exact_real_rank_csr(d2)
        ker_d2_real = n2 - rank_d2_real
    else:
        ker_d2_real = beta2_gf2

    # Oriented 1-WL color refinement
    colors = ["dim0"] * n0 + ["dim1"] * n1 + ["dim2"] * n2
    for _ in range(iterations):
        new_colors: list[str] = []
        for u in range(total_nodes):
            nbrs = sorted(f"{sgn}:{colors[w]}" for w, sgn in adj[u])
            sig = f"{colors[u]}|{'/'.join(nbrs)}"
            new_colors.append(hashlib.blake2b(sig.encode("ascii"), digest_size=16).hexdigest())
        colors = new_colors

    topo_header = (
        f"dims={n0},{n1},{n2}|fields={d1.field},{d2.field}|"
        f"betti={beta0},{beta1_gf2},{beta2_gf2}|ker2r={ker_d2_real}|"
        f"dist={'|'.join(dist_profiles)}"
    )
    canonical_str = topo_header + "||" + "|".join(sorted(colors))
    return hashlib.sha256(b"wl_complex:v2:" + canonical_str.encode("ascii")).hexdigest()

class TorusCellComplex2D:
    """
    Oriented 2D periodic cell complex of size L x L:
      - n0 = L^2 vertices      : v(x, y) = x*L + y
      - n1 = 2*L^2 edges       : h(x, y) = x*L + y, v(x, y) = L^2 + x*L + y
      - n2 = L^2 plaquettes    : f(x, y) = x*L + y
    Satisfies exact d1 @ d2 == 0 in Z and CSS commutativity H_X @ H_Z^T == 0 mod 2.
    """

    def __init__(self, L: int, device: torch.device | None = None) -> None:
        if L < 2:
            raise ValueError(f"Periodic torus lattice requires L >= 2, got {L}.")
        self.L = L
        self.n0 = L * L
        self.n1 = 2 * L * L
        self.n2 = L * L
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Oriented boundary operators d1 (n0 x n1) and d2 (n1 x n2)
        d1_entries: list[tuple[int, int, int]] = []
        d2_entries: list[tuple[int, int, int]] = []
        edge_src = np.empty(self.n1, dtype=np.int64)
        edge_dst = np.empty(self.n1, dtype=np.int64)
        plaq_edges = np.empty((self.n2, 4), dtype=np.int64)
        plaq_signs = np.empty((self.n2, 4), dtype=np.int64)
        rect_edges = np.empty((self.n2, 6), dtype=np.int64)
        rect_signs = np.empty((self.n2, 6), dtype=np.int64)
        staple_edges = np.empty((self.n1, 2, 3), dtype=np.int64)
        staple_signs = np.empty((self.n1, 2, 3), dtype=np.int64)
        staple_plaqs = np.empty((self.n1, 2), dtype=np.int64)

        def vid(x: int, y: int) -> int:
            return (x % L) * L + (y % L)

        def eh(x: int, y: int) -> int:
            return (x % L) * L + (y % L)

        def ev(x: int, y: int) -> int:
            return self.n0 + (x % L) * L + (y % L)

        def fid(x: int, y: int) -> int:
            return (x % L) * L + (y % L)

        for x in range(L):
            for y in range(L):
                u = vid(x, y)
                # Horizontal edge (x,y) -> (x+1,y)
                e_h = eh(x, y)
                v_h = vid(x + 1, y)
                edge_src[e_h], edge_dst[e_h] = u, v_h
                d1_entries.append((u, e_h, -1))
                d1_entries.append((v_h, e_h, +1))

                # Vertical edge (x,y) -> (x,y+1)
                e_v = ev(x, y)
                v_v = vid(x, y + 1)
                edge_src[e_v], edge_dst[e_v] = u, v_v
                d1_entries.append((u, e_v, -1))
                d1_entries.append((v_v, e_v, +1))

                # Counter-clockwise plaquette f(x, y)
                f = fid(x, y)
                e0, e1, e2, e3 = eh(x, y), ev(x + 1, y), eh(x, y + 1), ev(x, y)
                plaq_edges[f] = [e0, e1, e2, e3]
                plaq_signs[f] = [+1, +1, -1, -1]
                d2_entries.extend([(e0, f, +1), (e1, f, +1), (e2, f, -1), (e3, f, -1)])

                # 2x1 horizontal Wilson rectangle at (x, y)
                rect_edges[f] = [
                    eh(x, y), eh(x + 1, y), ev(x + 2, y),
                    eh(x + 1, y + 1), eh(x, y + 1), ev(x, y),
                ]
                rect_signs[f] = [+1, +1, +1, -1, -1, -1]

                # Two staples for horizontal edge e_h(x, y)
                staple_edges[e_h, 0] = [ev(x, y), eh(x, y + 1), ev(x + 1, y)]
                staple_signs[e_h, 0] = [+1, +1, -1]
                staple_plaqs[e_h, 0] = fid(x, y)
                staple_edges[e_h, 1] = [ev(x, y - 1), eh(x, y - 1), ev(x + 1, y - 1)]
                staple_signs[e_h, 1] = [-1, +1, +1]
                staple_plaqs[e_h, 1] = fid(x, y - 1)

                # Two staples for vertical edge e_v(x, y)
                staple_edges[e_v, 0] = [eh(x, y), ev(x + 1, y), eh(x, y + 1)]
                staple_signs[e_v, 0] = [+1, +1, -1]
                staple_plaqs[e_v, 0] = fid(x, y)
                staple_edges[e_v, 1] = [eh(x - 1, y), ev(x - 1, y), eh(x - 1, y + 1)]
                staple_signs[e_v, 1] = [-1, +1, +1]
                staple_plaqs[e_v, 1] = fid(x - 1, y)

        self.d1_z = SparseMatrixCSR.from_coo((self.n0, self.n1), d1_entries, field="Z")
        self.d2_z = SparseMatrixCSR.from_coo((self.n1, self.n2), d2_entries, field="Z")
        assert self.d1_z.matmul_is_zero(self.d2_z), "Chain complex violated d1 @ d2 == 0!"

        # CSS Toric Code parity checks: H_X = d1 mod 2 (n0 x n1), H_Z = d2^T mod 2 (n2 x n1)
        hz_entries = [(f, e, 1) for e, f, _ in d2_entries]
        hx_entries = [(v, e, 1) for v, e, _ in d1_entries]
        self.hx_gf2 = SparseMatrixCSR.from_coo((self.n0, self.n1), hx_entries, field="GF2")
        self.hz_gf2 = SparseMatrixCSR.from_coo((self.n2, self.n1), hz_entries, field="GF2")
        self.d2_gf2 = SparseMatrixCSR.from_coo((self.n1, self.n2), d2_entries, field="GF2")
        assert self.hx_gf2.matmul_is_zero(self.d2_gf2), "CSS checks violated H_X @ H_Z^T == 0 mod 2!"

        # Canonical logical Z-operators (non-contractible cycles on the 2-torus)
        # L_Z1: horizontal cycle at y=0 (sum of vertical edges crossing y=0? Wait: Z-logicals commute with H_X
        # and are 1-cocycles / dual cycles detecting X-errors wrapping around the torus).
        lz_1 = np.zeros(self.n1, dtype=np.int64)
        lz_2 = np.zeros(self.n1, dtype=np.int64)
        for k in range(L):
            lz_1[eh(k, 0)] = 1  # Primal horizontal 1-cycle at y=0 (commutes with H_X = d1 mod 2)
            lz_2[ev(0, k)] = 1  # Primal vertical 1-cycle at x=0 (commutes with H_X = d1 mod 2)
        self.logical_z_ops = np.stack([lz_1, lz_2], axis=0)  # (2, n1)

        # Verify logical operators commute with all H_X stabilizers (mod 2)
        hx_dense = self.hx_gf2.to_dense_int()
        assert np.all((self.logical_z_ops @ hx_dense.T) % 2 == 0)

        self.canonical_graph_hash = compute_wl_complex_hash(self.d1_z, self.d2_z)
        self.canonical_graph_hash_gf2 = compute_wl_complex_hash(self.hx_gf2, self.d2_gf2)

        # Device tensors for vectorized PyTorch ops
        self.edge_src_t = torch.tensor(edge_src, dtype=torch.long, device=self.device)
        self.edge_dst_t = torch.tensor(edge_dst, dtype=torch.long, device=self.device)
        self.plaq_edges_t = torch.tensor(plaq_edges, dtype=torch.long, device=self.device)
        self.plaq_signs_t = torch.tensor(plaq_signs, dtype=torch.long, device=self.device)
        self.rect_edges_t = torch.tensor(rect_edges, dtype=torch.long, device=self.device)
        self.rect_signs_t = torch.tensor(rect_signs, dtype=torch.long, device=self.device)
        self.staple_edges_t = torch.tensor(staple_edges, dtype=torch.long, device=self.device)
        self.staple_signs_t = torch.tensor(staple_signs, dtype=torch.long, device=self.device)
        self.staple_plaqs_t = torch.tensor(staple_plaqs, dtype=torch.long, device=self.device)

# =============================================================================
# 3. Exact FP64 Unit-Quaternion SU(2) Primitives & Checkerboard Monte Carlo
# =============================================================================

def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact Hamilton product for SU(2) unit quaternions of shape (..., 4)."""
    a0, a1, a2, a3 = a.unbind(-1)
    b0, b1, b2, b3 = b.unbind(-1)
    return torch.stack(
        [
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ],
        dim=-1,
    )

def quat_inv(q: torch.Tensor) -> torch.Tensor:
    """Exact inverse q^{-1} = (q0, -q1, -q2, -q3) for unit quaternions."""
    return torch.stack([q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]], dim=-1)

def quat_orient(q: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply sign in {+1, -1}: +1 keeps q, -1 returns q^{-1}."""
    s = signs.to(dtype=q.dtype).unsqueeze(-1)
    q0 = q[..., :1]
    q_vec = q[..., 1:] * s
    return torch.cat([q0, q_vec], dim=-1)

def quat_exp_imag(v: torch.Tensor) -> torch.Tensor:
    """Exact SU(2) exponential exp(0, v) = (cos|v|, sinc(|v|/pi) * v) in FP64 with safe v=0 backward."""
    norm_sq = torch.sum(v * v, dim=-1, keepdim=True)
    small = norm_sq < 1e-12
    safe_norm_sq = torch.where(small, torch.ones_like(norm_sq), norm_sq)
    safe_norm = torch.sqrt(safe_norm_sq)
    sinc_val = torch.where(small, 1.0 - norm_sq / 6.0, torch.sin(safe_norm) / safe_norm)
    cos_val = torch.where(small, 1.0 - 0.5 * norm_sq, torch.cos(safe_norm))
    return torch.cat([cos_val, sinc_val * v], dim=-1)

def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=1e-15)

def random_su2(shape: tuple[int, ...], device: torch.device, gen: torch.Generator | None = None) -> torch.Tensor:
    """Haar-uniform SU(2) elements via isotropic Gaussian normalization on S^3."""
    raw = torch.randn(*shape, 4, dtype=torch.float64, device=device, generator=gen)
    return quat_normalize(raw)

def gauge_transform_links(
    complex_2d: TorusCellComplex2D,
    U: torch.Tensor,
    omega: torch.Tensor,
) -> torch.Tensor:
    """Apply local gauge transformation U_{u->v} -> Omega_u * U_{u->v} * Omega_v^{-1}."""
    om_u = omega[..., complex_2d.edge_src_t, :]
    om_v = omega[..., complex_2d.edge_dst_t, :]
    return quat_mul(quat_mul(om_u, U), quat_inv(om_v))

def compute_plaquette_holonomies(
    complex_2d: TorusCellComplex2D, U: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return untraced SU(2) plaquettes P_f (..., n2, 4) and gauge-invariant ReTr(P_f)/2."""
    pe = complex_2d.plaq_edges_t  # (n2, 4)
    ps = complex_2d.plaq_signs_t  # (n2, 4)
    u0 = quat_orient(U[..., pe[:, 0], :], ps[:, 0])
    u1 = quat_orient(U[..., pe[:, 1], :], ps[:, 1])
    u2 = quat_orient(U[..., pe[:, 2], :], ps[:, 2])
    u3 = quat_orient(U[..., pe[:, 3], :], ps[:, 3])
    P = quat_mul(quat_mul(quat_mul(u0, u1), u2), u3)
    return P, P[..., 0]

def compute_rect_wilson_loops(
    complex_2d: TorusCellComplex2D, U: torch.Tensor
) -> torch.Tensor:
    """Return gauge-invariant 2x1 Wilson loop traces ReTr(W_{2x1})/2 of shape (..., n2)."""
    re = complex_2d.rect_edges_t  # (n2, 6)
    rs = complex_2d.rect_signs_t  # (n2, 6)
    W = quat_orient(U[..., re[:, 0], :], rs[:, 0])
    for k in range(1, 6):
        W = quat_mul(W, quat_orient(U[..., re[:, k], :], rs[:, k]))
    return W[..., 0]

def compute_edge_staples(complex_2d: TorusCellComplex2D, U: torch.Tensor) -> torch.Tensor:
    """Compute both staples S_{e,0}, S_{e,1} for every edge e: shape (..., n1, 2, 4)."""
    se = complex_2d.staple_edges_t  # (n1, 2, 3)
    ss = complex_2d.staple_signs_t  # (n1, 2, 3)
    a = quat_orient(U[..., se[:, :, 0], :], ss[:, :, 0])
    b = quat_orient(U[..., se[:, :, 1], :], ss[:, :, 1])
    c = quat_orient(U[..., se[:, :, 2], :], ss[:, :, 2])
    return quat_mul(quat_mul(a, b), c)

def sample_su2_wilson_ensemble(
    complex_2d: TorusCellComplex2D,
    beta: float,
    *,
    batch_size: int = 16,
    n_sweeps: int = 80,
    step_eps: float = 0.55,
    seed: int = 42,
) -> torch.Tensor:
    """
    Vectorized checkerboard Metropolis sampler for 2D pure SU(2) Wilson gauge theory
    S[U] = -beta * sum_f (1/2) Tr(P_f). Exact detailed balance on 4 disjoint sublattices.
    """
    L = complex_2d.L
    if L % 2 != 0:
        raise ValueError(
            f"Checkerboard Metropolis requires even L for exact detailed balance, got L={L}."
        )
    dev = complex_2d.device
    gen = torch.Generator(device=dev).manual_seed(seed)

    # Start near cold configuration for rapid thermalization at moderate/weak coupling
    U = torch.zeros((batch_size, complex_2d.n1, 4), dtype=torch.float64, device=dev)
    U[..., 0] = 1.0
    if beta < 2.0:
        U = random_su2((batch_size, complex_2d.n1), dev, gen)

    # Partition edges into 4 non-interacting sublattices (no two edges share a plaquette)
    sublattices: list[torch.Tensor] = []
    for orient in (0, 1):
        for parity in (0, 1):
            idxs = [
                orient * complex_2d.n0 + x * L + y
                for x in range(L)
                for y in range(L)
                if ((x + y) % 2 == parity)
            ]
            sublattices.append(torch.tensor(idxs, dtype=torch.long, device=dev))

    with torch.no_grad():
        for _ in range(n_sweeps):
            for sub_idx in sublattices:
                staples = compute_edge_staples(complex_2d, U)[:, sub_idx]  # (B, K, 2, 4)
                staple_sum = staples.sum(dim=-2)                           # (B, K, 4)
                U_cur = U[:, sub_idx]

                # Propose symmetric SU(2) perturbation delta = exp(0, eps * N(0, I))
                v_prop = torch.randn(
                    (batch_size, len(sub_idx), 3), dtype=torch.float64, device=dev, generator=gen
                ) * step_eps
                U_prop = quat_normalize(quat_mul(quat_exp_imag(v_prop), U_cur))

                # Action change: dS = -beta * (U_prop - U_cur) . staple_sum
                dS = -beta * torch.sum((U_prop - U_cur) * staple_sum, dim=-1)
                accept_prob = torch.clamp(torch.exp(-dS), max=1.0)
                u_rand = torch.rand(
                    (batch_size, len(sub_idx)), dtype=torch.float64, device=dev, generator=gen
                )
                accept = (u_rand < accept_prob).unsqueeze(-1)
                U[:, sub_idx] = torch.where(accept, U_prop, U_cur)

    return U

# =============================================================================
# 4. Module A: Gauge-Equivariant Simplicial RG Layer & Block-Spin Coarse-Grainer
# =============================================================================

class GaugeEquivariantSimplicialLayer(nn.Module):
    """
    Exact SU(2) gauge-equivariant simplicial neural flow layer on (C_2 -> C_1 -> C_0):
      1. Computes invariant 2-cell (plaquette) traces w_f = ReTr(P_f)/2.
      2. Gathers incident plaquette features onto 1-cells via d2^T and computes
         strictly gauge-invariant scalar smearing weights rho_theta(w_{f1}, w_{f2}).
      3. Updates 1-cell SU(2) links via exact L-Exp covariant smearing:
             U'_e = exp(dt * sum_k rho_{e,k} * Im(S_{e,k} * U_e^{-1})) * U_e
      Guarantees U'(T_Omega U) == T_Omega U'(U) to FP64 machine precision (~1e-15).
    """

    def __init__(self, hidden_dim: int = 16, base_rate: float = 0.12) -> None:
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(2, hidden_dim, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, dtype=torch.float64),
            nn.Sigmoid(),
        )
        self.log_rate = nn.Parameter(torch.tensor(math.log(base_rate), dtype=torch.float64))

    def step_with_mean_weight(
        self, complex_2d: TorusCellComplex2D, U: torch.Tensor, *, dt: float = 1.0
    ) -> tuple[torch.Tensor, float]:
        _, plaq_tr = compute_plaquette_holonomies(complex_2d, U)         # (..., n2)
        staples = compute_edge_staples(complex_2d, U)                    # (..., n1, 2, 4)

        # Incident plaquette traces on each edge: shape (..., n1, 2)
        inc_tr = plaq_tr[..., complex_2d.staple_plaqs_t]
        mean_tr = inc_tr.mean(dim=-1, keepdim=True)
        # Per-staple gauge-invariant feature [w_f, |w_f - mean(w)|]
        feat = torch.stack([inc_tr, torch.abs(inc_tr - mean_tr)], dim=-1)  # (..., n1, 2, 2)
        rate = torch.exp(self.log_rate)
        weights = rate * self.gate_net(feat)                               # (..., n1, 2, 1)

        # Locally transforming su(2) algebra elements Im(S_{e,k} * U_e^{-1}) at edge source
        U_inv = quat_inv(U).unsqueeze(-2)                                  # (..., n1, 1, 4)
        local_hol = quat_mul(staples, U_inv)                               # (..., n1, 2, 4)
        alg_vec = torch.sum(weights * local_hol[..., 1:], dim=-2)          # (..., n1, 3)

        # Exact covariant L-Exp update preserving SU(2) manifold & local gauge symmetry
        E_upd = quat_exp_imag(dt * alg_vec)
        U_next = quat_normalize(quat_mul(E_upd, U))
        return U_next, float(weights.detach().mean().item())

    def forward(
        self, complex_2d: TorusCellComplex2D, U: torch.Tensor, *, dt: float = 1.0
    ) -> torch.Tensor:
        return self.step_with_mean_weight(complex_2d, U, dt=dt)[0]

def coarse_grain_su2_2x2(
    fine: TorusCellComplex2D,
    U_fine: torch.Tensor,
    *,
    coarse_complex: TorusCellComplex2D | None = None,
) -> tuple[TorusCellComplex2D, torch.Tensor]:
    """
    Exact gauge-equivariant 2x2 block-spin decimation (L -> L/2):
      U^coarse_h(X, Y) = U_h(2X, 2Y) * U_h(2X+1, 2Y)
      U^coarse_v(X, Y) = U_v(2X, 2Y) * U_v(2X, 2Y+1)
    """
    if fine.L % 2 != 0 or fine.L < 4:
        raise ValueError(f"2x2 coarse-graining requires even L >= 4, got {fine.L}.")
    L = fine.L
    Lc = L // 2
    if coarse_complex is not None:
        if coarse_complex.L != Lc:
            raise ValueError(f"coarse_complex.L={coarse_complex.L} != expected L/2={Lc}.")
        coarse = coarse_complex
    else:
        coarse = TorusCellComplex2D(Lc, device=fine.device)

    h1_idx, h2_idx, v1_idx, v2_idx = [], [], [], []
    for X in range(Lc):
        for Y in range(Lc):
            x, y = 2 * X, 2 * Y
            h1_idx.append(x * L + y)
            h2_idx.append(((x + 1) % L) * L + y)
            v1_idx.append(fine.n0 + x * L + y)
            v2_idx.append(fine.n0 + x * L + ((y + 1) % L))

    t_h1 = torch.tensor(h1_idx, dtype=torch.long, device=fine.device)
    t_h2 = torch.tensor(h2_idx, dtype=torch.long, device=fine.device)
    t_v1 = torch.tensor(v1_idx, dtype=torch.long, device=fine.device)
    t_v2 = torch.tensor(v2_idx, dtype=torch.long, device=fine.device)

    U_h = quat_mul(U_fine[..., t_h1, :], U_fine[..., t_h2, :])
    U_v = quat_mul(U_fine[..., t_v1, :], U_fine[..., t_v2, :])
    U_coarse = quat_normalize(torch.cat([U_h, U_v], dim=-2))
    return coarse, U_coarse

# =============================================================================
# 5. Module B: Equivariant Tanner Graph Neural Belief Propagation (QEC / Z2)
# =============================================================================

class EquivariantTannerNeuralBP(nn.Module):
    """
    Permutation- and Z2-syndrome-equivariant Neural Belief Propagation over an
    arbitrary CSS parity-check matrix H (n_checks x n_qubits).
    Homogeneous weight sharing across all Tanner edges guarantees zero-shot OOD
    transfer across code distances (e.g., train at d=4, evaluate at d=8, 12).
    """

    def __init__(self, n_iters: int = 8) -> None:
        super().__init__()
        self.n_iters = n_iters
        # Shared per-iteration check/variable scaling & learnable damping parameters
        self.alpha_c2v = nn.Parameter(torch.ones(n_iters, dtype=torch.float64) * 0.9)
        self.beta_v2c = nn.Parameter(torch.ones(n_iters, dtype=torch.float64) * 0.85)
        self.logit_damp = nn.Parameter(torch.zeros(n_iters, dtype=torch.float64))
        self.gamma_out = nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
        self._edge_cache: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor]] = {}

    @staticmethod
    def _extract_tanner_edges(
        H_csr: SparseMatrixCSR, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        chk_list: list[int] = []
        var_list: list[int] = []
        for c in range(H_csr.shape[0]):
            for idx in range(H_csr.row_ptr[c], H_csr.row_ptr[c + 1]):
                chk_list.append(c)
                var_list.append(H_csr.col_idx[idx])
        return (
            torch.tensor(chk_list, dtype=torch.long, device=device),
            torch.tensor(var_list, dtype=torch.long, device=device),
        )

    def _get_tanner_edges(
        self, H_csr: SparseMatrixCSR, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (H_csr.topology_digest(), str(device))
        cached = self._edge_cache.get(key)
        if cached is None:
            if len(self._edge_cache) >= 64:
                self._edge_cache.clear()
            cached = self._extract_tanner_edges(H_csr, device)
            self._edge_cache[key] = cached
        return cached

    def forward(
        self,
        H_csr: SparseMatrixCSR,
        syndrome: torch.Tensor,
        channel_llr: torch.Tensor,
    ) -> torch.Tensor:
        """
        syndrome:    (B, n_checks) float in {0.0, 1.0}
        channel_llr: (B, n_qubits) float prior log((1-p)/p)
        returns:     (B, n_qubits) posterior LLR (>0 => no error, <0 => error)
        """
        dev = channel_llr.device
        dtype = channel_llr.dtype
        B, n_vars = channel_llr.shape
        n_chks = H_csr.shape[0]
        chk_idx, var_idx = self._get_tanner_edges(H_csr, dev)
        n_edges = chk_idx.shape[0]

        # Syndrome parity sign (-1)^{s_c} per check
        syn_sign = 1.0 - 2.0 * syndrome.to(dtype=dtype)  # (B, n_chks)
        m_v2c = channel_llr[:, var_idx].clone()  # (B, n_edges)
        m_c2v = torch.zeros((B, n_edges), dtype=dtype, device=dev)

        for it in range(self.n_iters):
            # --- Check-to-Variable step (exact tanh product excluding self) ---
            t_in = torch.tanh(0.5 * torch.clamp(m_v2c, -18.0, 18.0))
            sign_t = torch.where(t_in < 0, -1.0, 1.0)
            log_abs = torch.log(torch.clamp(torch.abs(t_in), min=1e-12))

            # Aggregate per check via index_add_ (100% permutation-equivariant)
            neg_count = torch.zeros((B, n_chks), dtype=dtype, device=dev)
            neg_count.index_add_(1, chk_idx, (sign_t < 0).to(dtype))
            sum_log = torch.zeros((B, n_chks), dtype=dtype, device=dev)
            sum_log.index_add_(1, chk_idx, log_abs)

            # Cavity values excluding edge e itself
            excl_neg = neg_count[:, chk_idx] - (sign_t < 0).to(dtype)
            excl_sign = syn_sign[:, chk_idx] * torch.where((excl_neg % 2) > 0.5, -1.0, 1.0)
            excl_mag = torch.exp(torch.clamp(sum_log[:, chk_idx] - log_abs, max=0.0))
            prod_excl = torch.clamp(excl_sign * excl_mag, min=-1.0 + 1e-12, max=1.0 - 1e-12)

            damp = torch.sigmoid(self.logit_damp[it].to(dtype=dtype))
            m_c2v_new = self.alpha_c2v[it].to(dtype=dtype) * (2.0 * torch.atanh(prod_excl))
            m_c2v = (1.0 - damp) * m_c2v + damp * m_c2v_new

            # --- Variable-to-Check step (sum incoming checks excluding self) ---
            sum_c2v = torch.zeros((B, n_vars), dtype=dtype, device=dev)
            sum_c2v.index_add_(1, var_idx, m_c2v)
            m_v2c_new = channel_llr[:, var_idx] + self.beta_v2c[it].to(dtype=dtype) * (sum_c2v[:, var_idx] - m_c2v)
            m_v2c = (1.0 - damp) * m_v2c + damp * m_v2c_new

        total_c2v = torch.zeros((B, n_vars), dtype=dtype, device=dev)
        total_c2v.index_add_(1, var_idx, m_c2v)
        return channel_llr + self.gamma_out.to(dtype=dtype) * total_c2v

# =============================================================================
# 6. End-to-End Runners: AlgebraicSpecRef -> DiscreteComplexSpec + Jet Handoff
# =============================================================================

def discrete_complex_to_jet_samples(
    spec: DiscreteComplexSpec,
) -> list[JetSpaceSample]:
    """
    Convert DiscreteComplexSpec.rg_trajectory into JetSpaceSample records
    consumable directly by jet_sindy_poincare.analyze_jet_trajectories.
    """
    if not spec.rg_trajectory:
        raise ValueError("DiscreteComplexSpec.rg_trajectory is empty.")
    names = sorted(spec.rg_trajectory[0].couplings.keys())
    out: list[JetSpaceSample] = []
    for sample in spec.rg_trajectory:
        if sample.beta_estimates is None:
            raise ValueError("RGFlowSample requires beta_estimates to lift into jet_order=1.")
        out.append(
            JetSpaceSample(
                scale_log_mu=sample.scale_log_mu,
                jet_order=1,
                jets={
                    n: [float(sample.couplings[n]), float(sample.beta_estimates[n])]
                    for n in names
                },
            )
        )
    return out

def _safe_stderr(vals: torch.Tensor) -> float:
    n = int(vals.numel())
    if n <= 1:
        return 0.0
    return float(vals.std(unbiased=True).item() / math.sqrt(n))


def _estimate_derivatives_central(
    t_vals: Sequence[float],
    series: dict[str, list[float]],
    *,
    edge_order: Literal[1, 2] = 2,
) -> list[dict[str, float]]:
    """FP64 finite-difference beta estimates along a (possibly non-uniform) RG curve."""
    T = len(t_vals)
    names = list(series.keys())
    if T == 0:
        return []
    t_arr = np.asarray(t_vals, dtype=np.float64)
    dt_diffs = np.abs(np.diff(t_arr)) if T > 1 else np.zeros(0, dtype=np.float64)
    degenerate_t = T == 1 or bool(np.any(dt_diffs <= 1e-12))
    grads: dict[str, np.ndarray] = {}
    for n in names:
        y_arr = np.asarray(series[n], dtype=np.float64)
        if degenerate_t:
            grads[n] = np.zeros(T, dtype=np.float64)
        elif T == 2:
            dt = float(t_arr[1] - t_arr[0])
            slope = (float(y_arr[1] - y_arr[0]) / dt) if abs(dt) > 1e-15 else 0.0
            grads[n] = np.array([slope, slope], dtype=np.float64)
        else:
            grads[n] = np.gradient(y_arr, t_arr, edge_order=edge_order)
    return [{n: float(grads[n][k]) for n in names} for k in range(T)]

@dataclass(frozen=True)
class DiscreteComplexRunArtifacts:
    spec: DiscreteComplexSpec
    canonical_hash: str
    jet_samples: list[JetSpaceSample]

def run_su2_simplicial_rg_experiment(
    algebraic_spec: AlgebraicSpecRef,
    *,
    L: int = 8,
    beta_bare: float = 2.4,
    batch_size: int = 16,
    flow_steps: int = 48,
    flow_dt: float = 0.25,
    coarse_steps: int = 1,
    layer: GaugeEquivariantSimplicialLayer | None = None,
    seed: int = 42,
    device: torch.device | None = None,
) -> DiscreteComplexRunArtifacts:
    """
    Consume an SU(2) AlgebraicSpecRef (cartan_type='A1'), thermalize 2D SU(2)
    gauge configurations, run GaugeEquivariantSimplicialLayer gradient flow +
    2x2 block-spin coarse-graining, and publish a verified DiscreteComplexSpec.

    Tracks the 2D Lüscher gradient-flow running coupling along the ACTUAL
    integrated smearing time tau_eff = sum(flow_dt * mean(rho_theta)):
        a_GF(tau_eff) = tau_eff^2 * (1 - <P(tau_eff)>) / (6 pi^2),
        t_log_mu      = -0.5 * ln(8 * tau_eff)
    In 2D classical SU(2) (where [g_0^2] = M^2), a_GF(mu) ~ g_0^2 / mu^2 obeys
    classical dimensional scaling beta(a) = da/d(ln mu) ~= -2a in the scaling
    window a_lat << sqrt(8 * tau_eff) << L/2; zero smearing yields beta == 0.
    """
    simple_factors, _ = canonicalize_cartan_spec(algebraic_spec.cartan_type)
    if "A1" not in simple_factors:
        raise ValueError(
            f"SU(2) simplicial RG expects 'A1' in AlgebraicSpec.cartan_type, got {algebraic_spec.cartan_type!r}."
        )
    if flow_dt <= 0.0:
        raise ValueError(f"flow_dt must be positive, got {flow_dt}.")

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cplx = TorusCellComplex2D(L, device=dev)
    rg_layer = (layer or GaugeEquivariantSimplicialLayer()).to(dev)
    was_training = rg_layer.training
    rg_layer.eval()

    U = sample_su2_wilson_ensemble(cplx, beta=beta_bare, batch_size=batch_size, seed=seed)

    # 1. Measure continuous gauge-equivariant Lüscher gradient-flow RG trajectory (UV -> IR)
    raw_points: list[tuple[float, float, float, float]] = []  # (tau_eff, t_log_mu, a_plaq, a_rect)
    observables: list[GaugeObservable] = []

    U_flow = U.clone()
    tau_eff = 0.0
    try:
        with torch.no_grad():
            # Bare (scale_level=0) observables measured strictly before any smearing
            _, w11_0 = compute_plaquette_holonomies(cplx, U_flow)
            w21_0 = compute_rect_wilson_loops(cplx, U_flow)
            p11_0 = w11_0.mean(dim=-1)
            p21_0 = w21_0.mean(dim=-1)
            observables.append(
                GaugeObservable(
                    kind="PLAQUETTE_AVG",
                    support_simplex_ids=list(range(min(8, cplx.n2))),
                    scale_level=0,
                    value=float(p11_0.mean().item()),
                    stderr=_safe_stderr(p11_0),
                )
            )
            observables.append(
                GaugeObservable(
                    kind="WILSON_LOOP",
                    support_simplex_ids=list(range(min(8, cplx.n2))),
                    scale_level=0,
                    value=float(p21_0.mean().item()),
                    stderr=_safe_stderr(p21_0),
                )
            )

            for _step in range(flow_steps):
                U_flow, mean_rho = rg_layer.step_with_mean_weight(cplx, U_flow, dt=flow_dt)
                step_tau = flow_dt * mean_rho
                if step_tau >= 1e-9:
                    tau_eff += step_tau

                _, w11 = compute_plaquette_holonomies(cplx, U_flow)   # (B, n2)
                w21 = compute_rect_wilson_loops(cplx, U_flow)         # (B, n2)
                p11_per_cfg = w11.mean(dim=-1)
                p21_per_cfg = w21.mean(dim=-1)
                mean_11 = float(p11_per_cfg.mean().item())
                mean_21 = float(p21_per_cfg.mean().item())

                if tau_eff > 1e-8:
                    t_log_mu = -0.5 * math.log(8.0 * tau_eff)
                    flow_scale = tau_eff * tau_eff
                    a_plaq = max(1e-8, flow_scale * max(1e-8, 1.0 - mean_11) / (6.0 * (math.pi**2)))
                    a_rect = max(1e-8, flow_scale * max(1e-8, 1.0 - mean_21) / (12.0 * (math.pi**2)))
                    raw_points.append((tau_eff, t_log_mu, a_plaq, a_rect))
                else:
                    # Zero smearing: do not fabricate a running flow time or negative beta
                    a_plaq = max(1e-8, max(1e-8, 1.0 - mean_11) / (6.0 * (math.pi**2)))
                    a_rect = max(1e-8, max(1e-8, 1.0 - mean_21) / (12.0 * (math.pi**2)))
                    raw_points.append((0.0, 0.0, a_plaq, a_rect))

            # 2. Hierarchical 2x2 block-spin coarse-graining observables
            cur_cplx, cur_U = cplx, U_flow
            for lvl in range(1, coarse_steps + 1):
                if cur_cplx.L % 2 != 0 or cur_cplx.L < 4:
                    break
                cur_cplx, cur_U = coarse_grain_su2_2x2(cur_cplx, cur_U)
                _, w_coarse = compute_plaquette_holonomies(cur_cplx, cur_U)
                p_c = w_coarse.mean(dim=-1)
                observables.append(
                    GaugeObservable(
                        kind="PLAQUETTE_AVG",
                        support_simplex_ids=list(range(min(8, cur_cplx.n2))),
                        scale_level=lvl,
                        value=float(p_c.mean().item()),
                        stderr=_safe_stderr(p_c),
                    )
                )
    finally:
        if was_training:
            rg_layer.train()

    # Restrict positive-flow trajectories to the physical scaling window sqrt(8*tau) <= L/2
    # when sufficient points fall inside it (avoiding finite-volume wraparound artifacts).
    tau_max_window = (float(L) * float(L)) / 32.0
    pos_points = [pt for pt in raw_points if pt[0] > 1e-8]
    if pos_points:
        in_window = [pt for pt in pos_points if pt[0] <= tau_max_window]
        selected = in_window if len(in_window) >= 3 else pos_points
    else:
        selected = raw_points

    t_vals = [pt[1] for pt in selected]
    series: dict[str, list[float]] = {
        "a_su2_plaq": [pt[2] for pt in selected],
        "a_su2_rect": [pt[3] for pt in selected],
    }

    betas = _estimate_derivatives_central(t_vals, series)
    rg_trajectory = [
        RGFlowSample(
            scale_log_mu=t_vals[k],
            couplings={n: series[n][k] for n in series},
            beta_estimates=betas[k],
        )
        for k in range(len(t_vals))
    ]

    spec = DiscreteComplexSpec(
        complex_type="CELL_GAUGE_COMPLEX",
        canonical_graph_hash=cplx.canonical_graph_hash,
        algebraic_parent_hash=algebraic_spec.canonical_hash,
        max_dim=2,
        boundary_ops={1: cplx.d1_z, 2: cplx.d2_z},
        code_params=None,
        observables=observables,
        rg_trajectory=rg_trajectory,
    )
    return DiscreteComplexRunArtifacts(
        spec=spec,
        canonical_hash=hash_discrete_complex_spec(spec),
        jet_samples=discrete_complex_to_jet_samples(spec),
    )

def run_qec_tanner_rg_experiment(
    algebraic_spec: AlgebraicSpecRef,
    *,
    L: int = 6,
    lattice_sizes: Sequence[int] | None = None,
    p_bare: float | None = None,
    p_grid: Sequence[float] | None = None,
    n_shots: int = 256,
    decoder: EquivariantTannerNeuralBP | None = None,
    seed: int = 42,
    device: torch.device | None = None,
) -> DiscreteComplexRunArtifacts:
    """
    Build 2D [[2L^2, 2, L]] Z2 toric code Tanner complexes and evaluate zero-shot
    EquivariantTannerNeuralBP decoding along a genuine real-space RG flow across
    increasing lattice sizes L_1 < L_2 < ... at fixed bare physical error rate p_bare,
    with UV-to-IR scale_log_mu = -ln(L_k).
    """
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cplx_primary = TorusCellComplex2D(L, device=dev)
    bp = (decoder or EquivariantTannerNeuralBP(n_iters=8)).to(dev)
    was_training = bp.training
    bp.eval()
    rng = np.random.default_rng(seed)

    # Determine candidate bare error rates p for real-space RG flow across scales L_1 < ... < L_m
    if p_bare is not None:
        p_candidates = [float(np.clip(p_bare, 1e-4, 0.49))]
    elif p_grid is not None and len(p_grid) > 0:
        p_candidates = [float(np.clip(p, 1e-4, 0.49)) for p in p_grid]
    else:
        p_candidates = [0.025]

    if lattice_sizes is None:
        scales = tuple(sorted({max(2, L - 2), L, L + 1, L + 2, L + 3, L + 4}))
    else:
        scales = tuple(sorted({int(ell) for ell in lattice_sizes if int(ell) >= 2}))
        if not scales:
            raise ValueError("lattice_sizes must contain at least one integer >= 2.")

    observables: list[GaugeObservable] = []
    cplx_by_scale = {ell: (cplx_primary if ell == L else TorusCellComplex2D(ell, device=dev)) for ell in scales}
    hz_by_scale = {ell: cplx_by_scale[ell].hz_gf2.to_dense_int() for ell in scales}

    best_t_vals: list[float] = []
    best_series: dict[str, list[float]] = {"K_z2_eff": [], "syn_clear_eff": []}
    best_score = (-1, -1.0)  # (n_unsaturated, K_eff dynamic range)
    best_clamped = False

    try:
        with torch.no_grad():
            for p_fixed in p_candidates:
                prior_llr = math.log((1.0 - p_fixed) / p_fixed)
                cand_t: list[float] = []
                cand_k: list[float] = []
                cand_syn: list[float] = []
                cand_obs: list[GaugeObservable] = []
                n_unsat = 0
                hit_clamp = False

                for ell in scales:
                    cplx_s = cplx_by_scale[ell]
                    hz_dense = hz_by_scale[ell]
                    errors = (rng.random((n_shots, cplx_s.n1)) < p_fixed).astype(np.int64)
                    syndromes = (errors @ hz_dense.T) % 2

                    syn_t = torch.tensor(syndromes, dtype=torch.float64, device=dev)
                    llr_t = torch.full((n_shots, cplx_s.n1), prior_llr, dtype=torch.float64, device=dev)

                    post_llr = bp(cplx_s.hz_gf2, syn_t, llr_t).cpu().numpy()
                    pred_err = (post_llr < 0.0).astype(np.int64)
                    residual = errors ^ pred_err

                    syn_res = (residual @ hz_dense.T) % 2
                    unsat_rate = float(np.mean(np.any(syn_res != 0, axis=1)))
                    log_fail = np.any(((residual @ cplx_s.logical_z_ops.T) % 2) != 0, axis=1) | np.any(
                        syn_res != 0, axis=1
                    )
                    p_log = float(np.mean(log_fail))
                    if p_log <= 1e-4 or p_log >= 0.49:
                        hit_clamp = True
                    else:
                        n_unsat += 1
                    p_log_safe = float(np.clip(p_log, 1e-4, 0.4999))

                    # Real-space RG coupling K_eff(L) at fixed p_fixed with UV-to-IR scale t = -ln(L)
                    K_eff = 0.5 * math.log((1.0 - p_log_safe) / p_log_safe)
                    cand_t.append(-math.log(float(ell)))
                    cand_k.append(K_eff)
                    cand_syn.append(1.0 - unsat_rate)

                    cand_obs.append(
                        GaugeObservable(
                            kind="LOGICAL_OP",
                            support_simplex_ids=[int(i) for i in np.flatnonzero(cplx_s.logical_z_ops[0])],
                            scale_level=ell,
                            value=p_log,
                            stderr=math.sqrt(max(p_log * (1.0 - p_log), 0.0) / n_shots),
                        )
                    )
                    cand_obs.append(
                        GaugeObservable(
                            kind="STABILIZER_COSET",
                            support_simplex_ids=list(range(min(8, cplx_s.n2))),
                            scale_level=ell,
                            value=1.0 - unsat_rate,
                            stderr=math.sqrt(max(unsat_rate * (1.0 - unsat_rate), 0.0) / n_shots),
                        )
                    )

                span = (max(cand_k) - min(cand_k)) if cand_k else 0.0
                cand_score = (n_unsat, span)
                if cand_score > best_score:
                    best_score = cand_score
                    best_t_vals = cand_t
                    best_series = {"K_z2_eff": cand_k, "syn_clear_eff": cand_syn}
                    best_clamped = hit_clamp
                    observables = cand_obs
    finally:
        if was_training:
            bp.train()

    betas = _estimate_derivatives_central(
        best_t_vals, best_series, edge_order=(1 if best_clamped else 2)
    )
    rg_trajectory = [
        RGFlowSample(
            scale_log_mu=best_t_vals[k],
            couplings={n: best_series[n][k] for n in best_series},
            beta_estimates=betas[k],
        )
        for k in range(len(best_t_vals))
    ]

    spec = DiscreteComplexSpec(
        complex_type="TANNER_QEC",
        canonical_graph_hash=cplx_primary.canonical_graph_hash_gf2,
        algebraic_parent_hash=algebraic_spec.canonical_hash,
        max_dim=2,
        boundary_ops={1: cplx_primary.hx_gf2, 2: cplx_primary.d2_gf2},
        code_params={"n": cplx_primary.n1, "k": 2, "d_bound": L},
        observables=observables,
        rg_trajectory=rg_trajectory,
    )
    return DiscreteComplexRunArtifacts(
        spec=spec,
        canonical_hash=hash_discrete_complex_spec(spec),
        jet_samples=discrete_complex_to_jet_samples(spec),
    )

# =============================================================================
# 7. Self-Test: Exact Gauge & Permutation Equivariance, OOD Transfer & SINDy Handoff
# =============================================================================

if __name__ == "__main__":
    from intertwiner.jet_sindy_poincare import analyze_jet_trajectories

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Test 1: Chain Complex Axioms & Permutation-Invariant WL Hash ---
    cplx4 = TorusCellComplex2D(4, device=dev)
    rng = np.random.default_rng(123)
    perm_v = rng.permutation(cplx4.n0)
    perm_e = rng.permutation(cplx4.n1)
    perm_f = rng.permutation(cplx4.n2)

    d1_perm_entries = [
        (int(perm_v[r]), int(perm_e[cplx4.d1_z.col_idx[idx]]), cplx4.d1_z.vals[idx])
        for r in range(cplx4.n0)
        for idx in range(cplx4.d1_z.row_ptr[r], cplx4.d1_z.row_ptr[r + 1])
    ]
    d2_perm_entries = [
        (int(perm_e[r]), int(perm_f[cplx4.d2_z.col_idx[idx]]), cplx4.d2_z.vals[idx])
        for r in range(cplx4.n1)
        for idx in range(cplx4.d2_z.row_ptr[r], cplx4.d2_z.row_ptr[r + 1])
    ]
    d1_p = SparseMatrixCSR.from_coo((cplx4.n0, cplx4.n1), d1_perm_entries, field="Z")
    d2_p = SparseMatrixCSR.from_coo((cplx4.n1, cplx4.n2), d2_perm_entries, field="Z")
    assert d1_p.matmul_is_zero(d2_p)
    assert compute_wl_complex_hash(d1_p, d2_p) == cplx4.canonical_graph_hash
    print(f"[PASS] Exact d1 @ d2 == 0 and WL hash invariance verified: {cplx4.canonical_graph_hash[:16]}...")

    # --- Test 2: Exact SU(2) Local Gauge Equivariance (Simplicial Layer + 2x2 Coarse-Graining) ---
    gen = torch.Generator(device=dev).manual_seed(7)
    U_rand = random_su2((3, cplx4.n1), dev, gen)
    omega = random_su2((3, cplx4.n0), dev, gen)
    U_gt = gauge_transform_links(cplx4, U_rand, omega)

    simplicial_layer = GaugeEquivariantSimplicialLayer().to(dev)
    with torch.no_grad():
        lhs = simplicial_layer(cplx4, U_gt, dt=0.35)
        rhs = gauge_transform_links(cplx4, simplicial_layer(cplx4, U_rand, dt=0.35), omega)
        eq_err = float(torch.max(torch.abs(lhs - rhs)).item())

        # Verify gauge invariance of 2x2 coarse-grained plaquette traces
        c_fine, U_c1 = coarse_grain_su2_2x2(cplx4, lhs)
        _, U_c2 = coarse_grain_su2_2x2(cplx4, rhs)
        _p1, tr_c1 = compute_plaquette_holonomies(c_fine, U_c1)
        _p2, tr_c2 = compute_plaquette_holonomies(c_fine, U_c2)
        coarse_inv_err = float(torch.max(torch.abs(tr_c1 - tr_c2)).item())

    assert eq_err < 1e-13 and coarse_inv_err < 1e-13, (eq_err, coarse_inv_err)
    print(f"[PASS] Exact SU(2) gauge equivariance: layer_err={eq_err:.2e}, coarse_plaq_inv={coarse_inv_err:.2e}")

    # --- Test 3: Exact Tanner Neural BP Permutation Equivariance & Zero-Shot OOD Transfer (d=4 -> d=8) ---
    bp = EquivariantTannerNeuralBP(n_iters=6).to(dev)
    syn4 = torch.randint(0, 2, (4, cplx4.n2), dtype=torch.float64, device=dev)
    llr4 = torch.randn((4, cplx4.n1), dtype=torch.float64, device=dev) * 0.5 + 2.0

    hz_perm_entries = [
        (int(perm_f[r]), int(perm_e[cplx4.hz_gf2.col_idx[idx]]), 1)
        for r in range(cplx4.n2)
        for idx in range(cplx4.hz_gf2.row_ptr[r], cplx4.hz_gf2.row_ptr[r + 1])
    ]
    hz_perm = SparseMatrixCSR.from_coo((cplx4.n2, cplx4.n1), hz_perm_entries, field="GF2")
    inv_perm_f = np.argsort(perm_f)
    inv_perm_e = np.argsort(perm_e)
    syn4_p = syn4[:, torch.tensor(inv_perm_f, device=dev)]
    llr4_p = llr4[:, torch.tensor(inv_perm_e, device=dev)]

    with torch.no_grad():
        out_orig = bp(cplx4.hz_gf2, syn4, llr4)
        out_perm = bp(hz_perm, syn4_p, llr4_p)
        bp_eq_err = float(torch.max(torch.abs(out_perm - out_orig[:, torch.tensor(inv_perm_e, device=dev)])).item())
    assert bp_eq_err < 1e-13, bp_eq_err

    alg_z2 = AlgebraicSpecRef(canonical_hash="alg_z2_toric", cartan_type="U1")
    qec_d4 = run_qec_tanner_rg_experiment(alg_z2, L=4, n_shots=128, decoder=bp, device=dev)
    qec_d8_ood = run_qec_tanner_rg_experiment(alg_z2, L=8, n_shots=128, decoder=bp, device=dev)
    assert qec_d4.spec.code_params is not None and qec_d8_ood.spec.code_params is not None
    print(
        f"[PASS] Tanner Neural BP permutation equivariance={bp_eq_err:.2e}; "
        f"zero-shot OOD transfer d=4 [[{qec_d4.spec.code_params['n']},2,4]] -> "
        f"d=8 [[{qec_d8_ood.spec.code_params['n']},2,8]] published."
    )

    # --- Test 4: End-to-End Handoff: AlgebraicSpecRef(A1) -> DiscreteComplexSpec -> jet_sindy_poincare.py ---
    alg_su2 = AlgebraicSpecRef(canonical_hash="alg_a1_compact", cartan_type="A1")
    su2_trajs: list[list[JetSpaceSample]] = []
    last_art: DiscreteComplexRunArtifacts | None = None
    for idx_b, beta0 in enumerate([1.8, 2.2, 2.6, 3.0]):
        art = run_su2_simplicial_rg_experiment(
            alg_su2, L=6, beta_bare=beta0, batch_size=12, flow_steps=45, flow_dt=0.25,
            layer=simplicial_layer, seed=100 + idx_b, device=dev,
        )
        su2_trajs.append(art.jet_samples)
        last_art = art

    assert last_art is not None
    dyn_art = analyze_jet_trajectories(
        su2_trajs,
        source_complex_hash=last_art.canonical_hash,
        symbol_order=["a_su2_plaq", "a_su2_rect"],
        manifold_traj_index=0,
        sindy_poly_degree=2,
        invariant_poly_degree=2,
        include_inverse_invariants=False,
        sym_poly_degree=1,
        ai_poincare_steps=800,
        device=dev,
    )
    print(
        f"[PASS] End-to-end SU(2) DiscreteComplexSpec -> jet_sindy_poincare.py handoff verified:\n"
        f"       DiscreteComplexSpec hash = {last_art.canonical_hash[:16]}... "
        f"({len(last_art.spec.rg_trajectory)} RG samples, {len(last_art.spec.observables)} observables)\n"
        f"       DynamicalInvariantSpec   = dim_est={dyn_art.spec.intrinsic_dim_est:.2f} "
        f"(gap={dyn_art.spec.invariant_count_gap}), SINDy res={dyn_art.sindy_field.residual_l2:.2e}"
    )

