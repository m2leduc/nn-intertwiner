from __future__ import annotations

import hashlib
import json
from array import array
from collections import deque
from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

from intertwiner.rg_beta_generator import RGFlowSample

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
