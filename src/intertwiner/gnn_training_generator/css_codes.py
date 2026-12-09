from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from intertwiner.equivariant_simplicial_gnn import (
    SparseMatrixCSR,
    TorusCellComplex2D,
)

# =============================================================================
# PART B: Multi-Code CSS / qLDPC Builders (Exact H_X H_Z^T == 0 & GF(2) Logicals)
# =============================================================================

@dataclass(frozen=True)
class CSSCodeBundle:
    name: str
    family: Literal["toric", "rotated_surface", "hgp_qldpc"]
    n: int
    k: int
    d_bound: int
    hx_csr: SparseMatrixCSR
    hz_csr: SparseMatrixCSR
    hz_dense: np.ndarray               # (m_z, n) int64 in {0, 1}
    logical_z_ops: np.ndarray          # (k, n)   int64 in {0, 1}, commutes with H_X
    # Padded index tensors for smooth vectorized syndrome & logical-coset losses
    chk_nbr_idx: torch.Tensor          # (m_z, max_chk_deg) long
    chk_nbr_mask: torch.Tensor         # (m_z, max_chk_deg) bool
    lz_nbr_idx: torch.Tensor           # (k, max_lz_wt) long
    lz_nbr_mask: torch.Tensor          # (k, max_lz_wt) bool

def _rref_gf2(M: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Exact Gauss-Jordan RREF over GF(2), returning (rref_mat, pivot_cols)."""
    A = (M.astype(np.int64) % 2).copy()
    n_rows, n_cols = A.shape
    pivots: list[int] = []
    r = 0
    for c in range(n_cols):
        if r >= n_rows:
            break
        piv_row = -1
        for i in range(r, n_rows):
            if A[i, c] == 1:
                piv_row = i
                break
        if piv_row == -1:
            continue
        if piv_row != r:
            A[[r, piv_row]] = A[[piv_row, r]]
        for i in range(n_rows):
            if i != r and A[i, c] == 1:
                A[i] ^= A[r]
        pivots.append(c)
        r += 1
    return A[: len(pivots)], pivots

def _reduce_logical_weights(logicals: np.ndarray, hz_dense: np.ndarray) -> np.ndarray:
    """
    Greedy stabilizer-row weight reduction over GF(2): XOR each logical Z operator
    with rows of H_Z whenever that strictly decreases its Hamming weight.
    Preserves the exact logical coset [L_Z] in ker(H_X) / rowspan(H_Z) while
    preventing exponential gradient vanishing in smooth coset losses.
    """
    if logicals.shape[0] == 0 or hz_dense.shape[0] == 0:
        return logicals
    reduced = logicals.copy()
    hz_rows = hz_dense.astype(np.int64) % 2
    n_hz = hz_rows.shape[0]
    for i in range(reduced.shape[0]):
        cur = reduced[i]
        cur_w = int(np.sum(cur))
        improved = True
        while improved:
            improved = False
            best_w = cur_w
            best_vec = cur
            for r in range(n_hz):
                cand = cur ^ hz_rows[r]
                w = int(np.sum(cand))
                if w < best_w:
                    best_w = w
                    best_vec = cand
            if best_w < cur_w:
                cur = best_vec
                cur_w = best_w
                improved = True
        # Pairwise 2-stabilizer reduction pass (reduces qLDPC logicals toward code distance d)
        if n_hz <= 64 and cur_w > 3:
            pair_improved = True
            while pair_improved and cur_w > 3:
                pair_improved = False
                best_w = cur_w
                best_vec = cur
                for r1 in range(n_hz):
                    v1 = cur ^ hz_rows[r1]
                    for r2 in range(r1 + 1, n_hz):
                        cand = v1 ^ hz_rows[r2]
                        w = int(np.sum(cand))
                        if w < best_w:
                            best_w = w
                            best_vec = cand
                if best_w < cur_w:
                    cur = best_vec
                    cur_w = best_w
                    pair_improved = True
        reduced[i] = cur

    # Invertible GF(2) basis reduction among logical rows (L_i <- L_i ^ L_j, j != i)
    # plus stabilizer re-reduction preserves exact coset span while driving HGP qLDPC
    # logical weights down toward minimum code distance d.
    n_log = reduced.shape[0]
    if n_log > 1:
        basis_improved = True
        while basis_improved:
            basis_improved = False
            for i in range(n_log):
                cur = reduced[i]
                cur_w = int(np.sum(cur))
                best_w = cur_w
                best_vec = cur
                for j in range(n_log):
                    if j == i:
                        continue
                    cand = cur ^ reduced[j]
                    w = int(np.sum(cand))
                    if w < best_w:
                        best_w = w
                        best_vec = cand
                for r in range(n_hz):
                    cand = cur ^ hz_rows[r]
                    w = int(np.sum(cand))
                    if w < best_w:
                        best_w = w
                        best_vec = cand
                if best_w < cur_w:
                    reduced[i] = best_vec
                    basis_improved = True
    return reduced


def _compute_css_logical_z_ops(hx_dense: np.ndarray, hz_dense: np.ndarray) -> np.ndarray:
    """
    Compute an exact low-weight basis of logical Z-operators L_Z in ker_GF2(H_X) / rowspan_GF2(H_Z).
    Guarantees H_X @ L_Z^T == 0 (mod 2) and linear independence modulo Z-stabilizers.
    """
    n = hx_dense.shape[1]
    rref_x, piv_x = _rref_gf2(hx_dense)
    piv_set = set(piv_x)
    free_cols = [c for c in range(n) if c not in piv_set]

    # Basis of ker_GF2(H_X)
    ker_vecs: list[np.ndarray] = []
    for f in free_cols:
        v = np.zeros(n, dtype=np.int64)
        v[f] = 1
        for r_idx, p_col in enumerate(piv_x):
            v[p_col] = rref_x[r_idx, f]
        ker_vecs.append(v)

    # Echelon table initialized from rowspan_GF2(H_Z)
    rref_z, piv_z = _rref_gf2(hz_dense)
    echelon: dict[int, np.ndarray] = {p: rref_z[i].copy() for i, p in enumerate(piv_z)}

    logicals: list[np.ndarray] = []
    for v in ker_vecs:
        cur = v.copy()
        for p_col in sorted(echelon.keys()):
            if cur[p_col] == 1:
                cur ^= echelon[p_col]
        nz = np.flatnonzero(cur)
        if nz.size > 0:
            lead = int(nz[0])
            echelon[lead] = cur.copy()
            logicals.append(cur)

    if not logicals:
        return np.zeros((0, n), dtype=np.int64)
    L_Z = _reduce_logical_weights(np.stack(logicals, axis=0), hz_dense)
    assert np.all((hx_dense @ L_Z.T) % 2 == 0), "Logical Z failed to commute with H_X!"
    return L_Z

def _pad_binary_rows(
    mat: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    supports = [np.flatnonzero(mat[r]).tolist() for r in range(mat.shape[0])]
    max_w = max((len(s) for s in supports), default=1)
    idx = np.zeros((mat.shape[0], max_w), dtype=np.int64)
    mask = np.zeros((mat.shape[0], max_w), dtype=bool)
    for r, sup in enumerate(supports):
        if sup:
            idx[r, : len(sup)] = sup
            mask[r, : len(sup)] = True
    return (
        torch.tensor(idx, dtype=torch.long, device=device),
        torch.tensor(mask, dtype=torch.bool, device=device),
    )

def _pack_css_bundle(
    name: str,
    family: Literal["toric", "rotated_surface", "hgp_qldpc"],
    hx_dense: np.ndarray,
    hz_dense: np.ndarray,
    d_bound: int,
    device: torch.device,
    *,
    logical_z_override: np.ndarray | None = None,
) -> CSSCodeBundle:
    hx_mod = hx_dense.astype(np.int64) % 2
    hz_mod = hz_dense.astype(np.int64) % 2
    assert np.all((hx_mod @ hz_mod.T) % 2 == 0), f"Code {name} violated H_X H_Z^T == 0 mod 2!"

    hx_entries = [(int(r), int(c), 1) for r, c in np.argwhere(hx_mod == 1)]
    hz_entries = [(int(r), int(c), 1) for r, c in np.argwhere(hz_mod == 1)]
    hx_csr = SparseMatrixCSR.from_coo(hx_mod.shape, hx_entries, field="GF2")
    hz_csr = SparseMatrixCSR.from_coo(hz_mod.shape, hz_entries, field="GF2")

    lz = logical_z_override if logical_z_override is not None else _compute_css_logical_z_ops(hx_mod, hz_mod)
    assert np.all((hx_mod @ lz.T) % 2 == 0)

    chk_idx, chk_mask = _pad_binary_rows(hz_mod, device)
    lz_idx, lz_mask = _pad_binary_rows(lz, device)

    return CSSCodeBundle(
        name=name,
        family=family,
        n=int(hz_mod.shape[1]),
        k=int(lz.shape[0]),
        d_bound=d_bound,
        hx_csr=hx_csr,
        hz_csr=hz_csr,
        hz_dense=hz_mod,
        logical_z_ops=lz.astype(np.int64) % 2,
        chk_nbr_idx=chk_idx,
        chk_nbr_mask=chk_mask,
        lz_nbr_idx=lz_idx,
        lz_nbr_mask=lz_mask,
    )

def build_toric_css_code(L: int, device: torch.device) -> CSSCodeBundle:
    cplx = TorusCellComplex2D(L, device=device)
    return _pack_css_bundle(
        name=f"toric_d{L}",
        family="toric",
        hx_dense=cplx.hx_gf2.to_dense_int(),
        hz_dense=cplx.hz_gf2.to_dense_int(),
        d_bound=L,
        device=device,
        logical_z_override=cplx.logical_z_ops,
    )

def build_rotated_surface_css_code(d: int, device: torch.device) -> CSSCodeBundle:
    """Exact [[d^2, 1, d]] rotated planar surface code for odd distance d >= 3."""
    if d < 3 or d % 2 == 0:
        raise ValueError(f"Rotated surface code requires odd d >= 3, got {d}.")
    n = d * d

    def qid(r: int, c: int) -> int:
        return r * d + c

    hx_rows: list[np.ndarray] = []
    hz_rows: list[np.ndarray] = []

    # Bulk weight-4 plaquettes
    for r in range(d - 1):
        for c in range(d - 1):
            row = np.zeros(n, dtype=np.int64)
            for rr, cc in ((r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)):
                row[qid(rr, cc)] = 1
            if (r + c) % 2 == 0:
                hz_rows.append(row)
            else:
                hx_rows.append(row)

    # Top (X, even c) & Bottom (X, odd c) weight-2 boundaries
    for c in range(0, d - 1, 2):
        row = np.zeros(n, dtype=np.int64)
        row[qid(0, c)] = row[qid(0, c + 1)] = 1
        hx_rows.append(row)
    for c in range(1, d - 1, 2):
        row = np.zeros(n, dtype=np.int64)
        row[qid(d - 1, c)] = row[qid(d - 1, c + 1)] = 1
        hx_rows.append(row)

    # Left (Z, odd r) & Right (Z, even r) weight-2 boundaries
    for r in range(1, d - 1, 2):
        row = np.zeros(n, dtype=np.int64)
        row[qid(r, 0)] = row[qid(r + 1, 0)] = 1
        hz_rows.append(row)
    for r in range(0, d - 1, 2):
        row = np.zeros(n, dtype=np.int64)
        row[qid(r, d - 1)] = row[qid(r + 1, d - 1)] = 1
        hz_rows.append(row)

    lz = np.zeros((1, n), dtype=np.int64)
    for c in range(d):
        lz[0, qid(0, c)] = 1

    return _pack_css_bundle(
        name=f"surface_d{d}",
        family="rotated_surface",
        hx_dense=np.stack(hx_rows, axis=0),
        hz_dense=np.stack(hz_rows, axis=0),
        d_bound=d,
        device=device,
        logical_z_override=lz,
    )

def build_hgp_qldpc_css_code(
    H1: np.ndarray,
    H2: np.ndarray,
    *,
    name: str,
    d_bound: int,
    device: torch.device,
) -> CSSCodeBundle:
    """
    Exact Tillich-Zemor Hypergraph Product (HGP) CSS qLDPC code:
      H_X = [ H1 (x) I_{n2}  |  I_{m1} (x) H2^T ]
      H_Z = [ I_{n1} (x) H2  |  H1^T (x) I_{m2} ]
    Guarantees H_X H_Z^T == 0 mod 2 with non-planar LDPC check connectivity.
    """
    m1, n1 = H1.shape
    m2, n2 = H2.shape
    hx = np.hstack([np.kron(H1, np.eye(n2, dtype=np.int64)), np.kron(np.eye(m1, dtype=np.int64), H2.T)]) % 2
    hz = np.hstack([np.kron(np.eye(n1, dtype=np.int64), H2), np.kron(H1.T, np.eye(m2, dtype=np.int64))]) % 2
    return _pack_css_bundle(
        name=name,
        family="hgp_qldpc",
        hx_dense=hx,
        hz_dense=hz,
        d_bound=d_bound,
        device=device,
    )

def build_default_qldpc_codes(device: torch.device) -> dict[str, CSSCodeBundle]:
    """Build two canonical HGP qLDPC codes: [[34, 4, 3]] and [[58, 16, 3]]."""
    # [5, 2, 3] constant-row-weight-3 classical parity-check matrix -> [[34, 4, 3]] weight-6 qLDPC
    H_5_2 = np.array([
        [1, 1, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [1, 0, 1, 0, 1],
    ], dtype=np.int64)
    # [7, 4, 3] cyclic Hamming parity-check matrix -> [[58, 16, 3]] weight-7 qLDPC
    H_7_4 = np.array([
        [1, 0, 1, 1, 1, 0, 0],
        [0, 1, 0, 1, 1, 1, 0],
        [0, 0, 1, 0, 1, 1, 1],
    ], dtype=np.int64)
    return {
        "hgp_34_4_3": build_hgp_qldpc_css_code(H_5_2, H_5_2, name="hgp_34_4_3", d_bound=3, device=device),
        "hgp_58_16_3": build_hgp_qldpc_css_code(H_7_4, H_7_4, name="hgp_58_16_3", d_bound=3, device=device),
    }
