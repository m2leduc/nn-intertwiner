"""Classical QEC decoding baselines: BP+OSD (GF(2)) and exact MWPM (Edmonds Blossom)."""

from __future__ import annotations

import math

import networkx as nx
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from intertwiner.equivariant_simplicial_gnn import EquivariantTannerNeuralBP

from .css_codes import CSSCodeBundle


def _gf2_osd_solve(
    hz_dense: np.ndarray,
    syndrome: np.ndarray,
    post_llr: np.ndarray,
    *,
    osd_order: int = 1,
    cs_width: int = 10,
) -> np.ndarray:
    """
    Ordered Statistics Decoding (OSD-0 / OSD-CS-1, Panteleev & Kalachev 2021)
    post-processing on top of BP posterior LLRs.

    Guarantees exact syndrome satisfaction ``(H_Z @ e_hat) % 2 == syndrome`` for
    every valid syndrome in ``im(H_Z)``.
    """
    m, n = hz_dense.shape
    hard = (post_llr < 0.0).astype(np.int64)
    if np.all(((hard @ hz_dense.T) % 2) == syndrome):
        return hard

    # Sort qubits by ascending posterior LLR (highest error probability first)
    order = np.argsort(post_llr, kind="mergesort")
    H_ord = (hz_dense[:, order].astype(np.int64) % 2).copy()
    rhs = (syndrome.astype(np.int64) % 2).copy()

    # GF(2) Gauss-Jordan elimination selecting the most-likely-error pivot set S
    piv_cols: list[int] = []
    row_of_piv: list[int] = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        piv = -1
        for i in range(r, m):
            if H_ord[i, c] == 1:
                piv = i
                break
        if piv == -1:
            continue
        if piv != r:
            H_ord[[r, piv]] = H_ord[[piv, r]]
            rhs[r], rhs[piv] = rhs[piv], rhs[r]
        for i in range(m):
            if i != r and H_ord[i, c] == 1:
                H_ord[i] ^= H_ord[r]
                rhs[i] ^= rhs[r]
        piv_cols.append(c)
        row_of_piv.append(r)
        r += 1

    # OSD-0 solution: e_T = 0, e_S = rhs[:r]
    e_ord_best = np.zeros(n, dtype=np.int64)
    for idx_p, c in enumerate(piv_cols):
        e_ord_best[c] = int(rhs[row_of_piv[idx_p]])

    llr_ord = post_llr[order]
    # Soft decoding cost: minimize sum_{j: e_j = 1} L_j (maximizing posterior log-likelihood)
    best_cost = float(np.dot(e_ord_best, llr_ord))

    if osd_order >= 1:
        piv_set = set(piv_cols)
        free_cols = [c for c in range(n) if c not in piv_set][: max(0, int(cs_width))]
        for fc in free_cols:
            e_cand = e_ord_best.copy()
            e_cand[fc] = 1
            for idx_p, c in enumerate(piv_cols):
                if H_ord[row_of_piv[idx_p], fc] == 1:
                    e_cand[c] ^= 1
            cost = float(np.dot(e_cand, llr_ord))
            if cost < best_cost:
                best_cost = cost
                e_ord_best = e_cand

    e_out = np.zeros(n, dtype=np.int64)
    e_out[order] = e_ord_best
    return e_out


def decode_bp_osd_batch(
    hz_dense: np.ndarray,
    syndromes: np.ndarray,
    post_llrs: np.ndarray,
    *,
    osd_order: int = 1,
    cs_width: int = 10,
) -> np.ndarray:
    """Run BP+OSD post-processing over a batch of syndromes and BP posterior LLRs."""
    n_shots, n = post_llrs.shape
    preds = np.zeros((n_shots, n), dtype=np.int64)
    for i in range(n_shots):
        preds[i] = _gf2_osd_solve(
            hz_dense, syndromes[i], post_llrs[i], osd_order=osd_order, cs_width=cs_width
        )
    return preds


def is_graph_like_parity_matrix(hz_dense: np.ndarray) -> bool:
    """Return True iff every qubit column touches at most 2 Z-checks (MWPM-compatible)."""
    col_wts = np.sum(hz_dense % 2, axis=0)
    return bool(np.all(col_wts <= 2))


def decode_mwpm_batch(
    hz_dense: np.ndarray,
    syndromes: np.ndarray,
    *,
    edge_weights: np.ndarray | None = None,
) -> np.ndarray | None:
    """
    Exact Minimum-Weight Perfect Matching (Edmonds' Blossom via NetworkX) for
    graph-like CSS codes (toric and rotated surface codes where every qubit
    column has weight <= 2). Returns None for non-graph-like hypergraph qLDPC codes.
    """
    hz = hz_dense.astype(np.int64) % 2
    if not is_graph_like_parity_matrix(hz):
        return None
    m, n = hz.shape
    wts = np.ones(n, dtype=np.float64) if edge_weights is None else np.maximum(edge_weights, 1e-6)

    has_boundary = bool(np.any(np.sum(hz, axis=0) == 1))
    n_nodes = m + (1 if has_boundary else 0)
    b_node = m

    # Build detector adjacency with minimum-weight qubit per edge
    edge_best: dict[tuple[int, int], tuple[float, int]] = {}
    for q in range(n):
        chks = np.flatnonzero(hz[:, q])
        if len(chks) == 2:
            u, v = int(chks[0]), int(chks[1])
        elif len(chks) == 1:
            u, v = int(chks[0]), b_node
        else:
            continue
        if u > v:
            u, v = v, u
        w = float(wts[q])
        if (u, v) not in edge_best or w < edge_best[(u, v)][0]:
            edge_best[(u, v)] = (w, q)

    rows_g: list[int] = []
    cols_g: list[int] = []
    data_g: list[float] = []
    for (u, v), (w, _q) in edge_best.items():
        rows_g.extend([u, v])
        cols_g.extend([v, u])
        data_g.extend([w, w])
    adj = csr_matrix((data_g, (rows_g, cols_g)), shape=(n_nodes, n_nodes))
    dist_mat, pred_mat = shortest_path(adj, directed=False, return_predecessors=True)

    def _xor_shortest_path(err_vec: np.ndarray, src: int, dst: int) -> None:
        cur = dst
        while cur != src and cur >= 0:
            prv = int(pred_mat[src, cur])
            if prv < 0:
                break
            u_e, v_e = (prv, cur) if prv < cur else (cur, prv)
            if (u_e, v_e) in edge_best:
                err_vec[edge_best[(u_e, v_e)][1]] ^= 1
            cur = prv

    n_shots = syndromes.shape[0]
    preds = np.zeros((n_shots, n), dtype=np.int64)

    for shot in range(n_shots):
        defects = [int(c) for c in np.flatnonzero(syndromes[shot] % 2)]
        k_def = len(defects)
        if k_def == 0:
            continue
        G = nx.Graph()
        # Defect nodes 0..k_def-1
        for i in range(k_def):
            for j in range(i + 1, k_def):
                d_ij = float(dist_mat[defects[i], defects[j]])
                if math.isfinite(d_ij):
                    G.add_edge(i, j, weight=d_ij)
        if has_boundary:
            # Boundary clone nodes k_def..2*k_def-1 allow any defect to pair to boundary
            for i in range(k_def):
                d_ib = float(dist_mat[defects[i], b_node])
                if math.isfinite(d_ib):
                    G.add_edge(i, k_def + i, weight=d_ib)
                for j in range(i + 1, k_def):
                    G.add_edge(k_def + i, k_def + j, weight=0.0)
        matching = nx.algorithms.matching.min_weight_matching(G, weight="weight")
        e_vec = preds[shot]
        for u_m, v_m in matching:
            if u_m < k_def and v_m < k_def:
                _xor_shortest_path(e_vec, defects[u_m], defects[v_m])
            elif u_m < k_def and v_m >= k_def:
                _xor_shortest_path(e_vec, defects[u_m], b_node)
            elif v_m < k_def and u_m >= k_def:
                _xor_shortest_path(e_vec, defects[v_m], b_node)
    return preds


def _summarize_qec_predictions(
    code: CSSCodeBundle,
    errs: np.ndarray,
    preds: np.ndarray,
    p_phys: float,
) -> dict[str, float]:
    n_shots = errs.shape[0]
    res = errs ^ preds
    unsat = np.any(((res @ code.hz_dense.T) % 2) != 0, axis=1)
    log_parity_err = np.any(((res @ code.logical_z_ops.T) % 2) != 0, axis=1)
    silent_log = (~unsat) & log_parity_err
    log_fail = unsat | log_parity_err
    syn_clear = float(1.0 - np.mean(unsat))
    ler = float(np.mean(log_fail))
    return {
        "syndrome_clear_rate": syn_clear,
        "syndrome_clear_rate_se": math.sqrt(max(syn_clear * (1.0 - syn_clear), 0.0) / max(1, n_shots)),
        "logical_error_rate": ler,
        "logical_error_rate_se": math.sqrt(max(ler * (1.0 - ler), 0.0) / max(1, n_shots)),
        "silent_logical_error_rate": float(np.mean(silent_log)),
        "p_phys": p_phys,
    }


@torch.no_grad()
def evaluate_qec_baselines(
    bp: EquivariantTannerNeuralBP,
    code: CSSCodeBundle,
    *,
    p_phys: float = 0.05,
    n_shots: int = 256,
    seed: int = 123,
    osd_order: int = 1,
) -> dict[str, dict[str, float]]:
    """
    Evaluate BP+OSD (all CSS/qLDPC codes) and exact MWPM (graph-like toric/surface codes)
    on identical error realizations (matching ``evaluate_tanner_decoder_metrics`` seed).
    """
    dev = code.chk_nbr_idx.device
    rng = np.random.default_rng(seed)
    errs = (rng.random((n_shots, code.n)) < p_phys).astype(np.int64)
    syns = (errs @ code.hz_dense.T) % 2
    llr_val = math.log((1.0 - p_phys) / p_phys)

    was_training = bp.training
    bp.eval()
    try:
        post = bp(
            code.hz_csr,
            torch.tensor(syns, dtype=torch.float64, device=dev),
            torch.full((n_shots, code.n), llr_val, dtype=torch.float64, device=dev),
        ).cpu().numpy()
    finally:
        if was_training:
            bp.train()

    out: dict[str, dict[str, float]] = {}
    pred_osd = decode_bp_osd_batch(code.hz_dense, syns, post, osd_order=osd_order)
    out["bp_osd"] = _summarize_qec_predictions(code, errs, pred_osd, p_phys)

    pred_mwpm = decode_mwpm_batch(code.hz_dense, syns)
    if pred_mwpm is not None:
        out["mwpm"] = _summarize_qec_predictions(code, errs, pred_mwpm, p_phys)
    return out
