"""Real blackboard JET_TRAJECTORY_ENSEMBLE counterexample resolution for SINDy CEGAR training."""
from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import sympy as sp

from intertwiner._contracts import CounterexampleRow
from intertwiner.blackboard_ast import ExprAST, ast_to_sympy
from intertwiner.off_blackboard_store import LocalArtifactStore

from .features import _estimate_fd_derivatives, extract_invariant_pruner_features

logger = logging.getLogger(__name__)


def resolve_jet_blob_hash(
    row: CounterexampleRow, blob_store: LocalArtifactStore
) -> str | None:
    """Locate a stored JET_TRAJECTORY_ENSEMBLE blob linked to a refuted counterexample."""
    direct_candidates: list[str] = []
    w_bh = row.witness.get("blob_hash")
    if isinstance(w_bh, str) and len(w_bh) == 64:
        direct_candidates.append(w_bh)
    if isinstance(row.target_hash, str) and len(row.target_hash) == 64:
        direct_candidates.append(row.target_hash)
    for ch in direct_candidates:
        try:
            if blob_store.exists(ch):
                rec = blob_store.get_record(ch)
                if rec.blob_kind == "JET_TRAJECTORY_ENSEMBLE":
                    return ch
        except (ValueError, OSError):
            continue

    match_keys: set[str] = set()
    if isinstance(row.target_hash, str) and row.target_hash:
        match_keys.add(row.target_hash)
    src_h = row.witness.get("source_complex_hash")
    if isinstance(src_h, str) and src_h:
        match_keys.add(src_h)
    if not match_keys:
        return None
    for h in blob_store.list_blob_hashes():
        rec = blob_store.get_record(h)
        if rec.blob_kind != "JET_TRAJECTORY_ENSEMBLE":
            continue
        meta = rec.metadata
        for mk in ("artifact_hash", "target_hash", "dynamical_hash", "source_complex_hash"):
            mv = meta.get(mk)
            if isinstance(mv, str) and mv in match_keys:
                return h
    return None


def extract_blob_counterexample_features(
    trajs: Sequence[Sequence[Any]],
    witness: dict[str, Any],
) -> np.ndarray | None:
    """Compute genuine 16-D invariant_features from a stored refuted JET_TRAJECTORY_ENSEMBLE."""
    traj = next((tr for tr in trajs if len(tr) >= 8), None)
    if traj is None:
        return None
    all_syms = sorted(traj[0].jets.keys())
    raw_syms = witness.get("symbol_names")
    if isinstance(raw_syms, list) and all(isinstance(s, str) and s in traj[0].jets for s in raw_syms):
        syms = list(raw_syms)
    else:
        syms = all_syms
    if not syms:
        return None

    t = np.array([float(s.scale_log_mu) for s in traj], dtype=np.float64)
    X = np.array([[float(s.jets[k][0]) for k in syms] for s in traj], dtype=np.float64)
    dX = np.array(
        [[float(s.jets[k][1]) if len(s.jets[k]) > 1 else 0.0 for k in syms] for s in traj],
        dtype=np.float64,
    )
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(X)) and np.all(np.isfinite(dX))):
        return None
    if float(np.max(np.abs(dX))) <= 1e-18:
        dX = _estimate_fd_derivatives(t, X)

    # Path A: evaluate the exact refuted invariant AST on the stored trajectory
    raw_ast = witness.get("failed_invariant_ast")
    if raw_ast is not None:
        try:
            node = ExprAST.model_validate(raw_ast)
            h_expr = ast_to_sympy(node)
            sp_syms = [sp.Symbol(s) for s in syms]
            free_syms = h_expr.free_symbols
            nc_syms = sorted(str(fs) for fs in free_syms if not fs.is_commutative)
            if nc_syms:
                raise ValueError(f"Non-commutative symbols in failed_invariant_ast: {nc_syms}")
            unbound = sorted(str(fs) for fs in (free_syms - set(sp_syms)))
            if unbound:
                raise ValueError(f"Unbound symbols in failed_invariant_ast: {unbound}")
            partials = [sp.diff(h_expr, sv) for sv in sp_syms]
            h_fn = sp.lambdify(sp_syms, h_expr, modules="numpy")
            g_fn = sp.lambdify(sp_syms, partials, modules="numpy")
            h_vals = np.array([float(h_fn(*X[k].tolist())) for k in range(len(X))], dtype=np.float64)
            grads = np.array(
                [np.asarray(g_fn(*X[k].tolist()), dtype=np.float64).reshape(-1) for k in range(len(X))],
                dtype=np.float64,
            )
            if np.all(np.isfinite(h_vals)) and np.all(np.isfinite(grads)):
                dh_dt = np.sum(grads * dX, axis=-1)
                is_laur = any(
                    isinstance(sub, sp.Pow) and sub.exp.is_number and float(sub.exp) < 0.0
                    for sub in sp.preorder_traversal(h_expr)
                )
                feats, _ = extract_invariant_pruner_features(
                    h_vals,
                    dh_dt,
                    np.linalg.norm(grads, axis=-1),
                    np.linalg.norm(dX, axis=-1),
                    t,
                    complexity_nodes=max(4, len(syms) * 3),
                    is_laurent=is_laur,
                )
                if np.all(np.isfinite(feats)):
                    return feats
                logger.warning("Path A produced non-finite invariant features; falling back to Path B.")
            else:
                logger.warning("Path A AST evaluation produced non-finite values; falling back to Path B.")
        except (ValueError, TypeError, ZeroDivisionError, FloatingPointError, OverflowError) as exc:
            logger.warning("Path A failed_invariant_ast evaluation skipped (%s); falling back to Path B.", exc)

    # Path B: construct the minimum-drift degree-2 candidate on the real stored trajectory
    T_len, D_amb = X.shape
    phi_cols: list[np.ndarray] = []
    grad_cols: list[np.ndarray] = []
    for i in range(D_amb):
        phi_cols.append(X[:, i])
        g_i = np.zeros((T_len, D_amb), dtype=np.float64)
        g_i[:, i] = 1.0
        grad_cols.append(g_i)
    for i in range(D_amb):
        for j in range(i, D_amb):
            phi_cols.append(X[:, i] * X[:, j])
            g_ij = np.zeros((T_len, D_amb), dtype=np.float64)
            g_ij[:, i] += X[:, j]
            g_ij[:, j] += X[:, i]
            grad_cols.append(g_ij)
    Phi = np.column_stack(phi_cols)
    # Refuse underdetermined SVD extraction (T <= P cannot separate true laws from interpolation)
    if T_len <= Phi.shape[1]:
        return None
    L_mat = np.column_stack([np.sum(gc * dX, axis=-1) for gc in grad_cols])
    col_scales = np.maximum(np.linalg.norm(Phi, axis=0), 1e-12)
    L_scaled = L_mat / col_scales[None, :]
    if not np.all(np.isfinite(L_scaled)):
        return None
    _, _, vt = np.linalg.svd(L_scaled, full_matrices=False)
    grad_stack = np.stack(grad_cols, axis=0)
    # Pick the hardest genuinely NON-CONSERVED candidate (rel_drift >= 1e-4) from the bottom
    # of the spectrum so exact conservation laws are NEVER labeled as negatives (y = 0).
    for row_idx in range(vt.shape[0] - 1, -1, -1):
        w = vt[row_idx] / col_scales
        h_vals = Phi @ w
        grads = np.tensordot(w, grad_stack, axes=(0, 0))
        dh_dt = np.sum(grads * dX, axis=-1)
        max_drift = float(np.max(np.abs(dh_dt)))
        term_scale = float(np.max(np.sum(np.abs(grads * dX), axis=-1)))
        rel_drift = (max_drift / term_scale) if term_scale > 0.0 else (0.0 if max_drift == 0.0 else float("inf"))
        if rel_drift < 1e-4:
            continue
        feats, _ = extract_invariant_pruner_features(
            h_vals,
            dh_dt,
            np.linalg.norm(grads, axis=-1),
            np.linalg.norm(dX, axis=-1),
            t,
            complexity_nodes=max(6, D_amb * 3),
            is_laurent=False,
        )
        if np.all(np.isfinite(feats)):
            return feats
    return None


__all__ = ["extract_blob_counterexample_features", "resolve_jet_blob_hash"]
