"""Counterexample witness enrichment for SINDy dynamical & QEC discrete-complex gates."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import sympy as sp

from intertwiner.blackboard_ast import ast_to_sympy
from intertwiner.equivariant_simplicial_gnn import DiscreteComplexSpec
from intertwiner.jet_sindy_poincare import DynamicalInvariantSpec
from intertwiner.sindy_training_generator.features import extract_invariant_pruner_features

from .models import _ast_node_count


def _is_laurent_expr(expr: sp.Expr) -> bool:
    """Return True if a SymPy expression contains any negative integer powers."""
    for sub in sp.preorder_traversal(expr):
        if isinstance(sub, sp.Pow) and sub.exp.is_number:
            try:
                if float(sub.exp) < 0.0:
                    return True
            except (TypeError, ValueError):
                continue
    return False


def compute_invariant_features_from_vf(
    h_expr: sp.Expr,
    vf_sym: Mapping[sp.Symbol, sp.Expr],
    sym_list: Sequence[sp.Symbol],
    probe_pts: Sequence[Mapping[sp.Symbol, float]],
    *,
    complexity_nodes: int = 8,
    n_steps: int = 36,
    dt: float = 0.04,
) -> list[float] | None:
    """
    Integrate a short deterministic RK4 probe trajectory under `vf_sym` and compute
    the canonical 16-D `invariant_features` vector for `SINDyPrunerNet` CEGAR training.
    Returns None cleanly if the vector field diverges or becomes non-finite.
    """
    if not sym_list or not probe_pts:
        return None
    try:
        partials = [sp.diff(h_expr, s) for s in sym_list]
        vf_exprs = [vf_sym[s] for s in sym_list]
        f_fn = sp.lambdify(sym_list, vf_exprs, modules="numpy")
        h_fn = sp.lambdify(sym_list, h_expr, modules="numpy")
        g_fn = sp.lambdify(sym_list, partials, modules="numpy")
    except (ValueError, TypeError, SyntaxError, AttributeError):
        return None

    def _eval_vf(vec: np.ndarray) -> np.ndarray | None:
        try:
            raw = f_fn(*vec.tolist())
            arr = np.asarray(raw, dtype=np.float64).reshape(-1)
        except (ValueError, TypeError, ZeroDivisionError, FloatingPointError, OverflowError):
            return None
        if arr.shape != vec.shape or not np.all(np.isfinite(arr)):
            return None
        return arr

    for pt in probe_pts[:4]:
        y = np.array([float(pt[s]) for s in sym_list], dtype=np.float64)
        xs = np.empty((n_steps, len(sym_list)), dtype=np.float64)
        dxs = np.empty((n_steps, len(sym_list)), dtype=np.float64)
        ok = True
        for k in range(n_steps):
            k1 = _eval_vf(y)
            if k1 is None:
                ok = False
                break
            xs[k] = y
            dxs[k] = k1
            if k + 1 < n_steps:
                k2 = _eval_vf(y + 0.5 * dt * k1)
                if k2 is None:
                    ok = False
                    break
                k3 = _eval_vf(y + 0.5 * dt * k2)
                if k3 is None:
                    ok = False
                    break
                k4 = _eval_vf(y + dt * k3)
                if k4 is None:
                    ok = False
                    break
                y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                if (
                    (not np.all(np.isfinite(y)))
                    or float(np.max(np.abs(y))) > 1e5
                    or float(np.linalg.norm(y)) > 1e5
                ):
                    ok = False
                    break
        if not ok:
            continue

        try:
            h_vals = np.array([float(h_fn(*xs[k].tolist())) for k in range(n_steps)], dtype=np.float64)
            grads = np.array(
                [np.asarray(g_fn(*xs[k].tolist()), dtype=np.float64).reshape(-1) for k in range(n_steps)],
                dtype=np.float64,
            )
        except (ValueError, TypeError, ZeroDivisionError, FloatingPointError, OverflowError):
            continue
        if not (np.all(np.isfinite(h_vals)) and np.all(np.isfinite(grads))):
            continue

        dh_dt = np.sum(grads * dxs, axis=-1)
        g_norms = np.linalg.norm(grads, axis=-1)
        f_norms = np.linalg.norm(dxs, axis=-1)
        t_grid = np.arange(n_steps, dtype=np.float64) * dt
        feats, _ = extract_invariant_pruner_features(
            h_vals,
            dh_dt,
            g_norms,
            f_norms,
            t_grid,
            complexity_nodes=complexity_nodes,
            is_laurent=_is_laurent_expr(h_expr),
        )
        if np.all(np.isfinite(feats)):
            return [float(v) for v in feats.tolist()]
    return None


def enrich_dynamical_drift_witness(
    witness: dict[str, Any],
    *,
    spec: DynamicalInvariantSpec,
    worst_idx: int,
    vf_sym: Mapping[sp.Symbol, sp.Expr] | None = None,
    sym_list: Sequence[sp.Symbol] = (),
    probe_pts: Sequence[Mapping[sp.Symbol, float]] = (),
) -> dict[str, Any]:
    """Attach canonical AST, source hash, and 16-D `invariant_features` to a drift witness."""
    out = dict(witness)
    if spec.source_complex_hash is not None:
        out["source_complex_hash"] = spec.source_complex_hash
    out["symbol_names"] = [s.name for s in spec.phase_symbols]
    if 0 <= worst_idx < len(spec.conserved_invariants):
        inv = spec.conserved_invariants[worst_idx]
        out["failed_invariant_ast"] = inv.expr.model_dump(mode="json")
        if vf_sym is not None and sym_list and probe_pts:
            try:
                h_expr = ast_to_sympy(inv.expr)
                feats = compute_invariant_features_from_vf(
                    h_expr,
                    vf_sym,
                    sym_list,
                    probe_pts,
                    complexity_nodes=_ast_node_count(inv.expr),
                )
            except (ValueError, TypeError, RecursionError):
                feats = None
            if feats is not None:
                out["invariant_features"] = feats
    return out


def build_qec_witness_fields(spec: DiscreteComplexSpec) -> dict[str, Any]:
    """
    Build real QEC counterexample fields (`code_name`, `p_phys`, `true_error`, `check_idx`)
    for `TANNER_QEC` artifacts failing verification so `QECTannerTrainingGenerator` trains
    on genuine blackboard witnesses instead of synthetic bitstrings.
    """
    if spec.complex_type != "TANNER_QEC":
        return {}

    extra: dict[str, Any] = {}
    qw = spec.qec_witness
    if isinstance(qw, Mapping):
        if isinstance(qw.get("code_name"), str):
            extra["code_name"] = qw["code_name"]
        p_raw = qw.get("p_phys")
        if isinstance(p_raw, (int, float)) and not isinstance(p_raw, bool) and math.isfinite(float(p_raw)):
            extra["p_phys"] = float(p_raw)
        err_raw = qw.get("true_error")
        if isinstance(err_raw, list) and all(isinstance(b, int) and b in (0, 1) for b in err_raw):
            extra["true_error"] = list(err_raw)

    if "code_name" not in extra and isinstance(spec.code_params, Mapping):
        n_q = spec.code_params.get("n")
        d_b = spec.code_params.get("d_bound")
        if isinstance(n_q, int) and isinstance(d_b, int) and n_q == 2 * d_b * d_b:
            extra["code_name"] = f"toric_d{d_b}"

    # If no shot bitstring was attached, derive a concrete violating qubit support from d1 @ d2 != 0
    if "true_error" not in extra and 1 in spec.boundary_ops and 2 in spec.boundary_ops:
        d1 = spec.boundary_ops[1]
        d2 = spec.boundary_ops[2]
        n_qubits = d1.shape[1]
        if n_qubits > 0 and d1.shape[1] == d2.shape[0]:
            d1_dense = d1.to_dense_int()
            d2_dense = d2.to_dense_int()
            prod = (d1_dense @ d2_dense) % 2 if d1.field == "GF2" else (d1_dense @ d2_dense)
            bad_rows, bad_cols = np.nonzero(prod)
            err_vec = np.zeros(n_qubits, dtype=np.int64)
            if bad_rows.size > 0:
                chk_r = int(bad_rows[0])
                col_c = int(bad_cols[0])
                extra["check_idx"] = chk_r
                support = np.flatnonzero((d1_dense[chk_r] != 0) & (d2_dense[:, col_c] != 0))
                if support.size == 0:
                    support = np.flatnonzero(d1_dense[chk_r] != 0)
                err_vec[support] = 1
            elif d1.shape[0] > 0:
                extra["check_idx"] = 0
                err_vec[np.flatnonzero(d1_dense[0] != 0)[:2]] = 1
            extra["true_error"] = [int(v) for v in err_vec.tolist()]
    if "p_phys" not in extra:
        extra["p_phys"] = 0.05
    return extra


def check_jacobian_independence(
    inv_gradients: Sequence[Sequence[sp.Expr]],
    probe_pts: Sequence[Mapping[sp.Symbol, float]],
) -> int:
    """Compute maximum numerical Jacobian rank across probe points for functional independence."""
    if not inv_gradients or not inv_gradients[0]:
        return 0
    n_inv, n_sym = len(inv_gradients), len(inv_gradients[0])
    max_rank = 0
    for pt in probe_pts:
        j_mat = np.zeros((n_inv, n_sym), dtype=np.complex128)
        valid_pt = True
        for r_idx, grad_row in enumerate(inv_gradients):
            for c_idx, g_expr in enumerate(grad_row):
                gv = complex(g_expr.evalf(subs=pt))
                if not (math.isfinite(gv.real) and math.isfinite(gv.imag)):
                    valid_pt = False
                    break
                j_mat[r_idx, c_idx] = gv
            if not valid_pt:
                break
        if valid_pt:
            sv = np.linalg.svd(j_mat, compute_uv=False)
            tol_sv = max(1e-9, 1e-9 * float(sv[0])) if sv.size > 0 else 1e-9
            max_rank = max(max_rank, int(np.sum(sv > tol_sv)))
    return max_rank


__all__ = [
    "build_qec_witness_fields",
    "check_jacobian_independence",
    "compute_invariant_features_from_vf",
    "enrich_dynamical_drift_witness",
]
