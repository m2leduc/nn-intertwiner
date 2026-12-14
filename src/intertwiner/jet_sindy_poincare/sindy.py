from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from intertwiner.blackboard_ast import (
    ExprAST,
    canonicalize_ast,
    hash_expr_ast,
)

from .basis import (
    BasisTerm,
    _count_ast_nodes,
    _eval_ast_and_grad,
    _snap_coeffs_to_rationals,
    build_basis_terms,
    eval_basis_and_jacobian,
    linear_combo_to_ast,
    rref_sparsify,
)
from .models import CandidateInvariant, JetDataset
from .symmetries import discover_symmetries_and_structure_constants

__all__ = [
    "InvariantScorerFn",
    "SINDyVectorField",
    "discover_symmetries_and_structure_constants",
    "discover_unnamed_invariants",
    "fit_jet_sindy",
]

# Optional integrations (clean pure-NumPy/PyTorch fallbacks included)
ps: Any = None
try:
    import pysindy as _pysindy_mod

    ps = _pysindy_mod
except ImportError:
    pass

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
        return np.asarray(np.linalg.lstsq(A_aug, b_aug, rcond=None)[0], dtype=np.float64)
    return np.asarray(np.linalg.lstsq(A, b, rcond=None)[0], dtype=np.float64)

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

    support_mask = np.zeros((N, P), dtype=bool)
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
        support_mask = coeffs != 0.0
    else:
        col_norms = np.linalg.norm(Phi, axis=0)
        col_norms[col_norms < 1e-15] = 1.0
        Phi_norm = Phi / col_norms

        coeffs = np.zeros((N, P), dtype=np.float64)
        dt_span = max(
            max((float(np.ptp(tv)) for tv in dataset.t_list if tv.size > 1), default=1.0),
            1.0,
        )
        for i in range(N):
            y = Xdot[:, i]
            y_norm = float(np.linalg.norm(y))
            x_i_norm = float(np.linalg.norm(X[:, i]))
            # Scale-invariant stationary-coordinate guard: only zero out coordinates that
            # are identically stationary or pure roundoff relative to BOTH global velocity
            # and their own amplitude (preserving small-scale couplings such as a_e ~ 1e-14).
            if y_norm == 0.0 or (
                x_i_norm > 0.0
                and y_norm <= 1e-15 * xdot_global_norm
                and y_norm * dt_span <= 1e-14 * x_i_norm
            ):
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
                    active = np.zeros(P, dtype=bool)
                    w = np.zeros(P, dtype=np.float64)
                    break
                if np.array_equal(new_active, active):
                    break
                active = new_active
                w = np.zeros(P, dtype=np.float64)
                Phi_sub = Phi_norm[:, active]
                w[active] = _solve_ridge_lstsq(Phi_sub, y_scaled, ridge_alpha)

            coeffs[i] = (w * y_norm) / col_norms
            support_mask[i] = active & (coeffs[i] != 0.0)

    # Snap active STLSQ support entries to exact rationals (preserving small physical couplings)
    # and measure residual_l2 on the snapped coefficients.
    asts: dict[str, ExprAST] = {}
    hashes: dict[str, str] = {}
    coeffs_snapped = np.zeros_like(coeffs)
    for i, name in enumerate(dataset.symbol_names):
        mask_i = support_mask[i].tolist()
        _, snapped_i = _snap_coeffs_to_rationals(
            coeffs[i], make_monic=False, coeff_tol=0.0, active_mask=mask_i
        )
        coeffs_snapped[i] = snapped_i
        ast_i, _ = linear_combo_to_ast(
            coeffs[i], terms, dataset.symbol_names, make_monic=False, coeff_tol=0.0, active_mask=mask_i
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

InvariantScorerFn = Callable[
    [CandidateInvariant, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    float,
]


def _score_and_rank_invariants(
    verified_pool: list[tuple[CandidateInvariant, float]],
    dataset: JetDataset,
    invariant_scorer: InvariantScorerFn,
    *,
    pruner_min_prob: float | None,
    max_invariants: int | None,
    score_traj_idx: int,
) -> list[CandidateInvariant]:
    """Advisory neural pre-filter & priority ranking over SVD-verified candidates."""
    t_idx = min(max(0, int(score_traj_idx)), len(dataset.x_list) - 1)
    t_score = dataset.t_list[t_idx]
    x_score = dataset.x_list[t_idx]
    xdot_score = dataset.xdot_list[t_idx]
    vf_norms = np.linalg.norm(xdot_score, axis=-1)

    scored: list[tuple[float, CandidateInvariant]] = []
    for cand, rel_drift in verified_pool:
        h_traj, grad_traj = _eval_ast_and_grad(cand.expr, dataset.symbol_names, x_score)
        dh_traj = np.sum(grad_traj * xdot_score, axis=-1)
        g_norms = np.linalg.norm(grad_traj, axis=-1)
        prob = float(invariant_scorer(cand, h_traj, dh_traj, g_norms, vf_norms, t_score))
        prob_eff = prob if math.isfinite(prob) else 0.5
        # Never prune exact algebraic invariants (rel_drift <= 1e-10)
        if pruner_min_prob is not None and rel_drift > 1e-10 and prob_eff < pruner_min_prob:
            continue
        scored.append((prob_eff, cand))

    scored.sort(key=lambda item: (-item[0], item[1].complexity_nodes, item[1].max_drift_dh_dt))
    ranked = [cand for _, cand in scored]
    if max_invariants is not None:
        return ranked[:max_invariants]
    return ranked


def discover_unnamed_invariants(
    dataset: JetDataset,
    *,
    max_poly_degree: int = 2,
    include_inverse_couplings: bool = True,
    null_sv_tol: float = 1e-6,
    max_invariants: int | None = None,
    eval_trajectories_xdot: tuple[np.ndarray, np.ndarray] | None = None,
    invariant_scorer: InvariantScorerFn | None = None,
    pruner_min_prob: float | None = None,
    score_traj_idx: int = 0,
) -> list[CandidateInvariant]:
    """
    Discover functionally independent conserved invariants h(x) with dh/dt = 0:
      1. Build velocity-weighted gradient-RMS normalized Lie-derivative matrix
         D_mp = (grad phi_p . xdot) / scale_p so multi-scale flows avoid false positives.
      2. Extract right nullspace via FP64 SVD and run RREF BEFORE unscaling.
      3. Filter out functionally dependent duplicates via gradient Jacobian rank.
      4. Evaluate max_drift_dh_dt directly on the emitted monic canonical ExprAST.
    """
    if max_invariants is not None and max_invariants <= 0:
        return []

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
    # Keep every non-constant basis function with non-zero gradient (scale-invariant)
    nonconst_mask = np.array(
        [any(e != 0 for e in t.exponents) for t in terms], dtype=bool
    ) & (grad_rms > 0.0)
    if not np.any(nonconst_mask):
        return []

    terms_eff = [t for t, keep in zip(terms, nonconst_mask, strict=True) if keep]
    dPhi_eff = dPhi[:, nonconst_mask, :]
    coord_vel_rms = np.sqrt(np.mean(Xdot ** 2, axis=0))
    max_vel = max(float(np.max(coord_vel_rms)) if coord_vel_rms.size else 1.0, 1e-30)
    # Only substitute fallback velocity on identically stationary coordinates (== 0.0) so
    # small-amplitude active coordinates retain their true scale and never drop into nullspace.
    eff_vel_rms = np.where(coord_vel_rms > 0.0, coord_vel_rms, max_vel)
    weighted_grad_rms = np.sqrt(np.mean(np.sum((dPhi_eff * eff_vel_rms[None, None, :]) ** 2, axis=2), axis=0))
    scales = np.where(
        weighted_grad_rms > 0.0,
        weighted_grad_rms,
        np.where(phi_rms[nonconst_mask] > 0.0, phi_rms[nonconst_mask], 1.0),
    )

    # Exact Lie derivative along JetSpaceSample velocity: D[m, p] = (grad phi_p . xdot) / scale_p
    D_raw = np.einsum("mpj,mj->mp", dPhi_eff, Xdot)
    D_norm = D_raw / scales

    inv_cols = [i for i, t in enumerate(terms_eff) if any(e < 0 for e in t.exponents)]
    poly_cols = [i for i, t in enumerate(terms_eff) if all(e >= 0 for e in t.exponents)]
    all_cols = list(range(len(terms_eff)))
    tier_col_sets: list[list[int]] = [inv_cols, poly_cols, all_cols] if (inv_cols and poly_cols) else [all_cols]

    def _tier_null_rows(col_idx: list[int]) -> list[tuple[list[int], np.ndarray]]:
        D_sub = D_norm[:, col_idx]
        m_rows, p_sub = D_sub.shape
        # Refuse to fabricate nullspace invariants on underdetermined datasets without held-out eval
        if eval_trajectories_xdot is None and m_rows <= p_sub:
            return []
        _, svals, Vt = np.linalg.svd(D_sub, full_matrices=True)
        svals_full = np.zeros(p_sub, dtype=np.float64)
        svals_full[: len(svals)] = svals
        s_ref = max(float(svals_full[0]), 1e-15) if p_sub > 0 else 1e-15
        null_mask = svals_full < (null_sv_tol * s_ref)
        if not np.any(null_mask):
            return []

        # RREF exact nullspace (<1e-10) separately before looser vectors so approximate
        # collinearities never contaminate exact sparse invariants.
        exact_mask = svals_full < (min(1e-10, null_sv_tol) * s_ref)
        row_groups = []
        if np.any(exact_mask):
            row_groups.append(rref_sparsify(Vt[exact_mask], tol=1e-7))
        if int(np.sum(null_mask)) > int(np.sum(exact_mask)):
            row_groups.append(rref_sparsify(Vt[null_mask], tol=1e-7))

        def _row_complexity(norm_row: np.ndarray) -> tuple[int, int]:
            r_max = max(float(np.max(np.abs(norm_row))), 1e-15)
            nz = [i for i, v in enumerate(norm_row) if abs(v) > 1e-7 * r_max]
            max_d = max((terms_eff[col_idx[i]].total_degree for i in nz), default=0)
            return (len(nz), max_d)

        out_rows: list[tuple[list[int], np.ndarray]] = []
        for grp in row_groups:
            for row_n in sorted(grp, key=_row_complexity):
                out_rows.append((col_idx, row_n))
        return out_rows

    # Filter for functional independence via gradient Jacobian at sampled anchor points
    probe_idx = np.linspace(0, X.shape[0] - 1, min(24, X.shape[0]), dtype=int)
    accepted_grads: list[np.ndarray] = []  # Each shape (n_probe, N)
    candidates: list[CandidateInvariant] = []
    verified_pool: list[tuple[CandidateInvariant, float]] = []
    max_rel_drift_tol = max(1e-2, 100.0 * null_sv_tol)
    pool_limit = (
        max(max_invariants * 4, 16)
        if (invariant_scorer is not None and max_invariants is not None)
        else max_invariants
    )

    X_eval, Xdot_eval = eval_trajectories_xdot if eval_trajectories_xdot is not None else (X, Xdot)

    for col_idx in tier_col_sets:
        if pool_limit is not None and len(candidates) >= pool_limit:
            break
        for sub_cols, norm_row in _tier_null_rows(col_idx):
            if pool_limit is not None and len(candidates) >= pool_limit:
                break

            n_max = max(float(np.max(np.abs(norm_row))), 1e-15)
            nz_sub = [i for i, v in enumerate(norm_row) if abs(v) > 1e-7 * n_max]
            if not nz_sub:
                continue
            nz_idx = [sub_cols[i] for i in nz_sub]
            row = np.zeros(len(terms_eff), dtype=np.float64)
            for i_sub, i_full in zip(nz_sub, nz_idx, strict=True):
                row[i_full] = norm_row[i_sub] / scales[i_full]

            # Rescale active entries by min(|row[nz]|) so every active term has |c| >= 1.0
            # before rational snapping with make_monic=False, then divide by grlex-leading term.
            min_active = min(abs(float(row[i])) for i in nz_idx)
            if min_active <= 0.0:
                continue
            row_prescaled = np.zeros_like(row)
            row_prescaled[nz_idx] = row[nz_idx] / min_active

            raw_expr_ast, _ = linear_combo_to_ast(
                [float(v) for v in row_prescaled], terms_eff, dataset.symbol_names, make_monic=False, coeff_tol=1e-7
            )
            expr_ast = canonicalize_ast(raw_expr_ast, make_monic=True)
            n_nodes = _count_ast_nodes(expr_ast)
            if expr_ast.op == "rat":
                continue

            # Evaluate drift AND gradient strictly on the emitted rational-snapped canonical ExprAST
            _, grad_ast = _eval_ast_and_grad(expr_ast, dataset.symbol_names, X_eval)
            dh_dt = np.sum(grad_ast * Xdot_eval, axis=-1)
            max_drift = float(np.max(np.abs(dh_dt)))
            term_scale = np.sum(np.abs(grad_ast * Xdot_eval), axis=-1)
            max_term_scale = float(np.max(term_scale)) if term_scale.size else 0.0
            if max_term_scale > 0.0:
                rel_drift = max_drift / max_term_scale
            else:
                rel_drift = 0.0 if max_drift == 0.0 else math.inf
            if not math.isfinite(max_drift) or not math.isfinite(rel_drift) or rel_drift > max_rel_drift_tol:
                continue

            # Functional independence check strictly on the snapped AST gradient at probe_idx
            if eval_trajectories_xdot is None:
                grad_probe = grad_ast[probe_idx]
            else:
                _, grad_probe = _eval_ast_and_grad(expr_ast, dataset.symbol_names, X[probe_idx])
            grad_norm = np.linalg.norm(grad_probe, axis=1, keepdims=True)
            if not np.all(np.isfinite(grad_probe)) or float(np.median(grad_norm)) <= 0.0:
                continue

            if accepted_grads:
                n_indep_probes = 0
                min_indep_probes = max(1, (grad_probe.shape[0] + 3) // 4)
                for m_idx in range(grad_probe.shape[0]):
                    g_cur = grad_probe[m_idx]
                    g_c_norm = float(np.linalg.norm(g_cur))
                    if g_c_norm <= 0.0:
                        continue
                    g_cur_u = g_cur / g_c_norm
                    prev_cols: list[np.ndarray] = []
                    for g_prev_arr in accepted_grads:
                        gp = g_prev_arr[m_idx]
                        gp_n = float(np.linalg.norm(gp))
                        if gp_n > 0.0:
                            prev_cols.append(gp / gp_n)
                    if not prev_cols:
                        n_indep_probes += 1
                        continue
                    G_prev_u = np.column_stack(prev_cols)
                    proj_coef, _, _, _ = np.linalg.lstsq(G_prev_u, g_cur_u, rcond=None)
                    resid = float(np.linalg.norm(g_cur_u - G_prev_u @ proj_coef))
                    if resid > 1e-4:
                        n_indep_probes += 1
                if n_indep_probes < min_indep_probes:
                    continue

            accepted_grads.append(grad_probe)
            cand = CandidateInvariant(
                expr=expr_ast,
                complexity_nodes=n_nodes,
                max_drift_dh_dt=max_drift,
                is_hilbert_weyl_basis=all(e >= 0 for i in nz_idx for e in terms_eff[i].exponents),
            )
            candidates.append(cand)
            verified_pool.append((cand, rel_drift))

    if invariant_scorer is not None and verified_pool:
        return _score_and_rank_invariants(
            verified_pool,
            dataset,
            invariant_scorer,
            pruner_min_prob=pruner_min_prob,
            max_invariants=max_invariants,
            score_traj_idx=score_traj_idx,
        )
    return candidates
