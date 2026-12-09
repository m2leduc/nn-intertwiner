from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from intertwiner.blackboard_ast import (
    ExactRational,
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
    float_to_rational_safe,
    linear_combo_to_ast,
    rref_sparsify,
)
from .models import CandidateInvariant, JetDataset, SymmetryGenerator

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
