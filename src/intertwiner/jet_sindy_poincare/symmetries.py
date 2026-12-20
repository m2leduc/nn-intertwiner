from __future__ import annotations

import math
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

from intertwiner.blackboard_ast import ExactRational, ExprAST

from .basis import (
    _vector_field_component,
    build_basis_terms,
    eval_basis_and_jacobian,
    rref_sparsify,
)
from .models import JetDataset, SymmetryGenerator

if TYPE_CHECKING:
    from .sindy import SINDyVectorField


def _verify_exact_jacobi(
    sc_tensor: dict[tuple[int, int, int], Fraction], n_gens: int
) -> bool:
    """Verify exact rational Jacobi identity over Q for antisymmetric f^c_{ab}."""
    if not sc_tensor or n_gens < 3:
        return True
    for i in range(n_gens):
        for j in range(i + 1, n_gens):
            for k in range(j + 1, n_gens):
                for m in range(n_gens):
                    acc = Fraction(0, 1)
                    for r in range(n_gens):
                        acc += sc_tensor.get((j, k, r), Fraction(0)) * sc_tensor.get((i, r, m), Fraction(0))
                        acc += sc_tensor.get((k, i, r), Fraction(0)) * sc_tensor.get((j, r, m), Fraction(0))
                        acc += sc_tensor.get((i, j, r), Fraction(0)) * sc_tensor.get((k, r, m), Fraction(0))
                    if acc != 0:
                        return False
    return True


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
    Applies per-coordinate row scaling and column scaling for multi-scale systems,
    sparsifies the nullspace via RREF, computes exact Lie brackets [L_a, L_b],
    and extracts ExactRational structure constants f^c_{ab} verified for post-snapping
    closure and exact Jacobi identity.
    """
    X_full = dataset.x_all
    M_full, N = X_full.shape
    monoms = build_basis_terms(
        N, max_sym_degree, include_constant=include_constant_translations, include_inverse=False
    )
    P = len(monoms)
    if P == 0:
        raise ValueError(
            "Empty symmetry monomial basis (P == 0); check max_sym_degree and "
            "include_constant_translations."
        )

    # Collocate [L, F] = 0 on full-dimensional ambient probe points around the dataset bounding box
    # (never restricted solely to an invariant level set M, where P|_M = 0 would fabricate fake
    # symmetries L = P(x) d/dx_k + F(x) that violate [L, F] = 0 off-trajectory).
    K_basis = N * P
    M = max(min(max_probe_points, max(M_full, 64)), (2 * K_basis + N - 1) // max(N, 1) + 32)
    rng_amb = np.random.default_rng(12345)
    x_mean = np.mean(X_full, axis=0)
    x_rms = np.maximum(np.sqrt(np.mean(X_full ** 2, axis=0)), 1e-12)
    x_std = np.maximum(np.std(X_full, axis=0), 0.25 * x_rms)
    has_inv_terms = any(any(e < 0 for e in t.exponents) for t in sindy_field.terms)
    if has_inv_terms:
        base_idx = rng_amb.integers(0, M_full, size=M)
        X = X_full[base_idx] * (1.0 + 0.30 * rng_amb.uniform(-1.0, 1.0, size=(M, N)))
        tiny_mask = np.abs(X) < 1e-9 * x_rms[None, :]
        X = np.where(tiny_mask, np.where(X >= 0.0, 1.0, -1.0) * 0.25 * x_rms[None, :], X)
    else:
        X = x_mean[None, :] + x_std[None, :] * rng_amb.normal(size=(M, N))

    F_vals, J_F = sindy_field.eval_F_and_J(X)  # (M, N), (M, N, N)
    Phi_m, dPhi_m = eval_basis_and_jacobian(X, monoms)  # (M, P), (M, P, N)
    # Lie derivative of each monomial along F: (grad m_a . F) -> shape (M, P)
    F_dot_grad_m = np.einsum("mpj,mj->mp", dPhi_m, F_vals)

    # Multi-scale row and column normalization:
    x_scales = np.maximum(np.sqrt(np.mean(X ** 2, axis=0)), 1e-12)
    f_rms = np.sqrt(np.mean(F_vals ** 2, axis=0))
    f_rms_max = float(np.max(f_rms)) if f_rms.size else 0.0
    global_rate = max(float(np.max(f_rms / x_scales)) if f_rms.size else 1.0, 1e-12)
    row_scales = np.where(
        f_rms > 1e-12 * max(f_rms_max, 1.0),
        f_rms,
        np.maximum(x_scales * global_rate, 1e-12),
    )

    # Basis index b = k * P + p corresponds to E_{k, p} = m_p(x) * d/dx_k
    C_mat = np.zeros((M * N, K_basis), dtype=np.float64)
    col_scales = np.ones(K_basis, dtype=np.float64)

    for k in range(N):
        for p in range(P):
            b_idx = k * P + p
            rms_m = float(np.sqrt(np.mean(Phi_m[:, p] ** 2)))
            scale = max(rms_m / float(x_scales[k]), 1e-12)
            col_scales[b_idx] = scale

            # [E_{k,p}, F]^j(x_m) = m_p(x_m) * J_F[m, j, k] - delta_{jk} * F_dot_grad_m[m, p]
            bracket = Phi_m[:, p : p + 1] * J_F[:, :, k]  # (M, N)
            bracket[:, k] -= F_dot_grad_m[:, p]
            C_mat[:, b_idx] = ((bracket / row_scales[None, :]) / scale).reshape(M * N)

    # Use full_matrices=True so the right nullspace is never truncated when M*N < K_basis
    _, svals, Vt = np.linalg.svd(C_mat, full_matrices=True)
    svals_full = np.zeros(K_basis, dtype=np.float64)
    svals_full[: len(svals)] = svals
    s_ref = max(float(svals_full[0]), 1e-15) if K_basis > 0 else 1e-15
    null_mask = svals_full < (sym_sv_tol * s_ref)
    if not np.any(null_mask):
        return [], {}

    # Sparsify via RREF in normalized space BEFORE unscaling
    sparse_gens_norm = rref_sparsify(Vt[null_mask], tol=1e-7)
    sparse_gens = sparse_gens_norm / col_scales
    n_gens = sparse_gens.shape[0]

    # Precompute vector-field values V_a(X) and exact Jacobians J_a(X) AFTER rational snapping
    gen_V: list[np.ndarray] = []
    gen_J: list[np.ndarray] = []
    generators: list[SymmetryGenerator] = []
    max_snapped_rel_tol = max(closure_tol, 1e-3)

    for g_idx in range(n_gens):
        norm_mat = sparse_gens_norm[g_idx].reshape(N, P)
        n_max_g = max(float(np.max(np.abs(norm_mat))), 1e-15)
        active_mat = np.abs(norm_mat) > 1e-7 * n_max_g
        coeff_mat = sparse_gens[g_idx].reshape(N, P).copy()
        coeff_mat[~active_mat] = 0.0
        # Normalize each generator so its largest coefficient magnitude is 1
        max_abs = float(np.max(np.abs(coeff_mat)))
        if max_abs > 1e-12:
            coeff_mat = coeff_mat / max_abs

        coeff_snapped = np.zeros_like(coeff_mat)
        vf_ast: dict[str, ExprAST] = {}
        for k, sym_name in enumerate(dataset.symbol_names):
            ast_k, coeff_snapped[k] = _vector_field_component(
                coeff_mat[k], monoms, dataset.symbol_names, active_mat[k]
            )
            vf_ast[sym_name] = ast_k

        if float(np.max(np.abs(coeff_snapped))) <= 1e-12:
            continue

        V_a = Phi_m @ coeff_snapped.T                           # (M, N)
        if float(np.max(np.abs(V_a))) <= 1e-12:
            continue
        # Reject trivial pointwise flow symmetries L(x) = c(x) F(x) (rank([V_a(x), F(x)]) <= 1 everywhere)
        v_scaled = V_a / x_scales[None, :]
        f_scaled = F_vals / x_scales[None, :]
        f_sq = np.sum(f_scaled * f_scaled, axis=1, keepdims=True)
        v_sq = np.sum(v_scaled * v_scaled, axis=1, keepdims=True)
        if float(np.max(f_sq)) > 1e-24 and float(np.max(v_sq)) > 1e-24:
            proj = np.where(f_sq > 1e-24, np.sum(v_scaled * f_scaled, axis=1, keepdims=True) / np.maximum(f_sq, 1e-24), 0.0)
            orth_norm = float(np.linalg.norm(v_scaled - proj * f_scaled))
            v_tot_norm = float(np.linalg.norm(v_scaled))
            if v_tot_norm > 0.0 and (orth_norm / v_tot_norm) < 1e-6:
                continue
        J_a = np.einsum("kp,mpj->mkj", coeff_snapped, dPhi_m)   # (M, N, N)
        comm_a = np.einsum("mj,mkj->mk", V_a, J_F) - np.einsum("mj,mkj->mk", F_vals, J_a)
        res_inf = float(np.max(np.abs(comm_a)))
        v_rel_scale = max(float(np.max(np.abs(V_a / x_scales[None, :]))), 1.0)
        res_rel = float(np.max(np.abs(comm_a) / row_scales[None, :])) / v_rel_scale
        if not math.isfinite(res_inf) or not math.isfinite(res_rel) or res_rel > max_snapped_rel_tol:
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
        # Zero generators is a trivially closed (empty) algebra: {} — NOT a closure
        # failure. None is reserved for genuine failures (rank-deficient basis, open
        # brackets, Jacobi violation) so the two failure modes stay distinguishable.
        return generators, {}

    # Row-normalize basis_flat by x_scales so multi-scale generator components are balanced
    basis_flat = np.column_stack([(V / x_scales[None, :]).reshape(M * N) for V in gen_V])
    s_basis = np.linalg.svd(basis_flat, compute_uv=False)
    if s_basis.size < n_gens or float(s_basis[-1]) <= 1e-8 * max(float(s_basis[0]), 1e-15):
        return generators, None
    sc_dict: dict[str, ExactRational] = {}
    sc_tensor: dict[tuple[int, int, int], Fraction] = {}
    is_closed = True

    for a in range(n_gens):
        for b in range(a + 1, n_gens):
            br_ab_raw = (
                np.einsum("mj,mkj->mk", gen_V[a], gen_J[b])
                - np.einsum("mj,mkj->mk", gen_V[b], gen_J[a])
            )
            br_ab = (br_ab_raw / x_scales[None, :]).reshape(M * N)

            br_norm = float(np.linalg.norm(br_ab))
            br_rms = br_norm / math.sqrt(max(M * N, 1))
            if br_rms < 1e-10:
                continue  # Commuting pair

            f_vec, _, _, _ = np.linalg.lstsq(basis_flat, br_ab, rcond=None)
            fit_resid = float(np.linalg.norm(basis_flat @ f_vec - br_ab))
            if fit_resid > closure_tol * br_norm:
                is_closed = False
                continue

            f_snapped = np.zeros(n_gens, dtype=np.float64)
            pair_rats: list[tuple[int, ExactRational]] = []
            snap_failed = False
            for c in range(n_gens):
                if abs(f_vec[c]) > 1e-6:
                    try:
                        rat_c = ExactRational.from_float(
                            float(f_vec[c]), tol=1e-5, max_denominator=10**4, zero_tol=1e-15
                        )
                    except ValueError:
                        snap_failed = True
                        break
                    if not rat_c.is_zero():
                        pair_rats.append((c, rat_c))
                        f_snapped[c] = float(rat_c.to_fraction())
            if snap_failed:
                is_closed = False
                continue

            # Re-verify Lie closure residual strictly AFTER rational snapping
            snapped_resid = float(np.linalg.norm(basis_flat @ f_snapped - br_ab))
            if not math.isfinite(snapped_resid) or snapped_resid > closure_tol * br_norm:
                is_closed = False
                continue

            for c, rat_c in pair_rats:
                sc_dict[f"L{a + 1},L{b + 1}->L{c + 1}"] = rat_c
                frac_c = rat_c.to_fraction()
                sc_tensor[(a, b, c)] = frac_c
                sc_tensor[(b, a, c)] = -frac_c

    if is_closed and not _verify_exact_jacobi(sc_tensor, n_gens):
        is_closed = False

    return generators, (sc_dict if is_closed else None)
