"""Basis-independent semisimple ideal decomposition and Witten Z_2 parity check."""

from __future__ import annotations

import numpy as np


def _decompose_semisimple_real_ideals(
    f_ss: np.ndarray,
    K_ss: np.ndarray,
) -> list[tuple[np.ndarray, bool, int, int, int]]:
    """
    Decompose a general (compact or non-compact) real semisimple Lie algebra
    with non-degenerate Killing form K_ss into its real simple ideals in O(d^3)
    time, strictly invariant under arbitrary GL(d, R) basis changes.

    Uses a generic Cartan subalgebra h = ker(ad(x)) via complex eigendecomposition
    of ad(x) (never Euclidean eigh(K_ss)) and the basis-independent Killing inner
    product G_{ij} = alpha_i^T K_h^{-1} alpha_j on roots (merging complex-conjugate
    root pairs so complex-type real simple ideals such as so(3,1) stay intact).

    Returns list of (U_ideal, is_compact, rank, n_long_roots, n_short_roots) per
    real simple ideal, where U_ideal has orthonormal columns in f_ss coordinates.
    """
    d_ss = f_ss.shape[0]
    if d_ss < 3:
        return []

    k_scale = max(float(np.max(np.abs(K_ss))), 1e-30)
    if d_ss == 3:
        evals_3 = np.linalg.eigvalsh(0.5 * (K_ss + K_ss.T))
        is_comp = bool(np.all(evals_3 < -1e-7 * k_scale))
        return [(np.eye(3, dtype=np.float64), is_comp, 1, 2, 0)]

    ad_ss = np.transpose(f_ss, (0, 2, 1))  # ad_ss[a, c, b] = f[a, b, c] => (ad(e_a) v)_c = sum_b f[a,b,c] v_b
    rng_w = np.random.default_rng(7)
    H_cartan: np.ndarray | None = None
    K_h_inv: np.ndarray | None = None
    root_vecs: list[np.ndarray] = []
    root_eigvecs: list[np.ndarray] = []

    for _ in range(32):
        x = rng_w.normal(size=d_ss)
        A_x = np.tensordot(x, ad_ss, axes=(0, 0))  # (d_ss, d_ss) real
        evals, evecs = np.linalg.eig(A_x)
        scale = max(float(np.max(np.abs(evals))), 1.0)
        zero_mask = np.abs(evals) < 1e-7 * scale
        n_zero = int(np.sum(zero_mask))
        if n_zero == 0 or n_zero == d_ss:
            continue
        nz_idx = np.flatnonzero(~zero_mask)
        nz_evals = evals[nz_idx]
        # Require all non-zero eigenvalues to be simple (well-separated in C)
        if len(nz_evals) > 1:
            diffs = np.abs(nz_evals[:, None] - nz_evals[None, :])
            np.fill_diagonal(diffs, np.inf)
            if float(np.min(diffs)) < 1e-6 * scale:
                continue

        # Real orthonormal basis of Cartan subalgebra h = ker(A_x)
        _, s_a, Vt_a = np.linalg.svd(A_x, full_matrices=True)
        s_a_ref = max(float(s_a[0]), 1.0)
        rank_a = int(np.sum(s_a > 1e-7 * s_a_ref))
        H_cand = Vt_a[rank_a:].T  # (d_ss, r)
        if H_cand.shape[1] != n_zero:
            continue

        # Verify h is abelian and K_ss|_h is non-degenerate
        ad_h = np.einsum("pr,pij->rij", H_cand, ad_ss)  # (r, d_ss, d_ss)
        h_comm = np.einsum("rij,js->ris", ad_h, H_cand)
        if float(np.max(np.abs(h_comm))) > 1e-6 * scale:
            continue
        K_h = H_cand.T @ K_ss @ H_cand
        K_h = 0.5 * (K_h + K_h.T)
        kh_svals = np.linalg.svd(K_h, compute_uv=False)
        if kh_svals.size == 0 or float(kh_svals[-1]) < 1e-9 * max(float(kh_svals[0]), k_scale):
            continue

        # Extract simultaneous root functionals alpha_j(h_k) on each eigenvector v_j
        cand_roots: list[np.ndarray] = []
        cand_vecs: list[np.ndarray] = []
        ok_roots = True
        for idx_nz in nz_idx:
            v = evecs[:, idx_nz]
            v_norm_sq = complex(np.vdot(v, v))
            if abs(v_norm_sq) <= 1e-24:
                ok_roots = False
                break
            hv = np.einsum("kij,j->ki", ad_h, v)  # (r, d_ss)
            alpha_vec = np.einsum("i,ki->k", v.conj(), hv) / v_norm_sq  # (r,) complex
            # Verify v is a true simultaneous eigenvector of all h_k in Cartan subalgebra
            resid = hv - alpha_vec[:, None] * v[None, :]
            if float(np.max(np.abs(resid))) > 1e-5 * max(scale, float(np.max(np.abs(hv))), 1.0):
                ok_roots = False
                break
            cand_roots.append(alpha_vec)
            cand_vecs.append(v)
        if not ok_roots:
            continue

        H_cartan = H_cand
        K_h_inv = np.linalg.inv(K_h)
        root_vecs = cand_roots
        root_eigvecs = cand_vecs
        break

    if H_cartan is None or K_h_inv is None or not root_vecs:
        raise ValueError(
            f"Failed to decompose semisimple Lie algebra (dim={d_ss}) into simple ideals "
            "via basis-independent Cartan subalgebra probes."
        )

    # Basis-independent C-bilinear Killing Gram matrix on roots: G_{ij} = alpha_i^T K_h^{-1} alpha_j
    R_mat = np.stack(root_vecs, axis=0)  # (n_roots, r) complex
    G_mat = (R_mat @ K_h_inv) @ R_mat.T  # (n_roots, n_roots) complex
    g_scale = max(float(np.max(np.abs(G_mat))), 1.0)
    r_norms = np.linalg.norm(R_mat, axis=1)
    n_roots = len(root_vecs)

    # Connected components under non-zero Killing inner product OR complex conjugation
    # (linking alpha and conj(alpha) keeps complex-type real simple ideals intact).
    visited = np.zeros(n_roots, dtype=bool)
    ideals: list[tuple[np.ndarray, bool, int, int, int]] = []
    for start in range(n_roots):
        if visited[start]:
            continue
        comp: list[int] = []
        queue = [start]
        visited[start] = True
        while queue:
            cur = queue.pop()
            comp.append(cur)
            conj_diffs = np.linalg.norm(R_mat - R_mat[cur].conj()[None, :], axis=1)
            conj_tol = 1e-5 * np.maximum(r_norms, max(float(r_norms[cur]), 1.0))
            nbrs = np.flatnonzero(
                (~visited) & ((np.abs(G_mat[cur]) > 1e-7 * g_scale) | (conj_diffs < conj_tol))
            )
            for nb in nbrs:
                visited[int(nb)] = True
                queue.append(int(nb))

        # Span of real simple ideal = Re/Im of root vectors and Killing-dual coroots H K_h^{-1} alpha
        vecs: list[np.ndarray] = []
        for idx_c in comp:
            coroot = H_cartan @ (K_h_inv @ root_vecs[idx_c])
            vecs.append(coroot.real)
            vecs.append(coroot.imag)
            v = root_eigvecs[idx_c]
            vecs.append(v.real)
            vecs.append(v.imag)
        M_comp = np.column_stack(vecs)
        U_c, s_c, _ = np.linalg.svd(M_comp, full_matrices=False)
        s_c_ref = max(float(s_c[0]), 1.0)
        dim_m = int(np.sum(s_c > 1e-7 * s_c_ref))
        if dim_m <= 0:
            raise ValueError(f"Degenerate simple ideal detected during Cartan decomposition (dim={dim_m}).")
        U_ideal = U_c[:, :dim_m]

        # Test compactness via basis-independent Sylvester signature of K_ss restricted to ideal
        K_ideal = U_ideal.T @ K_ss @ U_ideal
        K_ideal = 0.5 * (K_ideal + K_ideal.T)
        ki_evals = np.linalg.eigvalsh(K_ideal)
        is_compact = bool(np.all(ki_evals < -1e-7 * k_scale))

        # Ideal rank & root-length counts (for compact ideals, G_{cc} = alpha^T K_h^{-1} alpha > 0 real)
        R_comp = R_mat[comp]
        s_rk = np.linalg.svd(R_comp, compute_uv=False)
        rk_ideal = int(np.sum(s_rk > 1e-6 * max(float(s_rk[0]), 1.0))) if s_rk.size else 0
        if rk_ideal <= 0:
            raise ValueError(
                f"Degenerate simple ideal detected during Cartan decomposition (dim={dim_m}, rank={rk_ideal})."
            )
        if is_compact:
            comp_norms_sq = np.array([float(np.real(G_mat[idx_c, idx_c])) for idx_c in comp], dtype=np.float64)
            max_nsq = max(float(np.max(comp_norms_sq)), 1e-30)
            n_long = int(np.sum(comp_norms_sq > 0.75 * max_nsq))
            n_short = len(comp) - n_long
        else:
            n_long, n_short = len(comp), 0

        ideals.append((U_ideal, is_compact, rk_ideal, n_long, n_short))

    total_ideal_dim = sum(int(q_id.shape[1]) for q_id, _, _, _, _ in ideals)
    if total_ideal_dim != d_ss:
        raise ValueError(
            f"Incomplete semisimple ideal decomposition: sum of ideal dims {total_ideal_dim} != {d_ss}."
        )
    return ideals


def _decompose_compact_semisimple_ideals(
    f_ss: np.ndarray,
) -> list[tuple[np.ndarray, int, int, int]]:
    """Backwards-compatible wrapper returning compact simple ideals of a semisimple f_ss."""
    d_ss = f_ss.shape[0]
    if d_ss < 3:
        return []
    K_ss = np.einsum("psr,qrs->pq", f_ss, f_ss)
    K_ss = 0.5 * (K_ss + K_ss.T)
    try:
        ideals = _decompose_semisimple_real_ideals(f_ss, K_ss)
    except ValueError as exc:
        raise ValueError(
            f"Failed to decompose compact semisimple algebra (dim={d_ss}): {exc}"
        ) from exc
    return [(u_id, rk, nl, ns) for u_id, is_comp, rk, nl, ns in ideals if is_comp]


def _lift_ideal_modulo_radical(
    E_init: np.ndarray,
    f_der: np.ndarray,
    f_ideal: np.ndarray,
    Q_rad: np.ndarray,
) -> np.ndarray:
    """
    Lift a simple ideal basis E_init (r_der, d_I) from g_der / rad(K_der) into an
    exact subalgebra of g_der via iterative Whitehead 1-coboundary correction along
    the nilpotent radical Q_rad (r_der, d_rad).
    """
    d_I = int(E_init.shape[1])
    d_rad = int(Q_rad.shape[1])
    if d_rad == 0:
        return E_init

    E = E_init.copy()
    f_scale = max(float(np.max(np.abs(f_der))), float(np.max(np.abs(f_ideal))), 1.0)
    pairs = [(p, q) for p in range(d_I) for q in range(p + 1, d_I)]
    n_pairs = len(pairs)

    for _ in range(d_rad + 2):
        # Compute bracket defect D[p, q] = [E_p, E_q] - sum_r f_ideal[p, q, r] E_r in g_der
        br = np.einsum("ap,bq,abc->pqc", E, E, f_der, optimize=True)
        target = np.einsum("pqr,cr->pqc", f_ideal, E, optimize=True)
        defect = br - target  # (d_I, d_I, r_der)
        max_def = float(np.max(np.abs(defect)))
        if max_def <= 1e-10 * f_scale:
            return E

        # Linearized coboundary in Q_rad coordinates:
        #   Q_rad^T ([E_p, Q_rad X_q] - [E_q, Q_rad X_p] - sum_r f_ideal[p,q,r] Q_rad X_r) = -Q_rad^T defect[p,q]
        # Unknown vector x has shape (d_I, d_rad) flattened.
        ad_on_rad = np.einsum("ap,bu,abc,cv->pvu", E, Q_rad, f_der, Q_rad, optimize=True)  # (d_I, d_rad, d_rad)
        A_sys = np.zeros((n_pairs * d_rad, d_I * d_rad), dtype=np.float64)
        b_sys = np.zeros((n_pairs * d_rad,), dtype=np.float64)
        eye_rad = np.eye(d_rad, dtype=np.float64)
        for row_idx, (p, q) in enumerate(pairs):
            r0, r1 = row_idx * d_rad, (row_idx + 1) * d_rad
            A_sys[r0:r1, q * d_rad : (q + 1) * d_rad] += ad_on_rad[p]
            A_sys[r0:r1, p * d_rad : (p + 1) * d_rad] -= ad_on_rad[q]
            for r in range(d_I):
                c_pqr = float(f_ideal[p, q, r])
                if abs(c_pqr) > 1e-14:
                    A_sys[r0:r1, r * d_rad : (r + 1) * d_rad] -= c_pqr * eye_rad
            b_sys[r0:r1] = -(Q_rad.T @ defect[p, q])

        sol, _, _, _ = np.linalg.lstsq(A_sys, b_sys, rcond=None)
        X = sol.reshape(d_I, d_rad)
        E = E + Q_rad @ X.T

    br_f = np.einsum("ap,bq,abc->pqc", E, E, f_der, optimize=True)
    target_f = np.einsum("pqr,cr->pqc", f_ideal, E, optimize=True)
    if float(np.max(np.abs(br_f - target_f))) > 1e-6 * f_scale:
        raise ValueError(
            "Failed to lift compact simple ideal cleanly modulo radical(K_der); "
            "refusing fail-open Witten Z_2 check."
        )
    return E


def _compute_witten_su2_parity(
    rho_np: np.ndarray,
    f_np: np.ndarray,
    is_unitary: bool,
) -> int:
    """
    Detect non-perturbative 4D Witten Z_2 global anomaly (pi_4(Sp(2n)) = Z_2):
    returns 1 if any compact Sp(2n) simple ideal (A_1 = SU(2), B_2 = Sp(4),
    or C_n = Sp(2n)) of the gauge algebra has odd 2*T(R) (mod 2), and 0 otherwise.

    Projects onto the semisimple quotient [g, g] / rad(K_der), decomposes all real
    simple ideals basis-independently via complex Cartan root spaces and Killing
    form signatures, lifts each compact ideal cleanly back into [g, g], and checks
    the similarity-invariant Dynkin index 2*T(R) = 2*h^vee * (-sum_a Tr(rho(e_a)^2)) / d_I.
    """
    _ = is_unitary
    d = f_np.shape[0]
    if d < 3:
        return 0

    # 1. Project onto derived subalgebra [g, g] = im(M_br) to remove central abelian factors
    M_br = f_np.reshape(d * d, d).T  # (d, d^2)
    U_der, s_der, _ = np.linalg.svd(M_br, full_matrices=False)
    if s_der.size == 0 or float(s_der[0]) <= 1e-12:
        return 0
    r_der = int(np.sum(s_der > 1e-9 * float(s_der[0])))
    if r_der < 3:
        return 0
    Q_der = U_der[:, :r_der]  # (d, r_der)
    f_der = np.einsum("ap,bq,abc,cr->pqr", Q_der, Q_der, f_np, Q_der, optimize=True)

    # 2. Isolate semisimple quotient g_ss = [g, g] / ker(K_der) (Cartan's criterion: rad([g, g]) = ker(K_der))
    K_der = np.einsum("psr,qrs->pq", f_der, f_der)
    K_der = 0.5 * (K_der + K_der.T)
    U_k, s_k, _ = np.linalg.svd(K_der, full_matrices=True)
    k_scale = max(float(s_k[0]), 1e-30) if s_k.size else 1e-30
    d_ss = int(np.sum(s_k > 1e-8 * k_scale))
    if d_ss < 3:
        return 0

    Q_ss = U_k[:, :d_ss]  # (r_der, d_ss) complement of rad(K_der)
    Q_rad = U_k[:, d_ss:]  # (r_der, d_rad) basis of rad(K_der)
    f_ss = np.einsum("ap,bq,abc,cr->pqr", Q_ss, Q_ss, f_der, Q_ss, optimize=True)
    K_ss = Q_ss.T @ K_der @ Q_ss
    K_ss = 0.5 * (K_ss + K_ss.T)

    # 3. Basis-independent decomposition into real simple ideals (compact & non-compact)
    ideals = _decompose_semisimple_real_ideals(f_ss, K_ss)

    for U_ideal, is_compact, rk_ideal, n_long, n_short in ideals:
        if not is_compact:
            continue
        d_I = int(U_ideal.shape[1])
        # Identify compact Sp(2n) simple ideals (A_1: d=3, B_2=C_2: d=10, C_n (n>=3): d=n(2n+1), n_long=2n < n_short)
        if d_I == 3:
            h_vee = 2
        elif d_I == 10:
            h_vee = 3
        elif (
            rk_ideal >= 3
            and d_I == rk_ideal * (2 * rk_ideal + 1)
            and n_long == 2 * rk_ideal
            and n_short == 2 * rk_ideal * (rk_ideal - 1)
        ):
            h_vee = rk_ideal + 1
        else:
            continue

        # Build Killing-orthonormal basis of this compact ideal: g_{ab} = -K_{ab} = delta_{ab}
        K_ideal = U_ideal.T @ K_ss @ U_ideal
        K_ideal = 0.5 * (K_ideal + K_ideal.T)
        ki_evals, ki_evecs = np.linalg.eigh(K_ideal)
        B_ideal_ss = (U_ideal @ ki_evecs) / np.sqrt(-ki_evals)[None, :]  # (d_ss, d_I)
        P_ideal_ss = np.sqrt(-ki_evals)[:, None] * (U_ideal @ ki_evecs).T  # (d_I, d_ss)
        f_ideal = np.einsum("ap,bq,abc,rc->pqr", B_ideal_ss, B_ideal_ss, f_ss, P_ideal_ss, optimize=True)

        # Lift cleanly into [g, g] modulo rad(K_der), then into original generator coordinates
        B_ideal_der = _lift_ideal_modulo_radical(Q_ss @ B_ideal_ss, f_der, f_ideal, Q_rad)
        B_ideal_orig = Q_der @ B_ideal_der  # (d, d_I)

        # Similarity-invariant Dynkin index: 2*T(R) = 2*h^vee * (-sum_a Tr(rho(e_a)^2)) / d_I
        rho_ideal = np.einsum("ap,aij->pij", B_ideal_orig, rho_np)  # (d_I, D_s, D_s)
        tr_sq_sum = complex(np.einsum("kij,kji->", rho_ideal, rho_ideal))
        if abs(tr_sq_sum.imag) > 1e-4 * max(1.0, abs(tr_sq_sum.real)):
            raise ValueError(
                f"Non-real quadratic trace sum ({tr_sq_sum}) on compact Sp ideal "
                f"(dim={d_I}, rank={rk_ideal}); refusing fail-open Witten Z_2 check."
            )
        two_t_val = 2.0 * float(h_vee) * (-tr_sq_sum.real) / float(d_I)
        two_t_int = round(two_t_val)
        if two_t_val < -1e-3 or abs(two_t_val - two_t_int) >= 1e-3 * max(1.0, abs(two_t_val)):
            raise ValueError(
                f"Non-integer Dynkin index 2*T(R)={two_t_val:.6g} on compact Sp ideal "
                f"(dim={d_I}, rank={rk_ideal}); refusing fail-open Witten Z_2 check."
            )
        if two_t_int % 2 == 1:
            return 1
    return 0
