"""Compact semisimple ideal decomposition and Witten SU(2) parity check."""

from __future__ import annotations

import numpy as np


def _decompose_compact_semisimple_ideals(
    f_ss: np.ndarray,
) -> list[tuple[np.ndarray, int, int, int]]:
    """
    Decompose a compact semisimple Lie algebra (in a Killing-orthonormal basis)
    into its simple ideals in O(d_ss^3) time via a generic Cartan subalgebra
    and connected components of the root non-orthogonality graph.

    Returns list of (Q_ideal, rank, n_long_roots, n_short_roots) per simple ideal.
    """
    d_ss = f_ss.shape[0]
    if d_ss < 3:
        return []
    if d_ss == 3:
        return [(np.eye(3, dtype=np.float64), 1, 2, 0)]

    ad_ss = np.transpose(f_ss, (0, 2, 1))  # (d_ss, d_ss, d_ss), real skew-symmetric
    rng_w = np.random.default_rng(7)
    H_cartan: np.ndarray | None = None
    root_vecs: list[np.ndarray] = []
    root_eigvecs: list[np.ndarray] = []

    for _ in range(24):
        x = rng_w.normal(size=d_ss)
        A_x = np.tensordot(x, ad_ss, axes=(0, 0))
        H_x = 0.5j * (A_x - A_x.T)
        evals, evecs = np.linalg.eigh(H_x)
        scale = max(float(np.max(np.abs(evals))), 1.0)
        zero_mask = np.abs(evals) < 1e-7 * scale
        n_zero = int(np.sum(zero_mask))
        if n_zero == 0 or n_zero == d_ss:
            continue
        nz_idx = np.flatnonzero(~zero_mask)
        nz_evals = evals[nz_idx]
        if len(nz_evals) > 1 and float(np.min(np.diff(nz_evals))) < 1e-6 * scale:
            continue
        _, s_a, Vt_a = np.linalg.svd(A_x, full_matrices=True)
        s_a_ref = max(float(s_a[0]), 1.0)
        rank_a = int(np.sum(s_a > 1e-7 * s_a_ref))
        H_cand = Vt_a[rank_a:].T  # (d_ss, r) real orthonormal Cartan basis
        if H_cand.shape[1] != n_zero:
            continue
        ad_h = np.einsum("pr,pij->rij", H_cand, ad_ss)  # (r, d_ss, d_ss)
        h_comm = np.einsum("rij,js->ris", ad_h, H_cand)
        if float(np.max(np.abs(h_comm))) > 1e-6 * scale:
            continue
        H_cartan = H_cand
        root_vecs = []
        root_eigvecs = []
        for idx_nz in nz_idx:
            v = evecs[:, idx_nz]
            alpha_vec = np.real(np.einsum("i,kij,j->k", v.conj(), 1.0j * ad_h, v, optimize=True))
            root_vecs.append(alpha_vec)
            root_eigvecs.append(v)
        break

    if H_cartan is None or not root_vecs:
        raise ValueError(
            f"Failed to decompose compact semisimple algebra (dim={d_ss}) into simple ideals "
            "via Cartan subalgebra probes."
        )

    R_mat = np.stack(root_vecs, axis=0)
    dots = R_mat @ R_mat.T
    r_scale = max(float(np.max(np.abs(dots))), 1.0)
    n_roots = len(root_vecs)
    visited = np.zeros(n_roots, dtype=bool)
    ideals: list[tuple[np.ndarray, int, int, int]] = []
    for start in range(n_roots):
        if visited[start]:
            continue
        comp: list[int] = []
        queue = [start]
        visited[start] = True
        while queue:
            cur = queue.pop()
            comp.append(cur)
            nbrs = np.flatnonzero((~visited) & (np.abs(dots[cur]) > 1e-7 * r_scale))
            for nb in nbrs:
                visited[int(nb)] = True
                queue.append(int(nb))
        vecs: list[np.ndarray] = []
        comp_norms_sq = np.array([float(dots[idx_c, idx_c]) for idx_c in comp], dtype=np.float64)
        max_nsq = float(np.max(comp_norms_sq))
        n_long = int(np.sum(comp_norms_sq > 0.75 * max_nsq))
        n_short = len(comp) - n_long
        # Ideal rank = rank of spanned root vectors in Cartan space
        R_comp = R_mat[comp]
        s_rk = np.linalg.svd(R_comp, compute_uv=False)
        rk_ideal = int(np.sum(s_rk > 1e-6 * max(float(s_rk[0]), 1.0))) if s_rk.size else 0

        for idx_c in comp:
            vecs.append(H_cartan @ root_vecs[idx_c])
            v = root_eigvecs[idx_c]
            vecs.append(v.real)
            vecs.append(v.imag)
        M_comp = np.column_stack(vecs)
        U_c, s_c, _ = np.linalg.svd(M_comp, full_matrices=False)
        s_c_ref = max(float(s_c[0]), 1.0)
        dim_m = int(np.sum(s_c > 1e-7 * s_c_ref))
        if rk_ideal <= 0 or dim_m <= 0:
            raise ValueError(
                f"Degenerate compact simple ideal detected during Cartan decomposition "
                f"(dim={dim_m}, rank={rk_ideal})."
            )
        ideals.append((U_c[:, :dim_m], rk_ideal, n_long, n_short))
    total_ideal_dim = sum(int(q_id.shape[1]) for q_id, _, _, _ in ideals)
    if total_ideal_dim != d_ss:
        raise ValueError(
            f"Incomplete compact semisimple ideal decomposition: sum of ideal dims "
            f"{total_ideal_dim} != {d_ss}."
        )
    return ideals

def _compute_witten_su2_parity(
    rho_np: np.ndarray,
    f_np: np.ndarray,
    is_unitary: bool,
) -> int:
    """
    Detect non-perturbative 4D Witten Z_2 global anomaly (pi_4(Sp(2n)) = Z_2):
    returns 1 if any compact Sp(2n) simple ideal (A_1 = SU(2), B_2 = Sp(4),
    or C_n = Sp(2n)) of the gauge algebra has odd 2*T(R) (mod 2), and 0 otherwise.

    Uses exact compact-ideal isolation (V_- cap ker(ad(V_+))) and similarity-invariant
    trace ratio 2*T(R) = 2*h^vee * (-sum_a Tr(rho(e_a)^2)) / d_I, so boosted compact
    factors inside non-compact Cl(p, q) are handled accurately even when is_unitary=False.
    """
    _ = is_unitary
    d = f_np.shape[0]
    if d < 3:
        return 0

    # Project strictly onto the derived subalgebra [g, g] = im(M_br) first so central
    # U(1) generators can never contaminate semisimple Killing eigenvectors on
    # non-orthogonal reductive bases (e.g. e_1 = T_1 + c*Z).
    M_br = f_np.reshape(d * d, d).T  # (d, d^2), columns are [e_a, e_b] in e_c basis
    U_der, s_der, _ = np.linalg.svd(M_br, full_matrices=False)
    if s_der.size == 0 or float(s_der[0]) <= 1e-12:
        return 0
    r_der = int(np.sum(s_der > 1e-9 * float(s_der[0])))
    if r_der < 3:
        return 0
    Q_der = U_der[:, :r_der]  # (d, r_der) orthonormal columns spanning [g, g]
    f_der = np.einsum("ap,bq,abc,cr->pqr", Q_der, Q_der, f_np, Q_der, optimize=True)

    # Killing form strictly inside [g, g]: K_{pq} = Tr(ad(q_p) ad(q_q))
    K_der = np.einsum("psr,qrs->pq", f_der, f_der)
    K_der = 0.5 * (K_der + K_der.T)
    k_evals, k_evecs = np.linalg.eigh(K_der)
    k_scale = max(float(np.max(np.abs(k_evals))), 1e-30)
    # Compact semisimple part has strictly negative Killing eigenvalues
    neg_idx = np.flatnonzero(k_evals < -1e-7 * k_scale)
    pos_idx = np.flatnonzero(k_evals > 1e-7 * k_scale)
    if len(neg_idx) < 3:
        return 0

    V_neg = k_evecs[:, neg_idx]  # (r_der, n_neg)
    if len(pos_idx) > 0:
        # Isolate compact simple ideals: {x in V_- : [x, V_+] = 0} excludes compact subalgebras
        # of non-compact simple factors (such as so(3) inside so(3,1)).
        V_pos = k_evecs[:, pos_idx]  # (r_der, n_pos)
        comm_np = np.einsum("ap,bq,abc->qcp", V_neg, V_pos, f_der, optimize=True)
        M_cent = comm_np.reshape(len(pos_idx) * r_der, len(neg_idx))
        _, s_cent, Vt_cent = np.linalg.svd(M_cent, full_matrices=True)
        s_c_ref = max(float(s_cent[0]), 1.0) if s_cent.size else 1.0
        rk_cent = int(np.sum(s_cent > 1e-7 * s_c_ref))
        if len(neg_idx) - rk_cent < 3:
            return 0
        Q_comp = V_neg @ Vt_cent[rk_cent:].T  # (r_der, d_ss)
        K_comp = Q_comp.T @ K_der @ Q_comp
        K_comp = 0.5 * (K_comp + K_comp.T)
        kc_evals, kc_evecs = np.linalg.eigh(K_comp)
        kc_neg = np.flatnonzero(kc_evals < -1e-7 * k_scale)
        if len(kc_neg) < 3:
            return 0
        B_der_ss = (Q_comp @ kc_evecs[:, kc_neg]) / np.sqrt(-kc_evals[kc_neg])[None, :]
        P_der_ss = np.sqrt(-kc_evals[kc_neg])[:, None] * (Q_comp @ kc_evecs[:, kc_neg]).T
    else:
        B_der_ss = V_neg / np.sqrt(-k_evals[neg_idx])[None, :]  # (r_der, d_ss)
        P_der_ss = np.sqrt(-k_evals[neg_idx])[:, None] * V_neg.T  # (d_ss, r_der)

    # Transform to Killing-orthonormal basis of the compact semisimple ideal: g_{ab} = -K_{ab} = delta_{ab}
    B_ss = Q_der @ B_der_ss  # (d, d_ss) in original generator coordinates

    # Structure constants in orthonormal semisimple basis: f_ss[p, q, r]
    f_ss = np.einsum("ap,bq,abc,rc->pqr", B_der_ss, B_der_ss, f_der, P_der_ss, optimize=True)
    ideals = _decompose_compact_semisimple_ideals(f_ss)

    # Lift original spinor generators into Killing-orthonormal semisimple generators
    rho_ss = np.einsum("ap,aij->pij", B_ss, rho_np)  # (d_ss, D_s, D_s)

    for Q_ideal, rk_ideal, n_long, n_short in ideals:
        d_I = int(Q_ideal.shape[1])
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

        # Similarity-invariant Dynkin index: 2*T(R) = 2*h^vee * (-sum_a Tr(rho(e_a)^2)) / d_I
        rho_ideal = np.einsum("pk,pij->kij", Q_ideal, rho_ss)  # (d_I, D_s, D_s)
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

