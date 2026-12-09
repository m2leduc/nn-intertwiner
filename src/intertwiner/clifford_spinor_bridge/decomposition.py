from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import torch

from intertwiner.blackboard_ast import (
    ExactRational,
)
from intertwiner.clifford_bridge_proposer import (
    CommutingCheck,
)

from .spinor_rep import CliffordSpinorRepresentation, IrrepReality, SpinorSector

# =============================================================================
# 3. Schur Commutant Irrep Decomposition, Chirality & All-Channel Anomaly Engine
# =============================================================================

@dataclass(frozen=True)
class SpinorIrrepComponent:
    index: int
    dim: int
    reality: IrrepReality
    is_schur_irreducible: bool
    central_u1_charges: dict[str, ExactRational]
    quadratic_trace_norm: float
    conjugate_partner_index: int | None  # Another component V_j ~= V_i^* if present

@dataclass(frozen=True)
class SpinorEmbeddingReport:
    signature: tuple[int, int, int]
    sector: SpinorSector
    sector_dim: int
    homomorphism_err: float
    weyl_commutator_err: float
    is_unitary_compact: bool
    irrep_components: tuple[SpinorIrrepComponent, ...]
    irrep_dims_sorted: tuple[int, ...]
    is_net_chiral: bool
    anomaly_grav_max: float
    anomaly_cubic_max: float
    is_anomaly_free: bool
    checks: tuple[CommutingCheck, ...]
    witten_su2_parity: int = 0
    schur_completeness_ok: bool = True

@dataclass(frozen=True)
class SpinorDecompositionResult:
    is_unitary_compact: bool
    irrep_components: tuple[SpinorIrrepComponent, ...]
    irrep_dims_sorted: tuple[int, ...]
    is_net_chiral: bool
    anomaly_grav_max: float
    anomaly_cubic_max: float
    witten_su2_parity: int
    is_anomaly_free: bool
    grav_tol: float
    cubic_tol: float
    schur_completeness_ok: bool
    schur_invariance_err: float

def _snap_rational_clean(val: float, tol: float = 1e-5, max_den: int = 120) -> ExactRational:
    if abs(val) < 1e-9:
        return ExactRational(p=0, q=1)
    try:
        return ExactRational.from_float(val, tol=tol, max_denominator=max_den)
    except ValueError:
        return ExactRational.from_fraction(Fraction(val).limit_denominator(10**4))

def _commutant_nullspace(
    reps: np.ndarray, *, eig_tol: float = 1e-10
) -> np.ndarray:
    """
    Compute an orthonormal basis of End_g(V) = {X : X rho_a - rho_a X = 0}
    using the exact Hermitian Gram matrix G = sum_a M_a^H M_a in row-major order.
    Returns shape (k_comm, d_s, d_s).
    """
    d_gen, d_s, _ = reps.shape
    I_s = np.eye(d_s, dtype=np.complex128)
    n_sq = d_s * d_s
    G = np.zeros((n_sq, n_sq), dtype=np.complex128)
    for a in range(d_gen):
        # Row-major: vec(X rho - rho X) = (I (x) rho^T - rho (x) I) vec(X)
        M_a = np.kron(I_s, reps[a].T) - np.kron(reps[a], I_s)
        G += M_a.conj().T @ M_a

    evals, evecs = np.linalg.eigh(G)
    scale = max(float(evals[-1]), 1.0)
    null_idx = np.flatnonzero(evals < eig_tol * scale)
    return np.stack([evecs[:, idx].reshape(d_s, d_s) for idx in null_idx], axis=0)

def _intertwiner_conjugate_nullspace(
    rho_1: np.ndarray, rho_2: np.ndarray, *, eig_tol: float = 1e-10
) -> np.ndarray:
    """
    Solve rho_2(L_a) J - J rho_1(L_a)^* = 0 for J of shape (d_2, d_1).
    Row-major: (rho_2 (x) I_{d1} - I_{d2} (x) rho_1^H) vec(J) = 0.
    """
    d_gen, d1, _ = rho_1.shape
    _, d2, _ = rho_2.shape
    if d1 != d2:
        return np.zeros((0, d2, d1), dtype=np.complex128)
    I_d = np.eye(d1, dtype=np.complex128)
    n_sq = d1 * d1
    G = np.zeros((n_sq, n_sq), dtype=np.complex128)
    for a in range(d_gen):
        M_a = np.kron(rho_2[a], I_d) - np.kron(I_d, rho_1[a].conj().T)
        G += M_a.conj().T @ M_a

    evals, evecs = np.linalg.eigh(G)
    scale = max(float(evals[-1]), 1.0)
    null_idx = np.flatnonzero(evals < eig_tol * scale)
    if len(null_idx) == 0:
        return np.zeros((0, d1, d1), dtype=np.complex128)
    return np.stack([evecs[:, idx].reshape(d1, d1) for idx in null_idx], axis=0)

def _classify_irrep_reality(rho_sub: np.ndarray) -> IrrepReality:
    """Exact Frobenius-Schur classification via J rho^* = rho J and sign of J J^*."""
    null_J = _intertwiner_conjugate_nullspace(rho_sub, rho_sub)
    if null_J.shape[0] == 0:
        return "complex_chiral"
    # Pick first invertible J in nullspace (for an irrep dim == 1)
    J = null_J[0]
    if np.linalg.matrix_rank(J) < rho_sub.shape[1]:
        return "complex_chiral"
    JJstar = J @ J.conj()
    # By Schur's lemma, J J^* = c * I with real nonzero c
    c_real = float(np.real(np.trace(JJstar)) / rho_sub.shape[1])
    return "real" if c_real > 0 else "pseudoreal"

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
        return [(np.eye(d_ss, dtype=np.float64), 0, 0, 0)]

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
        ideals.append((U_c[:, :dim_m], rk_ideal, n_long, n_short))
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
            continue
        two_t_val = 2.0 * float(h_vee) * (-tr_sq_sum.real) / float(d_I)
        two_t_int = round(two_t_val)
        if abs(two_t_val - two_t_int) < 1e-3 * max(1.0, abs(two_t_val)) and (two_t_int % 2 == 1):
            return 1
    return 0


def decompose_and_analyze_spinor_rep(
    rho_sec_t: torch.Tensor,
    generator_names: Sequence[str],
    f_np: np.ndarray,
    *,
    tol: float = 1e-7,
    seed: int = 123,
) -> SpinorDecompositionResult:
    """
    Shared Schur-commutant irrep decomposition, central U(1) extraction,
    basis-invariant Casimir trace norm, and local + Witten SU(2) global anomaly
    analyzer for a spinor representation rho: g -> End(S).
    """
    rng = np.random.default_rng(seed)
    d = len(generator_names)
    D_s = int(rho_sec_t.shape[1])
    rho_np = rho_sec_t.detach().cpu().numpy()

    if d == 0:
        empty_comps = tuple(
            SpinorIrrepComponent(i, 1, "real", True, {}, 0.0, None) for i in range(D_s)
        )
        return SpinorDecompositionResult(
            is_unitary_compact=True,
            irrep_components=empty_comps,
            irrep_dims_sorted=tuple(1 for _ in range(D_s)),
            is_net_chiral=False,
            anomaly_grav_max=0.0,
            anomaly_cubic_max=0.0,
            witten_su2_parity=0,
            is_anomaly_free=True,
            grav_tol=tol,
            cubic_tol=tol,
            schur_completeness_ok=True,
            schur_invariance_err=0.0,
        )

    unitary_err = float(np.max(np.abs(rho_np + rho_np.conj().transpose(0, 2, 1))))
    is_unitary = unitary_err < 1e-8

    # 1. Vectorized 4D local anomaly traces on Hermitian T_a = -i * rho(L_a)
    T_t = -1.0j * rho_sec_t  # (d, D_s, D_s)
    t_norm = max(float(torch.max(torch.linalg.norm(T_t, ord="fro", dim=(-2, -1))).item()), 1.0)
    grav_tol = tol * t_norm
    cubic_tol = tol * (t_norm**3)

    grav_traces = torch.einsum("aii->a", T_t)
    anom_grav_max = float(torch.max(torch.abs(grav_traces)).item())

    AB = torch.einsum("aij,bjk->abik", T_t, T_t)
    D_raw = torch.einsum("abik,cki->abc", AB, T_t)
    D_sym = D_raw + D_raw.transpose(1, 2)
    anom_cubic_max = float(torch.max(torch.abs(D_sym)).item())

    witten_parity = _compute_witten_su2_parity(rho_np, f_np, is_unitary)
    is_anom_free = (anom_grav_max < grav_tol) and (anom_cubic_max < cubic_tol) and (witten_parity == 0)

    # 2. Basis-independent center detection: solve sum_b f^c_{a b} c_b = 0 for all a, c
    basis_central_indices = [a for a in range(d) if float(np.max(np.abs(f_np[a]))) < 1e-12]
    central_ops: list[tuple[str, np.ndarray]] = []
    for a in basis_central_indices:
        vec = np.zeros(d, dtype=np.float64)
        vec[a] = 1.0
        central_ops.append((generator_names[a], vec))

    M_center = np.transpose(f_np, (0, 2, 1)).reshape(d * d, d)  # (d^2, d)
    _, s_c, Vt_c = np.linalg.svd(M_center, full_matrices=True)
    s_c_ref = max(float(s_c[0]), 1.0) if s_c.size > 0 else 1.0
    rank_c = int(np.sum(s_c > 1e-10 * s_c_ref))
    center_basis = Vt_c[rank_c:]  # (dim_center, d)
    if center_basis.shape[0] > len(basis_central_indices):
        # Project out already-captured basis-aligned central vectors
        rem_vecs: list[np.ndarray] = []
        existing = np.stack([v for _, v in central_ops], axis=0) if central_ops else np.zeros((0, d))
        for row in center_basis:
            v = row.copy()
            if existing.shape[0] > 0:
                v = v - existing.T @ (existing @ v)
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-9:
                v = v / nrm
                rem_vecs.append(v)
                existing = np.vstack([existing, v[None, :]]) if existing.shape[0] > 0 else v[None, :]
        for idx_u, v in enumerate(rem_vecs):
            central_ops.append((f"U1_center_{idx_u}", v))

    # Precompute basis-invariant representation Gram pseudoinverse G_{ab} = Tr(rho_a^H rho_b)
    G_rep = np.einsum("aij,bij->ab", rho_np.conj(), rho_np)
    G_rep_pinv = np.linalg.pinv(G_rep, rcond=1e-10)

    # 3. Decompose S_chi into irreducible submodules via Schur commutant
    comm_basis = _commutant_nullspace(rho_np, eig_tol=1e-10)
    subspaces: list[np.ndarray] = []  # Orthonormal columns P_i of shape (D_s, dim_i)

    if comm_basis.shape[0] <= 1:
        subspaces = [np.eye(D_s, dtype=np.complex128)]
    else:
        if is_unitary:
            weights = rng.normal(size=comm_basis.shape[0]) + 1.0j * rng.normal(size=comm_basis.shape[0])
            X_rand = np.tensordot(weights, comm_basis, axes=(0, 0))
            H_comm = 0.5 * (X_rand + X_rand.conj().T)
            evals, evecs = np.linalg.eigh(H_comm)
            spread = max(float(evals[-1] - evals[0]), 1.0)
            cluster_tol = 1e-7 * spread
            start = 0
            while start < D_s:
                end = start
                while end + 1 < D_s and abs(evals[end + 1] - evals[start]) < cluster_tol:
                    end += 1
                subspaces.append(evecs[:, start : end + 1])
                start = end + 1
        else:
            weights = rng.normal(size=comm_basis.shape[0]) + 1.0j * rng.normal(size=comm_basis.shape[0])
            C_rand = np.tensordot(weights, comm_basis, axes=(0, 0))
            evals, evecs = np.linalg.eig(C_rand)
            used = np.zeros(D_s, dtype=bool)
            spread = max(float(np.max(np.abs(evals))), 1.0)
            for i in range(D_s):
                if used[i]:
                    continue
                grp = [j for j in range(D_s) if (not used[j]) and abs(evals[j] - evals[i]) < 1e-7 * spread]
                for j in grp:
                    used[j] = True
                Q, _ = np.linalg.qr(evecs[:, grp])
                subspaces.append(Q)

    # Verify Schur decomposition completeness (sum d_i == D_s) and subspace invariance
    total_dim = sum(int(P_i.shape[1]) for P_i in subspaces)
    rho_scale = max(float(np.max(np.abs(rho_np))), 1.0)
    max_inv_err = 0.0
    for P_i in subspaces:
        proj = P_i @ P_i.conj().T
        I_full = np.eye(D_s, dtype=np.complex128)
        leak = np.einsum("ij,ajk,kl->ail", I_full - proj, rho_np, P_i, optimize=True)
        max_inv_err = max(max_inv_err, float(np.max(np.abs(leak))))
    schur_complete = (total_dim == D_s) and (max_inv_err < 1e-6 * rho_scale)
    if not schur_complete:
        # Fall back to unsplit space if non-unitary eigendecomposition was defective
        subspaces = [np.eye(D_s, dtype=np.complex128)]
        max_inv_err = 0.0

    # 4. Characterize each irreducible submodule
    sub_reps: list[np.ndarray] = []
    raw_meta: list[tuple[int, IrrepReality, bool, dict[str, ExactRational], float]] = []
    central_names = [name for name, _ in central_ops]

    for P_i in subspaces:
        d_i = int(P_i.shape[1])
        rho_i = np.einsum("ji,ajk,kl->ail", P_i.conj(), rho_np, P_i, optimize=True)
        sub_comm = _commutant_nullspace(rho_i, eig_tol=1e-9)
        is_irred = (sub_comm.shape[0] == 1) and schur_complete
        reality = _classify_irrep_reality(rho_i)

        # Extract scalar eigenvalues of all central U(1) generators (T_z = -i sum_a c_a rho_i(L_a))
        u1_charges: dict[str, ExactRational] = {}
        for z_name, c_vec in central_ops:
            rho_z = np.tensordot(c_vec, rho_i, axes=(0, 0))
            T_sub = -1.0j * rho_z
            q_complex = complex(np.trace(T_sub) / d_i)
            # Compact U(1) generators have real T_sub; non-compact boost central generators
            # have purely imaginary T_sub (real rho_z eigenvalue = -Im(T_sub)).
            if abs(q_complex.real) <= 1e-9 and abs(q_complex.imag) > 1e-9:
                u1_charges[z_name] = _snap_rational_clean(float(-q_complex.imag))
            else:
                u1_charges[z_name] = _snap_rational_clean(float(q_complex.real))

        # Basis-invariant quadratic Casimir trace norm: Tr(G_rep^+ G_sub)
        G_sub = np.einsum("aij,bij->ab", rho_i.conj(), rho_i)
        q_trace = float(np.real(np.sum(G_rep_pinv * G_sub.T)))
        sub_reps.append(rho_i)
        raw_meta.append((d_i, reality, is_irred, u1_charges, q_trace))

    # Stable canonical ordering of irreps: dim DESC, then sorted U(1) charges, then Casimir DESC
    order = sorted(
        range(len(sub_reps)),
        key=lambda idx: (
            -raw_meta[idx][0],
            tuple(raw_meta[idx][3][z_name].to_fraction() for z_name in central_names),
            -round(raw_meta[idx][4], 6),
        ),
    )
    sub_reps = [sub_reps[i] for i in order]
    raw_meta = [raw_meta[i] for i in order]

    # 5. Pair mutually conjugate complex irreps to determine net chirality
    n_comp = len(sub_reps)
    partner: list[int | None] = [None] * n_comp
    for i in range(n_comp):
        if raw_meta[i][1] != "complex_chiral" or partner[i] is not None:
            continue
        for j in range(i + 1, n_comp):
            if raw_meta[j][1] != "complex_chiral" or partner[j] is not None:
                continue
            if raw_meta[i][0] != raw_meta[j][0]:
                continue
            inter = _intertwiner_conjugate_nullspace(sub_reps[i], sub_reps[j])
            if inter.shape[0] > 0 and np.linalg.matrix_rank(inter[0]) == raw_meta[i][0]:
                partner[i] = j
                partner[j] = i
                break

    components = tuple(
        SpinorIrrepComponent(
            index=i,
            dim=raw_meta[i][0],
            reality=raw_meta[i][1],
            is_schur_irreducible=raw_meta[i][2],
            central_u1_charges=raw_meta[i][3],
            quadratic_trace_norm=raw_meta[i][4],
            conjugate_partner_index=partner[i],
        )
        for i in range(n_comp)
    )

    is_net_chiral = any(
        c.reality == "complex_chiral" and c.conjugate_partner_index is None
        for c in components
    )

    return SpinorDecompositionResult(
        is_unitary_compact=is_unitary,
        irrep_components=components,
        irrep_dims_sorted=tuple(c.dim for c in components),
        is_net_chiral=is_net_chiral,
        anomaly_grav_max=anom_grav_max,
        anomaly_cubic_max=anom_cubic_max,
        witten_su2_parity=witten_parity,
        is_anomaly_free=is_anom_free,
        grav_tol=grav_tol,
        cubic_tol=cubic_tol,
        schur_completeness_ok=schur_complete,
        schur_invariance_err=max_inv_err,
    )


def analyze_spinor_embedding(
    spinor_rep: CliffordSpinorRepresentation,
    generator_names: Sequence[str],
    W_bivectors: torch.Tensor | np.ndarray | Sequence[Sequence[Fraction]],
    tensor_1based: dict[tuple[int, int, int], Fraction],
    *,
    sector: SpinorSector = "S+",
    tol: float = 1e-7,
    seed: int = 123,
) -> SpinorEmbeddingReport:
    """
    Lift a bivector embedding W: g_IR -> Lambda^2 Cl(p, q) onto a Dirac or Weyl
    spinor sector and verify:
      1. Exact spinor representation homomorphism & Weyl chirality commutativity.
      2. Basis-free Schur-commutant decomposition into irreducible submodules.
      3. Per-irrep reality (complex_chiral / real / pseudoreal), central U(1)
         charges, and net-chirality (absence of complete conjugate pairing).
      4. Vectorized 4D gravitational Tr(T_a), cubic Tr(T_a {T_b, T_c}), and
         non-perturbative Witten SU(2) global anomalies.
    """
    d = len(generator_names)

    # 1. Lift generators onto target spinor sector (and Dirac for Weyl check)
    rho_sec_t = spinor_rep.lift_bivectors(W_bivectors, sector=sector)  # (d, D_s, D_s)
    D_s = int(rho_sec_t.shape[1])

    # Check exact spinor homomorphism: [rho(La), rho(Lb)] = sum_c f^c_{ab} rho(Lc)
    f_np = np.zeros((d, d, d), dtype=np.float64)
    for (a1, b1, c1), val in tensor_1based.items():
        f_np[a1 - 1, b1 - 1, c1 - 1] = float(val)
    f_t = torch.tensor(f_np, dtype=torch.complex128, device=spinor_rep.device)

    comm_lhs = torch.einsum("aik,bkj->abij", rho_sec_t, rho_sec_t) - torch.einsum(
        "bik,akj->abij", rho_sec_t, rho_sec_t
    )
    comm_rhs = torch.einsum("abc,cij->abij", f_t, rho_sec_t)
    hom_err = float(torch.max(torch.abs(comm_lhs - comm_rhs)).item()) if d > 1 else 0.0

    # Check Weyl chirality commutativity on full Dirac space (even n)
    weyl_err = 0.0
    if d > 0 and spinor_rep.gamma_chi_t is not None:
        rho_dirac_t = spinor_rep.lift_bivectors(W_bivectors, sector="Dirac")
        chi_c = spinor_rep.gamma_chi_t @ rho_dirac_t - rho_dirac_t @ spinor_rep.gamma_chi_t
        weyl_err = float(torch.max(torch.abs(chi_c)).item())

    # 2. Run shared Schur decomposition & local + global anomaly checks
    decomp = decompose_and_analyze_spinor_rep(
        rho_sec_t, generator_names, f_np, tol=tol, seed=seed
    )

    checks_list = [
        CommutingCheck(
            source_op=f"spinor_{sector}_homomorphism",
            target_op="[rho(La), rho(Lb)] = f^c_ab rho(Lc)",
            discrepancy_norm=0.0 if hom_err < tol else hom_err,
            exact_symbolic_match=(hom_err < tol),
        ),
        CommutingCheck(
            source_op=f"weyl_chirality_commutator_{sector}",
            target_op="[Gamma_chi, rho(La)] = 0",
            discrepancy_norm=0.0 if weyl_err < tol else weyl_err,
            exact_symbolic_match=(weyl_err < tol),
        ),
        CommutingCheck(
            source_op=f"spinor_{sector}_grav_anomaly",
            target_op="Tr(T_a) = 0",
            discrepancy_norm=0.0 if decomp.anomaly_grav_max < decomp.grav_tol else decomp.anomaly_grav_max,
            exact_symbolic_match=(decomp.anomaly_grav_max < decomp.grav_tol),
        ),
        CommutingCheck(
            source_op=f"spinor_{sector}_cubic_anomaly",
            target_op="Tr(T_a {T_b, T_c}) = 0",
            discrepancy_norm=0.0 if decomp.anomaly_cubic_max < decomp.cubic_tol else decomp.anomaly_cubic_max,
            exact_symbolic_match=(decomp.anomaly_cubic_max < decomp.cubic_tol),
        ),
        CommutingCheck(
            source_op=f"spinor_{sector}_witten_su2_anomaly",
            target_op="pi_4(SU(2)) doublet parity = 0 (mod 2)",
            discrepancy_norm=float(decomp.witten_su2_parity),
            exact_symbolic_match=(decomp.witten_su2_parity == 0),
        ),
    ]
    if not decomp.schur_completeness_ok:
        checks_list.append(
            CommutingCheck(
                source_op=f"spinor_{sector}_schur_decomposition",
                target_op="complete invariant Schur decomposition",
                discrepancy_norm=max(decomp.schur_invariance_err, 1e-3),
                exact_symbolic_match=False,
            )
        )

    return SpinorEmbeddingReport(
        signature=(spinor_rep.p, spinor_rep.q, 0),
        sector=sector,
        sector_dim=D_s,
        homomorphism_err=hom_err,
        weyl_commutator_err=weyl_err,
        is_unitary_compact=decomp.is_unitary_compact,
        irrep_components=decomp.irrep_components,
        irrep_dims_sorted=decomp.irrep_dims_sorted,
        is_net_chiral=decomp.is_net_chiral,
        anomaly_grav_max=decomp.anomaly_grav_max,
        anomaly_cubic_max=decomp.anomaly_cubic_max,
        is_anomaly_free=decomp.is_anomaly_free,
        checks=tuple(checks_list),
        witten_su2_parity=decomp.witten_su2_parity,
        schur_completeness_ok=decomp.schur_completeness_ok,
    )
