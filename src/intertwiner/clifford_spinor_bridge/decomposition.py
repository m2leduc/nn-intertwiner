from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from intertwiner.blackboard_ast import (
    ExactRational,
)
from intertwiner.clifford_bridge_proposer import (
    CommutingCheck,
)

from .spinor_rep import IrrepReality, SpinorSector
from .witten import _compute_witten_su2_parity

logger = logging.getLogger(__name__)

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
    # Set when the Witten Z_2 computation itself raised (parity sentinel -1), so an
    # internal computation error stays distinguishable from a genuine odd parity.
    witten_parity_error: str | None = None

def _snap_rational_clean(val: float, tol: float = 1e-5, max_den: int = 120) -> ExactRational:
    """Discard sub-threshold noise, then widen the denominator search at fixed relative tolerance."""
    if not math.isfinite(tol) or tol < 0:
        raise ValueError("Rational snapping tolerance must be finite and non-negative.")
    if max_den < 1:
        raise ValueError("The initial denominator limit must be positive.")
    if abs(val) < 1e-9:
        return ExactRational(p=0, q=1)
    try:
        return ExactRational.from_float(val, tol=tol, max_denominator=max_den)
    except ValueError:
        if not math.isfinite(val) or max_den >= 10_000:
            raise
        return ExactRational.from_float(val, tol=tol, max_denominator=10_000)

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

def _find_invertible_intertwiner(
    null_basis: np.ndarray,
    dim: int,
    *,
    tol: float = 1e-8,
) -> np.ndarray | None:
    """
    Search a nullspace basis of shape (k, dim, dim) for an invertible matrix.
    Tests individual basis elements first, then deterministic generic complex
    linear combinations when k > 1 so reducible or multi-copy spaces do not
    falsely fail on a singular first basis element.
    """
    k = int(null_basis.shape[0])
    if k == 0 or dim <= 0:
        return None
    for idx in range(k):
        cand = np.asarray(null_basis[idx], dtype=np.complex128)
        svals = np.linalg.svd(cand, compute_uv=False)
        if svals.size == dim and float(svals[-1]) > tol * max(float(svals[0]), 1.0):
            return cand
    if k > 1:
        rng_j = np.random.default_rng(0)
        for _ in range(8):
            weights = rng_j.normal(size=k) + 1.0j * rng_j.normal(size=k)
            cand = np.asarray(np.tensordot(weights, null_basis, axes=(0, 0)), dtype=np.complex128)
            svals = np.linalg.svd(cand, compute_uv=False)
            if svals.size == dim and float(svals[-1]) > tol * max(float(svals[0]), 1.0):
                return cand
    return None


def _classify_irrep_reality(
    rho_sub: np.ndarray,
    *,
    is_irreducible: bool = True,
) -> IrrepReality:
    """
    Exact Frobenius-Schur classification via J rho^* = rho J and sign of J J^*.
    Marks non-irreducible blocks explicitly as 'reducible' instead of picking a
    potentially singular null_J[0] and misclassifying them as 'complex_chiral'.
    """
    if not is_irreducible:
        return "reducible"
    dim = int(rho_sub.shape[1])
    null_J = _intertwiner_conjugate_nullspace(rho_sub, rho_sub)
    if null_J.shape[0] == 0:
        return "complex_chiral"
    J = _find_invertible_intertwiner(null_J, dim)
    if J is None:
        return "reducible" if null_J.shape[0] > 1 else "complex_chiral"
    JJstar = J @ J.conj()
    # By Schur's lemma on an irrep, J J^* = c * I with real nonzero c.
    # If J J^* is not proportional to I (e.g. a reducible direct sum), return 'reducible'.
    c_val = complex(np.trace(JJstar) / dim)
    scale = max(float(np.linalg.norm(JJstar)), 1.0)
    if (
        abs(c_val.imag) > 1e-6 * scale
        or abs(c_val.real) <= 1e-8 * scale
        or float(np.linalg.norm(JJstar - c_val.real * np.eye(dim, dtype=np.complex128))) > 1e-5 * scale
    ):
        return "reducible"
    return "real" if c_val.real > 0 else "pseudoreal"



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

    witten_parity_error: str | None = None
    try:
        witten_parity = _compute_witten_su2_parity(rho_np, f_np, is_unitary)
    except ValueError as exc:
        # Fail closed with the -1 sentinel (counts as anomaly), but keep the cause so an
        # internal Witten computation error is distinguishable from a genuine Z_2 anomaly.
        witten_parity = -1
        witten_parity_error = f"{type(exc).__name__}: {exc}"
        logger.warning("Witten SU(2) parity computation failed: %s", witten_parity_error)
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
                U_grp, s_grp, _ = np.linalg.svd(evecs[:, grp], full_matrices=False)
                s_grp_ref = max(float(s_grp[0]), 1.0) if s_grp.size > 0 else 1.0
                rk_grp = int(np.sum(s_grp > 1e-7 * s_grp_ref))
                if rk_grp > 0:
                    subspaces.append(U_grp[:, :rk_grp])

    # Verify Schur decomposition completeness (sum d_i == D_s AND linear independence
    # across all subspaces so defective non-unitary eigenspaces cannot pass) and invariance.
    total_dim = sum(int(P_i.shape[1]) for P_i in subspaces)
    full_span_ok = False
    if total_dim == D_s and subspaces:
        stacked_basis = np.hstack(subspaces)
        s_span = np.linalg.svd(stacked_basis, compute_uv=False)
        s_span_ref = max(float(s_span[0]), 1.0) if s_span.size > 0 else 1.0
        full_span_ok = (s_span.size == D_s) and (float(s_span[-1]) > 1e-7 * s_span_ref)
    rho_scale = max(float(np.max(np.abs(rho_np))), 1.0)
    max_inv_err = 0.0
    for P_i in subspaces:
        proj = P_i @ P_i.conj().T
        I_full = np.eye(D_s, dtype=np.complex128)
        leak = np.einsum("ij,ajk,kl->ail", I_full - proj, rho_np, P_i, optimize=True)
        max_inv_err = max(max_inv_err, float(np.max(np.abs(leak))))
    schur_complete = full_span_ok and (max_inv_err < 1e-6 * rho_scale)
    if not schur_complete:
        # Fall back to unsplit space if non-unitary eigendecomposition was defective
        subspaces = [np.eye(D_s, dtype=np.complex128)]
        if not full_span_ok:
            max_inv_err = max(max_inv_err, 1.0)

    # 4. Characterize each irreducible submodule
    sub_reps: list[np.ndarray] = []
    raw_meta: list[tuple[int, IrrepReality, bool, dict[str, ExactRational], float]] = []
    central_names = [name for name, _ in central_ops]

    for P_i in subspaces:
        d_i = int(P_i.shape[1])
        rho_i = np.einsum("ji,ajk,kl->ail", P_i.conj(), rho_np, P_i, optimize=True)
        sub_comm = _commutant_nullspace(rho_i, eig_tol=1e-9)
        is_irred = (sub_comm.shape[0] == 1) and schur_complete
        reality = _classify_irrep_reality(rho_i, is_irreducible=is_irred)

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
            if _find_invertible_intertwiner(inter, raw_meta[i][0]) is not None:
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
        witten_parity_error=witten_parity_error,
    )

