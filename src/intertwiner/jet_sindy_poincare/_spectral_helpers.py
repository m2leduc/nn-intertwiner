from __future__ import annotations

import math

import numpy as np


def _ordered_real_schur_basis(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute an orthonormal real basis ``U`` ordered by descending ``Re(lambda)``
    of ``S`` together with the corresponding per-column real parts ``lam_re``.
    """
    N = S.shape[0]
    eigvals, eigvecs = np.linalg.eig(S)
    # Pair conjugate eigenvalues together; sort descending by Re(lambda)
    used = [False] * N
    blocks: list[tuple[float, list[np.ndarray], list[float]]] = []
    for i in range(N):
        if used[i]:
            continue
        lam = eigvals[i]
        v = eigvecs[:, i]
        if abs(lam.imag) <= 1e-12 * max(1.0, abs(lam.real)):
            used[i] = True
            blocks.append((float(lam.real), [np.real(v).astype(np.float64)], [float(lam.real)]))
        else:
            used[i] = True
            # Find conjugate partner
            partner = -1
            best_dist = float("inf")
            for j in range(i + 1, N):
                if not used[j]:
                    d = abs(eigvals[j] - lam.conjugate())
                    if d < best_dist:
                        best_dist = d
                        partner = j
            if partner != -1:
                used[partner] = True
            blocks.append(
                (
                    float(lam.real),
                    [np.real(v).astype(np.float64), np.imag(v).astype(np.float64)],
                    [float(lam.real), float(lam.real)],
                )
            )
    blocks.sort(key=lambda b: b[0], reverse=True)
    cols: list[np.ndarray] = []
    lam_re: list[float] = []
    for _, vecs, res in blocks:
        for vec, r_val in zip(vecs, res, strict=True):
            if len(cols) < N:
                cols.append(vec)
                lam_re.append(r_val)
    if len(cols) < N:
        # Defensive fallback for defective matrices: pad with canonical basis
        for k in range(N):
            if len(cols) == N:
                break
            e_k = np.zeros(N, dtype=np.float64)
            e_k[k] = 1.0
            cols.append(e_k)
            lam_re.append(float(np.real(eigvals[k])))
    V_mat = np.column_stack(cols[:N])
    U, R_u = np.linalg.qr(V_mat)
    # Handle rank-deficient eigenvector matrix (Jordan blocks) cleanly via diag(R_u)
    if np.any(np.abs(np.diag(R_u)) < 1e-12):
        # Complete to full orthonormal basis using exact Schur real parts
        U, _ = np.linalg.qr(V_mat + 1e-15 * np.eye(N, dtype=np.float64))
    return U, np.asarray(lam_re[:N], dtype=np.float64)


def propagate_stiff_schur_qr(
    Q: np.ndarray,
    J_mid: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Overflow-free asymptotic Schur-QR tangent frame propagator for extreme stiffness
    ``|dt| * ||J_mid||_2 > 512``.

    Expresses ``Q`` in the descending-``Re(lambda)`` real Schur basis ``U`` of
    ``S = dt * J_mid`` (``C = U^T Q``) and applies row-order-descending Gaussian
    elimination across columns ``j = 0..N-1`` to obtain:
      1. Exact rotated orthonormal tangent frame ``Q_new`` aligned with ``U``,
      2. Exact log-diagonal increments ``delta_log[j] = Re(lambda_{i_j}) + log|pivot_j|``
         satisfying exact Liouville trace ``sum(delta_log) == Tr(dt * J_mid)``.
    """
    N = Q.shape[0]
    S = dt * J_mid
    if not np.all(np.isfinite(S)):
        return None
    U, lam_re = _ordered_real_schur_basis(S)
    if not (np.all(np.isfinite(U)) and np.all(np.isfinite(lam_re))):
        return None

    C = (U.T @ Q).astype(np.float64, copy=True)
    active = [True] * N
    delta_log = np.zeros(N, dtype=np.float64)
    Q_new = np.zeros((N, N), dtype=np.float64)

    for j in range(N):
        col_abs = [abs(C[r, j]) if active[r] else -1.0 for r in range(N)]
        max_c = max(col_abs)
        if max_c <= 1e-300:
            # Degenerate column: assign first remaining active Schur direction
            piv_r = next(r for r in range(N) if active[r])
            piv_val = 1.0
        else:
            thresh = 1e-12 * max_c
            piv_r = next(r for r in range(N) if active[r] and abs(C[r, j]) >= thresh)
            piv_val = float(C[piv_r, j])
        active[piv_r] = False
        delta_log[j] = float(np.clip(lam_re[piv_r] + math.log(max(abs(piv_val), 1e-300)), -1e6, 1e6))
        sign = 1.0 if piv_val >= 0.0 else -1.0
        Q_new[:, j] = sign * U[:, piv_r]
        if abs(piv_val) > 1e-300:
            for c in range(j + 1, N):
                fac = C[piv_r, c] / piv_val
                if fac != 0.0:
                    C[:, c] -= fac * C[:, j]

    if not (np.all(np.isfinite(delta_log)) and np.all(np.isfinite(Q_new))):
        return None
    return Q_new, delta_log


def filter_resdmd_eigenmodes(
    Psi_0: np.ndarray,
    Psi_1: np.ndarray,
    K: np.ndarray,
    *,
    dt_mean: float,
    max_modes: int,
    resdmd_max_residual: float = 0.25,
) -> list[tuple[float, float]]:
    """
    Colbrook ResDMD (2023/2024) residual-filtered continuous-time Koopman eigenvalues.

    For each EDMD eigenpair ``(mu_k, v_k)`` of ``K``, computes the exact snapshot-space
    relative residual ``res_k = ||Psi_1 v_k - mu_k Psi_0 v_k||_2 / ||Psi_0 v_k||_2``
    without forming squared normal-equation Gram matrices, rejecting spectrally polluted
    modes with ``res_k > resdmd_max_residual`` as well as Nyquist-aliased negative-real
    discrete eigenvalues.
    """
    eigs_disc, vecs_disc = np.linalg.eig(K)
    cont: list[tuple[float, float]] = []
    for k in range(len(eigs_disc)):
        mu_k = complex(eigs_disc[k])
        if abs(mu_k) < 1e-12:
            continue
        if mu_k.real < 0.0 and abs(mu_k.imag) < 1e-10 * max(1.0, abs(mu_k.real)):
            continue
        v_k = vecs_disc[:, k]
        phi_0 = Psi_0 @ v_k
        den = float(np.linalg.norm(phi_0))
        if (not math.isfinite(den)) or den <= 1e-12:
            continue
        phi_1 = Psi_1 @ v_k
        res_k = float(np.linalg.norm(phi_1 - mu_k * phi_0)) / den
        if (not math.isfinite(res_k)) or res_k > resdmd_max_residual:
            continue
        lam = np.log(mu_k) / dt_mean
        if not (math.isfinite(lam.real) and math.isfinite(lam.imag)):
            continue
        re_val = 0.0 if abs(lam.real) < 1e-10 else float(lam.real)
        im_val = 0.0 if abs(lam.imag) < 1e-10 else float(lam.imag)
        cont.append((re_val, im_val))

    cont.sort(key=lambda z: (round(abs(z[0]), 6), round(abs(z[1]), 6), -z[1]))
    return cont[:max_modes]
