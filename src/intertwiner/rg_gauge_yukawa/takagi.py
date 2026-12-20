from __future__ import annotations

import math

import numpy as np

# =============================================================================
# 2. Exact Autonne-Takagi Factorization (Handles Distinct & Degenerate M_R)
# =============================================================================

def _takagi_2x2(a: complex, b: complex, d: complex) -> np.ndarray:
    """
    Compute exact 2x2 unitary V such that V^H @ [[a, b], [b, d]] @ V^* is
    real, non-negative, and diagonal without squaring the condition number.
    """
    scale = max(abs(a), abs(b), abs(d))
    if scale == 0.0:
        return np.eye(2, dtype=np.complex128)

    a_n = a / scale
    b_n = b / scale
    d_n = d / scale

    alpha = 0.5 * math.atan2(a_n.imag, a_n.real) if abs(a_n) > 0.0 else 0.0
    beta = 0.5 * math.atan2(d_n.imag, d_n.real) if abs(d_n) > 0.0 else 0.0
    ea = complex(math.cos(alpha), math.sin(alpha))
    eb = complex(math.cos(beta), math.sin(beta))

    p = abs(a_n)
    q = abs(d_n)
    b_p = b_n * complex(math.cos(-(alpha + beta)), math.sin(-(alpha + beta)))
    if abs(b_p) == 0.0:
        return np.array([[ea, 0.0], [0.0, eb]], dtype=np.complex128)

    r = b_p.real
    u = b_p.imag
    d_minus = q - p
    d_plus = q + p
    if d_plus == 0.0:
        phi = 0.0
        theta = 0.25 * math.pi
    else:
        s_minus = -1.0 if d_minus < 0.0 else 1.0
        x = -r * d_plus * s_minus
        y = u * abs(d_minus)
        rad = math.hypot(x, y)
        if rad == 0.0:
            phi = 0.5 * math.pi
            theta = 0.5 * math.atan2(2.0 * u, d_plus)
        else:
            phi = math.atan2(y, x)
            theta = 0.5 * math.atan2(2.0 * rad, abs(d_minus) * d_plus)

    c = math.cos(theta)
    s = math.sin(theta)
    ep = complex(math.cos(phi), math.sin(phi))
    em = ep.conjugate()
    v1 = np.array(
        [[ea * c, -ea * em * s], [eb * ep * s, eb * c]],
        dtype=np.complex128,
    )

    a_mat = np.array([[a_n, b_n], [b_n, d_n]], dtype=np.complex128)
    b_diag = v1.conj().T @ a_mat @ v1.conj()
    g0 = 0.5 * math.atan2(b_diag[0, 0].imag, b_diag[0, 0].real) if abs(b_diag[0, 0]) > 0.0 else 0.0
    g1 = 0.5 * math.atan2(b_diag[1, 1].imag, b_diag[1, 1].real) if abs(b_diag[1, 1]) > 0.0 else 0.0
    return v1 * np.array(
        [complex(math.cos(g0), math.sin(g0)), complex(math.cos(g1), math.sin(g1))],
        dtype=np.complex128,
    )

def takagi_factorization(M: np.ndarray, *, deg_tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute exact Autonne-Takagi factorization of a complex symmetric matrix M:
        M = U_tak @ diag(s) @ U_tak.T,   s[0] <= s[1] <= ... <= s[n-1] (real >= 0).
    Handles distinct, degenerate, and small-norm (e.g. ~1e-11 GeV) matrices to
    relative FP64 machine precision.
    """
    # Check before the n=0/1 shortcuts and before M + M.T can broadcast.
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"Takagi factorization requires a square matrix, got shape {M.shape}.")
    n = M.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.complex128), np.zeros((0,), dtype=np.float64)
    if n == 1:
        a0 = complex(M[0, 0])
        s0 = abs(a0)
        ph0 = 0.5 * math.atan2(a0.imag, a0.real) if s0 > 0.0 else 0.0
        return np.array([[complex(math.cos(ph0), math.sin(ph0))]], dtype=np.complex128), np.array([s0], dtype=np.float64)

    M_sym = 0.5 * (M + M.T).astype(np.complex128)
    U_desc, s_desc, _ = np.linalg.svd(M_sym)
    U = U_desc[:, ::-1].copy()
    s = s_desc[::-1].copy()

    s_max = float(s[-1])
    if s_max == 0.0:
        return np.eye(n, dtype=np.complex128), s

    # S = U^H M U^* is block-diagonal with unitary*sigma blocks on degenerate subspaces
    S = U.conj().T @ M_sym @ U.conj()
    s_scale = max(s_max, 1e-300)
    U_tak = np.empty_like(U)

    # Probe weights for simultaneously diagonalizing commuting (Re W, Im W)
    _probe_weights = (
        (1.0, 0.37),
        (0.37, -1.0),
        (1.0, 0.718281828459),
        (0.61803398875, 1.0),
        (1.0, 0.0),
        (0.0, 1.0),
    )

    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(s[j] - s[i]) <= deg_tol * max(s[j], s[i], 1e-300):
            j += 1
        U_blk = U[:, i:j]
        if j - i == 1:
            entry = S[i, i]
            phase = float(np.angle(entry)) if abs(entry) > 1e-30 * max(s[i], 1e-300) else 0.0
            U_tak[:, i] = U_blk[:, 0] * np.exp(0.5j * phase)
        else:
            if s[i] <= 1e-30 * s_scale:
                U_tak[:, i:j] = U_blk
            else:
                # W = S_blk / s_i is complex symmetric & unitary => Re(W), Im(W) commute
                W = S[i:j, i:j] / s[i]
                W = 0.5 * (W + W.T)
                best_O: np.ndarray | None = None
                best_off = float("inf")
                for w_re, w_im in _probe_weights:
                    _, O_cand = np.linalg.eigh(w_re * W.real + w_im * W.imag)
                    W_rot = O_cand.T @ W @ O_cand
                    off = float(np.max(np.abs(W_rot - np.diag(np.diag(W_rot)))))
                    if off < best_off:
                        best_off = off
                        best_O = O_cand
                    if off < 1e-12:
                        break
                if best_O is None:
                    # Not reachable with a non-empty probe set, but never rely on a bare
                    # assert (stripped under `python -O`): fail closed explicitly.
                    raise RuntimeError("Takagi Jacobi sweep produced no rotation candidate.")
                diag_W = np.diag(best_O.T @ W @ best_O)
                phases = np.angle(diag_W)
                U_tak[:, i:j] = U_blk @ best_O @ np.diag(np.exp(0.5j * phases))
        i = j

    # Complex-symmetric 2x2 Jacobi Takagi sweeps eliminate off-diagonal residuals
    # across both near-degenerate subspaces (e.g. ds/s ~ 1e-9) and hierarchical blocks.
    S_cur = U_tak.conj().T @ M_sym @ U_tak.conj()
    S_cur = 0.5 * (S_cur + S_cur.T)
    for _sweep in range(25):
        max_rel_off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                off_pq = abs(S_cur[p, q])
                pair_scale = max(abs(S_cur[p, p]), abs(S_cur[q, q]), 1e-300)
                rel_pq = off_pq / pair_scale
                if rel_pq > max_rel_off:
                    max_rel_off = rel_pq
                if off_pq > 1e-15 * pair_scale:
                    v2 = _takagi_2x2(
                        complex(S_cur[p, p]),
                        complex(S_cur[p, q]),
                        complex(S_cur[q, q]),
                    )
                    idx2 = [p, q]
                    S_cur[:, idx2] = S_cur[:, idx2] @ v2.conj()
                    S_cur[idx2, :] = v2.conj().T @ S_cur[idx2, :]
                    S_cur = 0.5 * (S_cur + S_cur.T)
                    U_tak[:, idx2] = U_tak[:, idx2] @ v2
        if max_rel_off <= 1e-14:
            break

    diag_cur = np.diag(S_cur)
    s_final = np.abs(diag_cur).astype(np.float64)
    final_phases = np.where(s_final > 0.0, 0.5 * np.angle(diag_cur), 0.0)
    U_tak = U_tak * np.exp(1j * final_phases)[np.newaxis, :]
    order = np.argsort(s_final, kind="mergesort")
    U_tak = U_tak[:, order]
    s_final = s_final[order]

    m_scale = float(np.max(np.abs(M_sym)))
    recon_err = float(np.max(np.abs(U_tak @ np.diag(s_final) @ U_tak.T - M_sym)))
    if m_scale > 0.0 and recon_err > 1e-9 * m_scale:
        raise RuntimeError(
            f"Takagi factorization accuracy degraded: rel_err={recon_err / m_scale:.2e}"
        )
    return U_tak, s_final
