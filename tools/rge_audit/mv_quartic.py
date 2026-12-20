"""Universal 1-loop & 2-loop Machacek-Vaughn III (1985) scalar quartic beta tensors.

Implements MV III Eq. (2.1) & Eq. (3.3) / Luo-Wang-Xiao (2003) Eq. (32) /
Schienbein et al. (2019) Eq. (2.13) for real scalars phi_a with
V = (1/4!) lam_{abcd} phi_a phi_b phi_c phi_d and 2-component Weyl fermions.

Zero imports from ``intertwiner``.
"""
from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np

__all__ = [
    "quartic_1loop_tensor",
    "quartic_2loop_tensor",
    "sym24",
]

_PERMS24: tuple[tuple[int, ...], ...] = tuple(itertools.permutations(range(4)))


def sym24(tensor4: np.ndarray) -> np.ndarray:
    """Sum a rank-4 tensor over all 24 index permutations."""
    out = np.zeros_like(tensor4)
    for perm in _PERMS24:
        out += np.transpose(tensor4, perm)
    return out


def quartic_1loop_tensor(
    lam4: np.ndarray,
    yukawas: Sequence[np.ndarray],
    c2_s: np.ndarray,
    y2_s: np.ndarray,
    t_s_scaled: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 1-loop MV III quartic beta and return (blam4_1, M_AB)."""
    n_s = len(yukawas)
    n_g = len(t_s_scaled)
    m_ab = np.zeros((n_g, n_g, n_s, n_s), dtype=np.float64)
    for a_idx in range(n_g):
        for b_idx in range(n_g):
            m_ab[a_idx, b_idx] = np.real(
                t_s_scaled[a_idx] @ t_s_scaled[b_idx] + t_s_scaled[b_idx] @ t_s_scaled[a_idx]
            )
    lambda2 = sym24(np.einsum("abef,efcd->abcd", lam4, lam4)) / 8.0
    a_tens = sym24(np.einsum("ABab,ABcd->abcd", m_ab, m_ab)) / 8.0 if n_g > 0 else np.zeros_like(lam4)
    h_raw = np.zeros((n_s, n_s, n_s, n_s), dtype=np.float64)
    for a in range(n_s):
        for b in range(n_s):
            ya_yb = yukawas[a] @ yukawas[b].conj().T
            for c in range(n_s):
                for d in range(n_s):
                    h_raw[a, b, c, d] = float(np.real(np.trace(ya_yb @ yukawas[c] @ yukawas[d].conj().T)))
    wf_c2s = sym24(np.einsum("ae,ebcd->abcd", c2_s, lam4)) / 6.0
    wf_y2s = sym24(np.einsum("ae,ebcd->abcd", y2_s, lam4)) / 6.0
    blam4_1 = lambda2 - 3.0 * wf_c2s + 3.0 * a_tens + wf_y2s - sym24(h_raw)
    return np.asarray(blam4_1, dtype=np.float64), m_ab


def _quartic_yukawa_2loop_traces(
    lam4: np.ndarray,
    yukawas: Sequence[np.ndarray],
    y2_f: np.ndarray,
    t_f_scaled: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute the 2-loop quartic-Yukawa, Y^6 (T1, T2, T3), and g^2 Y^4 (H_adj) tensors."""
    n_s = len(yukawas)
    n_g = len(t_f_scaled)
    h_lam_cross = np.zeros((n_s, n_s, n_s, n_s), dtype=np.float64)
    for c in range(n_s):
        for d in range(n_s):
            for e in range(n_s):
                for f in range(n_s):
                    t_cr = float(
                        np.real(np.trace(yukawas[c] @ yukawas[e].conj().T @ yukawas[d] @ yukawas[f].conj().T))
                    )
                    if abs(t_cr) > 1e-15:
                        h_lam_cross[:, :, c, d] += lam4[:, :, e, f] * t_cr

    t1 = np.zeros((n_s, n_s, n_s, n_s), dtype=np.float64)
    t2 = np.zeros((n_s, n_s, n_s, n_s), dtype=np.float64)
    t3 = np.zeros((n_s, n_s, n_s, n_s), dtype=np.float64)
    h_adj = np.zeros((n_s, n_s, n_s, n_s), dtype=np.float64)
    for a in range(n_s):
        for b in range(n_s):
            ya_yb = yukawas[a] @ yukawas[b].conj().T
            for c in range(n_s):
                for d in range(n_s):
                    yc_yd = yukawas[c] @ yukawas[d].conj().T
                    t1[a, b, c, d] = float(np.real(np.trace(ya_yb @ yc_yd @ y2_f)))
                    v2, v3, vadj = 0.0, 0.0, 0.0
                    for e in range(n_s):
                        v2 += float(
                            np.real(np.trace(ya_yb @ yukawas[e] @ yukawas[c].conj().T @ yukawas[d] @ yukawas[e].conj().T))
                        )
                        v3 += float(
                            np.real(np.trace(ya_yb @ yukawas[e] @ yukawas[c].conj().T @ yukawas[e] @ yukawas[d].conj().T))
                        )
                    for a_idx in range(n_g):
                        vadj += float(
                            np.real(
                                np.trace(t_f_scaled[a_idx] @ yukawas[a] @ t_f_scaled[a_idx].T @ yukawas[b].conj().T @ yc_yd)
                            )
                        )
                    t2[a, b, c, d] = v2
                    t3[a, b, c, d] = v3
                    h_adj[a, b, c, d] = vadj
    return h_lam_cross, t1, t2, t3, h_adj


def quartic_2loop_tensor(
    lam4: np.ndarray,
    yukawas: Sequence[np.ndarray],
    c2_s: np.ndarray,
    y2_f: np.ndarray,
    y2_s: np.ndarray,
    y2_fg: np.ndarray,
    h2_s: np.ndarray,
    hb2_s: np.ndarray,
    g_c2g_c2s: np.ndarray,
    g_s2f_c2s: np.ndarray,
    g_s2s_c2s: np.ndarray,
    m_ab: np.ndarray,
    t_f_scaled: Sequence[np.ndarray],
    t_s_scaled: Sequence[np.ndarray],
    gen_meta: Sequence[tuple[int, float, float, float, float]],
) -> np.ndarray:
    """Evaluate exact 2-loop MV III Eq. (3.3) / LWX Eq. (32) scalar quartic beta tensor."""
    n_s = len(yukawas)
    n_g = len(t_s_scaled)

    def wf(mat: np.ndarray) -> np.ndarray:
        return np.asarray(sym24(np.einsum("ae,ebcd->abcd", mat, lam4)) / 6.0, dtype=np.float64)

    l2_s = np.einsum("aegh,begh->ab", lam4, lam4)
    lambda3_bar = sym24(np.einsum("abef,cegh,dfgh->abcd", lam4, lam4, lam4)) / 4.0
    lambda2_y2s = sym24(np.einsum("abef,eg,gfcd->abcd", lam4, y2_s, lam4)) / 4.0
    h_lam_cross, t1, t2, t3, h_adj = _quartic_yukawa_2loop_traces(lam4, yukawas, y2_f, t_f_scaled)

    blam4_2 = (
        -lambda3_bar
        + (1.0 / 12.0) * wf(l2_s)
        - lambda2_y2s
        - 1.5 * wf(h2_s)
        - wf(hb2_s)
        + sym24(h_lam_cross)
        + 2.0 * sym24(t1)
        + 2.0 * sym24(t2)
        + 4.0 * sym24(t3)
        + 5.0 * wf(y2_fg)
        + 4.0 * sym24(h_adj)
    )
    if n_g == 0:
        return np.asarray(blam4_2, dtype=np.float64)

    bf1_raw = np.zeros((n_s, n_s, n_s, n_s), dtype=np.float64)
    bf2_raw = np.zeros((n_s, n_s, n_s, n_s), dtype=np.float64)
    for a_idx in range(n_g):
        for b_idx in range(n_g):
            mab = m_ab[a_idx, b_idx]
            if float(np.max(np.abs(mab))) < 1e-15:
                continue
            tf_anti = t_f_scaled[a_idx] @ t_f_scaled[b_idx] + t_f_scaled[b_idx] @ t_f_scaled[a_idx]
            tr1 = np.zeros((n_s, n_s), dtype=np.float64)
            tr2 = np.zeros((n_s, n_s), dtype=np.float64)
            for c in range(n_s):
                for d in range(n_s):
                    tr1[c, d] = float(np.real(np.trace(tf_anti @ yukawas[c] @ yukawas[d].conj().T)))
                    tr2[c, d] = float(
                        np.real(np.trace(t_f_scaled[a_idx] @ yukawas[c] @ t_f_scaled[b_idx].T @ yukawas[d].conj().T))
                    )
            bf1_raw += np.einsum("ab,cd->abcd", mab, tr1)
            bf2_raw += np.einsum("ab,cd->abcd", mab, tr2)
    blam4_2 += -0.5 * sym24(bf1_raw) + 5.0 * sym24(bf2_raw)

    l2g_ext = sym24(np.einsum("ae,ebfg,fgcd->abcd", c2_s, lam4, lam4)) / 8.0
    t_s_arr = np.asarray(t_s_scaled, dtype=np.complex128)
    ra_pair = -np.real(np.einsum("Aae,Acf->aecf", t_s_arr, t_s_arr))
    l2g_same = sym24(np.einsum("aebf,efgh,ghcd->abcd", ra_pair, lam4, lam4)) / 8.0

    a_lam1 = sym24(np.einsum("ABab,ABef,efcd->abcd", m_ab, m_ab, lam4)) / 8.0
    a_lam2 = sym24(np.einsum("Aae,Acf,Bbg,Bdh,efgh->abcd", t_s_arr, t_s_arr, t_s_arr, t_s_arr, lam4).real) / 8.0

    w_c2g = np.array([g * g * c2g for _, g, c2g, _, _ in gen_meta], dtype=np.float64)
    w_s2f = np.array([g * g * s2f for _, g, _, s2f, _ in gen_meta], dtype=np.float64)
    w_s2s = np.array([g * g * s2s for _, g, _, _, s2s in gen_meta], dtype=np.float64)
    same_c2g = np.zeros((n_g, n_g), dtype=np.float64)
    for a_idx in range(n_g):
        for b_idx in range(n_g):
            if gen_meta[a_idx][0] == gen_meta[b_idx][0]:
                same_c2g[a_idx, b_idx] = gen_meta[a_idx][1] ** 2 * gen_meta[a_idx][2]

    a_c2g = sym24(np.einsum("A,ABab,ABcd->abcd", w_c2g, m_ab, m_ab)) / 8.0
    a_c2g_same = sym24(np.einsum("AB,ABab,ABcd->abcd", same_c2g, m_ab, m_ab)) / 8.0
    a_s2f = sym24(np.einsum("A,ABab,ABcd->abcd", w_s2f, m_ab, m_ab)) / 8.0
    a_s2s = sym24(np.einsum("A,ABab,ABcd->abcd", w_s2s, m_ab, m_ab)) / 8.0
    a_c2s = sym24(np.einsum("ae,ABeb,ABcd->abcd", c2_s, m_ab, m_ab)) / 8.0

    blam4_2 += (
        2.0 * l2g_ext
        + 6.0 * l2g_same
        + wf((-143.0 / 12.0) * g_c2g_c2s + (5.0 / 3.0) * g_s2f_c2s + (11.0 / 12.0) * g_s2s_c2s)
        + 1.5 * wf(c2_s @ c2_s)
        + 5.0 * a_lam1
        + 4.0 * a_lam2
        + (161.0 / 6.0) * a_c2g
        + 27.0 * a_c2g_same
        - (16.0 / 3.0) * a_s2f
        - (7.0 / 3.0) * a_s2s
        - 30.0 * a_c2s
    )
    return np.asarray(blam4_2, dtype=np.float64)
