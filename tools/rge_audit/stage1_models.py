"""Independent Stage-1 LR (3221/3221D) and PS (422/422D) 1-loop Yukawa & 2-loop Y4 derivation.

Builds explicit 48-Weyl-fermion + real-scalar component Lagrangians and evaluates
Machacek-Vaughn 1-loop Yukawa beta functions and 2-loop gauge Yukawa trace vectors Y4:
  - LR_3221 / LR_3221D: SU(3)_C x SU(2)_L x SU(2)_R x U(1)_{B-L} (GUT-normalized g_BL)
    with complex bidoublet Phi(1,2,2,0), Delta_R(1,1,3,-2), and optional Delta_L(1,3,1,+2).
  - PS_422 / PS_422D: SU(4)_C x SU(2)_L x SU(2)_R
    with complex bidoublet Phi(1,2,2), Delta_R(10bar,1,3), optional Sigma(15,2,2),
    and optional Delta_L(10,3,1) (up to 248 real scalars).

Zero imports from ``intertwiner``.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "LRStage1BetaAudit",
    "PSStage1BetaAudit",
    "derive_lr_stage1_betas",
    "derive_ps_stage1_betas",
]

_TILDE_MAP: dict[tuple[int, int], tuple[float, tuple[int, int]]] = {
    (0, 0): (1.0, (1, 1)),
    (0, 1): (-1.0, (1, 0)),
    (1, 0): (-1.0, (0, 1)),
    (1, 1): (1.0, (0, 0)),
}
_AB_LIST: tuple[tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0), (1, 1))
_AB_TO_IDX: dict[tuple[int, int], int] = {ab: k for k, ab in enumerate(_AB_LIST)}


@dataclass(frozen=True)
class LRStage1BetaAudit:
    """First-principles Stage-1 LR_3221/LR_3221D 1-loop Yukawa betas and 2-loop gauge Y4."""

    bYq1: np.ndarray
    bYq2: np.ndarray
    bYl1: np.ndarray
    bYl2: np.ndarray
    bfR: np.ndarray
    bfL: np.ndarray
    y4_gauge: np.ndarray  # [SU3, SU2_L, SU2_R, U1_BL]


@dataclass(frozen=True)
class PSStage1BetaAudit:
    """First-principles Stage-1 PS_422/PS_422D 1-loop Yukawa betas and 2-loop gauge Y4."""

    bY1: np.ndarray
    bY2: np.ndarray
    bZ1: np.ndarray
    bZ2: np.ndarray
    bfR: np.ndarray
    bfL: np.ndarray
    y4_gauge: np.ndarray  # [SU4, SU2_L, SU2_R]


def _mv_1loop_yukawa_from_casimir(yukawas: Sequence[np.ndarray], c2_f: np.ndarray) -> list[np.ndarray]:
    """Universal 1-loop Machacek-Vaughn Yukawa beta using explicit real-scalar matrices."""
    n_s = len(yukawas)
    n_f = yukawas[0].shape[0]
    y2_f = np.zeros((n_f, n_f), dtype=np.complex128)
    y2_ft = np.zeros((n_f, n_f), dtype=np.complex128)
    for yb in yukawas:
        y2_f += yb @ yb.conj().T
        y2_ft += yb.conj().T @ yb

    y2_s = np.zeros((n_s, n_s), dtype=np.float64)
    for a in range(n_s):
        ya_dag = yukawas[a].conj().T
        for b in range(a, n_s):
            val = float(np.real(np.trace(ya_dag @ yukawas[b])))
            y2_s[a, b] = y2_s[b, a] = val

    betas: list[np.ndarray] = []
    for a, ya in enumerate(yukawas):
        term = 0.5 * (y2_f @ ya + ya @ y2_ft) - 3.0 * (c2_f @ ya + ya @ c2_f.T)
        for b, yb in enumerate(yukawas):
            term += 2.0 * (yb @ ya.conj().T @ yb)
            if abs(y2_s[b, a]) > 0.0:
                term += y2_s[b, a] * yb
        betas.append(term)
    return betas


def _mv_y4(yukawas: Sequence[np.ndarray], c2_f_alpha: np.ndarray, dim_g: int) -> float:
    n_f = yukawas[0].shape[0]
    y2_f = sum((yb @ yb.conj().T for yb in yukawas), np.zeros((n_f, n_f), dtype=np.complex128))
    return float(np.real(np.trace(c2_f_alpha @ y2_f))) / float(dim_g)


def _su4_generators() -> list[np.ndarray]:
    """15 Hermitian 4x4 generators of SU(4) normalized to Tr(T^A T^B) = (1/2) delta^{AB}."""
    gens: list[np.ndarray] = []
    for i in range(4):
        for j in range(i + 1, 4):
            sym_m = np.zeros((4, 4), dtype=np.complex128)
            sym_m[i, j] = sym_m[j, i] = 0.5
            gens.append(sym_m)
            anti_m = np.zeros((4, 4), dtype=np.complex128)
            anti_m[i, j] = -0.5j
            anti_m[j, i] = 0.5j
            gens.append(anti_m)
    gens.append(np.diag([1.0, -1.0, 0.0, 0.0]).astype(np.complex128) / 2.0)
    gens.append(np.diag([1.0, 1.0, -2.0, 0.0]).astype(np.complex128) / np.sqrt(12.0))
    gens.append(np.diag([1.0, 1.0, 1.0, -3.0]).astype(np.complex128) / np.sqrt(24.0))
    return gens


def _sym4_basis() -> list[np.ndarray]:
    """10 orthonormal symmetric 4x4 matrices with Tr(S^{a dag} S^b) = delta^{ab}."""
    mats: list[np.ndarray] = []
    for i in range(4):
        m = np.zeros((4, 4), dtype=np.complex128)
        m[i, i] = 1.0
        mats.append(m)
    inv_rt2 = 1.0 / np.sqrt(2.0)
    for i in range(4):
        for j in range(i + 1, 4):
            m = np.zeros((4, 4), dtype=np.complex128)
            m[i, j] = m[j, i] = inv_rt2
            mats.append(m)
    return mats


def _sym2_basis() -> list[np.ndarray]:
    """3 orthonormal symmetric 2x2 matrices with Tr(t^{a dag} t^b) = delta^{ab}."""
    inv_rt2 = 1.0 / np.sqrt(2.0)
    return [
        np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128),
        np.array([[0.0, inv_rt2], [inv_rt2, 0.0]], dtype=np.complex128),
        np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    ]


def derive_lr_stage1_betas(
    g_sq: np.ndarray,
    Yq1: np.ndarray,
    Yq2: np.ndarray,
    Yl1: np.ndarray,
    Yl2: np.ndarray,
    fR: np.ndarray,
    fL: np.ndarray,
    *,
    has_delta_l: bool,
) -> LRStage1BetaAudit:
    """Derive exact Stage-1 LR_3221/LR_3221D 1-loop Yukawa betas and 2-loop gauge Y4."""
    g3_2, g2l_2, g2r_2, gbl_2 = (float(g_sq[0]), float(g_sq[1]), float(g_sq[2]), float(g_sq[3]))

    def i_ql(c: int, a: int, f: int) -> int:
        return (c * 2 + a) * 3 + f

    def i_qc(c: int, b: int, f: int) -> int:
        return 18 + (c * 2 + b) * 3 + f

    def i_ll(a: int, f: int) -> int:
        return 36 + a * 3 + f

    def i_lc(b: int, f: int) -> int:
        return 42 + b * 3 + f

    n_f = 48
    n_s = 14 + (6 if has_delta_l else 0)
    y_list = [np.zeros((n_f, n_f), dtype=np.complex128) for _ in range(n_s)]
    inv_rt2 = 1.0 / np.sqrt(2.0)

    # 1. Complex bidoublet Phi(1,2,2,0) & Phi_tilde = tau_2 Phi^* tau_2
    for a, b in _AB_LIST:
        k = _AB_TO_IDX[(a, b)]
        sr, si = 2 * k, 2 * k + 1
        sgn_t, tab = _TILDE_MAP[(a, b)]
        tk = _AB_TO_IDX[tab]
        tsr, tsi = 2 * tk, 2 * tk + 1
        for f1 in range(3):
            for f2 in range(3):
                for c in range(3):
                    i1, i2 = i_ql(c, a, f1), i_qc(c, b, f2)
                    for s_idx, ph in ((sr, inv_rt2), (si, 1j * inv_rt2)):
                        val = Yq1[f1, f2] * ph
                        y_list[s_idx][i1, i2] += val
                        y_list[s_idx][i2, i1] += val
                    for s_idx, ph in ((tsr, sgn_t * inv_rt2), (tsi, -1j * sgn_t * inv_rt2)):
                        val = Yq2[f1, f2] * ph
                        y_list[s_idx][i1, i2] += val
                        y_list[s_idx][i2, i1] += val
                i1, i2 = i_ll(a, f1), i_lc(b, f2)
                for s_idx, ph in ((sr, inv_rt2), (si, 1j * inv_rt2)):
                    val = Yl1[f1, f2] * ph
                    y_list[s_idx][i1, i2] += val
                    y_list[s_idx][i2, i1] += val
                for s_idx, ph in ((tsr, sgn_t * inv_rt2), (tsi, -1j * sgn_t * inv_rt2)):
                    val = Yl2[f1, f2] * ph
                    y_list[s_idx][i1, i2] += val
                    y_list[s_idx][i2, i1] += val

    # 2. Delta_R(1,1,3,-2) and optional Delta_L(1,3,1,+2)
    triplets = (
        (0, ((0, 0, 1.0),)),
        (1, ((0, 1, inv_rt2), (1, 0, inv_rt2))),
        (2, ((1, 1, 1.0),)),
    )
    for idx_t, pairs in triplets:
        sr, si = 8 + 2 * idx_t, 9 + 2 * idx_t
        for b1, b2, w in pairs:
            for f1 in range(3):
                for f2 in range(3):
                    i1, i2 = i_lc(b1, f1), i_lc(b2, f2)
                    y_list[sr][i1, i2] += fR[f1, f2] * w * inv_rt2
                    y_list[si][i1, i2] += fR[f1, f2] * w * 1j * inv_rt2
        if has_delta_l:
            srl, sil = 14 + 2 * idx_t, 15 + 2 * idx_t
            for a1, a2, w in pairs:
                for f1 in range(3):
                    for f2 in range(3):
                        i1, i2 = i_ll(a1, f1), i_ll(a2, f2)
                        y_list[srl][i1, i2] += fL[f1, f2] * w * inv_rt2
                        y_list[sil][i1, i2] += fL[f1, f2] * w * 1j * inv_rt2

    # 3. Gauge Casimirs on 48 Weyl fermions (GUT-normalized B-L: Q_BL^2 = (3/8)*(B-L)^2)
    c2_3 = np.zeros((n_f, n_f), dtype=np.complex128)
    c2_2l = np.zeros((n_f, n_f), dtype=np.complex128)
    c2_2r = np.zeros((n_f, n_f), dtype=np.complex128)
    c2_bl = np.zeros((n_f, n_f), dtype=np.complex128)
    for i in range(36):
        c2_3[i, i] = 4.0 / 3.0
        c2_bl[i, i] = 1.0 / 24.0  # (3/8) * (1/3)^2
    for i in range(36, 48):
        c2_bl[i, i] = 3.0 / 8.0   # (3/8) * 1^2
    for i in (*range(18), *range(36, 42)):
        c2_2l[i, i] = 0.75
    for i in (*range(18, 36), *range(42, 48)):
        c2_2r[i, i] = 0.75

    c2_f = g3_2 * c2_3 + g2l_2 * c2_2l + g2r_2 * c2_2r + gbl_2 * c2_bl
    betas = _mv_1loop_yukawa_from_casimir(y_list, c2_f)

    byq1 = np.zeros((3, 3), dtype=np.complex128)
    byq2 = np.zeros((3, 3), dtype=np.complex128)
    byl1 = np.zeros((3, 3), dtype=np.complex128)
    byl2 = np.zeros((3, 3), dtype=np.complex128)
    bfr = np.zeros((3, 3), dtype=np.complex128)
    bfl = np.zeros((3, 3), dtype=np.complex128)
    for f1 in range(3):
        for f2 in range(3):
            byq1[f1, f2] = (betas[0][i_ql(0, 0, f1), i_qc(0, 0, f2)] - 1j * betas[1][i_ql(0, 0, f1), i_qc(0, 0, f2)]) * inv_rt2
            byq2[f1, f2] = (betas[0][i_ql(0, 1, f1), i_qc(0, 1, f2)] + 1j * betas[1][i_ql(0, 1, f1), i_qc(0, 1, f2)]) * inv_rt2
            byl1[f1, f2] = (betas[0][i_ll(0, f1), i_lc(0, f2)] - 1j * betas[1][i_ll(0, f1), i_lc(0, f2)]) * inv_rt2
            byl2[f1, f2] = (betas[0][i_ll(1, f1), i_lc(1, f2)] + 1j * betas[1][i_ll(1, f1), i_lc(1, f2)]) * inv_rt2
            bfr[f1, f2] = (betas[8][i_lc(0, f1), i_lc(0, f2)] - 1j * betas[9][i_lc(0, f1), i_lc(0, f2)]) * inv_rt2
            if has_delta_l:
                bfl[f1, f2] = (betas[14][i_ll(0, f1), i_ll(0, f2)] - 1j * betas[15][i_ll(0, f1), i_ll(0, f2)]) * inv_rt2

    y4 = np.array(
        [
            _mv_y4(y_list, c2_3, 8),
            _mv_y4(y_list, c2_2l, 3),
            _mv_y4(y_list, c2_2r, 3),
            _mv_y4(y_list, c2_bl, 1),
        ],
        dtype=np.float64,
    )
    return LRStage1BetaAudit(bYq1=byq1, bYq2=byq2, bYl1=byl1, bYl2=byl2, bfR=bfr, bfL=bfl, y4_gauge=y4)


def derive_ps_stage1_betas(
    g_sq: np.ndarray,
    Y1: np.ndarray,
    Y2: np.ndarray,
    Z1: np.ndarray,
    Z2: np.ndarray,
    fR: np.ndarray,
    fL: np.ndarray,
    *,
    has_sigma_15: bool,
    has_delta_l: bool,
) -> PSStage1BetaAudit:
    """Derive exact Stage-1 PS_422/PS_422D 1-loop Yukawa betas and 2-loop gauge Y4."""
    g4_2, g2l_2, g2r_2 = (float(g_sq[0]), float(g_sq[1]), float(g_sq[2]))

    def i_l(c: int, a: int, f: int) -> int:
        return (c * 2 + a) * 3 + f

    def i_r(c: int, b: int, f: int) -> int:
        return 24 + (c * 2 + b) * 3 + f

    n_f = 48
    inv_rt2 = 1.0 / np.sqrt(2.0)
    y_list: list[np.ndarray] = [np.zeros((n_f, n_f), dtype=np.complex128) for _ in range(8)]

    # 1. Phi(1, 2, 2): 8 real scalars
    for a, b in _AB_LIST:
        k = _AB_TO_IDX[(a, b)]
        sr, si = 2 * k, 2 * k + 1
        sgn_t, tab = _TILDE_MAP[(a, b)]
        tk = _AB_TO_IDX[tab]
        tsr, tsi = 2 * tk, 2 * tk + 1
        for c in range(4):
            for f1 in range(3):
                for f2 in range(3):
                    i1, i2 = i_l(c, a, f1), i_r(c, b, f2)
                    for s_idx, ph in ((sr, inv_rt2), (si, 1j * inv_rt2)):
                        val = Y1[f1, f2] * ph
                        y_list[s_idx][i1, i2] += val
                        y_list[s_idx][i2, i1] += val
                    for s_idx, ph in ((tsr, sgn_t * inv_rt2), (tsi, -1j * sgn_t * inv_rt2)):
                        val = Y2[f1, f2] * ph
                        y_list[s_idx][i1, i2] += val
                        y_list[s_idx][i2, i1] += val

    # 2. Optional Sigma(15, 2, 2): 15 * 8 = 120 real scalars
    sig_offset = len(y_list)
    if has_sigma_15:
        for _ in range(15 * 8):
            y_list.append(np.zeros((n_f, n_f), dtype=np.complex128))
        for a_gen, t_a in enumerate(_su4_generators()):
            base = sig_offset + a_gen * 8
            nz_c = [(c1, c2, t_a[c1, c2]) for c1 in range(4) for c2 in range(4) if abs(t_a[c1, c2]) > 0.0]
            for a, b in _AB_LIST:
                k = _AB_TO_IDX[(a, b)]
                sr, si = base + 2 * k, base + 2 * k + 1
                sgn_t, tab = _TILDE_MAP[(a, b)]
                tk = _AB_TO_IDX[tab]
                tsr, tsi = base + 2 * tk, base + 2 * tk + 1
                for c1, c2, tval in nz_c:
                    for f1 in range(3):
                        for f2 in range(3):
                            i1, i2 = i_l(c1, a, f1), i_r(c2, b, f2)
                            for s_idx, ph in ((sr, inv_rt2), (si, 1j * inv_rt2)):
                                val = Z1[f1, f2] * tval * ph
                                y_list[s_idx][i1, i2] += val
                                y_list[s_idx][i2, i1] += val
                            for s_idx, ph in ((tsr, sgn_t * inv_rt2), (tsi, -1j * sgn_t * inv_rt2)):
                                val = Z2[f1, f2] * tval * ph
                                y_list[s_idx][i1, i2] += val
                                y_list[s_idx][i2, i1] += val

    # 3. Delta_R(10bar, 1, 3): 60 real scalars; optional Delta_L(10, 3, 1): 60 real scalars
    s4_basis = _sym4_basis()
    s2_basis = _sym2_basis()

    def _add_delta(f_mat: np.ndarray, idx_fn: object) -> tuple[int, int]:
        offset = len(y_list)
        for _ in range(60):
            y_list.append(np.zeros((n_f, n_f), dtype=np.complex128))
        d0_sr, d0_si = -1, -1
        idx_d = 0
        for ic, sc in enumerate(s4_basis):
            nz_c = [(c1, c2, sc[c1, c2]) for c1 in range(4) for c2 in range(4) if abs(sc[c1, c2]) > 0.0]
            for it, st in enumerate(s2_basis):
                nz_t = [(a1, a2, st[a1, a2]) for a1 in range(2) for a2 in range(2) if abs(st[a1, a2]) > 0.0]
                sr, si = offset + 2 * idx_d, offset + 2 * idx_d + 1
                if ic == 3 and it == 0:
                    d0_sr, d0_si = sr, si
                for c1, c2, wc in nz_c:
                    for a1, a2, wt in nz_t:
                        w = wc * wt
                        for f1 in range(3):
                            for f2 in range(3):
                                i1 = i_r(c1, a1, f1) if idx_fn == "R" else i_l(c1, a1, f1)
                                i2 = i_r(c2, a2, f2) if idx_fn == "R" else i_l(c2, a2, f2)
                                y_list[sr][i1, i2] += f_mat[f1, f2] * w * inv_rt2
                                y_list[si][i1, i2] += f_mat[f1, f2] * w * 1j * inv_rt2
                idx_d += 1
        return d0_sr, d0_si

    dr0_sr, dr0_si = _add_delta(fR, "R")
    dl0_sr, dl0_si = _add_delta(fL, "L") if has_delta_l else (-1, -1)

    c2_4 = np.eye(n_f, dtype=np.complex128) * (15.0 / 8.0)
    c2_2l = np.zeros((n_f, n_f), dtype=np.complex128)
    c2_2r = np.zeros((n_f, n_f), dtype=np.complex128)
    for i in range(24):
        c2_2l[i, i] = 0.75
    for i in range(24, 48):
        c2_2r[i, i] = 0.75
    c2_f = g4_2 * c2_4 + g2l_2 * c2_2l + g2r_2 * c2_2r
    betas = _mv_1loop_yukawa_from_casimir(y_list, c2_f)

    by1 = np.zeros((3, 3), dtype=np.complex128)
    by2 = np.zeros((3, 3), dtype=np.complex128)
    bz1 = np.zeros((3, 3), dtype=np.complex128)
    bz2 = np.zeros((3, 3), dtype=np.complex128)
    bfr = np.zeros((3, 3), dtype=np.complex128)
    bfl = np.zeros((3, 3), dtype=np.complex128)
    rt24 = np.sqrt(24.0)
    for f1 in range(3):
        for f2 in range(3):
            by1[f1, f2] = (betas[0][i_l(0, 0, f1), i_r(0, 0, f2)] - 1j * betas[1][i_l(0, 0, f1), i_r(0, 0, f2)]) * inv_rt2
            by2[f1, f2] = (betas[0][i_l(0, 1, f1), i_r(0, 1, f2)] + 1j * betas[1][i_l(0, 1, f1), i_r(0, 1, f2)]) * inv_rt2
            if has_sigma_15:
                base15 = sig_offset + 14 * 8
                bz1[f1, f2] = rt24 * (betas[base15][i_l(0, 0, f1), i_r(0, 0, f2)] - 1j * betas[base15 + 1][i_l(0, 0, f1), i_r(0, 0, f2)]) * inv_rt2
                bz2[f1, f2] = rt24 * (betas[base15][i_l(0, 1, f1), i_r(0, 1, f2)] + 1j * betas[base15 + 1][i_l(0, 1, f1), i_r(0, 1, f2)]) * inv_rt2
            bfr[f1, f2] = (betas[dr0_sr][i_r(3, 0, f1), i_r(3, 0, f2)] - 1j * betas[dr0_si][i_r(3, 0, f1), i_r(3, 0, f2)]) * inv_rt2
            if has_delta_l:
                bfl[f1, f2] = (betas[dl0_sr][i_l(3, 0, f1), i_l(3, 0, f2)] - 1j * betas[dl0_si][i_l(3, 0, f1), i_l(3, 0, f2)]) * inv_rt2

    y4 = np.array(
        [_mv_y4(y_list, c2_4, 15), _mv_y4(y_list, c2_2l, 3), _mv_y4(y_list, c2_2r, 3)],
        dtype=np.float64,
    )
    return PSStage1BetaAudit(bY1=by1, bY2=by2, bZ1=bz1, bZ2=bz2, bfR=bfr, bfL=bfl, y4_gauge=y4)
