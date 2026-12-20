"""Independent SM + nuSM (3 RHN) 1-loop & 2-loop RGE derivation via ``mv_engine``.

Constructs the explicit 48-Weyl-fermion, 4-real-scalar, 12-gauge-generator SM+nuSM
Lagrangian in the 2-component Weyl L-R convention:
  -L_Y = Q_L^T Y_u u^c H_tilde + Q_L^T Y_d d^c H
       + L_L^T Y_e e^c H + L_L^T Y_nu nu^c H_tilde
       + (1/2) (nu^c)^T M_R nu^c + h.c.
  V(H) = lam (H^dag H)^2

Derives all 1-loop & 2-loop gauge, Higgs quartic, Yukawa, and heavy RHN Majorana mass
beta functions purely by Machacek-Vaughn tensor contractions, plus the 1-loop Weinberg
operator beta function (Antusch-Drees-Kersten-Lindner-Ratz, PLB 519 (2001) 238) and
exact SymPy rational coefficient checks for the scalar/gauge sectors.

Zero imports from ``intertwiner``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sympy as sp

from .mv_engine import GaugeGroupSpec, QFTModelSpec, compute_mv_2loop_betas

__all__ = [
    "SMNuSMBetaAudit",
    "build_sm_nusm_model",
    "derive_sm_nusm_betas",
    "derive_weinberg_1loop_adklr",
    "sympy_buttazzo_quartic_coefficients",
]


@dataclass(frozen=True)
class SMNuSMBetaAudit:
    """First-principles 1-loop and 2-loop SM+nuSM beta functions (without 1/(16 pi^2)^L)."""

    b1_1: float
    b2_1: float
    b3_1: float
    blam_1: float
    bYu_1: np.ndarray
    bYd_1: np.ndarray
    bYe_1: np.ndarray
    bYnu_1: np.ndarray
    bMR_1: np.ndarray
    bWnu_1: np.ndarray
    b1_2: float
    b2_2: float
    b3_2: float
    blam_2: float
    bYu_2: np.ndarray
    bYd_2: np.ndarray
    bYe_2: np.ndarray
    bYnu_2: np.ndarray
    bMR_2: np.ndarray


def _i_ql(c: int, a: int, f: int) -> int:
    return (c * 2 + a) * 3 + f


def _i_uc(c: int, f: int) -> int:
    return 18 + c * 3 + f


def _i_dc(c: int, f: int) -> int:
    return 27 + c * 3 + f


def _i_ll(a: int, f: int) -> int:
    return 36 + a * 3 + f


def _i_ec(f: int) -> int:
    return 42 + f


def _i_nuc(f: int) -> int:
    return 45 + f


def _build_sm_gauge_groups(
    g1: float, g2: float, g3: float
) -> tuple[GaugeGroupSpec, GaugeGroupSpec, GaugeGroupSpec]:
    n_f = 48
    rt35 = np.sqrt(3.0 / 5.0)
    # U(1)_Y (SU(5) GUT-normalized: t^Y = sqrt(3/5) * Y)
    t_u1 = np.zeros((n_f, n_f), dtype=np.complex128)
    for c in range(3):
        for a in range(2):
            for f in range(3):
                t_u1[_i_ql(c, a, f), _i_ql(c, a, f)] = rt35 * (1.0 / 6.0)
        for f in range(3):
            t_u1[_i_uc(c, f), _i_uc(c, f)] = rt35 * (-2.0 / 3.0)
            t_u1[_i_dc(c, f), _i_dc(c, f)] = rt35 * (1.0 / 3.0)
    for a in range(2):
        for f in range(3):
            t_u1[_i_ll(a, f), _i_ll(a, f)] = rt35 * (-0.5)
    for f in range(3):
        t_u1[_i_ec(f), _i_ec(f)] = rt35 * 1.0

    q_h = rt35 * 0.5
    th_u1 = np.zeros((4, 4), dtype=np.complex128)
    th_u1[0, 1], th_u1[1, 0] = -1j * q_h, 1j * q_h
    th_u1[2, 3], th_u1[3, 2] = -1j * q_h, 1j * q_h

    # SU(2)_L (tau^A / 2 on Q_L, L_L; conjugate doublet -tau^{A T} on H)
    paulis = (
        np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128) * 0.5,
        np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128) * 0.5,
        np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128) * 0.5,
    )
    t_su2: list[np.ndarray] = []
    th_su2: list[np.ndarray] = []
    for tau in paulis:
        tf = np.zeros((n_f, n_f), dtype=np.complex128)
        for c in range(3):
            for a in range(2):
                for b in range(2):
                    if abs(tau[a, b]) > 0.0:
                        for f in range(3):
                            tf[_i_ql(c, a, f), _i_ql(c, b, f)] = tau[a, b]
        for a in range(2):
            for b in range(2):
                if abs(tau[a, b]) > 0.0:
                    for f in range(3):
                        tf[_i_ll(a, f), _i_ll(b, f)] = tau[a, b]
        t_su2.append(tf)

        m_c = -1j * tau.T
        r_m = np.zeros((4, 4), dtype=np.float64)
        for p in range(2):
            for q in range(2):
                re_v, im_v = float(np.real(m_c[p, q])), float(np.imag(m_c[p, q]))
                r_m[2 * p, 2 * q] = re_v
                r_m[2 * p, 2 * q + 1] = -im_v
                r_m[2 * p + 1, 2 * q] = im_v
                r_m[2 * p + 1, 2 * q + 1] = re_v
        th_su2.append(-1j * r_m)

    # SU(3)_C (Gell-Mann / 2 on Q_L; -T^{A T} on u^c, d^c)
    gell: list[np.ndarray] = []
    for i in range(3):
        for j in range(i + 1, 3):
            sym_m = np.zeros((3, 3), dtype=np.complex128)
            sym_m[i, j] = sym_m[j, i] = 0.5
            gell.append(sym_m)
            anti_m = np.zeros((3, 3), dtype=np.complex128)
            anti_m[i, j] = -0.5j
            anti_m[j, i] = 0.5j
            gell.append(anti_m)
    gell.append(np.diag([1.0, -1.0, 0.0]).astype(np.complex128) / 2.0)
    gell.append(np.diag([1.0, 1.0, -2.0]).astype(np.complex128) / np.sqrt(12.0))

    t_su3: list[np.ndarray] = []
    th_su3 = tuple(np.zeros((4, 4), dtype=np.complex128) for _ in range(8))
    for lam_a in gell:
        tf = np.zeros((n_f, n_f), dtype=np.complex128)
        for c1 in range(3):
            for c2 in range(3):
                if abs(lam_a[c1, c2]) > 0.0:
                    for a in range(2):
                        for f in range(3):
                            tf[_i_ql(c1, a, f), _i_ql(c2, a, f)] = lam_a[c1, c2]
                if abs(lam_a[c2, c1]) > 0.0:
                    for f in range(3):
                        tf[_i_uc(c1, f), _i_uc(c2, f)] = -lam_a[c2, c1]
                        tf[_i_dc(c1, f), _i_dc(c2, f)] = -lam_a[c2, c1]
        t_su3.append(tf)

    return (
        GaugeGroupSpec("U1", g1, 0.0, 1, (t_u1,), (th_u1,)),
        GaugeGroupSpec("SU2", g2, 2.0, 3, tuple(t_su2), tuple(th_su2)),
        GaugeGroupSpec("SU3", g3, 3.0, 8, tuple(t_su3), th_su3),
    )


def build_sm_nusm_model(
    Yu: np.ndarray,
    Yd: np.ndarray,
    Ye: np.ndarray,
    Ynu: np.ndarray,
    MR: np.ndarray,
    lam: float,
    g1: float,
    g2: float,
    g3: float,
) -> QFTModelSpec:
    """Build explicit 48-Weyl, 4-real-scalar, 12-generator SM+nuSM QFTModelSpec."""
    n_f = 48
    inv_rt2 = 1.0 / np.sqrt(2.0)
    y_list = [np.zeros((n_f, n_f), dtype=np.complex128) for _ in range(4)]

    h_comp = (((0, inv_rt2), (1, 1j * inv_rt2)), ((2, inv_rt2), (3, 1j * inv_rt2)))
    ht_comp = (((2, inv_rt2), (3, -1j * inv_rt2)), ((0, -inv_rt2), (1, 1j * inv_rt2)))

    for a in range(2):
        for f1 in range(3):
            for f2 in range(3):
                for c in range(3):
                    i1, i2 = _i_ql(c, a, f1), _i_uc(c, f2)
                    for s, ph in ht_comp[a]:
                        y_list[s][i1, i2] += Yu[f1, f2] * ph
                        y_list[s][i2, i1] += Yu[f1, f2] * ph
                    i1, i2 = _i_ql(c, a, f1), _i_dc(c, f2)
                    for s, ph in h_comp[a]:
                        y_list[s][i1, i2] += Yd[f1, f2] * ph
                        y_list[s][i2, i1] += Yd[f1, f2] * ph
                i1, i2 = _i_ll(a, f1), _i_ec(f2)
                for s, ph in h_comp[a]:
                    y_list[s][i1, i2] += Ye[f1, f2] * ph
                    y_list[s][i2, i1] += Ye[f1, f2] * ph
                i1, i2 = _i_ll(a, f1), _i_nuc(f2)
                for s, ph in ht_comp[a]:
                    y_list[s][i1, i2] += Ynu[f1, f2] * ph
                    y_list[s][i2, i1] += Ynu[f1, f2] * ph

    m_mat = np.zeros((n_f, n_f), dtype=np.complex128)
    for f1 in range(3):
        for f2 in range(3):
            m_mat[_i_nuc(f1), _i_nuc(f2)] = MR[f1, f2]

    lam4 = np.zeros((4, 4, 4, 4), dtype=np.float64)
    for a in range(4):
        for b in range(4):
            for c in range(4):
                for d in range(4):
                    val = 0.0
                    if a == b and c == d:
                        val += 2.0 * lam
                    if a == c and b == d:
                        val += 2.0 * lam
                    if a == d and b == c:
                        val += 2.0 * lam
                    lam4[a, b, c, d] = val

    return QFTModelSpec(
        yukawas=tuple(y_list),
        groups=_build_sm_gauge_groups(g1, g2, g3),
        mass_matrix=m_mat,
        lam4=lam4,
    )


def derive_weinberg_1loop_adklr(
    g2: float,
    lam: float,
    Yu: np.ndarray,
    Yd: np.ndarray,
    Ye: np.ndarray,
    Ynu: np.ndarray,
    Wnu: np.ndarray,
) -> np.ndarray:
    """Exact 1-loop dim-5 Weinberg operator beta (Antusch et al., PLB 519 (2001) 238).

    In convention V(H) = lam |H|^4 (so lam_ADKLR = 2 lam) and Weyl L-R Yukawas:
      (16 pi^2) dW_nu/dt = (-3 g_2^2 + 4 lam + 2 T) W_nu
                           - (3/2) (H_e W_nu + W_nu H_e^T)
                           + (1/2) (H_nu W_nu + W_nu H_nu^T)
    where T = Tr(3 H_u + 3 H_d + H_e + H_nu) and H_f = Y_f Y_f^dag.
    """
    hu = Yu @ Yu.conj().T
    hd = Yd @ Yd.conj().T
    he = Ye @ Ye.conj().T
    hnu = Ynu @ Ynu.conj().T
    t_trace = float(np.real(np.trace(3.0 * hu + 3.0 * hd + he + hnu)))
    return np.asarray(
        (-3.0 * g2 * g2 + 4.0 * lam + 2.0 * t_trace) * Wnu
        - 1.5 * (he @ Wnu + Wnu @ he.T)
        + 0.5 * (hnu @ Wnu + Wnu @ hnu.T),
        dtype=np.complex128,
    )


def _extract_yukawa_blocks(
    b_list: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project real-scalar beta matrices back to (bYu, bYd, bYe, bYnu) in Weyl L-R basis."""
    inv_rt2 = 1.0 / np.sqrt(2.0)
    byu = np.zeros((3, 3), dtype=np.complex128)
    byd = np.zeros((3, 3), dtype=np.complex128)
    bye = np.zeros((3, 3), dtype=np.complex128)
    bynu = np.zeros((3, 3), dtype=np.complex128)
    for f1 in range(3):
        for f2 in range(3):
            # a=0: H_0 = (p0 + i p1)/sqrt(2), Ht_0 = (p2 - i p3)/sqrt(2)
            byu[f1, f2] = (b_list[2][_i_ql(0, 0, f1), _i_uc(0, f2)] + 1j * b_list[3][_i_ql(0, 0, f1), _i_uc(0, f2)]) * inv_rt2
            byd[f1, f2] = (b_list[0][_i_ql(0, 0, f1), _i_dc(0, f2)] - 1j * b_list[1][_i_ql(0, 0, f1), _i_dc(0, f2)]) * inv_rt2
            bye[f1, f2] = (b_list[0][_i_ll(0, f1), _i_ec(f2)] - 1j * b_list[1][_i_ll(0, f1), _i_ec(f2)]) * inv_rt2
            bynu[f1, f2] = (b_list[2][_i_ll(0, f1), _i_nuc(f2)] + 1j * b_list[3][_i_ll(0, f1), _i_nuc(f2)]) * inv_rt2
    return byu, byd, bye, bynu


def _extract_mr_block(b_mass: np.ndarray) -> np.ndarray:
    bmr = np.zeros((3, 3), dtype=np.complex128)
    for f1 in range(3):
        for f2 in range(3):
            bmr[f1, f2] = b_mass[_i_nuc(f1), _i_nuc(f2)]
    return bmr


def derive_sm_nusm_betas(
    Yu: np.ndarray,
    Yd: np.ndarray,
    Ye: np.ndarray,
    Ynu: np.ndarray,
    MR: np.ndarray,
    Wnu: np.ndarray,
    lam: float,
    g1: float,
    g2: float,
    g3: float,
) -> SMNuSMBetaAudit:
    """Derive all SM+nuSM 1-loop & 2-loop beta functions from first principles."""
    model = build_sm_nusm_model(Yu, Yd, Ye, Ynu, MR, lam, g1, g2, g3)
    res = compute_mv_2loop_betas(model, check_invariants=True)
    assert res.loop1.blam4_1 is not None and res.blam4_2 is not None
    assert res.loop1.bM1 is not None and res.bM2 is not None

    byu_1, byd_1, bye_1, bynu_1 = _extract_yukawa_blocks(res.loop1.bY1)
    byu_2, byd_2, bye_2, bynu_2 = _extract_yukawa_blocks(res.bY2)
    return SMNuSMBetaAudit(
        b1_1=res.loop1.bg1["U1"],
        b2_1=res.loop1.bg1["SU2"],
        b3_1=res.loop1.bg1["SU3"],
        blam_1=float(res.loop1.blam4_1[0, 0, 0, 0]) / 6.0,
        bYu_1=byu_1,
        bYd_1=byd_1,
        bYe_1=bye_1,
        bYnu_1=bynu_1,
        bMR_1=_extract_mr_block(res.loop1.bM1),
        bWnu_1=derive_weinberg_1loop_adklr(g2, lam, Yu, Yd, Ye, Ynu, Wnu),
        b1_2=res.bg2["U1"],
        b2_2=res.bg2["SU2"],
        b3_2=res.bg2["SU3"],
        blam_2=float(res.blam4_2[0, 0, 0, 0]) / 6.0,
        bYu_2=byu_2,
        bYd_2=byd_2,
        bYe_2=bye_2,
        bYnu_2=bynu_2,
        bMR_2=_extract_mr_block(res.bM2),
    )


def sympy_buttazzo_quartic_coefficients() -> dict[str, sp.Rational]:
    """Convert Buttazzo et al. (JHEP 12 (2013) 089, Eq. A.4) g'-basis coefficients to GUT g1."""
    # Buttazzo uses V = lam |H|^4 and hypercharge g'^2 = (3/5) g1^2.
    r = sp.Rational(3, 5)
    return {
        "lam3": sp.Rational(-312),
        "lam2_g1_2": sp.Rational(36) * r,
        "lam2_g2_2": sp.Rational(108),
        "lam_g1_4": sp.Rational(629, 24) * (r**2),
        "lam_g1_2_g2_2": sp.Rational(39, 4) * r,
        "lam_g2_4": sp.Rational(-73, 8),
        "g1_6": sp.Rational(-379, 48) * (r**3),
        "g1_4_g2_2": sp.Rational(-559, 48) * (r**2),
        "g1_2_g2_4": sp.Rational(-289, 48) * r,
        "g2_6": sp.Rational(305, 16),
    }
