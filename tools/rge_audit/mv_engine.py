"""Universal 1-loop & 2-loop Machacek-Vaughn (1983-1985) / Luo-Wang-Xiao (2003) RGE engine.

Independent first-principles tensor-contraction engine for general renormalizable
4D gauge-Yukawa-scalar QFTs in the 2-component Weyl fermion + real scalar convention:
  -L_Y = (1/2) Y^a_{jk} phi_a psi_j psi_k + h.c.    (Y^a = (Y^a)^T, phi_a real)
  -L_m = (1/2) M_{jk} psi_j psi_k + h.c.            (M = M^T)
  V    = (1/4!) lam_{abcd} phi_a phi_b phi_c phi_d  (lam4 totally symmetric, real)
  Gauge invariance: t^{A T} Y^a + Y^a t^A + sum_b theta^A_{ba} Y^b = 0,
  with Hermitian t^A on Weyl fermions and Hermitian, purely imaginary antisymmetric
  theta^A on real scalars.

Zero imports from ``intertwiner``; depends only on ``numpy`` and the stdlib.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .mv_quartic import quartic_1loop_tensor, quartic_2loop_tensor, sym24

__all__ = [
    "GaugeGroupSpec",
    "MV1LoopResult",
    "MV2LoopResult",
    "QFTModelSpec",
    "compute_mv_1loop_betas",
    "compute_mv_2loop_betas",
    "sym24",
    "verify_model_invariants",
]


@dataclass(frozen=True)
class GaugeGroupSpec:
    """Single simple or U(1) gauge factor acting on Weyl fermions and real scalars."""

    name: str
    coupling: float
    c2_adj: float
    dim_adj: int
    t_fermion: tuple[np.ndarray, ...]
    theta_scalar: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class QFTModelSpec:
    """Explicit component-level gauge-Yukawa-scalar QFT specification."""

    yukawas: tuple[np.ndarray, ...]
    groups: tuple[GaugeGroupSpec, ...]
    mass_matrix: np.ndarray | None = None
    lam4: np.ndarray | None = None


@dataclass(frozen=True)
class MV1LoopResult:
    """1-loop Machacek-Vaughn beta functions (without 1/(16 pi^2)) and 2-loop gauge Y4."""

    bg1: dict[str, float]
    bY1: tuple[np.ndarray, ...]
    bM1: np.ndarray | None
    blam4_1: np.ndarray | None
    y4_gauge: dict[str, float]


@dataclass(frozen=True)
class MV2LoopResult:
    """1-loop and 2-loop Machacek-Vaughn beta functions (without loop factors)."""

    loop1: MV1LoopResult
    bg2: dict[str, float]
    bY2: tuple[np.ndarray, ...]
    bM2: np.ndarray | None
    blam4_2: np.ndarray | None


@dataclass(frozen=True)
class _GroupSummary:
    name: str
    g: float
    c2g: float
    dimg: int
    c2f_a: np.ndarray
    c2s_a: np.ndarray
    s2f_a: float
    s2s_a: float
    t_fermion: tuple[np.ndarray, ...]
    theta_scalar: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class _YukawaInvariants:
    y2_f: np.ndarray
    y2_ft: np.ndarray
    h2_f: np.ndarray
    h2_ft: np.ndarray
    y2_ff: np.ndarray
    y2_fft: np.ndarray
    y2_s: np.ndarray
    y2_fg: np.ndarray
    h2_s: np.ndarray
    hb2_s: np.ndarray


def verify_model_invariants(model: QFTModelSpec, *, tol: float = 1e-12) -> None:
    """Assert Yukawa symmetry, scalar generator Hermiticity/antisymmetry, and gauge invariance."""
    n_s = len(model.yukawas)
    if n_s == 0:
        raise ValueError("Model must contain at least one real scalar.")
    n_f = model.yukawas[0].shape[0]
    for idx, ya in enumerate(model.yukawas):
        if ya.shape != (n_f, n_f):
            raise ValueError(f"Yukawa matrix {idx} has shape {ya.shape}, expected {(n_f, n_f)}.")
        if float(np.max(np.abs(ya - ya.T))) > tol:
            raise ValueError(f"Yukawa matrix {idx} is not symmetric.")
    if model.mass_matrix is not None:
        if float(np.max(np.abs(model.mass_matrix - model.mass_matrix.T))) > tol:
            raise ValueError("Fermion mass matrix is not symmetric.")
    for grp in model.groups:
        if len(grp.t_fermion) != grp.dim_adj or len(grp.theta_scalar) != grp.dim_adj:
            raise ValueError(f"Group {grp.name} generator count does not match dim_adj={grp.dim_adj}.")
        for gen_idx, (tf, th) in enumerate(zip(grp.t_fermion, grp.theta_scalar, strict=True)):
            if float(np.max(np.abs(tf - tf.conj().T))) > tol:
                raise ValueError(f"Group {grp.name} fermion generator {gen_idx} is not Hermitian.")
            if float(np.max(np.abs(th - th.conj().T))) > tol or float(np.max(np.abs(th + th.T))) > tol:
                raise ValueError(
                    f"Group {grp.name} scalar generator {gen_idx} is not Hermitian antisymmetric."
                )
            for a in range(n_s):
                ya = model.yukawas[a]
                scalar_rot = sum((th[b, a] * model.yukawas[b] for b in range(n_s)), np.zeros_like(ya))
                residual = float(np.max(np.abs(tf.T @ ya + ya @ tf + scalar_rot)))
                if residual > tol:
                    raise ValueError(
                        f"Gauge invariance violated for group={grp.name} gen={gen_idx} scalar={a}: "
                        f"residual={residual:.3e}"
                    )


def _summarize_groups(
    groups: Sequence[GaugeGroupSpec], n_f: int, n_s: int
) -> tuple[list[_GroupSummary], np.ndarray, np.ndarray]:
    c2_f = np.zeros((n_f, n_f), dtype=np.complex128)
    c2_s = np.zeros((n_s, n_s), dtype=np.float64)
    summaries: list[_GroupSummary] = []
    for grp in groups:
        c2f_a = sum((t @ t for t in grp.t_fermion), np.zeros((n_f, n_f), dtype=np.complex128))
        c2s_a = sum((np.real(th @ th) for th in grp.theta_scalar), np.zeros((n_s, n_s), dtype=np.float64))
        s2f_a = float(np.real(np.trace(c2f_a))) / float(grp.dim_adj)
        s2s_a = float(np.real(np.trace(c2s_a))) / float(grp.dim_adj)
        g2 = grp.coupling * grp.coupling
        c2_f += g2 * c2f_a
        c2_s += g2 * c2s_a
        summaries.append(
            _GroupSummary(
                name=grp.name,
                g=grp.coupling,
                c2g=grp.c2_adj,
                dimg=grp.dim_adj,
                c2f_a=c2f_a,
                c2s_a=c2s_a,
                s2f_a=s2f_a,
                s2s_a=s2s_a,
                t_fermion=grp.t_fermion,
                theta_scalar=grp.theta_scalar,
            )
        )
    return summaries, c2_f, c2_s


def _compute_yukawa_invariants(
    yukawas: Sequence[np.ndarray], c2_f: np.ndarray, *, need_2loop: bool
) -> _YukawaInvariants:
    n_s = len(yukawas)
    n_f = yukawas[0].shape[0]
    y2_f = sum((yb @ yb.conj().T for yb in yukawas), np.zeros((n_f, n_f), dtype=np.complex128))
    y2_ft = sum((yb.conj().T @ yb for yb in yukawas), np.zeros((n_f, n_f), dtype=np.complex128))

    y2_s = np.zeros((n_s, n_s), dtype=np.float64)
    for a in range(n_s):
        ya_dag = yukawas[a].conj().T
        for b in range(a, n_s):
            val = float(np.real(np.trace(ya_dag @ yukawas[b])))
            y2_s[a, b] = val
            y2_s[b, a] = val

    if not need_2loop:
        zero_f = np.zeros((n_f, n_f), dtype=np.complex128)
        zero_s = np.zeros((n_s, n_s), dtype=np.float64)
        return _YukawaInvariants(y2_f, y2_ft, zero_f, zero_f, zero_f, zero_f, y2_s, zero_s, zero_s, zero_s)

    h2_f = sum((yb @ y2_ft @ yb.conj().T for yb in yukawas), np.zeros((n_f, n_f), dtype=np.complex128))
    h2_ft = sum((yb.conj().T @ y2_f @ yb for yb in yukawas), np.zeros((n_f, n_f), dtype=np.complex128))
    y2_ff = sum((yb @ c2_f.T @ yb.conj().T for yb in yukawas), np.zeros((n_f, n_f), dtype=np.complex128))
    y2_fft = sum((yb.conj().T @ c2_f @ yb for yb in yukawas), np.zeros((n_f, n_f), dtype=np.complex128))

    y2_fg = np.zeros((n_s, n_s), dtype=np.float64)
    h2_s = np.zeros((n_s, n_s), dtype=np.float64)
    hb2_s = np.zeros((n_s, n_s), dtype=np.float64)
    for a in range(n_s):
        ya = yukawas[a]
        for b in range(a, n_s):
            yb = yukawas[b]
            fg_ab = 0.5 * float(np.real(np.trace(c2_f @ (ya @ yb.conj().T + yb @ ya.conj().T))))
            h2_ab = 0.5 * float(
                np.real(np.trace(ya @ y2_ft @ yb.conj().T + yb @ y2_ft @ ya.conj().T))
            )
            hb_val = 0.0
            for yc in yukawas:
                hb_val += float(np.real(np.trace(ya @ yc.conj().T @ yb @ yc.conj().T)))
            y2_fg[a, b] = y2_fg[b, a] = fg_ab
            h2_s[a, b] = h2_s[b, a] = h2_ab
            hb2_s[a, b] = hb2_s[b, a] = hb_val
    return _YukawaInvariants(y2_f, y2_ft, h2_f, h2_ft, y2_ff, y2_fft, y2_s, y2_fg, h2_s, hb2_s)


def _yukawa_1loop_matrix(
    target: np.ndarray,
    yukawas: Sequence[np.ndarray],
    c2_f: np.ndarray,
    inv: _YukawaInvariants,
    scalar_idx: int | None,
) -> np.ndarray:
    """Evaluate 1-loop MV II beta for Yukawa Y^a (scalar_idx=a) or mass M (scalar_idx=None)."""
    term = 0.5 * (inv.y2_f @ target + target @ inv.y2_ft) - 3.0 * (c2_f @ target + target @ c2_f.T)
    for b, yb in enumerate(yukawas):
        term += 2.0 * (yb @ target.conj().T @ yb)
        if scalar_idx is not None and abs(inv.y2_s[b, scalar_idx]) > 0.0:
            term += inv.y2_s[b, scalar_idx] * yb
    return np.asarray(term, dtype=np.complex128)


def _yukawa_2loop_matrix(
    target: np.ndarray,
    yukawas: Sequence[np.ndarray],
    summaries: Sequence[_GroupSummary],
    c2_f: np.ndarray,
    c2_s: np.ndarray,
    inv: _YukawaInvariants,
    lam4: np.ndarray | None,
    scalar_idx: int | None,
) -> np.ndarray:
    """Evaluate exact 2-loop MV II / LWX Eq. (29) beta for Y^a (scalar_idx=a) or M (None)."""
    n_s = len(yukawas)
    # 1. Pure-Yukawa fermion wave-function and 1PI diagrams
    t2 = -0.125 * (inv.h2_f @ target + target @ inv.h2_ft)
    for b, yb in enumerate(yukawas):
        t2 -= yb @ inv.y2_ft @ target.conj().T @ yb + yb @ target.conj().T @ inv.y2_f @ yb
        if scalar_idx is not None:
            t2 += (-1.5 * inv.h2_s[b, scalar_idx] - inv.hb2_s[b, scalar_idx]) * yb
            t2 += 5.0 * inv.y2_fg[b, scalar_idx] * yb
        for c, yc in enumerate(yukawas):
            t2 += 2.0 * (yb @ yc.conj().T @ target @ yb.conj().T @ yc)
            t2 -= 2.0 * (yb @ yc.conj().T @ target @ yc.conj().T @ yb)
            y2s_bc = inv.y2_s[b, c]
            if abs(y2s_bc) > 0.0:
                t2 -= 2.0 * y2s_bc * (yb @ target.conj().T @ yc)
                t2 -= 0.75 * y2s_bc * (yb @ yc.conj().T @ target + target @ yb.conj().T @ yc)

    # 2. Quartic-Yukawa diagrams (only when external leg is a propagating scalar)
    if scalar_idx is not None and lam4 is not None:
        for b in range(n_s):
            l2_ab = float(np.einsum("cde,cde->", lam4[scalar_idx], lam4[b]))
            if abs(l2_ab) > 0.0:
                t2 += (l2_ab / 12.0) * yukawas[b]
            for c in range(n_s):
                for d in range(n_s):
                    l_abcd = float(lam4[scalar_idx, b, c, d])
                    if abs(l_abcd) > 0.0:
                        t2 -= 2.0 * l_abcd * (yukawas[b] @ yukawas[c].conj().T @ yukawas[d])

    # 3. Gauge-Yukawa (g^2 Y^3) terms — certified to 1e-14 on N=1 SUSY + SM
    t2 += -1.75 * (c2_f @ inv.y2_f @ target + target @ inv.y2_ft @ c2_f.T)
    t2 += 3.0 * (inv.y2_f @ target @ c2_f.T + c2_f @ target @ inv.y2_ft)
    t2 += 2.75 * (inv.y2_ff @ target + target @ inv.y2_fft)
    for b, yb in enumerate(yukawas):
        t2 += 3.0 * (c2_f @ yb @ target.conj().T @ yb + yb @ target.conj().T @ yb @ c2_f.T)
        t2 += 5.0 * (yb @ c2_f.T @ target.conj().T @ yb + yb @ target.conj().T @ c2_f @ yb)
        if scalar_idx is not None and abs(c2_s[scalar_idx, b]) > 0.0:
            t2 -= 3.0 * c2_s[scalar_idx, b] * (inv.y2_f @ yb + yb @ inv.y2_ft)
        for c, yc in enumerate(yukawas):
            c2s_bc = c2_s[b, c]
            if abs(c2s_bc) > 0.0:
                t2 += 1.5 * c2s_bc * (yb @ yc.conj().T @ target + target @ yb.conj().T @ yc)
                t2 -= 6.0 * c2s_bc * (yb @ target.conj().T @ yc)

    if scalar_idx is not None:
        for grp in summaries:
            g2 = grp.g * grp.g
            if g2 == 0.0:
                continue
            for th in grp.theta_scalar:
                for b in range(n_s):
                    for c in range(n_s):
                        for d in range(n_s):
                            weight = th[b, scalar_idx] * th[d, c] - th[d, scalar_idx] * th[c, b]
                            if abs(weight) > 0.0:
                                t2 += (6.0 * g2 * weight) * (yukawas[b] @ yukawas[c].conj().T @ yukawas[d])

    # 4. Pure-gauge (g^4 Y) terms
    t2 += -1.5 * (c2_f @ c2_f @ target + target @ c2_f.T @ c2_f.T)
    if scalar_idx is not None:
        c2s_sq = c2_s @ c2_s
        for b, yb in enumerate(yukawas):
            if abs(c2_s[scalar_idx, b]) > 0.0:
                t2 += 6.0 * c2_s[scalar_idx, b] * (c2_f @ yb + yb @ c2_f.T)
            if abs(c2s_sq[scalar_idx, b]) > 0.0:
                t2 -= 10.5 * c2s_sq[scalar_idx, b] * yb
    for grp in summaries:
        g4 = grp.g**4
        if g4 == 0.0:
            continue
        f_coeff = (-97.0 / 6.0) * grp.c2g + (5.0 / 3.0) * grp.s2f_a + (11.0 / 12.0) * grp.s2s_a
        t2 += (g4 * f_coeff) * (grp.c2f_a @ target + target @ grp.c2f_a.T)
        if scalar_idx is not None:
            s_coeff = (49.0 / 4.0) * grp.c2g - grp.s2f_a - 0.25 * grp.s2s_a
            for b, yb in enumerate(yukawas):
                if abs(grp.c2s_a[scalar_idx, b]) > 0.0:
                    t2 += (g4 * s_coeff * grp.c2s_a[scalar_idx, b]) * yb
    return np.asarray(t2, dtype=np.complex128)


def compute_mv_1loop_betas(model: QFTModelSpec, *, check_invariants: bool = True) -> MV1LoopResult:
    """Compute exact 1-loop Machacek-Vaughn betas and 2-loop gauge Yukawa trace vector Y4."""
    if check_invariants:
        verify_model_invariants(model)
    n_s = len(model.yukawas)
    n_f = model.yukawas[0].shape[0]
    summaries, c2_f, c2_s = _summarize_groups(model.groups, n_f, n_s)
    inv = _compute_yukawa_invariants(model.yukawas, c2_f, need_2loop=False)

    bg1: dict[str, float] = {}
    y4_gauge: dict[str, float] = {}
    t_s_scaled: list[np.ndarray] = []
    for grp in summaries:
        bg1[grp.name] = -(grp.g**3) * (
            (11.0 / 3.0) * grp.c2g - (2.0 / 3.0) * grp.s2f_a - (1.0 / 6.0) * grp.s2s_a
        )
        y4_gauge[grp.name] = float(np.real(np.trace(grp.c2f_a @ inv.y2_f))) / float(grp.dimg)
        for th in grp.theta_scalar:
            t_s_scaled.append(grp.g * th)

    by1 = tuple(
        _yukawa_1loop_matrix(model.yukawas[a], model.yukawas, c2_f, inv, a) for a in range(n_s)
    )
    bm1 = (
        _yukawa_1loop_matrix(model.mass_matrix, model.yukawas, c2_f, inv, None)
        if model.mass_matrix is not None
        else None
    )
    blam4_1 = (
        quartic_1loop_tensor(model.lam4, model.yukawas, c2_s, inv.y2_s, t_s_scaled)[0]
        if model.lam4 is not None
        else None
    )
    return MV1LoopResult(bg1=bg1, bY1=by1, bM1=bm1, blam4_1=blam4_1, y4_gauge=y4_gauge)


def compute_mv_2loop_betas(model: QFTModelSpec, *, check_invariants: bool = True) -> MV2LoopResult:
    """Compute exact 1-loop and 2-loop Machacek-Vaughn betas for a general QFT."""
    if check_invariants:
        verify_model_invariants(model)
    n_s = len(model.yukawas)
    n_f = model.yukawas[0].shape[0]
    summaries, c2_f, c2_s = _summarize_groups(model.groups, n_f, n_s)
    inv = _compute_yukawa_invariants(model.yukawas, c2_f, need_2loop=True)

    bg1: dict[str, float] = {}
    bg2: dict[str, float] = {}
    y4_gauge: dict[str, float] = {}
    t_f_scaled: list[np.ndarray] = []
    t_s_scaled: list[np.ndarray] = []
    gen_meta: list[tuple[int, float, float, float, float]] = []
    for g_idx, grp in enumerate(summaries):
        g2 = grp.g * grp.g
        y4_val = float(np.real(np.trace(grp.c2f_a @ inv.y2_f))) / float(grp.dimg)
        y4_gauge[grp.name] = y4_val
        bg1[grp.name] = -(grp.g**3) * (
            (11.0 / 3.0) * grp.c2g - (2.0 / 3.0) * grp.s2f_a - (1.0 / 6.0) * grp.s2s_a
        )
        bg2[grp.name] = -(grp.g**3) * (
            (34.0 / 3.0) * (grp.c2g**2) * g2
            - (10.0 / 3.0) * grp.c2g * grp.s2f_a * g2
            - (1.0 / 3.0) * grp.c2g * grp.s2s_a * g2
            - (2.0 / grp.dimg) * float(np.real(np.trace(grp.c2f_a @ c2_f)))
            - (2.0 / grp.dimg) * float(np.real(np.trace(grp.c2s_a @ c2_s)))
            + y4_val
        )
        for tf, th in zip(grp.t_fermion, grp.theta_scalar, strict=True):
            t_f_scaled.append(grp.g * tf)
            t_s_scaled.append(grp.g * th)
            gen_meta.append((g_idx, grp.g, grp.c2g, grp.s2f_a, grp.s2s_a))

    by1 = tuple(
        _yukawa_1loop_matrix(model.yukawas[a], model.yukawas, c2_f, inv, a) for a in range(n_s)
    )
    bm1 = (
        _yukawa_1loop_matrix(model.mass_matrix, model.yukawas, c2_f, inv, None)
        if model.mass_matrix is not None
        else None
    )
    by2 = tuple(
        _yukawa_2loop_matrix(model.yukawas[a], model.yukawas, summaries, c2_f, c2_s, inv, model.lam4, a)
        for a in range(n_s)
    )
    bm2 = (
        _yukawa_2loop_matrix(model.mass_matrix, model.yukawas, summaries, c2_f, c2_s, inv, model.lam4, None)
        if model.mass_matrix is not None
        else None
    )

    blam4_1: np.ndarray | None = None
    blam4_2: np.ndarray | None = None
    if model.lam4 is not None:
        blam4_1, m_ab = quartic_1loop_tensor(model.lam4, model.yukawas, c2_s, inv.y2_s, t_s_scaled)
        g_c2g_c2s = sum((grp.g**4 * grp.c2g * grp.c2s_a for grp in summaries), np.zeros((n_s, n_s), dtype=np.float64))
        g_s2f_c2s = sum((grp.g**4 * grp.s2f_a * grp.c2s_a for grp in summaries), np.zeros((n_s, n_s), dtype=np.float64))
        g_s2s_c2s = sum((grp.g**4 * grp.s2s_a * grp.c2s_a for grp in summaries), np.zeros((n_s, n_s), dtype=np.float64))
        blam4_2 = quartic_2loop_tensor(
            model.lam4,
            model.yukawas,
            c2_s,
            inv.y2_f,
            inv.y2_s,
            inv.y2_fg,
            inv.h2_s,
            inv.hb2_s,
            g_c2g_c2s,
            g_s2f_c2s,
            g_s2s_c2s,
            m_ab,
            t_f_scaled,
            t_s_scaled,
            gen_meta,
        )

    loop1 = MV1LoopResult(bg1=bg1, bY1=by1, bM1=bm1, blam4_1=blam4_1, y4_gauge=y4_gauge)
    return MV2LoopResult(loop1=loop1, bg2=bg2, bY2=by2, bM2=bm2, blam4_2=blam4_2)
