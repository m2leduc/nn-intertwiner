from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

from intertwiner._shared import attach_ivp_event_attrs

from .models import (
    FieldKind,
    JetSpaceSample,
    RGFlowSample,
    RGSystemSpec,
    U1KineticMixingTensors,
)

# =============================================================================
# Upper-Triangular 2x2 Multi-U(1) Kinetic Mixing RG Solver
# (Fonseca, Malinsky, Porod & Staub 2012, Phys. Lett. B 705, 390; arXiv:1107.2670)
# =============================================================================


@dataclass(frozen=True)
class KineticMixingSample:
    """Upper-triangular 2x2 U(1) coupling matrix G = [[g11, g12], [0, g22]] at t = ln(mu)."""

    scale_log_mu: float
    simple_couplings_a: dict[str, float]
    u1_names: tuple[str, str]
    g11: float
    g12: float
    g22: float
    a11: float
    a12: float
    a22: float

    @property
    def mixing_angle_rad(self) -> float:
        """Abelian mixing angle atan2(g12, g11) in the upper-triangular basis."""
        return math.atan2(self.g12, self.g11)


def A_from_upper_triangular_G(g11: float, g12: float, g22: float) -> tuple[float, float, float]:
    """Convert upper-triangular G = [[g11, g12], [0, g22]] to A = G G^T / (16 pi^2)."""
    inv_16pi2 = 1.0 / (16.0 * (math.pi**2))
    a11 = (g11 * g11 + g12 * g12) * inv_16pi2
    a12 = (g12 * g22) * inv_16pi2
    a22 = (g22 * g22) * inv_16pi2
    return a11, a12, a22


def upper_triangular_G_from_A(a11: float, a12: float, a22: float) -> tuple[float, float, float]:
    """
    Recover the unique upper-triangular coupling matrix G = [[g11, g12], [0, g22]]
    (g11 > 0, g22 > 0) satisfying A = G G^T / (16 pi^2) for symmetric positive-definite A.
    """
    if (not math.isfinite(a11)) or (not math.isfinite(a12)) or (not math.isfinite(a22)):
        raise ValueError(f"Non-finite abelian coupling matrix entries: ({a11}, {a12}, {a22}).")
    if a22 <= 0.0:
        raise ValueError(f"Abelian coupling matrix not positive definite: a22={a22} <= 0.")
    det_a = a11 * a22 - a12 * a12
    if det_a <= 0.0:
        raise ValueError(
            f"Abelian coupling matrix not positive definite: det(A)={det_a} <= 0."
        )
    four_pi = 4.0 * math.pi
    sqrt_a22 = math.sqrt(a22)
    g22 = four_pi * sqrt_a22
    g12 = four_pi * (a12 / sqrt_a22)
    g11 = four_pi * math.sqrt(det_a / a22)
    return g11, g12, g22


def evaluate_kinetic_mixing_beta_fp64(
    a_simple: Sequence[float],
    a11: float,
    a12: float,
    a22: float,
    rg: RGSystemSpec,
    loop_order: Literal[1, 2],
) -> tuple[list[float], float, float, float]:
    """
    Evaluate exact O(2)-covariant Fonseca-Malinsky-Porod-Staub (2012) 1-loop and
    pure-gauge 2-loop RG beta functions in loop variables:
      da_I/dt = 2 a_I^2 [ b_I + sum_J B_IJ a_J + sum_{a,b} B^(2,na<-u1)_{I,ab} A_{ab} ]
      dA/dt   = 2 A [ B^(1) + sum_I B^(2,u1<-na)_I a_I + B^(2,u1<-u1)(A) ] A
    where A = G G^T / (16 pi^2) is basis-invariant and in bijection with upper-triangular G.
    """
    tensors = rg.u1_kinetic_mixing_tensors
    if tensors is None or len(tensors.u1_names) != 2:
        raise NotImplementedError(
            f"Stage '{rg.stage_name}' lacks 2x2 U1KineticMixingTensors for multi-U(1) evolution."
        )
    n_s = len(tensors.simple_names)
    if len(a_simple) != n_s:
        raise ValueError(f"Expected {n_s} simple couplings, got {len(a_simple)}.")

    A_mat = ((a11, a12), (a12, a22))
    da_simple = [0.0] * n_s
    for idx_i, name_i in enumerate(tensors.simple_names):
        ai_sq = a_simple[idx_i] * a_simple[idx_i]
        val = 2.0 * float(rg.one_loop_b[name_i]) * ai_sq
        if loop_order == 2:
            b_row = rg.two_loop_B[name_i]
            dot_na = 0.0
            for idx_j, name_j in enumerate(tensors.simple_names):
                dot_na += float(b_row[name_j]) * a_simple[idx_j]
            b2_su = tensors.b2_simple_from_u1_norm[idx_i]
            dot_u1 = (
                b2_su[0][0] * a11
                + 2.0 * b2_su[0][1] * a12
                + b2_su[1][1] * a22
            )
            val += 2.0 * ai_sq * (dot_na + dot_u1)
        da_simple[idx_i] = val

    # Symmetric 2x2 anomalous-dimension matrix M = B^(1) + B^(2)
    m00 = tensors.b1_u1_norm[0][0]
    m01 = tensors.b1_u1_norm[0][1]
    m11 = tensors.b1_u1_norm[1][1]
    if loop_order == 2:
        for idx_i in range(n_s):
            ai = a_simple[idx_i]
            b2_us = tensors.b2_u1_from_simple_norm[idx_i]
            m00 += b2_us[0][0] * ai
            m01 += b2_us[0][1] * ai
            m11 += b2_us[1][1] * ai
        t4 = tensors.b2_u1_quartic_norm
        for c in range(2):
            for d in range(2):
                acd = A_mat[c][d]
                m00 += t4[0][0][c][d] * acd
                m01 += t4[0][1][c][d] * acd
                m11 += t4[1][1][c][d] * acd

    # Compute dA/dt = 2 A M A (strictly symmetric)
    am00 = a11 * m00 + a12 * m01
    am01 = a11 * m01 + a12 * m11
    am10 = a12 * m00 + a22 * m01
    am11 = a12 * m01 + a22 * m11

    da11 = 2.0 * (am00 * a11 + am01 * a12)
    da12 = 2.0 * (am00 * a12 + am01 * a22)
    da22 = 2.0 * (am10 * a12 + am11 * a22)
    return da_simple, da11, da12, da22


def evaluate_upper_triangular_G_beta_fp64(
    a_simple: Sequence[float],
    g11: float,
    g12: float,
    g22: float,
    rg: RGSystemSpec,
    loop_order: Literal[1, 2],
) -> tuple[list[float], float, float, float]:
    """
    Evaluate exact Fonseca-Malinsky-Porod-Staub (2012) upper-triangular coupling ODEs
    (dg11/dt, dg12/dt, dg22/dt) directly for G = [[g11, g12], [0, g22]].
    """
    a11, a12, a22 = A_from_upper_triangular_G(g11, g12, g22)
    da_simple, da11, da12, da22 = evaluate_kinetic_mixing_beta_fp64(
        a_simple, a11, a12, a22, rg, loop_order
    )
    sixteen_pi2 = 16.0 * (math.pi**2)
    if abs(g22) <= 1e-30 or abs(g11) <= 1e-30:
        raise ValueError(f"Degenerate upper-triangular couplings g11={g11}, g22={g22}.")
    dg22 = (sixteen_pi2 * da22) / (2.0 * g22)
    dg12 = (sixteen_pi2 * da12 - g12 * dg22) / g22
    dg11 = (sixteen_pi2 * da11 - 2.0 * g12 * dg12) / (2.0 * g11)
    return da_simple, dg11, dg12, dg22


def _rk4_km_fp64(
    y0: list[float],
    t_grid: Sequence[float],
    rhs: Any,
    substeps_per_interval: int,
    blowup_cap: float,
) -> tuple[list[tuple[float, list[float]]], bool]:
    y = list(y0)
    out: list[tuple[float, list[float]]] = [(float(t_grid[0]), list(y))]
    if any((not math.isfinite(v)) or abs(v) >= blowup_cap for v in y):
        return out, True
    for idx in range(len(t_grid) - 1):
        t0, t1 = float(t_grid[idx]), float(t_grid[idx + 1])
        h = (t1 - t0) / substeps_per_interval
        for _ in range(substeps_per_interval):
            k1 = rhs(y)
            k2 = rhs([y[i] + 0.5 * h * k1[i] for i in range(len(y))])
            k3 = rhs([y[i] + 0.5 * h * k2[i] for i in range(len(y))])
            k4 = rhs([y[i] + h * k3[i] for i in range(len(y))])
            y = [
                y[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
                for i in range(len(y))
            ]
            if any((not math.isfinite(v)) or abs(v) > blowup_cap for v in y):
                return out, True
        out.append((t1, list(y)))
    return out, False


def simulate_rg_trajectories_kinetic_mixing(
    rg: RGSystemSpec,
    initial_a: dict[str, float],
    t_span: tuple[float, float],
    *,
    initial_g_mix: float = 0.0,
    num_points: int = 200,
    loop_order: Literal[1, 2] = 2,
    jet_order: int = 1,
    substeps_per_interval: int = 16,
    blowup_cap: float = 1e2,
    raise_on_landau_pole: bool = True,  # fail closed by default: never silently truncate at a pole
) -> tuple[list[RGFlowSample], list[JetSpaceSample], list[KineticMixingSample]]:
    """
    Integrate 1-loop or pure-gauge 2-loop RG equations for a gauge group with two
    kinetically mixed U(1) factors (e.g. U(1)_R x U(1)_{B-L}) in the canonical
    upper-triangular Fonseca-Malinsky-Porod-Staub (2012) parametrization.

    Initial condition:
      - Simple factors: a_I(t0) = initial_a[name]
      - Abelian diagonal: g11(t0) = 4*pi*sqrt(initial_a[u1_0]),
                          g22(t0) = 4*pi*sqrt(initial_a[u1_1]),
                          g12(t0) = initial_g_mix (default 0.0 at UV matching scale).
    """
    tensors = rg.u1_kinetic_mixing_tensors
    if tensors is None or len(tensors.u1_names) != 2:
        raise NotImplementedError(
            f"Stage '{rg.stage_name}' requires exactly 2 U(1) factors with "
            "U1KineticMixingTensors for upper-triangular kinetic mixing evolution."
        )
    if num_points < 2:
        raise ValueError("num_points must be >= 2.")
    if jet_order < 0:
        raise ValueError(f"jet_order must be >= 0, got {jet_order}.")
    if substeps_per_interval <= 0:
        raise ValueError(f"substeps_per_interval must be >= 1, got {substeps_per_interval}.")

    s_names = list(tensors.simple_names)
    u0_name, u1_name = tensors.u1_names[0], tensors.u1_names[1]
    mix_name = f"{u0_name}__x__{u1_name}"
    n_s = len(s_names)

    a_u0_init = float(initial_a[u0_name])
    a_u1_init = float(initial_a[u1_name])
    if a_u0_init <= 0.0 or a_u1_init <= 0.0:
        raise ValueError(f"Initial U(1) loop couplings must be > 0, got ({a_u0_init}, {a_u1_init}).")
    g11_0 = 4.0 * math.pi * math.sqrt(a_u0_init)
    g22_0 = 4.0 * math.pi * math.sqrt(a_u1_init)
    a11_0, a12_0, a22_0 = A_from_upper_triangular_G(g11_0, float(initial_g_mix), g22_0)
    y0 = [float(initial_a[n]) for n in s_names] + [a11_0, a12_0, a22_0]

    t_start, t_end = float(t_span[0]), float(t_span[1])
    dt = (t_end - t_start) / (num_points - 1)
    t_grid = [t_start + k * dt for k in range(num_points)]

    def rhs(y: list[float]) -> list[float]:
        da_s, da11, da12, da22 = evaluate_kinetic_mixing_beta_fp64(
            y[:n_s], y[n_s], y[n_s + 1], y[n_s + 2], rg, loop_order
        )
        return da_s + [da11, da12, da22]

    states: list[tuple[float, list[float]]]
    hit_landau = False
    landau_t: float | None = None
    if any((not math.isfinite(v)) or abs(v) >= blowup_cap for v in y0):
        states = [(t_start, list(y0))]
        hit_landau = True
        landau_t = t_start
    else:
        try:
            from scipy.integrate import solve_ivp

            def landau_event(_t: float, y: Any) -> float:
                return blowup_cap - max(abs(float(v)) for v in y)

            attach_ivp_event_attrs(landau_event, terminal=True, direction=-1)

            sol = solve_ivp(
                lambda _t, y: rhs([float(v) for v in y]),
                (t_start, t_end),
                y0,
                method="DOP853",
                t_eval=t_grid,
                rtol=1e-12,
                atol=1e-14,
                events=landau_event,
            )
            hit_landau = bool(sol.t_events and len(sol.t_events[0]) > 0)
            if hit_landau:
                landau_t = float(sol.t_events[0][0])
            if (not sol.success) and (not hit_landau):
                raise RuntimeError(f"Kinetic-mixing RG integration failed: {sol.message}")
            states = [
                (float(sol.t[col]), [float(sol.y[row, col]) for row in range(len(y0))])
                for col in range(len(sol.t))
            ]
        except ImportError:
            states, hit_landau = _rk4_km_fp64(y0, t_grid, rhs, substeps_per_interval, blowup_cap)
            if hit_landau and states:
                landau_t = states[-1][0]

    if hit_landau:
        msg = (
            f"Kinetic-mixing RG integration for stage '{rg.stage_name}' hit Landau pole "
            f"(|a| >= {blowup_cap}) near t={landau_t:.4f}."
            if landau_t is not None
            else f"Kinetic-mixing RG integration for stage '{rg.stage_name}' hit Landau pole."
        )
        if raise_on_landau_pole:
            raise RuntimeError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)

    all_keys = s_names + [u0_name, mix_name, u1_name]
    rg_samples: list[RGFlowSample] = []
    jet_samples: list[JetSpaceSample] = []
    km_samples: list[KineticMixingSample] = []

    for t_val, y_vec in states:
        dy = rhs(y_vec)
        a11, a12, a22 = y_vec[n_s], y_vec[n_s + 1], y_vec[n_s + 2]
        g11, g12, g22 = upper_triangular_G_from_A(a11, a12, a22)
        couplings = {all_keys[i]: y_vec[i] for i in range(len(all_keys))}
        betas = {all_keys[i]: dy[i] for i in range(len(all_keys))}
        rg_samples.append(
            RGFlowSample(scale_log_mu=t_val, couplings=couplings, beta_estimates=betas)
        )
        jets_dict = {
            all_keys[i]: ([y_vec[i]] if jet_order == 0 else [y_vec[i], dy[i]])
            for i in range(len(all_keys))
        }
        jet_samples.append(
            JetSpaceSample(
                scale_log_mu=t_val,
                jet_order=min(jet_order, 1),
                jets=jets_dict,
            )
        )
        km_samples.append(
            KineticMixingSample(
                scale_log_mu=t_val,
                simple_couplings_a={s_names[i]: y_vec[i] for i in range(n_s)},
                u1_names=(u0_name, u1_name),
                g11=g11,
                g12=g12,
                g22=g22,
                a11=a11,
                a12=a12,
                a22=a22,
            )
        )

    return rg_samples, jet_samples, km_samples


def build_u1_kinetic_mixing_tensors(
    simple_names: Sequence[str],
    u1_names: Sequence[str],
    u1_k_fracs: Sequence[Fraction],
    km_terms: Sequence[
        tuple[FieldKind, int, int, Sequence[Fraction], Sequence[Fraction], Sequence[Fraction]]
    ],
) -> U1KineticMixingTensors | None:
    """
    Assemble GUT-normalized 1-loop and pure-gauge 2-loop kinetic mixing tensors from
    matter records ``(field_kind, multiplicity, tot_dim, dt_simple, c2_simple, q_fracs)``.
    Returns None when fewer than 2 U(1) factors are present.
    """
    n_u1 = len(u1_names)
    if n_u1 < 2:
        return None
    n_s = len(simple_names)
    inv_sqrt_k = [1.0 / math.sqrt(float(k)) for k in u1_k_fracs]

    b1 = [[0.0] * n_u1 for _ in range(n_u1)]
    b2_su = [[[0.0] * n_u1 for _ in range(n_u1)] for _ in range(n_s)]
    b2_us = [[[0.0] * n_u1 for _ in range(n_u1)] for _ in range(n_s)]
    b2_q = [[[[0.0] * n_u1 for _ in range(n_u1)] for _ in range(n_u1)] for _ in range(n_u1)]

    for field_kind, multiplicity, tot_dim, dt_simple, c2_simple, q_fracs in km_terms:
        if multiplicity == 0:
            continue
        if field_kind == "weyl_fermion":
            w1, w2_cas = 2.0 / 3.0, 2.0
        elif field_kind == "complex_scalar":
            w1, w2_cas = 1.0 / 3.0, 4.0
        else:
            w1, w2_cas = 1.0 / 6.0, 2.0
        m_f = float(multiplicity)
        d_f = float(tot_dim)
        qn = [float(q_fracs[u]) * inv_sqrt_k[u] for u in range(n_u1)]

        for a in range(n_u1):
            qa = qn[a]
            if qa == 0.0:
                continue
            for b in range(n_u1):
                qab = qa * qn[b]
                if qab == 0.0:
                    continue
                b1[a][b] += w1 * m_f * d_f * qab
                for idx_s in range(n_s):
                    dt_i = float(dt_simple[idx_s])
                    c2_i = float(c2_simple[idx_s])
                    if dt_i != 0.0:
                        b2_su[idx_s][a][b] += w2_cas * m_f * dt_i * qab
                    if c2_i != 0.0:
                        b2_us[idx_s][a][b] += w2_cas * m_f * d_f * c2_i * qab
                for c in range(n_u1):
                    qabc = qab * qn[c]
                    if qabc == 0.0:
                        continue
                    for d in range(n_u1):
                        if qn[d] != 0.0:
                            b2_q[a][b][c][d] += w2_cas * m_f * d_f * qabc * qn[d]

    return U1KineticMixingTensors(
        simple_names=tuple(simple_names),
        u1_names=tuple(u1_names),
        b1_u1_norm=tuple(tuple(row) for row in b1),
        b2_simple_from_u1_norm=tuple(tuple(tuple(row) for row in mat) for mat in b2_su),
        b2_u1_from_simple_norm=tuple(tuple(tuple(row) for row in mat) for mat in b2_us),
        b2_u1_quartic_norm=tuple(
            tuple(tuple(tuple(r3) for r3 in r2) for r2 in r1) for r1 in b2_q
        ),
    )
