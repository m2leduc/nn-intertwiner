from __future__ import annotations

import dataclasses
import math

import numpy as np

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner.rg_gauge_yukawa import extract_low_energy_observables
from intertwiner.spin10_yukawa_observables import GUTTargetBenchmarks, NeutrinoOrdering

from .models import LowEnergyMZBenchmarks, UVToIRRoundTripReport


def refine_gut_targets_from_ir(
    current_gut_targets: GUTTargetBenchmarks,
    boundary: GUTYukawaBoundaryExport,
    round_trip: UVToIRRoundTripReport,
    *,
    mz_target: LowEnergyMZBenchmarks | None = None,
    damping: float = 0.6,
    max_step_ratio: float = 2.0,
) -> GUTTargetBenchmarks:
    """Ordering-preserving UV->IR shooting update for both NO and IO targets."""
    ordering: NeutrinoOrdering = round_trip.rg_result.final_observables.get(
        "ordering", current_gut_targets.ordering
    )
    if round_trip.rg_result.hit_landau_pole:
        return current_gut_targets.with_ordering(ordering)
    tgt_mz = (
        mz_target.with_ordering(ordering)
        if mz_target is not None
        else LowEnergyMZBenchmarks.nufit60(ordering)
    )
    obs_ir = round_trip.rg_result.final_observables
    # states[0].W_nu already contains -M_L/v^2; pass M_L_gev=None
    obs_uv = extract_low_energy_observables(
        round_trip.rg_result.states[0],
        ordering=ordering,
        v_ew_gev=boundary.v_ew_gev,
        M_L_gev=None,
    )

    def _damped_scale(
        cur_tgt: float,
        uv_val: float,
        ir_pred: float,
        ir_tgt: float,
        *,
        damp: float | None = None,
        max_step: float | None = None,
    ) -> float:
        """
        Infer the UV target implied by the RG running factor R = ir_pred / uv_val:
            uv_implied = ir_tgt * (uv_val / ir_pred)
        and apply a damped, ratio-clamped update from `cur_tgt` toward `uv_implied`.
        """
        if (
            not math.isfinite(cur_tgt)
            or cur_tgt <= 0.0
            or not math.isfinite(uv_val)
            or uv_val <= 1e-30
            or not math.isfinite(ir_pred)
            or ir_pred <= 1e-30
            or not math.isfinite(ir_tgt)
            or ir_tgt <= 0.0
        ):
            return cur_tgt
        uv_implied = uv_val * (ir_tgt / ir_pred)
        step_ratio = uv_implied / cur_tgt
        lim = max_step_ratio if max_step is None else max_step
        clamped = min(lim, max(1.0 / lim, step_ratio))
        return float(cur_tgt * (clamped ** (damping if damp is None else damp)))

    base_t = current_gut_targets.with_ordering(ordering)
    yu_uv = np.linalg.svd(boundary.Y_u, compute_uv=False)[::-1]
    yd_uv = np.linalg.svd(boundary.Y_d, compute_uv=False)[::-1]
    ye_uv = np.linalg.svd(boundary.Y_e, compute_uv=False)[::-1]

    new_yu: tuple[float, float, float] = (
        _damped_scale(base_t.y_u[0], float(yu_uv[0]), float(obs_ir["m_u_gev"][0]), tgt_mz.m_u_mz_gev[0]),
        _damped_scale(base_t.y_u[1], float(yu_uv[1]), float(obs_ir["m_u_gev"][1]), tgt_mz.m_u_mz_gev[1]),
        _damped_scale(base_t.y_u[2], float(yu_uv[2]), float(obs_ir["m_u_gev"][2]), tgt_mz.m_u_mz_gev[2]),
    )
    new_yd: tuple[float, float, float] = (
        _damped_scale(base_t.y_d[0], float(yd_uv[0]), float(obs_ir["m_d_gev"][0]), tgt_mz.m_d_mz_gev[0]),
        _damped_scale(base_t.y_d[1], float(yd_uv[1]), float(obs_ir["m_d_gev"][1]), tgt_mz.m_d_mz_gev[1]),
        _damped_scale(base_t.y_d[2], float(yd_uv[2]), float(obs_ir["m_d_gev"][2]), tgt_mz.m_d_mz_gev[2]),
    )
    new_ye: tuple[float, float, float] = (
        _damped_scale(base_t.y_e[0], float(ye_uv[0]), float(obs_ir["m_e_gev"][0]), tgt_mz.m_e_mz_gev[0]),
        _damped_scale(base_t.y_e[1], float(ye_uv[1]), float(obs_ir["m_e_gev"][1]), tgt_mz.m_e_mz_gev[1]),
        _damped_scale(base_t.y_e[2], float(ye_uv[2]), float(obs_ir["m_e_gev"][2]), tgt_mz.m_e_mz_gev[2]),
    )

    m_ir_raw = [float(x) for x in obs_ir.get("m_nu_ev", ())]
    ir_ord_ok = False
    if len(m_ir_raw) == 3 and all(math.isfinite(x) for x in m_ir_raw):
        m_ir_asc = sorted(m_ir_raw)
        gap_lo = m_ir_asc[1] ** 2 - m_ir_asc[0] ** 2
        gap_hi = m_ir_asc[2] ** 2 - m_ir_asc[1] ** 2
        ir_ord_ok = (gap_hi > gap_lo > 0.0) if ordering == "NO" else (gap_lo > gap_hi > 0.0)

    if not ir_ord_ok:
        ref_t = GUTTargetBenchmarks.nufit60(ordering)
        dm21_new = math.sqrt(max(base_t.dm21_sq_ev2, 1e-20) * ref_t.dm21_sq_ev2)
        dm3l_mag_new = math.sqrt(max(abs(base_t.dm3l_sq_ev2), 1e-20) * abs(ref_t.dm3l_sq_ev2))
        dm3l_signed_new = dm3l_mag_new if ordering == "NO" else -dm3l_mag_new
        p12_new = 0.5 * (base_t.pmns_sin2_12 + ref_t.pmns_sin2_12)
        p23_new = 0.5 * (base_t.pmns_sin2_23 + ref_t.pmns_sin2_23)
        p13_new = 0.5 * (base_t.pmns_sin2_13 + ref_t.pmns_sin2_13)
    else:
        nu_d1 = min(damping, 0.30) if ordering == "IO" else min(damping, 0.45)
        nu_d2 = min(damping, 0.45) if ordering == "IO" else damping
        nu_s1 = min(max_step_ratio, 1.45) if ordering == "IO" else max_step_ratio
        nu_s2 = min(max_step_ratio, 1.60) if ordering == "IO" else max_step_ratio
        dm21_new = _damped_scale(base_t.dm21_sq_ev2, obs_uv["dm21_sq_ev2"], obs_ir["dm21_sq_ev2"], tgt_mz.dm21_sq_ev2, damp=nu_d1, max_step=nu_s1)
        dm3l_mag_new = _damped_scale(abs(base_t.dm3l_sq_ev2), abs(float(obs_uv["dm3l_sq_ev2"])), abs(float(obs_ir["dm3l_sq_ev2"])), abs(tgt_mz.dm3l_sq_ev2), damp=nu_d2, max_step=nu_s2)
        dm3l_signed_new = dm3l_mag_new if ordering == "NO" else -dm3l_mag_new
        ir_s12 = float(obs_ir["pmns_sin2_12"])
        if ordering == "IO" and ((not math.isfinite(ir_s12)) or ir_s12 < 0.05 or ir_s12 > 0.75):
            ref_t = GUTTargetBenchmarks.nufit60(ordering)
            p12_new = 0.5 * (base_t.pmns_sin2_12 + ref_t.pmns_sin2_12)
        else:
            p12_new = min(0.95, _damped_scale(base_t.pmns_sin2_12, obs_uv["pmns_sin2_12"], obs_ir["pmns_sin2_12"], tgt_mz.pmns_sin2_12, damp=nu_d1, max_step=nu_s1))
        p23_new = min(0.95, _damped_scale(base_t.pmns_sin2_23, obs_uv["pmns_sin2_23"], obs_ir["pmns_sin2_23"], tgt_mz.pmns_sin2_23, damp=nu_d2, max_step=nu_s2))
        p13_new = min(0.50, _damped_scale(base_t.pmns_sin2_13, obs_uv["pmns_sin2_13"], obs_ir["pmns_sin2_13"], tgt_mz.pmns_sin2_13, damp=nu_d2, max_step=nu_s2))

    s12_new = min(0.99, _damped_scale(base_t.ckm_s12, obs_uv["ckm_s12"], obs_ir["ckm_s12"], tgt_mz.ckm_s12))
    s23_new = min(0.99, _damped_scale(base_t.ckm_s23, obs_uv["ckm_s23"], obs_ir["ckm_s23"], tgt_mz.ckm_s23))
    s13_new = min(0.99, _damped_scale(base_t.ckm_s13, obs_uv["ckm_s13"], obs_ir["ckm_s13"], tgt_mz.ckm_s13))
    if "ckm_delta_rad" in obs_ir or "ckm_delta_deg" in obs_ir:
        d_ir = float(obs_ir["ckm_delta_rad"]) if "ckm_delta_rad" in obs_ir else math.radians(float(obs_ir["ckm_delta_deg"]))
        d_uv = float(obs_uv["ckm_delta_rad"]) if "ckm_delta_rad" in obs_uv else math.radians(float(obs_uv["ckm_delta_deg"]))
        delta_err = math.atan2(math.sin(tgt_mz.ckm_delta_rad - d_ir), math.cos(tgt_mz.ckm_delta_rad - d_ir))
        d_raw = d_uv + damping * delta_err
        ckm_delta_new = math.atan2(math.sin(d_raw), math.cos(d_raw))
    else:
        ckm_delta_new = base_t.ckm_delta_rad
    c12_n = math.sqrt(max(1.0 - s12_new * s12_new, 0.0))
    c23_n = math.sqrt(max(1.0 - s23_new * s23_new, 0.0))
    c13_sq_n = max(1.0 - s13_new * s13_new, 0.0)
    ckm_j_new = c12_n * s12_new * c23_n * s23_new * c13_sq_n * s13_new * math.sin(ckm_delta_new)

    return dataclasses.replace(
        base_t,
        y_u=new_yu,
        y_d=new_yd,
        y_e=new_ye,
        ckm_s12=s12_new,
        ckm_s23=s23_new,
        ckm_s13=s13_new,
        ckm_J=ckm_j_new,
        ckm_delta_rad=ckm_delta_new,
        dm21_sq_ev2=dm21_new,
        dm3l_sq_ev2=dm3l_signed_new,
        pmns_sin2_12=p12_new,
        pmns_sin2_23=p23_new,
        pmns_sin2_13=p13_new,
    )
