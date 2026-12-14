from __future__ import annotations

import logging
import math

import torch

from intertwiner.spin10_yukawa_observables import (
    BatchedSpin10YukawaTexture,
    ExtractedMassMatrices,
    FlavorObservables,
    GUTTargetBenchmarks,
    compute_flavor_observables,
    compute_gut_chi2_loss,
)
from intertwiner.spin10_yukawa_optimizer.helpers import _max_propagating_nonfinite

from .models import OptimizerConfig, ViabilityReport, YukawaFitResult

logger = logging.getLogger(__name__)


def evaluate_viability(
    masses: ExtractedMassMatrices,
    obs: FlavorObservables,
    yukawas: dict[str, torch.Tensor | None],
    target: GUTTargetBenchmarks,
) -> ViabilityReport:
    """
    Evaluate representation-aware UV perturbativity (entrywise + spectral on Y10, Y126, Y120;
    in unit-Frobenius ||E_R||_F = 1 convention: Y10^{lit} = Y10/sqrt(8), Y126^{bidoublet} = Y126/sqrt(24),
    Y126 = f_R directly in M_R = Y126 v_R), direct SM-level Yukawa perturbativity (|Y_f|, ||Y_f||_2
    for Y_f = M_f / v_EW, f in {u, d, e, nu}), Davidson-Ibarra leptogenesis proxy, seesaw
    composition, and color exactness on index 0.
    """
    max_y = 0.0
    max_y_spec = 0.0
    max_y126_spec = 0.0
    uv_pert_ok = True
    for key in ("Y10", "Y126", "Y120"):
        Y = yukawas.get(key)
        if Y is None:
            continue
        y0 = Y[0]
        if not bool(torch.isfinite(y0).all().item()):
            has_nan = bool(torch.isnan(y0.real).any().item()) or (
                y0.is_complex() and bool(torch.isnan(y0.imag).any().item())
            )
            bad_val = float("nan") if has_nan else float("inf")
            max_y = _max_propagating_nonfinite(max_y, bad_val)
            max_y_spec = _max_propagating_nonfinite(max_y_spec, bad_val)
            if key == "Y126":
                max_y126_spec = _max_propagating_nonfinite(max_y126_spec, bad_val)
            uv_pert_ok = False
            continue
        val_y = float(torch.max(torch.abs(y0)).item())
        val_spec = float(torch.linalg.svdvals(y0)[0].item())
        max_y = _max_propagating_nonfinite(max_y, val_y)
        max_y_spec = _max_propagating_nonfinite(max_y_spec, val_spec)
        if key == "Y126":
            max_y126_spec = _max_propagating_nonfinite(max_y126_spec, val_spec)
        rep_bound = target.max_yukawa_for_rep(key)
        if (not math.isfinite(val_y)) or (not math.isfinite(val_spec)) or val_y > rep_bound or val_spec > rep_bound:
            uv_pert_ok = False

    # Direct SM-level Yukawa perturbativity check on Y_u, Y_d, Y_e, Y_nu = M_f / v_EW
    v_ew = max(float(target.v_ew_gev), 1e-12)
    max_sm_y = 0.0
    max_sm_spec = 0.0
    sm_pert_ok = True
    for m_mat in (masses.M_u[0], masses.M_d[0], masses.M_e[0], masses.M_nu_D[0]):
        y_sm = m_mat / v_ew
        if not bool(torch.isfinite(y_sm).all().item()):
            has_nan = bool(torch.isnan(y_sm.real).any().item()) or (
                y_sm.is_complex() and bool(torch.isnan(y_sm.imag).any().item())
            )
            bad_val = float("nan") if has_nan else float("inf")
            max_sm_y = _max_propagating_nonfinite(max_sm_y, bad_val)
            max_sm_spec = _max_propagating_nonfinite(max_sm_spec, bad_val)
            sm_pert_ok = False
            continue
        val_sm = float(torch.max(torch.abs(y_sm)).item())
        val_sm_spec = float(torch.linalg.svdvals(y_sm)[0].item())
        max_sm_y = _max_propagating_nonfinite(max_sm_y, val_sm)
        max_sm_spec = _max_propagating_nonfinite(max_sm_spec, val_sm_spec)
        if val_sm > target.max_sm_yukawa or val_sm_spec > target.max_sm_yukawa:
            sm_pert_ok = False

    color_err = float(masses.color_universality_err[0].item())
    mr1 = float(obs.m_R_gev[0, 0].item())
    mr3 = float(obs.m_R_gev[0, 2].item())
    sum_mnu = float(torch.sum(obs.m_nu_ev[0]).item())

    # Exact Type-II fraction: ||M_L||_F / (||M_L||_F + ||M_TypeI||_F)
    m_l_ev = masses.M_L[0] * 1e9
    m_type1_ev = masses.M_nu_light_ev[0] - m_l_ev
    norm_l = float(torch.linalg.norm(m_l_ev).item())
    norm_1 = float(torch.linalg.norm(m_type1_ev).item())
    type_ii_frac = norm_l / (norm_l + norm_1 + 1e-30)

    # Quick Davidson-Ibarra & washout proxy: M_{R1} >= min_mr1_gev and non-vanishing ||Y_nu||_F
    y_nu_norm = float(torch.linalg.norm(masses.M_nu_D[0] / target.v_ew_gev).item())
    is_pert = (
        uv_pert_ok
        and sm_pert_ok
        and math.isfinite(max_y)
        and math.isfinite(max_y_spec)
        and math.isfinite(max_sm_y)
        and math.isfinite(max_sm_spec)
    )
    lepto_ok = (
        math.isfinite(mr1)
        and math.isfinite(y_nu_norm)
        and (mr1 >= target.min_mr1_gev)
        and (mr1 <= target.max_mr3_gev)
        and (y_nu_norm > 1e-6)
    )
    sub_gut_ok = math.isfinite(mr3) and (mr3 <= target.max_mr3_gev)
    color_ok = math.isfinite(color_err) and (color_err < 1e-11)

    return ViabilityReport(
        max_yukawa_abs=max_y,
        is_perturbative=is_pert,
        color_universality_err=color_err,
        mr1_gev=mr1,
        mr3_gev=mr3,
        leptogenesis_ok=lepto_ok,
        sub_gut_mr_ok=sub_gut_ok,
        type_ii_fraction=type_ii_frac,
        sum_m_nu_ev=sum_mnu,
        all_gates_passed=(is_pert and lepto_ok and sub_gut_ok and color_ok),
        max_yukawa_spec=max_y_spec,
        max_y126_spec=max_y126_spec,
        max_sm_yukawa_abs=max_sm_y,
        max_sm_yukawa_spec=max_sm_spec,
    )

def _package_fit_result(
    single: BatchedSpin10YukawaTexture,
    config: OptimizerConfig,
    target: GUTTargetBenchmarks,
    elapsed_sec: float,
) -> YukawaFitResult:
    with torch.no_grad():
        masses, d = single.forward_with_yukawas()
        obs = compute_flavor_observables(masses, ordering=target.ordering)
        loss_vec, brk = compute_gut_chi2_loss(
            obs, target, yukawas=d, masses=masses, reg_weight=config.reg_weight
        )
        viab = evaluate_viability(masses, obs, d, target)

    n_free, n_eff = single.effective_physical_param_count()
    n_obs = 19 if config.weight_pmns_J > 0.0 else 18
    dof = n_obs - n_eff
    is_underconstrained = dof <= 0
    if is_underconstrained:
        logger.debug(
            "Model %s is underconstrained/saturated: n_obs=%d, n_eff_params=%d (raw=%d, dof=%d).",
            config.label,
            n_obs,
            n_eff,
            n_free,
            dof,
        )

    obs_summary = {
        "ordering": target.ordering,
        "m_u_gev": obs.m_u_gev[0].cpu().tolist(),
        "m_d_gev": obs.m_d_gev[0].cpu().tolist(),
        "m_e_gev": obs.m_e_gev[0].cpu().tolist(),
        "m_nu_ev": obs.m_nu_ev[0].cpu().tolist(),
        "m_R_gev": obs.m_R_gev[0].cpu().tolist(),
        "dm21_sq_ev2": float(obs.dm21_sq_ev2[0].item()),
        "dm31_sq_ev2": float(obs.dm31_sq_ev2[0].item()),
        "dm32_sq_ev2": float(obs.dm32_sq_ev2[0].item()),
        "dm3l_sq_ev2": float(obs.dm3l_sq_ev2[0].item()),
        "ckm_s12": float(obs.ckm_s12[0].item()),
        "ckm_s23": float(obs.ckm_s23[0].item()),
        "ckm_s13": float(obs.ckm_s13[0].item()),
        "ckm_J": float(obs.ckm_J[0].item()),
        "ckm_delta_deg": math.degrees(float(obs.ckm_delta_rad[0].item())),
        "pmns_sin2_12": float(obs.pmns_sin2_12[0].item()),
        "pmns_sin2_23": float(obs.pmns_sin2_23[0].item()),
        "pmns_sin2_13": float(obs.pmns_sin2_13[0].item()),
        "pmns_J": float(obs.pmns_J[0].item()),
        "pmns_delta_deg": math.degrees(float(obs.pmns_delta_rad[0].item())),
        "majorana_alpha21_deg": math.degrees(float(obs.majorana_alpha21_rad[0].item())),
        "majorana_alpha31_deg": math.degrees(float(obs.majorana_alpha31_rad[0].item())),
        "m_betabeta_ev": float(obs.m_betabeta_ev[0].item()),
        "n_effective_params": n_eff,
        "dof": dof,
        "is_underconstrained": is_underconstrained,
    }

    Y10_t, Y126_t, v10_t, v126_t = d["Y10"], d["Y126"], d["v10"], d["v126"]
    assert Y10_t is not None and Y126_t is not None and v10_t is not None and v126_t is not None
    return YukawaFitResult(
        config=config,
        chi2_total=float(brk["chi2_total"][0].item()),
        loss_total=float(loss_vec[0].item()),
        n_observables=n_obs,
        n_free_params=n_free,
        chi2_breakdown={k: float(v[0].item()) for k, v in brk.items()},
        viability=viab,
        Y10=Y10_t[0].cpu().numpy(),
        Y126=Y126_t[0].cpu().numpy(),
        Y120=d["Y120"][0].cpu().numpy() if d["Y120"] is not None else None,
        v10=v10_t[0].cpu().numpy(),
        v126=v126_t[0].cpu().numpy(),
        v120=d["v120"][0].cpu().numpy() if d["v120"] is not None else None,
        M_u=masses.M_u[0].cpu().numpy(),
        M_d=masses.M_d[0].cpu().numpy(),
        M_e=masses.M_e[0].cpu().numpy(),
        M_nu_D=masses.M_nu_D[0].cpu().numpy(),
        M_R=masses.M_R[0].cpu().numpy(),
        M_L=masses.M_L[0].cpu().numpy(),
        M_nu_light_ev=masses.M_nu_light_ev[0].cpu().numpy(),
        observables_summary=obs_summary,
        state_dict={k: v.detach().cpu().clone() for k, v in single.state_dict().items()},
        elapsed_sec=elapsed_sec,
        n_effective_params=n_eff,
        dof=dof,
        is_underconstrained=is_underconstrained,
        v126_ew=d["v126_ew"][0].cpu().numpy() if d["v126_ew"] is not None else None,
        v126_dr=d["v126_dr"][0].cpu().numpy() if d["v126_dr"] is not None else None,
        v126_dl=d["v126_dl"][0].cpu().numpy() if d["v126_dl"] is not None else None,
    )
