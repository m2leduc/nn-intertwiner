from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any, Literal

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner.blackboard_ast import (
    ExprAST,
    Rat,
    rat_ast_bounded,
)
from intertwiner.clifford_bridge_proposer import (
    BridgeMorphism,
    CommutingCheck,
    hash_bridge_morphism,
)
from intertwiner.rg_gauge_yukawa import (
    CoupledRGState,
    extract_low_energy_observables,
    run_coupled_gut_to_ir_rg,
)
from intertwiner.spin10_unification_proton import (
    IntermediateChain,
    ProtonDecayReport,
    TwoStageUnificationResult,
    build_unification_proton_bridge_checks,
    run_two_stage_coupled_gut_to_ir_rg,
)
from intertwiner.spin10_yukawa_observables import NeutrinoOrdering

from .jet_ast import coupled_rg_to_segmented_jet_trajectories
from .models import LowEnergyMZBenchmarks, ObservableSubset, UVToIRRoundTripReport
from .shooting import refine_gut_targets_from_ir as refine_gut_targets_from_ir


def extract_ordered_observables(
    state: CoupledRGState,
    *,
    ordering: NeutrinoOrdering = "NO",
    v_ew_gev: float = 174.104,
) -> dict[str, Any]:
    """
    Canonical thin wrapper around ``rg_gauge_yukawa.extract_low_energy_observables``
    using exact Autonne-Takagi factorization and PDG NO/IO ordering.
    """
    obs = extract_low_energy_observables(
        state,
        v_ew_gev=v_ew_gev,
        ordering=ordering,
    )
    mnu = obs["m_nu_ev"]
    obs["dm32_sq_ev2"] = float(mnu[2] ** 2 - mnu[1] ** 2)
    return obs

def score_mz_observables(
    obs_mz: dict[str, Any],
    mz_target: LowEnergyMZBenchmarks,
    *,
    include_gauge_quartic: bool = True,
) -> tuple[float, dict[str, float]]:
    """Compute exact log-mass + linear-mixing (+ gauge & quartic) chi2 at M_Z for NO or IO."""
    if obs_mz.get("ordering", "NO") != mz_target.ordering:
        raise ValueError(
            f"Ordering mismatch: obs_mz={obs_mz.get('ordering')!r} vs mz_target={mz_target.ordering!r}."
        )

    def _log_pull(pred: Sequence[float], tgt: Sequence[float], rel: Sequence[float]) -> float:
        return sum(
            ((math.log(max(float(p), 1e-30)) - math.log(t)) / s) ** 2
            for p, t, s in zip(pred, tgt, rel, strict=True)
        )

    c_u = _log_pull(obs_mz["m_u_gev"], mz_target.m_u_mz_gev, mz_target.rel_err_u)
    c_d = _log_pull(obs_mz["m_d_gev"], mz_target.m_d_mz_gev, mz_target.rel_err_d)
    c_e = _log_pull(obs_mz["m_e_gev"], mz_target.m_e_mz_gev, mz_target.rel_err_e)

    ckm_delta_val = (
        float(obs_mz["ckm_delta_rad"])
        if "ckm_delta_rad" in obs_mz
        else math.radians(float(obs_mz["ckm_delta_deg"]))
    )
    ckm_delta_diff = math.atan2(
        math.sin(ckm_delta_val - mz_target.ckm_delta_rad),
        math.cos(ckm_delta_val - mz_target.ckm_delta_rad),
    )
    c_ckm = (
        ((obs_mz["ckm_s12"] - mz_target.ckm_s12) / mz_target.err_ckm_s12) ** 2
        + ((obs_mz["ckm_s23"] - mz_target.ckm_s23) / mz_target.err_ckm_s23) ** 2
        + ((obs_mz["ckm_s13"] - mz_target.ckm_s13) / mz_target.err_ckm_s13) ** 2
        + (ckm_delta_diff / max(mz_target.err_ckm_delta_rad, 1e-6)) ** 2
    )

    # 18-observable flavor chi2: 9 charged fermion masses + 4 CKM (s12, s23, s13, J_CKM)
    # + 2 neutrino mass-squared splittings + 3 PMNS mixing angles (sin^2 theta_12, 23, 13).
    # Leptonic CP (delta_CP / J_PMNS) is kept as an out-of-sample prediction here (matching
    # offline_collector and default UV weight_pmns_J=0.0); ordering sign is enforced separately
    # by the coupled_rg_neutrino_ordering_sign gate.
    dm3l_pred_abs = abs(float(obs_mz["dm3l_sq_ev2"]))
    dm3l_tgt_abs = abs(mz_target.dm3l_sq_ev2)
    c_dm = (
        ((math.log(max(float(obs_mz["dm21_sq_ev2"]), 1e-30)) - math.log(mz_target.dm21_sq_ev2))
         / (mz_target.err_dm21_sq / mz_target.dm21_sq_ev2)) ** 2
        + ((math.log(max(dm3l_pred_abs, 1e-30)) - math.log(dm3l_tgt_abs))
           / (mz_target.err_dm3l_sq / dm3l_tgt_abs)) ** 2
    )

    c_pmns = (
        ((obs_mz["pmns_sin2_12"] - mz_target.pmns_sin2_12) / mz_target.err_pmns_sin2_12) ** 2
        + ((obs_mz["pmns_sin2_23"] - mz_target.pmns_sin2_23) / mz_target.err_pmns_sin2_23) ** 2
        + ((obs_mz["pmns_sin2_13"] - mz_target.pmns_sin2_13) / mz_target.err_pmns_sin2_13) ** 2
    )

    c_gauge = 0.0
    c_lam = 0.0
    if include_gauge_quartic:
        missing_gq = [k for k in ("g1", "g2", "g3", "lam") if k not in obs_mz]
        if missing_gq:
            raise KeyError(
                f"score_mz_observables(include_gauge_quartic=True) missing required keys: {missing_gq}"
            )
    if all(k in obs_mz for k in ("g1", "g2", "g3")):
        c_gauge = (
            ((float(obs_mz["g1"]) - mz_target.g1_mz) / mz_target.err_g1_mz) ** 2
            + ((float(obs_mz["g2"]) - mz_target.g2_mz) / mz_target.err_g2_mz) ** 2
            + ((float(obs_mz["g3"]) - mz_target.g3_mz) / mz_target.err_g3_mz) ** 2
        )
    if "lam" in obs_mz:
        c_lam = ((float(obs_mz["lam"]) - mz_target.lam_mz) / mz_target.err_lam_mz) ** 2

    total = c_u + c_d + c_e + c_ckm + c_dm + c_pmns
    if include_gauge_quartic:
        total = total + c_gauge + c_lam

    return total, {
        "chi2_u": c_u,
        "chi2_d": c_d,
        "chi2_e": c_e,
        "chi2_ckm": c_ckm,
        "chi2_dm": c_dm,
        "chi2_pmns": c_pmns,
        "chi2_gauge": c_gauge,
        "chi2_lam": c_lam,
    }

def verify_gut_boundary_at_mz(
    boundary: GUTYukawaBoundaryExport,
    *,
    ordering: NeutrinoOrdering = "NO",
    mz_target: LowEnergyMZBenchmarks | None = None,
    mu_gut_gev: float = 2.0e16,
    g_gut: tuple[float, float, float] = (0.58071, 0.52302, 0.52400),
    lam_gut: float = 0.04,
    loop_order: Literal[1, 2] = 2,
    points_per_segment: int = 50,
    jet_subset: ObservableSubset = "loop_traces",
    max_mz_chi2_accept: float = 35.0,
    min_higgs_lambda_bound: float = -0.05,
    intermediate_chain: IntermediateChain | None = None,
    include_sigma_15_2_2: bool = False,
    enforce_hyper_k_10yr: bool = False,
    threshold_eta_budget: float = 0.0,
) -> UVToIRRoundTripReport:
    """
    Ordering-aware UV->M_Z round-trip verifier emitting RG_FLOW_LIFT BridgeMorphism.
    When ``intermediate_chain`` is provided (e.g. 'PS_422', 'LR_3221'), runs full
    two-stage Spin(10) gauge unification + proton decay + coupled Yukawa/seesaw RG.
    """
    tgt = (
        mz_target.with_ordering(ordering)
        if mz_target is not None
        else LowEnergyMZBenchmarks.nufit60(ordering)
    )
    unif_res: TwoStageUnificationResult | None = None
    pdecay_res: ProtonDecayReport | None = None
    two_st_res: Any = None

    if intermediate_chain is not None:
        two_st = run_two_stage_coupled_gut_to_ir_rg(
            boundary,
            chain=intermediate_chain,
            include_sigma_15_2_2=include_sigma_15_2_2,
            g_mz=(tgt.g1_mz, tgt.g2_mz, tgt.g3_mz),
            lam_mi=lam_gut,
            loop_order=loop_order,
            points_per_segment=points_per_segment,
            decouple_rhns=True,
            enforce_hyper_k_10yr=enforce_hyper_k_10yr,
            ordering=ordering,
            threshold_eta_budget=threshold_eta_budget,
        )
        two_st_res = two_st
        rg_res = two_st.coupled_rg
        unif_res = two_st.unification
        pdecay_res = two_st.proton_decay
    else:
        rg_res = run_coupled_gut_to_ir_rg(
            boundary,
            mu_gut_gev=mu_gut_gev,
            mu_ir_gev=tgt.mu_mz_gev,
            g_gut=g_gut,
            lam_gut=lam_gut,
            loop_order=loop_order,
            points_per_segment=points_per_segment,
            decouple_rhns=True,
            ordering=ordering,
        )

    # Type-II M_L is matched into W_nu(M_GUT) = -M_L/v^2 and RG-evolved.
    # Never score or export fabricated IR observables when RG aborted on a Landau pole or
    # unphysical hierarchy.
    if rg_res.hit_landau_pole:
        obs_ir: dict[str, Any] = {}
        rg_res = dataclasses.replace(rg_res, final_observables={})
        chi2_mz = float("nan")
        brk: dict[str, float] = {}
    else:
        obs_ir = extract_ordered_observables(
            rg_res.final_state,
            ordering=ordering,
            v_ew_gev=boundary.v_ew_gev,
        )
        rg_res = dataclasses.replace(rg_res, final_observables=obs_ir)
        chi2_mz, brk = score_mz_observables(obs_ir, tgt)
    sm_max_mu = unif_res.m_i_gev if unif_res is not None else None
    sm_lam_states = (
        [s for s in rg_res.states if s.mu_gev <= sm_max_mu * (1.0 + 1e-12)]
        if sm_max_mu is not None
        else list(rg_res.states)
    ) or list(rg_res.states)
    min_lam_st = min(
        sm_lam_states,
        key=lambda s: s.lam if math.isfinite(s.lam) else float("-inf"),
    )
    max_cont = max((ev.matching_continuity_err for ev in rg_res.thresholds), default=0.0)
    seg_pairs = coupled_rg_to_segmented_jet_trajectories(
        rg_res, subset=jet_subset, v_ew_gev=boundary.v_ew_gev, max_mu_gev=sm_max_mu
    )
    rg_samples = [s for seg_rg, _ in seg_pairs for s in seg_rg]
    jet_samples = [s for _, seg_j in seg_pairs for s in seg_j]
    jet_segments = tuple(tuple(seg_j) for _, seg_j in seg_pairs)

    # Non-tautological physical ordering check:
    # Given ascending neutrino masses s0 <= s1 <= s2, genuine NO has the small
    # solar gap at the bottom (s1^2 - s0^2 < s2^2 - s1^2), whereas genuine IO
    # has the small solar gap at the top (s2^2 - s1^2 < s1^2 - s0^2).
    m_raw = [float(x) for x in obs_ir["m_nu_ev"]] if "m_nu_ev" in obs_ir else []
    m_fin = len(m_raw) == 3 and all(math.isfinite(x) for x in m_raw)
    if m_fin:
        m_asc = sorted(m_raw)
        gap_low = m_asc[1] ** 2 - m_asc[0] ** 2
        gap_high = m_asc[2] ** 2 - m_asc[1] ** 2
        if ordering == "NO":
            ord_sign_ok = (gap_high > gap_low) and (gap_low > 0.0)
            ord_disc = 0.0 if ord_sign_ok else max(gap_low - gap_high, 1e-6)
        else:
            ord_sign_ok = (gap_low > gap_high) and (gap_high > 0.0)
            ord_disc = 0.0 if ord_sign_ok else max(gap_high - gap_low, 1e-6)
    else:
        ord_sign_ok = False
        ord_disc = 1e12

    cont_fin = math.isfinite(max_cont)
    cont_ok = cont_fin and (max_cont < 1e-11)
    lam_fin = math.isfinite(min_lam_st.lam)
    lam_ok = lam_fin and (min_lam_st.lam >= min_higgs_lambda_bound)
    chi2_finite = math.isfinite(chi2_mz)
    checks = [
        CommutingCheck(
            source_op="coupled_rg_no_landau_pole",
            target_op="max_coupling(mu) < blowup_cap",
            discrepancy_norm=0.0 if not rg_res.hit_landau_pole else 1.0,
            exact_symbolic_match=(not rg_res.hit_landau_pole),
        ),
        CommutingCheck(
            source_op="coupled_rg_rhn_threshold_continuity",
            target_op="max |W_eff(M_Rk^+) - W_eff(M_Rk^-)| < 1e-11",
            discrepancy_norm=0.0 if cont_ok else (max_cont if cont_fin else 1e12),
            exact_symbolic_match=cont_ok,
        ),
        CommutingCheck(
            source_op="coupled_rg_neutrino_ordering_sign",
            target_op="s1^2 - s0^2 < s2^2 - s1^2 (NO)" if ordering == "NO" else "s2^2 - s1^2 < s1^2 - s0^2 (IO)",
            discrepancy_norm=ord_disc,
            exact_symbolic_match=ord_sign_ok,
        ),
        CommutingCheck(
            source_op="coupled_rg_higgs_stability_bound",
            target_op=f"min_mu lambda(mu) >= {min_higgs_lambda_bound:.3f}",
            discrepancy_norm=0.0
            if lam_ok
            else ((min_higgs_lambda_bound - min_lam_st.lam) if lam_fin else 1e12),
            exact_symbolic_match=lam_ok,
        ),
        CommutingCheck(
            source_op="coupled_rg_mz_chi2_gate",
            target_op=f"chi2_MZ <= {max_mz_chi2_accept:.2f}",
            discrepancy_norm=0.0
            if (chi2_finite and chi2_mz <= max_mz_chi2_accept)
            else (chi2_mz - max_mz_chi2_accept if chi2_finite else 1e12),
            exact_symbolic_match=(chi2_finite and chi2_mz <= max_mz_chi2_accept),
        ),
    ]

    # Omit non-finite observables on Landau-pole blowup rather than silently encoding them as Rat(0)
    # (Landau gate above already marks exact_symbolic_match=False).
    sym_dict: dict[str, ExprAST] = {
        "RG_Loop_Order": Rat(loop_order),
        "RG_Neutrino_Ordering": Rat(1 if ordering == "NO" else -1),
        "RG_RHN_Thresholds_Decoupled": Rat(len(rg_res.thresholds)),
    }
    ir_entries: tuple[tuple[str, float, int], ...] = (
        ("RG_MZ_Chi2_Total", chi2_mz, 1000),
        ("RG_Min_Higgs_Lambda", min_lam_st.lam, 10000),
    )
    if not rg_res.hit_landau_pole and obs_ir:
        ir_entries = ir_entries + (
            ("RG_IR_m_t_GeV", obs_ir["m_u_gev"][2], 1000),
            ("RG_IR_m_b_GeV", obs_ir["m_d_gev"][2], 1000),
            ("RG_IR_m_tau_GeV", obs_ir["m_e_gev"][2], 1000),
            ("RG_IR_dm3l_sq_x1e3", 1e3 * obs_ir["dm3l_sq_ev2"], 10000),
            ("RG_IR_CKM_J_x1e5", 1e5 * obs_ir["ckm_J"], 1000),
            ("RG_IR_PMNS_Sin2_12", obs_ir["pmns_sin2_12"], 10000),
            ("RG_IR_PMNS_Sin2_23", obs_ir["pmns_sin2_23"], 10000),
            ("RG_IR_PMNS_Sin2_13", obs_ir["pmns_sin2_13"], 10000),
            ("RG_IR_M_BetaBeta_meV", 1e3 * obs_ir["m_betabeta_ev"], 1000),
        )
    rg_nonfinite = 0
    for k_rg, v_rg, den in ir_entries:
        fv = float(v_rg)
        if math.isfinite(fv):
            sym_dict[k_rg] = rat_ast_bounded(fv, max_denom=den)
        else:
            rg_nonfinite += 1
    if rg_nonfinite > 0:
        sym_dict["RG_NonFinite_Observable_Count"] = Rat(rg_nonfinite)

    if two_st_res is not None:
        fr_n = float(getattr(two_st_res, "stage1_fR_norm_gut", 0.0))
        if math.isfinite(fr_n) and fr_n > 0.0:
            sym_dict["RG_Stage1_fR_Norm"] = rat_ast_bounded(fr_n, max_denom=1000)
        if not bool(getattr(two_st_res, "stage1_fR_perturbative", True)):
            pert_cap = math.sqrt(4.0 * math.pi)
            checks.append(
                CommutingCheck(
                    source_op="coupled_rg_stage1_fr_perturbativity",
                    target_op=f"||f_R(M_GUT)||_2 <= {pert_cap:.3f}",
                    discrepancy_norm=max(0.0, fr_n - pert_cap) if math.isfinite(fr_n) else 1e12,
                    exact_symbolic_match=False,
                )
            )

    if unif_res is not None and pdecay_res is not None:
        u_checks, u_syms = build_unification_proton_bridge_checks(
            unif_res,
            pdecay_res,
            enforce_hyper_k_10yr=enforce_hyper_k_10yr,
            threshold_eta_budget=float(getattr(two_st_res, "threshold_eta_budget", threshold_eta_budget)),
            threshold_eta_max_used=float(getattr(two_st_res, "threshold_eta_max_used", 0.0)),
        )
        checks.extend(u_checks)
        sym_dict.update(u_syms)

    ir_label = f"ir_mz_{ordering}_loop{loop_order}_{boundary.content_hash()[:16]}"
    bridge = BridgeMorphism(
        source_hash=boundary.bridge_hash,
        target_hash=ir_label,
        source_label=None if len(boundary.bridge_hash.strip()) == 64 else boundary.bridge_hash,
        target_label=ir_label,
        morphism_kind="RG_FLOW_LIFT",
        symbol_dictionary=sym_dict,
        commuting_checks=checks,
        validity_constraints=[],
    )
    return UVToIRRoundTripReport(
        rg_result=rg_res,
        chi2_mz_total=chi2_mz,
        chi2_mz_breakdown=brk,
        min_higgs_lambda=min_lam_st.lam,
        min_higgs_lambda_mu_gev=min_lam_st.mu_gev,
        max_threshold_continuity_err=max_cont,
        rg_samples=tuple(rg_samples),
        jet_samples=tuple(jet_samples),
        bridge=bridge,
        bridge_hash=hash_bridge_morphism(bridge),
        accepted=all(c.exact_symbolic_match for c in checks),
        unification=unif_res,
        proton_decay=pdecay_res,
        jet_segments=jet_segments,
    )

