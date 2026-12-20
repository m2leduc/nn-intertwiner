from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner.blackboard_ast import ExprAST, Rat, rat_ast_bounded
from intertwiner.clifford_bridge_proposer import CommutingCheck
from intertwiner.rg_gauge_yukawa import CoupledRGResult
from intertwiner.rg_gauge_yukawa.models import _safe_mr_solve
from intertwiner.rg_gauge_yukawa.takagi_contract import require_majorana_matrix
from intertwiner.spin10_yukawa_observables import NeutrinoOrdering

from .constants import (
    DESI_DR2_LCDM_SUM_MNU_EV,
    DESI_DR2_LENSING_SUM_MNU_EV,
    DESI_DR2_W0WA_SUM_MNU_EV,
    KAMLAND_ZEN_800_HIGH_MEV,
    KAMLAND_ZEN_800_LOW_MEV,
    LEGEND_200_HIGH_MEV,
    LEGEND_1000_LOW_MEV,
    MIN_PHYSICAL_SUM_MNU_IO_EV,
    MIN_PHYSICAL_SUM_MNU_NO_EV,
    PLANCK_2018_LCDM_SUM_MNU_EV,
    SUM_MNU_POLICY_LIMITS_EV,
    BoltzmannSolverMode,
    CosmoSumMnuStatus,
    InitialAbundance,
    SumMnuPolicy,
    ZeroNuBBStatus,
)
from .leptogenesis import LeptogenesisReport, evaluate_flavored_leptogenesis

# =============================================================================
# 4. DESI DR2 / Planck sum(m_nu) & KamLAND-Zen 800 / LEGEND m_bb Gates
# =============================================================================

@dataclass(frozen=True)
class CosmologyAnd0NuBBReport:
    ordering: NeutrinoOrdering
    m_nu_ev: tuple[float, float, float]
    m_lightest_ev: float
    sum_m_nu_ev: float
    m_betabeta_mev: float
    # Cosmological sum(m_nu) gates
    passes_desi_dr2_lcdm: bool
    passes_desi_dr2_lensing: bool
    passes_planck_2018: bool
    passes_desi_dr2_w0wa: bool
    sum_mnu_status: CosmoSumMnuStatus
    # 0nu2beta m_bb gates
    passes_kamland_zen_conservative: bool
    passes_kamland_zen_aggressive: bool
    passes_legend_200_conservative: bool
    testable_by_legend_1000: bool
    zero_nubb_status: ZeroNuBBStatus
    from_rg_evolution: bool = False
    has_unevolved_type_ii: bool = False

def evaluate_cosmology_and_0nubb(
    boundary: GUTYukawaBoundaryExport,
    *,
    rg_result: CoupledRGResult | None = None,
    ordering: NeutrinoOrdering = "NO",
) -> CosmologyAnd0NuBBReport:
    """
    Evaluate DESI DR2 / Planck sum(m_nu) bounds and KamLAND-Zen 800 / LEGEND-200 /
    LEGEND-1000 m_bb gates from IR `rg_result` (preferred) or UV tree-level `boundary`.
    """
    if rg_result is not None:
        if rg_result.hit_landau_pole:
            raise ValueError(
                "Refusing to evaluate cosmology/0nu2beta gates from an RG trajectory "
                "that hit a Landau pole."
            )
        obs = rg_result.final_observables
        if "m_nu_ev" not in obs or "m_betabeta_ev" not in obs:
            raise ValueError(
                "CoupledRGResult is missing required IR neutrino observables "
                "('m_nu_ev', 'm_betabeta_ev'); refusing silent fallback to UV boundary."
            )
        m_nu_raw = [float(x) for x in obs["m_nu_ev"]]
        obs_ord = obs.get("ordering")
        if obs_ord == ordering:
            m_nu = m_nu_raw
        else:
            # Re-order into requested PDG ordering (NO: ascending, IO: [m1, m2, m3] with m3 lightest)
            m_asc = sorted(m_nu_raw)
            m_nu = m_asc if ordering == "NO" else [m_asc[1], m_asc[2], m_asc[0]]
        m_bb_mev = 1e3 * float(obs["m_betabeta_ev"])
        from_rg = True
        has_unevolved_t2 = False
    else:
        # Reconstruct UV tree-level estimate from boundary directly
        require_majorana_matrix(boundary.M_nu_light_ev, "M_nu_light_ev")
        require_majorana_matrix(boundary.M_L_gev, "M_L_gev")
        require_majorana_matrix(boundary.M_R_gev, "M_R_gev")
        M_nu_ev = boundary.M_nu_light_ev
        if float(np.max(np.abs(M_nu_ev))) < 1e-25 and float(np.linalg.norm(boundary.M_R_gev)) > 0:
            M_nu_D = boundary.v_ew_gev * boundary.Y_nu
            M_nu_gev = boundary.M_L_gev - M_nu_D @ _safe_mr_solve(
                boundary.M_R_gev.astype(np.complex128), M_nu_D.T
            )
            M_nu_ev = 1e9 * 0.5 * (M_nu_gev + M_nu_gev.T)

        Ue_desc, _, _ = np.linalg.svd(boundary.Y_e)
        Ue = Ue_desc[:, ::-1]
        s_asc = np.linalg.svd(M_nu_ev, compute_uv=False)[::-1]
        m_nu = [float(x) for x in (s_asc if ordering == "NO" else s_asc[[1, 2, 0]])]
        m_bb_mev = 1e3 * float(np.abs((Ue.conj().T @ M_nu_ev @ Ue.conj())[0, 0]))
        from_rg = False
        has_unevolved_t2 = bool(float(np.max(np.abs(boundary.M_L_gev))) > 0.0)

    sum_mnu = float(sum(m_nu))
    m_lightest = float(min(m_nu))

    phys_floor_ev = MIN_PHYSICAL_SUM_MNU_IO_EV if ordering == "IO" else MIN_PHYSICAL_SUM_MNU_NO_EV
    sum_mnu_finite = math.isfinite(sum_mnu)
    meets_floor = sum_mnu_finite and (sum_mnu >= phys_floor_ev)

    p_desi = meets_floor and (sum_mnu <= DESI_DR2_LCDM_SUM_MNU_EV)
    p_lens = meets_floor and (sum_mnu <= DESI_DR2_LENSING_SUM_MNU_EV)
    p_planck = meets_floor and (sum_mnu <= PLANCK_2018_LCDM_SUM_MNU_EV)
    p_w0wa = meets_floor and (sum_mnu <= DESI_DR2_W0WA_SUM_MNU_EV)

    if not sum_mnu_finite:
        # NaN/Inf sum(m_nu) is a numerical failure, not a below-floor physics result.
        c_status: CosmoSumMnuStatus = "NON_FINITE_SUM_MNU"
    elif not meets_floor:
        c_status = "BELOW_OSCILLATION_FLOOR"
    elif p_desi:
        c_status = "PASSES_DESI_DR2_LCDM"
    elif p_lens:
        c_status = "PASSES_DESI_LENSING_ONLY"
    elif p_planck:
        c_status = "PASSES_PLANCK_2018_ONLY"
    elif p_w0wa:
        c_status = "PASSES_W0WA_CDM_ONLY"
    else:
        c_status = "EXCLUDED_BY_COSMOLOGY"

    p_klz_cons = m_bb_mev <= KAMLAND_ZEN_800_HIGH_MEV
    p_klz_agg = m_bb_mev <= KAMLAND_ZEN_800_LOW_MEV
    p_l200_cons = m_bb_mev <= LEGEND_200_HIGH_MEV
    l1000_test = LEGEND_1000_LOW_MEV <= m_bb_mev <= KAMLAND_ZEN_800_HIGH_MEV

    if not math.isfinite(m_bb_mev):
        # NaN/Inf m_bb is a numerical failure, not a KamLAND-Zen exclusion.
        bb_status: ZeroNuBBStatus = "NON_FINITE_M_BB"
    elif not p_klz_cons:
        bb_status = "EXCLUDED_BY_KAMLAND_ZEN_CONSERVATIVE"
    elif not p_klz_agg:
        bb_status = "IN_KAMLAND_ZEN_NME_BAND"
    elif m_bb_mev >= LEGEND_1000_LOW_MEV:
        bb_status = "TESTABLE_BY_LEGEND_1000"
    else:
        bb_status = "BELOW_LEGEND_1000_REACH"

    return CosmologyAnd0NuBBReport(
        ordering=ordering,
        m_nu_ev=(m_nu[0], m_nu[1], m_nu[2]),
        m_lightest_ev=m_lightest,
        sum_m_nu_ev=sum_mnu,
        m_betabeta_mev=m_bb_mev,
        passes_desi_dr2_lcdm=p_desi,
        passes_desi_dr2_lensing=p_lens,
        passes_planck_2018=p_planck,
        passes_desi_dr2_w0wa=p_w0wa,
        sum_mnu_status=c_status,
        passes_kamland_zen_conservative=p_klz_cons,
        passes_kamland_zen_aggressive=p_klz_agg,
        passes_legend_200_conservative=p_l200_cons,
        testable_by_legend_1000=l1000_test,
        zero_nubb_status=bb_status,
        from_rg_evolution=from_rg,
        has_unevolved_type_ii=has_unevolved_t2,
    )

# =============================================================================
# 5. Blackboard BridgeMorphism Gates & Rational Symbol Dictionary Builder
# =============================================================================

@dataclass(frozen=True)
class LeptogenesisCosmoGateConfig:
    enforce_leptogenesis_sign: bool = True
    enforce_leptogenesis_magnitude: bool = True
    eta_b_min_ratio: float = 0.25
    eta_b_max_ratio: float = 4.0
    sum_mnu_policy: SumMnuPolicy = "desi_dr2_lcdm"
    enforce_kamland_zen_strict: bool = False  # False -> 122 meV (conservative NME); True -> 28 meV

def build_leptogenesis_cosmo_bridge_checks(
    lepto: LeptogenesisReport,
    cosmo: CosmologyAnd0NuBBReport,
    *,
    gate_cfg: LeptogenesisCosmoGateConfig | None = None,
) -> tuple[list[CommutingCheck], dict[str, ExprAST]]:
    """
    Emit canonical CommutingChecks & ExactRational ExprASTs to attach onto any
    RG_FLOW_LIFT BridgeMorphism in spin10_yukawa_blackboard.py.
    """
    cfg = gate_cfg or LeptogenesisCosmoGateConfig()
    checks: list[CommutingCheck] = []

    # 0. Certification provenance gates: require boltzmann_ode solver and RG-evolved Type-II M_L
    if lepto.solver_mode != "boltzmann_ode":
        checks.append(
            CommutingCheck(
                source_op="leptogenesis_boltzmann_ode_solver_gate",
                target_op="solver_mode == 'boltzmann_ode' (analytic_bdp disallowed for certification)",
                discrepancy_norm=1.0,
                exact_symbolic_match=False,
            )
        )
    if (not cosmo.from_rg_evolution) and cosmo.has_unevolved_type_ii:
        checks.append(
            CommutingCheck(
                source_op="cosmo_type_ii_rg_evolution_gate",
                target_op="Type-II M_L must be RG-evolved via W_nu(M_GUT) = -M_L/v^2",
                discrepancy_norm=1.0,
                exact_symbolic_match=False,
            )
        )

    # 1. Leptogenesis baryon-asymmetry sign gate (eta_B > 0)
    ratio = lepto.eta_B_ratio
    ratio_fin = math.isfinite(ratio)
    if cfg.enforce_leptogenesis_sign:
        sign_ok = ratio_fin and lepto.has_correct_sign
        sign_fail_norm = (
            (max(abs(ratio), 1e-12) if ratio != 0.0 else 1.0)
            if ratio_fin
            else 1e12
        )
        checks.append(
            CommutingCheck(
                source_op="leptogenesis_eta_b_sign_gate",
                target_op="eta_B > 0 (matter over antimatter)",
                discrepancy_norm=0.0 if sign_ok else sign_fail_norm,
                exact_symbolic_match=sign_ok,
            )
        )

    # 2. Leptogenesis magnitude gate (eta_B within [min_ratio, max_ratio] * 6.12e-10)
    if cfg.enforce_leptogenesis_magnitude:
        mag_ok = ratio_fin and (cfg.eta_b_min_ratio <= ratio <= cfg.eta_b_max_ratio)
        if not ratio_fin:
            disc = 1e12
        elif ratio < cfg.eta_b_min_ratio:
            disc = cfg.eta_b_min_ratio - ratio
        elif ratio > cfg.eta_b_max_ratio:
            disc = ratio - cfg.eta_b_max_ratio
        else:
            disc = 0.0
        checks.append(
            CommutingCheck(
                source_op="leptogenesis_eta_b_magnitude_gate",
                target_op=f"{cfg.eta_b_min_ratio:.2f} <= eta_B / 6.12e-10 <= {cfg.eta_b_max_ratio:.2f}",
                discrepancy_norm=0.0 if mag_ok else abs(disc),
                exact_symbolic_match=mag_ok,
            )
        )

    # 3. Cosmological sum(m_nu) gates: active policy (DESI DR2 / lensing / Planck / w0wa)
    lim_ev = SUM_MNU_POLICY_LIMITS_EV[cfg.sum_mnu_policy]
    phys_floor_ev = (
        MIN_PHYSICAL_SUM_MNU_IO_EV if cosmo.ordering == "IO" else MIN_PHYSICAL_SUM_MNU_NO_EV
    )
    sum_fin = math.isfinite(cosmo.sum_m_nu_ev)
    pol_ok = sum_fin and (phys_floor_ev <= cosmo.sum_m_nu_ev <= lim_ev)
    if not sum_fin:
        pol_disc = 1e12
    elif cosmo.sum_m_nu_ev < phys_floor_ev:
        pol_disc = phys_floor_ev - cosmo.sum_m_nu_ev
    elif cosmo.sum_m_nu_ev > lim_ev:
        pol_disc = cosmo.sum_m_nu_ev - lim_ev
    else:
        pol_disc = 0.0
    op_name = (
        "cosmo_desi_sum_mnu_gate"
        if cfg.sum_mnu_policy in ("desi_dr2_lcdm", "desi_dr2_lensing", "desi_dr2_w0wa")
        else "cosmo_planck_sum_mnu_gate"
    )
    checks.append(
        CommutingCheck(
            source_op=op_name,
            target_op=f"{phys_floor_ev:.3f} <= sum(m_nu) <= {lim_ev:.3f} eV ({cfg.sum_mnu_policy})",
            discrepancy_norm=pol_disc,
            exact_symbolic_match=pol_ok,
        )
    )

    # Always include conservative Planck 2018 0.120 eV baseline check if policy is tighter
    if cfg.sum_mnu_policy != "planck_2018":
        planck_ok = sum_fin and cosmo.passes_planck_2018
        if not sum_fin:
            planck_disc = 1e12
        elif cosmo.sum_m_nu_ev < phys_floor_ev:
            planck_disc = phys_floor_ev - cosmo.sum_m_nu_ev
        elif cosmo.sum_m_nu_ev > PLANCK_2018_LCDM_SUM_MNU_EV:
            planck_disc = cosmo.sum_m_nu_ev - PLANCK_2018_LCDM_SUM_MNU_EV
        else:
            planck_disc = 0.0
        checks.append(
            CommutingCheck(
                source_op="cosmo_planck_sum_mnu_gate",
                target_op=f"{phys_floor_ev:.3f} <= sum(m_nu) <= {PLANCK_2018_LCDM_SUM_MNU_EV:.3f} eV (Planck 2018)",
                discrepancy_norm=planck_disc,
                exact_symbolic_match=planck_ok,
            )
        )

    # 4. 0nu2beta KamLAND-Zen 800 & LEGEND-200 gates
    mbb_fin = math.isfinite(cosmo.m_betabeta_mev)
    klz_lim = KAMLAND_ZEN_800_LOW_MEV if cfg.enforce_kamland_zen_strict else KAMLAND_ZEN_800_HIGH_MEV
    klz_ok = mbb_fin and (cosmo.m_betabeta_mev <= klz_lim)
    checks.append(
        CommutingCheck(
            source_op="cosmo_kamland_zen_mbb_gate",
            target_op=f"m_bb <= {klz_lim:.1f} meV (KamLAND-Zen 800)",
            discrepancy_norm=0.0 if klz_ok else ((cosmo.m_betabeta_mev - klz_lim) if mbb_fin else 1e12),
            exact_symbolic_match=klz_ok,
        )
    )
    l200_ok = mbb_fin and cosmo.passes_legend_200_conservative
    checks.append(
        CommutingCheck(
            source_op="cosmo_legend_200_mbb_gate",
            target_op=f"m_bb <= {LEGEND_200_HIGH_MEV:.1f} meV (LEGEND-200)",
            discrepancy_norm=0.0
            if l200_ok
            else ((cosmo.m_betabeta_mev - LEGEND_200_HIGH_MEV) if mbb_fin else 1e12),
            exact_symbolic_match=l200_ok,
        )
    )

    regime_int = {"1_flavor": 1, "2_flavor": 2, "3_flavor": 3}[lepto.flavor_regime]
    eps_vals = list(lepto.cp_report.eps_1_by_flavor.values())
    max_abs_eps1 = (
        max(abs(v) for v in eps_vals)
        if eps_vals and all(math.isfinite(v) for v in eps_vals)
        else float("nan")
    )
    mr1_raw = lepto.cp_report.m_R_gev[0]
    log10_mr1 = math.log10(max(mr1_raw, 1.0)) if math.isfinite(mr1_raw) else float("nan")

    sym_dict: dict[str, ExprAST] = {
        "Lepto_Flavor_Regime": Rat(regime_int),
    }
    numeric_entries: tuple[tuple[str, float, int], ...] = (
        ("Lepto_Log10_MR1_GeV", log10_mr1, 1000),
        ("Lepto_Eta_B_x1e10", lepto.eta_B_total * 1e10, 1000),
        ("Lepto_Eta_B_N1_x1e10", lepto.eta_B_n1 * 1e10, 1000),
        ("Lepto_Eta_B_N2_x1e10", lepto.eta_B_n2_est * 1e10, 1000),
        ("Lepto_Max_Abs_Eps1_x1e6", max_abs_eps1 * 1e6, 1000),
        ("Lepto_K1_Total", lepto.cp_report.K_1_total, 100),
        ("Cosmo_Sum_Mnu_meV", cosmo.sum_m_nu_ev * 1e3, 1000),
        ("Cosmo_M_Lightest_meV", cosmo.m_lightest_ev * 1e3, 1000),
        ("Cosmo_M_BetaBeta_meV", cosmo.m_betabeta_mev, 1000),
    )
    all_finite = True
    for key, value, max_denom in numeric_entries:
        if math.isfinite(value):
            sym_dict[key] = rat_ast_bounded(value, max_denom=max_denom)
        else:
            all_finite = False
    sym_dict["Lepto_Cosmo_All_Finite"] = Rat(1 if all_finite else 0)
    return checks, sym_dict

def evaluate_leptogenesis_and_cosmo(
    boundary: GUTYukawaBoundaryExport,
    *,
    rg_result: CoupledRGResult | None = None,
    ordering: NeutrinoOrdering = "NO",
    gate_cfg: LeptogenesisCosmoGateConfig | None = None,
    solver_mode: BoltzmannSolverMode = "boltzmann_ode",
    initial_abundance: InitialAbundance = "thermal",
) -> tuple[LeptogenesisReport, CosmologyAnd0NuBBReport, list[CommutingCheck], dict[str, ExprAST]]:
    """Single-call convenience entrypoint returning reports + ready-to-merge BridgeMorphism gates."""
    cfg = gate_cfg or LeptogenesisCosmoGateConfig()
    lepto = evaluate_flavored_leptogenesis(
        boundary,
        rg_result=rg_result,
        solver_mode=solver_mode,
        initial_abundance=initial_abundance,
        eta_b_min_ratio=cfg.eta_b_min_ratio,
        eta_b_max_ratio=cfg.eta_b_max_ratio,
    )
    cosmo = evaluate_cosmology_and_0nubb(
        boundary, rg_result=rg_result, ordering=ordering
    )
    checks, sym_dict = build_leptogenesis_cosmo_bridge_checks(lepto, cosmo, gate_cfg=cfg)
    return lepto, cosmo, checks, sym_dict
