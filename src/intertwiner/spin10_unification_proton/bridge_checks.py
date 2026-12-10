from __future__ import annotations

import math

from intertwiner.blackboard_ast import ExprAST, Rat, rat_ast_bounded
from intertwiner.clifford_bridge_proposer import CommutingCheck

from .proton_decay import ProtonDecayReport
from .unification import TwoStageUnificationResult


def build_unification_proton_bridge_checks(
    unif: TwoStageUnificationResult,
    pdecay: ProtonDecayReport,
    *,
    enforce_hyper_k_10yr: bool = False,
) -> tuple[list[CommutingCheck], dict[str, ExprAST]]:
    """
    Emit canonical CommutingChecks & ExactRational ExprASTs to attach onto any
    RG_FLOW_LIFT BridgeMorphism in spin10_yukawa_blackboard.py.

    Non-finite observables are omitted from ``sym_dict`` rather than encoded as
    ``Rat(0)``, and ``Unification_Proton_All_Finite`` records ``Rat(1)`` iff all
    emitted scalar metrics are finite.
    """
    res_fin = math.isfinite(unif.residual_norm)
    tau_fin = math.isfinite(pdecay.tau_e_pi0_yr) and pdecay.tau_e_pi0_yr > 0.0
    log10_tau = math.log10(max(pdecay.tau_e_pi0_yr, 1.0)) if tau_fin else float("nan")
    checks = [
        CommutingCheck(
            source_op="unification_two_stage_convergence",
            target_op=f"2-loop {unif.chain} gauge unification residual < 1e-6",
            discrepancy_norm=0.0 if unif.converged else (unif.residual_norm if res_fin else 1e12),
            exact_symbolic_match=unif.converged,
        ),
        CommutingCheck(
            source_op="unification_sub_planck_hierarchy",
            target_op="M_Z < M_I < M_GUT < M_Pl_red & alpha_GUT^-1 > 1",
            discrepancy_norm=0.0 if unif.is_hierarchy_physical else 1.0,
            exact_symbolic_match=unif.is_hierarchy_physical,
        ),
        CommutingCheck(
            source_op="proton_decay_super_k_gate",
            target_op=f"tau(p -> e+ pi0) >= {pdecay.super_k_bound_yr:.2e} yr",
            discrepancy_norm=0.0
            if pdecay.passes_super_k
            else (max(0.0, math.log10(pdecay.super_k_bound_yr) - log10_tau) if tau_fin else 1e12),
            exact_symbolic_match=pdecay.passes_super_k,
        ),
    ]
    if enforce_hyper_k_10yr:
        hk_ok = (
            unif.is_hierarchy_physical
            and tau_fin
            and (pdecay.tau_e_pi0_yr >= pdecay.hyper_k_10yr_yr)
        )
        checks.append(
            CommutingCheck(
                source_op="proton_decay_hyper_k_gate",
                target_op=f"tau(p -> e+ pi0) >= {pdecay.hyper_k_10yr_yr:.2e} yr",
                discrepancy_norm=0.0
                if hk_ok
                else (max(0.0, math.log10(pdecay.hyper_k_10yr_yr) - log10_tau) if tau_fin else 1e12),
                exact_symbolic_match=hk_ok,
            )
        )

    raw_symbols: dict[str, float] = {
        "GUT_Log10_M_I_GeV": unif.log10_m_i_gev,
        "GUT_Log10_M_GUT_GeV": unif.log10_m_gut_gev,
        "GUT_Alpha_Inv": unif.alpha_gut_inv,
        "Proton_Log10_Tau_e_pi0_Yr": log10_tau,
        "Proton_A_SL": pdecay.A_SL,
        "Proton_A_SR": pdecay.A_SR,
    }
    sym_dict: dict[str, ExprAST] = {}
    all_finite = True
    for key, val in raw_symbols.items():
        if math.isfinite(val):
            sym_dict[key] = rat_ast_bounded(val, max_denom=1000)
        else:
            all_finite = False
    sym_dict["Unification_Proton_All_Finite"] = Rat(1 if all_finite else 0)
    return checks, sym_dict
