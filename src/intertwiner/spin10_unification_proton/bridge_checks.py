from __future__ import annotations

import math
from fractions import Fraction

import sympy as sp

from intertwiner.blackboard_ast import ExprAST, Op, Rat, Sym, ast_to_sympy, rat_ast_bounded
from intertwiner.clifford_bridge_proposer import BridgeMorphism, CommutingCheck

from .models import M_PLANCK_RED_GEV, M_Z_GEV, build_intermediate_beta_system
from .proton_decay import ProtonDecayReport
from .unification import TwoStageUnificationResult


def _hierarchy_hinge_distance(unif: TwoStageUnificationResult) -> float:
    """Return 0.0 when hierarchy is physical, 1e12 on non-finite, or positive hinge violation."""
    if unif.is_hierarchy_physical:
        return 0.0
    if not (
        math.isfinite(unif.log10_m_i_gev)
        and math.isfinite(unif.log10_m_gut_gev)
        and math.isfinite(unif.alpha_gut_inv)
    ):
        return 1e12
    log10_mz = math.log10(M_Z_GEV)
    log10_mpl = math.log10(M_PLANCK_RED_GEV)
    hinge = (
        max(0.0, log10_mz - unif.log10_m_i_gev)
        + max(0.0, unif.log10_m_i_gev - unif.log10_m_gut_gev)
        + max(0.0, unif.log10_m_gut_gev - log10_mpl)
        + max(0.0, 1.0 - unif.alpha_gut_inv)
    )
    return hinge if hinge > 0.0 else 1e-12


def build_unification_proton_bridge_checks(
    unif: TwoStageUnificationResult,
    pdecay: ProtonDecayReport,
    *,
    enforce_hyper_k_10yr: bool = False,
    threshold_eta_budget: float = 0.0,
    threshold_eta_max_used: float = 0.0,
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
            target_op=f"2-loop {unif.chain} gauge unification converged within solver tolerance",
            discrepancy_norm=unif.residual_norm if res_fin else 1e12,
            exact_symbolic_match=unif.converged,
        ),
        CommutingCheck(
            source_op="unification_sub_planck_hierarchy",
            target_op="M_Z < M_I < M_GUT < M_Pl_red & alpha_GUT^-1 > 1",
            discrepancy_norm=_hierarchy_hinge_distance(unif),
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

    if threshold_eta_budget > 0.0 or threshold_eta_max_used > 0.0:
        eta_fin = math.isfinite(threshold_eta_budget) and math.isfinite(threshold_eta_max_used)
        eta_ok = (
            eta_fin
            and threshold_eta_budget >= 0.0
            and threshold_eta_max_used >= 0.0
            and threshold_eta_max_used <= threshold_eta_budget + 1e-9
        )
        checks.append(
            CommutingCheck(
                source_op="unification_threshold_eta_budget_gate",
                target_op=f"max_S |ln(M_S/M_scale)| <= {threshold_eta_budget:.3f}",
                discrepancy_norm=0.0
                if eta_ok
                else (max(0.0, threshold_eta_max_used - threshold_eta_budget) if eta_fin else 1e12),
                exact_symbolic_match=eta_ok,
            )
        )

    raw_symbols: dict[str, float] = {
        "GUT_Log10_M_I_GeV": unif.log10_m_i_gev,
        "GUT_Log10_M_GUT_GeV": unif.log10_m_gut_gev,
        "GUT_Alpha_Inv": unif.alpha_gut_inv,
        "Proton_Log10_Tau_e_pi0_Yr": log10_tau,
        "Proton_A_SL": pdecay.A_SL,
        "Proton_A_SR": pdecay.A_SR,
        "Unification_Threshold_Eta_Budget": threshold_eta_budget,
        "Unification_Threshold_Eta_Max_Used": threshold_eta_max_used,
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


def _frac_to_rat_ast(val: Fraction) -> ExprAST:
    return Rat(val.numerator, val.denominator)


def _linear_combination_ast(terms: list[tuple[Fraction, str]]) -> ExprAST:
    prod_terms = [Op("mul", _frac_to_rat_ast(coeff), Sym(name)) for coeff, name in terms]
    acc = prod_terms[0]
    for nxt in prod_terms[1:]:
        acc = Op("add", acc, nxt)
    return acc


def build_ps422_1loop_unification_bridge(
    source_hash: str,
    *,
    target_hash: str | None = None,
    complex_bidoublet: bool = True,
    include_sigma_15_2_2: bool = False,
) -> BridgeMorphism:
    """
    Construct a formal ``UV_TO_IR_SYMMETRY_BREAKING`` ``BridgeMorphism`` encoding the
    exact rational 1-loop Pati-Salam ``PS_422`` (SU(4)_C x SU(2)_L x SU(2)_R) gauge RG
    evolution between ``M_I`` and ``M_GUT``:
      ``alpha_a^-1(M_I) = alpha_gut_inv + b_a * delta_t_2pi``
    together with the exact Pati-Salam hypercharge matching relation at ``M_I``:
      ``alpha_1y_inv = (3/5) * alpha_2r_inv + (2/5) * alpha_4c_inv``
    and two non-trivial scale-free linear gauge-unification invariants certified by Lean 4:
      1. ``(b_2L - b_2R)*alpha_4c_inv + (b_2R - b_4C)*alpha_2l_inv + (b_4C - b_2L)*alpha_2r_inv = 0``
      2. ``(b_2L - b_1Y_eff)*alpha_4c_inv + (b_1Y_eff - b_4C)*alpha_2l_inv + (b_4C - b_2L)*alpha_1y_inv = 0``
    """
    ps_sys = build_intermediate_beta_system(
        "PS_422",
        complex_bidoublet=complex_bidoublet,
        include_sigma_15_2_2=include_sigma_15_2_2,
    )
    b_4c, b_2l, b_2r = ps_sys.b_1loop
    b_1y_eff = Fraction(3, 5) * b_2r + Fraction(2, 5) * b_4c

    a_gut = Sym("alpha_gut_inv")
    dt = Sym("delta_t_2pi")
    sym_dict: dict[str, ExprAST] = {
        "alpha_4c_inv": Op("add", a_gut, Op("mul", _frac_to_rat_ast(b_4c), dt)),
        "alpha_2l_inv": Op("add", a_gut, Op("mul", _frac_to_rat_ast(b_2l), dt)),
        "alpha_2r_inv": Op("add", a_gut, Op("mul", _frac_to_rat_ast(b_2r), dt)),
        "alpha_1y_inv": Op(
            "add",
            Op("mul", Rat(3, 5), Op("add", a_gut, Op("mul", _frac_to_rat_ast(b_2r), dt))),
            Op("mul", Rat(2, 5), Op("add", a_gut, Op("mul", _frac_to_rat_ast(b_4c), dt))),
        ),
    }

    eq_ps422 = Op(
        "eq",
        _linear_combination_ast([
            (b_2l - b_2r, "alpha_4c_inv"),
            (b_2r - b_4c, "alpha_2l_inv"),
            (b_4c - b_2l, "alpha_2r_inv"),
        ]),
        Rat(0),
    )
    eq_sm_match = Op(
        "eq",
        _linear_combination_ast([
            (b_2l - b_1y_eff, "alpha_4c_inv"),
            (b_1y_eff - b_4c, "alpha_2l_inv"),
            (b_4c - b_2l, "alpha_1y_inv"),
        ]),
        Rat(0),
    )

    def _verify_symbolic_eq(eq_ast: ExprAST, coeffs: tuple[Fraction, ...]) -> bool:
        if any(c == 0 for c in coeffs):
            return False
        subs_map = {sp.Symbol(k): ast_to_sympy(v) for k, v in sym_dict.items()}
        lhs_s = ast_to_sympy(eq_ast.args[0]).subs(subs_map)
        rhs_s = ast_to_sympy(eq_ast.args[1]).subs(subs_map)
        return bool(sp.simplify(sp.expand(lhs_s - rhs_s)) == 0)

    ps422_coeffs = (b_2l - b_2r, b_2r - b_4c, b_4c - b_2l)
    sm_coeffs = (b_2l - b_1y_eff, b_1y_eff - b_4c, b_4c - b_2l)
    ps422_ok = _verify_symbolic_eq(eq_ps422, ps422_coeffs)
    sm_ok = _verify_symbolic_eq(eq_sm_match, sm_coeffs)

    checks = [
        CommutingCheck(
            source_op="ps422_1loop_rg_unification_invariant",
            target_op="(b_2L - b_2R) a_4C^-1 + (b_2R - b_4C) a_2L^-1 + (b_4C - b_2L) a_2R^-1 = 0",
            discrepancy_norm=0.0 if ps422_ok else 1.0,
            exact_symbolic_match=ps422_ok,
            formal_equation=eq_ps422,
        ),
        CommutingCheck(
            source_op="ps422_1loop_sm_hypercharge_unification_invariant",
            target_op="(b_2L - b_1Y) a_4C^-1 + (b_1Y - b_4C) a_2L^-1 + (b_4C - b_2L) a_1Y^-1 = 0",
            discrepancy_norm=0.0 if sm_ok else 1.0,
            exact_symbolic_match=sm_ok,
            formal_equation=eq_sm_match,
        ),
    ]
    return BridgeMorphism(
        source_hash=source_hash,
        target_hash=target_hash,
        morphism_kind="UV_TO_IR_SYMMETRY_BREAKING",
        symbol_dictionary=sym_dict,
        commuting_checks=checks,
        validity_constraints=[eq_ps422, eq_sm_match],
    )
