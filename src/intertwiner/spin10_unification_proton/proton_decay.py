from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from intertwiner._contracts import GUTYukawaBoundaryExport

from .models import (
    HBAR_GEV_YR,
    HYPER_K_10YR_TAU_E_PI0_YR,
    HYPER_K_20YR_TAU_E_PI0_YR,
    M_PI0_GEV,
    M_PIPLUS_GEV,
    M_PROTON_GEV,
    M_Z_GEV,
    SUPER_K_TAU_E_PI0_YR,
    SUPER_K_TAU_MU_PI0_YR,
    SUPER_K_TAU_NU_PIPLUS_YR,
    HyperKStatus,
    IntermediateChain,
    build_sm_gauge_beta_system,
)
from .unification import TwoStageUnificationResult, _match_gut_to_intermediate

# =============================================================================
# 3. Exact d=6 Proton Lifetime Calculator (p -> e+ pi0) & Super-K / Hyper-K Gate
# =============================================================================

@dataclass(frozen=True)
class ProtonDecayReport:
    chain: IntermediateChain
    m_gut_gev: float
    alpha_gut_inv: float
    A_L: float
    A_SL: float
    A_SR: float
    v_ud_eff: float
    c_RL_factor: float
    c_LR_factor: float
    w0_lattice_gev2: float
    gamma_e_pi0_gev: float
    tau_e_pi0_yr: float
    tau_min_yr: float          # Conservative lower edge (lattice +1sigma W0)
    tau_max_yr: float          # Upper edge (lattice -1sigma W0)
    super_k_bound_yr: float
    hyper_k_10yr_yr: float
    hyper_k_20yr_yr: float
    passes_super_k: bool
    passes_super_k_conservative: bool
    hyper_k_status: HyperKStatus
    # Secondary d=6 gauge-mediated channels (exact SO(10) flavor overlaps & isospin factors)
    gamma_mu_pi0_gev: float = float("nan")
    tau_mu_pi0_yr: float = float("nan")
    gamma_nu_piplus_gev: float = float("nan")
    tau_nu_piplus_yr: float = float("nan")
    br_ratio_nu_piplus_over_e_pi0: float = float("nan")
    br_ratio_mu_pi0_over_e_pi0: float = float("nan")
    passes_super_k_mu_pi0: bool = False
    passes_super_k_nu_piplus: bool = False

def _short_distance_rg_factor(
    a_inv_hi: np.ndarray,
    a_inv_lo: np.ndarray,
    gamma: np.ndarray,
    b: np.ndarray,
    delta_t: float,
) -> float:
    """
    Evaluate 1-loop short-distance enhancement prod_i (alpha_i(lo)/alpha_i(hi))^(-gamma_i/b_i)
    with exact smooth limit exp(gamma_i * delta_t / (2*pi*alpha_inv_hi)) when b_i == 0.
    Reject nonpositive inverse couplings and unrepresentable factors. Clipping either
    would change the inferred lifetime and potentially the exclusion decision.
    """
    if not math.isfinite(delta_t):
        raise ValueError("Short-distance RG interval must be finite.")
    span = float(delta_t) / math.tau
    logs: list[float] = []
    for row in zip(a_inv_hi, a_inv_lo, gamma, b, strict=True):
        ahi, alo, gi, bi = map(float, row)
        if not (math.isfinite(ahi) and ahi > 0 and math.isfinite(alo) and alo > 0):
            raise ValueError("Short-distance RG inverse couplings must be finite and positive.")
        if not (math.isfinite(gi) and math.isfinite(bi)):
            raise ValueError("Short-distance RG coefficients must be finite.")

        # At one loop alo - ahi = b * span. Recover the small increment before
        # rounding the endpoints, but preserve distinct matched/two-loop endpoints.
        change = alo - ahi
        running = bi * span
        if bi == 0.0:
            term = gi * span / ahi
        elif abs(running) <= 0.5 * ahi and abs(change - running) <= math.ulp(ahi) + math.ulp(alo):
            x = running / ahi
            term = gi * span / ahi * (math.log1p(x) / x if x else 1.0)
        else:
            log_ratio = math.log1p(change / ahi) if abs(change) <= 0.5 * ahi else math.log(alo) - math.log(ahi)
            term = gi * log_ratio / bi
        if not math.isfinite(term):
            raise ValueError("Non-finite logarithm of short-distance RG factor.")
        logs.append(term)

    # Individual factors can overflow even when their product is representable.
    try:
        factor = math.exp(math.fsum(logs))
    except OverflowError as exc:
        raise ValueError("Overflow in short-distance RG factor.") from exc
    if not math.isfinite(factor) or factor <= 0.0:
        raise ValueError("Unrepresentable short-distance RG factor.")
    return factor


def _wilson_square(amplitude: float) -> float:
    """Allow exact channel cancellations but reject loss of range when squaring."""
    squared = amplitude * amplitude
    if not math.isfinite(squared) or (squared == 0.0 and amplitude != 0.0):
        raise ValueError("Unrepresentable squared proton-decay Wilson coefficient.")
    return squared


LATTICE_W0_PRESETS: dict[str, tuple[float, float]] = {
    "aoki_2017": (0.131, 0.013),
    "yoo_2022": (0.151, 0.026),
}


def compute_long_distance_qcd_factor(alpha_s_mz: float) -> float:
    """
    Compute 1-loop QCD long-distance enhancement A_L from M_Z -> mu_had = 2 GeV
    across the bottom-quark threshold m_b = 4.18 GeV (gamma_QCD = -2, b3 = -23/3 -> -25/3).
    """
    m_b = 4.18
    mu_had = 2.0
    a_mz_inv = 1.0 / max(alpha_s_mz, 1e-6)
    a_mb_inv = a_mz_inv - (-23.0 / 3.0) / (2.0 * math.pi) * math.log(m_b / M_Z_GEV)
    a_2_inv = a_mb_inv - (-25.0 / 3.0) / (2.0 * math.pi) * math.log(mu_had / m_b)
    r_5 = max(a_mz_inv / max(a_mb_inv, 1e-6), 1e-6)
    r_4 = max(a_mb_inv / max(a_2_inv, 1e-6), 1e-6)
    return float((r_5 ** (6.0 / 23.0)) * (r_4 ** (6.0 / 25.0)))


def compute_proton_decay_e_pi0(
    unif: TwoStageUnificationResult,
    *,
    boundary: GUTYukawaBoundaryExport | None = None,
    m_x_ratio: float = 1.0,
    m_xprime_ratio: float = 1.0,
    w0_lattice_gev2: float = 0.131,
    w0_err_gev2: float = 0.013,
    lattice_preset: Literal["aoki_2017", "yoo_2022"] | None = None,
    A_L: float | None = None,
    super_k_bound_yr: float = SUPER_K_TAU_E_PI0_YR,
) -> ProtonDecayReport:
    """
    Compute d=6 gauge-boson-mediated proton lifetime tau(p -> e+ pi0) in Spin(10)
    with both (X, Y) and (X', Y') leptoquarks:
      1. Integrates 1-loop short-distance RG enhancements A_SL, A_SR dynamically
         across M_GUT -> M_I (using G_422 or G_3221 anomalous dimensions) and
         M_I -> M_Z (using exact Abbott-Wise 1980 SM anomalous dimensions:
         gamma_1 = 23/20 for A_SR [e^c, d] and 11/20 for A_SL [e, d^c]).
      2. Incorporates left- and right-handed flavor rotations (U_u, U_d, U_e,
         V_u, V_d, V_e) from `boundary` when supplied (essential when Y_120 != 0),
         falling back to PDG |V_ud| = 0.9742 otherwise.
      3. Uses exact Fierz factor of 2 converting vector currents to scalar lattice
         matrix element W_0 (default Aoki et al. 2017 W_0 = 0.131(13) GeV^2;
         updated Yoo et al. 2022 lattice value is W_0 = 0.151(26) GeV^2).
      4. Evaluates Super-K (2.4e34 yr) & Hyper-K (7.8e34 / 1.3e35 yr) gates.
    """
    if lattice_preset is not None:
        w0_lattice_gev2, w0_err_gev2 = LATTICE_W0_PRESETS[lattice_preset]
    if (not math.isfinite(m_x_ratio)) or m_x_ratio <= 0.0:
        raise ValueError(f"m_x_ratio must be finite and > 0, got {m_x_ratio!r}.")
    if (not math.isfinite(m_xprime_ratio)) or m_xprime_ratio <= 0.0:
        raise ValueError(f"m_xprime_ratio must be finite and > 0, got {m_xprime_ratio!r}.")

    if len(unif.alpha_inv_at_mz_pred) != 3:
        raise ValueError(
            f"alpha_inv_at_mz_pred must have exactly 3 SM entries, got {len(unif.alpha_inv_at_mz_pred)}."
        )
    a_inv_mz_3 = float(unif.alpha_inv_at_mz_pred[2])
    resolved_A_L = (
        float(A_L)
        if A_L is not None
        else compute_long_distance_qcd_factor(1.0 / max(a_inv_mz_3, 1e-6))
    )

    unif_valid = (
        unif.converged
        and unif.is_hierarchy_physical
        and math.isfinite(unif.alpha_gut_inv)
        and unif.alpha_gut_inv > 0.0
        and math.isfinite(unif.alpha_gut)
        and unif.alpha_gut > 0.0
        and math.isfinite(unif.m_gut_gev)
        and unif.m_gut_gev > 0.0
        and math.isfinite(unif.m_i_gev)
        and unif.m_i_gev > 0.0
    )
    if not unif_valid:
        nan = float("nan")
        return ProtonDecayReport(
            chain=unif.chain,
            m_gut_gev=unif.m_gut_gev,
            alpha_gut_inv=unif.alpha_gut_inv,
            A_L=resolved_A_L,
            A_SL=nan,
            A_SR=nan,
            v_ud_eff=0.9742,
            c_RL_factor=nan,
            c_LR_factor=nan,
            w0_lattice_gev2=w0_lattice_gev2,
            gamma_e_pi0_gev=nan,
            tau_e_pi0_yr=nan,
            tau_min_yr=nan,
            tau_max_yr=nan,
            super_k_bound_yr=super_k_bound_yr,
            hyper_k_10yr_yr=HYPER_K_10YR_TAU_E_PI0_YR,
            hyper_k_20yr_yr=HYPER_K_20YR_TAU_E_PI0_YR,
            passes_super_k=False,
            passes_super_k_conservative=False,
            # Non-converged/unphysical unification is a distinct failure mode from a
            # genuine Super-K exclusion on a finite lifetime.
            hyper_k_status="UNIFICATION_NOT_PHYSICAL",
        )

    sm_sys = build_sm_gauge_beta_system()
    b_sm = sm_sys.b_np
    int_sys = unif.intermediate_beta_system
    b_int = int_sys.b_np

    # Short-distance factor across M_I -> M_Z:
    # Exact Abbott-Wise (1980) U(1)_Y anomalous dimensions:
    #   SR (e^c, d): gamma_1 = 23/20,  SL (e, d^c): gamma_1 = 11/20.
    a_inv_mz = np.asarray(unif.alpha_inv_at_mz_pred, dtype=np.float64)
    a_inv_mi_sm = np.asarray(unif.alpha_inv_at_mi_below_sm, dtype=np.float64)
    dt_sm = math.log(max(unif.m_i_gev, M_Z_GEV) / M_Z_GEV)

    gamma_sm_SL = np.array([11.0 / 20.0, 9.0 / 4.0, 2.0], dtype=np.float64)  # (e, d^c)
    gamma_sm_SR = np.array([23.0 / 20.0, 9.0 / 4.0, 2.0], dtype=np.float64)  # (e^c, d)
    A_SL_sm = _short_distance_rg_factor(a_inv_mi_sm, a_inv_mz, gamma_sm_SL, b_sm, dt_sm)
    A_SR_sm = _short_distance_rg_factor(a_inv_mi_sm, a_inv_mz, gamma_sm_SR, b_sm, dt_sm)

    # Short-distance factor across M_GUT -> M_I (preserving any GUT threshold shifts)
    a_inv_gut_int = _match_gut_to_intermediate(
        unif.chain,
        unif.alpha_gut_inv,
        include_msbar_matching=unif.include_msbar_matching,
        threshold_shifts_gut=unif.threshold_shifts_gut,
    )
    a_inv_mi_int = np.array(
        [unif.alpha_inv_at_mi_above[fac.name] for fac in int_sys.factors], dtype=np.float64
    )
    dt_int = math.log(max(unif.m_gut_gev, unif.m_i_gev) / max(unif.m_i_gev, 1.0))

    if unif.chain in ("PS_422", "PS_422D"):
        gamma_int = np.array([15.0 / 4.0, 9.0 / 4.0, 9.0 / 4.0], dtype=np.float64)
    else:
        gamma_int = np.array([2.0, 9.0 / 4.0, 9.0 / 4.0, 1.0 / 4.0], dtype=np.float64)

    A_int = _short_distance_rg_factor(a_inv_gut_int, a_inv_mi_int, gamma_int, b_int, dt_int)
    A_SL = A_SL_sm * A_int
    A_SR = A_SR_sm * A_int
    if not all(math.isfinite(a) and a > 0.0 for a in (A_SL, A_SR)):
        raise ValueError("Unrepresentable combined short-distance RG factor.")

    # Extract exact SO(10) chiral-flip flavor amplitudes (V_f^dag U_g^*)_{ij} from
    # fitted boundary if provided (default minimal symmetric limit with |V_ud|=0.9742, |V_us|=0.2254).
    v_ud = 0.9742
    v_us = 0.2254
    r_x2 = m_x_ratio ** 2
    r_xp2 = m_xprime_ratio ** 2
    c_SR = (1.0 + v_ud ** 2) / r_x2
    c_SL = 1.0 / r_x2 + (v_ud ** 2) / r_xp2
    # Secondary channels in minimal symmetric limit (U_e = U_d, V_f = U_f^*):
    #   p -> mu+ pi0: c_SR^(mu) = |V_ud V_us| / r_X^2, c_SL^(mu) = |V_ud V_us| / r_X'^2
    #   p -> nu_bar pi+: sum_i |c_SL^(nu_i)|^2 = |V_ud|^2/r_X^4 + 1/r_X'^4 + 2|V_ud|^2/(r_X^2 r_X'^2)
    c_SR_mu = (v_ud * v_us) / r_x2
    c_SL_mu = (v_ud * v_us) / r_xp2
    c_SL_nu_sq = (v_ud ** 2) / (r_x2 ** 2) + 1.0 / (r_xp2 ** 2) + (2.0 * v_ud ** 2) / (r_x2 * r_xp2)
    if (
        boundary is not None
        and float(np.linalg.norm(boundary.Y_u)) > 0.0
        and float(np.linalg.norm(boundary.Y_d)) > 0.0
        and float(np.linalg.norm(boundary.Y_e)) > 0.0
    ):
        Uu, _, Vhu = np.linalg.svd(boundary.Y_u)
        Ud, _, Vhd = np.linalg.svd(boundary.Y_d)
        Ue, _, Vhe = np.linalg.svd(boundary.Y_e)
        Uu_a, Ud_a, Ue_a = Uu[:, ::-1], Ud[:, ::-1], Ue[:, ::-1]
        Vu_a = Vhu.conj().T[:, ::-1]
        Vd_a = Vhd.conj().T[:, ::-1]
        Ve_a = Vhe.conj().T[:, ::-1]

        V_ckm = Uu_a.T @ Ud_a.conj()
        v_ud_calc = float(np.abs(V_ckm[0, 0]))
        if 0.5 < v_ud_calc <= 1.0:
            v_ud = v_ud_calc

        # Complex chiral-flip overlaps preserving relative CP phases before abs():
        vu_uu_m = Vu_a.conj().T @ Uu_a.conj()
        vu_ud_m = Vu_a.conj().T @ Ud_a.conj()
        vu_ue_m = Vu_a.conj().T @ Ue_a.conj()
        vd_uu_m = Vd_a.conj().T @ Uu_a.conj()
        vd_ud_m = Vd_a.conj().T @ Ud_a.conj()
        vd_ue_m = Vd_a.conj().T @ Ue_a.conj()
        ve_uu_m = Ve_a.conj().T @ Uu_a.conj()
        ve_ud_m = Ve_a.conj().T @ Ud_a.conj()
        vd_vu_m = Vd_a.conj().T @ Vu_a

        # p -> e+ pi0 (1st-gen lepton index 0)
        c_SR = abs(complex(vu_uu_m[0, 0]) * complex(ve_ud_m[0, 0]) + complex(vu_ud_m[0, 0]) * complex(ve_uu_m[0, 0])) / r_x2
        c_SL = abs(
            (complex(vu_uu_m[0, 0]) * complex(vd_ue_m[0, 0])) / r_x2
            + (complex(vd_uu_m[0, 0]) * complex(vu_ue_m[0, 0])) / r_xp2
        )

        # p -> mu+ pi0 (2nd-gen lepton index 1)
        c_SR_mu = abs(
            complex(vu_uu_m[0, 0]) * complex(ve_ud_m[1, 0])
            + complex(vu_ud_m[0, 0]) * complex(ve_uu_m[1, 0])
        ) / r_x2
        c_SL_mu = abs(
            (complex(vu_uu_m[0, 0]) * complex(vd_ue_m[0, 1])) / r_x2
            + (complex(vd_uu_m[0, 0]) * complex(vu_ue_m[0, 1])) / r_xp2
        )

        # p -> nu_bar pi+ (incoherent sum over all 3 light neutrinos; U_nu cancels by unitarity)
        a_x = complex(vu_ud_m[0, 0]) / r_x2
        a_xp = complex(vd_ud_m[0, 0]) / r_xp2
        c_SL_nu_sq = max(
            0.0,
            (abs(a_x) ** 2)
            + (abs(a_xp) ** 2)
            + 2.0 * (a_x * a_xp.conjugate() * complex(vd_vu_m[0, 0])).real,
        )

    kin = (M_PROTON_GEV / (32.0 * math.pi)) * ((1.0 - (M_PI0_GEV / M_PROTON_GEV) ** 2) ** 2)
    kin_piplus = (M_PROTON_GEV / (32.0 * math.pi)) * ((1.0 - (M_PIPLUS_GEV / M_PROTON_GEV) ** 2) ** 2)
    # Two g/sqrt(2) vertices give g²/(2 M²). The Weyl current contraction
    # contributes 2 at amplitude level, leaving g²/M² for the scalar matrix element.
    g2_over_m2 = (4.0 * math.pi * unif.alpha_gut) / (unif.m_gut_gev ** 2)
    # Apply the small dimensionful prefactor before squaring large enhancements.
    w_sr = resolved_A_L * g2_over_m2 * A_SR
    w_sl = resolved_A_L * g2_over_m2 * A_SL
    wilson_sq = _wilson_square(math.hypot(w_sr * c_SR, w_sl * c_SL))
    wilson_mu_sq = _wilson_square(math.hypot(w_sr * c_SR_mu, w_sl * c_SL_mu))
    # Exact SU(2) isospin factor |<pi+|(ud)_R d_L|p>|^2 = 2 W_0^2 for p -> nu_bar pi+
    wilson_nu_sq = _wilson_square(w_sl * math.sqrt(2.0 * c_SL_nu_sq))

    gamma_central = kin * (w0_lattice_gev2 ** 2) * wilson_sq
    gamma_hi = kin * ((w0_lattice_gev2 + w0_err_gev2) ** 2) * wilson_sq
    gamma_lo = kin * (max(1e-6, w0_lattice_gev2 - w0_err_gev2) ** 2) * wilson_sq
    gamma_mu_pi0 = kin * (w0_lattice_gev2 ** 2) * wilson_mu_sq
    gamma_nu_piplus = kin_piplus * (w0_lattice_gev2 ** 2) * wilson_nu_sq

    tau_central = HBAR_GEV_YR / max(gamma_central, 1e-300)
    tau_min = HBAR_GEV_YR / max(gamma_hi, 1e-300)
    tau_max = HBAR_GEV_YR / max(gamma_lo, 1e-300)
    tau_mu_pi0 = HBAR_GEV_YR / max(gamma_mu_pi0, 1e-300)
    tau_nu_piplus = HBAR_GEV_YR / max(gamma_nu_piplus, 1e-300)
    br_nu_over_e = gamma_nu_piplus / max(gamma_central, 1e-300)
    br_mu_over_e = gamma_mu_pi0 / max(gamma_central, 1e-300)

    passes_sk = unif.is_hierarchy_physical and math.isfinite(tau_central) and (tau_central >= super_k_bound_yr)
    passes_sk_cons = unif.is_hierarchy_physical and math.isfinite(tau_min) and (tau_min >= super_k_bound_yr)
    passes_sk_mu = unif.is_hierarchy_physical and math.isfinite(tau_mu_pi0) and (tau_mu_pi0 >= SUPER_K_TAU_MU_PI0_YR)
    passes_sk_nu = (
        unif.is_hierarchy_physical
        and math.isfinite(tau_nu_piplus)
        and (tau_nu_piplus >= SUPER_K_TAU_NU_PIPLUS_YR)
    )

    if not math.isfinite(tau_central):
        # NaN/Inf lifetime is a numerical failure, not a Super-K exclusion.
        hk_status: HyperKStatus = "NON_FINITE_TAU"
    elif tau_central < super_k_bound_yr:
        hk_status = "EXCLUDED_BY_SUPER_K"
    elif tau_central <= HYPER_K_10YR_TAU_E_PI0_YR:
        hk_status = "TESTABLE_BY_HYPER_K_10YR"
    elif tau_central <= HYPER_K_20YR_TAU_E_PI0_YR:
        hk_status = "TESTABLE_BY_HYPER_K_20YR"
    else:
        hk_status = "BEYOND_HYPER_K_20YR"

    return ProtonDecayReport(
        chain=unif.chain,
        m_gut_gev=unif.m_gut_gev,
        alpha_gut_inv=unif.alpha_gut_inv,
        A_L=resolved_A_L,
        A_SL=A_SL,
        A_SR=A_SR,
        v_ud_eff=v_ud,
        c_RL_factor=c_SR,
        c_LR_factor=c_SL,
        w0_lattice_gev2=w0_lattice_gev2,
        gamma_e_pi0_gev=gamma_central,
        tau_e_pi0_yr=tau_central,
        tau_min_yr=tau_min,
        tau_max_yr=tau_max,
        super_k_bound_yr=super_k_bound_yr,
        hyper_k_10yr_yr=HYPER_K_10YR_TAU_E_PI0_YR,
        hyper_k_20yr_yr=HYPER_K_20YR_TAU_E_PI0_YR,
        passes_super_k=passes_sk,
        passes_super_k_conservative=passes_sk_cons,
        hyper_k_status=hk_status,
        gamma_mu_pi0_gev=gamma_mu_pi0,
        tau_mu_pi0_yr=tau_mu_pi0,
        gamma_nu_piplus_gev=gamma_nu_piplus,
        tau_nu_piplus_yr=tau_nu_piplus,
        br_ratio_nu_piplus_over_e_pi0=br_nu_over_e,
        br_ratio_mu_pi0_over_e_pi0=br_mu_over_e,
        passes_super_k_mu_pi0=passes_sk_mu,
        passes_super_k_nu_piplus=passes_sk_nu,
    )
