from __future__ import annotations

import dataclasses
import hashlib
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal, Optional, Sequence

import numpy as np
import sympy as sp

from intertwiner.blackboard_ast import (
    ExactRational,
    ExprAST,
    Rat,
    ast_to_gap,
    ast_to_sympy,
    canonicalize_ast,
    hash_expr_ast,
    sympy_to_ast,
)
from intertwiner.clifford_bridge_proposer import (
    BridgeMorphism,
    CommutingCheck,
    hash_bridge_morphism,
)
from intertwiner.rg_beta_generator import JetSpaceSample, RGFlowSample
from intertwiner.rg_gauge_yukawa import (
    INV_16PI2,
    CoupledRGResult,
    CoupledRGState,
    compute_coupled_betas,
    run_coupled_gut_to_ir_rg,
)
from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport
from intertwiner.spin10_yukawa_observables import NUFIT60_PRESETS, GUTTargetBenchmarks, NeutrinoOrdering

ObservableSubset = Literal["loop_traces", "full_flavor_invariants"]

# =============================================================================
# 1. Exact 1-Loop & 2-Loop Coupled Gauge-Yukawa-Quartic ExprAST System
# =============================================================================

@dataclass(frozen=True)
class CoupledBetaASTBundle:
    include_neutrino_yukawa: bool
    symbol_names: tuple[str, ...]
    beta_asts_1loop: dict[str, ExprAST]
    beta_hashes_1loop: dict[str, str]
    beta_asts_2loop: dict[str, ExprAST]
    beta_hashes_2loop: dict[str, str]

def build_coupled_sm_beta_asts(
    *, include_neutrino_yukawa: bool = True
) -> CoupledBetaASTBundle:
    """
    Generate exact 1-loop and 2-loop Machacek-Vaughn coupled gauge-Yukawa-quartic
    beta functions as canonicalized ExprASTs in loop-coupling variables:
      a_1 = g1^2 / (16 pi^2),  a_2 = g2^2 / (16 pi^2),  a_3 = g3^2 / (16 pi^2),
      a_lam = lam / (16 pi^2), a_t = yt^2 / (16 pi^2),  a_b = yb^2 / (16 pi^2),
      a_tau = ytau^2 / (16 pi^2), [a_nu = ynu^2 / (16 pi^2)].
    """
    R = sp.Rational
    a1, a2, a3, alam, at, ab, atau, anu = sp.symbols(
        "a_1 a_2 a_3 a_lam a_t a_b a_tau a_nu"
    )
    anu_eff = anu if include_neutrino_yukawa else sp.Integer(0)

    sym_names = (
        ("a_1", "a_2", "a_3", "a_lam", "a_t", "a_b", "a_tau", "a_nu")
        if include_neutrino_yukawa
        else ("a_1", "a_2", "a_3", "a_lam", "a_t", "a_b", "a_tau")
    )

    T = 3 * at + 3 * ab + atau + anu_eff
    tr_H2 = 3 * at**2 + 3 * ab**2 + atau**2 + anu_eff**2
    tr_H3 = 3 * at**3 + 3 * ab**3 + atau**3 + anu_eff**3
    tr_H2_mix = 3 * (at**2 * ab + at * ab**2) + (atau**2 * anu_eff + atau * anu_eff**2)

    # --- 1-Loop RHS: d(a_k)/dt ---
    rhs_1l: dict[str, sp.Expr] = {
        "a_1": 2 * a1**2 * R(41, 10),
        "a_2": 2 * a2**2 * R(-19, 6),
        "a_3": 2 * a3**2 * (-7),
        "a_lam": (
            24 * alam**2
            - 3 * alam * (R(3, 5) * a1 + 3 * a2)
            + R(3, 8) * (R(9, 25) * a1**2 + R(6, 5) * a1 * a2 + 3 * a2**2)
            + 4 * alam * T
            - 2 * tr_H2
        ),
        "a_t": 2 * at * (R(3, 2) * at - R(3, 2) * ab + T - R(17, 20) * a1 - R(9, 4) * a2 - 8 * a3),
        "a_b": 2 * ab * (R(3, 2) * ab - R(3, 2) * at + T - R(1, 4) * a1 - R(9, 4) * a2 - 8 * a3),
        "a_tau": 2 * atau * (R(3, 2) * atau - R(3, 2) * anu_eff + T - R(9, 4) * a1 - R(9, 4) * a2),
    }
    if include_neutrino_yukawa:
        rhs_1l["a_nu"] = 2 * anu * (
            R(3, 2) * anu - R(3, 2) * atau + T - R(9, 20) * a1 - R(9, 4) * a2
        )

    # --- 2-Loop Contributions ---
    chi4_H = R(9, 4) * tr_H2 - R(1, 2) * (3 * at * ab + atau * anu_eff)
    Y4_g = (
        (R(17, 20) * a1 + R(9, 4) * a2 + 8 * a3) * at
        + (R(1, 4) * a1 + R(9, 4) * a2 + 8 * a3) * ab
        + (R(3, 4) * a1 + R(3, 4) * a2) * atau
        + (R(3, 20) * a1 + R(3, 4) * a2) * anu_eff
    )
    scalar_common = 6 * alam**2 - chi4_H + R(5, 2) * Y4_g

    rhs_2l_delta: dict[str, sp.Expr] = {
        "a_1": 2 * a1**2 * (
            R(199, 50) * a1 + R(27, 10) * a2 + R(44, 5) * a3
            - R(17, 10) * at - R(1, 2) * ab - R(3, 2) * atau - R(3, 10) * anu_eff
        ),
        "a_2": 2 * a2**2 * (
            R(9, 10) * a1 + R(35, 6) * a2 + 12 * a3
            - R(3, 2) * at - R(3, 2) * ab - R(1, 2) * atau - R(1, 2) * anu_eff
        ),
        "a_3": 2 * a3**2 * (
            R(11, 10) * a1 + R(9, 2) * a2 - 26 * a3 - 2 * at - 2 * ab
        ),
        "a_lam": (
            -312 * alam**3
            + 36 * alam**2 * (R(3, 5) * a1 + 3 * a2)
            + alam * (R(1887, 200) * a1**2 + R(117, 20) * a1 * a2 - R(73, 8) * a2**2)
            - R(3411, 2000) * a1**3
            - R(1677, 400) * a1**2 * a2
            - R(289, 80) * a1 * a2**2
            + R(305, 16) * a2**3
            - 48 * alam**2 * T
            - alam * (tr_H2 + 14 * (3 * at * ab + atau * anu_eff))
            + 10 * alam * Y4_g
            + 10 * tr_H3
            - 2 * tr_H2_mix
            - (R(8, 5) * a1 + 32 * a3) * at**2
            - (R(-4, 5) * a1 + 32 * a3) * ab**2
            - R(12, 5) * a1 * atau**2
            + (R(-171, 100) * a1**2 + R(63, 10) * a1 * a2 - R(9, 4) * a2**2) * at
            + (R(9, 20) * a1**2 + R(27, 10) * a1 * a2 - R(9, 4) * a2**2) * ab
            + (R(-9, 4) * a1**2 + R(33, 10) * a1 * a2 - R(3, 4) * a2**2) * atau
            + (R(-9, 100) * a1**2 - R(3, 10) * a1 * a2 - R(3, 4) * a2**2) * anu_eff
        ),
        "a_t": 2 * at * (
            R(3, 2) * at**2 - R(5, 4) * at * ab + R(11, 4) * ab**2
            + T * (R(-9, 4) * at + R(5, 4) * ab)
            - 12 * alam * at
            + (R(223, 80) * a1 + R(135, 16) * a2 + 16 * a3) * at
            - (R(43, 80) * a1 - R(9, 16) * a2 + 16 * a3) * ab
            + scalar_common
            + R(1187, 600) * a1**2 - R(23, 4) * a2**2 - 108 * a3**2
            - R(9, 20) * a1 * a2 + R(19, 15) * a1 * a3 + 9 * a2 * a3
        ),
        "a_b": 2 * ab * (
            R(3, 2) * ab**2 - R(5, 4) * at * ab + R(11, 4) * at**2
            + T * (R(-9, 4) * ab + R(5, 4) * at)
            - 12 * alam * ab
            + (R(187, 80) * a1 + R(135, 16) * a2 + 16 * a3) * ab
            - (R(79, 80) * a1 - R(9, 16) * a2 + 16 * a3) * at
            + scalar_common
            - R(127, 600) * a1**2 - R(23, 4) * a2**2 - 108 * a3**2
            - R(27, 20) * a1 * a2 + R(31, 15) * a1 * a3 + 9 * a2 * a3
        ),
        "a_tau": 2 * atau * (
            R(3, 2) * atau**2 - R(5, 4) * atau * anu_eff + R(11, 4) * anu_eff**2
            + T * (R(-9, 4) * atau + R(5, 4) * anu_eff)
            - 12 * alam * atau
            + (R(387, 80) * a1 + R(135, 16) * a2) * atau
            - (R(27, 16) * a1 - R(9, 16) * a2) * anu_eff
            + scalar_common
            + R(1371, 200) * a1**2 - R(23, 4) * a2**2 + R(27, 20) * a1 * a2
        ),
    }
    if include_neutrino_yukawa:
        rhs_2l_delta["a_nu"] = 2 * anu * (
            R(3, 2) * anu**2 - R(5, 4) * atau * anu + R(11, 4) * atau**2
            + T * (R(-9, 4) * anu + R(5, 4) * atau)
            - 12 * alam * anu
            + (R(279, 80) * a1 + R(135, 16) * a2) * anu
            - (R(243, 80) * a1 - R(9, 16) * a2) * atau
            + scalar_common
            + R(21, 40) * a1**2 - R(23, 4) * a2**2 - R(27, 20) * a1 * a2
        )

    asts_1l: dict[str, ExprAST] = {}
    hashes_1l: dict[str, str] = {}
    asts_2l: dict[str, ExprAST] = {}
    hashes_2l: dict[str, str] = {}

    for name in sym_names:
        c1, h1 = hash_expr_ast(sympy_to_ast(sp.expand(rhs_1l[name])), make_monic=False)
        c2, h2 = hash_expr_ast(
            sympy_to_ast(sp.expand(rhs_1l[name] + rhs_2l_delta[name])), make_monic=False
        )
        asts_1l[name], hashes_1l[name] = c1, h1
        asts_2l[name], hashes_2l[name] = c2, h2

    return CoupledBetaASTBundle(
        include_neutrino_yukawa=include_neutrino_yukawa,
        symbol_names=sym_names,
        beta_asts_1loop=asts_1l,
        beta_hashes_1loop=hashes_1l,
        beta_asts_2loop=asts_2l,
        beta_hashes_2loop=hashes_2l,
    )

# =============================================================================
# 2. Exact Chain-Rule Basis-Invariant Projection -> RGFlowSample & JetSpaceSample
# =============================================================================

def compute_state_invariants_and_derivatives(
    state: CoupledRGState,
    *,
    loop_order: Literal[1, 2] = 2,
    subset: ObservableSubset = "loop_traces",
    v_ew_gev: float = 174.104,
) -> tuple[dict[str, float], dict[str, float]]:
    """
    Evaluate basis-invariant physical RG observables x(t) and their EXACT
    analytical time derivatives dx/dt via the matrix chain rule on
    compute_coupled_betas (zero finite-difference truncation error).

    Subsets:
      - 'loop_traces':
          a_1, a_2, a_3, a_lam, a_t (= Tr(Hu)/16pi^2), a_b (= Tr(Hd)/16pi^2),
          a_tau (= Tr(He)/16pi^2), a_nu (= Tr(Hnu)/16pi^2)
          (matches CoupledBetaASTBundle symbol names identically for SINDy!)
      - 'full_flavor_invariants':
          adds tr_HuHd, jarlskog_det_im (= Im(Tr([Hu,Hd]^3)/3)),
          and sum_mnu_sq_ev2 (= (1e9 * v_EW^2)^2 * Tr(W_eff^dag W_eff)).
    """
    dg1, dg2, dg3, dlam, dYu, dYd, dYe, dYnu, dMR, dWnu = compute_coupled_betas(
        state, loop_order=loop_order
    )

    # Exact gauge & quartic loop-coupling derivatives
    vals: dict[str, float] = {
        "a_1": (state.g1 ** 2) * INV_16PI2,
        "a_2": (state.g2 ** 2) * INV_16PI2,
        "a_3": (state.g3 ** 2) * INV_16PI2,
        "a_lam": state.lam * INV_16PI2,
    }
    derivs: dict[str, float] = {
        "a_1": 2.0 * state.g1 * dg1 * INV_16PI2,
        "a_2": 2.0 * state.g2 * dg2 * INV_16PI2,
        "a_3": 2.0 * state.g3 * dg3 * INV_16PI2,
        "a_lam": dlam * INV_16PI2,
    }

    # Exact flavor Hermitian matrices H_f = Y_f Y_f^dag and dH_f/dt
    Hu = state.Y_u @ state.Y_u.conj().T
    Hd = state.Y_d @ state.Y_d.conj().T
    He = state.Y_e @ state.Y_e.conj().T
    dHu = dYu @ state.Y_u.conj().T + state.Y_u @ dYu.conj().T
    dHd = dYd @ state.Y_d.conj().T + state.Y_d @ dYd.conj().T
    dHe = dYe @ state.Y_e.conj().T + state.Y_e @ dYe.conj().T

    if state.n_active_rhn > 0:
        Hnu = state.Y_nu @ state.Y_nu.conj().T
        dHnu = dYnu @ state.Y_nu.conj().T + state.Y_nu @ dYnu.conj().T
    else:
        Hnu = np.zeros((3, 3), dtype=np.complex128)
        dHnu = np.zeros((3, 3), dtype=np.complex128)

    vals["a_t"] = float(np.real(np.trace(Hu))) * INV_16PI2
    derivs["a_t"] = float(np.real(np.trace(dHu))) * INV_16PI2
    vals["a_b"] = float(np.real(np.trace(Hd))) * INV_16PI2
    derivs["a_b"] = float(np.real(np.trace(dHd))) * INV_16PI2
    vals["a_tau"] = float(np.real(np.trace(He))) * INV_16PI2
    derivs["a_tau"] = float(np.real(np.trace(dHe))) * INV_16PI2
    vals["a_nu"] = float(np.real(np.trace(Hnu))) * INV_16PI2
    derivs["a_nu"] = float(np.real(np.trace(dHnu))) * INV_16PI2

    if subset == "full_flavor_invariants":
        # 1. Quark flavor misalignment trace Tr(Hu Hd) / (16 pi^2)^2
        inv2 = INV_16PI2 * INV_16PI2
        vals["tr_HuHd"] = float(np.real(np.trace(Hu @ Hd))) * inv2
        derivs["tr_HuHd"] = float(np.real(np.trace(dHu @ Hd + Hu @ dHd))) * inv2

        # 2. Exact basis-invariant Jarlskog determinant Im(det([Hu, Hd])) = Im(Tr(C^3)/3)
        #    d/dt det(C) = Tr(C^2 dC) (smooth, no SVD degeneracy)
        C = Hu @ Hd - Hd @ Hu
        dC = (dHu @ Hd + Hu @ dHd) - (dHd @ Hu + Hd @ dHu)
        C2 = C @ C
        vals["jarlskog_det_im"] = float(np.imag(np.trace(C2 @ C) / 3.0))
        derivs["jarlskog_det_im"] = float(np.imag(np.trace(C2 @ dC)))

        # 3. Exact effective neutrino mass-squared sum (1e9 * v_EW^2)^2 * Tr(W_eff^dag W_eff)
        if state.n_active_rhn > 0:
            X = np.linalg.solve(state.M_R, state.Y_nu.T)
            W_eff = state.W_nu + state.Y_nu @ X
            dX = np.linalg.solve(state.M_R, dYnu.T - dMR @ X)
            dW_eff = dWnu + dYnu @ X + state.Y_nu @ dX
        else:
            W_eff = state.W_nu
            dW_eff = dWnu

        ev_scale_sq = (1e9 * (v_ew_gev ** 2)) ** 2
        vals["sum_mnu_sq_ev2"] = float(np.real(np.trace(W_eff.conj().T @ W_eff))) * ev_scale_sq
        derivs["sum_mnu_sq_ev2"] = (
            2.0 * float(np.real(np.trace(W_eff.conj().T @ dW_eff))) * ev_scale_sq
        )

    return vals, derivs

def coupled_rg_to_jet_trajectories(
    rg_res: CoupledRGResult,
    *,
    subset: ObservableSubset = "loop_traces",
    v_ew_gev: float = 174.104,
    include_a_nu: bool = True,
) -> tuple[list[RGFlowSample], list[JetSpaceSample]]:
    """
    Convert a CoupledRGResult into RGFlowSample (for DiscreteComplexSpec) and
    exact analytical JetSpaceSample trajectories (for jet_sindy_poincare.py).
    """
    rg_samples: list[RGFlowSample] = []
    jet_samples: list[JetSpaceSample] = []

    for st in rg_res.states:
        vals, derivs = compute_state_invariants_and_derivatives(
            st, loop_order=rg_res.loop_order, subset=subset, v_ew_gev=v_ew_gev
        )
        if not include_a_nu:
            vals.pop("a_nu", None)
            derivs.pop("a_nu", None)

        rg_samples.append(
            RGFlowSample(
                scale_log_mu=st.scale_log_mu,
                couplings=vals,
                beta_estimates=derivs,
            )
        )
        jet_samples.append(
            JetSpaceSample(
                scale_log_mu=st.scale_log_mu,
                jet_order=1,
                jets={k: [vals[k], derivs[k]] for k in vals},
            )
        )
    return rg_samples, jet_samples

# =============================================================================
# 3. Low-Energy MS-bar(M_Z) Benchmarks, UV-IR Round-Trip Gate & Target Shooting
# =============================================================================

@dataclass(frozen=True)
class LowEnergyMZBenchmarks:
    """
    SM MS-bar running masses at mu = M_Z (PDG 2024/2026) and NuFIT 6.0
    (IC24 + SK-atm) oscillation targets for Normal or Inverted Ordering.
    """
    mu_mz_gev: float = 91.1876
    v_ew_gev: float = 174.104
    ordering: NeutrinoOrdering = "NO"

    g1_mz: float = 0.461425
    g2_mz: float = 0.65184
    g3_mz: float = 1.2143

    m_u_mz_gev: tuple[float, float, float] = (1.27e-3, 0.619, 171.7)
    m_d_mz_gev: tuple[float, float, float] = (2.90e-3, 0.055, 2.89)
    m_e_mz_gev: tuple[float, float, float] = (4.8657e-4, 0.102718, 1.74624)

    rel_err_u: tuple[float, float, float] = (0.20, 0.03, 0.015)
    rel_err_d: tuple[float, float, float] = (0.10, 0.07, 0.02)
    rel_err_e: tuple[float, float, float] = (0.01, 0.01, 0.01)

    ckm_s12: float = 0.22500
    ckm_s23: float = 0.04182
    ckm_s13: float = 0.00369
    ckm_J: float = 3.08e-5
    err_ckm_s12: float = 0.0010
    err_ckm_s23: float = 0.0010
    err_ckm_s13: float = 0.00018
    err_ckm_J: float = 0.15e-5

    # NuFIT 6.0 defaults (NO; call .nufit60("IO") for Inverted Ordering)
    dm21_sq_ev2: float = 7.49e-5
    dm3l_sq_ev2: float = +2.513e-3
    err_dm21_sq: float = 0.19e-5
    err_dm3l_sq: float = 0.020e-3
    pmns_sin2_12: float = 0.308
    pmns_sin2_23: float = 0.470
    pmns_sin2_13: float = 0.02215
    err_pmns_sin2_12: float = 0.0115
    err_pmns_sin2_23: float = 0.0150
    err_pmns_sin2_13: float = 0.00057

    @classmethod
    def nufit60(
        cls, ordering: NeutrinoOrdering = "NO", **overrides: float
    ) -> "LowEnergyMZBenchmarks":
        preset = {k: v for k, v in NUFIT60_PRESETS[ordering].items() if k != "pmns_delta_cp_rad"}
        return cls(ordering=ordering, **preset, **overrides)

    def with_ordering(self, ordering: NeutrinoOrdering) -> "LowEnergyMZBenchmarks":
        if ordering == self.ordering:
            return self
        preset = {k: v for k, v in NUFIT60_PRESETS[ordering].items() if k != "pmns_delta_cp_rad"}
        return dataclasses.replace(self, ordering=ordering, **preset)

@dataclass(frozen=True)
class UVToIRRoundTripReport:
    rg_result: CoupledRGResult
    chi2_mz_total: float
    chi2_mz_breakdown: dict[str, float]
    min_higgs_lambda: float
    min_higgs_lambda_mu_gev: float
    max_threshold_continuity_err: float
    rg_samples: tuple[RGFlowSample, ...]
    jet_samples: tuple[JetSpaceSample, ...]
    bridge: BridgeMorphism
    bridge_hash: str
    accepted: bool

def extract_ordered_observables(
    state: CoupledRGState,
    *,
    ordering: NeutrinoOrdering = "NO",
    v_ew_gev: float = 174.104,
    M_L_gev: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """
    Extract physical masses, CKM, PMNS, Jarlskog & m_bb at state.mu_gev with
    exact PDG neutrino ordering: (s0, s1, s2) for NO and (s1, s2, s0) for IO.
    """
    def _svd_asc(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        U, s, _ = np.linalg.svd(M)
        return U[:, ::-1], s[::-1]

    def _mix_invs(U_mix: np.ndarray) -> dict[str, float]:
        aU = np.abs(U_mix)
        s13 = float(np.clip(aU[0, 2], 0.0, 1.0 - 1e-12))
        c13_sq = max(1.0 - s13 * s13, 1e-12)
        c13 = math.sqrt(c13_sq)
        s12 = float(np.clip(aU[0, 1] / c13, 0.0, 1.0))
        s23 = float(np.clip(aU[1, 2] / c13, 0.0, 1.0))
        Q = U_mix[0, 1] * U_mix[1, 2] * np.conj(U_mix[0, 2]) * np.conj(U_mix[1, 1])
        J = float(np.imag(Q))
        cos_s = float(np.real(Q)) + ((aU[0, 1] ** 2) * (aU[1, 2] ** 2) * (aU[0, 2] ** 2)) / c13_sq
        return {
            "s12": s12, "s23": s23, "s13": s13,
            "J": J, "delta_deg": math.degrees(math.atan2(J, cos_s)),
        }

    M_u, M_d, M_e = v_ew_gev * state.Y_u, v_ew_gev * state.Y_d, v_ew_gev * state.Y_e
    W_eff = state.effective_weinberg_gev_inv()
    M_nu_gev = -(v_ew_gev ** 2) * W_eff
    if M_L_gev is not None:
        M_nu_gev = M_L_gev + M_nu_gev
    M_nu_ev = 1e9 * 0.5 * (M_nu_gev + M_nu_gev.T)

    Uu, mu = _svd_asc(M_u)
    Ud, md = _svd_asc(M_d)
    Ue, me = _svd_asc(M_e)
    Unu_asc, mnu_asc = _svd_asc(M_nu_ev)

    if ordering == "NO":
        Unu, mnu = Unu_asc, mnu_asc
    else:
        perm = [1, 2, 0]
        Unu, mnu = Unu_asc[:, perm], mnu_asc[perm]

    ckm = _mix_invs(Uu.T @ Ud.conj())
    pmns = _mix_invs(Ue.T @ Unu.conj())
    M_nu_flav = Ue.conj().T @ M_nu_ev @ Ue.conj()

    dm21_sq = float(mnu[1] ** 2 - mnu[0] ** 2)
    dm31_sq = float(mnu[2] ** 2 - mnu[0] ** 2)
    dm32_sq = float(mnu[2] ** 2 - mnu[1] ** 2)
    dm3l_sq = dm31_sq if ordering == "NO" else dm32_sq

    return {
        "ordering": ordering,
        "mu_gev": state.mu_gev,
        "g1": state.g1,
        "g2": state.g2,
        "g3": state.g3,
        "lam": state.lam,
        "m_u_gev": mu.tolist(),
        "m_d_gev": md.tolist(),
        "m_e_gev": me.tolist(),
        "m_nu_ev": mnu.tolist(),       # (m_1, m_2, m_3) in PDG order
        "dm21_sq_ev2": dm21_sq,
        "dm31_sq_ev2": dm31_sq,
        "dm32_sq_ev2": dm32_sq,
        "dm3l_sq_ev2": dm3l_sq,
        "ckm_s12": ckm["s12"],
        "ckm_s23": ckm["s23"],
        "ckm_s13": ckm["s13"],
        "ckm_J": ckm["J"],
        "ckm_delta_deg": ckm["delta_deg"],
        "pmns_sin2_12": pmns["s12"] ** 2,
        "pmns_sin2_23": pmns["s23"] ** 2,
        "pmns_sin2_13": pmns["s13"] ** 2,
        "pmns_J": pmns["J"],
        "pmns_delta_deg": pmns["delta_deg"],
        "m_betabeta_ev": float(np.abs(M_nu_flav[0, 0])),
    }

def score_mz_observables(
    obs_mz: dict[str, Any],
    mz_target: LowEnergyMZBenchmarks,
) -> tuple[float, dict[str, float]]:
    """Compute exact log-mass + linear-mixing chi2 at M_Z for NO or IO."""
    if obs_mz.get("ordering", "NO") != mz_target.ordering:
        raise ValueError(
            f"Ordering mismatch: obs_mz={obs_mz.get('ordering')!r} vs mz_target={mz_target.ordering!r}."
        )

    def _log_pull(pred: Sequence[float], tgt: Sequence[float], rel: Sequence[float]) -> float:
        return sum(
            ((math.log(max(float(p), 1e-30)) - math.log(t)) / s) ** 2
            for p, t, s in zip(pred, tgt, rel)
        )

    c_u = _log_pull(obs_mz["m_u_gev"], mz_target.m_u_mz_gev, mz_target.rel_err_u)
    c_d = _log_pull(obs_mz["m_d_gev"], mz_target.m_d_mz_gev, mz_target.rel_err_d)
    c_e = _log_pull(obs_mz["m_e_gev"], mz_target.m_e_mz_gev, mz_target.rel_err_e)

    c_ckm = (
        ((obs_mz["ckm_s12"] - mz_target.ckm_s12) / mz_target.err_ckm_s12) ** 2
        + ((obs_mz["ckm_s23"] - mz_target.ckm_s23) / mz_target.err_ckm_s23) ** 2
        + ((obs_mz["ckm_s13"] - mz_target.ckm_s13) / mz_target.err_ckm_s13) ** 2
        + ((obs_mz["ckm_J"] - mz_target.ckm_J) / mz_target.err_ckm_J) ** 2
    )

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

    total = c_u + c_d + c_e + c_ckm + c_dm + c_pmns
    return total, {
        "chi2_u": c_u, "chi2_d": c_d, "chi2_e": c_e,
        "chi2_ckm": c_ckm, "chi2_dm": c_dm, "chi2_pmns": c_pmns,
    }

def _rat_ast_bounded(val: float, max_den: int = 1000) -> ExprAST:
    if not math.isfinite(val):
        raise ValueError(f"Non-finite scalar cannot enter blackboard ExprAST: {val}")
    if abs(val) < 1e-12:
        return Rat(0)
    return ExprAST(op="rat", value=ExactRational.from_fraction(Fraction(val).limit_denominator(max_den)))

def verify_gut_boundary_at_mz(
    boundary: GUTYukawaBoundaryExport,
    *,
    ordering: NeutrinoOrdering = "NO",
    mz_target: Optional[LowEnergyMZBenchmarks] = None,
    mu_gut_gev: float = 2.0e16,
    g_gut: tuple[float, float, float] = (0.525, 0.525, 0.525),
    lam_gut: float = 0.02,
    loop_order: Literal[1, 2] = 2,
    points_per_segment: int = 50,
    jet_subset: ObservableSubset = "loop_traces",
    max_mz_chi2_accept: float = 35.0,
    min_higgs_lambda_bound: float = -0.05,
) -> UVToIRRoundTripReport:
    """Ordering-aware UV->M_Z round-trip verifier emitting RG_FLOW_LIFT BridgeMorphism."""
    tgt = (
        mz_target.with_ordering(ordering)
        if mz_target is not None
        else LowEnergyMZBenchmarks.nufit60(ordering)
    )
    rg_res = run_coupled_gut_to_ir_rg(
        boundary,
        mu_gut_gev=mu_gut_gev,
        mu_ir_gev=tgt.mu_mz_gev,
        g_gut=g_gut,
        lam_gut=lam_gut,
        loop_order=loop_order,
        points_per_segment=points_per_segment,
        decouple_rhns=True,
    )

    obs_ir = extract_ordered_observables(
        rg_res.final_state,
        ordering=ordering,
        v_ew_gev=boundary.v_ew_gev,
        M_L_gev=boundary.M_L_gev,
    )
    # Attach ordering-consistent IR observables onto the returned CoupledRGResult
    rg_res = dataclasses.replace(rg_res, final_observables=obs_ir)

    chi2_mz, brk = score_mz_observables(obs_ir, tgt)
    min_lam_st = min(rg_res.states, key=lambda s: s.lam)
    max_cont = max((ev.matching_continuity_err for ev in rg_res.thresholds), default=0.0)
    rg_samples, jet_samples = coupled_rg_to_jet_trajectories(
        rg_res, subset=jet_subset, v_ew_gev=boundary.v_ew_gev
    )

    ord_sign_ok = (obs_ir["dm3l_sq_ev2"] > 0.0) if ordering == "NO" else (obs_ir["dm3l_sq_ev2"] < 0.0)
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
            discrepancy_norm=0.0 if max_cont < 1e-11 else max_cont,
            exact_symbolic_match=(max_cont < 1e-11),
        ),
        CommutingCheck(
            source_op="coupled_rg_neutrino_ordering_sign",
            target_op="dm31_sq > 0 (NO)" if ordering == "NO" else "dm32_sq < 0 (IO)",
            discrepancy_norm=0.0 if ord_sign_ok else abs(float(obs_ir["dm3l_sq_ev2"])),
            exact_symbolic_match=ord_sign_ok,
        ),
        CommutingCheck(
            source_op="coupled_rg_higgs_stability_bound",
            target_op=f"min_mu lambda(mu) >= {min_higgs_lambda_bound:.3f}",
            discrepancy_norm=0.0
            if min_lam_st.lam >= min_higgs_lambda_bound
            else (min_higgs_lambda_bound - min_lam_st.lam),
            exact_symbolic_match=(min_lam_st.lam >= min_higgs_lambda_bound),
        ),
        CommutingCheck(
            source_op="coupled_rg_mz_chi2_gate",
            target_op=f"chi2_MZ <= {max_mz_chi2_accept:.2f}",
            discrepancy_norm=0.0 if chi2_mz <= max_mz_chi2_accept else (chi2_mz - max_mz_chi2_accept),
            exact_symbolic_match=(math.isfinite(chi2_mz) and chi2_mz <= max_mz_chi2_accept),
        ),
    ]

    sym_dict: dict[str, ExprAST] = {
        "RG_Loop_Order": Rat(loop_order),
        "RG_Neutrino_Ordering": Rat(1 if ordering == "NO" else -1),
        "RG_RHN_Thresholds_Decoupled": Rat(len(rg_res.thresholds)),
        "RG_MZ_Chi2_Total": _rat_ast_bounded(chi2_mz, max_den=1000),
        "RG_Min_Higgs_Lambda": _rat_ast_bounded(min_lam_st.lam, max_den=10000),
        "RG_IR_m_t_GeV": _rat_ast_bounded(obs_ir["m_u_gev"][2], max_den=1000),
        "RG_IR_m_b_GeV": _rat_ast_bounded(obs_ir["m_d_gev"][2], max_den=1000),
        "RG_IR_m_tau_GeV": _rat_ast_bounded(obs_ir["m_e_gev"][2], max_den=1000),
        "RG_IR_dm3l_sq_x1e3": _rat_ast_bounded(1e3 * obs_ir["dm3l_sq_ev2"], max_den=10000),
        "RG_IR_CKM_J_x1e5": _rat_ast_bounded(1e5 * obs_ir["ckm_J"], max_den=1000),
        "RG_IR_PMNS_Sin2_12": _rat_ast_bounded(obs_ir["pmns_sin2_12"], max_den=10000),
        "RG_IR_PMNS_Sin2_23": _rat_ast_bounded(obs_ir["pmns_sin2_23"], max_den=10000),
        "RG_IR_PMNS_Sin2_13": _rat_ast_bounded(obs_ir["pmns_sin2_13"], max_den=10000),
        "RG_IR_M_BetaBeta_meV": _rat_ast_bounded(1e3 * obs_ir["m_betabeta_ev"], max_den=1000),
    }

    bridge = BridgeMorphism(
        source_hash=boundary.bridge_hash,
        target_hash=f"ir_mz_{ordering}_loop{loop_order}_{boundary.content_hash()[:16]}",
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
    )

def refine_gut_targets_from_ir(
    current_gut_targets: GUTTargetBenchmarks,
    boundary: GUTYukawaBoundaryExport,
    round_trip: UVToIRRoundTripReport,
    *,
    mz_target: Optional[LowEnergyMZBenchmarks] = None,
    damping: float = 0.6,
    max_step_ratio: float = 2.0,
) -> GUTTargetBenchmarks:
    """Ordering-preserving UV->IR shooting update for both NO and IO targets."""
    ordering: NeutrinoOrdering = round_trip.rg_result.final_observables.get(
        "ordering", current_gut_targets.ordering
    )
    tgt_mz = (
        mz_target.with_ordering(ordering)
        if mz_target is not None
        else LowEnergyMZBenchmarks.nufit60(ordering)
    )
    obs_ir = round_trip.rg_result.final_observables
    obs_uv = extract_ordered_observables(
        round_trip.rg_result.states[0],
        ordering=ordering,
        v_ew_gev=boundary.v_ew_gev,
        M_L_gev=boundary.M_L_gev,
    )

    def _damped_scale(uv_val: float, ir_pred: float, ir_tgt: float) -> float:
        raw_ratio = ir_tgt / max(ir_pred, 1e-30)
        clamped = min(max_step_ratio, max(1.0 / max_step_ratio, raw_ratio))
        return uv_val * (clamped ** damping)

    yu_uv = np.linalg.svd(boundary.Y_u, compute_uv=False)[::-1]
    yd_uv = np.linalg.svd(boundary.Y_d, compute_uv=False)[::-1]
    ye_uv = np.linalg.svd(boundary.Y_e, compute_uv=False)[::-1]

    new_yu = tuple(_damped_scale(float(yu_uv[i]), float(obs_ir["m_u_gev"][i]), tgt_mz.m_u_mz_gev[i]) for i in range(3))
    new_yd = tuple(_damped_scale(float(yd_uv[i]), float(obs_ir["m_d_gev"][i]), tgt_mz.m_d_mz_gev[i]) for i in range(3))
    new_ye = tuple(_damped_scale(float(ye_uv[i]), float(obs_ir["m_e_gev"][i]), tgt_mz.m_e_mz_gev[i]) for i in range(3))

    dm3l_mag_new = _damped_scale(
        abs(float(obs_uv["dm3l_sq_ev2"])),
        abs(float(obs_ir["dm3l_sq_ev2"])),
        abs(tgt_mz.dm3l_sq_ev2),
    )
    dm3l_signed_new = dm3l_mag_new if ordering == "NO" else -dm3l_mag_new

    return dataclasses.replace(
        current_gut_targets.with_ordering(ordering),
        y_u=new_yu,  # type: ignore[arg-type]
        y_d=new_yd,  # type: ignore[arg-type]
        y_e=new_ye,  # type: ignore[arg-type]
        ckm_s12=_damped_scale(obs_uv["ckm_s12"], obs_ir["ckm_s12"], tgt_mz.ckm_s12),
        ckm_s23=_damped_scale(obs_uv["ckm_s23"], obs_ir["ckm_s23"], tgt_mz.ckm_s23),
        ckm_s13=_damped_scale(obs_uv["ckm_s13"], obs_ir["ckm_s13"], tgt_mz.ckm_s13),
        ckm_J=_damped_scale(abs(obs_uv["ckm_J"]), max(abs(obs_ir["ckm_J"]), 1e-12), tgt_mz.ckm_J),
        dm21_sq_ev2=_damped_scale(obs_uv["dm21_sq_ev2"], obs_ir["dm21_sq_ev2"], tgt_mz.dm21_sq_ev2),
        dm3l_sq_ev2=dm3l_signed_new,
        pmns_sin2_12=min(0.95, _damped_scale(obs_uv["pmns_sin2_12"], obs_ir["pmns_sin2_12"], tgt_mz.pmns_sin2_12)),
        pmns_sin2_23=min(0.95, _damped_scale(obs_uv["pmns_sin2_23"], obs_ir["pmns_sin2_23"], tgt_mz.pmns_sin2_23)),
        pmns_sin2_13=min(0.50, _damped_scale(obs_uv["pmns_sin2_13"], obs_ir["pmns_sin2_13"], tgt_mz.pmns_sin2_13)),
    )

# =============================================================================
# 4. Self-Test: AST vs Numerical Exactness, Chain-Rule Jets, SINDy Recovery & Shooting
# =============================================================================

if __name__ == "__main__":
    from intertwiner.jet_sindy_poincare import analyze_jet_trajectories

    # --- Test 1: Exact Numerical Equivalence of Coupled ExprASTs vs compute_coupled_betas ---
    bundle = build_coupled_sm_beta_asts(include_neutrino_yukawa=True)
    rng = np.random.default_rng(42)

    g1, g2, g3, lam = 0.48, 0.62, 1.05, 0.08
    yt, yb, ytau, ynu = 0.85, 0.025, 0.015, 0.35
    st_test = CoupledRGState(
        scale_log_mu=math.log(1e10),
        g1=g1, g2=g2, g3=g3, lam=lam,
        Y_u=np.diag([0.0, 0.0, yt]).astype(np.complex128),
        Y_d=np.diag([0.0, 0.0, yb]).astype(np.complex128),
        Y_e=np.diag([0.0, 0.0, ytau]).astype(np.complex128),
        Y_nu=np.diag([0.0, 0.0, ynu]).astype(np.complex128),
        M_R=np.diag([1e9, 1e10, 1e11]).astype(np.complex128),
        W_nu=np.zeros((3, 3), dtype=np.complex128),
    )

    for loop_ord, ast_map in [(1, bundle.beta_asts_1loop), (2, bundle.beta_asts_2loop)]:
        vals, derivs = compute_state_invariants_and_derivatives(
            st_test, loop_order=loop_ord, subset="loop_traces"
        )
        subs = {sp.Symbol(k): vals[k] for k in bundle.symbol_names}
        for name in bundle.symbol_names:
            ast_val = float(ast_to_sympy(ast_map[name]).evalf(subs=subs))
            num_val = derivs[name]
            err = abs(ast_val - num_val) / max(1e-15, abs(num_val))
            assert err < 1e-12, (loop_ord, name, ast_val, num_val, err)

    print("[PASS] Exact 1-loop & 2-loop coupled gauge-Yukawa-quartic ExprASTs match compute_coupled_betas (<1e-12):")
    print(f"       d(a_t)/dt [1L] = {ast_to_gap(bundle.beta_asts_1loop['a_t'])}")
    print(f"       d(a_t)/dt [2L] sha256 = {bundle.beta_hashes_2loop['a_t'][:16]}...")

    # --- Test 2: Chain-Rule Jet Derivatives vs Central Finite Differences (Full Flavor Invariants) ---
    V_ckm = np.linalg.qr(np.array([
        [0.974, 0.225, 0.004 * np.exp(-1.1j)],
        [-0.225, 0.973, 0.042],
        [0.009, -0.041, 0.999],
    ], dtype=np.complex128))[0]
    boundary = GUTYukawaBoundaryExport(
        bridge_hash="uv_spin10_fit_demo",
        config_label="M1_10_126|TypeI|delta_pred",
        v_ew_gev=174.104,
        Y_u=np.diag([4.5e-6, 2.2e-3, 0.42]).astype(np.complex128),
        Y_d=V_ckm @ np.diag([1.0e-5, 2.0e-4, 9.6e-3]).astype(np.complex128),
        Y_e=np.diag([2.9e-6, 6.0e-4, 1.03e-2]).astype(np.complex128),
        Y_nu=np.array([
            [1e-4, 4e-3, 1.2e-2 * np.exp(0.6j)],
            [3e-3, 2.5e-2, 0.14],
            [8e-3, 6e-2, 0.40],
        ], dtype=np.complex128),
        M_R_gev=np.array([
            [3.0e10, 5.0e10 * np.exp(0.3j), 1.0e11],
            [5.0e10 * np.exp(0.3j), 6.0e11, 2.0e12],
            [1.0e11, 2.0e12, 4.0e13],
        ], dtype=np.complex128),
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.zeros((3, 3), dtype=np.complex128),
    )

    rt = verify_gut_boundary_at_mz(
        boundary,
        loop_order=2,
        points_per_segment=60,
        jet_subset="full_flavor_invariants",
        max_mz_chi2_accept=1e6,
    )
    # Cross-check analytical chain-rule dx/dt at an interior smooth point against central FD
    mid = 25
    j_prev, j_mid, j_next = rt.jet_samples[mid - 1], rt.jet_samples[mid], rt.jet_samples[mid + 1]
    dt_span = j_next.scale_log_mu - j_prev.scale_log_mu
    for k, (val_m, ana_d) in j_mid.jets.items():
        fd_d = (j_next.jets[k][0] - j_prev.jets[k][0]) / dt_span
        rel_e = abs(fd_d - ana_d) / max(1e-18, abs(ana_d))
        assert rel_e < 5e-3, (k, ana_d, fd_d, rel_e)
    print(
        f"[PASS] Analytical chain-rule jets (incl. Jarlskog det & sum_mnu_sq) match FD across "
        f"{len(rt.jet_samples)} samples; BridgeMorphism hash={rt.bridge_hash[:12]}..."
    )

    # --- Test 3: Direct Handoff to jet_sindy_poincare.py (Exact Coupled 1-Loop Recovery) ---
    # Generate 18 randomized 3rd-gen 1-loop trajectories (n_R = 0 below seesaw) and recover exact ASTs
    bundle_sm = build_coupled_sm_beta_asts(include_neutrino_yukawa=False)
    sindy_trajs: list[list[JetSpaceSample]] = []
    for _ in range(18):
        b_rand = GUTYukawaBoundaryExport(
            bridge_hash="sindy_probe",
            config_label="probe",
            v_ew_gev=174.104,
            Y_u=np.diag([0.0, 0.0, float(rng.uniform(0.35, 0.95))]).astype(np.complex128),
            Y_d=np.diag([0.0, 0.0, float(rng.uniform(0.15, 0.55))]).astype(np.complex128),
            Y_e=np.diag([0.0, 0.0, float(rng.uniform(0.10, 0.45))]).astype(np.complex128),
            Y_nu=np.zeros((3, 0), dtype=np.complex128),
            M_R_gev=np.zeros((0, 0), dtype=np.complex128),
            M_L_gev=np.zeros((3, 3), dtype=np.complex128),
            M_nu_light_ev=np.zeros((3, 3), dtype=np.complex128),
        )
        res_1l = run_coupled_gut_to_ir_rg(
            b_rand,
            mu_gut_gev=1e6,
            mu_ir_gev=1e2,
            g_gut=(
                float(rng.uniform(0.35, 0.65)),
                float(rng.uniform(0.45, 0.75)),
                float(rng.uniform(0.65, 1.05)),
            ),
            lam_gut=float(rng.uniform(0.05, 0.25)),
            loop_order=1,
            points_per_segment=30,
            decouple_rhns=False,
        )
        _, j_1l = coupled_rg_to_jet_trajectories(
            res_1l, subset="loop_traces", include_a_nu=False
        )
        sindy_trajs.append(j_1l)

    dyn_art = analyze_jet_trajectories(
        sindy_trajs,
        source_complex_hash="sm_coupled_1loop_7d",
        symbol_order=bundle_sm.symbol_names,
        manifold_traj_index=0,
        sindy_poly_degree=2,
        sindy_threshold=1e-4,
        invariant_poly_degree=1,
        include_inverse_invariants=True,
        sym_poly_degree=1,
        ai_poincare_steps=400,
    )
    assert dyn_art.sindy_field.vector_field_hashes == bundle_sm.beta_hashes_1loop, (
        dyn_art.sindy_field.vector_field_hashes,
        bundle_sm.beta_hashes_1loop,
    )
    print(
        f"[PASS] Jet-Space SINDy recovered ALL 7 coupled SM 1-loop beta ExprASTs with "
        f"exact SHA-256 hash match (residual={dyn_art.sindy_field.residual_l2:.2e})!"
    )

    # --- Test 4: Self-Consistent GUT Target Shooting Update ---
    gut_t0 = GUTTargetBenchmarks()
    gut_t1 = refine_gut_targets_from_ir(gut_t0, boundary, rt, damping=0.6)
    assert gut_t1.y_u[2] != gut_t0.y_u[2] and gut_t1.y_u[2] > 0.0
    print(
        f"[PASS] UV-IR shooting update produced refined GUT targets: "
        f"y_t: {gut_t0.y_u[2]:.4f} -> {gut_t1.y_u[2]:.4f}, "
        f"y_b: {gut_t0.y_d[2]:.5f} -> {gut_t1.y_d[2]:.5f}, "
        f"chi2_MZ={rt.chi2_mz_total:.1f}"
    )

