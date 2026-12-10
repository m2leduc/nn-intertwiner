from __future__ import annotations

import logging
from typing import Literal

import numpy as np
import sympy as sp

from intertwiner.blackboard_ast import (
    ExprAST,
    hash_expr_ast,
    sympy_to_ast,
)
from intertwiner.rg_beta_generator import JetSpaceSample, RGFlowSample
from intertwiner.rg_gauge_yukawa import (
    INV_16PI2,
    CoupledRGResult,
    CoupledRGState,
    _safe_mr_solve,
    compute_coupled_betas,
)

from .models import CoupledBetaASTBundle, ObservableSubset

logger = logging.getLogger(__name__)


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
          (matches CoupledBetaASTBundle symbol names identically for SINDy under
          the rank-1 / 3rd-generation-dominance closure where Tr(H_f^k) = Tr(H_f)^k).
      - 'full_flavor_invariants':
          adds tr_HuHd, jarlskog_det_im (= Im(Tr([Hu,Hd]^3)/3)),
          and sum_mnu_sq_ev2 (= (1e9 * v_EW^2)^2 * Tr(W_eff^dag W_eff),
          which includes evolved Type-II M_L via state.W_nu).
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
            X = _safe_mr_solve(state.M_R, state.Y_nu.T)
            W_eff = state.W_nu + state.Y_nu @ X
            dX = _safe_mr_solve(state.M_R, dYnu.T - dMR @ X)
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

def compute_rank1_closure_defects(state: CoupledRGState) -> dict[str, float]:
    """
    Compute the rank-1 / 3rd-generation-dominance closure defect
    ``1 - Tr(H_f^2) / Tr(H_f)^2`` for ``H_f = Y_f Y_f^dag`` across sectors
    ``(u, d, e, nu)``. Exact rank-1 or zero matrices give 0.0; non-hierarchical
    multi-generation Yukawa matrices (often Y_nu in SO(10) seesaw) yield O(1) defects.
    """
    def _defect(H: np.ndarray) -> float:
        tr1 = float(np.real(np.trace(H)))
        if tr1 <= 1e-30:
            return 0.0
        tr2 = float(np.real(np.trace(H @ H)))
        return max(0.0, 1.0 - tr2 / (tr1 * tr1))

    Hnu = (
        state.Y_nu @ state.Y_nu.conj().T
        if state.n_active_rhn > 0
        else np.zeros((3, 3), dtype=np.complex128)
    )
    return {
        "u": _defect(state.Y_u @ state.Y_u.conj().T),
        "d": _defect(state.Y_d @ state.Y_d.conj().T),
        "e": _defect(state.Y_e @ state.Y_e.conj().T),
        "nu": _defect(Hnu),
    }


def coupled_rg_to_segmented_jet_trajectories(
    rg_res: CoupledRGResult,
    *,
    subset: ObservableSubset = "loop_traces",
    v_ew_gev: float = 174.104,
    include_a_nu: bool = True,
    max_mu_gev: float | None = None,
) -> list[tuple[list[RGFlowSample], list[JetSpaceSample]]]:
    """
    Convert a CoupledRGResult into smooth constant-n_active_rhn segments of
    (RGFlowSample, JetSpaceSample). When ``max_mu_gev`` is provided (e.g. the
    intermediate matching scale M_I in two-stage unification), states above
    ``max_mu_gev`` are excluded so SM+nuSM betas are never applied to Stage-1
    PS/LR states.
    """
    segments: list[tuple[list[RGFlowSample], list[JetSpaceSample]]] = []
    cur_rg: list[RGFlowSample] = []
    cur_jet: list[JetSpaceSample] = []
    cur_n_rhn: int | None = None
    max_rank1_defects: dict[str, float] = {"u": 0.0, "d": 0.0, "e": 0.0, "nu": 0.0}

    for st in rg_res.states:
        if max_mu_gev is not None and st.mu_gev > max_mu_gev * (1.0 + 1e-12):
            continue
        if subset == "loop_traces":
            for sec, d_val in compute_rank1_closure_defects(st).items():
                if d_val > max_rank1_defects[sec]:
                    max_rank1_defects[sec] = d_val
        if cur_n_rhn is not None and st.n_active_rhn != cur_n_rhn:
            if cur_rg:
                segments.append((cur_rg, cur_jet))
            cur_rg = []
            cur_jet = []
        cur_n_rhn = st.n_active_rhn

        vals, derivs = compute_state_invariants_and_derivatives(
            st, loop_order=rg_res.loop_order, subset=subset, v_ew_gev=v_ew_gev
        )
        if not include_a_nu:
            vals.pop("a_nu", None)
            derivs.pop("a_nu", None)

        cur_rg.append(
            RGFlowSample(
                scale_log_mu=st.scale_log_mu,
                couplings=vals,
                beta_estimates=derivs,
            )
        )
        cur_jet.append(
            JetSpaceSample(
                scale_log_mu=st.scale_log_mu,
                jet_order=1,
                jets={k: [vals[k], derivs[k]] for k in vals},
            )
        )
    if cur_rg:
        segments.append((cur_rg, cur_jet))
    if subset == "loop_traces":
        elevated = {k: round(v, 4) for k, v in max_rank1_defects.items() if v > 0.1}
        if elevated:
            logger.warning(
                "loop_traces projection rank-1 closure defect (1 - Tr(H^2)/Tr(H)^2) > 0.1: %s",
                elevated,
            )
    return segments

def coupled_rg_to_jet_trajectories(
    rg_res: CoupledRGResult,
    *,
    subset: ObservableSubset = "loop_traces",
    v_ew_gev: float = 174.104,
    include_a_nu: bool = True,
    max_mu_gev: float | None = None,
) -> tuple[list[RGFlowSample], list[JetSpaceSample]]:
    """
    Convert a CoupledRGResult into RGFlowSample (for DiscreteComplexSpec) and
    exact analytical JetSpaceSample trajectories (for jet_sindy_poincare.py).
    """
    segments = coupled_rg_to_segmented_jet_trajectories(
        rg_res, subset=subset, v_ew_gev=v_ew_gev, include_a_nu=include_a_nu, max_mu_gev=max_mu_gev
    )
    rg_samples = [s for seg_rg, _ in segments for s in seg_rg]
    jet_samples = [s for _, seg_j in segments for s in seg_j]
    return rg_samples, jet_samples
