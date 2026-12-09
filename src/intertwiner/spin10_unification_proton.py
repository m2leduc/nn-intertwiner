from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

import numpy as np

from intertwiner.blackboard_ast import ExprAST, rat_ast_bounded
from intertwiner.clifford_bridge_proposer import CommutingCheck
from intertwiner.rg_gauge_yukawa import (
    INV_16PI2,
    CoupledRGResult,
    CoupledRGState,
    ThresholdDecouplingEvent,
    _decouple_heaviest_rhn,
    _integrate_segment_fp64,
    extract_low_energy_observables,
)

if TYPE_CHECKING:
    from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport

IntermediateChain = Literal["PS_422", "PS_422D", "LR_3221", "LR_3221D"]
HyperKStatus = Literal[
    "EXCLUDED_BY_SUPER_K",
    "TESTABLE_BY_HYPER_K_10YR",
    "TESTABLE_BY_HYPER_K_20YR",
    "BEYOND_HYPER_K_20YR",
]

# Physical constants & experimental proton decay bounds
M_Z_GEV = 91.1876
M_PLANCK_RED_GEV = 2.43536e18
M_PROTON_GEV = 0.938272088
M_PI0_GEV = 0.1349768
HBAR_GEV_YR = 6.582119569e-25 / 3.15576e7  # 2.085748e-32 GeV * yr

# Super-K (2020/2024 90% CL) & Hyper-K (10 yr / 20 yr 90% CL) bounds on p -> e+ pi0
SUPER_K_TAU_E_PI0_YR = 2.4e34
HYPER_K_10YR_TAU_E_PI0_YR = 7.8e34
HYPER_K_20YR_TAU_E_PI0_YR = 1.3e35

# =============================================================================
# 1. Exact Fraction Machacek-Vaughn 1-Loop / 2-Loop Gauge Beta Generator
# =============================================================================

@dataclass(frozen=True)
class GaugeFactorSpec:
    name: str
    kind: Literal["SU", "U1"]
    n: int  # N for SU(N), 1 for U(1)

    @property
    def c2_adj(self) -> Fraction:
        return Fraction(self.n, 1) if self.kind == "SU" else Fraction(0, 1)

@dataclass(frozen=True)
class FactorIrrep:
    """Exact group invariants (dim, C2, T) of a single factor representation."""
    dim: int
    c2: Fraction
    dynkin_t: Fraction

def su_irrep(n: int, kind: Literal["singlet", "fund", "sym2", "asym2", "adj"]) -> FactorIrrep:
    F = Fraction
    if kind == "singlet":
        return FactorIrrep(1, F(0), F(0))
    if kind == "fund":
        return FactorIrrep(n, F(n * n - 1, 2 * n), F(1, 2))
    if kind == "sym2":
        return FactorIrrep((n * (n + 1)) // 2, F((n - 1) * (n + 2), n), F(n + 2, 2))
    if kind == "asym2":
        return FactorIrrep((n * (n - 1)) // 2, F((n + 1) * (n - 2), n), F(n - 2, 2))
    if kind == "adj":
        return FactorIrrep(n * n - 1, F(n, 1), F(n, 1))
    raise ValueError(f"Unsupported SU({n}) irrep kind: {kind!r}")

def u1_irrep(charge_sq: Fraction) -> FactorIrrep:
    """GUT-normalized U(1) representation specified by exact rational Q_norm^2."""
    return FactorIrrep(1, charge_sq, charge_sq)

@dataclass(frozen=True)
class ProductMultiplet:
    label: str
    field_kind: Literal["weyl_fermion", "complex_scalar", "real_scalar"]
    reps: tuple[FactorIrrep, ...]
    multiplicity: int = 1

@dataclass(frozen=True)
class GaugeGroupBetaSystem:
    name: str
    factors: tuple[GaugeFactorSpec, ...]
    b_1loop: tuple[Fraction, ...]
    B_2loop: tuple[tuple[Fraction, ...], ...]

    @property
    def b_np(self) -> np.ndarray:
        return np.array([float(x) for x in self.b_1loop], dtype=np.float64)

    @property
    def B_np(self) -> np.ndarray:
        return np.array([[float(x) for x in row] for row in self.B_2loop], dtype=np.float64)

def build_gauge_beta_system(
    name: str,
    factors: Sequence[GaugeFactorSpec],
    multiplets: Sequence[ProductMultiplet],
) -> GaugeGroupBetaSystem:
    """
    Exact rational Machacek-Vaughn 1-loop b_a and 2-loop B_{ab} gauge beta
    coefficients for an arbitrary semi-simple + U(1) product gauge group.
    """
    F = Fraction
    n_f = len(factors)
    b = [F(-11, 3) * fac.c2_adj for fac in factors]
    B = [[F(0) for _ in range(n_f)] for _ in range(n_f)]
    for a in range(n_f):
        B[a][a] = F(-34, 3) * (factors[a].c2_adj ** 2)

    for m in multiplets:
        if len(m.reps) != n_f:
            raise ValueError(f"Multiplet {m.label} has {len(m.reps)} factors, expected {n_f}.")
        tot_dim = 1
        for r in m.reps:
            tot_dim *= r.dim

        if m.field_kind == "weyl_fermion":
            c1 = F(2, 3) * m.multiplicity
            c2_self_r = F(2, 1) * m.multiplicity
            c2_self_g = F(10, 3) * m.multiplicity
            c2_cross = F(2, 1) * m.multiplicity
        elif m.field_kind == "complex_scalar":
            c1 = F(1, 3) * m.multiplicity
            c2_self_r = F(4, 1) * m.multiplicity
            c2_self_g = F(2, 3) * m.multiplicity
            c2_cross = F(4, 1) * m.multiplicity
        else:  # real_scalar (half of complex scalar)
            c1 = F(1, 6) * m.multiplicity
            c2_self_r = F(2, 1) * m.multiplicity
            c2_self_g = F(1, 3) * m.multiplicity
            c2_cross = F(2, 1) * m.multiplicity

        for a in range(n_f):
            ra = m.reps[a]
            if ra.dynkin_t == 0:
                continue
            d_perp = tot_dim // ra.dim
            b[a] += c1 * ra.dynkin_t * d_perp
            B[a][a] += (c2_self_r * ra.c2 + c2_self_g * factors[a].c2_adj) * ra.dynkin_t * d_perp
            for k in range(n_f):
                if k == a:
                    continue
                rk = m.reps[k]
                if rk.c2 != 0:
                    B[a][k] += c2_cross * ra.dynkin_t * rk.c2 * d_perp

    return GaugeGroupBetaSystem(
        name=name,
        factors=tuple(factors),
        b_1loop=tuple(b),
        B_2loop=tuple(tuple(row) for row in B),
    )

def build_sm_gauge_beta_system() -> GaugeGroupBetaSystem:
    """Exact Standard Model G_{321} in order (U1_Y_GUT, SU2_L, SU3_C)."""
    F = Fraction
    factors = (
        GaugeFactorSpec("U1_Y", "U1", 1),
        GaugeFactorSpec("SU2_L", "SU", 2),
        GaugeFactorSpec("SU3_C", "SU", 3),
    )
    multiplets = (
        ProductMultiplet("Q_L", "weyl_fermion", (u1_irrep(F(3, 5) * F(1, 36)), su_irrep(2, "fund"), su_irrep(3, "fund")), 3),
        ProductMultiplet("u_Rc", "weyl_fermion", (u1_irrep(F(3, 5) * F(4, 9)), su_irrep(2, "singlet"), su_irrep(3, "fund")), 3),
        ProductMultiplet("d_Rc", "weyl_fermion", (u1_irrep(F(3, 5) * F(1, 9)), su_irrep(2, "singlet"), su_irrep(3, "fund")), 3),
        ProductMultiplet("L_L", "weyl_fermion", (u1_irrep(F(3, 5) * F(1, 4)), su_irrep(2, "fund"), su_irrep(3, "singlet")), 3),
        ProductMultiplet("e_Rc", "weyl_fermion", (u1_irrep(F(3, 5) * F(1, 1)), su_irrep(2, "singlet"), su_irrep(3, "singlet")), 3),
        ProductMultiplet("H_SM", "complex_scalar", (u1_irrep(F(3, 5) * F(1, 4)), su_irrep(2, "fund"), su_irrep(3, "singlet")), 1),
    )
    return build_gauge_beta_system("SM_321", factors, multiplets)

def build_intermediate_beta_system(
    chain: IntermediateChain,
    *,
    complex_bidoublet: bool = True,
    include_sigma_15_2_2: bool = False,
    extra_scalars: Sequence[ProductMultiplet] = (),
) -> GaugeGroupBetaSystem:
    """
    Build exact 1-loop/2-loop gauge beta coefficients for canonical Spin(10)
    intermediate breaking chains:
      - PS_422  : SU(4)_C x SU(2)_L x SU(2)_R          [Phi(1,2,2) + Delta_R(10,1,3)]
      - PS_422D : SU(4)_C x SU(2)_L x SU(2)_R x D      [+ Delta_L(10bar,3,1)]
      - LR_3221 : SU(3)_C x SU(2)_L x SU(2)_R x U1_BL  [Phi(1,2,2,0) + Delta_R(1,1,3,+1)]
      - LR_3221D: SU(3)_C x SU(2)_L x SU(2)_R x U1_BL x D [+ Delta_L(1,3,1,-1)]

    Set ``include_sigma_15_2_2=True`` to include the (15,2,2) submultiplet of
    126bar_H in PS_422/PS_422D when it resides at the intermediate scale M_I
    rather than M_GUT.
    """
    F = Fraction
    bi_kind: Literal["complex_scalar", "real_scalar"] = (
        "complex_scalar" if complex_bidoublet else "real_scalar"
    )

    if chain in ("PS_422", "PS_422D"):
        factors: tuple[GaugeFactorSpec, ...] = (
            GaugeFactorSpec("SU4_C", "SU", 4),
            GaugeFactorSpec("SU2_L", "SU", 2),
            GaugeFactorSpec("SU2_R", "SU", 2),
        )
        mults: list[ProductMultiplet] = [
            ProductMultiplet("Psi_L", "weyl_fermion", (su_irrep(4, "fund"), su_irrep(2, "fund"), su_irrep(2, "singlet")), 3),
            ProductMultiplet("Psi_Rc", "weyl_fermion", (su_irrep(4, "fund"), su_irrep(2, "singlet"), su_irrep(2, "fund")), 3),
            ProductMultiplet("Phi_122", bi_kind, (su_irrep(4, "singlet"), su_irrep(2, "fund"), su_irrep(2, "fund")), 1),
            ProductMultiplet("Delta_R_1013", "complex_scalar", (su_irrep(4, "sym2"), su_irrep(2, "singlet"), su_irrep(2, "sym2")), 1),
        ]
        if include_sigma_15_2_2:
            mults.append(
                ProductMultiplet("Sigma_1522", "complex_scalar", (su_irrep(4, "adj"), su_irrep(2, "fund"), su_irrep(2, "fund")), 1)
            )
        if chain == "PS_422D":
            mults.append(
                ProductMultiplet("Delta_L_1031", "complex_scalar", (su_irrep(4, "sym2"), su_irrep(2, "sym2"), su_irrep(2, "singlet")), 1)
            )
        mults.extend(extra_scalars)
        return build_gauge_beta_system(chain, factors, mults)

    # Left-Right: (SU3_C, SU2_L, SU2_R, U1_BL_GUT) with Q_BL_norm = sqrt(3/2) * (B-L)/2
    factors = (
        GaugeFactorSpec("SU3_C", "SU", 3),
        GaugeFactorSpec("SU2_L", "SU", 2),
        GaugeFactorSpec("SU2_R", "SU", 2),
        GaugeFactorSpec("U1_BL", "U1", 1),
    )
    mults = [
        ProductMultiplet("Q_L", "weyl_fermion", (su_irrep(3, "fund"), su_irrep(2, "fund"), su_irrep(2, "singlet"), u1_irrep(F(1, 24))), 3),
        ProductMultiplet("Q_Rc", "weyl_fermion", (su_irrep(3, "fund"), su_irrep(2, "singlet"), su_irrep(2, "fund"), u1_irrep(F(1, 24))), 3),
        ProductMultiplet("L_L", "weyl_fermion", (su_irrep(3, "singlet"), su_irrep(2, "fund"), su_irrep(2, "singlet"), u1_irrep(F(3, 8))), 3),
        ProductMultiplet("L_Rc", "weyl_fermion", (su_irrep(3, "singlet"), su_irrep(2, "singlet"), su_irrep(2, "fund"), u1_irrep(F(3, 8))), 3),
        ProductMultiplet("Phi_1220", bi_kind, (su_irrep(3, "singlet"), su_irrep(2, "fund"), su_irrep(2, "fund"), u1_irrep(F(0))), 1),
        ProductMultiplet("Delta_R_113", "complex_scalar", (su_irrep(3, "singlet"), su_irrep(2, "singlet"), su_irrep(2, "sym2"), u1_irrep(F(3, 2))), 1),
    ]
    if chain == "LR_3221D":
        mults.append(
            ProductMultiplet("Delta_L_131", "complex_scalar", (su_irrep(3, "singlet"), su_irrep(2, "sym2"), su_irrep(2, "singlet"), u1_irrep(F(3, 2))), 1)
        )
    mults.extend(extra_scalars)
    return build_gauge_beta_system(chain, factors, mults)

# =============================================================================
# 2. Exact 2-Loop Two-Stage Unification Solver (MS-bar Matching + 3x3 Newton)
# =============================================================================

@dataclass(frozen=True)
class TwoStageUnificationResult:
    chain: IntermediateChain
    complex_bidoublet: bool
    loop_order: Literal[1, 2]
    include_msbar_matching: bool
    converged: bool
    residual_norm: float
    log10_m_i_gev: float
    log10_m_gut_gev: float
    m_i_gev: float
    m_gut_gev: float
    alpha_gut_inv: float
    alpha_gut: float
    g_gut: float
    # Intermediate gauge couplings at M_I^+ and matched SM couplings at M_I^- and M_Z
    alpha_inv_at_mi_above: dict[str, float]
    alpha_inv_at_mi_below_sm: tuple[float, float, float]
    alpha_inv_at_mz_pred: tuple[float, float, float]
    g_sm_at_mi: tuple[float, float, float]
    intermediate_beta_system: GaugeGroupBetaSystem
    is_hierarchy_physical: bool  # M_Z < M_I < M_GUT < M_Pl_red and alpha_GUT_inv > 1
    threshold_shifts_gut: tuple[float, ...] | None = None

def _integrate_alpha_inv_2loop(
    alpha_inv_0: np.ndarray,
    t0: float,
    t1: float,
    b: np.ndarray,
    B: np.ndarray,
    *,
    loop_order: Literal[1, 2] = 2,
    n_steps: int = 80,
) -> np.ndarray:
    """
    Integrate d(alpha_a^-1)/dt = -b_a/(2*pi) - sum_k B_{ak}/(8*pi^2 * alpha_k^-1)
    from t0 = ln(mu0) to t1 = ln(mu1) in FP64 via classic RK4.
    """
    if loop_order == 1:
        return alpha_inv_0 - (b / (2.0 * math.pi)) * (t1 - t0)

    c1 = -b / (2.0 * math.pi)
    c2 = -B / (8.0 * (math.pi ** 2))
    h = (t1 - t0) / max(1, n_steps)
    y = alpha_inv_0.astype(np.float64).copy()

    def _rhs(vec: np.ndarray) -> np.ndarray:
        safe = np.where(np.abs(vec) < 1e-6, np.sign(vec + 1e-12) * 1e-6, vec)
        return c1 + c2 @ (1.0 / safe)

    for _ in range(max(1, n_steps)):
        k1 = _rhs(y)
        k2 = _rhs(y + 0.5 * h * k1)
        k3 = _rhs(y + 0.5 * h * k2)
        k4 = _rhs(y + h * k3)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y

def _match_gut_to_intermediate(
    chain: IntermediateChain,
    alpha_gut_inv: float,
    *,
    include_msbar_matching: bool = True,
    threshold_shifts_gut: Sequence[float] | None = None,
) -> np.ndarray:
    """SO(10) -> G_int exact 1-loop MS-bar matching: alpha_a^-1 = alpha_U^-1 - (8 - C2_a)/(12*pi)."""
    c_ms = 1.0 / (12.0 * math.pi) if include_msbar_matching else 0.0
    if chain in ("PS_422", "PS_422D"):
        # (SU4_C, SU2_L, SU2_R): 8 - (4, 2, 2) = (4, 6, 6)
        out = alpha_gut_inv - c_ms * np.array([4.0, 6.0, 6.0], dtype=np.float64)
    else:
        # (SU3_C, SU2_L, SU2_R, U1_BL): 8 - (3, 2, 2, 0) = (5, 6, 6, 8)
        out = alpha_gut_inv - c_ms * np.array([5.0, 6.0, 6.0, 8.0], dtype=np.float64)

    if threshold_shifts_gut is not None:
        out = out + np.asarray(threshold_shifts_gut, dtype=np.float64)
    return out

def _match_intermediate_to_sm(
    chain: IntermediateChain,
    alpha_inv_int: np.ndarray,
    *,
    include_msbar_matching: bool = True,
    threshold_shifts_mi: Sequence[float] | None = None,
) -> np.ndarray:
    """
    G_int -> SM (U1_Y_GUT, SU2_L, SU3_C) exact 1-loop MS-bar matching:
      - PS_422 / PS_422D:
          a1^-1 = (3/5) a2R^-1 + (2/5) a4C^-1 - (14/5)/(12*pi)
          a2^-1 = a2L^-1
          a3^-1 = a4C^-1 - 1/(12*pi)
      - LR_3221 / LR_3221D:
          a1^-1 = (3/5) a2R^-1 + (2/5) aBL^-1 - (6/5)/(12*pi)
          a2^-1 = a2L^-1
          a3^-1 = a3^-1
    """
    c_ms = 1.0 / (12.0 * math.pi) if include_msbar_matching else 0.0
    if chain in ("PS_422", "PS_422D"):
        a4, a2L, a2R = float(alpha_inv_int[0]), float(alpha_inv_int[1]), float(alpha_inv_int[2])
        sm = np.array([
            0.6 * a2R + 0.4 * a4 - (14.0 / 5.0) * c_ms,
            a2L,
            a4 - 1.0 * c_ms,
        ], dtype=np.float64)
    else:
        a3, a2L, a2R, aBL = (
            float(alpha_inv_int[0]),
            float(alpha_inv_int[1]),
            float(alpha_inv_int[2]),
            float(alpha_inv_int[3]),
        )
        sm = np.array([
            0.6 * a2R + 0.4 * aBL - (6.0 / 5.0) * c_ms,
            a2L,
            a3,
        ], dtype=np.float64)

    if threshold_shifts_mi is not None:
        sm = sm + np.asarray(threshold_shifts_mi, dtype=np.float64)
    return sm

def _solve_1loop_analytic_seed(
    chain: IntermediateChain,
    b_sm: np.ndarray,
    b_int: np.ndarray,
    alpha_inv_mz_target: np.ndarray,
) -> np.ndarray:
    """Exact closed-form 1-loop solution for (log10_MI, log10_MGUT, alpha_GUT_inv)."""
    ln10_2pi = math.log(10.0) / (2.0 * math.pi)
    # Effective intermediate slopes projected onto SM (a1, a2, a3)
    if chain in ("PS_422", "PS_422D"):
        b_eff = np.array([0.6 * b_int[2] + 0.4 * b_int[0], b_int[1], b_int[0]], dtype=np.float64)
    else:
        b_eff = np.array([0.6 * b_int[2] + 0.4 * b_int[3], b_int[1], b_int[0]], dtype=np.float64)

    # alpha_inv_mz = alpha_U_inv + ln10_2pi * [ b_sm * d_I + b_eff * d_U ]
    # where d_I = log10(M_I / M_Z), d_U = log10(M_GUT / M_I)
    A = np.column_stack([ln10_2pi * b_sm, ln10_2pi * b_eff, np.ones(3, dtype=np.float64)])
    try:
        sol = np.linalg.solve(A, alpha_inv_mz_target)
        d_I, d_U, aU_inv = float(sol[0]), float(sol[1]), float(sol[2])
        log10_mz = math.log10(M_Z_GEV)
        return np.array([log10_mz + d_I, log10_mz + d_I + d_U, aU_inv], dtype=np.float64)
    except np.linalg.LinAlgError:
        return np.array([11.0, 16.0, 44.0], dtype=np.float64)

def solve_two_stage_unification(
    chain: IntermediateChain = "PS_422",
    *,
    complex_bidoublet: bool = True,
    include_sigma_15_2_2: bool = False,
    g_mz: tuple[float, float, float] = (0.461425, 0.65184, 1.2143),
    loop_order: Literal[1, 2] = 2,
    include_msbar_matching: bool = True,
    threshold_shifts_gut: Sequence[float] | None = None,
    threshold_shifts_mi: Sequence[float] | None = None,
    extra_scalars: Sequence[ProductMultiplet] = (),
    max_newton_iters: int = 25,
    tol: float = 1e-10,
) -> TwoStageUnificationResult:
    """
    Solve exact 1-loop or 2-loop two-stage Spin(10) gauge unification:
        Spin(10) --(M_GUT)--> G_int --(M_I)--> SM --(M_Z)--> g_mz
    via damped 3x3 Newton-Raphson in (log10 M_I, log10 M_GUT, alpha_GUT^-1).
    """
    sm_sys = build_sm_gauge_beta_system()
    int_sys = build_intermediate_beta_system(
        chain,
        complex_bidoublet=complex_bidoublet,
        include_sigma_15_2_2=include_sigma_15_2_2,
        extra_scalars=extra_scalars,
    )
    b_sm, B_sm = sm_sys.b_np, sm_sys.B_np
    b_int, B_int = int_sys.b_np, int_sys.B_np

    alpha_inv_mz_tgt = np.array(
        [(4.0 * math.pi) / (g * g) for g in g_mz], dtype=np.float64
    )
    t_mz = math.log(M_Z_GEV)

    def _forward(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t_i = float(x[0]) * math.log(10.0)
        t_gut = float(x[1]) * math.log(10.0)
        a_gut_inv = float(x[2])

        a_int_gut = _match_gut_to_intermediate(
            chain,
            a_gut_inv,
            include_msbar_matching=include_msbar_matching,
            threshold_shifts_gut=threshold_shifts_gut,
        )
        a_int_mi = _integrate_alpha_inv_2loop(
            a_int_gut, t_gut, t_i, b_int, B_int, loop_order=loop_order, n_steps=64
        )
        a_sm_mi = _match_intermediate_to_sm(
            chain,
            a_int_mi,
            include_msbar_matching=include_msbar_matching,
            threshold_shifts_mi=threshold_shifts_mi,
        )
        a_sm_mz = _integrate_alpha_inv_2loop(
            a_sm_mi, t_i, t_mz, b_sm, B_sm, loop_order=loop_order, n_steps=64
        )
        return a_sm_mz, a_int_mi, a_sm_mi

    x = _solve_1loop_analytic_seed(chain, b_sm, b_int, alpha_inv_mz_tgt)
    eps_jac = 1e-6
    res_norm = float("inf")

    for _ in range(max_newton_iters):
        pred, _, _ = _forward(x)
        r = pred - alpha_inv_mz_tgt
        res_norm = float(np.linalg.norm(r))
        if res_norm < tol:
            break

        J = np.empty((3, 3), dtype=np.float64)
        for col in range(3):
            dx = np.zeros(3, dtype=np.float64)
            dx[col] = eps_jac
            p_plus, _, _ = _forward(x + dx)
            p_minus, _, _ = _forward(x - dx)
            J[:, col] = (p_plus - p_minus) / (2.0 * eps_jac)

        try:
            step = np.linalg.solve(J, -r)
        except np.linalg.LinAlgError:
            break

        # Backtracking line search for global Newton stability
        lam = 1.0
        accepted = False
        while lam >= 1.0 / 64.0:
            x_try = x + lam * step
            if x_try[2] > 2.0 and -2.0 < x_try[0] < 22.0 and 2.0 < x_try[1] < 24.0:
                p_try, _, _ = _forward(x_try)
                if float(np.linalg.norm(p_try - alpha_inv_mz_tgt)) < res_norm:
                    x = x_try
                    accepted = True
                    break
            lam *= 0.5
        if not accepted:
            break

    a_sm_mz, a_int_mi, a_sm_mi = _forward(x)
    res_norm = float(np.linalg.norm(a_sm_mz - alpha_inv_mz_tgt))
    log10_mi, log10_mgut, alpha_gut_inv = float(x[0]), float(x[1]), float(x[2])
    m_i = 10.0 ** log10_mi
    m_gut = 10.0 ** log10_mgut
    alpha_gut = 1.0 / max(alpha_gut_inv, 1e-12)
    g_gut = math.sqrt(4.0 * math.pi * alpha_gut)

    g_sm_mi = tuple(
        math.sqrt(4.0 * math.pi / max(float(a), 1e-12)) for a in a_sm_mi
    )
    couplings_pos = bool(
        np.all(np.isfinite(a_int_mi))
        and np.all(a_int_mi > 0.0)
        and np.all(np.isfinite(a_sm_mi))
        and np.all(a_sm_mi > 0.0)
        and np.all(np.isfinite(a_sm_mz))
        and np.all(a_sm_mz > 0.0)
    )
    is_phys = (
        math.isfinite(m_i)
        and math.isfinite(m_gut)
        and M_Z_GEV < m_i < m_gut < M_PLANCK_RED_GEV
        and alpha_gut_inv > 1.0
        and couplings_pos
        and math.isfinite(res_norm)
        and res_norm < 1e-6
    )

    return TwoStageUnificationResult(
        chain=chain,
        complex_bidoublet=complex_bidoublet,
        loop_order=loop_order,
        include_msbar_matching=include_msbar_matching,
        converged=(res_norm < 1e-6),
        residual_norm=res_norm,
        log10_m_i_gev=log10_mi,
        log10_m_gut_gev=log10_mgut,
        m_i_gev=m_i,
        m_gut_gev=m_gut,
        alpha_gut_inv=alpha_gut_inv,
        alpha_gut=alpha_gut,
        g_gut=g_gut,
        alpha_inv_at_mi_above={
            fac.name: float(a_int_mi[idx]) for idx, fac in enumerate(int_sys.factors)
        },
        alpha_inv_at_mi_below_sm=(float(a_sm_mi[0]), float(a_sm_mi[1]), float(a_sm_mi[2])),
        alpha_inv_at_mz_pred=(float(a_sm_mz[0]), float(a_sm_mz[1]), float(a_sm_mz[2])),
        g_sm_at_mi=(g_sm_mi[0], g_sm_mi[1], g_sm_mi[2]),
        intermediate_beta_system=int_sys,
        is_hierarchy_physical=is_phys,
        threshold_shifts_gut=(
            tuple(float(v) for v in threshold_shifts_gut)
            if threshold_shifts_gut is not None
            else None
        ),
    )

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
    """
    prod_val = 1.0
    for idx in range(len(b)):
        bi = float(b[idx])
        gi = float(gamma[idx])
        ahi = max(float(a_inv_hi[idx]), 1e-6)
        alo = max(float(a_inv_lo[idx]), 1e-6)
        if abs(bi) < 1e-12:
            prod_val *= math.exp(gi * delta_t / (2.0 * math.pi * ahi))
        else:
            ratio = min(max(ahi / alo, 1e-6), 1e6)
            prod_val *= ratio ** (-gi / bi)
    return float(prod_val)

def compute_proton_decay_e_pi0(
    unif: TwoStageUnificationResult,
    *,
    boundary: GUTYukawaBoundaryExport | None = None,
    m_x_ratio: float = 1.0,
    m_xprime_ratio: float = 1.0,
    w0_lattice_gev2: float = 0.131,
    w0_err_gev2: float = 0.013,
    A_L: float = 1.247,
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
    if (not math.isfinite(m_x_ratio)) or m_x_ratio <= 0.0:
        raise ValueError(f"m_x_ratio must be finite and > 0, got {m_x_ratio!r}.")
    if (not math.isfinite(m_xprime_ratio)) or m_xprime_ratio <= 0.0:
        raise ValueError(f"m_xprime_ratio must be finite and > 0, got {m_xprime_ratio!r}.")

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

    # Extract exact SO(10) chiral-flip flavor amplitudes (V_f^dag U_g^*)_{11} from
    # fitted boundary if provided (default minimal symmetric limit with |V_ud|=0.9742).
    v_ud = 0.9742
    c_SR = (1.0 + v_ud ** 2) / (m_x_ratio ** 2)
    c_SL = 1.0 / (m_x_ratio ** 2) + (v_ud ** 2) / (m_xprime_ratio ** 2)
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
        #   O_SR ~ (V_u^dag U_u^*)_{11}(V_e^dag U_d^*)_{11} + (V_u^dag U_d^*)_{11}(V_e^dag U_u^*)_{11}
        #   O_SL ~ (V_u^dag U_u^*)_{11}(V_d^dag U_e^*)_{11}/r_X^2
        #        + (V_d^dag U_u^*)_{11}(V_u^dag U_e^*)_{11}/r_X'^2
        vu_uu = complex((Vu_a.conj().T @ Uu_a.conj())[0, 0])
        vu_ud = complex((Vu_a.conj().T @ Ud_a.conj())[0, 0])
        vu_ue = complex((Vu_a.conj().T @ Ue_a.conj())[0, 0])
        vd_uu = complex((Vd_a.conj().T @ Uu_a.conj())[0, 0])
        vd_ue = complex((Vd_a.conj().T @ Ue_a.conj())[0, 0])
        ve_uu = complex((Ve_a.conj().T @ Uu_a.conj())[0, 0])
        ve_ud = complex((Ve_a.conj().T @ Ud_a.conj())[0, 0])

        c_SR = abs(vu_uu * ve_ud + vu_ud * ve_uu) / (m_x_ratio ** 2)
        c_SL = abs(
            (vu_uu * vd_ue) / (m_x_ratio ** 2)
            + (vd_uu * vu_ue) / (m_xprime_ratio ** 2)
        )

    kin = (M_PROTON_GEV / (32.0 * math.pi)) * ((1.0 - (M_PI0_GEV / M_PROTON_GEV) ** 2) ** 2)
    g2_over_m2 = (4.0 * math.pi * unif.alpha_gut) / (unif.m_gut_gev ** 2)
    wilson_sq = (A_L ** 2) * (g2_over_m2 ** 2) * ((A_SR * c_SR) ** 2 + (A_SL * c_SL) ** 2)

    gamma_central = kin * (w0_lattice_gev2 ** 2) * wilson_sq
    gamma_hi = kin * ((w0_lattice_gev2 + w0_err_gev2) ** 2) * wilson_sq
    gamma_lo = kin * (max(1e-6, w0_lattice_gev2 - w0_err_gev2) ** 2) * wilson_sq

    tau_central = HBAR_GEV_YR / max(gamma_central, 1e-300)
    tau_min = HBAR_GEV_YR / max(gamma_hi, 1e-300)
    tau_max = HBAR_GEV_YR / max(gamma_lo, 1e-300)

    passes_sk = unif.is_hierarchy_physical and (tau_central >= super_k_bound_yr)
    passes_sk_cons = unif.is_hierarchy_physical and (tau_min >= super_k_bound_yr)

    if tau_central < super_k_bound_yr:
        hk_status: HyperKStatus = "EXCLUDED_BY_SUPER_K"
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
        A_L=A_L,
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
    )

# =============================================================================
# 4. Two-Stage Coupled Gauge-Yukawa-Seesaw Evolution (Extends rg_gauge_yukawa.py)
# =============================================================================

@dataclass(frozen=True)
class TwoStageCoupledRGResult:
    unification: TwoStageUnificationResult
    proton_decay: ProtonDecayReport
    coupled_rg: CoupledRGResult

def _intermediate_yukawa_step_rk4(
    chain: IntermediateChain,
    a_inv_int_0: np.ndarray,
    b_int: np.ndarray,
    B_int: np.ndarray,
    state_0: CoupledRGState,
    t_end: float,
    *,
    loop_order: Literal[1, 2],
    n_points: int,
    include_msbar_matching: bool,
    blowup_cap: float = 12.0,
) -> tuple[list[CoupledRGState], np.ndarray, bool]:
    """
    Evolve (alpha_inv_int, Y_u, Y_d, Y_e, Y_nu, M_R, W_nu) from M_GUT -> M_I
    using exact intermediate-stage 2-loop gauge RGEs and intermediate-group
    gauge anomalous dimensions on the Yukawa matrices (G_422 or G_3221).
    """
    t0 = state_0.scale_log_mu
    t_grid = np.linspace(t0, t_end, max(2, n_points), dtype=np.float64)
    c1 = -b_int / (2.0 * math.pi)
    c2 = -B_int / (8.0 * (math.pi ** 2))
    I3 = np.eye(3, dtype=np.complex128)

    def _int_rhs(
        a_inv: np.ndarray,
        Yu: np.ndarray,
        Yd: np.ndarray,
        Ye: np.ndarray,
        Ynu: np.ndarray,
        MR: np.ndarray,
        Wnu: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        safe = np.where(np.abs(a_inv) < 1e-6, 1e-6, a_inv)
        da_inv = c1 if loop_order == 1 else (c1 + c2 @ (1.0 / safe))
        g_sq = (4.0 * math.pi) / safe

        Hu = Yu @ Yu.conj().T
        Hd = Yd @ Yd.conj().T
        He = Ye @ Ye.conj().T
        Hnu = Ynu @ Ynu.conj().T if Ynu.shape[1] > 0 else np.zeros((3, 3), dtype=np.complex128)
        Rnu = Ynu.conj().T @ Ynu if Ynu.shape[1] > 0 else np.zeros((0, 0), dtype=np.complex128)
        # 2HDM bidoublet Phi(1,2,2) Yukawa traces (distinct H_u and H_d doublets above M_I)
        T_u = float(np.real(np.trace(3.0 * Hu + Hnu)))
        T_d = float(np.real(np.trace(3.0 * Hd + He)))

        if chain in ("PS_422", "PS_422D"):
            g4_2, g2L_2, g2R_2 = float(g_sq[0]), float(g_sq[1]), float(g_sq[2])
            g_q = -(45.0 / 4.0) * g4_2 - 2.25 * g2L_2 - 2.25 * g2R_2
            g_l = g_q
            g_mr = -(45.0 / 4.0) * g4_2 - 4.5 * g2R_2
            g_w = -(45.0 / 4.0) * g4_2 - 4.5 * g2L_2
        else:
            g3_2, g2L_2, g2R_2, gBL_2 = float(g_sq[0]), float(g_sq[1]), float(g_sq[2]), float(g_sq[3])
            g_q = -8.0 * g3_2 - 2.25 * g2L_2 - 2.25 * g2R_2 - 0.25 * gBL_2
            g_l = -2.25 * g2L_2 - 2.25 * g2R_2 - 2.25 * gBL_2
            g_mr = -4.5 * g2R_2 - 2.25 * gBL_2
            g_w = -4.5 * g2L_2 - 2.25 * gBL_2

        # 2HDM bidoublet 1-loop Yukawa self-interactions (+0.5 cross-term, separate T_u/T_d)
        dYu = INV_16PI2 * ((1.5 * Hu + 0.5 * Hd + (T_u + g_q) * I3) @ Yu)
        dYd = INV_16PI2 * ((1.5 * Hd + 0.5 * Hu + (T_d + g_q) * I3) @ Yd)
        dYe = INV_16PI2 * ((1.5 * He + 0.5 * Hnu + (T_d + g_l) * I3) @ Ye)
        dYnu = (
            INV_16PI2 * ((1.5 * Hnu + 0.5 * He + (T_u + g_l) * I3) @ Ynu)
            if Ynu.shape[1] > 0
            else np.zeros_like(Ynu)
        )
        # Heavy RHN Majorana mass RGE above M_I including SU(2)_R x U(1)_{B-L} / SU(4)_C gauge charges
        dMR = (
            INV_16PI2 * (Rnu.T @ MR + MR @ Rnu + g_mr * MR)
            if MR.shape[0] > 0
            else np.zeros_like(MR)
        )
        # Weyl L-R U(3)_L-covariant 2HDM Weinberg operator RGE above M_I (+0.5 He, +0.5 Hnu)
        dWnu = INV_16PI2 * (
            (g_w + 2.0 * T_u) * Wnu
            + 0.5 * (He @ Wnu + Wnu @ He.T)
            + 0.5 * (Hnu @ Wnu + Wnu @ Hnu.T)
        )
        return da_inv, dYu, dYd, dYe, dYnu, dMR, dWnu

    def _to_state(t_val: float, a_inv: np.ndarray, Yu, Yd, Ye, Ynu, MR, Wnu) -> CoupledRGState:
        a_sm = _match_intermediate_to_sm(chain, a_inv, include_msbar_matching=include_msbar_matching)
        g1, g2, g3 = (math.sqrt(4.0 * math.pi / max(float(a), 1e-6)) for a in a_sm)
        return CoupledRGState(
            scale_log_mu=t_val,
            g1=g1, g2=g2, g3=g3, lam=state_0.lam,
            Y_u=Yu.copy(), Y_d=Yd.copy(), Y_e=Ye.copy(),
            Y_nu=Ynu.copy(), M_R=0.5 * (MR + MR.T), W_nu=0.5 * (Wnu + Wnu.T),
        )

    a_cur = a_inv_int_0.copy()
    Yu, Yd, Ye, Ynu = state_0.Y_u.copy(), state_0.Y_d.copy(), state_0.Y_e.copy(), state_0.Y_nu.copy()
    MR, Wnu = state_0.M_R.copy(), state_0.W_nu.copy()
    states = [_to_state(t0, a_cur, Yu, Yd, Ye, Ynu, MR, Wnu)]

    def _is_blowup(a_v: np.ndarray, u_m: np.ndarray, d_m: np.ndarray, e_m: np.ndarray, n_m: np.ndarray) -> bool:
        if not (
            np.all(np.isfinite(a_v))
            and np.all(np.isfinite(u_m))
            and np.all(np.isfinite(d_m))
            and np.all(np.isfinite(e_m))
            and np.all(np.isfinite(n_m))
        ):
            return True
        if float(np.min(a_v)) <= 0.0:
            return True
        max_g = float(np.max(np.sqrt((4.0 * math.pi) / a_v)))
        max_y = max(float(np.max(np.abs(u_m))), float(np.max(np.abs(d_m))), float(np.max(np.abs(e_m))))
        if n_m.size > 0:
            max_y = max(max_y, float(np.max(np.abs(n_m))))
        return max(max_g, max_y) > blowup_cap

    sub = 6
    for idx in range(len(t_grid) - 1):
        h = (float(t_grid[idx + 1]) - float(t_grid[idx])) / sub
        for _ in range(sub):
            k1 = _int_rhs(a_cur, Yu, Yd, Ye, Ynu, MR, Wnu)
            k2 = _int_rhs(*(v + 0.5 * h * dv for v, dv in zip((a_cur, Yu, Yd, Ye, Ynu, MR, Wnu), k1, strict=True)))
            k3 = _int_rhs(*(v + 0.5 * h * dv for v, dv in zip((a_cur, Yu, Yd, Ye, Ynu, MR, Wnu), k2, strict=True)))
            k4 = _int_rhs(*(v + h * dv for v, dv in zip((a_cur, Yu, Yd, Ye, Ynu, MR, Wnu), k3, strict=True)))
            nxt = tuple(
                v + (h / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)
                for v, d1, d2, d3, d4 in zip((a_cur, Yu, Yd, Ye, Ynu, MR, Wnu), k1, k2, k3, k4, strict=True)
            )
            if _is_blowup(nxt[0], nxt[1], nxt[2], nxt[3], nxt[4]):
                return states, a_cur, True
            a_cur, Yu, Yd, Ye, Ynu, MR, Wnu = nxt
        states.append(_to_state(float(t_grid[idx + 1]), a_cur, Yu, Yd, Ye, Ynu, MR, Wnu))

    return states, a_cur, False

def run_two_stage_coupled_gut_to_ir_rg(
    boundary: GUTYukawaBoundaryExport,
    *,
    chain: IntermediateChain = "PS_422",
    complex_bidoublet: bool = True,
    include_sigma_15_2_2: bool = False,
    g_mz: tuple[float, float, float] = (0.461425, 0.65184, 1.2143),
    lam_mi: float = 0.04,
    loop_order: Literal[1, 2] = 2,
    include_msbar_matching: bool = True,
    points_per_segment: int = 40,
    decouple_rhns: bool = True,
    super_k_bound_yr: float = SUPER_K_TAU_E_PI0_YR,
    ordering: Literal["NO", "IO"] = "NO",
) -> TwoStageCoupledRGResult:
    """
    Full two-stage Spin(10) unification + coupled Yukawa/seesaw evolution:
      1. Solves 2-loop gauge unification (M_I, M_GUT, alpha_GUT) for `chain`.
      2. Evaluates Super-K / Hyper-K d=6 proton lifetime tau(p -> e+ pi0).
      3. Runs M_GUT -> M_I under G_int (PS or LR, including Type-II M_L matched
         into W_nu(M_GUT) = -M_L/v_ew^2) and matches cleanly into
         rg_gauge_yukawa.py's 2-loop SM + nuSM engine from M_I -> M_Z with
         sequential M_R3 -> M_R2 -> M_R1 decoupling.
    """
    unif = solve_two_stage_unification(
        chain=chain,
        complex_bidoublet=complex_bidoublet,
        include_sigma_15_2_2=include_sigma_15_2_2,
        g_mz=g_mz,
        loop_order=loop_order,
        include_msbar_matching=include_msbar_matching,
    )
    pdecay = compute_proton_decay_e_pi0(
        unif, boundary=boundary, super_k_bound_yr=super_k_bound_yr
    )

    t_gut = math.log(unif.m_gut_gev)
    t_mi = math.log(unif.m_i_gev)
    t_mz = math.log(M_Z_GEV)

    M_L_sym = 0.5 * (boundary.M_L_gev + boundary.M_L_gev.T).astype(np.complex128)
    W_nu_gut = -M_L_sym / (boundary.v_ew_gev ** 2)

    init_state = CoupledRGState(
        scale_log_mu=t_gut,
        g1=unif.g_gut, g2=unif.g_gut, g3=unif.g_gut, lam=lam_mi,
        Y_u=boundary.Y_u.astype(np.complex128).copy(),
        Y_d=boundary.Y_d.astype(np.complex128).copy(),
        Y_e=boundary.Y_e.astype(np.complex128).copy(),
        Y_nu=boundary.Y_nu.astype(np.complex128).copy(),
        M_R=0.5 * (boundary.M_R_gev + boundary.M_R_gev.T).astype(np.complex128),
        W_nu=W_nu_gut,
    )

    if (not unif.is_hierarchy_physical) or (t_mi >= t_gut) or (t_mz >= t_mi):
        final_obs = extract_low_energy_observables(
            init_state, v_ew_gev=boundary.v_ew_gev, M_L_gev=None, ordering=ordering
        )
        coupled_rg = CoupledRGResult(
            loop_order=loop_order,
            t_grid=np.array([t_gut], dtype=np.float64),
            states=(init_state,),
            thresholds=(),
            final_state=init_state,
            final_observables=final_obs,
            hit_landau_pole=True,
        )
        return TwoStageCoupledRGResult(
            unification=unif,
            proton_decay=pdecay,
            coupled_rg=coupled_rg,
        )

    # Stage 1: M_GUT -> M_I under intermediate gauge group
    int_sys = unif.intermediate_beta_system
    a_int_gut = _match_gut_to_intermediate(
        chain, unif.alpha_gut_inv, include_msbar_matching=include_msbar_matching
    )
    upper_states, _, hit_landau = _intermediate_yukawa_step_rk4(
        chain,
        a_int_gut,
        int_sys.b_np,
        int_sys.B_np,
        init_state,
        t_mi,
        loop_order=loop_order,
        n_points=max(16, points_per_segment // 2),
        include_msbar_matching=include_msbar_matching,
    )

    thresholds: list[ThresholdDecouplingEvent] = []
    if hit_landau:
        all_states: list[CoupledRGState] = list(upper_states)
        cur_state = upper_states[-1]
    else:
        # Lock exact matched SM gauge couplings at M_I^- before Stage 2
        cur_state = dataclasses.replace(
            upper_states[-1],
            g1=unif.g_sm_at_mi[0],
            g2=unif.g_sm_at_mi[1],
            g3=unif.g_sm_at_mi[2],
            lam=lam_mi,
        )
        all_states = list(upper_states[:-1]) + [cur_state]

        def _decouple_above_scale(
            st: CoupledRGState, *, cap_to_state_scale: bool = False
        ) -> CoupledRGState:
            while decouple_rhns and st.n_active_rhn > 0:
                svals = np.linalg.svd(st.M_R, compute_uv=False)
                if float(svals[0]) >= st.mu_gev * (1.0 - 1e-12):
                    st, ev = _decouple_heaviest_rhn(st)
                    if cap_to_state_scale and ev.threshold_mu_gev > st.mu_gev:
                        ev = dataclasses.replace(ev, threshold_mu_gev=st.mu_gev)
                    thresholds.append(ev)
                else:
                    break
            return st

        # Decouple any RHNs heavier than (or degenerate with) M_I at the matching scale
        cur_state = _decouple_above_scale(cur_state, cap_to_state_scale=True)
        all_states[-1] = cur_state

        # Stage 2: M_I -> M_Z via exact 2-loop SM + nuSM engine from rg_gauge_yukawa.py
        while True:
            seg_states, hit_rhn, hit_landau = _integrate_segment_fp64(
                cur_state,
                t_mz,
                n_points=points_per_segment,
                loop_order=loop_order,
                stop_at_heaviest_rhn=decouple_rhns,
            )
            all_states.extend(seg_states[1:] if len(seg_states) > 1 else [])
            cur_state = seg_states[-1]
            if hit_landau or not hit_rhn:
                break
            cur_state, ev = _decouple_heaviest_rhn(cur_state)
            thresholds.append(ev)
            cur_state = _decouple_above_scale(cur_state)
            if cur_state.scale_log_mu <= t_mz + 1e-12:
                all_states[-1] = cur_state
                break

    t_grid = np.array([s.scale_log_mu for s in all_states], dtype=np.float64)
    # Type-II M_L was initialized into W_nu(M_GUT) = -M_L/v^2 and RG-evolved; pass M_L_gev=None
    final_obs = extract_low_energy_observables(
        cur_state, v_ew_gev=boundary.v_ew_gev, M_L_gev=None, ordering=ordering
    )
    coupled_rg = CoupledRGResult(
        loop_order=loop_order,
        t_grid=t_grid,
        states=tuple(all_states),
        thresholds=tuple(thresholds),
        final_state=cur_state,
        final_observables=final_obs,
        hit_landau_pole=hit_landau,
    )
    return TwoStageCoupledRGResult(
        unification=unif,
        proton_decay=pdecay,
        coupled_rg=coupled_rg,
    )

# =============================================================================
# 5. Blackboard BridgeMorphism Gates & Rational Symbol Dictionary Helper
# =============================================================================

def build_unification_proton_bridge_checks(
    unif: TwoStageUnificationResult,
    pdecay: ProtonDecayReport,
    *,
    enforce_hyper_k_10yr: bool = False,
) -> tuple[list[CommutingCheck], dict[str, ExprAST]]:
    """
    Emit canonical CommutingChecks & ExactRational ExprASTs to attach onto any
    RG_FLOW_LIFT BridgeMorphism in spin10_yukawa_blackboard.py.
    """
    res_fin = math.isfinite(unif.residual_norm)
    tau_fin = math.isfinite(pdecay.tau_e_pi0_yr)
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

    sym_dict: dict[str, ExprAST] = {
        "GUT_Log10_M_I_GeV": rat_ast_bounded(unif.log10_m_i_gev, max_denom=1000, allow_nonfinite=True),
        "GUT_Log10_M_GUT_GeV": rat_ast_bounded(unif.log10_m_gut_gev, max_denom=1000, allow_nonfinite=True),
        "GUT_Alpha_Inv": rat_ast_bounded(unif.alpha_gut_inv, max_denom=1000, allow_nonfinite=True),
        "Proton_Log10_Tau_e_pi0_Yr": rat_ast_bounded(log10_tau, max_denom=1000, allow_nonfinite=True),
        "Proton_A_SL": rat_ast_bounded(pdecay.A_SL, max_denom=1000, allow_nonfinite=True),
        "Proton_A_SR": rat_ast_bounded(pdecay.A_SR, max_denom=1000, allow_nonfinite=True),
    }
    return checks, sym_dict

# =============================================================================
# 6. Self-Test: SM Beta Verification, 4-Chain Comparison & Coupled Two-Stage Flow
# =============================================================================

if __name__ == "__main__":
    from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport

    # --- Test 1: Exact Machacek-Vaughn SM Parity ---
    sm = build_sm_gauge_beta_system()
    F = Fraction
    assert sm.b_1loop == (F(41, 10), F(-19, 6), F(-7, 1)), sm.b_1loop
    assert sm.B_2loop == (
        (F(199, 50), F(27, 10), F(44, 5)),
        (F(9, 10), F(35, 6), F(12, 1)),
        (F(11, 10), F(9, 2), F(-26, 1)),
    ), sm.B_2loop
    print("[PASS] Exact Machacek-Vaughn SM 1-loop/2-loop gauge matrices verified.")

    # --- Test 2: 2-Loop Unification & Super-K / Hyper-K Proton Decay Across All 4 Chains ---
    print(
        f"\n{'Chain':10s} | {'log10 M_I':>9s} | {'log10 M_GUT':>11s} | {'a_GUT^-1':>8s} | "
        f"{'A_SR/A_SL':>11s} | {'tau_p (yr)':>10s} | {'Super-K':>7s} | {'Hyper-K Status'}"
    )
    print("-" * 104)

    results_by_chain: dict[IntermediateChain, tuple[TwoStageUnificationResult, ProtonDecayReport]] = {}
    for chain in ("PS_422", "PS_422D", "LR_3221", "LR_3221D"):
        u = solve_two_stage_unification(chain, complex_bidoublet=True, loop_order=2)
        p = compute_proton_decay_e_pi0(u)
        results_by_chain[chain] = (u, p)
        assert u.converged and u.residual_norm < 1e-9, u
        print(
            f"{chain:10s} | {u.log10_m_i_gev:9.3f} | {u.log10_m_gut_gev:11.3f} | "
            f"{u.alpha_gut_inv:8.2f} | {p.A_SR:5.2f}/{p.A_SL:5.2f} | "
            f"{p.tau_e_pi0_yr:10.2e} | {str(p.passes_super_k):>7s} | {p.hyper_k_status}"
        )

    # Classic Spin(10) physics check: broken D-parity PS_422 passes Super-K, unbroken PS_422D fails!
    assert results_by_chain["PS_422"][1].passes_super_k
    assert not results_by_chain["PS_422D"][1].passes_super_k

    # --- Test 3: End-to-End Two-Stage Coupled Yukawa + Seesaw Flow (PS_422 -> SM -> M_Z) ---
    V_ckm = np.linalg.qr(np.array([
        [0.974, 0.225, 0.004 * np.exp(-1.1j)],
        [-0.225, 0.973, 0.042],
        [0.009, -0.041, 0.999],
    ], dtype=np.complex128))[0]
    boundary = GUTYukawaBoundaryExport(
        bridge_hash="two_stage_ps422_demo",
        config_label="M1_10_126|NO|TypeI|PS_422",
        v_ew_gev=174.104,
        Y_u=np.diag([4.5e-6, 2.2e-3, 0.42]).astype(np.complex128),
        Y_d=V_ckm @ np.diag([1.0e-5, 2.0e-4, 5.7e-3]).astype(np.complex128),
        Y_e=np.diag([2.9e-6, 6.0e-4, 1.03e-2]).astype(np.complex128),
        Y_nu=np.array([
            [1e-4, 4e-3, 1.2e-2 * np.exp(0.6j)],
            [3e-3, 2.5e-2, 0.14],
            [8e-3, 6e-2, 0.40],
        ], dtype=np.complex128),
        M_R_gev=np.array([
            [3.0e10, 5.0e10, 1.0e11],
            [5.0e10, 2.0e11, 4.0e11],
            [1.0e11, 4.0e11, 2.0e12],
        ], dtype=np.complex128),
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.zeros((3, 3), dtype=np.complex128),
    )

    two_stage = run_two_stage_coupled_gut_to_ir_rg(
        boundary, chain="PS_422", loop_order=2, points_per_segment=30
    )
    checks, sym_dict = build_unification_proton_bridge_checks(
        two_stage.unification, two_stage.proton_decay
    )
    assert all(c.exact_symbolic_match for c in checks)
    assert not two_stage.coupled_rg.hit_landau_pole
    assert len(two_stage.coupled_rg.thresholds) == 3
    ir_g = (
        two_stage.coupled_rg.final_state.g1,
        two_stage.coupled_rg.final_state.g2,
        two_stage.coupled_rg.final_state.g3,
    )
    print(
        f"\n[PASS] Two-stage PS_422 coupled flow verified: "
        f"M_I={two_stage.unification.m_i_gev:.2e} GeV, M_GUT={two_stage.unification.m_gut_gev:.2e} GeV, "
        f"tau_p={two_stage.proton_decay.tau_e_pi0_yr:.2e} yr, IR g_i=({ir_g[0]:.3f}, {ir_g[1]:.3f}, {ir_g[2]:.3f})"
    )

