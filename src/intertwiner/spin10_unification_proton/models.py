from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np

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
