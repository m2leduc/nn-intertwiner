"""Exact multiplet-derived Weinberg-Hall 1-loop heavy-scalar threshold matching for Spin(10)."""
from __future__ import annotations

import functools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Literal

import numpy as np
from scipy.optimize import linprog

from .models import (
    HYPER_K_10YR_TAU_E_PI0_YR,
    SUPER_K_TAU_E_PI0_YR,
    FactorIrrep,
    IntermediateChain,
    ProductMultiplet,
    su_irrep,
    u1_irrep,
)
from .proton_decay import compute_proton_decay_e_pi0
from .unification import TwoStageUnificationResult, solve_two_stage_unification

HiggsThresholdSector = Literal["minimal_210_126_10_120", "minimal_54_126_10_120"]

# Exact SU(4)_C 20' = (0,2,0) symmetric-traceless 2-tensor of SO(6) ~ SU(4): dim=20, C2=6, T=8.
_SU4_20PRIME = FactorIrrep(20, Fraction(6, 1), Fraction(8, 1))
# Exact SU(3)_C 6 = sym2: dim=6, C2=10/3, T=5/2 (already provided by su_irrep(3, "sym2")).


@dataclass(frozen=True)
class HeavyThresholdSpec:
    """
    Auditable heavy-scalar Weinberg-Hall threshold specification parameterized by
    log-mass ratios ``eta_S = ln(M_S / M_scale)`` bounded by ``|eta_S| <= eta_budget``.

    The gauge-boson reference scales are fixed canonically (``M_GUT == M_(X,Y)``,
    ``M_I == M_(W_R / X_PS)``) so ``eta_budget == 0.0`` reproduces strict zero-threshold
    matching bit-for-bit and ``proton_decay`` uses the unambiguous leptoquark mass ``M_GUT``.
    """

    eta_budget: float = 0.0
    higgs_sector: HiggsThresholdSector = "minimal_210_126_10_120"
    eta_gut_by_multiplet: tuple[tuple[str, float], ...] = field(default_factory=tuple)
    eta_mi_by_multiplet: tuple[tuple[str, float], ...] = field(default_factory=tuple)

    def max_abs_eta_used(self) -> float:
        vals = [abs(v) for _, v in self.eta_gut_by_multiplet] + [
            abs(v) for _, v in self.eta_mi_by_multiplet
        ]
        return max(vals) if vals else 0.0

    def is_within_budget(self, tol: float = 1e-9) -> bool:
        if (not math.isfinite(self.eta_budget)) or self.eta_budget < 0.0:
            return False
        all_vals = [v for _, v in self.eta_gut_by_multiplet] + [
            v for _, v in self.eta_mi_by_multiplet
        ]
        if any(not math.isfinite(v) for v in all_vals):
            return False
        return self.max_abs_eta_used() <= self.eta_budget + tol


_FIELD_KIND_KAPPA: dict[str, Fraction] = {
    "weyl_fermion": Fraction(2, 3),
    "complex_scalar": Fraction(1, 3),
    "real_scalar": Fraction(1, 6),
}


def _multiplet_db1(m: ProductMultiplet) -> tuple[Fraction, ...]:
    """Return exact 1-loop beta-function contribution Delta b_a = kappa_S * T_a^tot(S)."""
    kappa = _FIELD_KIND_KAPPA.get(m.field_kind)
    if kappa is None:
        raise ValueError(f"Unsupported ProductMultiplet.field_kind: {m.field_kind!r}.")
    tot_dim = 1
    for r in m.reps:
        tot_dim *= r.dim
    return tuple(
        kappa * Fraction(m.multiplicity, 1) * Fraction(tot_dim // r.dim, 1) * r.dynkin_t
        for r in m.reps
    )


def _ps_to_lr_branching(
    label: str,
    kind: Literal["complex_scalar", "real_scalar"],
    r4: Literal["singlet", "asym2", "sym2", "adj"],
    r2l: Literal["singlet", "fund", "sym2"],
    r2r: Literal["singlet", "fund", "sym2"],
    mult: int = 1,
) -> list[ProductMultiplet]:
    """Decompose a PS_422 multiplet (SU4, SU2L, SU2R) into LR_3221 (SU3, SU2L, SU2R, U1_BL)."""
    F = Fraction
    su4_map: dict[str, tuple[tuple[str, FactorIrrep, Fraction, int], ...]] = {
        "singlet": (("1_0", su_irrep(3, "singlet"), F(0, 1), 1),),
        "asym2": (("3_-2/3", su_irrep(3, "fund"), F(1, 6), 2),),
        "sym2": (
            ("6_+2/3", su_irrep(3, "sym2"), F(1, 6), 1),
            ("3_-2/3", su_irrep(3, "fund"), F(1, 6), 1),
            ("1_-2", su_irrep(3, "singlet"), F(3, 2), 1),
        ),
        "adj": (
            ("8_0", su_irrep(3, "adj"), F(0, 1), 1),
            ("3_+4/3", su_irrep(3, "fund"), F(2, 3), 2),
            ("1_0", su_irrep(3, "singlet"), F(0, 1), 1),
        ),
    }
    su2_l, su2_r = su_irrep(2, r2l), su_irrep(2, r2r)
    return [
        ProductMultiplet(f"{label}__{tag}", kind, (r3_ir, su2_l, su2_r, u1_irrep(q_sq)), mult * sub_m)
        for tag, r3_ir, q_sq, sub_m in su4_map[r4]
    ]


def list_heavy_gut_scalars(
    chain: IntermediateChain,
    *,
    include_sigma_15_2_2: bool = False,
    higgs_sector: HiggsThresholdSector = "minimal_210_126_10_120",
) -> tuple[ProductMultiplet, ...]:
    """
    Enumerate physical heavy scalar multiplets integrated out at M_GUT (excluding
    light Stage-1 multiplets and eaten SO(10)/G_int Goldstone bosons).
    """
    is_ps = chain in ("PS_422", "PS_422D")
    has_d = chain in ("PS_422D", "LR_3221D")

    if is_ps:
        mults: list[ProductMultiplet] = [
            # 10_H: (1,2,2)_C is light; (6,1,1)_C is heavy
            ProductMultiplet("H10_611", "complex_scalar", (su_irrep(4, "asym2"), su_irrep(2, "singlet"), su_irrep(2, "singlet")), 1),
            # 126bar_H: (10bar,1,3)_C is light; (6,1,1)_C heavy; (10,3,1)_C heavy unless PS_422D; (15,2,2)_C heavy unless sig15
            ProductMultiplet("H126_611", "complex_scalar", (su_irrep(4, "asym2"), su_irrep(2, "singlet"), su_irrep(2, "singlet")), 1),
            # 120_H: orthogonal heavy copies
            ProductMultiplet("H120_122", "complex_scalar", (su_irrep(4, "singlet"), su_irrep(2, "fund"), su_irrep(2, "fund")), 1),
            ProductMultiplet("H120_1522", "complex_scalar", (su_irrep(4, "adj"), su_irrep(2, "fund"), su_irrep(2, "fund")), 1),
            ProductMultiplet("H120_631", "complex_scalar", (su_irrep(4, "asym2"), su_irrep(2, "sym2"), su_irrep(2, "singlet")), 1),
            ProductMultiplet("H120_613", "complex_scalar", (su_irrep(4, "asym2"), su_irrep(2, "singlet"), su_irrep(2, "sym2")), 1),
            ProductMultiplet("H120_1011", "complex_scalar", (su_irrep(4, "sym2"), su_irrep(2, "singlet"), su_irrep(2, "singlet")), 2),
        ]
        if not has_d:
            mults.append(
                ProductMultiplet("H126_1031", "complex_scalar", (su_irrep(4, "sym2"), su_irrep(2, "sym2"), su_irrep(2, "singlet")), 1)
            )
        if not include_sigma_15_2_2:
            mults.append(
                ProductMultiplet("H126_1522", "complex_scalar", (su_irrep(4, "adj"), su_irrep(2, "fund"), su_irrep(2, "fund")), 1)
            )
        if higgs_sector == "minimal_54_126_10_120":
            # 54_H real: (6,2,2)_R eaten by SO(10)/PS_422; (20',1,1)_R and (1,3,3)_R heavy
            mults.extend([
                ProductMultiplet("H54_20p11", "real_scalar", (_SU4_20PRIME, su_irrep(2, "singlet"), su_irrep(2, "singlet")), 1),
                ProductMultiplet("H54_133", "real_scalar", (su_irrep(4, "singlet"), su_irrep(2, "sym2"), su_irrep(2, "sym2")), 1),
            ])
        else:
            # 210_H real: (6,2,2)_R eaten; (15,1,1)_R, (15,3,1)_R, (15,1,3)_R, (10,2,2)_C heavy
            mults.extend([
                ProductMultiplet("H210_1511", "real_scalar", (su_irrep(4, "adj"), su_irrep(2, "singlet"), su_irrep(2, "singlet")), 1),
                ProductMultiplet("H210_1531", "real_scalar", (su_irrep(4, "adj"), su_irrep(2, "sym2"), su_irrep(2, "singlet")), 1),
                ProductMultiplet("H210_1513", "real_scalar", (su_irrep(4, "adj"), su_irrep(2, "singlet"), su_irrep(2, "sym2")), 1),
                ProductMultiplet("H210_1022", "complex_scalar", (su_irrep(4, "sym2"), su_irrep(2, "fund"), su_irrep(2, "fund")), 1),
            ])
        return tuple(mults)

    # LR_3221 / LR_3221D: decompose all heavy SO(10) multiplets into (SU3, SU2L, SU2R, U1_BL),
    # excluding light Phi(1,2,2,0), Delta_R(1,1,3,+1), optional Delta_L(1,3,1,-1), and eaten
    # SO(10)/LR_3221 Goldstones (6,2,2)_R + (3_{+4/3},1,1)_C from 210_H.
    lr_mults: list[ProductMultiplet] = []
    lr_mults.extend(_ps_to_lr_branching("H10_611", "complex_scalar", "asym2", "singlet", "singlet"))
    lr_mults.extend(_ps_to_lr_branching("H126_611", "complex_scalar", "asym2", "singlet", "singlet"))
    lr_mults.extend(_ps_to_lr_branching("H126_1522", "complex_scalar", "adj", "fund", "fund"))
    for sub in _ps_to_lr_branching("H126_1013", "complex_scalar", "sym2", "singlet", "sym2"):
        if not sub.label.endswith("__1_-2"):  # Delta_R(1,1,3,+1) is light in Stage 1
            lr_mults.append(sub)
    for sub in _ps_to_lr_branching("H126_1031", "complex_scalar", "sym2", "sym2", "singlet"):
        if not (has_d and sub.label.endswith("__1_-2")):  # Delta_L light only in LR_3221D
            lr_mults.append(sub)
    lr_mults.extend(_ps_to_lr_branching("H120_122", "complex_scalar", "singlet", "fund", "fund"))
    lr_mults.extend(_ps_to_lr_branching("H120_1522", "complex_scalar", "adj", "fund", "fund"))
    lr_mults.extend(_ps_to_lr_branching("H120_631", "complex_scalar", "asym2", "sym2", "singlet"))
    lr_mults.extend(_ps_to_lr_branching("H120_613", "complex_scalar", "asym2", "singlet", "sym2"))
    lr_mults.extend(_ps_to_lr_branching("H120_1011", "complex_scalar", "sym2", "singlet", "singlet", mult=2))
    # 210_H real: (6,2,2)_R and (3_{+4/3},1,1) + (3bar_{-4/3},1,1) inside (15,1,1)_R are eaten Goldstones
    for sub in _ps_to_lr_branching("H210_1511", "real_scalar", "adj", "singlet", "singlet"):
        if sub.label.endswith("__8_0"):  # color octet survives; 3+3bar eaten; singlet has T=0
            lr_mults.append(sub)
    lr_mults.extend(_ps_to_lr_branching("H210_1531", "real_scalar", "adj", "sym2", "singlet"))
    lr_mults.extend(_ps_to_lr_branching("H210_1513", "real_scalar", "adj", "singlet", "sym2"))
    lr_mults.extend(_ps_to_lr_branching("H210_1022", "complex_scalar", "sym2", "fund", "fund"))
    return tuple(m for m in lr_mults if any(db != 0 for db in _multiplet_db1(m)))


def list_heavy_mi_scalars(
    chain: IntermediateChain,
    *,
    complex_bidoublet: bool = True,
    include_sigma_15_2_2: bool = False,
) -> tuple[ProductMultiplet, ...]:
    """
    Enumerate physical heavy Stage-1 scalars integrated out at M_I -> SM (U1_Y, SU2_L, SU3_C),
    excluding H_SM(1,2,1/2) and eaten G_int/SM Goldstone bosons.
    """
    F = Fraction

    def _sm(
        label: str,
        y_val: Fraction,
        r2: Literal["singlet", "fund", "sym2"],
        r3: Literal["singlet", "fund", "sym2", "adj"],
        mult: int = 1,
    ) -> ProductMultiplet:
        return ProductMultiplet(
            label,
            "complex_scalar",
            (u1_irrep(F(3, 5) * y_val * y_val), su_irrep(2, r2), su_irrep(3, r3)),
            mult,
        )

    out: list[ProductMultiplet] = []
    if complex_bidoublet:
        out.append(_sm("MI_H2_12_1/2", F(1, 2), "fund", "singlet"))

    # Delta_R: (1,1,+2)_C survives in all chains ((1,1,+1)_C and Im(1,1,0) eaten by W_R, Z')
    out.append(_sm("MI_DR_11_2", F(2, 1), "singlet", "singlet"))

    if chain in ("PS_422", "PS_422D"):
        # Remaining physical colored states of Delta_R(10bar, 1, 3)_C after eating (3,1,+2/3)_C
        out.extend([
            _sm("MI_DR_61_2/3", F(2, 3), "singlet", "sym2"),
            _sm("MI_DR_61_-1/3", F(1, 3), "singlet", "sym2"),
            _sm("MI_DR_61_-4/3", F(4, 3), "singlet", "sym2"),
            _sm("MI_DR_31_4/3", F(4, 3), "singlet", "fund"),
            _sm("MI_DR_31_1/3", F(1, 3), "singlet", "fund"),
        ])
        if include_sigma_15_2_2:
            out.extend([
                _sm("MI_Sig_82_1/2", F(1, 2), "fund", "adj", mult=2),
                _sm("MI_Sig_32_7/6", F(7, 6), "fund", "fund", mult=2),
                _sm("MI_Sig_32_1/6", F(1, 6), "fund", "fund", mult=2),
                _sm("MI_Sig_12_1/2", F(1, 2), "fund", "singlet", mult=2),
            ])
        if chain == "PS_422D":
            out.extend([
                _sm("MI_DL_63_1/3", F(1, 3), "sym2", "sym2"),
                _sm("MI_DL_33_-1/3", F(1, 3), "sym2", "fund"),
                _sm("MI_DL_13_-1", F(1, 1), "sym2", "singlet"),
            ])
    elif chain == "LR_3221D":
        out.append(_sm("MI_DL_13_-1", F(1, 1), "sym2", "singlet"))

    return tuple(out)


def compute_weinberg_hall_shifts(
    chain: IntermediateChain,
    spec: HeavyThresholdSpec,
    *,
    complex_bidoublet: bool = True,
    include_sigma_15_2_2: bool = False,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """
    Compute exact 1-loop Weinberg-Hall threshold shifts (delta_alpha_inv_gut, delta_alpha_inv_mi)
    from a validated ``HeavyThresholdSpec``:
        Delta alpha_a^-1(mu_0) = -(1 / (2*pi)) * sum_S Delta b_a^(S) * ln(M_S / mu_0).
    Fails closed if any multiplet name is unknown or exceeds ``spec.eta_budget``.
    """
    if not spec.is_within_budget():
        raise ValueError(
            f"HeavyThresholdSpec violates budget: max |eta_S|={spec.max_abs_eta_used():.4f} "
            f"> eta_budget={spec.eta_budget:.4f}."
        )
    n_gut = 3 if chain in ("PS_422", "PS_422D") else 4
    if spec.eta_budget == 0.0 and not spec.eta_gut_by_multiplet and not spec.eta_mi_by_multiplet:
        return (0.0,) * n_gut, (0.0, 0.0, 0.0)

    gut_mults = {
        m.label: _multiplet_db1(m)
        for m in list_heavy_gut_scalars(
            chain, include_sigma_15_2_2=include_sigma_15_2_2, higgs_sector=spec.higgs_sector
        )
    }
    mi_mults = {
        m.label: _multiplet_db1(m)
        for m in list_heavy_mi_scalars(
            chain, complex_bidoublet=complex_bidoublet, include_sigma_15_2_2=include_sigma_15_2_2
        )
    }

    def _accumulate(
        entries: Sequence[tuple[str, float]],
        table: Mapping[str, tuple[Fraction, ...]],
        n_dim: int,
        scale_name: str,
    ) -> tuple[float, ...]:
        acc = [0.0] * n_dim
        inv_2pi = 1.0 / (2.0 * math.pi)
        for label, eta_val in entries:
            if label not in table:
                raise ValueError(f"Unknown {scale_name} heavy scalar multiplet {label!r} for chain={chain!r}.")
            db_vec = table[label]
            for idx in range(n_dim):
                acc[idx] -= inv_2pi * float(db_vec[idx]) * float(eta_val)
        return tuple(acc)

    ts_gut = _accumulate(spec.eta_gut_by_multiplet, gut_mults, n_gut, "M_GUT")
    ts_mi = _accumulate(spec.eta_mi_by_multiplet, mi_mults, 3, "M_I")
    return ts_gut, ts_mi


@dataclass(frozen=True)
class ThresholdEnvelopeSolution:
    chain: IntermediateChain
    include_sigma_15_2_2: bool
    eta_budget: float
    spec: HeavyThresholdSpec
    threshold_shifts_gut: tuple[float, ...]
    threshold_shifts_mi: tuple[float, ...]
    unification: TwoStageUnificationResult
    log10_tau_p_yr: float
    stage1_mr3_cap_gev: float


@functools.lru_cache(maxsize=64)
def solve_optimal_threshold_envelope(
    chain: IntermediateChain,
    *,
    eta_budget: float = 0.0,
    include_sigma_15_2_2: bool = False,
    complex_bidoublet: bool = True,
    higgs_sector: HiggsThresholdSector = "minimal_210_126_10_120",
    loop_order: Literal[1, 2] = 2,
    g_mz: tuple[float, float, float] = (0.461425, 0.65184, 1.2143),
    min_tau_p_yr: float = SUPER_K_TAU_E_PI0_YR,
    enforce_hyper_k_10yr: bool = False,
) -> ThresholdEnvelopeSolution:
    """
    Solve for the physical heavy-scalar log-mass assignment ``|eta_S| <= eta_budget``
    that maximizes ``log10(M_I)`` (and thus ``M_R3_cap = 0.90*sqrt(4*pi)*v_R``) while
    preserving 2-loop gauge unification and proton lifetime ``tau(p -> e+ pi0) >= tau_min``.

    Returns strict zero-threshold solution when ``eta_budget == 0.0``.
    """
    if (not math.isfinite(eta_budget)) or eta_budget < 0.0:
        raise ValueError(f"eta_budget must be finite and >= 0, got {eta_budget!r}.")
    tau_floor = max(min_tau_p_yr, HYPER_K_10YR_TAU_E_PI0_YR) if enforce_hyper_k_10yr else min_tau_p_yr
    log10_tau_floor = math.log10(max(tau_floor, 1.0)) + 0.08  # +0.08 dex safety margin for Yukawa feedback

    gut_mults = list_heavy_gut_scalars(
        chain, include_sigma_15_2_2=include_sigma_15_2_2, higgs_sector=higgs_sector
    )
    mi_mults = list_heavy_mi_scalars(
        chain, complex_bidoublet=complex_bidoublet, include_sigma_15_2_2=include_sigma_15_2_2
    )
    n_gut = 3 if chain in ("PS_422", "PS_422D") else 4
    n_g_m, n_i_m = len(gut_mults), len(mi_mults)

    def _package(spec_cur: HeavyThresholdSpec) -> ThresholdEnvelopeSolution:
        ts_g, ts_i = compute_weinberg_hall_shifts(
            chain, spec_cur, complex_bidoublet=complex_bidoublet, include_sigma_15_2_2=include_sigma_15_2_2
        )
        unif = solve_two_stage_unification(
            chain=chain, complex_bidoublet=complex_bidoublet,
            include_sigma_15_2_2=include_sigma_15_2_2, g_mz=g_mz, loop_order=loop_order,
            threshold_shifts_gut=ts_g if spec_cur.eta_budget > 0.0 else None,
            threshold_shifts_mi=ts_i if spec_cur.eta_budget > 0.0 else None,
        )
        pd = compute_proton_decay_e_pi0(unif, super_k_bound_yr=min_tau_p_yr)
        if "SU2_R" not in unif.alpha_inv_at_mi_above:
            raise ValueError(
                f"alpha_inv_at_mi_above lacks SU2_R for chain {chain!r}; "
                "refusing to fabricate a default coupling."
            )
        a2r_inv = float(unif.alpha_inv_at_mi_above["SU2_R"])
        if not (math.isfinite(a2r_inv) and a2r_inv > 0.0):
            raise ValueError(f"alpha_inv_at_mi_above['SU2_R'] must be finite and > 0, got {a2r_inv!r}.")
        vr = float(unif.m_i_gev) / max(math.sqrt((4.0 * math.pi) / max(a2r_inv, 1e-6)), 1e-6)
        mr3_cap = 0.90 * math.sqrt(4.0 * math.pi) * vr
        ltau = math.log10(max(pd.tau_e_pi0_yr, 1.0)) if (math.isfinite(pd.tau_e_pi0_yr) and pd.tau_e_pi0_yr > 0.0) else float("nan")
        return ThresholdEnvelopeSolution(
            chain=chain, include_sigma_15_2_2=include_sigma_15_2_2, eta_budget=float(eta_budget),
            spec=spec_cur, threshold_shifts_gut=ts_g, threshold_shifts_mi=ts_i,
            unification=unif, log10_tau_p_yr=ltau, stage1_mr3_cap_gev=mr3_cap,
        )

    zero_spec = HeavyThresholdSpec(eta_budget=0.0, higgs_sector=higgs_sector)
    best = _package(zero_spec)
    if eta_budget == 0.0 or (n_g_m + n_i_m) == 0:
        return best

    # Matrix M maps eta_vec (n_g_m + n_i_m,) -> delta_shifts (n_gut + 3,)
    inv_2pi = 1.0 / (2.0 * math.pi)
    M_mat = np.zeros((n_gut + 3, n_g_m + n_i_m), dtype=np.float64)
    for j, m in enumerate(gut_mults):
        db = _multiplet_db1(m)
        for a in range(n_gut):
            M_mat[a, j] = -inv_2pi * float(db[a])
    for j, m in enumerate(mi_mults):
        db = _multiplet_db1(m)
        for a in range(3):
            M_mat[n_gut + a, n_g_m + j] = -inv_2pi * float(db[a])

    # Sequential linearized LP (4 damped outer iterations around the exact 2-loop Newton point)
    eta_cur = np.zeros(n_g_m + n_i_m, dtype=np.float64)
    cur_sol = best
    eps_j = 0.05
    min_hierarchy_gap_dex = 0.50
    for _ in range(4):
        ts_g0 = list(cur_sol.threshold_shifts_gut)
        ts_i0 = list(cur_sol.threshold_shifts_mi)
        j_mi = np.zeros(n_gut + 3, dtype=np.float64)
        j_mgut = np.zeros(n_gut + 3, dtype=np.float64)
        j_tau = np.zeros(n_gut + 3, dtype=np.float64)
        j_agut = np.zeros(n_gut + 3, dtype=np.float64)
        for k in range(n_gut + 3):
            tg, ti = list(ts_g0), list(ts_i0)
            if k < n_gut:
                tg[k] += eps_j
            else:
                ti[k - n_gut] += eps_j
            up = solve_two_stage_unification(
                chain=chain, complex_bidoublet=complex_bidoublet,
                include_sigma_15_2_2=include_sigma_15_2_2, g_mz=g_mz,
                loop_order=loop_order, threshold_shifts_gut=tg, threshold_shifts_mi=ti,
            )
            if not up.is_hierarchy_physical:
                continue
            pdp = compute_proton_decay_e_pi0(up, super_k_bound_yr=min_tau_p_yr)
            ltau_p = math.log10(max(pdp.tau_e_pi0_yr, 1.0))
            j_mi[k] = (up.log10_m_i_gev - cur_sol.unification.log10_m_i_gev) / eps_j
            j_mgut[k] = (up.log10_m_gut_gev - cur_sol.unification.log10_m_gut_gev) / eps_j
            j_tau[k] = (ltau_p - cur_sol.log10_tau_p_yr) / eps_j
            j_agut[k] = (up.alpha_gut_inv - cur_sol.unification.alpha_gut_inv) / eps_j

        g_mi = j_mi @ M_mat
        g_mgut = j_mgut @ M_mat
        g_tau = j_tau @ M_mat
        g_agut = j_agut @ M_mat
        # Maximize g_mi . (eta - eta_cur) subject to:
        #   tau_cur + g_tau . (eta - eta_cur) >= log10_tau_floor
        #   agut_cur + g_agut . (eta - eta_cur) >= 12.0 (perturbative alpha_GUT <= 1/12)
        #   (log10_mgut - log10_mi) + (g_mgut - g_mi) . (eta - eta_cur) >= min_hierarchy_gap_dex
        #   -eta_budget <= eta_j <= +eta_budget
        cur_gap = cur_sol.unification.log10_m_gut_gev - cur_sol.unification.log10_m_i_gev
        A_ub = np.vstack([-g_tau, -g_agut, g_mi - g_mgut])
        b_ub = np.array([
            (cur_sol.log10_tau_p_yr - log10_tau_floor) - float(g_tau @ eta_cur),
            (cur_sol.unification.alpha_gut_inv - 12.0) - float(g_agut @ eta_cur),
            (cur_gap - min_hierarchy_gap_dex) + float((g_mi - g_mgut) @ eta_cur),
        ], dtype=np.float64)
        res = linprog(
            c=-g_mi,
            A_ub=A_ub,
            b_ub=b_ub,
            bounds=[(-eta_budget, eta_budget)] * (n_g_m + n_i_m),
            method="highs",
        )
        if not res.success or res.x is None:
            break
        eta_target = np.clip(res.x, -eta_budget, eta_budget)
        improved = False
        for alpha in (1.0, 0.5, 0.25, 0.125):
            eta_try = (1.0 - alpha) * eta_cur + alpha * eta_target
            cand_spec = HeavyThresholdSpec(
                eta_budget=float(eta_budget),
                higgs_sector=higgs_sector,
                eta_gut_by_multiplet=tuple((m.label, float(eta_try[j])) for j, m in enumerate(gut_mults)),
                eta_mi_by_multiplet=tuple((m.label, float(eta_try[n_g_m + j])) for j, m in enumerate(mi_mults)),
            )
            cand_sol = _package(cand_spec)
            if (
                cand_sol.unification.is_hierarchy_physical
                and (cand_sol.unification.log10_m_gut_gev - cand_sol.unification.log10_m_i_gev) >= min_hierarchy_gap_dex - 0.05
                and math.isfinite(cand_sol.log10_tau_p_yr)
                and cand_sol.log10_tau_p_yr >= math.log10(max(tau_floor, 1.0))
                and cand_sol.unification.log10_m_i_gev >= cur_sol.unification.log10_m_i_gev - 1e-6
            ):
                eta_cur = eta_try
                cur_sol = cand_sol
                if cand_sol.unification.log10_m_i_gev > best.unification.log10_m_i_gev:
                    best = cand_sol
                improved = True
                break
        if not improved:
            break

    return best


__all__ = [
    "HeavyThresholdSpec",
    "HiggsThresholdSector",
    "ThresholdEnvelopeSolution",
    "compute_weinberg_hall_shifts",
    "list_heavy_gut_scalars",
    "list_heavy_mi_scalars",
    "solve_optimal_threshold_envelope",
]
