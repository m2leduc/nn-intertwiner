from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch

from intertwiner.blackboard_ast import ExprAST, Rat, rat_ast_bounded
from intertwiner.clifford_bridge_proposer import (
    BridgeMorphism,
    CommutingCheck,
    hash_bridge_morphism,
)
from intertwiner.clifford_yukawa_higgs import (
    HiggsBreakingReport,
    analyze_higgs_breaking_pattern,
)
from intertwiner.spin10_yukawa_observables import (
    DifferentiableSpin10MassExtractor,
    GUTTargetBenchmarks,
    NeutrinoOrdering,
    TextureMode,
)
from intertwiner.spin10_yukawa_optimizer import (
    YukawaFitResult,
)

if TYPE_CHECKING:
    from intertwiner.rg_gauge_yukawa_blackboard import UVToIRRoundTripReport

ExtendedArmName = Literal["coset_chain", "higgs_vev", "rg_sindy", "yukawa_fit"]
ConfigGridKey = tuple[TextureMode, NeutrinoOrdering, bool, float]

# =============================================================================
# 1. Acceptance Gates, GUT Boundary Export & BridgeMorphism Serialization
# =============================================================================

@dataclass(frozen=True)
class YukawaAcceptanceGates:
    """Hard verification criteria gating UV BridgeMorphism promotion to SYMBOLIC_PASS."""
    max_chi2_accept: float = 25.0
    require_perturbativity: bool = True
    require_leptogenesis_mr1: bool = True
    require_sub_gut_mr3: bool = True
    require_su3_u1em_unbroken: bool = True
    color_tol: float = 1e-11

@dataclass(frozen=True)
class GUTYukawaBoundaryExport:
    """
    Off-blackboard numerical boundary artifact persisted via LocalArtifactStore
    and linked to the symbolic BridgeMorphism via `bridge_hash`.
    """
    bridge_hash: str
    config_label: str
    v_ew_gev: float
    Y_u: np.ndarray          # (3, 3) dimensionless M_u / v_ew
    Y_d: np.ndarray          # (3, 3) dimensionless M_d / v_ew
    Y_e: np.ndarray          # (3, 3) dimensionless M_e / v_ew
    Y_nu: np.ndarray         # (3, 3) dimensionless M_nu_D / v_ew
    M_R_gev: np.ndarray      # (3, 3) heavy RHN Majorana matrix in GeV
    M_L_gev: np.ndarray      # (3, 3) Type-II triplet Majorana matrix in GeV
    M_nu_light_ev: np.ndarray

    def content_hash(self) -> str:
        v_ew = float(self.v_ew_gev)
        if not math.isfinite(v_ew):
            raise ValueError(f"Non-finite v_ew_gev cannot be content-hashed: {v_ew!r}")
        header = struct.pack("<d", 0.0 if v_ew == 0.0 else v_ew)
        h = hashlib.sha256(b"gut_yukawa_boundary:v2:" + header)
        for arr in (
            self.Y_u,
            self.Y_d,
            self.Y_e,
            self.Y_nu,
            self.M_R_gev,
            self.M_L_gev,
            self.M_nu_light_ev,
        ):
            c = np.ascontiguousarray(arr, dtype="<c16")
            if not np.all(np.isfinite(c)):
                raise ValueError("Non-finite complex matrix entry cannot be content-hashed.")
            re_p = c.real
            im_p = c.imag
            if np.any(re_p == 0.0) or np.any(im_p == 0.0):
                re_c = re_p.copy()
                im_c = im_p.copy()
                re_c[re_c == 0.0] = 0.0
                im_c[im_c == 0.0] = 0.0
                c = np.ascontiguousarray(re_c + 1j * im_c, dtype="<c16")
            h.update(struct.pack("<I", c.ndim))
            for dim_s in c.shape:
                h.update(struct.pack("<Q", dim_s))
            h.update(c.tobytes())
        return h.hexdigest()

@dataclass(frozen=True)
class YukawaBridgePackage:
    bridge: BridgeMorphism
    bridge_hash: str
    higgs_report: HiggsBreakingReport
    boundary_export: GUTYukawaBoundaryExport
    boundary_hash: str
    niche: tuple[Any, ...]
    accepted: bool

@dataclass(frozen=True)
class ShotYukawaRoundResult:
    """Combined UV Yukawa fit + 2-loop UV->M_Z round-trip shooting result."""
    uv_package: YukawaBridgePackage
    fit: YukawaFitResult
    round_trip: UVToIRRoundTripReport
    shooting_iterations_run: int
    chi2_mz_history: tuple[float, ...]
    parent_hashes: tuple[str, ...]
    ood_regime_tag: str

def _rat_ast(
    val: float, *, max_den: int = 10_000, allow_nonfinite: bool = False
) -> ExprAST:
    """Canonical bounded rational AST helper delegating to blackboard_ast.rat_ast_bounded."""
    return rat_ast_bounded(val, max_denom=max_den, allow_nonfinite=allow_nonfinite)

def _normalize_vev_matrix(M: torch.Tensor, min_norm: float = 1e-15) -> torch.Tensor | None:
    norm = float(torch.linalg.norm(M).item())
    if not math.isfinite(norm) or norm < min_norm:
        return None
    return M / norm

def _decompose_scale_separated_vev_matrices(
    extractor: DifferentiableSpin10MassExtractor,
    fit: YukawaFitResult,
) -> list[torch.Tensor]:
    """Separate GUT-scale Delta_R from EW VEVs at unit Frobenius norm for O(1) SVD."""
    dev = extractor.device
    mats: list[torch.Tensor] = []

    v10_t = torch.tensor(fit.v10, dtype=torch.complex128, device=dev)
    if (m10 := _normalize_vev_matrix(extractor._contract_vev_local(v10=v10_t))) is not None:
        mats.append(m10)

    # Prefer pre-separated v126_ew / v126_dr / v126_dl to avoid FP64 cancellation when
    # subtracting O(10^14 GeV) Delta_R from O(10 GeV) EW Sigma_{u,d}.
    if fit.v126_ew is not None or fit.v126_dr is not None or fit.v126_dl is not None:
        for raw_part in (fit.v126_dr, fit.v126_ew, fit.v126_dl):
            if raw_part is None:
                continue
            p_t = torch.tensor(raw_part, dtype=torch.complex128, device=dev)
            if (m_p := _normalize_vev_matrix(extractor._contract_vev_local(v126=p_t))) is not None:
                mats.append(m_p)
    else:
        v126_t = torch.tensor(fit.v126, dtype=torch.complex128, device=dev)
        dr_unit = extractor.v126_DR / torch.linalg.norm(extractor.v126_DR)
        dr_proj = torch.vdot(dr_unit, v126_t) * dr_unit
        dl_unit = extractor.v126_DL / torch.linalg.norm(extractor.v126_DL)
        dl_proj = torch.vdot(dl_unit, v126_t) * dl_unit
        v126_ew = v126_t - dr_proj - dl_proj

        if (m_dr := _normalize_vev_matrix(extractor._contract_vev_local(v126=dr_proj))) is not None:
            mats.append(m_dr)
        if (m_ew := _normalize_vev_matrix(extractor._contract_vev_local(v126=v126_ew))) is not None:
            mats.append(m_ew)
        if fit.config.include_type_ii and float(np.linalg.norm(fit.M_L)) > 1e-18:
            if (m_dl := _normalize_vev_matrix(extractor._contract_vev_local(v126=dl_unit))) is not None:
                mats.append(m_dl)
        elif (m_dl_proj := _normalize_vev_matrix(extractor._contract_vev_local(v126=dl_proj))) is not None:
            mats.append(m_dl_proj)

    if fit.v120 is not None:
        v120_t = torch.tensor(fit.v120, dtype=torch.complex128, device=dev)
        if (m120 := _normalize_vev_matrix(extractor._contract_vev_local(v120=v120_t))) is not None:
            mats.append(m120)

    return mats

def package_yukawa_fit_as_bridge(
    extractor: DifferentiableSpin10MassExtractor,
    fit: YukawaFitResult,
    *,
    target: GUTTargetBenchmarks | None = None,
    gates: YukawaAcceptanceGates | None = None,
    source_hash: str = "uv_spin10_cl10_0",
    u1_y_45: Sequence[Fraction] | None = None,
) -> YukawaBridgePackage:
    """Convert an ordering-aware YukawaFitResult into a canonical BridgeMorphism + boundary."""
    tgt = target or GUTTargetBenchmarks.nufit60(
        fit.config.ordering, weight_pmns_J=fit.config.weight_pmns_J
    )
    g = gates or YukawaAcceptanceGates()
    basis = extractor.basis

    adj_vevs: list[Sequence[Fraction]] = [u1_y_45] if u1_y_45 is not None else []
    vev_mats = _decompose_scale_separated_vev_matrices(extractor, fit)
    stage_slug = fit.config.label.replace("|", "_").replace("=", "")
    higgs_rep = analyze_higgs_breaking_pattern(
        basis,
        stage_name=f"yukawa_{stage_slug}",
        yukawa_vev_matrices=vev_mats,
        adjoint_45_vevs=adj_vevs,
        source_hash=source_hash,
        seed=fit.config.seed,
    )

    viab = fit.viability
    obs = fit.observables_summary
    extra_checks: list[CommutingCheck] = []

    unb_ok = (
        higgs_rep.unbroken_dim == 9
        and higgs_rep.u1_center_dim == 1
        and higgs_rep.is_anomaly_free
        and (not higgs_rep.is_net_chiral)
    )
    if g.require_su3_u1em_unbroken:
        extra_checks.append(
            CommutingCheck(
                source_op="yukawa_unbroken_su3_u1em_gate",
                target_op="dim(h)=9, U1=1, vector_like_16",
                discrepancy_norm=0.0 if unb_ok else float(abs(higgs_rep.unbroken_dim - 9) + abs(higgs_rep.u1_center_dim - 1)),
                exact_symbolic_match=unb_ok,
            )
        )

    color_ok = viab.color_universality_err < g.color_tol
    extra_checks.append(
        CommutingCheck(
            source_op="yukawa_color_universality_gate",
            target_op="max_color |M_q(c) - M_q_bar| < tol",
            discrepancy_norm=0.0 if color_ok else viab.color_universality_err,
            exact_symbolic_match=color_ok,
        )
    )

    pert_ok = (not g.require_perturbativity) or viab.is_perturbative
    max_y_eff = max(viab.max_yukawa_abs, viab.max_yukawa_spec)
    extra_checks.append(
        CommutingCheck(
            source_op="yukawa_perturbativity_gate",
            target_op=f"max|Y_ij|, ||Y||_2 <= {tgt.max_yukawa_entry:.4f}",
            discrepancy_norm=0.0 if pert_ok else max(0.0, max_y_eff - tgt.max_yukawa_entry),
            exact_symbolic_match=pert_ok,
        )
    )

    mr1_ok = (not g.require_leptogenesis_mr1) or viab.leptogenesis_ok
    mr1_def = max(0.0, math.log10(tgt.min_mr1_gev) - math.log10(max(viab.mr1_gev, 1.0)))
    extra_checks.append(
        CommutingCheck(
            source_op="yukawa_leptogenesis_mr1_gate",
            target_op=f"M_R1 >= {tgt.min_mr1_gev:.1e} GeV",
            discrepancy_norm=0.0 if mr1_ok else mr1_def,
            exact_symbolic_match=mr1_ok,
        )
    )

    mr3_ok = (not g.require_sub_gut_mr3) or viab.sub_gut_mr_ok
    mr3_exc = max(0.0, math.log10(max(viab.mr3_gev, 1.0)) - math.log10(tgt.max_mr3_gev))
    extra_checks.append(
        CommutingCheck(
            source_op="yukawa_sub_gut_mr3_gate",
            target_op=f"M_R3 <= {tgt.max_mr3_gev:.1e} GeV",
            discrepancy_norm=0.0 if mr3_ok else mr3_exc,
            exact_symbolic_match=mr3_ok,
        )
    )

    chi2_ok = math.isfinite(fit.chi2_total) and (fit.chi2_total <= g.max_chi2_accept)
    chi2_exc = max(0.0, fit.chi2_total - g.max_chi2_accept) if math.isfinite(fit.chi2_total) else 1e9
    extra_checks.append(
        CommutingCheck(
            source_op="yukawa_chi2_acceptance_gate",
            target_op=f"chi2_total <= {g.max_chi2_accept:.2f}",
            discrepancy_norm=0.0 if chi2_ok else chi2_exc,
            exact_symbolic_match=chi2_ok,
        )
    )

    sym_dict: dict[str, ExprAST] = dict(higgs_rep.bridge.symbol_dictionary)
    mr1_log = math.log10(max(viab.mr1_gev, 1.0)) if math.isfinite(viab.mr1_gev) else float("nan")
    mr3_log = math.log10(max(viab.mr3_gev, 1.0)) if math.isfinite(viab.mr3_gev) else float("nan")
    sym_dict.update({
        "Yukawa_Neutrino_Ordering": Rat(1 if fit.config.ordering == "NO" else -1),
        "Yukawa_Chi2_Total": _rat_ast(fit.chi2_total, max_den=1000, allow_nonfinite=True),
        "Yukawa_Free_Params": Rat(fit.n_free_params),
        "Yukawa_Effective_Params": Rat(fit.n_effective_params),
        "Yukawa_DOF": Rat(fit.dof),
        "Yukawa_Observables": Rat(fit.n_observables),
        "Yukawa_Max_Abs_Coupling": _rat_ast(viab.max_yukawa_abs, max_den=1000, allow_nonfinite=True),
        "Yukawa_TypeII_Fraction": _rat_ast(viab.type_ii_fraction, max_den=1000, allow_nonfinite=True),
        "Yukawa_Log10_MR1_GeV": _rat_ast(mr1_log, max_den=1000, allow_nonfinite=True),
        "Yukawa_Log10_MR3_GeV": _rat_ast(mr3_log, max_den=1000, allow_nonfinite=True),
        "Yukawa_Sum_Mnu_meV": _rat_ast(1e3 * viab.sum_m_nu_ev, max_den=1000, allow_nonfinite=True),
        "Yukawa_M_BetaBeta_meV": _rat_ast(1e3 * obs["m_betabeta_ev"], max_den=1000, allow_nonfinite=True),
        "Yukawa_PMNS_DeltaCP_Deg": _rat_ast(obs["pmns_delta_deg"], max_den=100, allow_nonfinite=True),
        "Yukawa_CKM_J_x1e5": _rat_ast(1e5 * obs["ckm_J"], max_den=1000, allow_nonfinite=True),
    })

    all_checks = list(higgs_rep.bridge.commuting_checks) + extra_checks
    bridge = BridgeMorphism(
        source_hash=source_hash,
        target_hash=f"so10_yukawa_{stage_slug}_dim{higgs_rep.unbroken_dim}",
        morphism_kind="UV_TO_IR_SYMMETRY_BREAKING",
        symbol_dictionary=sym_dict,
        commuting_checks=all_checks,
        validity_constraints=list(higgs_rep.bridge.validity_constraints),
    )
    b_hash = hash_bridge_morphism(bridge)

    v_ew = tgt.v_ew_gev
    boundary = GUTYukawaBoundaryExport(
        bridge_hash=b_hash,
        config_label=fit.config.label,
        v_ew_gev=v_ew,
        Y_u=fit.M_u / v_ew,
        Y_d=fit.M_d / v_ew,
        Y_e=fit.M_e / v_ew,
        Y_nu=fit.M_nu_D / v_ew,
        M_R_gev=fit.M_R,
        M_L_gev=fit.M_L,
        M_nu_light_ev=fit.M_nu_light_ev,
    )

    chi2_tier = (
        "tier_A_sub10"
        if fit.chi2_total <= 10.0
        else ("tier_B_sub25" if fit.chi2_total <= 25.0 else "tier_C_high")
    )
    niche = (
        "yukawa_fit",
        fit.config.mode,
        fit.config.ordering,
        "TypeI+II" if fit.config.include_type_ii else "TypeI",
        "Jcp" if fit.config.weight_pmns_J > 0 else "delta_pred",
        chi2_tier,
    )
    return YukawaBridgePackage(
        bridge=bridge,
        bridge_hash=b_hash,
        higgs_report=higgs_rep,
        boundary_export=boundary,
        boundary_hash=boundary.content_hash(),
        niche=niche,
        accepted=all(c.exact_symbolic_match for c in all_checks),
    )
