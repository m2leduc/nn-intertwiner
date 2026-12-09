from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import itertools
import json
import logging
import math
import struct
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch

from intertwiner.blackboard_ast import ExprAST, Rat, rat_ast_bounded
from intertwiner.blackboard_controller import (
    ArmStats,
    BlackboardArtifactRow,
    BlackboardStore,
    ControllerRoundSummary,
    CounterexampleRow,
    InMemoryBlackboardStore,
    OuterSearchController,
    PostgresBlackboardStore,
    RepairTicket,
)
from intertwiner.blackboard_worker import (
    GateEvaluationResult,
    VerificationGateDispatcher,
)
from intertwiner.clifford_bridge_proposer import (
    BridgeMorphism,
    CommutingCheck,
    hash_bridge_morphism,
)
from intertwiner.clifford_yukawa_higgs import (
    HiggsBreakingReport,
    Spin10YukawaBasis,
    analyze_higgs_breaking_pattern,
)
from intertwiner.spin10_yukawa_observables import (
    DifferentiableSpin10MassExtractor,
    GUTTargetBenchmarks,
    NeutrinoOrdering,
    TextureMode,
)
from intertwiner.spin10_yukawa_optimizer import (
    OptimizerConfig,
    YukawaFitResult,
    optimize_spin10_yukawa_texture,
)

if TYPE_CHECKING:
    from intertwiner.off_blackboard_store import BlobRecord, LocalArtifactStore
    from intertwiner.rg_gauge_yukawa_blackboard import UVToIRRoundTripReport

logger = logging.getLogger(__name__)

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

# =============================================================================
# 2. Granular Yukawa + Coupled-RG Verification-Gate Dispatcher
# =============================================================================

_YUKAWA_OP_TO_VIOLATION: dict[str, str] = {
    # UV Spin(10) Yukawa gates
    "yukawa_perturbativity_gate": "NON_PERTURBATIVE_YUKAWA",
    "yukawa_leptogenesis_mr1_gate": "LEPTOGENESIS_SCALE_TOO_LOW",
    "yukawa_sub_gut_mr3_gate": "SUB_GUT_MR_EXCEEDED",
    "yukawa_chi2_acceptance_gate": "HIGH_CHI2_FIT",
    "yukawa_unbroken_su3_u1em_gate": "UNBROKEN_LITTLE_GROUP_MISMATCH",
    "yukawa_color_universality_gate": "COLOR_UNIVERSALITY_VIOLATED",
    # IR 2-loop RG round-trip gates
    "coupled_rg_no_landau_pole": "RG_LANDAU_POLE_HIT",
    "coupled_rg_rhn_threshold_continuity": "RG_THRESHOLD_DISCONTINUITY",
    "coupled_rg_neutrino_ordering_sign": "RG_ORDERING_SIGN_FLIP",
    "coupled_rg_higgs_stability_bound": "RG_HIGGS_INSTABILITY",
    "coupled_rg_mz_chi2_gate": "RG_MZ_CHI2_TOO_HIGH",
    # Two-stage Spin(10) gauge unification & d=6 proton decay gates
    "unification_two_stage_convergence": "UNIFICATION_NON_CONVERGENT",
    "unification_sub_planck_hierarchy": "UNIFICATION_UNPHYSICAL_HIERARCHY",
    "proton_decay_super_k_gate": "PROTON_DECAY_SUPER_K_EXCLUDED",
    "proton_decay_hyper_k_gate": "PROTON_DECAY_HYPER_K_EXCLUDED",
    # Flavored leptogenesis & neutrino cosmology / 0nu2beta gates
    "leptogenesis_eta_b_sign_gate": "LEPTOGENESIS_WRONG_BARYON_SIGN",
    "leptogenesis_eta_b_magnitude_gate": "LEPTOGENESIS_INSUFFICIENT_ETA_B",
    "cosmo_desi_sum_mnu_gate": "COSMO_DESI_SUM_MNU_EXCEEDED",
    "cosmo_planck_sum_mnu_gate": "COSMO_PLANCK_SUM_MNU_EXCEEDED",
    "cosmo_kamland_zen_mbb_gate": "COSMO_KAMLAND_ZEN_MBB_EXCLUDED",
    "cosmo_legend_200_mbb_gate": "COSMO_LEGEND_200_MBB_EXCLUDED",
}

class YukawaAwareGateDispatcher(VerificationGateDispatcher):
    """Maps UV Yukawa and IR coupled-RG BridgeMorphism checks to granular violation codes."""

    def _verify_bridge_morphism(
        self,
        target_hash: str,
        payload: dict[str, Any],
        *,
        parents: Sequence[dict[str, Any]] = (),
    ) -> GateEvaluationResult:
        res = super()._verify_bridge_morphism(target_hash, payload, parents=parents)
        if res.verdict != "FAIL" or res.counterexample_witness is None:
            return res

        failures = res.counterexample_witness.get("failures", [])
        mapped_failures: list[dict[str, Any]] = []
        primary_violation: str | None = None

        for f in failures:
            f_copy = dict(f)
            src_op = f_copy.get("source_op")
            if isinstance(src_op, str) and src_op in _YUKAWA_OP_TO_VIOLATION:
                f_copy["violation"] = _YUKAWA_OP_TO_VIOLATION[src_op]
                if primary_violation is None:
                    primary_violation = f_copy["violation"]
            mapped_failures.append(f_copy)

        if primary_violation is None:
            return res

        witness = dict(res.counterexample_witness)
        witness["violation"] = primary_violation
        witness["failures"] = mapped_failures
        return GateEvaluationResult(
            target_hash=res.target_hash,
            verifier_engine=res.verifier_engine,
            verdict=res.verdict,
            granted_state=res.granted_state,
            checked_axioms=res.checked_axioms + ["YUKAWA_AND_RG_VIABILITY_GATES"],
            proof_or_log_hash=res.proof_or_log_hash,
            counterexample_witness=witness,
            elapsed_ms=res.elapsed_ms,
            derived_exprs=res.derived_exprs,
        )

# =============================================================================
# 3. 16-Config NO/IO Proposal Addon With Automatic 2-Loop UV->IR Target Shooting
# =============================================================================

@dataclass
class YukawaAdaptiveHyperparams:
    """Adaptive optimizer, UV-IR shooting, and gate parameters refined by counterexamples."""
    batch_size: int = 32
    adam_steps: int = 400
    adam_lr: float = 2.5e-2
    top_k_polish: int = 3
    lbfgs_steps: int = 60
    basin_hops: int = 2
    reg_weight: float = 10.0
    max_chi2_accept: float = 25.0
    yukawa_safety_margin: float = 0.0
    # 2-loop UV-to-IR target shooting & two-stage unification settings
    shooting_rounds: int = 2
    shooting_damping: float = 0.6
    rg_loop_order: Literal[1, 2] = 2
    rg_points_per_segment: int = 40
    intermediate_chain: Literal["PS_422", "PS_422D", "LR_3221", "LR_3221D"] | None = "PS_422"
    enforce_hyper_k_10yr: bool = False
    g_gut: tuple[float, float, float] = (0.58071, 0.52302, 0.52400)
    lam_gut: float = 0.04
    max_mz_chi2_accept: float = 35.0
    min_higgs_lambda_bound: float = -0.05
    # Flavored leptogenesis & neutrino cosmology / 0nu2beta gate settings
    enforce_leptogenesis: bool = True
    sum_mnu_policy: Literal["desi_dr2_lcdm", "desi_dr2_lensing", "planck_2018", "desi_dr2_w0wa"] = "desi_dr2_lcdm"
    sum_mnu_policy_io: Literal["desi_dr2_lcdm", "desi_dr2_lensing", "planck_2018", "desi_dr2_w0wa"] = "planck_2018"
    enforce_kamland_zen_strict: bool = False
    eta_b_min_ratio: float = 0.25
    eta_b_max_ratio: float = 4.0

class YukawaProposalAddon:
    """
    Sweeps all 16 Spin(10) configurations:
      (M1_10_126, M3_10_126_120_scpv) x (NO, IO) x (Type-I, Type-I+II) x (delta_pred, Jcp=1)
    and runs automatic 2-loop UV-to-IR target shooting with two-stage Spin(10)
    unification and proton-decay gating per configuration.
    """

    def __init__(
        self,
        *,
        hyperparams: YukawaAdaptiveHyperparams | None = None,
        ckpt_root_dir: str | Path | None = None,
        seed: int = 42,
        device: torch.device | None = None,
    ) -> None:
        self._base_hp = hyperparams or YukawaAdaptiveHyperparams()
        self.hp_by_config: dict[ConfigGridKey, YukawaAdaptiveHyperparams] = {}
        self._last_config_key: ConfigGridKey | None = None
        self.ckpt_root_dir = Path(ckpt_root_dir) if ckpt_root_dir is not None else None
        self.seed = seed
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._basis: Spin10YukawaBasis | None = None
        self._extractor: DifferentiableSpin10MassExtractor | None = None
        self._last_flow_version_tag: str | None = None

        # Full 16-configuration NO/IO sweep grid (interleave NO and IO from the first pulls)
        modes_grid: tuple[TextureMode, ...] = ("M1_10_126", "M3_10_126_120_scpv")
        ords_grid: tuple[NeutrinoOrdering, ...] = ("NO", "IO")
        self._grid: list[ConfigGridKey] = [
            (mode, ordering, use_t2, w_cp)
            for use_t2, w_cp, mode, ordering in itertools.product(
                (False, True),
                (0.0, 1.0),
                modes_grid,
                ords_grid,
            )
        ]
        self._cursor = 0

        # Per-configuration refined GUT targets persisted across shooting iterations
        self.targets_by_config: dict[ConfigGridKey, GUTTargetBenchmarks] = {}
        self.config_by_hash: dict[str, OptimizerConfig] = {}
        self.last_boundary_exports: dict[str, GUTYukawaBoundaryExport] = {}

    @property
    def hp(self) -> YukawaAdaptiveHyperparams:
        """Return hyperparameters for the most recently active configuration (or base template)."""
        if self._last_config_key is not None and self._last_config_key in self.hp_by_config:
            return self.hp_by_config[self._last_config_key]
        return self._base_hp

    def get_config_hp(self, key: ConfigGridKey) -> YukawaAdaptiveHyperparams:
        """Return isolated per-configuration hyperparameters (never mutating other configs)."""
        if key not in self.hp_by_config:
            self.hp_by_config[key] = dataclasses.replace(self._base_hp)
        return self.hp_by_config[key]

    def _ensure_engine(self) -> DifferentiableSpin10MassExtractor:
        if self._extractor is None:
            self._basis = Spin10YukawaBasis(device=self.device)
            self._extractor = DifferentiableSpin10MassExtractor(self._basis).to(self.device)
        return self._extractor

    def _get_or_init_target(self, key: ConfigGridKey) -> GUTTargetBenchmarks:
        mode, ordering, use_t2, w_cp = key
        cfg_hp = self.get_config_hp(key)
        if key not in self.targets_by_config:
            self.targets_by_config[key] = GUTTargetBenchmarks.nufit60(
                ordering,
                weight_pmns_J=w_cp,
                max_yukawa_entry=max(1.5, math.sqrt(4.0 * math.pi) - cfg_hp.yukawa_safety_margin),
            )
        # Always sync current per-config perturbativity safety margin
        cur = self.targets_by_config[key]
        return dataclasses.replace(
            cur,
            weight_pmns_J=w_cp,
            max_yukawa_entry=max(1.5, math.sqrt(4.0 * math.pi) - cfg_hp.yukawa_safety_margin),
        )

    def build_config_for_round(
        self, *, repair: RepairTicket | None = None
    ) -> tuple[OptimizerConfig, ConfigGridKey, YukawaAcceptanceGates]:
        """
        Select next 16-grid configuration or apply deterministic counterexample repair.
        Repairs mutate ONLY the isolated per-config hyperparameters for the failed
        hypothesis and never silently flip physical hypotheses (TypeI/II, M1/M3, NO/IO).
        """
        if repair is not None:
            prev_cfg = self.config_by_hash.get(repair.failed_hash)
            fallback_mode, fallback_ord, fallback_t2, fallback_wcp = self._grid[
                self._cursor % len(self._grid)
            ]
            hint = repair.patch_hint
            if prev_cfg is not None:
                mode: TextureMode = prev_cfg.mode
                ordering: NeutrinoOrdering = prev_cfg.ordering
                use_t2 = prev_cfg.include_type_ii
                w_cp = prev_cfg.weight_pmns_J
            else:
                raw_m = hint.get("mode")
                mode = raw_m if raw_m in ("M1_10_126", "M3_10_126_120_scpv", "full_10_126_120") else fallback_mode
                raw_o = hint.get("ordering")
                ordering = raw_o if raw_o in ("NO", "IO") else fallback_ord
                use_t2 = bool(hint["include_type_ii"]) if "include_type_ii" in hint else fallback_t2
                w_cp = float(hint["weight_pmns_J"]) if "weight_pmns_J" in hint else fallback_wcp
            key: ConfigGridKey = (mode, ordering, use_t2, w_cp)
            cfg_hp = self.get_config_hp(key)
            code = repair.violation_code

            if code in {"NON_PERTURBATIVE_YUKAWA", "RG_LANDAU_POLE_HIT"}:
                cfg_hp.reg_weight = min(200.0, cfg_hp.reg_weight * 2.5)
                cfg_hp.adam_lr = max(5e-3, cfg_hp.adam_lr * 0.7)
                cfg_hp.yukawa_safety_margin = min(0.6, cfg_hp.yukawa_safety_margin + 0.15)
            elif code == "RG_HIGGS_INSTABILITY":
                cfg_hp.lam_gut = min(0.30, cfg_hp.lam_gut + 0.03)
            elif code in {"LEPTOGENESIS_SCALE_TOO_LOW", "SUB_GUT_MR_EXCEEDED"}:
                cfg_hp.reg_weight = min(200.0, cfg_hp.reg_weight * 2.0)
                cfg_hp.basin_hops = min(5, cfg_hp.basin_hops + 1)
            elif code in {"HIGH_CHI2_FIT", "RG_MZ_CHI2_TOO_HIGH", "RG_ORDERING_SIGN_FLIP"}:
                cfg_hp.adam_steps = min(1200, int(cfg_hp.adam_steps * 1.35))
                cfg_hp.lbfgs_steps = min(140, int(cfg_hp.lbfgs_steps * 1.35))
                cfg_hp.shooting_rounds = min(4, cfg_hp.shooting_rounds + 1)
            elif code in {
                "COSMO_DESI_SUM_MNU_EXCEEDED",
                "COSMO_PLANCK_SUM_MNU_EXCEEDED",
                "COSMO_KAMLAND_ZEN_MBB_EXCLUDED",
                "COSMO_LEGEND_200_MBB_EXCLUDED",
            }:
                cfg_hp.basin_hops = min(5, cfg_hp.basin_hops + 1)
                cfg_hp.batch_size = min(128, int(cfg_hp.batch_size * 1.5))
            elif code in {"LEPTOGENESIS_WRONG_BARYON_SIGN", "LEPTOGENESIS_INSUFFICIENT_ETA_B"}:
                cfg_hp.basin_hops = min(5, cfg_hp.basin_hops + 1)
                cfg_hp.batch_size = min(128, int(cfg_hp.batch_size * 1.5))
            elif code in {
                "PROTON_DECAY_SUPER_K_EXCLUDED",
                "PROTON_DECAY_HYPER_K_EXCLUDED",
                "UNIFICATION_NON_CONVERGENT",
                "UNIFICATION_UNPHYSICAL_HIERARCHY",
            }:
                # Escalate PS_422 -> LR_3221 when Hyper-K excludes PS_422 (higher M_GUT / tau_p)
                if code == "PROTON_DECAY_HYPER_K_EXCLUDED" and cfg_hp.intermediate_chain == "PS_422":
                    cfg_hp.intermediate_chain = "LR_3221"
                elif cfg_hp.intermediate_chain != "PS_422":
                    cfg_hp.intermediate_chain = "PS_422"
                else:
                    cfg_hp.intermediate_chain = "LR_3221"
        else:
            mode, ordering, use_t2, w_cp = self._grid[self._cursor % len(self._grid)]
            key = (mode, ordering, use_t2, w_cp)
            cfg_hp = self.get_config_hp(key)

        self._cursor += 1
        self._last_config_key = key
        cfg = OptimizerConfig(
            mode=mode,
            ordering=ordering,
            include_type_ii=use_t2,
            weight_pmns_J=w_cp,
            batch_size=cfg_hp.batch_size,
            adam_steps=cfg_hp.adam_steps,
            adam_lr=cfg_hp.adam_lr,
            top_k_polish=cfg_hp.top_k_polish,
            lbfgs_steps=cfg_hp.lbfgs_steps,
            basin_hops=cfg_hp.basin_hops,
            reg_weight=cfg_hp.reg_weight,
            seed=self.seed + 53 * self._cursor,
        )
        gates = YukawaAcceptanceGates(max_chi2_accept=cfg_hp.max_chi2_accept)
        return cfg, key, gates

    def propose_with_shooting(
        self,
        verified_parents: Sequence[BlackboardArtifactRow],
        refuted_hashes: set[str],
        *,
        repair: RepairTicket | None = None,
    ) -> ShotYukawaRoundResult:
        """
        Execute a self-consistent UV <-> IR shooting sequence:
          For s = 1 .. hp.shooting_rounds:
            1. Fit Spin(10) Yukawa texture at M_GUT against targets_by_config[key].
            2. Package scale-separated UV BridgeMorphism + GUTYukawaBoundaryExport.
            3. Run 2-loop coupled SM + nuSM RG down to M_Z with sequential M_R decoupling.
            4. Score true M_Z PDG + NuFIT 6.0 (NO or IO) chi2 and refine GUT targets.
        Returns the lowest-chi2_MZ viable iteration across the shooting pass.
        """
        # Lazy imports keep module graph acyclic with rg_gauge_yukawa_blackboard.py
        from intertwiner.rg_gauge_yukawa_blackboard import (
            refine_gut_targets_from_ir,
            verify_gut_boundary_at_mz,
        )
        from intertwiner.spin10_leptogenesis_cosmo import (
            LeptogenesisCosmoGateConfig,
            evaluate_leptogenesis_and_cosmo,
        )

        extractor = self._ensure_engine()
        cfg, key, gates = self.build_config_for_round(repair=repair)
        cfg_hp = self.get_config_hp(key)

        alg_parents = [
            p.canonical_hash
            for p in verified_parents
            if p.artifact_kind in ("ALGEBRAIC_SPEC", "SYMMETRY_CHAIN")
            and p.canonical_hash not in refuted_hashes
        ]
        src_hash = alg_parents[0] if alg_parents else "uv_spin10_cl10_0"
        parent_hashes = (src_hash,) if alg_parents else ()

        n_shoot = max(1, cfg_hp.shooting_rounds)
        cur_target = self._get_or_init_target(key)

        best_tuple: tuple[YukawaBridgePackage, YukawaFitResult, Any] | None = None
        best_score = (9, float("inf"))
        chi2_mz_hist: list[float] = []

        # Optionally load latest trained ConditionalYukawaFlowPrior for warm-starting
        flow_prior = None
        self._last_flow_version_tag = None
        if self.ckpt_root_dir is not None and self.ckpt_root_dir.exists():
            from intertwiner.training_generators_base import (
                CheckpointIntegrityError,
                ContentAddressedCheckpointStore,
            )

            try:
                from intertwiner.clifford_yukawa_generator import (
                    CONDITION_DIM,
                    ConditionalYukawaFlowPrior,
                    TextureParameterCodec,
                )

                t_tag = "t2" if cfg.include_type_ii else "t1"
                fam_name = f"yukawa_flow_{cfg.mode}_{t_tag}"
                cstore = ContentAddressedCheckpointStore(self.ckpt_root_dir)
                latest_h = cstore.get_latest_hash(fam_name)
                if latest_h is not None:
                    codec = TextureParameterCodec(
                        extractor, mode=cfg.mode, include_type_ii=cfg.include_type_ii
                    )
                    meta = cstore.load_metadata(latest_h)
                    arch = meta.get("arch_config", {})
                    ckpt_theta_dim = int(arch.get("theta_dim", codec.dim))
                    if ckpt_theta_dim != codec.dim:
                        logger.warning(
                            "Skipping flow prior %s: theta_dim=%d != codec.dim=%d.",
                            latest_h[:12],
                            ckpt_theta_dim,
                            codec.dim,
                        )
                    else:
                        flow_prior = ConditionalYukawaFlowPrior(
                            theta_dim=ckpt_theta_dim,
                            cond_dim=int(arch.get("cond_dim", CONDITION_DIM)),
                            hidden_dim=int(arch.get("hidden_dim", 96)),
                            n_layers=int(arch.get("n_layers", 6)),
                        )
                        man = cstore.load_into(flow_prior, latest_h, device=self.device, verify_hash=True)
                        self._last_flow_version_tag = man.model_version_tag
            except CheckpointIntegrityError:
                raise
            except (OSError, json.JSONDecodeError, KeyError, RuntimeError) as exc:
                if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
                    raise
                logger.warning("Skipping optional flow prior warm-start: %s", exc)
                flow_prior = None
                self._last_flow_version_tag = None

        for s_idx in range(n_shoot):
            iter_cfg = dataclasses.replace(cfg, seed=cfg.seed + 13 * s_idx)
            fit = optimize_spin10_yukawa_texture(
                extractor, iter_cfg, base_target=cur_target, flow_prior=flow_prior
            )
            pkg = package_yukawa_fit_as_bridge(
                extractor,
                fit,
                target=cur_target,
                gates=gates,
                source_hash=src_hash,
            )
            rt = verify_gut_boundary_at_mz(
                pkg.boundary_export,
                ordering=iter_cfg.ordering,
                g_gut=cfg_hp.g_gut,
                lam_gut=cfg_hp.lam_gut,
                loop_order=cfg_hp.rg_loop_order,
                points_per_segment=cfg_hp.rg_points_per_segment,
                jet_subset="full_flavor_invariants",
                max_mz_chi2_accept=cfg_hp.max_mz_chi2_accept,
                min_higgs_lambda_bound=cfg_hp.min_higgs_lambda_bound,
                intermediate_chain=cfg_hp.intermediate_chain,
                enforce_hyper_k_10yr=cfg_hp.enforce_hyper_k_10yr,
            )
            lc_cfg = LeptogenesisCosmoGateConfig(
                enforce_leptogenesis_sign=cfg_hp.enforce_leptogenesis,
                enforce_leptogenesis_magnitude=cfg_hp.enforce_leptogenesis,
                eta_b_min_ratio=cfg_hp.eta_b_min_ratio,
                eta_b_max_ratio=cfg_hp.eta_b_max_ratio,
                sum_mnu_policy=(
                    cfg_hp.sum_mnu_policy_io
                    if iter_cfg.ordering == "IO"
                    else cfg_hp.sum_mnu_policy
                ),
                enforce_kamland_zen_strict=cfg_hp.enforce_kamland_zen_strict,
            )
            if not rt.rg_result.hit_landau_pole:
                _, _, lc_checks, lc_syms = evaluate_leptogenesis_and_cosmo(
                    pkg.boundary_export,
                    rg_result=rt.rg_result,
                    ordering=iter_cfg.ordering,
                    gate_cfg=lc_cfg,
                )
                merged_bridge = rt.bridge.model_copy(update={
                    "commuting_checks": list(rt.bridge.commuting_checks) + lc_checks,
                    "symbol_dictionary": {**rt.bridge.symbol_dictionary, **lc_syms},
                })
                rt = dataclasses.replace(
                    rt,
                    bridge=merged_bridge,
                    bridge_hash=hash_bridge_morphism(merged_bridge),
                    accepted=(rt.accepted and all(c.exact_symbolic_match for c in lc_checks)),
                )
            chi2_mz_hist.append(rt.chi2_mz_total)

            # Rank by (UV+IR acceptance, finite non-Landau, lowest M_Z chi2)
            rank_tier = 0 if (pkg.accepted and rt.accepted) else (1 if not rt.rg_result.hit_landau_pole else 2)
            score = (rank_tier, rt.chi2_mz_total if math.isfinite(rt.chi2_mz_total) else 1e30)
            if score < best_score or best_tuple is None:
                best_score = score
                best_tuple = (pkg, fit, rt)

            # Stop early if Landau pole hit or already tightly converged at M_Z
            if rt.rg_result.hit_landau_pole:
                break
            if pkg.accepted and rt.accepted and rt.chi2_mz_total <= 0.5 * cfg_hp.max_mz_chi2_accept:
                break

            # Shooting update: refine GUT targets using exact 2-loop UV->IR running factors
            if s_idx + 1 < n_shoot:
                cur_target = refine_gut_targets_from_ir(
                    cur_target,
                    pkg.boundary_export,
                    rt,
                    damping=cfg_hp.shooting_damping,
                )
                self.targets_by_config[key] = cur_target

        assert best_tuple is not None
        best_pkg, best_fit, best_rt = best_tuple

        tag = f"yukawa_{best_fit.config.label.replace('|', '_')}_shoot{len(chi2_mz_hist)}"
        if repair is not None:
            tag = f"repair_{repair.violation_code.lower()}_{tag}"

        return ShotYukawaRoundResult(
            uv_package=best_pkg,
            fit=best_fit,
            round_trip=best_rt,
            shooting_iterations_run=len(chi2_mz_hist),
            chi2_mz_history=tuple(chi2_mz_hist),
            parent_hashes=parent_hashes,
            ood_regime_tag=tag,
        )

# =============================================================================
# 4. 4-Arm YukawaOuterSearchController (16 NO/IO + Blob Store + 2-Loop Shooting)
# =============================================================================

class YukawaOuterSearchController(OuterSearchController):
    """
    4-arm outer search controller unifying:
      - All 16 Spin(10) (M1/M3 x NO/IO x Type-I/Type-I+II x delta_pred/Jcp) configs
      - Automatic 2-loop UV-to-IR target shooting & RG_FLOW_LIFT BridgeMorphism emission
      - Content-addressed LocalArtifactStore persistence (GUT boundary, RG states, Jets)
      - Automatic PostgreSQL artifact_blobs/artifact_blob_links registration when DSN active
    """

    def __init__(
        self,
        store: BlackboardStore,
        *,
        blob_store: LocalArtifactStore | None = None,
        blob_root_dir: str | Path | None = None,
        ckpt_root_dir: str | Path | None = None,
        pg_dsn: str | None = None,
        yukawa_hyperparams: YukawaAdaptiveHyperparams | None = None,
        exploration_c: float = 1.35,
        seed: int = 42,
        device: torch.device | None = None,
    ) -> None:
        super().__init__(store, exploration_c=exploration_c, seed=seed, device=device)
        self.memory.arms["yukawa_fit"] = ArmStats()  # type: ignore[index]
        self.ckpt_root_dir = Path(ckpt_root_dir) if ckpt_root_dir is not None else None
        self.yukawa_addon = YukawaProposalAddon(
            hyperparams=yukawa_hyperparams,
            ckpt_root_dir=self.ckpt_root_dir,
            seed=seed,
            device=device,
        )

        # Auto-resolve PostgreSQL DSN from PostgresBlackboardStore when not passed explicitly
        if pg_dsn is None and isinstance(store, PostgresBlackboardStore):
            pg_dsn = store.dsn
        self.pg_dsn = pg_dsn

        if blob_store is not None:
            self.blob_store: LocalArtifactStore | None = blob_store
        elif blob_root_dir is not None:
            from intertwiner.off_blackboard_store import LocalArtifactStore

            self.blob_store = LocalArtifactStore(blob_root_dir)
        else:
            self.blob_store = None

        # Tracks (artifact_hash -> [(link_role, blob_hash)]) for inspection & offline tests
        self.blob_links: dict[str, list[tuple[str, str]]] = {}
        self._pending_round_signals: tuple[list[BlackboardArtifactRow], int, int] | None = None
        self._pending_round_selection: tuple[Any, RepairTicket | None] | None = None
        self._pending_yukawa_niches: dict[str, tuple[Any, ...]] = {}

    def _compile_repair_ticket(
        self, fb: CounterexampleRow, failed_row: BlackboardArtifactRow | None
    ) -> RepairTicket | None:
        code = fb.violation_code
        yukawa_rg_codes = set(_YUKAWA_OP_TO_VIOLATION.values())

        if code not in yukawa_rg_codes:
            for f in fb.witness.get("failures", []):
                src_op = f.get("source_op")
                if isinstance(src_op, str) and src_op in _YUKAWA_OP_TO_VIOLATION:
                    code = _YUKAWA_OP_TO_VIOLATION[src_op]
                    break

        if code in yukawa_rg_codes:
            patch_hint: dict[str, Any] = {"witness": fb.witness}
            if failed_row is not None:
                tag_u = f"{failed_row.ood_regime_tag}".upper()
                if "M3_10_126_120_SCPV" in tag_u:
                    patch_hint["mode"] = "M3_10_126_120_scpv"
                elif "FULL_10_126_120" in tag_u:
                    patch_hint["mode"] = "full_10_126_120"
                elif "M1_10_126" in tag_u:
                    patch_hint["mode"] = "M1_10_126"
                if "_IO_" in tag_u or "|IO|" in tag_u or tag_u.endswith("_IO"):
                    patch_hint["ordering"] = "IO"
                elif "_NO_" in tag_u or "|NO|" in tag_u or tag_u.endswith("_NO"):
                    patch_hint["ordering"] = "NO"
                if "TYPEI+II" in tag_u:
                    patch_hint["include_type_ii"] = True
                elif "TYPEI_" in tag_u or "|TYPEI|" in tag_u:
                    patch_hint["include_type_ii"] = False
            return RepairTicket(
                source_feedback_id=fb.feedback_id,
                failed_hash=fb.target_hash,
                violation_code=code,
                target_arm="yukawa_fit",  # type: ignore[arg-type]
                patch_hint=patch_hint,
            )

        return super()._compile_repair_ticket(fb, failed_row)

    async def _persist_and_link_blob(
        self,
        rec: BlobRecord,
        artifact_hash: str,
        link_role: str,
    ) -> None:
        self.blob_links.setdefault(artifact_hash, []).append((link_role, rec.blob_hash))
        if self.pg_dsn is not None:
            from intertwiner.off_blackboard_store import register_blob_in_postgres

            await register_blob_in_postgres(
                self.pg_dsn, rec, artifact_hash=artifact_hash, link_role=link_role
            )

    async def ingest_blackboard_signals(self) -> tuple[list[BlackboardArtifactRow], int, int]:
        if self._pending_round_signals is not None:
            cached = self._pending_round_signals
            self._pending_round_signals = None
            return cached
        verified, n_fb, n_matches = await super().ingest_blackboard_signals()
        verified_hashes = {r.canonical_hash for r in verified}
        for h_y in list(self._pending_yukawa_niches.keys()):
            if h_y in verified_hashes:
                niche = self._pending_yukawa_niches.pop(h_y)
                if niche not in self.memory.discovered_niches:
                    self.memory.discovered_niches.add(niche)
                    self.memory.arms["yukawa_fit"].reward_sum += 0.5  # type: ignore[index]
            elif h_y in self.memory.refuted_hashes:
                self._pending_yukawa_niches.pop(h_y, None)
        return verified, n_fb, n_matches

    def _select_arm(self) -> tuple[Any, RepairTicket | None]:
        if self._pending_round_selection is not None:
            cached = self._pending_round_selection
            self._pending_round_selection = None
            return cached
        return super()._select_arm()

    async def run_one_round(self, round_index: int) -> ControllerRoundSummary:
        verified, n_fb, n_matches = await self.ingest_blackboard_signals()
        arm_name, repair = self._select_arm()

        if arm_name != "yukawa_fit":
            # Delegate base arms cleanly to OuterSearchController (no DRY drift)
            self._pending_round_signals = (verified, n_fb, n_matches)
            self._pending_round_selection = (arm_name, repair)
            try:
                return await super().run_one_round(round_index)
            finally:
                self._pending_round_signals = None
                self._pending_round_selection = None

        # --- Execute 'yukawa_fit' Arm (16 NO/IO + 2-Loop Shooting + Off-Blackboard Blobs) ---
        self.memory.arms["yukawa_fit"].pulls += 1  # type: ignore[index]
        shot = await asyncio.to_thread(
            self.yukawa_addon.propose_with_shooting,
            verified,
            self.memory.refuted_hashes,
            repair=repair,
        )

        pkg = shot.uv_package
        fit = shot.fit
        rt = shot.round_trip

        # 1. Submit UV Spin(10) Yukawa BridgeMorphism
        uv_model_ver = (
            self.yukawa_addon._last_flow_version_tag
            or f"spin10_yukawa_{fit.config.mode}_{fit.config.ordering}"
        )
        h_uv = await self.store.submit(
            artifact_kind="BRIDGE_MORPHISM",
            payload=pkg.bridge.model_dump(mode="json"),
            producer_module="bridge_opt",
            model_version=uv_model_ver,
            precision_mode="fp64",
            ood_regime_tag=shot.ood_regime_tag,
            invariance_class="STRICT_INVARIANT",
            parent_hashes=shot.parent_hashes,
            residual_l2=(fit.chi2_total if math.isfinite(fit.chi2_total) else None),
        )

        # 2. Anchor IR RG_FLOW_LIFT BridgeMorphism to h_uv BEFORE hashing & submission
        #    so rt.bridge_hash matches the submitted payload's canonical hash.
        anchored_rg_bridge = rt.bridge.model_copy(update={"source_hash": h_uv})
        rt = dataclasses.replace(
            rt,
            bridge=anchored_rg_bridge,
            bridge_hash=hash_bridge_morphism(anchored_rg_bridge),
        )
        rg_bridge_payload = anchored_rg_bridge.model_dump(mode="json")
        h_rg = await self.store.submit(
            artifact_kind="BRIDGE_MORPHISM",
            payload=rg_bridge_payload,
            producer_module="rg_generator",
            model_version=f"coupled_rg_loop{rt.rg_result.loop_order}_{fit.config.ordering}",
            precision_mode="fp64",
            ood_regime_tag=f"{shot.ood_regime_tag}_mz",
            invariance_class="STRICT_INVARIANT",
            parent_hashes=[h_uv],
            residual_l2=(rt.chi2_mz_total if math.isfinite(rt.chi2_mz_total) else None),
        )

        self._pending_yukawa_niches[h_uv] = pkg.niche
        self.memory.submitted_by_arm[h_uv] = "yukawa_fit"  # type: ignore[assignment]
        self.memory.submitted_by_arm[h_rg] = "yukawa_fit"  # type: ignore[assignment]
        weight_map: dict[str, float] | None = getattr(self.memory, "submitted_weight_by_hash", None)
        if weight_map is not None:
            weight_map[h_uv] = 0.5
            weight_map[h_rg] = 0.5
        anchored_boundary = dataclasses.replace(pkg.boundary_export, bridge_hash=h_uv)
        self.yukawa_addon.config_by_hash[h_uv] = fit.config
        self.yukawa_addon.config_by_hash[h_rg] = fit.config
        self.yukawa_addon.last_boundary_exports[h_uv] = anchored_boundary
        # Bound long-running daemon caches to 2048 entries (FIFO eviction)
        cache_maps: tuple[dict[str, Any], ...] = (
            self.yukawa_addon.config_by_hash,
            self.yukawa_addon.last_boundary_exports,
            self.blob_links,
        )
        for cache_map in cache_maps:
            while len(cache_map) > 2048:
                cache_map.pop(next(iter(cache_map)))

        # 3. Persist off-blackboard numerical blobs via LocalArtifactStore (+ PG registration)
        if self.blob_store is not None:
            rec_b = await asyncio.to_thread(self.blob_store.put_gut_boundary, anchored_boundary)
            rec_rg = await asyncio.to_thread(self.blob_store.put_coupled_rg_result, rt.rg_result)
            await self._persist_and_link_blob(rec_b, h_uv, "gut_boundary")
            await self._persist_and_link_blob(rec_rg, h_rg, "rg_states")

            jet_segs = [list(seg) for seg in rt.jet_segments if seg]
            if not jet_segs and rt.jet_samples:
                jet_segs = [list(rt.jet_samples)]
            if jet_segs:
                rec_j = await asyncio.to_thread(self.blob_store.put_jet_trajectories, jet_segs)
                await self._persist_and_link_blob(rec_j, h_rg, "sindy_jets")

        return ControllerRoundSummary(
            round_index=round_index,
            selected_arm="yukawa_fit",  # type: ignore[arg-type]
            was_repair=(repair is not None),
            submitted_hashes=(h_uv, h_rg),
            counterexamples_ingested=n_fb,
            cross_model_matches=n_matches,
            discovered_niches_total=len(self.memory.discovered_niches),
        )

# =============================================================================
# 5. End-to-End Smoke Test: 16 NO/IO Grid, Blob Store, 2-Loop Shooting & RG Repair
# =============================================================================

async def _run_full_shooting_and_blob_test(rounds: int = 6) -> None:
    from intertwiner.off_blackboard_store import LocalArtifactStore

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dispatcher = YukawaAwareGateDispatcher()
    store = InMemoryBlackboardStore(dispatcher=dispatcher)

    with tempfile.TemporaryDirectory(prefix="yukawa_ctrl_blobs_") as tmpdir:
        blob_store = LocalArtifactStore(tmpdir)
        fast_hp = YukawaAdaptiveHyperparams(
            batch_size=10,
            adam_steps=140,
            top_k_polish=2,
            lbfgs_steps=25,
            basin_hops=1,
            shooting_rounds=2,
            rg_points_per_segment=20,
            lam_gut=0.04,
            max_chi2_accept=500.0,     # Loose smoke-test budget; tighten to 25.0 in production
            max_mz_chi2_accept=1000.0, # Loose smoke-test budget; tighten to 35.0 in production
        )
        ctrl = YukawaOuterSearchController(
            store,
            blob_store=blob_store,
            yukawa_hyperparams=fast_hp,
            seed=42,
            device=dev,
        )

        # 1. Confirm complete 16-configuration NO/IO sweep grid
        assert len(ctrl.yukawa_addon._grid) == 16
        assert {k[1] for k in ctrl.yukawa_addon._grid} == {"NO", "IO"}
        print(f"[PASS] 16-configuration NO/IO grid verified (device={dev}).")

        # 2. Inject a deliberate RG_HIGGS_INSTABILITY counterexample -> verify automatic repair
        bad_rg_bridge = BridgeMorphism(
            source_hash="uv_spin10_cl10_0",
            target_hash="ir_mz_NO_loop2_bad_lambda",
            morphism_kind="RG_FLOW_LIFT",
            symbol_dictionary={"RG_Min_Higgs_Lambda": _rat_ast(-0.25)},
            commuting_checks=[
                CommutingCheck(
                    source_op="coupled_rg_higgs_stability_bound",
                    target_op="min_mu lambda(mu) >= -0.050",
                    discrepancy_norm=0.20,
                    exact_symbolic_match=False,
                )
            ],
        )
        bad_h = await store.submit(
            artifact_kind="BRIDGE_MORPHISM",
            payload=bad_rg_bridge.model_dump(mode="json"),
            producer_module="rg_generator",
            model_version="deliberate_instability_test",
            precision_mode="fp64",
            ood_regime_tag="seed_rg_instability",
            invariance_class="STRICT_INVARIANT",
        )
        assert store.artifacts[bad_h].epistemic_state == "REFUTED"
        assert store.feedback_rows[0][0].violation_code == "RG_HIGGS_INSTABILITY"
        ctrl.yukawa_addon.config_by_hash[bad_h] = OptimizerConfig(mode="M1_10_126", ordering="IO")

        # 3. Run 4-arm controller: Round 1 repairs RG_HIGGS_INSTABILITY (escalating lam_gut)
        #    and executes 2-loop UV->IR shooting on IO, persisting all 3 blobs!
        summaries = await ctrl.run(max_rounds=rounds)
        assert summaries[0].was_repair and summaries[0].selected_arm == "yukawa_fit"
        assert len(summaries[0].submitted_hashes) == 2
        assert ctrl.yukawa_addon.hp.lam_gut > 0.04, "Repair failed to raise lam_gut!"

        # 4. Verify LocalArtifactStore integrity & linked blobs
        scrub = blob_store.verify_all()
        assert scrub["verified_count"] >= 3 and scrub["corrupt_count"] == 0, scrub
        h_uv_0, h_rg_0 = summaries[0].submitted_hashes
        assert ("gut_boundary" in [r for r, _ in ctrl.blob_links[h_uv_0]])
        rg_roles = {r for r, _ in ctrl.blob_links[h_rg_0]}
        assert rg_roles == {"rg_states", "sindy_jets"}, rg_roles

        # Reload persisted GUT boundary and verify exact matrix preservation
        b_hash_0 = ctrl.blob_links[h_uv_0][0][1]
        loaded_b = blob_store.load_gut_boundary(b_hash_0, verify_hash=True)
        assert np.array_equal(loaded_b.Y_u, ctrl.yukawa_addon.last_boundary_exports[h_uv_0].Y_u)

        print("\n--- Updated YukawaOuterSearchController Summary ---")
        print(
            f"[PASS] Repaired RG_HIGGS_INSTABILITY (lam_gut: 0.04 -> {ctrl.yukawa_addon.hp.lam_gut:.2f}); "
            f"shooting refined {len(ctrl.yukawa_addon.targets_by_config)} config target(s)."
        )
        print(
            f"[PASS] LocalArtifactStore verified {scrub['verified_count']} blobs "
            f"(corrupt={scrub['corrupt_count']}); linked artifacts={len(ctrl.blob_links)}"
        )
        for arm_name, st in ctrl.memory.arms.items():
            print(
                f"  Arm {arm_name:11s}: pulls={st.pulls}, passes={st.passes}, "
                f"fails={st.fails}, reward={st.reward_sum:.2f}"
            )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="4-Arm Spin(10) NO/IO Shooting Blackboard Controller")
    parser.add_argument("--dsn", type=str, default=None, help="PostgreSQL DSN (omit for in-memory test)")
    parser.add_argument("--blob-dir", type=str, default="./blackboard_blobs", help="LocalArtifactStore root")
    parser.add_argument("--rounds", type=int, default=6, help="Number of rounds (0 = forever in PG mode)")
    parser.add_argument("--sleep", type=float, default=1.0, help="Seconds between rounds in PG mode")
    parser.add_argument("--shooting-rounds", type=int, default=2, help="UV->IR 2-loop shooting passes per fit")
    parser.add_argument("--max-chi2", type=float, default=25.0, help="UV GUT chi2 acceptance cap")
    parser.add_argument("--max-mz-chi2", type=float, default=35.0, help="IR M_Z chi2 acceptance cap")
    args = parser.parse_args()

    if args.dsn is None:
        asyncio.run(_run_full_shooting_and_blob_test(rounds=max(2, args.rounds)))
    else:
        pg_store = PostgresBlackboardStore(args.dsn)
        hp = YukawaAdaptiveHyperparams(
            batch_size=64,
            adam_steps=600,
            top_k_polish=4,
            lbfgs_steps=80,
            basin_hops=3,
            shooting_rounds=args.shooting_rounds,
            max_chi2_accept=args.max_chi2,
            max_mz_chi2_accept=args.max_mz_chi2,
        )
        controller = YukawaOuterSearchController(
            pg_store,
            blob_root_dir=args.blob_dir,
            yukawa_hyperparams=hp,
        )
        max_r = None if args.rounds <= 0 else args.rounds
        asyncio.run(controller.run(max_rounds=max_r, sleep_sec=args.sleep))

