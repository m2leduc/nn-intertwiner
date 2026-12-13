from __future__ import annotations

import dataclasses
import itertools
import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner.blackboard_controller import (
    BlackboardArtifactRow,
    RepairTicket,
)
from intertwiner.clifford_bridge_proposer import (
    hash_bridge_morphism,
)
from intertwiner.clifford_yukawa_generator import (
    CONDITION_DIM,
    ConditionalYukawaFlowPrior,
    TextureParameterCodec,
)
from intertwiner.clifford_yukawa_higgs import (
    Spin10YukawaBasis,
)
from intertwiner.rg_gauge_yukawa_blackboard import (
    LowEnergyMZBenchmarks,
    refine_gut_targets_from_ir,
    verify_gut_boundary_at_mz,
)
from intertwiner.spin10_leptogenesis_cosmo import (
    LeptogenesisCosmoGateConfig,
    evaluate_flavored_leptogenesis,
    evaluate_leptogenesis_and_cosmo,
)
from intertwiner.spin10_yukawa_observables import (
    BatchedSpin10YukawaTexture,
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
from intertwiner.training_generators_base import (
    CheckpointIntegrityError,
    ContentAddressedCheckpointStore,
)

from .models import (
    ConfigGridKey,
    ShotYukawaRoundResult,
    YukawaAcceptanceGates,
    YukawaBridgePackage,
    package_yukawa_fit_as_bridge,
)

logger = logging.getLogger(__name__)

# =============================================================================
# 3. 16-Config NO/IO Proposal Addon With Automatic 2-Loop UV->IR Target Shooting
# =============================================================================

@dataclass
class YukawaAdaptiveHyperparams:
    """Adaptive optimizer, UV-IR shooting, and gate parameters refined by counterexamples."""
    batch_size: int = 48
    adam_steps: int = 600
    adam_lr: float = 2.5e-2
    top_k_polish: int = 4
    lbfgs_steps: int = 80
    basin_hops: int = 2
    reg_weight: float = 10.0
    max_chi2_accept: float = 25.0
    yukawa_safety_margin: float = 0.0
    # 2-loop UV-to-IR target shooting & two-stage unification settings
    shooting_rounds: int = 8
    shooting_damping: float = 0.75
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
        modes_grid: tuple[TextureMode, ...] = ("M3_10_126_120_scpv", "M1_10_126")
        ords_grid: tuple[NeutrinoOrdering, ...] = ("NO", "IO")
        self._grid: list[ConfigGridKey] = [
            (mode, ordering, use_t2, w_cp)
            for w_cp, mode, ordering, use_t2 in itertools.product(
                (0.0, 1.0),
                modes_grid,
                ords_grid,
                (False, True),
            )
        ]
        self._cursor = 0
        self._seed_step = 0
        self._repairs_by_config: dict[ConfigGridKey, int] = {}

        # Per-configuration refined GUT targets persisted across shooting iterations
        self.targets_by_config: dict[ConfigGridKey, GUTTargetBenchmarks] = {}
        self.lam_gut_by_config: dict[ConfigGridKey, float] = {}
        self.best_chi2_mz_by_config: dict[ConfigGridKey, float] = {}
        self.best_state_by_config: dict[ConfigGridKey, dict[str, torch.Tensor]] = {}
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
            max_repairs = 3 if self.best_chi2_mz_by_config.get(key, float("inf")) <= 100.0 else 2
            if self._repairs_by_config.get(key, 0) >= max_repairs:
                mode, ordering, use_t2, w_cp = self._grid[self._cursor % len(self._grid)]
                key = (mode, ordering, use_t2, w_cp)
                cfg_hp = self.get_config_hp(key)
                self._cursor += 1
                code = ""
            else:
                self._repairs_by_config[key] = self._repairs_by_config.get(key, 0) + 1

            if code in {"NON_PERTURBATIVE_YUKAWA", "RG_LANDAU_POLE_HIT"}:
                cfg_hp.reg_weight = min(200.0, cfg_hp.reg_weight * 2.5)
                cfg_hp.adam_lr = max(5e-3, cfg_hp.adam_lr * 0.7)
                cfg_hp.yukawa_safety_margin = min(0.6, cfg_hp.yukawa_safety_margin + 0.15)
            elif code == "RG_HIGGS_INSTABILITY":
                cfg_hp.lam_gut = min(0.30, cfg_hp.lam_gut + 0.03)
                if key in self.lam_gut_by_config:
                    self.lam_gut_by_config[key] = min(
                        0.30, max(self.lam_gut_by_config[key] + 0.03, cfg_hp.lam_gut)
                    )
            elif code in {"LEPTOGENESIS_SCALE_TOO_LOW", "SUB_GUT_MR_EXCEEDED"}:
                cfg_hp.reg_weight = min(200.0, cfg_hp.reg_weight * 2.0)
                cfg_hp.basin_hops = min(5, cfg_hp.basin_hops + 1)
            elif code in {"HIGH_CHI2_FIT", "RG_MZ_CHI2_TOO_HIGH", "RG_ORDERING_SIGN_FLIP"}:
                cfg_hp.adam_steps = min(1200, int(cfg_hp.adam_steps * 1.35))
                cfg_hp.lbfgs_steps = min(140, int(cfg_hp.lbfgs_steps * 1.35))
                cfg_hp.shooting_rounds = min(10, cfg_hp.shooting_rounds + 1)
            elif code in {
                "COSMO_DESI_SUM_MNU_EXCEEDED", "COSMO_PLANCK_SUM_MNU_EXCEEDED",
                "COSMO_KAMLAND_ZEN_MBB_EXCLUDED", "COSMO_LEGEND_200_MBB_EXCLUDED",
                "LEPTOGENESIS_WRONG_BARYON_SIGN", "LEPTOGENESIS_INSUFFICIENT_ETA_B",
            }:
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

        self._seed_step += 1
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
            seed=self.seed + 53 * self._seed_step,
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
        cur_lam_gut = self.lam_gut_by_config.get(key, cfg_hp.lam_gut)
        mz_tgt = LowEnergyMZBenchmarks.nufit60(cfg.ordering)
        n_global = max(1, n_shoot - 4) if n_shoot >= 6 else max(1, (n_shoot + 1) // 2)

        best_tuple: tuple[YukawaBridgePackage, YukawaFitResult, Any] | None = None
        best_score = (9, float("inf"))
        chi2_mz_hist: list[float] = []

        # Optionally load latest trained ConditionalYukawaFlowPrior for warm-starting
        flow_prior = None
        self._last_flow_version_tag = None
        if self.ckpt_root_dir is not None and self.ckpt_root_dir.exists():
            try:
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
                    ckpt_metrics = meta.get("metrics", {})
                    ckpt_theta_dim = int(arch.get("theta_dim", codec.dim))
                    cm = ckpt_metrics
                    pos_ord = cm.get(f"num_positive_replays_{cfg.ordering}")
                    pos_replays = float(
                        pos_ord if isinstance(pos_ord, (int, float)) else cm.get("num_positive_replays", 0.0)
                    )
                    op = f"val_{cfg.ordering}"
                    vf_b, vr_b = cm.get(f"{op}_best_chi2"), cm.get(f"{op}_random_best_chi2")
                    vf_m, vr_m = cm.get(f"{op}_median_chi2"), cm.get(f"{op}_random_median_chi2")
                    ok_b = isinstance(vf_b, (int, float)) and isinstance(vr_b, (int, float))
                    ok_m = isinstance(vf_m, (int, float)) and isinstance(vr_m, (int, float))
                    flow_worse = ok_b and float(vf_b) > float(vr_b)
                    io_collapsed = (
                        cfg.ordering == "IO" and not isinstance(pos_ord, (int, float))
                        and not (ok_m and float(vf_m) <= 0.85 * float(vr_m))
                    )
                    unvalidated = (cfg.ordering == "IO" or cfg.mode == "M1_10_126") and (
                        not (ok_b and float(vf_b) <= 0.80 * float(vr_b)) or io_collapsed
                    )
                    if ckpt_theta_dim != codec.dim:
                        logger.warning("Skip flow %s: dim %d != %d.", latest_h[:12], ckpt_theta_dim, codec.dim)
                    elif pos_replays <= 0.0 or flow_worse or unvalidated:
                        logger.info(
                            "Skip flow %s (%s|%s): pos=%.0f best=%s/%s med=%s/%s.",
                            latest_h[:12], cfg.mode, cfg.ordering, pos_replays, vf_b, vr_b, vf_m, vr_m,
                        )
                    else:
                        flow_prior = ConditionalYukawaFlowPrior(
                            theta_dim=ckpt_theta_dim, cond_dim=int(arch.get("cond_dim", CONDITION_DIM)),
                            hidden_dim=int(arch.get("hidden_dim", 96)), n_layers=int(arch.get("n_layers", 6)),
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

        escape_basin_codes = {
            "LEPTOGENESIS_WRONG_BARYON_SIGN", "LEPTOGENESIS_INSUFFICIENT_ETA_B",
            "LEPTOGENESIS_SCALE_TOO_LOW", "SUB_GUT_MR_EXCEEDED",
            "COSMO_DESI_SUM_MNU_EXCEEDED", "COSMO_PLANCK_SUM_MNU_EXCEEDED",
            "COSMO_KAMLAND_ZEN_MBB_EXCLUDED", "COSMO_LEGEND_200_MBB_EXCLUDED",
        }
        prev_best_mz = self.best_chi2_mz_by_config.get(key, float("inf"))
        reuse_prior_basin = prev_best_mz <= 2.0 * cfg_hp.max_mz_chi2_accept and (
            repair is None or repair.violation_code not in escape_basin_codes
        )
        prev_fit_state = self.best_state_by_config.get(key) if reuse_prior_basin else None
        prev_chi2_gut = float("inf")
        best_next_target, best_next_lam = cur_target, cur_lam_gut

        def _lepto_ranker(cand: BatchedSpin10YukawaTexture, loss_val: float) -> tuple[int, float]:
            if (not cfg_hp.enforce_leptogenesis) or (not math.isfinite(loss_val)):
                return (0, loss_val)
            tight_cut, broad_cut = max(cfg_hp.max_chi2_accept * 1.6, 40.0), max(cfg_hp.max_chi2_accept * 6.0, 150.0)
            if loss_val > broad_cut:
                return (4, loss_val)
            with torch.no_grad():
                m_c, v_ew_c = cand(), float(cand.v_ew_gev)
                mats = [
                    t[0].detach().cpu().numpy()
                    for t in (m_c.M_u, m_c.M_d, m_c.M_e, m_c.M_nu_D, m_c.M_R, m_c.M_L, m_c.M_nu_light_ev)
                ]
                b_c = GUTYukawaBoundaryExport(
                    bridge_hash="rank_lepto", config_label="rank_lepto", v_ew_gev=v_ew_c,
                    Y_u=mats[0] / v_ew_c, Y_d=mats[1] / v_ew_c, Y_e=mats[2] / v_ew_c,
                    Y_nu=mats[3] / v_ew_c, M_R_gev=mats[4], M_L_gev=mats[5], M_nu_light_ev=mats[6],
                )
            try:
                eta = float(evaluate_flavored_leptogenesis(
                    b_c, solver_mode="analytic_bdp", include_n2_contribution=True
                ).eta_B_total)
            except ValueError:
                return (4, loss_val)
            if not math.isfinite(eta) or eta <= 0.0:
                return (4, loss_val)
            in_win = cfg_hp.eta_b_min_ratio <= (eta / 6.12e-10) <= cfg_hp.eta_b_max_ratio
            tier = (0 if loss_val <= tight_cut else 1) if in_win else (2 if loss_val <= tight_cut else 4)
            return (tier, loss_val)

        for s_idx in range(n_shoot):
            is_local = (
                prev_fit_state is not None
                and prev_chi2_gut <= max(cfg_hp.max_chi2_accept * 4.0, 120.0)
                and (s_idx >= n_global or (s_idx >= 2 and prev_chi2_gut <= cfg_hp.max_chi2_accept))
            )
            if is_local:
                iter_cfg = dataclasses.replace(
                    cfg,
                    batch_size=1,
                    adam_steps=0,
                    top_k_polish=1,
                    lbfgs_steps=max(140, cfg.lbfgs_steps),
                    basin_hops=0,
                    seed=cfg.seed + 13 * s_idx,
                )
            else:
                iter_adam = cfg.adam_steps if s_idx == 0 else max(200, cfg.adam_steps // 2)
                iter_cfg = dataclasses.replace(cfg, seed=cfg.seed + 13 * s_idx, adam_steps=iter_adam)
            fit = optimize_spin10_yukawa_texture(
                extractor,
                iter_cfg,
                base_target=cur_target,
                flow_prior=flow_prior if s_idx == 0 else None,
                init_state_dict=prev_fit_state,
                candidate_ranker=_lepto_ranker,
            )
            if math.isfinite(fit.chi2_total):
                prev_fit_state = fit.state_dict
                prev_chi2_gut = fit.chi2_total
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
                lam_gut=cur_lam_gut,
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

            # Rank by (UV+IR acceptance, IR acceptance, finite non-Landau, lowest M_Z chi2)
            rank_tier = (
                0 if (pkg.accepted and rt.accepted)
                else (1 if rt.accepted else (2 if not rt.rg_result.hit_landau_pole else 3))
            )
            score = (rank_tier, rt.chi2_mz_total if math.isfinite(rt.chi2_mz_total) else 1e30)
            is_new_best = score < best_score or best_tuple is None
            if is_new_best:
                best_score = score
                best_tuple = (pkg, fit, rt)
                best_next_target = cur_target
                best_next_lam = cur_lam_gut

            # Stop early if Landau pole hit or already tightly converged at M_Z
            if rt.rg_result.hit_landau_pole:
                break
            if pkg.accepted and rt.accepted and rt.chi2_mz_total <= 0.5 * cfg_hp.max_mz_chi2_accept:
                break

            # Shooting update: refine GUT targets using exact 2-loop UV->IR running factors
            next_target = refine_gut_targets_from_ir(
                cur_target,
                pkg.boundary_export,
                rt,
                damping=cfg_hp.shooting_damping,
            )
            ir_lam = float(rt.rg_result.final_observables.get("lam", cur_lam_gut))
            if math.isfinite(ir_lam):
                lam_floor = cfg_hp.min_higgs_lambda_bound + 0.005
                next_lam = min(0.5, max(lam_floor, cur_lam_gut + 0.7 * (mz_tgt.lam_mz - ir_lam)))
            else:
                next_lam = cur_lam_gut
            if is_new_best:
                best_next_target = next_target
                best_next_lam = next_lam
            if s_idx + 1 < n_shoot:
                cur_target = next_target
                cur_lam_gut = next_lam

        assert best_tuple is not None
        best_pkg, best_fit, best_rt = best_tuple
        best_mz = best_rt.chi2_mz_total if math.isfinite(best_rt.chi2_mz_total) else float("inf")
        if best_mz < 500.0 and best_mz < self.best_chi2_mz_by_config.get(key, float("inf")):
            self.best_chi2_mz_by_config[key] = best_mz
            self.targets_by_config[key] = best_next_target
            self.lam_gut_by_config[key] = best_next_lam
            if math.isfinite(best_fit.chi2_total):
                self.best_state_by_config[key] = best_fit.state_dict
        elif reuse_prior_basin and best_mz >= prev_best_mz - 0.5:
            self.best_state_by_config.pop(key, None)

        if (not math.isfinite(best_rt.chi2_mz_total)) or best_rt.chi2_mz_total > cfg_hp.max_mz_chi2_accept:
            failing_checks = sorted(
                (c for c in best_rt.bridge.commuting_checks if not c.exact_symbolic_match),
                key=lambda c: c.discrepancy_norm,
                reverse=True,
            )[:3]
            detail = ", ".join(f"{c.source_op}={c.discrepancy_norm:.2f}" for c in failing_checks)
            brk = getattr(best_rt, "chi2_mz_breakdown", None)
            brk_detail = (
                ", ".join(
                    f"{k}={v:.1f}"
                    for k, v in sorted(brk.items(), key=lambda kv: kv[1], reverse=True)[:4]
                )
                if isinstance(brk, dict) and brk
                else "n/a"
            )
            logger.info(
                "Yukawa M_Z fit %s stalled at chi2_mz=%.2f (sectors: %s | checks: %s)",
                best_fit.config.label,
                best_rt.chi2_mz_total,
                brk_detail,
                detail or "none",
            )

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
