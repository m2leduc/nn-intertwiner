from __future__ import annotations

import dataclasses
import itertools
import logging
import math
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

import torch

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner.blackboard_controller import (
    BlackboardArtifactRow,
    RepairTicket,
)
from intertwiner.clifford_yukawa_higgs import (
    Spin10YukawaBasis,
)
from intertwiner.rg_gauge_yukawa_blackboard import (
    LowEnergyMZBenchmarks,
    refine_gut_targets_from_ir,
)
from intertwiner.spin10_yukawa_blackboard.shooting_helpers import (
    YukawaAdaptiveHyperparams,
    evaluate_secondary_sector_fits,
    extract_fit_sign_sector,
    format_shooting_telemetry,
    load_gated_flow_prior,
    rank_lepto_candidate,
    update_lam_gut_shooting,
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

from .models import (
    ConfigGridKey,
    ShotYukawaRoundResult,
    YukawaAcceptanceGates,
    YukawaBridgePackage,
    package_yukawa_fit_as_bridge,
)
from .portfolio_shooting import (
    merge_secondary_candidates,
    resolve_portfolio_promotion,
    score_shooting_candidate,
)
from .proposal_policy import (
    apply_repair_hyperparams,
    evaluate_rg_and_lepto_step,
    merge_secondary_fits,
    resolve_repair_grid_key,
    resolve_stage1_mr3_cap_gev,
    select_repair_priority_sectors,
    should_abort_stalled_shooting,
    should_force_cold_start,
    update_sector_streak,
)

logger = logging.getLogger(__name__)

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
        self._rounds_by_config: dict[ConfigGridKey, int] = {}
        self._last_sector_by_config: dict[ConfigGridKey, tuple[int, int, int, int]] = {}
        self._sector_streak_by_config: dict[ConfigGridKey, int] = {}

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
        # Always sync current per-config perturbativity safety margin & Stage-1 M_R3 ceiling
        cur = self.targets_by_config[key]
        return dataclasses.replace(
            cur,
            weight_pmns_J=w_cp,
            max_yukawa_entry=max(1.5, math.sqrt(4.0 * math.pi) - cfg_hp.yukawa_safety_margin),
            max_mr3_gev=resolve_stage1_mr3_cap_gev(cfg_hp, default_cap=cur.max_mr3_gev),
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
            key = resolve_repair_grid_key(
                repair,
                prev_cfg=self.config_by_hash.get(repair.failed_hash),
                fallback_key=self._grid[self._cursor % len(self._grid)],
            )
            mode, ordering, use_t2, w_cp = key
            cfg_hp = self.get_config_hp(key)
            code = repair.violation_code
            max_repairs = 3 if self.best_chi2_mz_by_config.get(key, float("inf")) <= 100.0 else 2
            if self._repairs_by_config.get(key, 0) >= max_repairs:
                key = self._grid[self._cursor % len(self._grid)]
                mode, ordering, use_t2, w_cp = key
                cfg_hp = self.get_config_hp(key)
                self._cursor += 1
                code = ""
            else:
                self._repairs_by_config[key] = self._repairs_by_config.get(key, 0) + 1

            apply_repair_hyperparams(
                cfg_hp, code, key=key, lam_gut_by_config=self.lam_gut_by_config
            )
            repair_priority = select_repair_priority_sectors(
                mode=mode,
                ordering=ordering,
                violation_code=code,
            )
        else:
            key = self._grid[self._cursor % len(self._grid)]
            mode, ordering, use_t2, w_cp = key
            cfg_hp = self.get_config_hp(key)
            self._cursor += 1
            repair_priority = ()
            if key in self._repairs_by_config and self._repairs_by_config[key] > 0:
                self._repairs_by_config[key] -= 1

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
            locked_sign_sector=cfg_hp.locked_sign_sector,
            priority_sign_sectors=repair_priority,
        )
        gates = YukawaAcceptanceGates(max_chi2_accept=cfg_hp.max_chi2_accept)
        return cfg, key, gates

    def propose_with_shooting(
        self,
        verified_parents: Sequence[BlackboardArtifactRow],
        refuted_hashes: Collection[str],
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

        cfg_round = self._rounds_by_config.get(key, 0)
        self._rounds_by_config[key] = cfg_round + 1
        sec_streak = self._sector_streak_by_config.get(key, 0)
        force_cold = should_force_cold_start(
            mode=cfg.mode,
            cfg_round=cfg_round,
            sec_streak=sec_streak,
            cfg_hp=cfg_hp,
            is_repair=(repair is not None),
        )
        # Optionally load latest trained ConditionalYukawaFlowPrior for warm-starting
        if force_cold:
            flow_prior, self._last_flow_version_tag = None, None
            logger.info(
                "Cold-start exploration round for %s (round=%d, sector_streak=%d).",
                cfg.label,
                cfg_round,
                sec_streak,
            )
        else:
            flow_prior, self._last_flow_version_tag = load_gated_flow_prior(
                self.ckpt_root_dir, extractor, cfg, self.device, target_max_mr3_gev=cur_target.max_mr3_gev
            )

        escape_basin_codes = {
            "LEPTOGENESIS_WRONG_BARYON_SIGN", "LEPTOGENESIS_INSUFFICIENT_ETA_B",
            "LEPTOGENESIS_SCALE_TOO_LOW", "SUB_GUT_MR_EXCEEDED", "RG_LANDAU_POLE_HIT",
            "COSMO_DESI_SUM_MNU_EXCEEDED", "COSMO_PLANCK_SUM_MNU_EXCEEDED",
            "COSMO_KAMLAND_ZEN_MBB_EXCLUDED", "COSMO_LEGEND_200_MBB_EXCLUDED",
        }
        prev_best_mz = self.best_chi2_mz_by_config.get(key, float("inf"))
        reuse_prior_basin = (
            (not force_cold)
            and prev_best_mz <= 2.0 * cfg_hp.max_mz_chi2_accept
            and (repair is None or repair.violation_code not in escape_basin_codes)
        )
        secondary_pool: dict[
            tuple[int, int, int, int], tuple[int, YukawaFitResult, GUTTargetBenchmarks, float]
        ] = {}
        final_global_portfolio: tuple[tuple[YukawaFitResult, GUTTargetBenchmarks, float], ...] = ()
        prev_fit_state = self.best_state_by_config.get(key) if reuse_prior_basin else None
        prev_chi2_gut = float("inf")
        best_next_target, best_next_lam = cur_target, cur_lam_gut

        def _lepto_ranker(cand: BatchedSpin10YukawaTexture, loss_val: float) -> tuple[int, float]:
            return rank_lepto_candidate(
                cand,
                loss_val,
                enforce_leptogenesis=cfg_hp.enforce_leptogenesis,
                max_chi2_accept=cfg_hp.max_chi2_accept,
                eta_b_min_ratio=cfg_hp.eta_b_min_ratio,
                eta_b_max_ratio=cfg_hp.eta_b_max_ratio,
            )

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
            if (not is_local) and fit.secondary_fits:
                final_global_portfolio = tuple(
                    (sec_f, cur_target, cur_lam_gut) for sec_f in fit.secondary_fits
                )
            merge_secondary_fits(
                secondary_pool,
                fit.secondary_fits,
                s_idx=s_idx,
                cur_target=cur_target,
                cur_lam_gut=cur_lam_gut,
                max_chi2_accept=cfg_hp.max_chi2_accept,
            )
            pkg = package_yukawa_fit_as_bridge(
                extractor,
                fit,
                target=cur_target,
                gates=gates,
                source_hash=src_hash,
            )
            rt = evaluate_rg_and_lepto_step(
                pkg,
                ordering=iter_cfg.ordering,
                cur_lam_gut=cur_lam_gut,
                cfg_hp=cfg_hp,
            )
            chi2_mz_hist.append(rt.chi2_mz_total)

            # Rank by (UV+IR acceptance, IR acceptance, finite non-Landau, lowest M_Z chi2)
            score = score_shooting_candidate(pkg, rt)
            is_new_best = score < best_score or best_tuple is None
            if is_new_best:
                best_score = score
                best_tuple = (pkg, fit, rt)
                best_next_target = cur_target
                best_next_lam = cur_lam_gut

            # Stop early if Landau pole hit, tightly converged at M_Z, or provably stalled
            if rt.rg_result.hit_landau_pole:
                break
            if pkg.accepted and rt.accepted and rt.chi2_mz_total <= 0.5 * cfg_hp.max_mz_chi2_accept:
                break
            cur_best_mz = (
                best_tuple[2].chi2_mz_total
                if (best_tuple is not None and math.isfinite(best_tuple[2].chi2_mz_total))
                else float("inf")
            )
            if should_abort_stalled_shooting(chi2_mz_hist, s_idx=s_idx, best_mz=cur_best_mz):
                logger.info(
                    "Early-stopping stalled shooting for %s at s_idx=%d (best_mz=%.1f).",
                    cfg.label,
                    s_idx,
                    cur_best_mz,
                )
                break

            # Shooting update: refine GUT targets using exact 2-loop UV->IR running factors
            next_target = refine_gut_targets_from_ir(
                cur_target,
                pkg.boundary_export,
                rt,
                damping=cfg_hp.shooting_damping,
            )
            ir_lam = float(rt.rg_result.final_observables.get("lam", cur_lam_gut))
            next_lam = update_lam_gut_shooting(
                cur_lam_gut, ir_lam, mz_tgt.lam_mz, cfg_hp.min_higgs_lambda_bound
            )
            if is_new_best:
                best_next_target = next_target
                best_next_lam = next_lam
            if s_idx + 1 < n_shoot:
                cur_target = next_target
                cur_lam_gut = next_lam

        assert best_tuple is not None
        best_pkg, best_fit, best_rt = best_tuple
        port_res = resolve_portfolio_promotion(
            extractor,
            best_pkg=best_pkg, best_fit=best_fit, best_rt=best_rt, best_score=best_score,
            best_next_target=best_next_target, best_next_lam=best_next_lam,
            final_global_portfolio=final_global_portfolio, secondary_pool=secondary_pool,
            gates=gates, src_hash=src_hash, cfg_hp=cfg_hp,
        )
        best_pkg, best_fit, best_rt = port_res.uv_package, port_res.fit, port_res.round_trip
        best_next_target, best_next_lam = port_res.next_target, port_res.next_lam
        best_mz = best_rt.chi2_mz_total if math.isfinite(best_rt.chi2_mz_total) else float("inf")
        if best_mz < 500.0 and best_mz < self.best_chi2_mz_by_config.get(key, float("inf")):
            self.best_chi2_mz_by_config[key] = best_mz
            self.targets_by_config[key] = best_next_target
            self.lam_gut_by_config[key] = best_next_lam
            if math.isfinite(best_fit.chi2_total):
                self.best_state_by_config[key] = best_fit.state_dict
        elif reuse_prior_basin and best_mz >= prev_best_mz - 0.5:
            self.best_state_by_config.pop(key, None)

        primary_sec = extract_fit_sign_sector(best_fit)
        update_sector_streak(
            mode=best_fit.config.mode,
            key=key,
            primary_sec=primary_sec,
            sec_streak=sec_streak,
            accepted=(best_pkg.accepted and best_rt.accepted),
            force_cold=force_cold,
            last_sector_by_config=self._last_sector_by_config,
            sector_streak_by_config=self._sector_streak_by_config,
        )

        remaining_pool = {
            sec_k: entry
            for sec_k, entry in secondary_pool.items()
            if sec_k not in port_res.evaluated_sectors
        }
        bonus_cands = evaluate_secondary_sector_fits(
            extractor,
            remaining_pool,
            primary_sector=primary_sec,
            gates=gates,
            src_hash=src_hash,
            cfg_hp=cfg_hp,
            max_exports=cfg_hp.max_secondary_sector_exports,
        )
        secondary_cands = merge_secondary_candidates(
            getattr(best_pkg, "bridge_hash", ""), port_res.extras, bonus_cands
        )

        logger.info(
            "%s",
            format_shooting_telemetry(
                best_pkg, best_fit, best_rt, max_mz_chi2_accept=cfg_hp.max_mz_chi2_accept
            ),
        )

        tag = f"yukawa_{best_fit.config.label.replace('|', '_')}_shoot{len(chi2_mz_hist)}"
        if force_cold:
            tag = f"cold_{tag}"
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
            secondary_candidates=secondary_cands,
        )
