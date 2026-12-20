"""Helpers for Spin(10) Yukawa shooting: flow-prior gating, candidate ranking, and telemetry."""
from __future__ import annotations

import dataclasses
import json
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner._shared import ast_rat_float as _ast_rat_float
from intertwiner.clifford_yukawa_generator import (
    CONDITION_DIM,
    ConditionalYukawaFlowPrior,
    TextureParameterCodec,
)
from intertwiner.spin10_leptogenesis_cosmo import evaluate_flavored_leptogenesis
from intertwiner.training_generators_base import (
    CheckpointIntegrityError,
    ContentAddressedCheckpointStore,
)

if TYPE_CHECKING:
    from pathlib import Path

    from intertwiner.spin10_yukawa_observables import (
        BatchedSpin10YukawaTexture,
        DifferentiableSpin10MassExtractor,
        GUTTargetBenchmarks,
    )
    from intertwiner.spin10_yukawa_observables.models import YukawaFitConfig
    from intertwiner.spin10_yukawa_optimizer import YukawaFitResult

from .models import (
    SecondaryYukawaCandidate,
    YukawaAcceptanceGates,
    package_yukawa_fit_as_bridge,
)

logger = logging.getLogger(__name__)


def load_gated_flow_prior(
    ckpt_root_dir: Path | None,
    extractor: Any,
    cfg: YukawaFitConfig,
    device: torch.device | None,
    *,
    target_max_mr3_gev: float | None = None,
) -> tuple[ConditionalYukawaFlowPrior | None, str | None]:
    """Load the latest ConditionalYukawaFlowPrior if validation gates pass."""
    if ckpt_root_dir is None or not ckpt_root_dir.exists():
        return None, None
    try:
        t_tag = "t2" if cfg.include_type_ii else "t1"
        fam_name = f"yukawa_flow_{cfg.mode}_{t_tag}"
        cstore = ContentAddressedCheckpointStore(ckpt_root_dir)
        latest_h = cstore.get_latest_hash(fam_name)
        if latest_h is None:
            return None, None
        codec = TextureParameterCodec(
            extractor, mode=cfg.mode, include_type_ii=cfg.include_type_ii
        )
        meta = cstore.load_metadata(latest_h)
        arch = meta.get("arch_config", {})
        cm = meta.get("metrics", {})
        ckpt_theta_dim = int(arch.get("theta_dim", codec.dim))
        pos_ord = cm.get(f"num_positive_replays_{cfg.ordering}")
        pos_replays = float(
            pos_ord if isinstance(pos_ord, (int, float)) else cm.get("num_positive_replays", 0.0)
        )
        op = f"val_{cfg.ordering}"
        vf_b, vr_b = cm.get(f"{op}_best_chi2"), cm.get(f"{op}_random_best_chi2")
        vf_m, vr_m = cm.get(f"{op}_median_chi2"), cm.get(f"{op}_random_median_chi2")
        flow_worse = (
            isinstance(vf_b, (int, float))
            and isinstance(vr_b, (int, float))
            and float(vf_b) > float(vr_b)
        )
        io_collapsed = (
            cfg.ordering == "IO"
            and not isinstance(pos_ord, (int, float))
            and not (
                isinstance(vf_m, (int, float))
                and isinstance(vr_m, (int, float))
                and float(vf_m) <= 0.85 * float(vr_m)
            )
        )
        unvalidated = (cfg.ordering == "IO" or cfg.mode == "M1_10_126") and (
            not (
                isinstance(vf_b, (int, float))
                and isinstance(vr_b, (int, float))
                and float(vf_b) <= 0.80 * float(vr_b)
            )
            or io_collapsed
        )
        if ckpt_theta_dim != codec.dim:
            logger.warning("Skip flow %s: dim %d != %d.", latest_h[:12], ckpt_theta_dim, codec.dim)
            return None, None
        if pos_replays <= 0.0 or flow_worse or unvalidated:
            logger.info(
                "Skip flow %s (%s|%s): pos=%.0f best=%s/%s med=%s/%s.",
                latest_h[:12], cfg.mode, cfg.ordering, pos_replays, vf_b, vr_b, vf_m, vr_m,
            )
            return None, None
        if target_max_mr3_gev is not None and math.isfinite(target_max_mr3_gev) and target_max_mr3_gev < 1e14:
            med_mr3 = cm.get(f"{op}_median_log10_mr3")
            cap_log10 = math.log10(max(target_max_mr3_gev, 10.0))
            if (not isinstance(med_mr3, (int, float))) or float(med_mr3) > cap_log10 + 0.15:
                logger.info(
                    "Skip stale flow %s (%s|%s): median_log10_mr3=%s > cap %.2f.",
                    latest_h[:12], cfg.mode, cfg.ordering, med_mr3, cap_log10,
                )
                return None, None
        flow_prior = ConditionalYukawaFlowPrior(
            theta_dim=ckpt_theta_dim,
            cond_dim=int(arch.get("cond_dim", CONDITION_DIM)),
            hidden_dim=int(arch.get("hidden_dim", 96)),
            n_layers=int(arch.get("n_layers", 6)),
        )
        man = cstore.load_into(flow_prior, latest_h, device=device, verify_hash=True)
        return flow_prior, man.model_version_tag
    except CheckpointIntegrityError:
        raise
    except (OSError, json.JSONDecodeError, KeyError, RuntimeError) as exc:
        if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
            raise
        logger.warning("Skipping optional flow prior warm-start: %s", exc)
        return None, None


def rank_lepto_candidate(
    cand: BatchedSpin10YukawaTexture,
    loss_val: float,
    *,
    enforce_leptogenesis: bool,
    max_chi2_accept: float,
    eta_b_min_ratio: float,
    eta_b_max_ratio: float,
) -> tuple[int, float]:
    """Tier-rank a candidate Yukawa texture by leptogenesis eta_B window and chi2."""
    if (not enforce_leptogenesis) or (not math.isfinite(loss_val)):
        return (0, loss_val)
    tight_cut = max(max_chi2_accept * 1.6, 40.0)
    broad_cut = max(max_chi2_accept * 6.0, 150.0)
    if loss_val > broad_cut:
        return (4, loss_val)
    with torch.no_grad():
        m_c, v_ew_c = cand(), float(cand.v_ew_gev)
        mats = [
            t[0].detach().cpu().numpy()
            for t in (m_c.M_u, m_c.M_d, m_c.M_e, m_c.M_nu_D, m_c.M_R, m_c.M_L, m_c.M_nu_light_ev)
        ]
        b_c = GUTYukawaBoundaryExport(
            bridge_hash="rank_lepto",
            config_label="rank_lepto",
            v_ew_gev=v_ew_c,
            Y_u=mats[0] / v_ew_c,
            Y_d=mats[1] / v_ew_c,
            Y_e=mats[2] / v_ew_c,
            Y_nu=mats[3] / v_ew_c,
            M_R_gev=mats[4],
            M_L_gev=mats[5],
            M_nu_light_ev=mats[6],
        )
    try:
        eta = float(
            evaluate_flavored_leptogenesis(
                b_c, solver_mode="analytic_bdp", include_n2_contribution=True
            ).eta_B_total
        )
    except ValueError:
        return (4, loss_val)
    if not math.isfinite(eta) or eta <= 0.0:
        return (4, loss_val)
    in_win = eta_b_min_ratio <= (eta / 6.12e-10) <= eta_b_max_ratio
    tier = (0 if loss_val <= tight_cut else 1) if in_win else (2 if loss_val <= tight_cut else 4)
    return (tier, loss_val)


def _fmt_finite(val: float | None, fmt: str = ".2f") -> str:
    if val is None or not math.isfinite(val):
        return "nan"
    return format(val, fmt)


def update_lam_gut_shooting(
    cur_lam: float,
    ir_lam: float,
    target_lam_mz: float,
    min_higgs_lambda_bound: float,
    *,
    step_gain: float = 0.7,
    max_lam: float = 0.5,
) -> float:
    """Update GUT Higgs quartic lambda_GUT toward M_Z target while staying above stability floor."""
    if not math.isfinite(ir_lam):
        return cur_lam
    lam_floor = min_higgs_lambda_bound + 0.005
    return min(max_lam, max(lam_floor, cur_lam + step_gain * (target_lam_mz - ir_lam)))


def format_shooting_telemetry(
    best_pkg: Any,
    best_fit: Any,
    best_rt: Any,
    *,
    max_mz_chi2_accept: float,
) -> str:
    """Format one finite-safe structured telemetry line for a completed shooting round."""
    rt_sym = getattr(getattr(best_rt, "bridge", None), "symbol_dictionary", None)
    eta_e10 = _ast_rat_float(rt_sym, "Lepto_Eta_B_x1e10")
    eta_b: float | None = eta_e10 * 1e-10 if eta_e10 is not None else getattr(best_pkg, "eta_b", None)
    if eta_b is None:
        lepto = getattr(best_pkg, "leptogenesis", None)
        eta_b = getattr(lepto, "eta_B_total", None)
    sum_mev = _ast_rat_float(rt_sym, "Cosmo_Sum_Mnu_meV", "RG_IR_Sum_Mnu_meV")
    sum_mnu: float | None = sum_mev * 1e-3 if sum_mev is not None else getattr(best_rt, "sum_mnu_ev", None)
    if sum_mnu is None:
        rg_obs = getattr(getattr(best_rt, "rg_result", None), "final_observables", None)
        if isinstance(rg_obs, Mapping) and "m_nu_ev" in rg_obs:
            sum_mnu = float(sum(float(x) for x in rg_obs["m_nu_ev"]))
        else:
            obs_mz = getattr(best_rt, "observables_mz", None)
            sum_mnu = getattr(obs_mz, "sum_mnu_ev", None)
    uv_ok = bool(
        getattr(
            best_pkg,
            "accepted",
            getattr(best_pkg, "gates_passed", getattr(best_fit, "gates_passed", False)),
        )
    )
    rt_ok = (
        bool(best_rt.accepted)
        if hasattr(best_rt, "accepted")
        else (math.isfinite(best_rt.chi2_mz_total) and best_rt.chi2_mz_total <= max_mz_chi2_accept)
    )
    failing = sorted(
        (c for c in best_rt.bridge.commuting_checks if not c.exact_symbolic_match),
        key=lambda c: c.discrepancy_norm,
        reverse=True,
    )[:3]
    failing_str = ",".join(f"{c.source_op}={_fmt_finite(c.discrepancy_norm)}" for c in failing) or "none"
    return (
        f"Yukawa round {best_fit.config.label} | "
        f"chi2_gut={_fmt_finite(best_fit.chi2_total)} | "
        f"chi2_mz={_fmt_finite(best_rt.chi2_mz_total)} | "
        f"eta_B={_fmt_finite(eta_b, '.2e')} | "
        f"sum_mnu={_fmt_finite(sum_mnu, '.4f')} | "
        f"uv_ok={uv_ok} | rt_ok={rt_ok} | "
        f"failing_checks={failing_str}"
    )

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
    include_sigma_15_2_2: bool | None = None
    enforce_hyper_k_10yr: bool = False
    threshold_eta_budget: float = 0.0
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
    # Cross-run cold-start exploration quota & Stage-2 bonus sector export
    cold_start_interval: int = 4
    max_sector_streak_before_cold: int = 3
    max_secondary_sector_exports: int = 2
    locked_sign_sector: tuple[int, int, int, int] | None = None


def extract_fit_sign_sector(fit: YukawaFitResult) -> tuple[int, int, int, int]:
    """Extract canonical (y126_s0, y126_s1, y126_s2, vL_sign) tuple from a YukawaFitResult."""
    sd = fit.state_dict
    ys_raw = sd.get("y126_diag_signs")
    vl_raw = sd.get("vL_sign")
    if isinstance(ys_raw, torch.Tensor) and ys_raw.numel() >= 3:
        vals = [float(x) for x in ys_raw.detach().cpu().reshape(-1).tolist()[:3]]
        if not all(math.isfinite(x) for x in vals):
            raise ValueError(f"Non-finite y126_diag_signs entries in state_dict: {vals!r}.")
        ys_flat = [1 if x >= 0.0 else -1 for x in vals]
    else:
        ys_flat = [1, 1, 1]
    if fit.config.include_type_ii and isinstance(vl_raw, torch.Tensor) and vl_raw.numel() >= 1:
        vl_f = float(vl_raw.detach().cpu().reshape(-1)[0].item())
        if not math.isfinite(vl_f):
            raise ValueError(f"Non-finite vL_sign entry in state_dict: {vl_f!r}.")
        vl_i = 1 if vl_f >= 0.0 else -1
    else:
        vl_i = 1
    return (ys_flat[0], ys_flat[1], ys_flat[2], vl_i)


def _polish_secondary_sector_fit(
    extractor: DifferentiableSpin10MassExtractor,
    *,
    initial_pkg: Any,
    sec_fit: YukawaFitResult,
    sec_tgt: GUTTargetBenchmarks,
    sec_lam: float,
    gates: YukawaAcceptanceGates,
    src_hash: str,
    cfg_hp: YukawaAdaptiveHyperparams,
    n_polish: int,
) -> SecondaryYukawaCandidate | None:
    """Run up to `n_polish` local L-BFGS + 2-loop RG shooting iterations on one bonus sector."""
    from intertwiner.clifford_bridge_proposer import hash_bridge_morphism
    from intertwiner.rg_gauge_yukawa_blackboard import (
        LowEnergyMZBenchmarks,
        refine_gut_targets_from_ir,
        verify_gut_boundary_at_mz,
    )
    from intertwiner.spin10_leptogenesis_cosmo import (
        LeptogenesisCosmoGateConfig,
        evaluate_leptogenesis_and_cosmo,
    )
    from intertwiner.spin10_yukawa_optimizer import optimize_spin10_yukawa_texture

    cur_fit, cur_tgt, cur_lam = sec_fit, sec_tgt, sec_lam
    mz_tgt = LowEnergyMZBenchmarks.nufit60(sec_fit.config.ordering)
    lc_cfg = LeptogenesisCosmoGateConfig(
        enforce_leptogenesis_sign=cfg_hp.enforce_leptogenesis,
        enforce_leptogenesis_magnitude=cfg_hp.enforce_leptogenesis,
        eta_b_min_ratio=cfg_hp.eta_b_min_ratio,
        eta_b_max_ratio=cfg_hp.eta_b_max_ratio,
        sum_mnu_policy=(
            cfg_hp.sum_mnu_policy_io if sec_fit.config.ordering == "IO" else cfg_hp.sum_mnu_policy
        ),
        enforce_kamland_zen_strict=cfg_hp.enforce_kamland_zen_strict,
    )
    best_cand: SecondaryYukawaCandidate | None = None
    best_score: tuple[int, float] = (9, float("inf"))

    for p_idx in range(n_polish):
        if p_idx == 0:
            sec_pkg = initial_pkg
        else:
            if cur_fit.config.lbfgs_steps <= 0:
                break
            local_cfg = dataclasses.replace(
                cur_fit.config, batch_size=1, adam_steps=0, top_k_polish=1,
                lbfgs_steps=min(120, max(40, cur_fit.config.lbfgs_steps)),
                basin_hops=0, seed=sec_fit.config.seed + 17 * p_idx,
            )
            cur_fit = optimize_spin10_yukawa_texture(
                extractor, local_cfg, base_target=cur_tgt, flow_prior=None,
                init_state_dict=cur_fit.state_dict,
            )
            sec_pkg = package_yukawa_fit_as_bridge(
                extractor, cur_fit, target=cur_tgt, gates=gates, source_hash=src_hash
            )
            if not sec_pkg.accepted:
                break

        sec_rt = verify_gut_boundary_at_mz(
            sec_pkg.boundary_export,
            ordering=cur_fit.config.ordering,
            g_gut=cfg_hp.g_gut,
            lam_gut=cur_lam,
            loop_order=cfg_hp.rg_loop_order,
            points_per_segment=cfg_hp.rg_points_per_segment,
            jet_subset="full_flavor_invariants",
            max_mz_chi2_accept=cfg_hp.max_mz_chi2_accept,
            min_higgs_lambda_bound=cfg_hp.min_higgs_lambda_bound,
            intermediate_chain=cfg_hp.intermediate_chain,
            include_sigma_15_2_2=(
                cfg_hp.include_sigma_15_2_2
                if cfg_hp.include_sigma_15_2_2 is not None
                else (cfg_hp.intermediate_chain in ("PS_422", "PS_422D"))
            ),
            enforce_hyper_k_10yr=cfg_hp.enforce_hyper_k_10yr,
            threshold_eta_budget=cfg_hp.threshold_eta_budget,
        )
        if sec_rt.rg_result.hit_landau_pole:
            break
        _, _, lc_checks, lc_syms = evaluate_leptogenesis_and_cosmo(
            sec_pkg.boundary_export, rg_result=sec_rt.rg_result,
            ordering=cur_fit.config.ordering, gate_cfg=lc_cfg,
        )
        merged = sec_rt.bridge.model_copy(update={
            "commuting_checks": list(sec_rt.bridge.commuting_checks) + lc_checks,
            "symbol_dictionary": {**sec_rt.bridge.symbol_dictionary, **lc_syms},
        })
        sec_rt = dataclasses.replace(
            sec_rt, bridge=merged, bridge_hash=hash_bridge_morphism(merged),
            accepted=(sec_rt.accepted and all(c.exact_symbolic_match for c in lc_checks)),
        )
        tier = 0 if (sec_pkg.accepted and sec_rt.accepted) else (1 if sec_rt.accepted else 2)
        score = (tier, sec_rt.chi2_mz_total if math.isfinite(sec_rt.chi2_mz_total) else 1e30)
        if score < best_score or best_cand is None:
            best_score = score
            best_cand = SecondaryYukawaCandidate(uv_package=sec_pkg, fit=cur_fit, round_trip=sec_rt)
        if sec_pkg.accepted and sec_rt.accepted and sec_rt.chi2_mz_total <= 0.65 * cfg_hp.max_mz_chi2_accept:
            break
        if p_idx + 1 < n_polish:
            cur_tgt = refine_gut_targets_from_ir(
                cur_tgt, sec_pkg.boundary_export, sec_rt, damping=cfg_hp.shooting_damping
            )
            final_obs = getattr(sec_rt.rg_result, "final_observables", None) or {}
            ir_lam = float(final_obs.get("lam", cur_lam))
            cur_lam = update_lam_gut_shooting(
                cur_lam, ir_lam, mz_tgt.lam_mz, cfg_hp.min_higgs_lambda_bound
            )

    return best_cand


def evaluate_secondary_sector_fits(
    extractor: DifferentiableSpin10MassExtractor,
    pool: dict[tuple[int, int, int, int], tuple[int, YukawaFitResult, GUTTargetBenchmarks, float]],
    *,
    primary_sector: tuple[int, int, int, int],
    gates: YukawaAcceptanceGates,
    src_hash: str,
    cfg_hp: YukawaAdaptiveHyperparams,
    max_exports: int = 2,
    max_mz_export: float = 250.0,
    polish_shooting_rounds: int = 3,
) -> tuple[SecondaryYukawaCandidate, ...]:
    """Run local L-BFGS shooting + 2-loop RG verification on distinct Stage-2 bonus sectors."""
    if max_exports <= 0 or not pool:
        return ()

    uv_cap = max(cfg_hp.max_chi2_accept * 1.5, 35.0)
    ranked = sorted(
        (
            (s_idx, sec_fit, tgt, lam_g)
            for sec_k, (s_idx, sec_fit, tgt, lam_g) in pool.items()
            if sec_k != primary_sector
            and math.isfinite(sec_fit.chi2_total)
            and sec_fit.chi2_total <= uv_cap
        ),
        key=lambda item: (-item[0], item[1].chi2_total),
    )

    n_polish = max(1, min(polish_shooting_rounds, max(1, cfg_hp.shooting_rounds)))
    out: list[SecondaryYukawaCandidate] = []
    rg_evals = 0
    for _, sec_fit, sec_tgt, sec_lam in ranked:
        if rg_evals >= max_exports:
            break
        sec_pkg = package_yukawa_fit_as_bridge(
            extractor, sec_fit, target=sec_tgt, gates=gates, source_hash=src_hash
        )
        if not sec_pkg.accepted:
            continue
        rg_evals += 1
        best_cand = _polish_secondary_sector_fit(
            extractor, initial_pkg=sec_pkg, sec_fit=sec_fit, sec_tgt=sec_tgt,
            sec_lam=sec_lam, gates=gates, src_hash=src_hash, cfg_hp=cfg_hp, n_polish=n_polish,
        )
        if (
            best_cand is not None
            and math.isfinite(best_cand.round_trip.chi2_mz_total)
            and best_cand.round_trip.chi2_mz_total <= max_mz_export
        ):
            out.append(best_cand)
    return tuple(out)


__all__ = [
    "YukawaAdaptiveHyperparams",
    "evaluate_secondary_sector_fits",
    "extract_fit_sign_sector",
    "format_shooting_telemetry",
    "load_gated_flow_prior",
    "rank_lepto_candidate",
]
