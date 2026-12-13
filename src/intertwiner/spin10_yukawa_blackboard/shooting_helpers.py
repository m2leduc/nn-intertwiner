"""Helpers for Spin(10) Yukawa shooting: flow-prior gating, candidate ranking, and telemetry."""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch

from intertwiner._contracts import GUTYukawaBoundaryExport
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

    from intertwiner.spin10_yukawa_observables import BatchedSpin10YukawaTexture
    from intertwiner.spin10_yukawa_observables.models import YukawaFitConfig

logger = logging.getLogger(__name__)


def load_gated_flow_prior(
    ckpt_root_dir: Path | None,
    extractor: Any,
    cfg: YukawaFitConfig,
    device: torch.device | None,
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


def format_shooting_telemetry(
    best_pkg: Any,
    best_fit: Any,
    best_rt: Any,
    *,
    max_mz_chi2_accept: float,
) -> str:
    """Format one finite-safe structured telemetry line for a completed shooting round."""
    eta_b = getattr(best_pkg, "eta_b", None)
    if eta_b is None:
        lepto = getattr(best_pkg, "leptogenesis", None)
        eta_b = getattr(lepto, "eta_B_total", None)
    sum_mnu = getattr(best_rt, "sum_mnu_ev", None)
    if sum_mnu is None:
        obs_mz = getattr(best_rt, "observables_mz", None)
        sum_mnu = getattr(obs_mz, "sum_mnu_ev", None)
    uv_ok = bool(getattr(best_pkg, "gates_passed", getattr(best_fit, "gates_passed", False)))
    rt_ok = math.isfinite(best_rt.chi2_mz_total) and best_rt.chi2_mz_total <= max_mz_chi2_accept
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


__all__ = [
    "format_shooting_telemetry",
    "load_gated_flow_prior",
    "rank_lepto_candidate",
]
