#!/usr/bin/env python3
"""
Reproducible study & paper archive for the zero-threshold holomorphic Spin(10) M_R3
exclusion knee and bounded Weinberg-Hall heavy-scalar threshold revival (eta_min).

Outputs:
  - <out-prefix>.json : Machine-readable JSON (allow_nan=False) with full metadata & git SHA.
  - <out-prefix>.csv  : Flat CSV of the homotopy exclusion curve for plotting.
  - <out-prefix>.md   : Publication-ready Markdown report with tables & physical scope notes.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from intertwiner._shared import sanitize_json
from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
from intertwiner.spin10_leptogenesis_cosmo import evaluate_flavored_leptogenesis
from intertwiner.spin10_unification_proton import (
    IntermediateChain,
    run_two_stage_coupled_gut_to_ir_rg,
    solve_optimal_threshold_envelope,
)
from intertwiner.spin10_yukawa_blackboard.models import (
    YukawaAcceptanceGates,
    package_yukawa_fit_as_bridge,
)
from intertwiner.spin10_yukawa_observables import (
    DifferentiableSpin10MassExtractor,
    GUTTargetBenchmarks,
    TextureMode,
)
from intertwiner.spin10_yukawa_optimizer import OptimizerConfig, optimize_spin10_yukawa_texture

DEFAULT_CAPS_GEV: tuple[float, ...] = (1e13, 2e12, 1e12, 5e11, 3e11, 1.54e11, 5e10, 1.92e10)
DEFAULT_ETAS: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 1.6)


def _git_head_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _summarize_fit(
    ex: DifferentiableSpin10MassExtractor,
    fit: Any,
    tgt: GUTTargetBenchmarks,
    *,
    cap_gev: float,
    seed: int,
    label: str,
) -> dict[str, Any]:
    pkg = package_yukawa_fit_as_bridge(ex, fit, target=tgt, gates=YukawaAcceptanceGates())
    lepto = evaluate_flavored_leptogenesis(
        pkg.boundary_export, solver_mode="analytic_bdp", include_n2_contribution=True
    )
    b = fit.chi2_breakdown
    obs = fit.observables_summary
    m_nud3 = float(torch.linalg.svdvals(torch.tensor(fit.M_nu_D))[0].item())
    return {
        "label": label,
        "seed": seed,
        "cap_gev": float(cap_gev),
        "mode": fit.config.mode,
        "include_type_ii": bool(fit.config.include_type_ii),
        "chi2_gut": float(fit.chi2_total),
        "loss_total": float(fit.loss_total),
        "chi2_u": float(b["chi2_u"]),
        "chi2_d": float(b["chi2_d"]),
        "chi2_e": float(b["chi2_e"]),
        "chi2_ckm": float(b["chi2_ckm"]),
        "chi2_dm": float(b["chi2_dm"]),
        "chi2_pmns": float(b["chi2_pmns"]),
        "m_u_gev": [float(x) for x in obs["m_u_gev"]],
        "m_d_gev": [float(x) for x in obs["m_d_gev"]],
        "m_e_gev": [float(x) for x in obs["m_e_gev"]],
        "m_R_gev": [float(x) for x in obs["m_R_gev"]],
        "log10_mr1_gev": math.log10(max(float(obs["m_R_gev"][0]), 1.0)),
        "log10_mr3_gev": math.log10(max(float(obs["m_R_gev"][2]), 1.0)),
        "m_nuD3_gev": m_nud3,
        "max_y126_spec": float(fit.viability.max_y126_spec),
        "type_ii_fraction": float(fit.viability.type_ii_fraction),
        "eta_b_x1e10": float(lepto.eta_B_total * 1e10),
    }


def _collect_threshold_envelopes(etas: tuple[float, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    chains: tuple[tuple[IntermediateChain, bool], ...] = (("PS_422", True), ("LR_3221", False))
    for chain, sig15 in chains:
        for hk in (False, True):
            for eta in etas:
                sol = solve_optimal_threshold_envelope(
                    chain, eta_budget=eta, include_sigma_15_2_2=sig15, enforce_hyper_k_10yr=hk
                )
                u = sol.unification
                rows.append({
                    "chain": chain,
                    "include_sigma_15_2_2": sig15,
                    "proton_gate": "hyper_k_10yr" if hk else "super_k",
                    "eta_budget": float(eta),
                    "eta_max_used": float(sol.spec.max_abs_eta_used()),
                    "mass_ratio_lo": math.exp(-eta),
                    "mass_ratio_hi": math.exp(eta),
                    "log10_m_i_gev": float(u.log10_m_i_gev),
                    "log10_m_gut_gev": float(u.log10_m_gut_gev),
                    "alpha_gut_inv": float(u.alpha_gut_inv),
                    "log10_tau_p_yr": float(sol.log10_tau_p_yr),
                    "stage1_mr3_cap_gev": float(sol.stage1_mr3_cap_gev),
                    "clears_2e12_knee": bool(sol.stage1_mr3_cap_gev >= 2.0e12),
                })
    return rows


def _render_markdown(payload: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Zero-Threshold Holomorphic Spin(10) M_R3 Exclusion Knee & Weinberg-Hall Threshold Revival",
        "",
        f"- **Generated (UTC):** `{payload['generated_utc']}`",
        f"- **Git Commit:** `{payload['git_sha']}`",
        f"- **Device:** `{payload['device']}` | **Seeds:** `{payload['seeds']}`",
        "- **Physical Scope:** Holomorphic ($U(1)_{\\mathrm{PQ}}$-symmetric) minimal $10_H + \\overline{126}_H (+ 120_H)$ "
        "(single $Y_{10}$ without conjugate $10_H^*$ coupling) under exact 2-loop Stage-1 + SM RG with "
        "Majorana perturbativity $\\|f_R(M_{\\mathrm{GUT}})\\|_2 \\le \\sqrt{4\\pi}$.",
        "",
        "## 1. Continuation Homotopy Exclusion Curve (`M3_10_126_120_scpv | NO | TypeI+II`, `eta = 0.0`)",
        "",
        "| `max_mr3_gev` | Best `chi2_gut` | `chi2_u` | `chi2_d` | `m_t` (GeV) | `m_s` (GeV) | `m_nuD3` (GeV) | `||Y126||_2` | `log10 M_R1` | `eta_B x 1e10` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    by_cap: dict[float, list[dict[str, Any]]] = {}
    for row in payload["homotopy_curve"]:
        by_cap.setdefault(float(row["cap_gev"]), []).append(row)
    for cap in sorted(by_cap, reverse=True):
        best = min(by_cap[cap], key=lambda r: float(r["chi2_gut"]))
        lines.append(
            f"| `{cap:.2e}` | `{best['chi2_gut']:.2f}` | `{best['chi2_u']:.1f}` | `{best['chi2_d']:.1f}` | "
            f"`{best['m_u_gev'][2]:.2f}` | `{best['m_d_gev'][1]:.4f}` | `{best['m_nuD3_gev']:.2f}` | "
            f"`{best['max_y126_spec']:.2f}` | `{best['log10_mr1_gev']:.2f}` | `{best['eta_b_x1e10']:+.3f}` |"
        )

    lines.extend([
        "",
        "## 2. Falsification Ablations at Zero-Threshold `PS_422 (sig15=True)` Cap (`1.54e11 GeV`)",
        "",
        "| Variant | `chi2_gut` | `chi2_u` | `chi2_d` | `m_nuD3` (GeV) | `||Y126||_2` | `log10 M_R3` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in payload["falsification_ablations"]:
        lines.append(
            f"| `{row['label']}` | `{row['chi2_gut']:.2f}` | `{row['chi2_u']:.1f}` | `{row['chi2_d']:.1f}` | "
            f"`{row['m_nuD3_gev']:.2f}` | `{row['max_y126_spec']:.2f}` | `{row['log10_mr3_gev']:.2f}` |"
        )

    lines.extend([
        "",
        "## 3. Multiplet-Exact Weinberg-Hall Heavy-Scalar Threshold Envelope (`210 + 126bar + 120 + 10`)",
        "",
        "| Chain | Proton Gate | `eta` | `M_S/M` range | `log10 M_I` | `log10 M_GUT` | `log10 tau_p` | `M_R3_cap` (GeV) | Clears `2e12` Knee |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ])
    for env in payload["threshold_envelopes"]:
        lines.append(
            f"| `{env['chain']}` (sig15={env['include_sigma_15_2_2']}) | `{env['proton_gate']}` | "
            f"`{env['eta_budget']:.2f}` | `[{env['mass_ratio_lo']:.2f}, {env['mass_ratio_hi']:.2f}]` | "
            f"`{env['log10_m_i_gev']:.3f}` | `{env['log10_m_gut_gev']:.3f}` | `{env['log10_tau_p_yr']:.2f}` | "
            f"`{env['stage1_mr3_cap_gev']:.2e}` | `{env['clears_2e12_knee']}` |"
        )

    rev = payload["threshold_revival_smoke"]
    lines.extend([
        "",
        "## 4. End-to-End Stage-1 + 2-Loop IR Revival Check (`PS_422 + Sigma(15,2,2)`, `eta = 0.50`, Hyper-K 10yr)",
        "",
        f"- `M_R3_cap = {rev['cap_gev']:.2e} GeV`, `chi2_gut = {rev['chi2_gut']:.2f}`, "
        f"`||f_R(M_GUT)||_2 = {rev['stage1_fR_norm_gut']:.3f}` (perturbative=`{rev['stage1_fR_perturbative']}`), "
        f"`hit_landau_pole = {rev['hit_landau_pole']}`, `log10_tau_p = {rev['log10_tau_p_yr']:.2f}`, "
        f"`log10_M_R1 = {rev['log10_mr1_gev']:.2f}`, `eta_B x 1e10 = {rev['eta_b_x1e10']:+.3f}`.",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--seeds", default="1001,1002", help="Comma-separated seed list for homotopy sweep")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--adam-steps", type=int, default=600)
    ap.add_argument("--lbfgs-steps", type=int, default=120)
    ap.add_argument("--basin-hops", type=int, default=2)
    ap.add_argument(
        "--out-prefix",
        default="blackboard_checkpoints/reports/zero_threshold_mr3_exclusion",
        help="Output path prefix for .json, .csv, and .md artifacts",
    )
    args = ap.parse_args(argv)

    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    ex = DifferentiableSpin10MassExtractor(Spin10YukawaBasis(device=dev)).to(dev)

    # 1. Continuation homotopy sweep
    homotopy_rows: list[dict[str, Any]] = []
    for seed in seeds:
        prev_sd: dict[str, torch.Tensor] | None = None
        for idx, cap in enumerate(DEFAULT_CAPS_GEV):
            tgt = GUTTargetBenchmarks.nufit60("NO", max_mr3_gev=cap)
            cfg = OptimizerConfig(
                mode="M3_10_126_120_scpv",
                ordering="NO",
                include_type_ii=True,
                batch_size=args.batch_size,
                adam_steps=args.adam_steps if idx == 0 else max(300, args.adam_steps // 2),
                lbfgs_steps=args.lbfgs_steps,
                basin_hops=args.basin_hops,
                seed=seed,
            )
            fit = optimize_spin10_yukawa_texture(ex, cfg, base_target=tgt, init_state_dict=prev_sd)
            prev_sd = fit.state_dict
            row = _summarize_fit(ex, fit, tgt, cap_gev=cap, seed=seed, label=f"homotopy_s{seed}")
            homotopy_rows.append(row)
            print(
                f"[homotopy seed={seed}] cap={cap:.2e} | c2={row['chi2_gut']:7.2f} "
                f"(u={row['chi2_u']:5.1f}, d={row['chi2_d']:5.1f}) | m_t={row['m_u_gev'][2]:5.2f} "
                f"m_s={row['m_d_gev'][1]:.4f} | mr3={row['m_R_gev'][2]:.2e}",
                flush=True,
            )

    # 2. Falsification ablations at PS_422 zero-threshold cap
    ps_cap = 1.54e11
    falsification_rows: list[dict[str, Any]] = []
    ablation_specs: tuple[tuple[str, TextureMode, float], ...] = (
        ("M1_10_126 (TypeI+II)", "M1_10_126", math.sqrt(4.0 * math.pi / 6.0)),
        ("M3_10_126_120_scpv (TypeI+II)", "M3_10_126_120_scpv", math.sqrt(4.0 * math.pi / 6.0)),
        ("full_10_126_120 (TypeI+II)", "full_10_126_120", math.sqrt(4.0 * math.pi / 6.0)),
        ("M3 relaxed ||Y126||_2<=sqrt(4pi)", "M3_10_126_120_scpv", math.sqrt(4.0 * math.pi)),
    )
    for lbl, mode, y126_cap in ablation_specs:
        tgt_ab = GUTTargetBenchmarks.nufit60("NO", max_mr3_gev=ps_cap, max_yukawa_126_spec=y126_cap)
        cfg_ab = OptimizerConfig(
            mode=mode, ordering="NO", include_type_ii=True,
            batch_size=args.batch_size, adam_steps=args.adam_steps,
            lbfgs_steps=args.lbfgs_steps, basin_hops=args.basin_hops, seed=seeds[0],
        )
        fit_ab = optimize_spin10_yukawa_texture(ex, cfg_ab, base_target=tgt_ab)
        row_ab = _summarize_fit(ex, fit_ab, tgt_ab, cap_gev=ps_cap, seed=seeds[0], label=lbl)
        falsification_rows.append(row_ab)
        print(f"[ablation] {lbl:34s} | c2={row_ab['chi2_gut']:7.2f} | y126={row_ab['max_y126_spec']:.2f}", flush=True)

    # 3. Multiplet-exact Weinberg-Hall threshold envelopes
    env_rows = _collect_threshold_envelopes(DEFAULT_ETAS)

    # 4. End-to-end revival smoke at eta = 0.50 on PS_422 + Sigma(15,2,2) (Hyper-K 10yr)
    env_rev = solve_optimal_threshold_envelope(
        "PS_422", eta_budget=0.50, include_sigma_15_2_2=True, enforce_hyper_k_10yr=True
    )
    tgt_rev = GUTTargetBenchmarks.nufit60("NO", max_mr3_gev=env_rev.stage1_mr3_cap_gev)
    cfg_rev = OptimizerConfig(
        mode="M3_10_126_120_scpv", ordering="NO", include_type_ii=True,
        batch_size=args.batch_size, adam_steps=args.adam_steps,
        lbfgs_steps=args.lbfgs_steps, basin_hops=args.basin_hops, seed=seeds[0],
    )
    fit_rev = optimize_spin10_yukawa_texture(ex, cfg_rev, base_target=tgt_rev)
    pkg_rev = package_yukawa_fit_as_bridge(ex, fit_rev, target=tgt_rev, gates=YukawaAcceptanceGates())
    rg_rev = run_two_stage_coupled_gut_to_ir_rg(
        pkg_rev.boundary_export,
        chain="PS_422",
        include_sigma_15_2_2=True,
        loop_order=2,
        enforce_hyper_k_10yr=True,
        ordering="NO",
        threshold_eta_budget=0.50,
    )
    rev_summary = _summarize_fit(
        ex, fit_rev, tgt_rev, cap_gev=env_rev.stage1_mr3_cap_gev, seed=seeds[0], label="ps422_eta0.50_revival"
    )
    rev_summary.update({
        "threshold_eta_budget": 0.50,
        "threshold_eta_max_used": float(rg_rev.threshold_eta_max_used),
        "stage1_fR_norm_gut": float(rg_rev.stage1_fR_norm_gut),
        "stage1_fR_perturbative": bool(rg_rev.stage1_fR_perturbative),
        "hit_landau_pole": bool(rg_rev.coupled_rg.hit_landau_pole),
        "stage1_violation": rg_rev.stage1_violation,
        "log10_tau_p_yr": math.log10(max(float(rg_rev.proton_decay.tau_e_pi0_yr), 1.0)),
    })
    print(
        f"[revival eta=0.50] c2_gut={rev_summary['chi2_gut']:.2f} | ||f_R||_2={rev_summary['stage1_fR_norm_gut']:.3f} "
        f"(pert={rev_summary['stage1_fR_perturbative']}) | landau={rev_summary['hit_landau_pole']} | "
        f"lgTauP={rev_summary['log10_tau_p_yr']:.2f}",
        flush=True,
    )

    payload = sanitize_json({
        "generated_utc": datetime.now(UTC).isoformat(),
        "git_sha": _git_head_sha(),
        "cli_args": sys.argv[1:],
        "device": str(dev),
        "seeds": seeds,
        "homotopy_curve": homotopy_rows,
        "falsification_ablations": falsification_rows,
        "threshold_envelopes": env_rows,
        "threshold_revival_smoke": rev_summary,
    })

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    csv_path = out_prefix.with_suffix(".csv")
    md_path = out_prefix.with_suffix(".md")

    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    csv_cols = [
        "seed", "cap_gev", "chi2_gut", "loss_total", "chi2_u", "chi2_d", "chi2_e",
        "chi2_ckm", "chi2_dm", "chi2_pmns", "m_nuD3_gev", "max_y126_spec",
        "type_ii_fraction", "log10_mr1_gev", "log10_mr3_gev", "eta_b_x1e10",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_cols)
        writer.writeheader()
        for row in homotopy_rows:
            writer.writerow({k: row[k] for k in csv_cols})
    md_path.write_text(_render_markdown(payload), encoding="utf-8")
    print(f"Wrote {json_path}, {csv_path}, {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
