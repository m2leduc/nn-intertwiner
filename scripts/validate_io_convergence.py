#!/usr/bin/env python3
"""Multi-seed Inverted Ordering (IO) convergence validation for M3_10_126_120_scpv (Type-I & Type-I+II)."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
from intertwiner.rg_gauge_yukawa_blackboard import LowEnergyMZBenchmarks, extract_ordered_observables
from intertwiner.spin10_yukawa_blackboard.proposal import YukawaProposalAddon
from intertwiner.spin10_yukawa_blackboard.shooting_helpers import (
    YukawaAdaptiveHyperparams,
    _ast_rat_float,
    extract_fit_sign_sector,
)
from intertwiner.spin10_yukawa_observables import DifferentiableSpin10MassExtractor


def _run_io_seed(
    *,
    basis: Spin10YukawaBasis,
    extractor: DifferentiableSpin10MassExtractor,
    use_t2: bool,
    seed: int,
    hp: YukawaAdaptiveHyperparams,
    dev: torch.device,
) -> dict[str, Any]:
    seesaw_label = "TypeI+II" if use_t2 else "TypeI"
    addon = YukawaProposalAddon(hyperparams=hp, ckpt_root_dir=None, seed=seed, device=dev)
    addon._basis = basis
    addon._extractor = extractor
    target_key = ("M3_10_126_120_scpv", "IO", use_t2, 0.0)
    addon._cursor = addon._grid.index(target_key)

    t0 = time.perf_counter()
    res = addon.propose_with_shooting([], set())
    dt = time.perf_counter() - t0

    rt = res.round_trip
    rt_sym = getattr(rt.bridge, "symbol_dictionary", None) or {}
    rg_obs = getattr(getattr(rt, "rg_result", None), "final_observables", None) or {}
    mz_tgt = LowEnergyMZBenchmarks.nufit60("IO")

    uv_obs = extract_ordered_observables(
        rt.rg_result.states[0],
        ordering="IO",
        v_ew_gev=res.uv_package.boundary_export.v_ew_gev,
        M_L_gev=None,
    )

    eta_e10 = _ast_rat_float(rt_sym, "Lepto_Eta_B_x1e10")
    sum_mev = _ast_rat_float(rt_sym, "Cosmo_Sum_Mnu_meV", "RG_IR_Sum_Mnu_meV")
    if sum_mev is None and "m_nu_ev" in rg_obs:
        sum_mev = 1e3 * sum(float(x) for x in rg_obs["m_nu_ev"])
    m_bb_mev = _ast_rat_float(rt_sym, "RG_IR_M_BetaBeta_meV", "Cosmo_M_BetaBeta_meV")
    if m_bb_mev is None and "m_betabeta_ev" in rg_obs:
        m_bb_mev = 1e3 * float(rg_obs["m_betabeta_ev"])

    brk = {
        k: round(float(v), 3) if math.isfinite(float(v)) else None
        for k, v in rt.chi2_mz_breakdown.items()
    }
    failing = [
        f"{c.source_op}:{c.discrepancy_norm:.3g}"
        for c in rt.bridge.commuting_checks
        if not c.exact_symbolic_match
    ]

    ir_dm21 = float(rg_obs.get("dm21_sq_ev2", float("nan")))
    ir_dm32 = float(rg_obs.get("dm32_sq_ev2", float("nan")))
    ir_s12 = float(rg_obs.get("pmns_sin2_12", float("nan")))
    ir_s23 = float(rg_obs.get("pmns_sin2_23", float("nan")))
    ir_s13 = float(rg_obs.get("pmns_sin2_13", float("nan")))

    uv_dm21 = float(uv_obs.get("dm21_sq_ev2", float("nan")))
    uv_s12 = float(uv_obs.get("pmns_sin2_12", float("nan")))

    pull_dm21 = (
        (math.log(max(ir_dm21, 1e-30)) - math.log(mz_tgt.dm21_sq_ev2))
        / (mz_tgt.err_dm21_sq / mz_tgt.dm21_sq_ev2)
        if math.isfinite(ir_dm21) and ir_dm21 > 0.0
        else None
    )
    pull_s12 = (
        (ir_s12 - mz_tgt.pmns_sin2_12) / mz_tgt.err_pmns_sin2_12
        if math.isfinite(ir_s12)
        else None
    )
    ord_ok = not any("neutrino_ordering_sign" in f for f in failing)

    chi2_mz = float(rt.chi2_mz_total) if math.isfinite(rt.chi2_mz_total) else None
    chi2_gut = float(res.fit.chi2_total) if math.isfinite(res.fit.chi2_total) else None
    return {
        "seesaw": seesaw_label,
        "seed": seed,
        "sign_sector": list(extract_fit_sign_sector(res.fit)),
        "uv_accepted": bool(res.uv_package.accepted),
        "rt_accepted": bool(rt.accepted),
        "all_gates_passed": bool(res.uv_package.accepted and rt.accepted and not failing),
        "ordering_preserved": ord_ok,
        "chi2_gut": round(chi2_gut, 3) if chi2_gut is not None else None,
        "chi2_mz": round(chi2_mz, 3) if chi2_mz is not None else None,
        "chi2_mz_history": [round(float(x), 2) if math.isfinite(x) else None for x in res.chi2_mz_history],
        "breakdown": brk,
        "uv_dm21_sq_ev2": round(uv_dm21, 7) if math.isfinite(uv_dm21) else None,
        "ir_dm21_sq_ev2": round(ir_dm21, 7) if math.isfinite(ir_dm21) else None,
        "ir_dm32_sq_ev2": round(ir_dm32, 6) if math.isfinite(ir_dm32) else None,
        "uv_pmns_sin2_12": round(uv_s12, 4) if math.isfinite(uv_s12) else None,
        "ir_pmns_sin2_12": round(ir_s12, 4) if math.isfinite(ir_s12) else None,
        "ir_pmns_sin2_23": round(ir_s23, 4) if math.isfinite(ir_s23) else None,
        "ir_pmns_sin2_13": round(ir_s13, 5) if math.isfinite(ir_s13) else None,
        "pull_dm21": round(pull_dm21, 2) if pull_dm21 is not None else None,
        "pull_pmns_sin2_12": round(pull_s12, 2) if pull_s12 is not None else None,
        "eta_B_x1e10": round(eta_e10, 4) if eta_e10 is not None else None,
        "sum_mnu_mev": round(sum_mev, 2) if sum_mev is not None else None,
        "m_bb_mev": round(m_bb_mev, 2) if m_bb_mev is not None else None,
        "shooting_iters": res.shooting_iterations_run,
        "failing_checks": failing,
        "elapsed_sec": round(dt, 2),
    }


def _render_markdown(rows: list[dict[str, Any]], *, meta: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Inverted Ordering (`IO`) Multi-Seed Convergence Validation (`M3_10_126_120_scpv`)",
        "",
        f"- **Generated (UTC):** {meta['generated_at_utc']}",
        f"- **Tag:** `{meta['tag']}`",
        f"- **Chain / Loop Order:** `{meta['chain']}` (2-loop coupled SM + nuSM RG, `sum_mnu_policy_io=planck_2018`)",
        f"- **Optimizer Config:** `batch_size={meta['batch_size']}`, `adam_steps={meta['adam_steps']}`, "
        f"`top_k_polish={meta['top_k_polish']}`, `lbfgs_steps={meta['lbfgs_steps']}`, "
        f"`basin_hops={meta['basin_hops']}`, `shooting_rounds={meta['shooting_rounds']}`",
        f"- **Total Wall Time:** `{meta['total_elapsed_sec']:.1f}s` across `{len(rows)}` runs",
        "",
    ]
    for seesaw_label in ("TypeI", "TypeI+II"):
        sub = [r for r in rows if r["seesaw"] == seesaw_label]
        if not sub:
            continue
        c_vals = [r["chi2_mz"] for r in sub if r["chi2_mz"] is not None]
        best_c2 = min(c_vals) if c_vals else float("nan")
        med_c2 = statistics.median(c_vals) if c_vals else float("nan")
        n_le35 = sum(1 for r in sub if r["chi2_mz"] is not None and r["chi2_mz"] <= 35.0)
        n_ord = sum(1 for r in sub if r["ordering_preserved"])
        n_pass = sum(1 for r in sub if r["all_gates_passed"])
        lines.extend([
            f"## `M3_10_126_120_scpv | IO | {seesaw_label}` Summary",
            "",
            f"- **Seeds:** {len(sub)} | **IO Ordering Preserved:** {n_ord}/{len(sub)} | "
            f"**`chi2_MZ <= 35`:** {n_le35}/{len(sub)} | **Full Gate Pass:** {n_pass}/{len(sub)}",
            f"- **Best `chi2_MZ`:** `{best_c2:.2f}` | **Median `chi2_MZ`:** `{med_c2:.2f}`",
            "",
            "| Seed | Sector | `chi2_GUT` | `chi2_MZ` | `chi2_dm` | `chi2_pmns` | `uv->ir dm21` (1e-5) | `uv->ir s12^2` | `sum_mnu` (meV) | `eta_B` (1e-10) | Ord OK | Pass |",
            "|---:|---|---:|---:|---:|---:|---|---|---:|---:|---|---|",
        ])
        for r in sub:
            b = r["breakdown"]
            dm_s = f"{r['uv_dm21_sq_ev2']*1e5:.2f}->{r['ir_dm21_sq_ev2']*1e5:.2f}" if (r["uv_dm21_sq_ev2"] and r["ir_dm21_sq_ev2"]) else "nan"
            s12_s = f"{r['uv_pmns_sin2_12']:.3f}->{r['ir_pmns_sin2_12']:.3f}" if (r["uv_pmns_sin2_12"] is not None and r["ir_pmns_sin2_12"] is not None) else "nan"
            eta_s = f"{r['eta_B_x1e10']:+.3f}" if r["eta_B_x1e10"] is not None else "nan"
            mnu_s = f"{r['sum_mnu_mev']:.1f}" if r["sum_mnu_mev"] is not None else "nan"
            lines.append(
                f"| {r['seed']} | `{r['sign_sector']}` | {r['chi2_gut']} | {r['chi2_mz']} | "
                f"{b.get('chi2_dm')} | {b.get('chi2_pmns')} | `{dm_s}` | `{s12_s}` | "
                f"{mnu_s} | {eta_s} | {r['ordering_preserved']} | {r['all_gates_passed']} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-seed IO convergence validation for M3.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[3101, 3102, 3103, 3104, 3105, 3106])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--adam-steps", type=int, default=700)
    parser.add_argument("--top-k-polish", type=int, default=6)
    parser.add_argument("--lbfgs-steps", type=int, default=100)
    parser.add_argument("--basin-hops", type=int, default=3)
    parser.add_argument("--shooting-rounds", type=int, default=8)
    parser.add_argument("--tag", type=str, default="baseline_post_bac2f04")
    parser.add_argument("--out-stem", type=str, default="io_convergence_validation")
    parser.add_argument("--out-dir", type=Path, default=Path("blackboard_checkpoints/reports"))
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    basis = Spin10YukawaBasis(device=dev)
    extractor = DifferentiableSpin10MassExtractor(basis).to(dev)

    hp = YukawaAdaptiveHyperparams(
        batch_size=args.batch_size,
        adam_steps=args.adam_steps,
        top_k_polish=args.top_k_polish,
        lbfgs_steps=args.lbfgs_steps,
        basin_hops=args.basin_hops,
        shooting_rounds=args.shooting_rounds,
        intermediate_chain="PS_422",
        enforce_leptogenesis=True,
        max_secondary_sector_exports=0,
    )

    t_all = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for use_t2 in (False, True):
        for seed in args.seeds:
            row = _run_io_seed(
                basis=basis,
                extractor=extractor,
                use_t2=use_t2,
                seed=seed,
                hp=hp,
                dev=dev,
            )
            rows.append(row)
            print(
                f"[IO|{row['seesaw']:8s}] seed={seed} | chi2_gut={row['chi2_gut']} "
                f"chi2_mz={row['chi2_mz']} dm={row['breakdown'].get('chi2_dm')} "
                f"pmns={row['breakdown'].get('chi2_pmns')} ord={row['ordering_preserved']} "
                f"eta={row['eta_B_x1e10']} pass={row['all_gates_passed']} ({row['elapsed_sec']}s)",
                flush=True,
            )

    total_sec = time.perf_counter() - t_all
    meta = {
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "tag": args.tag,
        "chain": "PS_422",
        "seeds": list(args.seeds),
        "batch_size": args.batch_size,
        "adam_steps": args.adam_steps,
        "top_k_polish": args.top_k_polish,
        "lbfgs_steps": args.lbfgs_steps,
        "basin_hops": args.basin_hops,
        "shooting_rounds": args.shooting_rounds,
        "total_elapsed_sec": round(total_sec, 2),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / f"{args.out_stem}.json"
    md_path = args.out_dir / f"{args.out_stem}.md"
    json_path.write_text(
        json.dumps({"meta": meta, "runs": rows}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(_render_markdown(rows, meta=meta), encoding="utf-8")
    print(f"Saved {json_path} and {md_path} ({total_sec:.1f}s total).", flush=True)


if __name__ == "__main__":
    main()
