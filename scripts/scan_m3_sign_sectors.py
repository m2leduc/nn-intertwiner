#!/usr/bin/env python3
"""All-8 Sylvester inertia sign-sector scan for M3_10_126_120_scpv|NO (Type-I & Type-I+II)."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
from intertwiner.spin10_yukawa_blackboard.proposal import YukawaProposalAddon
from intertwiner.spin10_yukawa_blackboard.shooting_helpers import (
    YukawaAdaptiveHyperparams,
    _ast_rat_float,
    extract_fit_sign_sector,
)
from intertwiner.spin10_yukawa_observables import DifferentiableSpin10MassExtractor

ALL_8_Y126_SECTORS: tuple[tuple[int, int, int], ...] = tuple(
    (s0, s1, s2) for s0, s1, s2 in itertools.product((1, -1), repeat=3)
)


def _inertia_signature(sec3: tuple[int, int, int]) -> str:
    n_pos = sum(1 for s in sec3 if s > 0)
    n_neg = 3 - n_pos
    return f"({n_pos}+,{n_neg}-)"


def _fmt_sec3(sec3: tuple[int, int, int]) -> str:
    return "(" + ",".join("+" if s > 0 else "-" for s in sec3) + ")"


def _extract_run_metrics(
    res: Any,
    *,
    requested_sector: tuple[int, int, int, int],
    seesaw_label: str,
    seed: int,
    elapsed_sec: float,
) -> dict[str, Any]:
    rt = res.round_trip
    rt_sym = getattr(rt.bridge, "symbol_dictionary", None) or {}
    uv_sym = getattr(res.uv_package.bridge, "symbol_dictionary", None) or {}
    rg_obs = getattr(getattr(rt, "rg_result", None), "final_observables", None) or {}

    eta_e10 = _ast_rat_float(rt_sym, "Lepto_Eta_B_x1e10")
    eta_n1_e10 = _ast_rat_float(rt_sym, "Lepto_Eta_B_N1_x1e10")
    eta_n2_e10 = _ast_rat_float(rt_sym, "Lepto_Eta_B_N2_x1e10")
    sum_mev = _ast_rat_float(rt_sym, "Cosmo_Sum_Mnu_meV", "RG_IR_Sum_Mnu_meV")
    if sum_mev is None and "m_nu_ev" in rg_obs:
        sum_mev = 1e3 * sum(float(x) for x in rg_obs["m_nu_ev"])
    log10_tau_p = _ast_rat_float(rt_sym, "Proton_Log10_Tau_e_pi0_Yr", "Proton_Log10_Tau_Yr")
    dcp_deg = _ast_rat_float(rt_sym, "Yukawa_PMNS_DeltaCP_Deg") or _ast_rat_float(
        uv_sym, "Yukawa_PMNS_DeltaCP_Deg"
    )
    failing = [
        f"{c.source_op}:{c.discrepancy_norm:.3g}"
        for c in rt.bridge.commuting_checks
        if not c.exact_symbolic_match
    ]
    actual_sec = extract_fit_sign_sector(res.fit)
    chi2_mz = float(rt.chi2_mz_total) if math.isfinite(rt.chi2_mz_total) else None
    chi2_gut = float(res.fit.chi2_total) if math.isfinite(res.fit.chi2_total) else None
    chi2_le_35_pos_eta = (
        chi2_mz is not None and chi2_mz <= 35.0 and eta_e10 is not None and eta_e10 > 0.0
    )
    return {
        "seesaw": seesaw_label,
        "y126_sector": list(requested_sector[:3]),
        "y126_sector_str": _fmt_sec3(requested_sector[:3]),
        "inertia": _inertia_signature(requested_sector[:3]),
        "vl_sign": requested_sector[3],
        "actual_sector": list(actual_sec),
        "seed": seed,
        "uv_accepted": bool(res.uv_package.accepted),
        "rt_accepted": bool(rt.accepted),
        "all_gates_passed": bool(res.uv_package.accepted and rt.accepted and not failing),
        "chi2_le_35_and_eta_pos": chi2_le_35_pos_eta,
        "chi2_gut": round(chi2_gut, 3) if chi2_gut is not None else None,
        "chi2_mz": round(chi2_mz, 3) if chi2_mz is not None else None,
        "eta_B_x1e10": round(eta_e10, 4) if eta_e10 is not None else None,
        "eta_B_N1_x1e10": round(eta_n1_e10, 4) if eta_n1_e10 is not None else None,
        "eta_B_N2_x1e10": round(eta_n2_e10, 4) if eta_n2_e10 is not None else None,
        "sum_mnu_mev": round(sum_mev, 2) if sum_mev is not None else None,
        "log10_tau_p": round(log10_tau_p, 3) if log10_tau_p is not None else None,
        "delta_cp_deg": round(dcp_deg, 2) if dcp_deg is not None else None,
        "shooting_iters": res.shooting_iterations_run,
        "failing_checks": failing,
        "elapsed_sec": round(elapsed_sec, 2),
    }


def _render_markdown(rows: list[dict[str, Any]], *, meta: dict[str, Any]) -> str:
    lines: list[str] = [
        "# All-8 Sylvester Inertia Sign-Sector Scan (`M3_10_126_120_scpv | NO`)",
        "",
        f"- **Generated (UTC):** {meta['generated_at_utc']}",
        f"- **Chain / Loop Order:** `{meta['chain']}` (2-loop coupled SM + nuSM RG, `include_n2_contribution=True`)",
        f"- **Optimizer Config:** `batch_size={meta['batch_size']}`, `adam_steps={meta['adam_steps']}`, "
        f"`top_k_polish={meta['top_k_polish']}`, `lbfgs_steps={meta['lbfgs_steps']}`, "
        f"`basin_hops={meta['basin_hops']}`, `shooting_rounds={meta['shooting_rounds']}` (cold-start + Part 1 portfolio shooting)",
        f"- **Total Wall Time:** `{meta['total_elapsed_sec']:.1f}s` across `{len(rows)}` sector runs",
        "",
    ]

    for seesaw_label in ("TypeI", "TypeI+II"):
        sub = [r for r in rows if r["seesaw"] == seesaw_label]
        if not sub:
            continue
        lines.extend([
            f"## {seesaw_label} (`M3_10_126_120_scpv | NO | {seesaw_label} | delta_pred`)",
            "",
            "| Sector `y126` | Inertia | `vL` | Runs | Full Pass | `chi2<=35 & eta>0` | Best `chi2_MZ` | Best `eta_B (1e-10)` | `sum_mnu (meV)` | `log10(tau_p)` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for sec3 in ALL_8_Y126_SECTORS:
            s_rows = [r for r in sub if tuple(r["y126_sector"]) == sec3]
            if not s_rows:
                continue
            vl_vals = sorted({r["vl_sign"] for r in s_rows})
            vl_str = "+1" if vl_vals == [1] else ("-1" if vl_vals == [-1] else "±1")
            n_full = sum(1 for r in s_rows if r["all_gates_passed"])
            n_viable = sum(1 for r in s_rows if r["chi2_le_35_and_eta_pos"])
            # Pick best row: full pass first, then chi2<=35 & eta>0, then lowest chi2_mz
            best = min(
                s_rows,
                key=lambda r: (
                    0 if r["all_gates_passed"] else (1 if r["chi2_le_35_and_eta_pos"] else 2),
                    r["chi2_mz"] if r["chi2_mz"] is not None else 1e30,
                ),
            )
            c2_s = f"{best['chi2_mz']:.2f}" if best["chi2_mz"] is not None else "nan"
            eta_s = f"{best['eta_B_x1e10']:+.3f}" if best["eta_B_x1e10"] is not None else "nan"
            mnu_s = f"{best['sum_mnu_mev']:.1f}" if best["sum_mnu_mev"] is not None else "nan"
            tau_s = f"{best['log10_tau_p']:.2f}" if best["log10_tau_p"] is not None else "nan"
            lines.append(
                f"| `{_fmt_sec3(sec3)}` | `{_inertia_signature(sec3)}` | `{vl_str}` | {len(s_rows)} | "
                f"{n_full}/{len(s_rows)} | {n_viable}/{len(s_rows)} | {c2_s} | {eta_s} | {mnu_s} | {tau_s} |"
            )
        lines.append("")

    # Physics verdict summary
    t1_rows = [r for r in rows if r["seesaw"] == "TypeI"]
    t2_rows = [r for r in rows if r["seesaw"] == "TypeI+II"]
    t1_pos_secs = sorted({r["y126_sector_str"] for r in t1_rows if r["chi2_le_35_and_eta_pos"]})
    t1_full_secs = sorted({r["y126_sector_str"] for r in t1_rows if r["all_gates_passed"]})
    t2_pos_secs = sorted({r["y126_sector_str"] for r in t2_rows if r["chi2_le_35_and_eta_pos"]})
    t2_full_secs = sorted({r["y126_sector_str"] for r in t2_rows if r["all_gates_passed"]})

    lines.extend([
        "## Physics Verdict & Policy Recommendations",
        "",
        f"- **Strict SCPV `M3 | NO | TypeI` (`chi2_MZ <= 35` & `eta_B > 0`):** "
        f"{'YES' if t1_pos_secs else 'NO'} — viable sectors: `{t1_pos_secs}`; full-gate pass sectors: `{t1_full_secs}`.",
        f"- **Strict SCPV `M3 | NO | TypeI+II` (`chi2_MZ <= 35` & `eta_B > 0`):** "
        f"{'YES' if t2_pos_secs else 'NO'} — viable sectors: `{t2_pos_secs}`; full-gate pass sectors: `{t2_full_secs}`.",
        "- **Per-Run Trace:**",
        "",
        "| Seesaw | Sector | `vL` | Seed | `chi2_GUT` | `chi2_MZ` | `eta_B (1e-10)` | `N1` | `N2` | Pass | Failing Checks |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for r in rows:
        c_g = f"{r['chi2_gut']:.2f}" if r["chi2_gut"] is not None else "nan"
        c_m = f"{r['chi2_mz']:.2f}" if r["chi2_mz"] is not None else "nan"
        et = f"{r['eta_B_x1e10']:+.3f}" if r["eta_B_x1e10"] is not None else "nan"
        n1 = f"{r['eta_B_N1_x1e10']:+.3f}" if r["eta_B_N1_x1e10"] is not None else "nan"
        n2 = f"{r['eta_B_N2_x1e10']:+.3f}" if r["eta_B_N2_x1e10"] is not None else "nan"
        fails = ", ".join(r["failing_checks"][:3]) if r["failing_checks"] else "none"
        lines.append(
            f"| {r['seesaw']} | `{r['y126_sector_str']}` | {r['vl_sign']:+d} | {r['seed']} | "
            f"{c_g} | {c_m} | {et} | {n1} | {n2} | {r['all_gates_passed']} | `{fails}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="All-8 Sylvester sign-sector scan for M3|NO.")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--adam-steps", type=int, default=600)
    parser.add_argument("--top-k-polish", type=int, default=4)
    parser.add_argument("--lbfgs-steps", type=int, default=80)
    parser.add_argument("--basin-hops", type=int, default=2)
    parser.add_argument("--shooting-rounds", type=int, default=8)
    parser.add_argument("--seeds-per-sector", type=int, default=2)
    parser.add_argument("--base-seed", type=int, default=2100)
    parser.add_argument("--out-dir", type=Path, default=Path("blackboard_checkpoints/reports"))
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    basis = Spin10YukawaBasis(device=dev)
    extractor = DifferentiableSpin10MassExtractor(basis).to(dev)

    t_all = time.perf_counter()
    rows: list[dict[str, Any]] = []

    for use_t2, seesaw_label in ((False, "TypeI"), (True, "TypeI+II")):
        for sec_idx, sec3 in enumerate(ALL_8_Y126_SECTORS):
            for s_rep in range(args.seeds_per_sector):
                vl_s = (1 if (s_rep % 2 == 0) else -1) if use_t2 else 1
                req_sec = (sec3[0], sec3[1], sec3[2], vl_s)
                seed = args.base_seed + (1000 if use_t2 else 0) + 17 * sec_idx + s_rep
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
                    locked_sign_sector=req_sec,
                )
                addon = YukawaProposalAddon(hyperparams=hp, ckpt_root_dir=None, seed=seed, device=dev)
                addon._basis = basis
                addon._extractor = extractor
                target_key = ("M3_10_126_120_scpv", "NO", use_t2, 0.0)
                addon._cursor = addon._grid.index(target_key)

                t0 = time.perf_counter()
                res = addon.propose_with_shooting([], set())
                dt = time.perf_counter() - t0
                row = _extract_run_metrics(
                    res,
                    requested_sector=req_sec,
                    seesaw_label=seesaw_label,
                    seed=seed,
                    elapsed_sec=dt,
                )
                rows.append(row)
                print(
                    f"[{seesaw_label:8s}] sec={row['y126_sector_str']} vl={vl_s:+d} seed={seed} | "
                    f"chi2_mz={row['chi2_mz']} eta_B={row['eta_B_x1e10']}e-10 "
                    f"pass={row['all_gates_passed']} ({dt:.1f}s)",
                    flush=True,
                )

    total_sec = time.perf_counter() - t_all
    meta = {
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "chain": "PS_422",
        "batch_size": args.batch_size,
        "adam_steps": args.adam_steps,
        "top_k_polish": args.top_k_polish,
        "lbfgs_steps": args.lbfgs_steps,
        "basin_hops": args.basin_hops,
        "shooting_rounds": args.shooting_rounds,
        "seeds_per_sector": args.seeds_per_sector,
        "base_seed": args.base_seed,
        "total_elapsed_sec": round(total_sec, 2),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "m3_sign_sector_scan.json"
    md_path = args.out_dir / "m3_sign_sector_scan.md"
    json_path.write_text(
        json.dumps({"meta": meta, "runs": rows}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(_render_markdown(rows, meta=meta), encoding="utf-8")
    print(f"Saved {json_path} and {md_path} ({total_sec:.1f}s total).", flush=True)


if __name__ == "__main__":
    main()
