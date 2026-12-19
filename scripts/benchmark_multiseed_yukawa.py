#!/usr/bin/env python3
"""Reproducible multi-seed sensitivity & ablation harness for Spin(10) Yukawa shooting."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from intertwiner.spin10_yukawa_blackboard.proposal import (
    YukawaAdaptiveHyperparams,
    YukawaProposalAddon,
)

DEFAULT_SEEDS = [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 1011, 1012]


def _decode_ast_entry(entry: Any) -> float | None:
    """Decode either an ExprAST Pydantic model, a serialized dict, or a numeric scalar."""
    if entry is None or isinstance(entry, bool):
        return None
    if isinstance(entry, (int, float)):
        fv = float(entry)
        return fv if math.isfinite(fv) else None
    if hasattr(entry, "model_dump"):
        entry = entry.model_dump()
    if isinstance(entry, dict):
        op = entry.get("op")
        val = entry.get("value")
        if op == "rat" and isinstance(val, dict):
            p, q = val.get("p"), val.get("q", 1)
            if p is not None and q:
                fv = float(p) / float(q)
                return fv if math.isfinite(fv) else None
        if op in {"int", "float"} and isinstance(val, (int, float)):
            fv = float(val)
            return fv if math.isfinite(fv) else None
    else:
        op = getattr(entry, "op", None)
        val = getattr(entry, "value", None)
        if op == "rat" and val is not None:
            p, q = getattr(val, "p", None), getattr(val, "q", 1)
            if p is not None and q:
                fv = float(p) / float(q)
                return fv if math.isfinite(fv) else None
    return None


def _ast_rat_float(sym_dict: dict[str, Any], *keys: str) -> float | None:
    """Decode the first matching canonical ExprAST entry from symbol_dictionary."""
    for key in keys:
        if key in sym_dict:
            fv = _decode_ast_entry(sym_dict[key])
            if fv is not None:
                return fv
    return None


def _extract_sign_sector(fit: Any) -> str:
    """Extract discrete M3 Sylvester / vL sign sector if present on the fit object."""
    sd = getattr(fit, "state_dict", None)
    if callable(sd):
        sd = sd()
    if not isinstance(sd, dict):
        return "-"
    parts: list[str] = []
    for key in ("y126_diag_signs", "vL_sign"):
        val = sd.get(key)
        if val is None:
            continue
        if isinstance(val, torch.Tensor):
            flat = [int(round(float(x))) for x in val.detach().cpu().reshape(-1).tolist()]
            parts.append(f"{key}={flat}")
        else:
            parts.append(f"{key}={val}")
    return ";".join(parts) if parts else "-"


def _extract_observables(res: Any) -> dict[str, float | None]:
    """Pull key physical observables from bridge ExprAST symbol_dictionary & rg_result."""
    rt = res.round_trip
    rg_sym = getattr(rt.bridge, "symbol_dictionary", None) or {}
    uv_sym = getattr(res.uv_package.bridge, "symbol_dictionary", None) or {}
    rg_obs = getattr(getattr(rt, "rg_result", None), "final_observables", None) or {}

    def _pick(obs_key: str, *sym_keys: str) -> float | None:
        v = _ast_rat_float(rg_sym, *sym_keys)
        if v is not None:
            return v
        v = _ast_rat_float(uv_sym, *sym_keys)
        if v is not None:
            return v
        if obs_key in rg_obs and rg_obs[obs_key] is not None:
            val = float(rg_obs[obs_key])
            if math.isfinite(val):
                return val
        return None

    eta_b_x1e10 = _pick("eta_B_x1e10", "Lepto_Eta_B_x1e10")
    eta_b_n1_x1e10 = _pick("eta_B_n1_x1e10", "Lepto_Eta_B_N1_x1e10")
    eta_b_n2_x1e10 = _pick("eta_B_n2_x1e10", "Lepto_Eta_B_N2_x1e10")
    eta_b = eta_b_x1e10 * 1e-10 if eta_b_x1e10 is not None else _pick("eta_B", "RG_Leptogenesis_Eta_B")

    sum_mnu_mev = _pick("sum_mnu_mev", "Cosmo_Sum_Mnu_meV", "RG_IR_Sum_Mnu_meV")
    if sum_mnu_mev is None and "m_nu_ev" in rg_obs:
        sum_mnu_mev = 1e3 * sum(float(x) for x in rg_obs["m_nu_ev"])

    m_bb_mev = _pick("m_betabeta_mev", "RG_IR_M_BetaBeta_meV", "Cosmo_M_BetaBeta_meV")
    if m_bb_mev is None and "m_betabeta_ev" in rg_obs:
        m_bb_mev = 1e3 * float(rg_obs["m_betabeta_ev"])

    log10_tau_p = _pick("log10_tau_p_yr", "Proton_Log10_Tau_e_pi0_Yr", "Proton_Log10_Tau_Yr")
    min_lam = _pick("min_lambda", "RG_Min_Higgs_Lambda")
    delta_cp_deg = _pick("pmns_delta_deg", "Yukawa_PMNS_DeltaCP_Deg")
    log10_m_gut = _pick("log10_m_gut_gev", "GUT_Log10_M_GUT_GeV")
    log10_m_i = _pick("log10_m_i_gev", "GUT_Log10_M_I_GeV")
    log10_mr1 = _pick("log10_mr1_gev", "Lepto_Log10_MR1_GeV")

    return {
        "eta_B": eta_b,
        "eta_B_x1e10": eta_b_x1e10,
        "eta_B_n1_x1e10": eta_b_n1_x1e10,
        "eta_B_n2_x1e10": eta_b_n2_x1e10,
        "sum_mnu_mev": sum_mnu_mev,
        "m_bb_mev": m_bb_mev,
        "delta_cp_deg": delta_cp_deg,
        "log10_tau_p": log10_tau_p,
        "log10_m_gut": log10_m_gut,
        "log10_m_i": log10_m_i,
        "log10_mr1": log10_mr1,
        "min_lambda": min_lam,
    }


def _dominant_sector(breakdown: dict[str, float]) -> str:
    if not breakdown:
        return "-"
    k, v = max(breakdown.items(), key=lambda kv: kv[1] if math.isfinite(kv[1]) else -1.0)
    return f"{k}({v:.1f})"


def run_single_seed(
    *,
    seed: int,
    cursor: int,
    hp: YukawaAdaptiveHyperparams,
    ckpt_dir: str | None,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    prior_mode = "flow" if ckpt_dir else "random"
    try:
        addon = YukawaProposalAddon(
            hyperparams=hp,
            ckpt_root_dir=ckpt_dir,
            seed=seed,
            device=device,
        )
        addon._cursor = cursor
        res = addon.propose_with_shooting([], set())
        elapsed = time.perf_counter() - t0

        rt = res.round_trip
        brk = {k: round(float(v), 3) for k, v in rt.chi2_mz_breakdown.items()}
        failing = [
            f"{c.source_op}:{c.discrepancy_norm:.3g}"
            for c in rt.bridge.commuting_checks
            if not c.exact_symbolic_match
        ]
        obs = _extract_observables(res)
        all_passed = bool(res.uv_package.accepted and rt.accepted and not failing)

        return {
            "seed": seed,
            "cursor": cursor,
            "chain": hp.intermediate_chain,
            "prior_mode": prior_mode,
            "flow_version_tag": addon._last_flow_version_tag,
            "config_label": res.fit.config.label,
            "uv_accepted": bool(res.uv_package.accepted),
            "rt_accepted": bool(rt.accepted),
            "all_gates_passed": all_passed,
            "chi2_gut": round(float(res.fit.chi2_total), 3),
            "chi2_mz": round(float(rt.chi2_mz_total), 3),
            "chi2_mz_history": [round(float(x), 2) for x in res.chi2_mz_history],
            "dominant_sector": _dominant_sector(brk),
            "chi2_u": brk.get("chi2_u"),
            "chi2_d": brk.get("chi2_d"),
            "chi2_e": brk.get("chi2_e"),
            "chi2_ckm": brk.get("chi2_ckm"),
            "chi2_dm": brk.get("chi2_dm"),
            "chi2_pmns": brk.get("chi2_pmns"),
            "chi2_gauge": brk.get("chi2_gauge"),
            "chi2_lam": brk.get("chi2_lam"),
            "eta_B": obs["eta_B"],
            "eta_B_x1e10": round(obs["eta_B_x1e10"], 4) if obs["eta_B_x1e10"] is not None else None,
            "eta_B_n1_x1e10": round(obs["eta_B_n1_x1e10"], 4) if obs["eta_B_n1_x1e10"] is not None else None,
            "eta_B_n2_x1e10": round(obs["eta_B_n2_x1e10"], 4) if obs["eta_B_n2_x1e10"] is not None else None,
            "eta_B_pos": (obs["eta_B"] is not None and obs["eta_B"] > 0.0),
            "sum_mnu_mev": round(obs["sum_mnu_mev"], 3) if obs["sum_mnu_mev"] is not None else None,
            "m_bb_mev": round(obs["m_bb_mev"], 3) if obs["m_bb_mev"] is not None else None,
            "delta_cp_deg": round(obs["delta_cp_deg"], 2) if obs["delta_cp_deg"] is not None else None,
            "log10_tau_p": round(obs["log10_tau_p"], 3) if obs["log10_tau_p"] is not None else None,
            "log10_m_gut": round(obs["log10_m_gut"], 3) if obs["log10_m_gut"] is not None else None,
            "log10_m_i": round(obs["log10_m_i"], 3) if obs["log10_m_i"] is not None else None,
            "log10_mr1": round(obs["log10_mr1"], 3) if obs["log10_mr1"] is not None else None,
            "min_lambda": round(obs["min_lambda"], 5) if obs["min_lambda"] is not None else None,
            "sign_sector": _extract_sign_sector(res.fit),
            "failing_checks": failing,
            "elapsed_sec": round(elapsed, 2),
            "error": None,
        }
    except Exception as exc:
        return {
            "seed": seed,
            "cursor": cursor,
            "chain": hp.intermediate_chain,
            "prior_mode": prior_mode,
            "flow_version_tag": None,
            "config_label": f"cursor_{cursor}",
            "uv_accepted": False,
            "rt_accepted": False,
            "all_gates_passed": False,
            "chi2_gut": None,
            "chi2_mz": None,
            "chi2_mz_history": [],
            "dominant_sector": "ERROR",
            "failing_checks": [type(exc).__name__],
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}",
        }


CSV_FIELDS = [
    "seed", "cursor", "chain", "prior_mode", "flow_version_tag", "config_label",
    "uv_accepted", "rt_accepted", "all_gates_passed",
    "chi2_gut", "chi2_mz", "dominant_sector",
    "chi2_u", "chi2_d", "chi2_e", "chi2_ckm",
    "chi2_dm", "chi2_pmns", "chi2_gauge", "chi2_lam",
    "eta_B", "eta_B_x1e10", "eta_B_n1_x1e10", "eta_B_n2_x1e10", "eta_B_pos",
    "sum_mnu_mev", "m_bb_mev", "delta_cp_deg",
    "log10_tau_p", "log10_m_gut", "log10_m_i", "log10_mr1", "min_lambda",
    "sign_sector", "failing_checks", "elapsed_sec", "error",
]


def _write_outputs(out_prefix: Path, rows: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = out_prefix.with_suffix(".csv")
    json_path = out_prefix.with_suffix(".json")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            flat = {**r, "failing_checks": "|".join(r.get("failing_checks") or [])}
            writer.writerow(flat)

    json_path.write_text(json.dumps({"meta": meta, "runs": rows}, indent=2), encoding="utf-8")


def _print_summary(rows: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 96)
    print("MULTI-SEED SENSITIVITY SUMMARY")
    print("=" * 96)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["config_label"], r["prior_mode"]), []).append(r)

    for (cfg, pmode), grp in sorted(groups.items()):
        n = len(grp)
        c2_vals = [r["chi2_mz"] for r in grp if r.get("chi2_mz") is not None]
        n_under35 = sum(1 for v in c2_vals if v <= 35.0)
        n_all = sum(1 for r in grp if r.get("all_gates_passed"))
        n_eta = sum(1 for r in grp if r.get("eta_B_pos"))
        med_c2 = statistics.median(c2_vals) if c2_vals else float("nan")
        best_c2 = min(c2_vals) if c2_vals else float("nan")
        med_t = statistics.median(r["elapsed_sec"] for r in grp)
        tot_t = sum(r["elapsed_sec"] for r in grp)
        sec_per_pass = f"{tot_t / n_all:.1f}s" if n_all else "inf"

        fail_counts = Counter(
            chk.split(":")[0] for r in grp for chk in (r.get("failing_checks") or [])
        )
        dom_counts = Counter(
            r["dominant_sector"].split("(")[0] for r in grp if (r["chi2_mz"] if r.get("chi2_mz") is not None else 1e9) > 35.0
        )
        sector_hits = Counter(r["sign_sector"] for r in grp if r.get("all_gates_passed"))
        passing = [r for r in grp if r.get("all_gates_passed")]

        print(f"\n[{cfg}]  prior={pmode}  (N={n})")
        print(
            f"  Pass rates   : all_gates={n_all}/{n} ({100*n_all/n:.0f}%)  |  "
            f"chi2_MZ<=35={n_under35}/{n} ({100*n_under35/n:.0f}%)  |  "
            f"eta_B>0={n_eta}/{n} ({100*n_eta/n:.0f}%)"
        )
        print(
            f"  chi2_MZ dist : best={best_c2:.2f}  |  median={med_c2:.2f}  |  "
            f"median_time={med_t:.1f}s  |  GPU-sec/pass={sec_per_pass}"
        )
        if passing:
            etas = [r["eta_B_x1e10"] for r in passing if r.get("eta_B_x1e10") is not None]
            taus = [r["log10_tau_p"] for r in passing if r.get("log10_tau_p") is not None]
            sums = [r["sum_mnu_mev"] for r in passing if r.get("sum_mnu_mev") is not None]
            mbbs = [r["m_bb_mev"] for r in passing if r.get("m_bb_mev") is not None]
            if etas and taus and sums and mbbs:
                print(
                    f"  Passing band : etaB_e10=[{min(etas):.2f}, {max(etas):.2f}]  |  "
                    f"sum_mnu=[{min(sums):.1f}, {max(sums):.1f}]meV  |  "
                    f"m_bb=[{min(mbbs):.2f}, {max(mbbs):.2f}]meV  |  "
                    f"lgTauP=[{min(taus):.2f}, {max(taus):.2f}]"
                )
        print(f"  Top failures : {dict(fail_counts.most_common(4))}")
        print(f"  High-c2 pull : {dict(dom_counts.most_common(4))}")
        if sector_hits:
            print(f"  Passing signs: {dict(sector_hits.most_common(4))}")
    print("=" * 96)


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-seed Spin(10) Yukawa sensitivity harness.")
    p.add_argument("--cursors", type=str, default="0", help="Comma-separated _grid cursors (e.g. 0,1,3)")
    p.add_argument("--seeds", type=str, default="", help="Comma-separated seeds (default: 1001..)")
    p.add_argument("--n-seeds", type=int, default=12, help="Number of default seeds if --seeds omitted")
    p.add_argument("--ckpt-dir", type=str, default=None, help="Checkpoint dir for flow prior (omit for random baseline)")
    p.add_argument("--compare-flow", action="store_true", help="Run BOTH random and --ckpt-dir on identical seeds")
    p.add_argument("--resume", action="store_true", help="Resume from existing --out .json file, skipping completed runs")
    p.add_argument("--chain", type=str, default="PS_422", help="Intermediate breaking chain (PS_422, LR_3221)")
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--adam-steps", type=int, default=800)
    p.add_argument("--lbfgs-steps", type=int, default=100)
    p.add_argument("--basin-hops", type=int, default=3)
    p.add_argument("--shooting-rounds", type=int, default=8)
    p.add_argument("--sum-mnu-policy-io", type=str, default="planck_2018")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=str, default="blackboard_checkpoints/reports/multiseed_yukawa")
    args = p.parse_args()

    cursors = [int(x.strip()) for x in args.cursors.split(",") if x.strip()]
    seeds = (
        [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        if args.seeds.strip()
        else list(range(1001, 1001 + args.n_seeds))
    )
    device = torch.device(args.device)
    hp = YukawaAdaptiveHyperparams(
        batch_size=args.batch_size,
        adam_steps=args.adam_steps,
        lbfgs_steps=args.lbfgs_steps,
        basin_hops=args.basin_hops,
        shooting_rounds=args.shooting_rounds,
        intermediate_chain=args.chain,
        sum_mnu_policy_io=args.sum_mnu_policy_io,
    )

    # Print exact _grid mapping before starting so cursor indices are unambiguous
    probe = YukawaProposalAddon(hyperparams=hp, ckpt_root_dir=None, seed=0, device=device)
    grid = getattr(probe, "_grid", None)
    if grid is not None:
        print("Active YukawaProposalAddon._grid:")
        for idx, item in enumerate(grid[:8]):
            marker = " <--" if idx in cursors else ""
            print(f"  [{idx}] {item}{marker}")

    prior_modes: list[str | None]
    if args.compare_flow:
        if not args.ckpt_dir:
            raise SystemExit("--compare-flow requires --ckpt-dir")
        prior_modes = [None, args.ckpt_dir]
    else:
        prior_modes = [args.ckpt_dir]

    out_prefix = Path(args.out)
    meta = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cursors": cursors,
        "seeds": seeds,
        "hyperparams": vars(hp),
        "device": str(device),
        "compare_flow": args.compare_flow,
    }

    rows: list[dict[str, Any]] = []
    done_keys: set[tuple[int, str, int]] = set()
    json_path = out_prefix.with_suffix(".json")
    if args.resume and json_path.exists():
        prev = json.loads(json_path.read_text(encoding="utf-8"))
        for r in prev.get("runs", []):
            if r.get("error") is None:
                rows.append(r)
                done_keys.add((int(r["cursor"]), str(r["prior_mode"]), int(r["seed"])))
        print(f"Resuming from {json_path}: loaded {len(rows)} completed runs.", flush=True)

    total = len(cursors) * len(seeds) * len(prior_modes)
    done = 0

    for cursor in cursors:
        for ckpt in prior_modes:
            pmode = "flow" if ckpt else "random"
            for seed in seeds:
                done += 1
                if (cursor, pmode, seed) in done_keys:
                    print(f"[{done:02d}/{total:02d}] SKIP | {pmode:6s} | seed={seed} | cursor={cursor} (cached)", flush=True)
                    continue
                row = run_single_seed(seed=seed, cursor=cursor, hp=hp, ckpt_dir=ckpt, device=device)
                rows.append(row)
                _write_outputs(out_prefix, rows, meta)
                status = "PASS" if row["all_gates_passed"] else "FAIL"
                c2_mz = f"{row['chi2_mz']:7.2f}" if row["chi2_mz"] is not None else "    ERR"
                c2_gut = f"{row['chi2_gut']:6.2f}" if row["chi2_gut"] is not None else "   ERR"
                eta_s = f"{row['eta_B_x1e10']:+6.2f}" if row.get("eta_B_x1e10") is not None else "   n/a"
                tau_s = f"{row['log10_tau_p']:5.2f}" if row.get("log10_tau_p") is not None else "  n/a"
                print(
                    f"[{done:02d}/{total:02d}] {status} | {row['prior_mode']:6s} | seed={seed} | "
                    f"{row['config_label']:34s} | c2_gut={c2_gut} | c2_mz={c2_mz} | "
                    f"etaB={eta_s} | lgTau={tau_s} | dom={row['dominant_sector']:16s} | "
                    f"fail={row['failing_checks']} | {row['elapsed_sec']:.1f}s",
                    flush=True,
                )

    _print_summary(rows)
    print(f"Saved: {out_prefix.with_suffix('.csv')} and {out_prefix.with_suffix('.json')}")


if __name__ == "__main__":
    main()
