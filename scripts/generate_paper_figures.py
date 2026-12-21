#!/usr/bin/env python3
"""Generate publication-ready PDF/PNG figures for the nn-intertwiner manuscript.

Produces two vector PDF (+300 DPI PNG) figures in ``paper/figures/``:
  1. ``fig_yukawa_2x2.pdf`` — 4-panel Spin(10) Yukawa 2x2 paired ablation
     (192 runs across PS_422/LR_3221 x Type-I/Type-I+II).
  2. ``fig_sindy_cegar.pdf`` — 3-panel SINDy CEGAR & Amortized AI Poincare
     ablation (N=8 paired seeds: 2-loop FP rates, intrinsic-dimension MAE vs.
     Levina-Bickel/TwoNN, and live Lean 4 subprocess speedup).

Usage (run from the repository root):

    # Ephemeral environment. matplotlib/pandas are deliberately NOT project
    # dependencies: plotting stays outside the certificate-gated core and the
    # Lean 4 trusted computing base (figures are derived artifacts, not
    # evidence). uv builds a temporary overlay environment; nothing is
    # installed into the project venv or pyproject.toml. Verified command:
    uv run --quiet --with matplotlib --with pandas --with scipy --with numpy \
        python scripts/generate_paper_figures.py \
        --yukawa-dir blackboard_checkpoints/reports \
        --sindy-from-summary \
        --out-dir paper/figures

    # Figure 2 from the archived JSON instead of the embedded summary stats:
    uv run --quiet --with matplotlib --with pandas --with scipy --with numpy \
        python scripts/generate_paper_figures.py \
        --yukawa-dir blackboard_checkpoints/reports \
        --sindy-json blackboard_checkpoints/reports/sindy_cegar_ablation_n8_final.json \
        --out-dir paper/figures

Data sources (archived under blackboard_checkpoints/reports/):
    --yukawa-dir   directory containing the four
                   multiseed24_{ps422,lr3221}_m3_no_t{1,2}.json files
                   (t1 = Type-I, t2 = Type-I+II; 24 paired seeds x 2 arms each,
                   192 runs total)
    --sindy-json   sindy_cegar_ablation_n8_final.json (N=8 paired seeds
                   2001-2008); alternatively --sindy-from-summary renders
                   Figure 2 from the verified summary numbers embedded below

See paper/README.md for the full manuscript build procedure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Publication typography & colorblind-safe palette
# ---------------------------------------------------------------------------

def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


PALETTE = {
    "random": "#7f8c8d",
    "flow": "#1f618d",
    "open_loop": "#7f8c8d",
    "synth_cegar": "#2e86c1",
    "closed_loop": "#1f618d",
    "prod_ckpt": "#145a32",
    "lb": "#d35400",
    "twonn": "#922b21",
    "pass": "#1e8449",
    "fail": "#c0392b",
    "accent": "#b7950b",
}


# ---------------------------------------------------------------------------
# Figure 1: 192-Run Spin(10) Yukawa 2x2 Paired Ablation
# ---------------------------------------------------------------------------

YUKAWA_FILES = [
    ("PS_422", "TypeI", "multiseed24_ps422_m3_no_t1.json"),
    ("LR_3221", "TypeI", "multiseed24_lr3221_m3_no_t1.json"),
    ("PS_422", "TypeI+II", "multiseed24_ps422_m3_no_t2.json"),
    ("LR_3221", "TypeI+II", "multiseed24_lr3221_m3_no_t2.json"),
]


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0 ** exp)
        return rf"$p={mant:.1f}\times 10^{{{exp}}}$"
    if p < 1e-2:
        return rf"$p={p:.1e}$"
    return rf"$p={p:.3f}$"


def plot_yukawa_2x2(yukawa_dir: Path, out_dir: Path, png_dpi: int = 300) -> Path:
    dfs = []
    for chain, seesaw, fname in YUKAWA_FILES:
        fpath = yukawa_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing Yukawa ablation JSON: {fpath}")
        with fpath.open("r", encoding="utf-8") as fh:
            sub = pd.DataFrame(json.load(fh)["runs"])
        sub["chain"] = chain
        sub["seesaw"] = seesaw
        sub["block"] = f"{chain} | {seesaw}"
        dfs.append(sub)
    df = pd.concat(dfs, ignore_index=True)

    blocks = [f"{c} | {s}" for c, s, _ in YUKAWA_FILES]
    short_labels = [
        "PS_422\nType-I",
        "LR_3221\nType-I",
        "PS_422\nType-I+II",
        "LR_3221\nType-I+II",
        f"Pooled\n(N={len(df) // 2})",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))
    x = np.arange(len(short_labels))
    w = 0.36

    # --- Panel A: All-Gates Pass Rate ---
    ax = axes[0, 0]
    r_rates, f_rates, p_labels = [], [], []
    for blk in blocks:
        sr = df[(df["block"] == blk) & (df["prior_mode"] == "random")]
        sf = df[(df["block"] == blk) & (df["prior_mode"] == "flow")]
        rp, fp = int(sr["all_gates_passed"].sum()), int(sf["all_gates_passed"].sum())
        r_rates.append(100.0 * rp / len(sr))
        f_rates.append(100.0 * fp / len(sf))
        _, p_val = stats.fisher_exact([[fp, len(sf) - fp], [rp, len(sr) - rp]], alternative="two-sided")
        p_labels.append(_fmt_p(p_val))

    sr_all = df[df["prior_mode"] == "random"]
    sf_all = df[df["prior_mode"] == "flow"]
    rp_all, fp_all = int(sr_all["all_gates_passed"].sum()), int(sf_all["all_gates_passed"].sum())
    r_rates.append(100.0 * rp_all / len(sr_all))
    f_rates.append(100.0 * fp_all / len(sf_all))
    _, p_all = stats.fisher_exact(
        [[fp_all, len(sf_all) - fp_all], [rp_all, len(sr_all) - rp_all]],
        alternative="two-sided",
    )
    p_labels.append(_fmt_p(p_all))

    ax.bar(x - w / 2, r_rates, width=w, color=PALETTE["random"], alpha=0.88, label="Random Cold-Start")
    ax.bar(x + w / 2, f_rates, width=w, color=PALETTE["flow"], alpha=0.92, label="Conditional Flow Prior")
    ax.axvline(3.5, color="#bdc3c7", linestyle=":", linewidth=1.1)

    for i, (rv, fv, pl) in enumerate(zip(r_rates, f_rates, p_labels, strict=True)):
        ax.text(i - w / 2, rv + 1.6, f"{rv:.1f}%", ha="center", va="bottom", fontsize=7.8, color="#424949")
        ax.text(i + w / 2, fv + 1.6, f"{fv:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#154360")
        ax.text(i, max(rv, fv) + 9.0, pl, ha="center", va="bottom", fontsize=7.6, color="#1b4f72")

    ax.set_ylim(0, 110)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels)
    ax.set_ylabel("All-Gates Pass Rate (%)")
    ax.set_title(f"A. 2x2 Paired Ablation: All-Gates Pass Rate ({len(df)} Runs)")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.28)

    # --- Panel B: GPU-Seconds per Verified Certificate ---
    ax = axes[0, 1]
    r_spp, f_spp = [], []
    for blk in blocks:
        sr = df[(df["block"] == blk) & (df["prior_mode"] == "random")]
        sf = df[(df["block"] == blk) & (df["prior_mode"] == "flow")]
        r_spp.append(sr["elapsed_sec"].sum() / max(int(sr["all_gates_passed"].sum()), 1))
        f_spp.append(sf["elapsed_sec"].sum() / max(int(sf["all_gates_passed"].sum()), 1))
    r_spp.append(sr_all["elapsed_sec"].sum() / max(rp_all, 1))
    f_spp.append(sf_all["elapsed_sec"].sum() / max(fp_all, 1))

    ax.bar(x - w / 2, r_spp, width=w, color=PALETTE["random"], alpha=0.88, label="Random Cold-Start")
    ax.bar(x + w / 2, f_spp, width=w, color=PALETTE["flow"], alpha=0.92, label="Conditional Flow Prior")
    ax.axvline(3.5, color="#bdc3c7", linestyle=":", linewidth=1.1)

    ymax = max(r_spp) * 1.22
    for i, (rv, fv) in enumerate(zip(r_spp, f_spp, strict=True)):
        ax.text(i - w / 2, rv + ymax * 0.015, f"{rv:.0f}s", ha="center", va="bottom", fontsize=7.8, color="#424949")
        ax.text(i + w / 2, fv + ymax * 0.015, f"{fv:.0f}s", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#154360")
        ax.text(i, max(rv, fv) + ymax * 0.068, f"{rv / fv:.2f}x", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=PALETTE["pass"])

    ax.set_ylim(0, ymax)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels)
    ax.set_ylabel("GPU-Seconds per Verified Certificate")
    ax.set_title(f"B. Amortized Compute Efficiency ({r_spp[-1] / f_spp[-1]:.2f}x Pooled)")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.28)

    # --- Panel C: Paired Final chi2_MZ ---
    ax = axes[1, 0]
    pos = [0.0, 0.85, 2.2, 3.05, 4.4, 5.25, 6.6, 7.45]
    g_vals = []
    med_labels = []
    for blk in blocks:
        r_sub = df[(df["block"] == blk) & (df["prior_mode"] == "random")].sort_values("seed")
        f_sub = df[(df["block"] == blk) & (df["prior_mode"] == "flow")].sort_values("seed")
        g_vals.extend([r_sub["chi2_mz"].values, f_sub["chi2_mz"].values])
        short = blk.replace("TypeI+II", "T1+2").replace("TypeI", "T1")
        med_labels.append(f"{short}\n({r_sub['chi2_mz'].median():.1f}->{f_sub['chi2_mz'].median():.1f})")

    bp = ax.boxplot(
        g_vals,
        positions=pos,
        widths=0.50,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#f39c12", "linewidth": 2.0},
    )
    for idx, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(PALETTE["random"] if idx % 2 == 0 else PALETTE["flow"])
        patch.set_alpha(0.32)

    r_sorted = sr_all.sort_values(["block", "seed"])
    f_sorted = sf_all.sort_values(["block", "seed"])
    wilc_p = stats.wilcoxon(r_sorted["chi2_mz"], f_sorted["chi2_mz"], alternative="two-sided").pvalue
    wins = int((f_sorted["chi2_mz"].values < r_sorted["chi2_mz"].values).sum())

    for b_idx, blk in enumerate(blocks):
        p0, p1 = pos[2 * b_idx], pos[2 * b_idx + 1]
        r_sub = df[(df["block"] == blk) & (df["prior_mode"] == "random")].sort_values("seed")
        f_sub = df[(df["block"] == blk) & (df["prior_mode"] == "flow")].sort_values("seed")
        for (_, rr), (_, fr) in zip(r_sub.iterrows(), f_sub.iterrows(), strict=True):
            lc = PALETTE["pass"] if fr["chi2_mz"] < rr["chi2_mz"] else PALETTE["fail"]
            ax.plot([p0, p1], [rr["chi2_mz"], fr["chi2_mz"]], color=lc, alpha=0.22, linewidth=0.75)
        for px, s_df, col in [(p0, r_sub, "#566573"), (p1, f_sub, PALETTE["flow"])]:
            pm = s_df["all_gates_passed"].values
            ax.scatter(np.full(pm.sum(), px), s_df.loc[pm, "chi2_mz"], s=20, color=PALETTE["pass"], edgecolors="#145a32", zorder=4)
            ax.scatter(np.full((~pm).sum(), px), s_df.loc[~pm, "chi2_mz"], s=16, facecolors="none", edgecolors=col, zorder=3)

    ax.axhline(35.0, color=PALETTE["fail"], linestyle="--", linewidth=1.1, label=r"$\chi^2_{M_Z}=35$ gate")
    ax.scatter([], [], s=22, color=PALETTE["pass"], edgecolors="#145a32", label="All gates PASS")
    ax.scatter([], [], s=18, facecolors="none", edgecolors=PALETTE["flow"], label="Gate FAIL")
    ax.set_yscale("log")
    ax.set_ylim(0.05, 35000)
    ax.set_xticks([0.425, 2.625, 4.825, 7.025])
    ax.set_xticklabels(med_labels, fontsize=8.0)
    ax.set_ylabel(r"Final $\chi^2_{M_Z}$ (log scale)")
    ax.set_title(rf"C. Paired $\chi^2_{{M_Z}}$ Reduction (Flow Wins {wins}/{len(r_sorted)}, {_fmt_p(wilc_p)})")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.28)

    # --- Panel D: Verified NO Phenomenology Map ---
    ax = axes[1, 1]
    passing = df[df["all_gates_passed"]].copy()
    styles = [
        ("PS_422 | TypeI", "#d35400", "o"),
        ("LR_3221 | TypeI", "#2471a3", "^"),
        ("PS_422 | TypeI+II", "#e67e22", "s"),
        ("LR_3221 | TypeI+II", "#17a589", "D"),
    ]
    ax.axvspan(0.05, 0.30, color="#e8f8f5", alpha=0.80, label=r"Type-II funnel ($m_{\beta\beta}<0.3$ meV)")
    ax.axhspan(-140, -80, color="#fef9e7", alpha=0.70, label=r"Maximal CP band ($\delta_{\rm CP}^\ell \approx -\pi/2$)")
    ax.axhline(-90.0, color=PALETTE["accent"], linestyle=":", linewidth=1.0)

    for blk, col, mkr in styles:
        sub = passing[passing["block"] == blk]
        ax.scatter(
            sub["m_bb_mev"],
            sub["delta_cp_deg"],
            s=42,
            color=col,
            edgecolors="#1c2833",
            linewidth=0.55,
            marker=mkr,
            alpha=0.90,
            zorder=4,
            label=f"{blk} (N={len(sub)})",
        )

    ax.set_xlim(-0.15, 4.25)
    ax.set_ylim(-145, 75)
    ax.set_xlabel(r"$m_{\beta\beta}$ (meV)")
    ax.set_ylabel(r"Predicted $\delta_{\rm CP}^\ell$ (deg, unconstrained $w_{\rm CP}=0$)")
    ax.set_title(rf"D. {len(passing)} Verified NO Certificates: $m_{{\beta\beta}}$ vs. $\delta_{{\rm CP}}^\ell$")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.93)
    ax.grid(True, alpha=0.28)

    fig.tight_layout()
    pdf_path = out_dir / "fig_yukawa_2x2.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(out_dir / "fig_yukawa_2x2.png", dpi=png_dpi, bbox_inches="tight")
    plt.close(fig)
    return pdf_path


# ---------------------------------------------------------------------------
# Figure 2: N=8 SINDy CEGAR & Amortized AI Poincare Ablation
# ---------------------------------------------------------------------------

SINDY_N8_FINAL_SUMMARY: dict[str, Any] = {
    "track_a": {
        "open_loop":   {"fp_clean": (1.0000, 0.0000), "fp_hi": (1.0000, 0.0000), "inv_acc": (0.8220, 0.0036)},
        "synth_cegar": {"fp_clean": (0.1133, 0.0072), "fp_hi": (0.3887, 0.0468), "inv_acc": (0.9701, 0.0041)},
        "closed_loop": {"fp_clean": (0.1094, 0.0000), "fp_hi": (0.3887, 0.0476), "inv_acc": (0.9708, 0.0019)},
        "prod_ckpt":   {"fp_clean": (0.0781, 0.0000), "fp_hi": (0.2812, 0.0000), "inv_acc": (0.9837, 0.0000)},
    },
    "track_b1": {
        "lb":          {"seen": (0.3382, 0.0), "ufam": (0.2345, 0.0), "udim": (0.2939, 0.0)},
        "open_loop":   {"seen": (0.1674, 0.0175), "ufam": (0.2041, 0.0262), "udim": (0.2863, 0.0523)},
        "synth_cegar": {"seen": (0.1561, 0.0145), "ufam": (0.2156, 0.0435), "udim": (0.3369, 0.0890)},
        "closed_loop": {"seen": (0.1571, 0.0150), "ufam": (0.2184, 0.0473), "udim": (0.3424, 0.0826)},
        "prod_ckpt":   {"seen": (0.1074, 0.0), "ufam": (0.2821, 0.0), "udim": (0.4677, 0.0)},
        "twonn_note":  (2.4941, 2.1667, 3.4261),
    },
    "track_b2": {
        "pruner_off":  {"calls_saved": (0.0, 0.0), "false_avoid": (0.0, 0.0), "recall": (100.0, 0.0), "speedup": (1.00, 0.00)},
        "open_loop":   {"calls_saved": (26.8, 0.8), "false_avoid": (49.5, 1.1), "recall": (99.2, 0.7), "speedup": (1.33, 0.01)},
        "synth_cegar": {"calls_saved": (51.7, 0.4), "false_avoid": (96.9, 0.8), "recall": (100.0, 0.0), "speedup": (2.12, 0.02)},
        "closed_loop": {"calls_saved": (51.8, 0.2), "false_avoid": (97.2, 0.4), "recall": (100.0, 0.0), "speedup": (2.13, 0.01)},
        "prod_ckpt":   {"calls_saved": (53.3, 0.0), "false_avoid": (100.0, 0.0), "recall": (100.0, 0.0), "speedup": (2.19, 0.00)},
    },
}


def load_sindy_summary(sindy_json: Path | None, use_summary: bool) -> dict[str, Any]:
    if use_summary or sindy_json is None:
        return SINDY_N8_FINAL_SUMMARY
    with sindy_json.open("r", encoding="utf-8") as fh:
        d = json.load(fh)
    agg = d["arm_summary"]
    cid = d["classical_id_baselines"]
    lga = d["lean4_gate_ablation"]

    def _ms(arm: str, key: str) -> tuple[float, float]:
        return float(agg[arm][f"{key}_mean"]), float(agg[arm].get(f"{key}_std", 0.0))

    def _lga_ms(arm: str, key: str) -> tuple[float, float]:
        m = lga[arm]["mean_metrics"]
        s = lga[arm].get("std_metrics", {})
        return float(m[key]), float(s.get(key, 0.0))

    return {
        "track_a": {
            arm: {
                "fp_clean": _ms(arm, "cegar_2loop_fp_rate"),
                "fp_hi": _ms(arm, "high_noise_2loop_fp_rate"),
                "inv_acc": _ms(arm, "inv_acc"),
            }
            for arm in ("open_loop", "synth_cegar", "closed_loop", "prod_ckpt")
        },
        "track_b1": {
            "lb": {
                "seen": (float(cid["seen"]["levina_bickel_mae"]), 0.0),
                "ufam": (float(cid["unseen_family"]["levina_bickel_mae"]), 0.0),
                "udim": (float(cid["unseen_dim"]["levina_bickel_mae"]), 0.0),
            },
            **{
                arm: {
                    "seen": _ms(arm, "seen_dim_mae"),
                    "ufam": _ms(arm, "unseen_family_dim_mae"),
                    "udim": _ms(arm, "unseen_dim_mae"),
                }
                for arm in ("open_loop", "synth_cegar", "closed_loop", "prod_ckpt")
            },
            "twonn_note": (
                float(cid["seen"]["twonn_mae"]),
                float(cid["unseen_family"]["twonn_mae"]),
                float(cid["unseen_dim"]["twonn_mae"]),
            ),
        },
        "track_b2": {
            "pruner_off": {"calls_saved": (0.0, 0.0), "false_avoid": (0.0, 0.0), "recall": (100.0, 0.0), "speedup": (1.00, 0.00)},
            **{
                arm: {
                    "calls_saved": _lga_ms(arm, "lean_calls_saved_pct"),
                    "false_avoid": _lga_ms(arm, "false_rejections_avoided_pct"),
                    "recall": _lga_ms(arm, "exact_proof_recall_pct"),
                    "speedup": _lga_ms(arm, "lean_wall_speedup_x"),
                }
                for arm in ("open_loop", "synth_cegar", "closed_loop", "prod_ckpt")
            },
        },
    }


def plot_sindy_cegar(summary: dict[str, Any], out_dir: Path, png_dpi: int = 300) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4))

    arms = ["open_loop", "synth_cegar", "closed_loop", "prod_ckpt"]
    arm_labels = ["open_loop\n(100 st)", "synth_cegar\n(100 st)", "closed_loop\n(100 st)", "prod_ckpt\n(300 st)"]
    x = np.arange(len(arms))
    w = 0.36

    # --- Panel A: Track A 2-Loop RG False-Positive Rate ---
    ax = axes[0]
    ta = summary["track_a"]
    clean_m = [ta[a]["fp_clean"][0] for a in arms]
    clean_s = [ta[a]["fp_clean"][1] for a in arms]
    hi_m = [ta[a]["fp_hi"][0] for a in arms]
    hi_s = [ta[a]["fp_hi"][1] for a in arms]

    ax.bar(x - w / 2, clean_m, yerr=clean_s, capsize=3, width=w, color=PALETTE["closed_loop"], alpha=0.92, label="Clean 2-Loop FP")
    ax.bar(x + w / 2, hi_m, yerr=hi_s, capsize=3, width=w, color="#d35400", alpha=0.82, label="High-Noise 2-Loop FP")
    ax.axvline(2.5, color="#bdc3c7", linestyle=":", linewidth=1.1)

    for i, (cm, hm) in enumerate(zip(clean_m, hi_m, strict=True)):
        ax.text(i - w / 2, cm + clean_s[i] + 0.025, f"{cm:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#154360")
        ax.text(i + w / 2, hm + hi_s[i] + 0.025, f"{hm:.3f}", ha="center", va="bottom", fontsize=7.4, color="#78281f")

    ax.annotate(
        r"$-89.1\mathrm{\ pp}$ ($p=0.0078$)",
        xy=(2 - w / 2, clean_m[2] + 0.08),
        xytext=(1.05, 0.76),
        arrowprops={"arrowstyle": "->", "color": "#1b4f72", "lw": 1.0},
        fontsize=7.8,
        color="#1b4f72",
        fontweight="bold",
    )
    ax.set_ylim(0, 1.18)
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels, fontsize=8.0)
    ax.set_ylabel("2-Loop False-Positive Rate (lower is better)")
    ax.set_title("A. Track A: CEGAR Hard-Negative Ablation (N=8)")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.28)

    # --- Panel B: Track B1 Intrinsic-Dimension MAE ---
    ax = axes[1]
    tb1 = summary["track_b1"]
    splits = ["seen", "ufam", "udim"]
    split_labels = [
        "Seen Families\n($D\\in\\{2,3,4,6,7\\}$)",
        "Unseen\nFamilies",
        "Unseen Ambient\n($D\\in\\{5,8\\}$)",
    ]
    xs = np.arange(len(splits))
    series = [
        ("lb", "Levina-Bickel (MLE)", PALETTE["lb"]),
        ("open_loop", "AI Poincare (open_loop)", PALETTE["open_loop"]),
        ("closed_loop", "AI Poincare (closed_loop)", PALETTE["closed_loop"]),
        ("prod_ckpt", "AI Poincare (prod_ckpt)", PALETTE["prod_ckpt"]),
    ]
    bw = 0.19
    offsets = np.linspace(-1.5 * bw, 1.5 * bw, len(series))
    for off, (key, lbl, col) in zip(offsets, series, strict=True):
        means = [tb1[key][s][0] for s in splits]
        sds = [tb1[key][s][1] for s in splits]
        ax.bar(xs + off, means, yerr=sds, capsize=2.2, width=bw, color=col, alpha=0.90, label=lbl)

    tw_s, tw_u, tw_d = tb1["twonn_note"]
    ax.text(
        0.03,
        0.96,
        f"TwoNN (off-scale): {tw_s:.2f} / {tw_u:.2f} / {tw_d:.2f} MAE",
        transform=ax.transAxes,
        va="top",
        fontsize=7.3,
        color=PALETTE["twonn"],
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fdedec", "edgecolor": "#e6b0aa", "alpha": 0.9},
    )
    ax.set_ylim(0, 0.62)
    ax.set_xticks(xs)
    ax.set_xticklabels(split_labels, fontsize=8.0)
    ax.set_ylabel("Intrinsic-Dimension MAE (lower is better)")
    ax.set_title("B. Track B1: Set-Attention ID vs. Classical MLE")
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.87), fontsize=7.2, frameon=True)
    ax.grid(axis="y", alpha=0.28)

    # --- Panel C: Track B2 Live Lean 4 Compute Savings ---
    ax = axes[2]
    tb2 = summary["track_b2"]
    b2_keys = ["pruner_off", "open_loop", "synth_cegar", "closed_loop", "prod_ckpt"]
    b2_labels = ["Pruner\nOFF", "open\nloop", "synth\ncegar", "closed\nloop", "prod\nckpt"]
    xb = np.arange(len(b2_keys))
    spd_m = [tb2[k]["speedup"][0] for k in b2_keys]
    spd_s = [tb2[k]["speedup"][1] for k in b2_keys]
    rec_m = [tb2[k]["recall"][0] for k in b2_keys]
    avoid_m = [tb2[k]["false_avoid"][0] for k in b2_keys]
    bar_cols = ["#95a5a6", PALETTE["open_loop"], PALETTE["synth_cegar"], PALETTE["closed_loop"], PALETTE["prod_ckpt"]]

    ax.bar(xb, spd_m, yerr=spd_s, capsize=3, width=0.56, color=bar_cols, alpha=0.92)
    ax.axhline(1.0, color="#7f8c8d", linestyle="--", linewidth=0.9)
    for i, (sm, av, rc) in enumerate(zip(spd_m, avoid_m, rec_m, strict=True)):
        tag = f"{sm:.2f}x\n({av:.0f}% avd)" if i > 0 else "1.00x\n(base)"
        ax.text(i, sm + spd_s[i] + 0.05, tag, ha="center", va="bottom", fontsize=7.2, fontweight="bold" if i >= 2 else "normal", color="#1b2631")
        if i >= 1:
            ax.text(i, 0.12, f"Rec\n{rc:.1f}%", ha="center", va="bottom", fontsize=6.8, color="white", fontweight="bold")

    ax.set_ylim(0, 2.75)
    ax.set_xticks(xb)
    ax.set_xticklabels(b2_labels, fontsize=8.0)
    ax.set_ylabel("Lean 4 Wall-Clock Speedup (x)")
    ax.set_title("C. Track B2: Live Lean 4 Gate Speedup & Recall")
    ax.grid(axis="y", alpha=0.28)

    fig.tight_layout()
    pdf_path = out_dir / "fig_sindy_cegar.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(out_dir / "fig_sindy_cegar.png", dpi=png_dpi, bbox_inches="tight")
    plt.close(fig)
    return pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication figures for nn-intertwiner.")
    parser.add_argument("--yukawa-dir", type=Path, default=None, help="Directory containing the four multiseed24_*.json files.")
    parser.add_argument("--sindy-json", type=Path, default=None, help="Path to sindy_cegar_ablation_n8_final.json.")
    parser.add_argument("--sindy-from-summary", action="store_true", help="Render Figure 2 directly from verified n8_final summary numbers.")
    parser.add_argument("--out-dir", type=Path, default=Path("paper/figures"), help="Output directory for PDF/PNG figures.")
    parser.add_argument("--dpi", type=int, default=300, help="DPI for companion PNG exports.")
    args = parser.parse_args()

    configure_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    generated: list[Path] = []
    if args.yukawa_dir is not None:
        generated.append(plot_yukawa_2x2(args.yukawa_dir, args.out_dir, png_dpi=args.dpi))
    if args.sindy_json is not None or args.sindy_from_summary:
        summary = load_sindy_summary(args.sindy_json, args.sindy_from_summary)
        generated.append(plot_sindy_cegar(summary, args.out_dir, png_dpi=args.dpi))

    if not generated:
        parser.error("Specify --yukawa-dir, --sindy-json, and/or --sindy-from-summary.")
    for path in generated:
        print(f"Generated {path}")


if __name__ == "__main__":
    main()
