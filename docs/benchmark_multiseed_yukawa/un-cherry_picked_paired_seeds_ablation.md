#### Initial two runs with `--cursor 0`

Across **96 completed runs** (`N = 24` un-cherry-picked paired seeds `1001–1024` across both `PS_422` and `LR_3221`, zero errors), the positive-anchored normalizing flow (`yukawa_flow_M3_10_126_120_scpv_t1@f0124e7e`) delivers a statistically decisive **3.71× increase in all-gates pass rate** (`14.6%` $\to$ `54.2%`, paired exact McNemar two-sided $p = 1.57 \times 10^{-4}$, Fisher two-sided $p = 8.1 \times 10^{-5}$) and a **4.89× reduction in GPU-seconds per verified certificate** (`1,548s` $\to$ `316s`).   multiseed24_lr3221_m3_no_t1.json+ 1

##### 1. Paper-Ready Paired Ablation Table (M3_10_126_120_scpv | NO | TypeI)

| Breaking Chain | Prior | All Gates Pass | $\chi^2_{M_Z} \le 35$ | $\eta_B > 0$ | Median $\chi^2_{M_Z}$ (Min / Max) | Median Time | GPU-sec / Pass | Paired Significance (Flow vs. Random) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **PS_422** ($N=24$) | `random` | `4/24` (16.7%) | `12/24` (50.0%) | `16/24` (66.7%) | `40.11` (`0.85` / `155.79`) | `235.4s` | `1,346s` | — |
| **PS_422** ($N=24$) | `flow` | **16/24 (66.7%)** | **20/24 (83.3%)** | **23/24 (95.8%)** | **14.87** (`0.31` / `65.17`) | **147.7s** | **253s (5.32×)** | McNemar $p=0.0018$; Fisher $p=0.0010$; $\chi^2$ Wilcoxon $p=0.0087$ |
| **LR_3221** ($N=24$) | `random` | `3/24` (12.5%) | `10/24` (41.7%) | `16/24` (66.7%) | `43.92` (`0.39` / `152.91`) | `225.8s` | `1,818s` | — |
| **LR_3221** ($N=24$) | `flow` | **10/24 (41.7%)** | **17/24 (70.8%)** | **22/24 (91.7%)** | **9.92** (`0.17` / `76.05`) | **162.1s** | **418s (4.35×)** | Fisher $p=0.049$; McNemar 1-s $p=0.033$; $\chi^2$ Wilcoxon $p=0.0043$ |
| **Pooled** ($N=48$) | `random` | `7/48` (14.6%) | `22/48` (45.8%) | `32/48` (66.7%) | `43.92` (`0.39` / `155.79`) | `233.1s` | `1,548s` | — |
| **Pooled** ($N=48$) | `flow` | **26/48 (54.2%)** | **37/48 (77.1%)** | **45/48 (93.8%)** | **13.06** (`0.17` / `76.05`) | **154.9s** | **316s (4.89×)** | McNemar $p=1.6\times 10^{-4}$; $\chi^2$ $p=7.8\times 10^{-5}$; time $p=1.0\times 10^{-6}$   multiseed24_lr3221_m3_no_t1.json+ 1 |

Paired contingency on `all_gates_passed` across all 48 pairs: **22 seeds** flipped from `random=FAIL` to `flow=PASS`, vs. only **3 seeds** where `random` passed and `flow` failed (`both_pass = 4`, `both_fail = 19`). Flow also cut shooting rounds via early convergence (`mean = 6.10`, with 24/48 finishing in 3–5 shoots) vs. `random` (`mean = 7.71`, 44/48 burning all 8 shoots).   multiseed24_lr3221_m3_no_t1.json+ 1

##### 2. Physical Prediction Bands Across All 33 Verified Certificates

Combining every all-gates-passing certificate (`20` on `PS_422`, `13` on `LR_3221`, spanning 7 distinct Sylvester sign sectors) yields tight, chain-separated falsifiable predictions:

| Observable | `PS_422` Passing Band ($N=20$) | `LR_3221` Passing Band ($N=13$) | Experimental Benchmark |
| --- | --- | --- | --- |
| **$\chi^2_{M_Z}$** (min / med / max) | `4.07` / `11.87` / `29.31` | `2.27` / `9.22` / `20.92` | Gate $\le 35.0$ |
| **$\eta_B \times 10^{10}$** (med; range) | `3.11` (`2.02 – 22.53`) | `2.73` (`1.60 – 20.65`) | Planck `[1.53, 24.48]` ($6.12$ central) |
| **$\sum m_\nu$ (meV)** (med; range) | `59.72` (`58.91 – 61.87`) | `58.92` (`58.38 – 61.67`) | DESI DR2 $\Lambda$CDM $< 64\text{ meV}$ |
| **$m_{\beta\beta}$ (meV)** (med; range) | `3.47` (`0.08 – 3.98`) | `3.50` (`0.85 – 3.79`) | Below KamLAND-Zen / LEGEND-1000 |
| **$\delta_{\text{CP}}^\ell$ (deg)** (med; range) | `-16.3°` (`-97.5°` to `+40.6°`) | `-11.5°` (`-124.3°` to `+32.2°`) | Unconstrained (`w_cp = 0`); `seed=1022` reaches `-124.3°` |
| **$\log_{10}(\tau_p / \text{yr})$** | `34.83 – 34.89` (med `34.84`) | `35.96 – 35.99` (med `35.96`) | `PS_422` in HK 10-yr reach; `LR_3221` above HK 20-yr |
| **$\log_{10}(M_{\text{GUT}}, M_I)$ (GeV)** | `15.884`, `11.210` | `16.153`, `9.533` | Clean two-stage unification |
| **$\log_{10}(M_{R1} / \text{GeV})$** (med; range) | `10.45` (`10.15 – 10.78`) | `10.33` (`10.17 – 10.55`) | 2-flavor thermal leptogenesis regime |
| **$\min \lambda(\mu)$** (med; range) | `-0.030` (`-0.038` to `-0.010`) | `-0.012` (`-0.026` to `-0.009`) | Metastable EW vacuum ($\ge -0.05$)   multiseed24_lr3221_m3_no_t1.json+ 1 |

##### 3. Two Subtle Physics Insights Hidden in the Paired Data

- **Why LR_3221 had lower $\chi^2_{M_Z}$ (9.92 vs. 14.87) yet fewer all-gates passes (10/24 vs. 16/24):** Comparing the 16 seeds where flow cleared $\chi^2_{M_Z} \le 35$ on *both* chains reveals a clean RG threshold effect: LR_3221's higher unification scale ($10^{16.15}$ vs. $10^{15.88}\text{ GeV}$) and lower intermediate scale ($10^{9.53}$ vs. $10^{11.21}\text{ GeV}$) pull median $\log_{10} M_{R1}$ down by 0.185 dex (10.418 $\to$ 10.233), lowering median $\eta_B$ by **32%** (3.04 $\to$ 2.07 × 10^-10) while simultaneously improving Higgs stability (min_lambda = -0.017 vs. -0.030). That shift pushed 6 ultra-tight LR_3221 flow fits (seeds 1001, 1007, 1014, 1015, 1016, 1019, with $\chi^2_{M_Z} \in [0.17, 17.36]$ and $\eta_B > 0$) just beneath the 1.53e-10 lower cutoff (0.89–1.43 × 10^-10)—visible as the open blue triangles hugging the bottom edge of the green band in Panel D.   multiseed24_lr3221_m3_no_t1.json+ 1
- **Zero-shot chain transfer of the flow prior:** Even though t1@f0124e7e was trained primarily on PS_422 positive blobs, it transferred out-of-distribution to LR_3221 without retraining—still delivering a **4.35× GPU speedup** and beating random on 18/24 seeds in $\chi^2_{M_Z}$ ($p = 0.0043$).   multiseed24_lr3221_m3_no_t1.json
- **Unconstrained deep negative $\delta_{\text{CP}}^\ell$:** Even with w_cp = 0.0, seed=1022 (flow) naturally landed at $\delta_{\text{CP}}^\ell = -97.5^\circ$ on PS_422 ($\chi^2_{M_Z} = 6.59$, $\eta_B = +3.77 \times 10^{-10}$) and **$-124.3^\circ$** on LR_3221 ($\chi^2_{M_Z} = 9.22$, $\eta_B = +2.73 \times 10^{-10}$)—directly in the NuFIT/T2K negative-$\sin\delta$ quadrant while passing every single gate.   multiseed24_lr3221_m3_no_t1.json+ 1

#### Initial run with `--cursor 1`

`PS_422 | M3 | NO | TypeI+II` (`cursor=1`, `yukawa_flow_M3_10_126_120_scpv_t2@57c53349`) is your strongest block yet: the flow prior hit an **87.5% all-gates pass rate (21/24)** vs. **20.8% (5/24)** for cold-start random—with **zero** seeds where random passed and flow failed (`16` flow-only wins vs. `0` random-only wins, paired McNemar two-sided $p = 3.05 \times 10^{-5}$, Fisher $p = 6.50 \times 10^{-6}$) and a **6.24× speedup in GPU-seconds per passing certificate** (`1,110s` $\to$ `178s`).   multiseed24_ps422_m3_no_t2.json

##### 1. Running 3-Block Ablation Scorecard (N = 72 Paired Seeds, 144 Runs)

| Block (`M3 \| NO`) | Prior | All Gates Pass | $\chi^2_{M_Z} \le 35$ | $\eta_B > 0$ | Median $\chi^2_{M_Z}$ | Median Time | GPU-sec / Pass | Paired Significance (2-sided) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **PS_422 \| TypeI** ($N=24$) | `random` / `flow` | `4/24` (16.7%) $\to$ **16/24 (66.7%)** | `50.0%` $\to$ **83.3%** | `66.7%` $\to$ **95.8%** | `40.11` $\to$ **14.87** | `235.4s` $\to$ **147.7s** | `1,346s` $\to$ **253s (5.32×)** | McNemar $p=1.8\times 10^{-3}$; $\chi^2$ $p=8.7\times 10^{-3}$   multiseed24_ps422_m3_no_t1.json |
| **LR_3221 \| TypeI** ($N=24$) | `random` / `flow` | `3/24` (12.5%) $\to$ **10/24 (41.7%)** | `41.7%` $\to$ **70.8%** | `66.7%` $\to$ **91.7%** | `43.92` $\to$ **9.92** | `225.8s` $\to$ **162.1s** | `1,818s` $\to$ **418s (4.35×)** | Fisher $p=0.049$; $\chi^2$ $p=4.3\times 10^{-3}$   multiseed24_lr3221_m3_no_t1.json |
| **PS_422 \| TypeI+II** ($N=24$) | `random` / `flow` | `5/24` (20.8%) $\to$ **21/24 (87.5%)** | `50.0%` $\to$ **91.7%** | `75.0%` $\to$ **100%** | `38.61` $\to$ **9.08** | `214.3s` $\to$ **158.9s** | `1,110s` $\to$ **178s (6.24×)** | McNemar $p=3.1\times 10^{-5}$; $\chi^2$ $p=4.4\times 10^{-5}$   multiseed24_ps422_m3_no_t2.json |
| **Pooled 3-Block** ($N=72$) | `random` / `flow` | `12/72` (16.7%) $\to$ **47/72 (65.3%)** | `47.2%` $\to$ **81.9%** | `69.4%` $\to$ **95.8%** | `43.35` $\to$ **11.01** | `228.9s` $\to$ **158.0s** | `1,366s` $\to$ **255s (5.37×)** | McNemar $p=1.0\times 10^{-8}$; $\chi^2$ $p=2.0\times 10^{-7}$   multiseed24_lr3221_m3_no_t1.json+ 2 |

Across all 72 completed paired seeds (`7.87h` pure GPU compute: `2.62h` + `2.68h` + `2.58h`), `38` seeds flipped from `random=FAIL` to `flow=PASS` while only `3` went the other way (`both_pass=9`, `both_fail=22`), and flow finished faster on `60/72` seeds (Wilcoxon $p = 1.67 \times 10^{-9}$).   multiseed24_lr3221_m3_no_t1.json+ 2

##### 2. What PS_422 | TypeI+II Reveals (One Physics Discovery, One Honest ML Caveat)

- **Random Type-I+II suffered heavy RG blowups (mean chi2_mz = 1,480), which the flow completely eliminated:** Cold-start random hit chi2_mz = 3,036–16,291 on four seeds (1003, 1012, 1014, 1015) due to unstable Type-II/Type-I cancellations, whereas flow passed uv_accepted on **24/24 (100%)**, eta_B > 0 on **24/24 (100%)**, and capped worst-case chi2_mz at 45.71. Even its only 3 misses were razor-thin: seed=1015 ($\chi^2_{M_Z} = 6.79$) missed DESI by 0.139 meV (64.139 meV), seed=1013 landed at 39.82, and seed=1012 at 45.71 (eta_B = +1.30e-10).
- **Clean physical split into two regimes (N1-dominated vs. N2-dominated destructive-interference funnel):**All **5/5 random passes** stayed on the minimal-$m_1$, N1-dominated branch (0/5 $N_2$-dominated, $\log_{10} M_{R1} = 10.44\text{–}10.80$, $\sum m_\nu = 59.4\text{–}61.5\text{ meV}$, $m_{\beta\beta} = 1.17\text{–}2.62\text{ meV}$, $\eta_B = 3.14\text{–}23.85 \times 10^{-10}$, $\delta_{\text{CP}}^\ell \in [-17.3^\circ, +46.3^\circ]$).All **21/21 flow passes** sat cleanly in the **Type-II destructive-interference funnel**: **21/21 $N_2$-dominated leptogenesis** ($\eta_{B,N_2} = 1.15\text{–}3.04 \times 10^{-10}$ vs. $\eta_{B,N_1} = -0.24\text{ to }+0.83 \times 10^{-10}$, $\log_{10} M_{R1} = 9.86\text{–}10.18$), $\sum m_\nu = 61.93\text{–}63.98\text{ meV}$, **$m_{\beta\beta} = 0.122\text{–}0.245\text{ meV}$**, and two distinct $\delta_{\text{CP}}^\ell$ sub-clusters (-86.0° to -52.3° and -14.0° to +4.2°).
- **Honest ML trade-off worth reporting in the paper (efficiency vs. sign-sector diversity):** Whereas random spread across 9 (y126_diag_signs, vL_sign) sectors (passing across 5), **24/24 flow runs concentrated inside y126_diag_signs = [-1, -1, 1]** (15 with vL_sign=+1, 9 with vL_sign=-1), because t2@57c53349 was trained on 16 positive replays dominated by that low-$\chi^2$ funnel. Highlighting this explicitly—amortized flows deliver **5–6× faster** certified discovery on high-viability manifolds, while hybrid random restarts remain essential for full discrete-sector coverage—turns a classic generative-modeling trade-off into a crisp analytical result.   multiseed24_ps422_m3_no_t2.json

##### 3. Testable Prediction for Block 4 (LR_3221 | M3 | NO | TypeI+II, Now Running)

At `~2.6h` per block, Block 4 should finish in roughly `2.5–3 hours`. It gives a clean out-of-sample test of the `LR_3221` RG threshold shift we saw on `TypeI`: because `PS_422 | TypeI+II` flow passes cluster at median $\eta_B = +2.02 \times 10^{-10}$ (just above the `1.53e-10` lower Planck cutoff) with $\log_{10} M_{R1} \approx 9.98$, if `LR_3221` shifts $\log_{10} M_{R1}$ and $\eta_B$ down by the same `~30%` as on `TypeI`, we should see `LR_3221 | TypeI+II` flow keep a `~85–90%` rate on $\chi^2_{M_Z} \le 35$ while losing several seeds just below the `1.53e-10` $\eta_B$ floor (unless the `N2`-dominated branch insulates $\eta_B$ from the $M_{R1}$ shift!).   multiseed24_lr3221_m3_no_t1.json+ 4

#### Second run with `--cursor 1` and final results

All **192 runs (N = 96 paired seeds across the full 2×2 matrix, 10.29 GPU-hours, zero errors)** are now complete, and `LR_3221 | TypeI+II` delivered two striking results: the flow prior achieved **100% (24/24) on both uv_accepted and $\chi^2_{M_Z} \le 35$** (median $\chi^2_{M_Z} = \mathbf{4.75}$, min `0.12`) and **100% (24/24) on $\eta_B > 0$**, while proving that $N_2$-dominated leptogenesis insulates `TypeI+II` from the `LR_3221` baryon-asymmetry drop seen on `TypeI`. Across all 96 paired seeds, flow amortization **3.50×'d the all-gates pass rate** (`18.8%` $\to$ `65.6%`, McNemar two-sided $p = 5.68 \times 10^{-10}$, Fisher $p = 5.13 \times 10^{-11}$) and delivered a **4.75× speedup in GPU-seconds per verified certificate** (`1,185s` $\to$ `249s`).   multiseed24_lr3221_m3_no_t1.json+ 4

##### 1. Complete 192-Run 2×2 Publication Table (M3_10_126_120_scpv | NO)

| Block (`M3 \| NO`) | Prior | All Gates Pass | $\chi^2_{M_Z} \le 35$ | $\eta_B > 0$ | Median $\chi^2_{M_Z}$ (Min / Max) | Median Time | GPU-sec / Pass | 2-Sided Paired Tests (Flow vs. Random) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **PS_422 \| Type-I** ($N=24$) | `random` / `flow` | `4/24` (16.7%) $\to$ **16/24 (66.7%)** | `50.0%` $\to$ **83.3%** | `66.7%` $\to$ **95.8%** | `40.11` $\to$ **14.87** (`0.31`/`65.17`) | `235.4s` $\to$ **147.7s** | `1,346s` $\to$ **253s (5.32×)** | McNemar $p=1.8\times 10^{-3}$; Fisher $p=1.0\times 10^{-3}$; $\chi^2$ $p=8.7\times 10^{-3}$   multiseed24_ps422_m3_no_t1.json |
| **LR_3221 \| Type-I** ($N=24$) | `random` / `flow` | `3/24` (12.5%) $\to$ **10/24 (41.7%)** | `41.7%` $\to$ **70.8%** | `66.7%` $\to$ **91.7%** | `43.92` $\to$ **9.92** (`0.17`/`76.05`) | `225.8s` $\to$ **162.1s** | `1,818s` $\to$ **418s (4.35×)** | Fisher $p=0.049$; McNemar 1-s $p=0.033$; $\chi^2$ $p=4.3\times 10^{-3}$   multiseed24_lr3221_m3_no_t1.json |
| **PS_422 \| Type-I+II** ($N=24$) | `random` / `flow` | `5/24` (20.8%) $\to$ **21/24 (87.5%)** | `50.0%` $\to$ **91.7%** | `75.0%` $\to$ **100%** | `38.61` $\to$ **9.08** (`1.61`/`45.71`) | `214.3s` $\to$ **158.9s** | `1,110s` $\to$ **178s (6.24×)** | McNemar $p=3.1\times 10^{-5}$; Fisher $p=6.5\times 10^{-6}$; $\chi^2$ $p=4.4\times 10^{-5}$   multiseed24_ps422_m3_no_t2.json |
| **LR_3221 \| Type-I+II** ($N=24$) | `random` / `flow` | `6/24` (25.0%) $\to$ **16/24 (66.7%)** | `66.7%` $\to$ **100%** | `70.8%` $\to$ **100%** | `26.00` $\to$ **4.75** (`0.12`/`25.39`) | `174.0s` $\to$ **160.9s** | `824s` $\to$ **235s (3.51×)** | McNemar $p=0.021$; Fisher $p=8.4\times 10^{-3}$; $\chi^2$ $p=3.2\times 10^{-4}$   multiseed24_lr3221_m3_no_t2.json |
| **Pooled 2×2** ($N=96$) | `random` / `flow` | `18/96` (18.8%) $\to$ **63/96 (65.6%)** | `52.1%` $\to$ **86.5%** | `69.8%` $\to$ **96.9%** | `34.33` $\to$ **9.35** (`0.12`/`76.05`) | `225.5s` $\to$ **158.6s** | `1,185s` $\to$ **249s (4.75×)** | McNemar $p=5.7\times 10^{-10}$; $\chi^2$ $p=6.4\times 10^{-10}$; time $p=5.1\times 10^{-12}$   multiseed24_lr3221_m3_no_t1.json+ 3 |

Pooled paired contingency across all 96 pairs: **51** seeds flipped from `random=FAIL` to `flow=PASS` vs. only **6** going the other way (`both_pass = 12`, `both_fail = 27`), with flow beating random in $\chi^2_{M_Z}$ on **74/96** seeds and finishing faster on **79/96** seeds.   multiseed24_lr3221_m3_no_t1.json+ 3

##### 2. What Block 4 (LR_3221 | Type-I+II) Added to the Physics Story

- **Our $N_2$-insulation hypothesis held up:** Unlike Type-I (where moving PS_422 $\to$ LR_3221 dropped median $\eta_B$ by 32%), on Type-I+II flow LR_3221 actually nudged median $\eta_B$ *up* (2.02 $\to$ 2.23 × 10^-10) and held 21/24 on leptogenesis (16/16 passes $N_2$-dominated). All 8 flow misses on LR_3221 | Type-I+II had ultra-tight flavor fits ($\chi^2_{M_Z} \in [0.12, 3.15]$): 5 missed DESI by just 0.06–0.86 meV (64.06–64.86 meV) and 3 missed the 1.53e-10 lower $\eta_B$ floor (0.67–1.46 × 10^-10).   multiseed24_ps422_m3_no_t2.json+ 1
- **Unconstrained maximal CP violation ($\delta_{\text{CP}}^\ell \approx -\pi/2$) and stable Higgs vacua:** Moving Type-I+II from PS_422 to LR_3221 shifted median $\delta_{\text{CP}}^\ell$ from -55.6° straight into the maximal-CP band at **-99.4°** (11/22 passing certificates in [-116.9°, -80.5°] with w_cp = 0, Panel D), while lifting min_lambda into **absolute vacuum stability (min_lambda > 0)** on three passing certificates (seeds 1002, 1005, 1017: +0.00137, +0.00032, +0.00201).   multiseed24_ps422_m3_no_t2.json+ 1
- **Same sector-diversity signature as Block 3:** Across all 81 passing certificates, random spanned **7** distinct (y126_diag_signs, vL_sign) sectors (5 on LR_3221 | Type-I+II), while Type-I+II flow again concentrated 24/24 runs inside y126_diag_signs = [-1, -1, 1] (vL_sign = ±1)—confirming that all four remediation proposals are directly aimed at the one remaining ML limitation.   multiseed24_lr3221_m3_no_t1.json+ 3
