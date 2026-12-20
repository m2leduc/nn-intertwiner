# Independent Symbolic & Tensor-Contraction RGE Audit (CP-9 / MN-R7)

This audit independently derives and verifies the 1-loop and 2-loop $\overline{\text{MS}}$ renormalization group equations (RGEs) implemented in [`src/intertwiner/rg_gauge_yukawa/rge.py`](../src/intertwiner/rg_gauge_yukawa/rge.py) and [`src/intertwiner/spin10_unification_proton/stage1_rge.py`](../src/intertwiner/spin10_unification_proton/stage1_rge.py) from first-principles universal Machacek–Vaughn tensor contractions, certified independently against exact $\mathcal{N}=1$ supersymmetric and Majorana field-theory oracles.

## Running the audit

Use the project's Python 3.12 development environment from the repository root (no extra wheels or external binaries required):

```bash
# 1. Inspect the independent N=1 SUSY & Majorana oracle self-certification
.venv/bin/python -m tools.rge_audit

# 2. Run the full RGE symbolic audit comparison suite
.venv/bin/pytest -v tests/tools/test_rge_audit.py
```

## Architecture & isolation

| Location | Responsibility |
| --- | --- |
| [`tools/rge_audit/mv_engine.py`](../tools/rge_audit/mv_engine.py) & [`mv_quartic.py`](../tools/rge_audit/mv_quartic.py) | Universal 1-loop & 2-loop Machacek–Vaughn (1983–1985) / Luo–Wang–Xiao (2003) tensor-contraction engine for general renormalizable 4D gauge–Yukawa–scalar QFTs in 2-component Weyl + real-scalar basis. Checks Yukawa symmetry, generator Hermiticity/antisymmetry, and gauge invariance $t^{A T} Y^a + Y^a t^A + \sum_b \theta^A_{ba} Y^b = 0$ before evaluation. Imports neither `intertwiner` nor SM-specific formulas. |
| [`tools/rge_audit/susy_oracles.py`](../tools/rge_audit/susy_oracles.py) | Five independent $\mathcal{N}=1$ SUSY and Majorana self-certification oracles (zero SM inputs) that certify `mv_engine.py` to machine precision against exact non-renormalization theorems and Martin–Vaughn (1994) $\overline{\text{DR}} \to \overline{\text{MS}}$ shifts. |
| [`tools/rge_audit/sm_nusm.py`](../tools/rge_audit/sm_nusm.py) | Explicit 48-Weyl-fermion, 4-real-scalar, 12-gauge-generator SM+$\nu$SM (3 RHN) tensor constructor + 1-loop & 2-loop beta extractor + 1-loop Weinberg operator ADKLR (2001) formula + exact SymPy rational Buttazzo (2013) $\to$ SU(5) $g_1$ conversion. |
| [`tools/rge_audit/stage1_models.py`](../tools/rge_audit/stage1_models.py) | Explicit 48-Weyl-fermion component Lagrangians for Stage-1 Left–Right (`LR_3221`/`LR_3221D`, 14 or 20 real scalars) and Pati–Salam (`PS_422`/`PS_422D`, 68–248 real scalars covering all 4 $(\Sigma_{15}, \Delta_L)$ combinations), deriving 1-loop Yukawa/$f_R$/$f_L$ betas and 2-loop gauge Yukawa trace vectors $Y_4$. |
| [`tests/tools/test_rge_audit.py`](../tests/tools/test_rge_audit.py) | AST isolation check (zero `intertwiner` imports in `tools/rge_audit/`), SUSY oracle certification, gauge-violation negative control, and comparison tests against production `rge.py` and `stage1_rge.py`. |

## Conventions

- **2-component Weyl $L$–$R$ convention** ($\kappa = \frac{1}{2}$, matching [`models.py`](../src/intertwiner/rg_gauge_yukawa/models.py)):
  $$-\mathcal{L}_Y = Q_L^T Y_u u^c \tilde{H} + Q_L^T Y_d d^c H + L_L^T Y_e e^c H + L_L^T Y_\nu \nu^c \tilde{H} + \frac{1}{2} (\nu^c)^T M_R \nu^c + \text{h.c.}$$
  with $H_f = Y_f Y_f^\dagger$, $R_\nu = Y_\nu^\dagger Y_\nu$, $T = \mathrm{Tr}(3 H_u + 3 H_d + H_e + H_\nu)$, and $SU(5)$ GUT-normalized hypercharge $g_1^2 = \frac{5}{3} g'^2$.
- **Scalar potential convention:** $V(H) = \lambda (H^\dagger H)^2 = \frac{1}{4!}\lambda_{abcd}\phi_a\phi_b\phi_c\phi_d$ with $\lambda_{abcd} = 2\lambda(\delta_{ab}\delta_{cd} + \delta_{ac}\delta_{bd} + \delta_{ad}\delta_{bc})$ (matching Buttazzo et al. 2013; note Luo–Xiao 2003 and ADKLR 2001 use $\lambda_{\text{LX}} = 2\lambda$, so $4\lambda$ in `bWnu_1` equals $2\lambda_{\text{ADKLR}}$).
- **Universal real-scalar / Weyl tensor convention:** $-\mathcal{L}_Y = \frac{1}{2} Y^a_{jk} \phi_a \psi_j \psi_k + \text{h.c.}$ ($Y^a = (Y^a)^T$), $-\mathcal{L}_m = \frac{1}{2} M_{jk} \psi_j \psi_k + \text{h.c.}$ ($M = M^T$), gauge invariance $t^{A T} Y^a + Y^a t^A + \sum_b \theta^A_{ba} Y^b = 0$ with Hermitian $t^A$ and Hermitian purely imaginary antisymmetric $\theta^A$.

## Independent $\mathcal{N}=1$ SUSY & Majorana Oracle Certification

Before auditing production code, `mv_engine.py` is self-certified on five independent theories with zero SM inputs:

1. **4D $\mathcal{N}=1$ Wess–Zumino ($W = \frac{1}{6} y \Phi^3$):** Verifies 1-loop & 2-loop Yukawa ($\beta^{(1)}_y = \frac{3}{2}|y|^2 y$, $\beta^{(2)}_y = -\frac{3}{2}|y|^4 y$) and F-term quartic to $\le 10^{-14}$.
2. **1-Majorana + 1-real-scalar ($\lambda = 3 y^2$):** Exercises non-holomorphic contractions ($S_2 = Y^b Y^{c\dagger} Y^a Y^{c\dagger} Y^b$ and $T_3$) that vanish in holomorphic 4D WZ, matching exact polynomials to $\le 10^{-14}$.
3. **4D $\mathcal{N}=1$ SQED with gauge-singlet Majorana mass ($W = y \Phi_0 \Phi_1 \Phi_2 + \frac{1}{2} m \Phi_0^2$, $q_0 = 0$, $q_1 = +q$, $q_2 = -q$):**
   - Exact $\overline{\text{DR}}$ non-renormalization theorem (Martin–Vaughn 1994, Eq. 2.11): $\gamma^{(2)}_{\overline{\text{DR}}}(\Phi_0)\big|_{g^2|y|^2} = 2(q_1^2 + q_2^2) g^2 |y|^2 = +4 g^2 q^2 |y|^2 \implies \beta^{(2)}_{\overline{\text{DR}}}(m) = +8 g^2 q^2 |y|^2 m$.
   - Exact 1-loop $\overline{\text{DR}} \to \overline{\text{MS}}$ shift (Martin–Vaughn 1994, Eq. 4.5): $m_{\overline{\text{MS}}} = m_{\overline{\text{DR}}}$ (since $q_0 = 0$) and $y_{\overline{\text{MS}}} = y_{\overline{\text{DR}}}[1 + \frac{g^2}{32\pi^2}(C_0 + C_1 - 2 C_2)] = y_{\overline{\text{DR}}}[1 - \frac{g^2 q^2}{32\pi^2}]$, shifting $\beta^{(2)}_{\overline{\text{MS}}}(m)\big|_{g^2|y|^2}$ by $+2$ to $+10\, g^2 q^2 |y|^2 m$.
   - The gaugino Yukawa loop contributes $-7\, g^2 q^2 |y|^2 m$; therefore the pure gauge-boson contribution MUST equal $10 - (-7) = +17\, g^2 q^2 |y|^2 m$, uniquely proving the $\overline{\text{MS}}$ gauge–Yukawa coefficient $\frac{17}{4} = \frac{11}{4}\,[Y_2^F(F)] + \frac{3}{2}\,[C_2(S) Y Y^\dagger]$ to $\le 10^{-14}$.
4. **4D $\mathcal{N}=1$ SQED D-term quartic ($N_c = 1, 2$ chiral pairs):** Verifies 1-loop & 2-loop $\overline{\text{MS}}$ quartic beta tensors against the exact $\overline{\text{DR}} \to \overline{\text{MS}}$ shift ($\delta\lambda_4 = -A$, $\delta y_g = -\frac{1}{2}$) to $\le 10^{-11}$.
5. **4D $\mathcal{N}=1$ $SU(2)$ SUSY ($N_d = 2$ chiral doublets):** Verifies non-Abelian 1-loop/2-loop gauge betas ($-5, -17$), 2-loop $\overline{\text{MS}}$ gaugino Yukawa ($-\frac{525}{16} g^5$ with $\delta y_g = +\frac{5}{8}$), and 1-loop D-term quartic invariance to $\le 10^{-13}$.

## Audit Results Summary

| Sector | Production Target | Status | Max Residual |
| --- | --- | --- | --- |
| SM+$\nu$SM 1-loop gauge (`b1_1..b3_1`) | `rge.py:57-59` | **EXACT MATCH** | $\le 10^{-13}$ |
| SM+$\nu$SM 1-loop Higgs quartic (`blam_1`) | `rge.py:64-70` | **EXACT MATCH** | $\le 10^{-13}$ |
| SM+$\nu$SM 1-loop Yukawas (`bYu_1..bYnu_1`) | `rge.py:72-79` | **EXACT MATCH** | $\le 10^{-12}$ |
| SM+$\nu$SM 1-loop heavy RHN mass (`bMR_1`) | `rge.py:84` | **EXACT MATCH** | $\le 10^{-12}$ |
| SM+$\nu$SM 1-loop Weinberg (`bWnu_1`) | `rge.py:85-89` | **EXACT MATCH** (ADKLR 2001) | $\le 10^{-13}$ |
| SM+$\nu$SM 2-loop gauge (`b1_2..b3_2`) | `rge.py:109-120` | **EXACT MATCH** | $\le 10^{-12}$ |
| SM+$\nu$SM 2-loop Yukawas (`bYu_2..bYnu_2`, 60+ terms incl. non-commuting $H_u H_d$) | `rge.py:123-193` | **EXACT MATCH** | $\le 10^{-10}$ |
| SM+$\nu$SM 2-loop Higgs quartic (`blam_2`, all 33 terms) | `rge.py:196-224` | **EXACT MATCH** | $\le 10^{-11}$ |
| SM+$\nu$SM 2-loop `bMR_2` pure-Yukawa terms | `rge.py:232-237` | **EXACT MATCH** | $\le 10^{-12}$ |
| SM+$\nu$SM 2-loop `bMR_2` gauge–Yukawa terms | `rge.py:235` | **RECTIFIED & EXACT MATCH** (see below) | $\le 10^{-11}$ |
| Stage-1 LR (`LR_3221`/`LR_3221D`, `has_delta_l` $\in \{\text{F},\text{T}\}$) | `stage1_rge.py:58-137` | **EXACT MATCH** (`bYq1..bfL, Y4`) | $\le 10^{-12}$ |
| Stage-1 PS (`PS_422`/`PS_422D`, all 4 $(\Sigma_{15}, \Delta_L)$ configs) | `stage1_rge.py:140-236` | **EXACT MATCH** (`bY1..bfL, Y4`) | $\le 10^{-11}$ |

## Confirmed & Rectified Discrepancy: 2-Loop Gauge–Yukawa Term in `bMR_2` (`rge.py:235`)

> [!NOTE]
> Detected during the CP-9 audit, reported with its full numerical impact before modification per the CP-9 fail-safe rule, and subsequently rectified in [`src/intertwiner/rg_gauge_yukawa/rge.py:235`](../src/intertwiner/rg_gauge_yukawa/rge.py#L235) and [`tests/rg_cosmo/test_rg_flow.py:218`](../tests/rg_cosmo/test_rg_flow.py#L218) after explicit user approval.

### Exact term & derivation

Prior to rectification, [`src/intertwiner/rg_gauge_yukawa/rge.py:232-237`](../src/intertwiner/rg_gauge_yukawa/rge.py#L232-L237) contained:

```python
gam2_nuR = (
    -0.25 * (Rnu @ Rnu)
    - 0.25 * (Ynu.conj().T @ He @ Ynu)
    + (-1.5 * T + 0.75 * g1_2 + (15.0 / 4.0) * g2_2) * Rnu
)
bMR_2 = gam2_nuR.T @ MR + MR @ gam2_nuR + 4.0 * (Rnu.T @ MR @ Rnu)
```

- **Pure-Yukawa terms** (`-1/4 Rnu^2`, `-1/4 Ynu^dag He Ynu`, `-3/2 T Rnu`, `+4 Rnu^T MR Rnu`): **all 4 exact.**
- **Gauge–Yukawa term in `gam2_nuR`:**
  - **Pre-fix (`rge.py:235`):**
    $$\left(\frac{3}{4} g_1^2 + \frac{15}{4} g_2^2\right) R_\nu = \frac{5}{2} \cdot 2 C_2(L_L)\, R_\nu = (0.75\, g_1^2 + 3.75\, g_2^2) R_\nu$$
  - **Rectified exact $\overline{\text{MS}}$ result** (Machacek–Vaughn II, Nucl. Phys. B236 (1984) 221; Luo–Wang–Xiao, PRD 67, 065019 (2003); Ibarra–Strobl–Toma, PRD 102, 055011 (2020), Eq. 7; and independently proved by Oracle #3 above):
    $$\frac{17}{4} \cdot 2 C_2(L_L)\, R_\nu = \frac{17}{2} \left(\frac{3}{20} g_1^2 + \frac{3}{4} g_2^2\right) R_\nu = \mathbf{\left(\frac{51}{40} g_1^2 + \frac{51}{8} g_2^2\right) R_\nu} = (1.275\, g_1^2 + 6.375\, g_2^2) R_\nu$$
    (For diagonal $M_R$, $\beta^{(2)}_{M_R} = \gamma_2^T M_R + M_R \gamma_2 + \dots$ yields $\left(\frac{51}{20} g_1^2 + \frac{51}{4} g_2^2\right) R_\nu M_R$, or $\left(\frac{17}{4} g'^2 + \frac{51}{4} g_2^2\right) R_\nu M_R$ in hypercharge $g'$ normalization.)
  - **Exact discrepancy fixed:** $+\left(\frac{21}{40} g_1^2 + \frac{21}{8} g_2^2\right) R_\nu = \frac{7}{4} \cdot 2 C_2(L_L) R_\nu$ in `gam2_nuR`.
  - **Root cause:** The original transcription retained only the bare Landau-gauge $+\frac{5}{2} Y_2^F(F)$ fermion anomalous-dimension contribution (`(5/2) * 2 * (3/20 g1^2 + 3/4 g2^2) = 3/4 g1^2 + 15/4 g2^2`) and omitted the $+\frac{1}{4} Y_2^F(F) + \frac{3}{2} C_2(S)_{bc} Y^b Y^{c\dagger}$ gauge-vertex and internal-scalar-Casimir contributions.

### Measured numerical impact on Spin(10) observables

Evaluated in-memory without modifying production code across three representative Spin(10) GUT boundaries ($M_{\text{GUT}} = 2 \times 10^{16}\text{ GeV}$ for 1-stage coupled RG; `PS_422` for 2-stage coupled RG):

| Benchmark | $\Delta M_{R_3}/M_{R_3}$ | $\Delta(\Delta m^2_{31})/\Delta m^2_{31}$ | $\Delta\chi^2_{M_Z}/\chi^2_{M_Z}$ | $\Delta\eta_B/\eta_B$ | $\Delta M_{\text{GUT}}/M_{\text{GUT}}$ | $\Delta\tau_p/\tau_p$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Typical Spin(10) ($y_t=0.55$, $y_{\nu 3}=0.55$, $M_{R_3}=10^{13}\text{ GeV}$) | $-1.75\times 10^{-4}$ | $+3.76\times 10^{-4}$ | $+6.09\times 10^{-5}$ | $+3.87\times 10^{-5}$ | $0$ | $0$ |
| Large-$Y_\nu$ ($y_t=0.90$, $y_{\nu 3}=1.00$, $M_{R_3}=10^{13}\text{ GeV}$) | $-4.84\times 10^{-4}$ | $+9.19\times 10^{-4}$ | $+1.65\times 10^{-4}$ | $+7.39\times 10^{-5}$ | $0$ | $0$ |
| Low-$M_R$ long-running ($y_t=0.55$, $y_{\nu 3}=0.80$, $M_{R_3}=10^{10}\text{ GeV}$) | $-6.23\times 10^{-4}$ | $+1.21\times 10^{-3}$ | $+9.46\times 10^{-5}$ | $-2.18\times 10^{-2}$ (cancellation point, $\eta_B\sim 10^{-23}$) | $+3.20\times 10^{-8}$ | $+1.26\times 10^{-7}$ |

All shifts are sub-permille on $M_{R_3}$, $\Delta m^2_{31}$, and $\chi^2_{M_Z}$, and $\lesssim 10^{-7}$ on $M_{\text{GUT}}$ and $\tau_p$. No qualitative Spin(10) unification, proton-decay, or leptogenesis conclusions are affected.

## Documented Stage-1 `dWnu` Effective Approximations

In [`stage1_rge.py`](../src/intertwiner/spin10_unification_proton/stage1_rge.py), all renormalizable Yukawa betas (`bYq1..bfL` for LR; `bY1..bfL` for PS) and 2-loop gauge Yukawa traces `Y4` match exact Machacek–Vaughn contractions to machine precision. For the non-renormalizable / type-II effective operator `W_nu` during Stage-1 running ($M_{\text{GUT}} \to M_I$), the production engine uses two explicitly documented modeling assumptions outside the renormalizable MV I–III scope:

1. **`has_delta_l=True` (LR/PS with active $\Delta_L$):** `dWnu` evolves with the exact 1-loop anomalous dimension of $f_L$ (neglecting the running of the scalar-potential ratio $\mu_{\Delta_L} / M_{\Delta_L}^2$).
2. **`has_delta_l=False` (LR/PS without $\Delta_L$):** `dWnu` uses an effective dim-5 approximation (`(-3 g2L^2 + 2 T11) W + 0.5 (Hl W + W Hl^T)` for LR; `(-3 g2L^2 + 8 TY11 + TZ11) W + 0.5 (H_eff W + W H_eff^T)` for PS), omitting unknown intermediate bidoublet quartic couplings and $Y_{\ell 2}$ vs $Y_{\ell 1}$ vertex splitting.

## References

- M. E. Machacek and M. T. Vaughn, *Two-loop renormalization group equations in a general quantum field theory*, I: Nucl. Phys. B **222** (1983) 83; II: Nucl. Phys. B **236** (1984) 221; III: Nucl. Phys. B **249** (1985) 70.
- M.-x. Luo, H.-w. Wang, and Y. Xiao, *Two-loop renormalization group equations in general gauge field theories*, Phys. Rev. D **67**, 065019 (2003) [hep-ph/0211440].
- M.-x. Luo and Y. Xiao, *Two-loop renormalization group equations in the Standard Model*, Phys. Rev. Lett. **90**, 011601 (2003) [hep-ph/0207271].
- S. P. Martin and M. T. Vaughn, *Regularization dependence of running couplings in softly broken supersymmetry*, Phys. Lett. B **318** (1993) 331; *Two-loop renormalization group equations for soft supersymmetry-breaking couplings*, Phys. Rev. D **50** (1994) 2282 [hep-ph/9311340].
- S. Antusch, M. Drees, J. Kersten, M. Lindner, and M. Ratz, *Neutrino mass operator renormalization revisited*, Phys. Lett. B **519** (2001) 238 [hep-ph/0108005].
- D. Buttazzo, G. Degrassi, P. P. Giardino, G. F. Giudice, F. Sala, A. Salvio, and A. Strumia, *Investigating the near-criticality of the Higgs boson*, JHEP **12** (2013) 089 [arXiv:1307.3536].
- I. Schienbein, F. Staub, T. Steudtner, and K. Svirina, *Revisiting RGEs for general gauge theories*, Nucl. Phys. B **939** (2019) 1 [arXiv:1809.06797].
- A. Ibarra, P. Strobl, and T. Toma, *Two-loop renormalization group equations for right-handed neutrino masses and phenomenological implications*, Phys. Rev. D **102**, 055011 (2020) [arXiv:2006.13584].
