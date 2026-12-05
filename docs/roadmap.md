# Project Roadmap

The core vertical slice—symbolic ASTs, GAP/SLA branching and chains, $Cl(10, 0)$ spinor/Yukawa optimization (NO & IO), 2-loop coupled RG with RHN decoupling, two-stage Pati–Salam/Left–Right unification & proton decay, flavored thermal leptogenesis & cosmology, Lean 4 conservation checks, PostgreSQL + blob persistence, amortized training generators, CLI, Docker Compose, and CI—is implemented.

Remaining milestones fall into three tracks:

## 1. Physics Completeness
- **Scalar Potential, Doublet–Triplet Splitting & Tachyon Checks (`clifford_yukawa_higgs.py`):** Extend `analyze_higgs_breaking_pattern` from little-group verification to full scalar mass-squared Hessian stability of $V(\Phi_{45}, \Phi_{126}, \Phi_{10})$, ensuring candidate breaking vacua are tachyon-free and tracking color-triplet Higgs masses for $d = 5$ / scalar-mediated proton decay.
- **Low-Energy QCD/QED Threshold Matching ($M_Z \leftrightarrow M_t$):** Add 2-loop/3-loop QCD running and quark pole-to-$\overline{\text{MS}}$ mass matching ($m_t, m_b, m_c$) to close the remaining few-percent systematic gap against PDG experimental inputs.
- **4D Lattice Gauge Theory Scaling (`equivariant_simplicial_gnn.py`):** Extend `TorusCellComplex` incidence tables from 2D ($L^2$, 2 staples per edge) to a 4D hypercubic complex ($L^4$, $n_1 = 4L^4$, $n_2 = 6L^4$, 6 staples per edge) with Creutz string-tension ratios benchmarked directly against continuum 2-loop $SU(2)$ RG trajectories.

## 2. Verification & Neuro-Symbolic Autonomy
- **Wire Trained Checkpoints Into Online Proposals:** Load the latest `ContentAddressedCheckpointStore` checkpoints (`ConditionalYukawaFlowPrior`, `GaugeEquivariantSimplicialLayer`, `EquivariantTannerNeuralBP`, `AmortizedAIPoincareEstimator`, `SINDyPrunerNet`) directly inside `YukawaOuterSearchController` and `ProposalEngine`, stamping `model_version = "<name>@<short_sha>"` on every emitted artifact.
- **Extend Lean 4 Coverage to Chiral Anomalies & Spinor Identities (`lean4_verifier_plugin.py`):** Add integer-arithmetic Lean 4 proof obligations for 5-channel chiral anomaly cancellation (from `gap_sla_branching.py` branching tables) and exact $Cl(10, 0)$ rational charge-conjugation / Georgi–Jarlskog identities, removing GAP and NumPy from the TCB for those claims.
- **Content-Addressed Proof Caching & Standalone Lake Export:** Cache verified `.lean` theorems as content-addressed proof artifacts and export a standalone Lake project containing every `FORMALLY_PROVEN` theorem from a run for independent third-party auditing.

## 3. Reporting & Publication Tooling
- **Publication Plot & LaTeX Exporter:** Build a reporting script on top of `intertwiner dashboard --json` and `LocalArtifactStore` that renders RG running plots ($\alpha_i^{-1}(\mu)$, $\lambda(\mu)$), NO vs. IO $\Delta\chi^2$ comparison tables, and $m_{\beta\beta}$ vs. $m_{\text{lightest}}$ exclusion curves directly to PDF/SVG and LaTeX tables.
