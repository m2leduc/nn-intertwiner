# Outer Search Loop & Amortized Training Generators

`intertwiner` closes the neuro-symbolic loop at two timescales:
1. **Online Discovery (`blackboard_controller.py`, `spin10_yukawa_blackboard.py`):** A 4-arm outer search controller schedules proposals, runs UV–IR target shooting, and compiles deterministic repairs from verifier refutations.
2. **Offline / Background Amortized Training (`training_generators_base.py`, `clifford_yukawa_generator.py`, `gnn_training_generator.py`, `sindy_training_generator.py`):** Dedicated synthetic curricula + CEGAR counterexample replay train all three neural model families and publish SHA-256 checkpoints without blocking verification or search.

---

## 1. Outer Search Controller (`blackboard_controller.py`, `spin10_yukawa_blackboard.py`)

The controller pairs a **UCB1 multi-armed bandit scheduler**, a **MAP-Elites structural novelty archive**, and a **counterexample-to-repair compiler**. It runs natively against PostgreSQL (`PostgresBlackboardStore`) or standalone in-memory for zero-DB smoke tests.

### Control Mechanics
- **Counterexample-First Repair Queue:** Before exploring a new random branch, the controller atomically claims unconsumed `counterexample_feedback` rows (`FOR UPDATE SKIP LOCKED`) and compiles targeted repairs.
- **Reward Shaping:** Arms earn base reward for `SYMBOLIC_PASS` / `NUMERICAL_PASS`, a novelty bonus for occupying an unseen structural niche `(uv_group, unbroken_dim, u1_dim, is_net_chiral, ordering)`, and the highest multiplier when `v_cross_module_invariant_matches` detects a cross-model `ExprAST` hash collision.
- **Per-Configuration UV–IR Shooting Memory (`targets_by_config`):** Each of the 16 grid points `(mode, ordering, include_type_ii, weight_pmns_J)` maintains its own iteratively refined `GUTTargetBenchmarks`, preventing NO/IO or Type-I/Type-I+II running corrections from overwriting each other.
- **Dual-Bridge Provenance & 3-Blob Linking:** Each `"yukawa_fit"` round publishes the UV Yukawa `BridgeMorphism` (`h_uv`) and a child `RG_FLOW_LIFT` `BridgeMorphism` (`h_rg`, anchored to `h_uv`), persisting `GUTYukawaBoundaryExport` (`gut_boundary`), `CoupledRGResult` (`rg_states`), and `JetSpaceSample` (`sindy_jets`) in `LocalArtifactStore` and registering them in `artifact_blob_links`.

### Counterexample-to-Repair Mapping

| Violation Code | Deterministic Repair Action |
| --- | --- |
| `NON_PERTURBATIVE_YUKAWA` | Escalate `reg_weight` perturbativity regularization. |
| `LEPTOGENESIS_SCALE_TOO_LOW` / `LEPTOGENESIS_INSUFFICIENT_ETA_B` | Adjust seesaw scale / toggle Type-I $\to$ Type-I+II or `M1` $\leftrightarrow$ `M3`. |
| `LEPTOGENESIS_WRONG_BARYON_SIGN` | Flip CP phase branch / escalate `weight_pmns_J` or texture mode. |
| `HIGH_CHI2_FIT` / `RG_MZ_CHI2_TOO_HIGH` | Increase L-BFGS / basin-hopping budgets or UV–IR `shooting_rounds`. |
| `RG_HIGGS_INSTABILITY` / `RG_LANDAU_POLE_HIT` | Adjust `lam_gut` boundary or tighten UV couplings. |
| `PROTON_DECAY_SUPER_K_EXCLUDED` / `GAUGE_UNIFICATION_FAILED` / `UNPHYSICAL_INTERMEDIATE_SCALE` | Rotate breaking chain (`PS_422D -> PS_422`, `LR_3221D -> LR_3221`, `PS_422 <-> LR_3221`). |
| `COSMO_DESI_SUM_MNU_EXCEEDED` | Pivot IO candidates to NO under `desi_dr2_lcdm` policy. |
| `INVARIANT_DRIFT_EXCEEDED` | Tighten `flow_dt` and `sindy_threshold`. |
| `REFUTED_ENDPOINT_DEPENDENCY` | Blacklist refuted parent hashes from future proposals. |

---

## 2. Shared Training Infrastructure (`training_generators_base.py`)

To keep PostgreSQL strictly symbolic, neural training is decoupled behind a shared contract:

- **`BaseTrainingGenerator` ABC:** Unified protocol exposing `sample_synthetic(batch_size, curriculum_level)`, `ingest_verified_blobs(...)`, `format_counterexample(...)`, `ingest_feedback(...)`, and `mix_batch(replay_ratio=0.25)`.
- **`CounterexampleReplayBuffer`:** Deduplicated, priority-weighted replay buffer that claims `counterexample_feedback` rows atomically from PostgreSQL (`FOR UPDATE SKIP LOCKED`, marking `consumed_by_training = TRUE`) or ingests offline `CounterexampleRow` objects.
- **`ContentAddressedCheckpointStore`:** Saves PyTorch checkpoints under `<ckpt_dir>/checkpoints/<prefix>/<sha256>.pt` with SHA-256 computed over canonical sorted little-endian tensor bytes + metadata (independent of PyTorch ZIP timestamps), atomic `fsync` + `os.replace` writes, and integrity verification on reload. Blackboard records reference checkpoints strictly via `model_version = "<model_name>@<short_sha>"`.
- **`CurriculumState`:** Tracks training stage, EMA loss, and pass rate to advance curriculum difficulty automatically.

---

## 3. Three-Family Training Generators

| Model Family (`producer_module`) | Trainable Modules | Synthetic Curriculum | Counterexample Replay (`counterexample_feedback`) | Zero-Shot OOD Transfer Axis |
| --- | --- | --- | --- | --- |
| **1. Clifford / $\text{Spin}(10)$** (`clifford_yukawa_generator.py`) | `SpinEquivariantBivectorLayer`, `RealFormFeasibilityNet`, `ConditionalYukawaFlowPrior` | Rotor-conjugated $Cl(p,q)$ subalgebra frames + real-form obstructions; batched forward $(Y_{10}, Y_{126}, Y_{120}) \to \text{observables}$ | `NON_COMPACT_REAL_FORM`, `NON_PERTURBATIVE_YUKAWA`, `LEPTOGENESIS_WRONG_BARYON_SIGN`, `COSMO_DESI_SUM_MNU_EXCEEDED` | Unseen cosets, NO vs. IO targets, shifted $M_I / M_{\text{GUT}}$ |
| **2. Simplicial / Tanner GNN** (`gnn_training_generator.py`) | `GaugeEquivariantSimplicialLayer`, `EquivariantTannerNeuralBP` | Checkerboard $SU(2)$ Wilson ensembles $(L, \beta)$ vs. 2-loop RG; multi-code toric/surface/qLDPC streams $(d, p)$ | `BOUNDARY_SQUARED_NONZERO`, high-drift RG steps, BP-stalled syndromes | Larger lattices ($L=4 \to 12$), unseen code distances & qLDPC families |
| **3. Jet-Space SINDy / AI Poincaré** (`sindy_training_generator.py`) | `AmortizedAIPoincareEstimator`, `SINDyPrunerNet` | 7 exact dynamical families ($D \in \{2,3,4,6,7\}$, $d_{\text{int}} \in \{1,2,3\}$) + Parquet blob replay | `INVARIANT_DRIFT_EXCEEDED`, `JACOBI_IDENTITY_FAILED`, `LEAN4_PROOF_REJECTED` (approx. 1-loop on 2-loop) | Unseen coupling regimes, RHN threshold kinks, higher loop order |

### 3.1 Clifford Real-Form & Amortized Yukawa Prior (`clifford_yukawa_generator.py`)
- **Track A (`CliffordRealFormGenerator`):** Generates valid $\text{Spin}(p, q)$-rotor-conjugated subalgebra frames alongside hard-negative real-form obstructions ($\mathfrak{sl}(2,\mathbb{R})$ in $Cl(3,0)$/$Cl(4,0)$, $\mathfrak{su}(2)$ in $Cl(2,1)$, $\mathfrak{so}(3,1)$ in $Cl(4,0)$, $\mathfrak{so}(4)$ in $Cl(3,1)$) to train `RealFormFeasibilityNet` and `SpinEquivariantBivectorLayer` (preserving exact $\text{Spin}(p,q)$ equivariance).
- **Track B (`Spin10YukawaForwardGenerator` + `ConditionalYukawaFlowPrior`):** Uses `TextureParameterCodec` to map any `BatchedSpin10YukawaTexture` mode losslessly to $\theta \in \mathbb{R}^{D_\theta}$. Forward sampling generates thousands of exact `(condition_20d, theta)` pairs across NO and IO at microsecond cost, blended with verified `GUT_YUKAWA_BOUNDARY` blobs inverted via `invert_m1_boundary_to_theta` (exact Takagi + Georgi–Jarlskog inversion). Trains an invertible FP64 conditional RealNVP flow with MLE on positives + bounded contrastive margin loss on counterexamples to warm-start `BatchedSpin10YukawaTexture`.

### 3.2 Equivariant $SU(2)$ Lattice RG & QEC Tanner BP (`gnn_training_generator.py`)
- **`SU2LatticeRGGenerator`:** Streams checkerboard Metropolis ensembles across $(L, \beta)$, integrates the exact 2-loop Machacek–Vaughn $SU(2)$ $\beta$-function across $\Delta t = -\ln 2$, and trains `GaugeEquivariantSimplicialLayer` (prior to `coarse_grain_su2_2x2`) to match renormalized couplings and coarse $2\times 1$ / $1\times 1$ Wilson loops while preserving local $SU(2)$ equivariance to $<10^{-13}$.
- **`QECTannerTrainingGenerator`:** Trains `EquivariantTannerNeuralBP` across 2D toric codes (`[[2L^2, 2, L]]`), rotated surface codes (`[[d^2, 1, d]]`), and Tillich–Zémor hypergraph-product qLDPC codes (`[[34, 4, 3]]`, `[[58, 16, 3]]`) with exact $\mathbb{F}_2$ logical-$Z$ quotient bases $L_Z \in \ker_{\mathbb{F}_2}(H_X) / \operatorname{rowspan}_{\mathbb{F}_2}(H_Z)$. Uses tempered rare-error importance sampling, active mining of BP-stalled syndromes, and a combined BCE + smooth syndrome-satisfaction + logical-coset parity loss.

### 3.3 Amortized AI Poincaré & CEGAR SINDy Pruner (`sindy_training_generator.py`)
- **`SINDyTrajectoryGenerator`:** Synthesizes exact trajectories across 7 families (1/2-loop SM gauge RG, 7D coupled SM gauge–Yukawa–quartic RG, 2D Duffing, 3D Euler rigid body, 4D incommensurate oscillator, 4D ergodic Hénon–Heiles, 6D isotropic anharmonic oscillator) plus `JET_TRAJECTORY_ENSEMBLE` Parquet/NPZ replay.
- **CEGAR Hard-Negative Mining:** Pairs 2-loop RG flows with approximate 1-loop Laurent invariants ($a_3^{-1} - \frac{42}{19} a_2^{-1}$, $a_3^{-1} + \frac{70}{41} a_1^{-1}$) whose slow $\mathcal{O}(a)$ drift passes loose numerical tolerances yet fails Lean 4 `PExpr` reflection.
- **Amortized Inference:** `AmortizedAIPoincareEstimator` replaces per-trajectory 800-step training with single-pass conditional denoising score + multi-scale local-PCA dimension estimation, while `SINDyPrunerNet` scores candidate invariants over 16 coherence/autocorrelation/Lie-orthogonality features before incurring Lean 4 subprocess latency.
