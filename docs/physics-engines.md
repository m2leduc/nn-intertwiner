# Physics Engines & Phenomenology Reference

`intertwiner` organizes its physics computations into four specialist engine families—all running in FP64 / `complex128` on a single GPU or CPU—plus phenomenological gates for non-SUSY $\text{Spin}(10)$ Grand Unified Theories.

---

## 1. Clifford Algebra, Spinors & $\text{Spin}(10)$ Yukawa Engine

### 1.1 Grade-Resolved Bivector Embeddings (`clifford_bridge_proposer.py`)
Consumes `DynamicalInvariantSpec.structure_constants` and `conserved_invariants` to propose UV-to-IR `BridgeMorphism` embeddings $\Phi: \mathfrak{g}_{\text{IR}} \hookrightarrow \Lambda^2 Cl(p, q)$.

- **Scalable Grade-Resolved Operators:** Precomputes the sparse bivector Lie-bracket tensor $S^\gamma_{\alpha\beta} \in \{-1, 0, +1\}$, diagonal grade-0 metric $G^{(0)}_{\alpha\beta} = \langle B_\alpha B_\beta \rangle_0$, and grade-4 exterior product $\langle B_\alpha \wedge B_\beta \rangle_4$ rather than a dense $2^n \times 2^n \times 2^n$ Cayley table. Even $\mathfrak{so}(10) \subset Cl(10, 0)$ ($m = 45$ bivectors) uses $<1\text{ MB}$ of VRAM.
- **Exact $\text{Spin}(p, q)$ Rotor Sparsification:** After batched Adam + L-BFGS finds a homomorphism, an $L_1$-sparsity pass optimizes a rotor $R = \exp(\frac{1}{2}\theta^\alpha B_\alpha)$ acting by $\operatorname{Ad}_R = \exp(\operatorname{ad}_\theta)$. Because $\operatorname{Ad}_R$ is an exact automorphism, the bracket residual stays at $\sim 10^{-15}$ while rotating onto sparse rational blades.
- **Real-Form Obstruction & Centralizer Diagnostics:** Trying to embed non-compact $\mathfrak{sl}(2, \mathbb{R})$ into compact $Cl(3, 0)$ stalls at a positive residual, acting as a fast GPU pre-filter before GAP. Inspecting `centralizer_dim` distinguishes chiral factors (e.g., $\mathfrak{so}(3)_L \subset \mathfrak{so}(4)$ with `centralizer_dim == 3`) from diagonal embeddings (`centralizer_dim == 0`).
- **Geometric-Square Casimirs:** Solves the SymPy intertwiner equation $\rho(L_a) U = U \operatorname{ad}(L_a)$ to form the Clifford moment bivector $M(x) = \sum_a \tilde{h}_a(x)\Phi(L_a)$ whose square $M^2 = \langle M^2 \rangle_0 + \langle M \wedge M \rangle_4$ emits exact `ExprAST` Casimirs and Pfaffians.

### 1.2 Brauer–Weyl Dirac/Weyl Spinors (`clifford_spinor_bridge.py`)
Extends the bivector engine with exact `complex128` Brauer–Weyl spinor representations of $Cl(p, q)$:
- **Diagonal Weyl Splitting:** Constructing $\Gamma_{2k}, \Gamma_{2k+1}$ from Kronecker products of Pauli matrices makes chirality $\Gamma_\chi = \sigma_3^{\otimes r}$ and Cartan bivectors $\Sigma_{2k,2k+1}$ strictly diagonal, giving exact even/odd Hamming-weight slices $S_\pm$ with zero eigensolver noise.
- **Basis-Free Schur Commutant Decomposition:** Solves $[X, \rho_\chi(L_a)] = 0$ on $S_\chi$, certifies irreducibility via Schur's lemma ($\dim \operatorname{End}_{\mathfrak{g}}(V_i) = 1$), and classifies every block as `complex_chiral`, `real`, or `pseudoreal` via Frobenius–Schur intertwiners.
- **Vectorized Spinor Anomaly Filter:** Evaluates $\operatorname{Tr}_{S_\chi}(T_a)$ and $\operatorname{Tr}_{S_\chi}(T_a\{T_b, T_c\})$ across all channels in one batched tensor contraction, rejecting anomalous or vector-like embeddings on GPU before spawning GAP.

### 1.3 Charge Conjugation, Yukawa Bilinears & Higgs Little Groups (`clifford_yukawa_higgs.py`)
- **Exact $Cl(10, 0)$ Charge Conjugation $C$:** $C = \Gamma_1 \Gamma_3 \Gamma_5 \Gamma_7 \Gamma_9$ satisfies $C^\dagger C = I_{32}$, $C^T = -C$, and $C \Gamma_j C^{-1} = -\Gamma_j^T$. On $S_+$ ($\mathbf{16}$), $(C\Gamma^{[k]})_{S_+, S_+}$ vanishes for even $k$, is symmetric for $k \in \{1, 5\}$ ($\mathbf{10}_S, \overline{\mathbf{126}}_S$), and antisymmetric for $k = 3$ ($\mathbf{120}_A$).
- **Complete Orthonormal $16 \times 16$ Basis:** The 10 1-forms, 120 3-forms, and 126 Hodge-independent 5-forms give an exact unitary basis $E_I = \frac{1}{4}(C\Gamma_I)_{S_+, S_+}$ of $\mathbb{C}^{16 \times 16}$ ($\operatorname{Tr}(E_I^\dagger E_J) = \delta_{IJ}$).
- **Exact Stabilizer Little-Group Solver:** Solves the real nullspace of $\rho_+(X)^T M_k + M_k \rho_+(X) = 0$ and $[X, A_l]_{\text{spin}} = 0$ over $\mathbb{R}^{45}$, recovering the full breaking ladder $\text{Spin}(10)\,(45) \to SU(5)\,(24) \to G_{\text{SM}}\,(12) \to SU(3)_C \times U(1)_{\text{em}}\,(9)$ (as well as Pati–Salam, Left–Right, and Flipped $SU(5)$).

### 1.4 Differentiable 3-Generation Observables & Optimizer (`spin10_yukawa_observables.py`, `spin10_yukawa_optimizer.py`)
- **Autograd-Safe `complex128` Extraction:** `DifferentiableSpin10MassExtractor` preserves batched gradients `(B, 3, 3, 16, 16)` through Type-I/II seesaw inversion, ascending SVD, phase-invariant moduli $\lvert V_{ij} \rvert$, Jarlskog invariants $J$, and $m_{\beta\beta} = \lvert (U_e^\dagger M_\nu^{\text{light}} U_e^*)_{00} \rvert$.
- **Unit-Sphere EW VEV Sum Rule & Phased $\mathbf{120}_A$ Basis:** Enforces $\sum_a (\lvert v_{u,a} \rvert^2 + \lvert v_{d,a} \rvert^2) = v_{\text{EW}}^2$ so the optimizer cannot bypass perturbativity walls, and phase-aligns the $\mathbf{120}_A$ neutral basis for Hermitian spontaneous CP violation (`M3_10_126_120_scpv`).
- **Normal Ordering (NO) vs. Inverted Ordering (IO) Permutations:** Ascending SVD returns $s_0 \le s_1 \le s_2$, which matches $(m_1, m_2, m_3)$ only in NO. In IO ($m_3 \ll m_1 < m_2$), neutrino SVD outputs are permuted by `[1, 2, 0]` to restore exact PDG column order $(\nu_1, \nu_2, \nu_3)$ while keeping autograd smooth.

#### NuFIT 6.0 (IC24 + SK-atm) Reference Targets

| Parameter | Normal Ordering (`"NO"`) | Inverted Ordering (`"IO"`) | Symmetrized $1\sigma$ (NO / IO) |
| --- | --- | --- | --- |
| $\sin^2\theta_{12}$ | $0.308$ | $0.308$ | $0.0115$ / $0.0115$ |
| $\sin^2\theta_{23}$ | $0.470$ | $0.550$ | $0.0150$ / $0.0135$ |
| $\sin^2\theta_{13}$ | $0.02215$ | $0.02231$ | $0.00057$ / $0.00056$ |
| $\delta_{\text{CP}}$ | $212^\circ$ ($-2.5831\text{ rad}$) | $274^\circ$ ($-1.5010\text{ rad}$) | — |
| $\Delta m^2_{21}$ ($\text{eV}^2$) | $7.49 \times 10^{-5}$ | $7.49 \times 10^{-5}$ | $0.19 \times 10^{-5}$ / $0.19 \times 10^{-5}$ |
| $\Delta m^2_{3\ell}$ ($\text{eV}^2$) | $+2.513 \times 10^{-3}$ | $-2.484 \times 10^{-3}$ | $0.020 \times 10^{-3}$ / $0.020 \times 10^{-3}$ |

- **3-Stage GPU Optimizer & 16-Configuration Sweep:** Runs decoupled per-candidate gradient-clipped `complex128` AdamW with elitist reseeding (resetting Adam moments only on replaced indices) $\to$ top-$K$ strong-Wolfe L-BFGS polish with rollback $\to$ log-scale/phase basin-hopping, sweeping up to 16 configurations (`M1_10_126` / `M3_10_126_120_scpv` $\times$ `NO` / `IO` $\times$ `Type-I` / `Type-I+II` $\times$ free $\delta_{\text{CP}}^\ell$ / constrained $J_{\text{CP}}$).

---

## 2. Renormalization Group, Two-Stage Unification & Phenomenology

### 2.1 Exact Gauge $\beta$-Functions & Leibniz Jets (`rg_beta_generator.py`)
Consumes a verified `ChainStageReport` from `gap_sla_chain.py` and writes 1-loop and 2-loop Machacek–Vaughn gauge $\beta$-functions in the loop-coupling basis $a_i \equiv g_i^2 / (16\pi^2)$, $t = \ln \mu$:

$$
\frac{da_i}{dt} = 2 b_i a_i^2 + 2 \sum_j B_{ij} a_i^2 a_j
$$

Because every $16\pi^2$ cancels, all coefficients are `ExactRational` values hashed via `blackboard_ast.py`. Analytical binomial Leibniz prolongation computes exact FP64 jet-space trajectories $(a, \dot{a}, \ddot{a}, \dots, a^{(k)})$, while also detecting 1-loop multi-$U(1)$ kinetic mixing ($b_{\alpha\beta}^{\text{mix}} \neq 0$) and solving $B a^* = -b$ over $\mathbb{Q}$ for perturbative Banks–Zaks fixed points.

### 2.2 Coupled 1-Loop / 2-Loop Gauge–Yukawa–Seesaw RG (`rg_gauge_yukawa.py`, `rg_gauge_yukawa_blackboard.py`)
- **Matrix Evolution & Sequential Seesaw Matching:** Evolves $(g_1, g_2, g_3)$, $(Y_u, Y_d, Y_e, Y_\nu)$, Higgs quartic $\lambda$, heavy Majorana $M_R$, and the dimension-5 Weinberg operator $\mathcal{W}_\nu$ from $M_{\text{GUT}}$ down to $M_Z$ (Row $= L$, Col $= R$ convention). At each heavy neutrino threshold $\mu = M_{Rk}$, exact Autonne–Takagi factorization $M_R = U_{\text{Tak}} \operatorname{diag}(M_1, \dots, M_k) U_{\text{Tak}}^T$ rotates $\tilde{Y}_\nu = Y_\nu U_{\text{Tak}}^*$ and integrates out column $k$ into $\mathcal{W}_\nu \leftarrow \mathcal{W}_\nu + y_k y_k^T / M_k$.
- **Exact Chain-Rule Jet Projection:** Projects `CoupledRGResult` onto basis-invariant observables ($a_i, a_\lambda, \operatorname{Tr} H_f / 16\pi^2$, Jarlskog invariant $I_J = \operatorname{Im}(\frac{1}{3}\operatorname{Tr}([H_u, H_d]^3))$, and $\sum m_\nu^2$) with exact analytical derivatives for `jet_sindy_poincare.py`.
- **UV–IR Target Shooting:** `verify_gut_boundary_at_mz` scores low-energy $\overline{\text{MS}}(M_Z)$ PDG + NuFIT 6.0 pulls (with `[1, 2, 0]` IO ordering), emits a hashed `RG_FLOW_LIFT` `BridgeMorphism`, and computes damped multiplicative target corrections (`refine_gut_targets_from_ir`) to refine the UV Yukawa optimizer.

### 2.3 Two-Stage Intermediate-Scale Unification & Proton Decay (`spin10_unification_proton.py`)
Non-SUSY $\text{Spin}(10)$ requires an intermediate breaking scale $M_I$. This module derives exact rational 1-loop $b_a$ and 2-loop $B_{ab}$ matrices for Pati–Salam (`PS_422`, `PS_422D`) and Left–Right (`LR_3221`, `LR_3221D`) chains, solves $(\log_{10} M_I, \log_{10} M_{\text{GUT}}, \alpha_{\text{GUT}}^{-1})$ to $<10^{-11}$ via a $3\times 3$ Newton solver with exact 1-loop $\overline{\text{MS}}$ Weinberg–Hall matching shifts $-\Delta C_2 / (12\pi)$, and integrates $d=6$ proton decay $\tau(p \to e^+ \pi^0)$ with RBC–UKQCD lattice matrix elements ($W_0 = -0.131 \pm 0.013\text{ GeV}^2$).

| Intermediate Chain | Typical $M_I$ | Typical $M_{\text{GUT}}$ | $\tau(p \to e^+ \pi^0)$ Status |
| --- | --- | --- | --- |
| **`PS_422`** (broken $D$-parity) | $\sim 10^{11.5}\text{ GeV}$ | $\sim 10^{16.0}\text{ GeV}$ | $\text{few} \times 10^{35}\text{ yr}$ (**PASSES Super-K**) |
| **`PS_422D`** (unbroken $D$-parity) | $\sim 10^{13.7}\text{ GeV}$ | $\sim 10^{15.2}\text{ GeV}$ | $10^{32}\text{–}10^{33}\text{ yr}$ (**EXCLUDED by Super-K** $>2.4\times 10^{34}\text{ yr}$) |
| **`LR_3221` / `LR_3221D`** | $\sim 10^{10}\text{ GeV}$ | $\sim 10^{15.9}\text{–}10^{16.4}\text{ GeV}$ | **PASSES Super-K** (`LR_3221D` in Hyper-K $7.8\times 10^{34}\text{–}1.3\times 10^{35}\text{ yr}$ reach) |

#### Fierz normalization for proton decay

With metric $(+,-,-,-)$, $\bar\sigma^\mu=(I,-\vec\sigma)$ and $\epsilon_{12}=+1$, the spinor tensor obeys

$$
\bar\sigma^\mu_{\dot a b}\,\bar\sigma_{\mu\,\dot c d}
= 2\,\epsilon_{\dot a\dot c}\,\epsilon_{bd}.
$$

The [exact SymPy test](../tests/rg_cosmo/test_proton_decay_factors.py) groups the dotted and undotted indices into rows and columns and checks all 16 components. Each gauge vertex contributes $g/\sqrt{2}$. Multiplying the two vertices by the Fierz factor gives $g^2/M_X^2$ after including the propagator. The [decay calculation](../src/intertwiner/spin10_unification_proton/proton_decay.py) already uses this coefficient. Adding another factor of two would quadruple the width.

A second test reconstructs the $p\to e^+\pi^0$ width with unequal $X$ and $X'$ masses using the reported running factors and lattice matrix element. It checks the normalization in the minimal symmetric flavor limit. It does not independently derive the running, lattice inputs or general flavor rotations.

The [Cadabra audit](cadabra-proton-audit.md) extends this check to anticommuting Weyl fields, color and weak permutations, complex flavor rotations, and destructive interference between the two heavy-vector contributions.

### 2.4 Flavored Thermal Leptogenesis & Neutrino Cosmology (`spin10_leptogenesis_cosmo.py`)
- **Flavored CP Asymmetries & Boltzmann ODEs:** Rotates $\tilde{Y}_\nu = U_e^\dagger Y_\nu U_{\text{Tak}}^*$, computes vertex, Breit–Wigner resonant self-energy, and flavor-violating CP asymmetries $\varepsilon_{i,\alpha}$ (plus $N_2$-dominated diagnostics), and integrates coupled flavored Boltzmann ODEs with exact rational SM spectator matrices $C_\ell + C_\phi$ across 1-flavor ($M_1 > 10^{12}\text{ GeV}$), 2-flavor ($10^9 < M_1 \le 10^{12}\text{ GeV}$), and 3-flavor ($M_1 \le 10^9\text{ GeV}$) regimes to predict $\eta_B$ ($\approx 6.1 \times 10^{-10}$) and its matter-vs-antimatter sign.
- **Cosmological & $0\nu\beta\beta$ Gates:** Enforces configurable $\sum m_\nu$ policies—DESI DR2 $\Lambda$CDM ($<0.064\text{ eV}$), DESI DR2 + ACT/SPT ($<0.072\text{ eV}$), Planck 2018 ($<0.120\text{ eV}$), and DESI DR2 $w_0 w_a$CDM ($<0.160\text{ eV}$)—alongside KamLAND-Zen 800 ($m_{\beta\beta} < 28\text{–}122\text{ meV}$), LEGEND-200 ($75\text{–}200\text{ meV}$), and LEGEND-1000 discovery reach ($10\text{–}20\text{ meV}$).

---

## 3. Equivariant Simplicial & QEC Tanner GNN (`equivariant_simplicial_gnn.py`)

Consumes verified `AlgebraicSpecRef` records, constructs oriented 2D cell/Tanner complexes satisfying $\partial_1 \partial_2 = 0$ over $\mathbb{Z}$ and CSS commutativity $H_X H_Z^T = 0 \pmod 2$ with permutation-invariant 1-WL canonical graph hashes, and publishes `DiscreteComplexSpec` records with `rg_trajectory` for `jet_sindy_poincare.py`.

- **Exact $SU(2)$ Gauge-Equivariant Simplicial Updates (`GaugeEquivariantSimplicialLayer`):** Stores link variables $U_e \in SU(2) \cong S^3$ as FP64 unit quaternions and applies lattice gauge-equivariant exponentiation updates $U'_e = \mathcal{E}_e U_e$ gated by gauge-invariant traced plaquettes. Preserves $U'_e \mapsto \Omega_u U'_e \Omega_v^{-1}$ to $\sim 10^{-15}$ and transfers cleanly under $2\times 2$ block-spin coarse-graining ($L \to L/2$).
- **Graph-Agnostic Tanner Neural BP (`EquivariantTannerNeuralBP`):** Operates strictly over sparse CSR parity-check edge lists with homogeneous weight sharing per iteration—guaranteeing exact permutation equivariance and zero-shot transfer from small training codes ($d = 4$) to unseen larger lattices ($d = 6, 8, 12$) or qLDPC families.

---

## 4. Jet-Space SINDy & AI Poincaré (`jet_sindy_poincare.py`)

Automates coordinate-free characterization of unnamed attractors and RG flows in five stages, emitting canonical `DynamicalInvariantSpec` records:

1. **Jet-Space Lifting:** Operates on exact prolonged trajectories $(x, \dot{x}, \ddot{x}, \dots)$ rather than raw coordinates, preserving the full Lie symmetry algebra.
2. **Noise-Conditioned Residual AI Poincaré (FP64):** Trains a compact residual MLP $f_\theta(\tilde{z}, \log_{10} L) = \tilde{z} + g_\theta(\tilde{z}, \log_{10} L)$ across a continuous log-uniform noise sweep $L$ ($<2\text{ MB}$ VRAM). Pulled-back probe-cloud eigenvalues $\tilde{\lambda}_i = \lambda_i(\operatorname{Cov}(\hat{Z})) / L^2 \in [0, 1]$ directly measure intrinsic dimension $d_{\text{int}}$, invariant count gap $n$, and `noise_scale_plateau`.
3. **Variance-Normalized Lie-Derivative Nullspace:** Normalizes candidate basis columns by trajectory amplitude $\operatorname{std}(\phi_p(X))$ before SVD on $\dot{\Phi}(x) = \nabla\Phi(x) \cdot \dot{x}$, followed by RREF sparsification and a **gradient-Jacobian independence filter** that automatically drops algebraic duplicates ($h_1^2, h_1 h_2$).
4. **Linearized Symmetry Algebra ($[L, F] = 0$) & Closure Projection:** Solves $[L, F] = 0$ as an exact FP64 linear homogeneous system (avoiding LieGAN mode collapse) and projects vectorized Lie brackets $[L_a, L_b]$ back onto the discovered basis to emit `ExactRational` `structure_constants` for `gap_lie_verifier.py`.
5. **Topological & Dynamical Fingerprints:** Extracts Lyapunov spectra, Koopman eigenvalues, and persistent homology Betti numbers (using `pysindy` and `ripser` when installed, with zero-dependency fallbacks).
