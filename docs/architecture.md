# Architecture & Design Principles

`intertwiner` separates **structural representation** from **symbolic discovery**: small, symmetry-constrained neural networks (typically 25K–10M parameters per module) propose low-dimensional patterns on a single 16 GB consumer GPU, while symbolic distillation and exact verifiers certify every out-of-distribution (OOD) claim.

## 1. Why a Modular Neuro-Symbolic Stack (Not a Mini-LLM)

A general next-token predictor over physics notation blurs incompatible mathematical structures and fails OOD as soon as evaluation leaves its training manifold. Instead, four foundational design principles govern the stack:

1. **Synthetic Oracles & Exact Verifiers:** Clean datasets for coset branching rules, QEC stabilizer codes, and exotic dynamical attractors cannot be scraped. Procedural generators (GAP/SLA, SymPy, high-order symplectic/RK integrators, lattice Monte Carlo) supply infinite exact data and double as ground-truth verifiers for OOD conjectures.
2. **Domain-Native Representations (No Text Tokens):** Byte-pair encoding destroys gauge invariance and graph topology. Each specialist operates directly on its native mathematical object:
   - *Spacetime, spinors, and Lie/coset spaces:* Multivectors and spinors in Clifford/Geometric Algebra $Cl(p, q, r)$ or explicit irreducible representations.
   - *QEC codes & discrete gauge lattices:* Bipartite Tanner graphs (data qubits and stabilizer checks) and oriented cell/simplicial complexes satisfying $\partial_{k-1}\partial_k = 0$.
   - *Dynamical attractors & RG flows:* State trajectories lifted into **jet space** $(x, \dot{x}, \ddot{x}, \dots)$ rather than raw coordinate projections.
3. **Precision Discipline on a Single GPU:** Small geometric and dynamical models are precision-bound, not VRAM-bound. Use BF16/FP16 only where appropriate for message-passing throughput, and enforce **FP64 / `complex128`** for Jacobians, Lie brackets, Lyapunov spectra, SVD flavor extraction, and conservation-law residuals so quantization noise never masks exact algebraic cancellations.
4. **Symbolic Distillation & Formal Gating:** Neural weights cannot explain an unnamed invariant. Pair neural bottlenecks with sparse regression (SINDy) or exact rational snapping to emit canonical, testable formulas verified by SymPy, GAP, and Lean 4.

## 2. Matching Architectures to Physics Domains

| Target Domain | Architecture in `intertwiner` | Core Inductive Bias | Typical Scale & Precision |
| --- | --- | --- | --- |
| **Standard Model, Spinors, Cosets, Spacetime** | Clifford / Geometric Algebra Layers (`clifford_bridge_proposer.py`, `clifford_spinor_bridge.py`, `clifford_yukawa_higgs.py`) | Exact $\text{Spin}(p,q)$ equivariance; grade-resolved bivector brackets and Brauer–Weyl spinor slices | 25K–5M params; FP64 / `complex128` |
| **QEC Codes, Syndrome Cosets, Discrete Gauge Lattices** | Equivariant Simplicial & Tanner GNNs (`equivariant_simplicial_gnn.py`) | Exact $SU(2)$ gauge covariance (quaternion L-Exp) and graph-agnostic homogeneous Tanner weight sharing | 100K–10M params; FP64 |
| **Unnamed Attractors, Hidden Symmetries, RG Flows** | Jet-Space SINDy + AI Poincaré (`jet_sindy_poincare.py`, `sindy_training_generator.py`) | Intrinsic manifold dimension pressure, linearized $[L, F] = 0$ nullspace, variance-normalized Lie-derivative SVD | 10K–1M params; tiny VRAM, FP64 |
| **Symbolic Algebra & Conjecture Search** | Typed `ExprAST` + Outer Search (`blackboard_ast.py`, `blackboard_controller.py`) | Canonical monic graded-lex ASTs paired with UCB1, MAP-Elites, and counterexample-guided repair | CPU/GPU hybrid; exact rational arithmetic |

## 3. Parameter Scaling & Grokking Behavior

Unlike LLM scaling laws, **where** parameters are added in small equivariant and dynamical models matters far more than total parameter count:

| Architecture | Doubling Hidden Width | Doubling Depth / Steps | Doubling Bottleneck / Latent Size |
| --- | --- | --- | --- |
| **Clifford / GATr** | Tracks more multivector channels; equivariance remains exact. Low risk if regularized. | Raises maximum polynomial degree of geometric contractions; watch gradient noise in low precision. | N/A (grade structure is fixed by $Cl(p, q, r)$). |
| **Equivariant Tanner / Simplicial GNN** | Resolves harder degenerate error clusters, but risks overfitting boundary artifacts of small lattices. | Expands receptive field across larger logical operators (primary lever for higher code distances). | Over-allocating message channels leaks non-universal lattice details. |
| **Jet-Space / SINDy / AI Poincaré** | Improves nonlinear coordinate warping into linear or sparse frames. | Adds flexibility for stiff/chaotic basins, but risks memorizing trajectory segments. | **Breaks invariant discovery** by removing dimension pressure that isolates independent conserved quantities. |

Practical rules on a single GPU:
- **Controlled overparameterization + strong regularization (Grokking):** On algebraic tasks, slightly wider encoders paired with weight decay transition from memorization to clean low-rank circuits that generalize OOD.
- **Never widen the invariant bottleneck with the encoder:** Keep encoders flexible enough to warp coordinates, while keeping the central bottleneck tightly constrained by intrinsic manifold dimension or sparsity.

## 4. Three Data Regimes

Every gradient-based module needs samples, but **none require human-curated datasets**:

1. **Procedural Synthetic Oracles:** Mathematical rules are encoded once and generate exact tuples on demand (GAP/SLA coset branchings, checkerboard $SU(2)$ Wilson ensembles, CSS/qLDPC syndromes, exact Leibniz jet-space RG trajectories).
2. **Equation-Driven / Self-Supervised Sampling:** Configuration space is sampled directly to minimize exact physical residuals—anomaly cancellation ($\operatorname{Tr}[T^a \{T^b, T^c\}] = 0$), infinitesimal symmetry commutators ($[L, F] = 0$), or Lie-derivative constancy ($\mathcal{L}_F(h) = 0$).
3. **Zero-Data Active Search:** When searching for unknown cross-domain bridges, an outer search loop proposes candidate algebraic/dynamical combinations, filters them with fast GPU surrogates and hard consistency gates, and trains specialists on confirmed hits and refuted counterexamples.

## 5. Out-of-Distribution (OOD) Generalization Strategy

Standard neural networks fail OOD by exploiting coordinate-dependent shortcuts. `intertwiner` turns OOD generalization into four concrete engineering mechanisms:

1. **Hard Equivariance Over Data Augmentation:** Constrain operators so $F(g \cdot x) = g \cdot F(x)$ holds to machine precision (e.g., $\text{Spin}(p,q)$ rotor equivariance, $SU(2)$ quaternion L-Exp updates, homogeneous Tanner message passing).
2. **Train Across Structural Families:** Train over parameterized families—such as lattice sizes $L \in \{4, 6, 8\}$, toric/surface/qLDPC code families, or multiple dynamical ambient dimensions $D \in \{2, 3, 4, 6, 7\}$—and evaluate zero-shot on larger unseen sizes or higher ranks.
3. **Quotient Out Gauge Redundancies Upfront:** Project inputs onto coordinate-free observables (Casimirs, Wilson loops, phase-invariant CKM/PMNS moduli, Jarlskog invariants, flavor traces $\operatorname{Tr}(H_f)$) so gauge transformations collapse to a single point.
4. **Neural Net as Proposal Engine, Never Oracle:** Every OOD prediction passes through a closed verification loop (SymPy, GAP/SLA, FP64 free-integration stability, or Lean 4 kernel reduction).

## 6. Composing Small Models to Discover Cross-Domain Bridges

**Golden rule:** *Never wire raw hidden tensors from Model A directly into Model B.* Uncalibrated latent spaces drift OOD and break interpretability. Instead, `intertwiner` combines four structured composition patterns:

```mermaid
flowchart TB
    subgraph Specialists["Domain-Native Specialists"]
        CL["Clifford / Spin(10)\n(AlgebraicSpec, Yukawa)"]
        GNN["Equivariant Simplicial / QEC GNN\n(DiscreteComplexSpec)"]
        SINDY["Jet-Space SINDy & AI Poincaré\n(DynamicalInvariantSpec)"]
    end

    subgraph Composition["Composition Layer"]
        BB["Pattern A: Shared Symbolic Blackboard\n(Canonical, Hash-Addressed Artifacts)"]
        FUN["Pattern B: Functorial BridgeMorphism\n(Commuting-Diagram Loss)"]
        CON["Pattern C: Constraint Composition\n(Multi-Gate Violation Energies)"]
        OUT["Pattern D: Outer Search Controller\n(UCB1 + MAP-Elites + Repair)"]
    end

    VER["Exact Verifiers\n(SymPy · GAP/SLA · Lean 4)"]

    CL <--> BB
    GNN <--> BB
    SINDY <--> BB
    BB <--> FUN
    FUN --> CON
    CON --> VER
    VER -->|PASS / FAIL + Witness| BB
    BB <--> OUT
```

### Pattern A: Shared Symbolic Blackboard
Each specialist translates internal tensors into canonical, coordinate-free artifacts at its boundary and publishes immutable records to PostgreSQL. Downstream modules read only verified (`SYMBOLIC_PASS` / `FORMALLY_PROVEN`, or `NUMERICAL_PASS` in exploratory mode) records.

### Pattern B: Functorial Bridge Training
To discover an explicit duality or effective-field map $B: \mathcal{M}_A \to \mathcal{M}_B$, optimize a small bridge network under a **commuting-diagram loss**:

$$
\mathcal{L}_{\text{bridge}} = \big\Vert B(T_A(x)) - T_B(B(x)) \big\Vert^2 + \lambda_{\text{cycle}} \big\Vert B^{-1}(B(x)) - x \big\Vert^2
$$

This trains $B$ to behave as an equivariant functor (intertwiner). Once $\mathcal{L}_{\text{bridge}} \to 0$, $B$ is distilled symbolically into a `BridgeMorphism` gated by explicit `CommutingCheck` records.

### Pattern C: Constraint Composition
When a physical candidate $\theta$ (e.g., $\text{Spin}(10)$ Yukawa textures and intermediate breaking scales) must satisfy multiple theories simultaneously—flavor $\chi^2$, perturbativity, two-stage gauge unification, Super-K proton decay, flavored leptogenesis, and DESI/KamLAND-Zen cosmology—each constraint contributes an explicit violation gate and penalty so hard algebraic/experimental bounds are never silently traded off against soft fits.

### Pattern D: Outer Search Loop With Fast Surrogates
An outer controller (`YukawaOuterSearchController` / `OuterSearchController`) proposes candidate structural combinations, uses GPU specialists as millisecond filters, routes survivors to exact symbolic/formal verification, and feeds refutations back into both deterministic repair and neural replay buffers.
