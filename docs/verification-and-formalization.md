# Verification & Formalization Stack

Every conjecture published to the blackboard starts in `CONJECTURED` and must pass progressively stronger verification gates: numerical/structural checks (`NUMERICAL_PASS`), exact computer-algebra verification in SymPy and GAP/SLA (`SYMBOLIC_PASS`), and kernel-checked formal proof in Lean 4 (`FORMALLY_PROVEN`).

**Key source files:**
- `src/intertwiner/gap_lie_verifier.py` — GAP subprocess verifier for Lie structure constants, Jacobi identities, Killing inertia, and Levi/Cartan classification.
- `src/intertwiner/gap_sla_branching.py` — GAP `SLA` branching rules and exact 5-channel 4D anomaly engine.
- `src/intertwiner/gap_sla_chain.py` — Multi-step GUT symmetry-breaking chain composition ($G_0 \supset G_1 \supset \dots \supset G_m$).
- `src/intertwiner/lean4_verifier_plugin/` — Zero-Mathlib Lean 4 compiler, strict compiler hardening, Gate 1–4 Lake verifier (`security.py`, `auditor.py`, `lake_verify.py`), and `#print axioms` auditor.
- `src/intertwiner/lean4_sindy_conservation/` — Universal polymorphic (`CommRingLaw α`) Lean 4 conservation ($\mathcal{L}_F(h) = 0$), symmetry commutator ($[L_a, F] = 0$), and Lie-closure proof compiler.
- `src/intertwiner/blackboard_worker.py` & `src/intertwiner/unified_blackboard_worker.py` — `BlackboardGateway`, `UnifiedGateDispatcher`, and `UnifiedAsyncBlackboardWorker`.

---

## 1. GAP Lie-Algebra Verifier (`gap_lie_verifier.py`)

Consumes `DynamicalInvariantSpec.structure_constants` ($f^c_{ab}$), checks antisymmetry, Jacobi identities, Killing-form signature, and Levi–Malcev / Cartan classification against an `AlgebraicSpec`, and returns a `VerificationCertificate` with exact counterexample witnesses on failure.

### Key Design Constraints
1. **Construct Always Over `Rationals`:** GAP's `SemiSimpleType` invokes `DenominatorRat` on structure constants and constructs the Cartan splitting field automatically—including for non-split compact real forms ($\mathfrak{so}(3)$, $\mathfrak{su}(3)$) whose adjoint eigenvalues are purely imaginary.
2. **Exact Rational Sylvester Inertia for Real Forms:** `SemiSimpleType` classifies the *complexified* Levi factor $\mathfrak{g}_\mathbb{C}$ (so $\mathfrak{su}(2)$ and $\mathfrak{sl}(2, \mathbb{R})$ both return `"A1"`, while $\mathfrak{so}(4)$ and $\mathfrak{so}(3, 1)$ both return `"A1 A1"`). Exact $\mathbb{Q}$-congruence diagonalization on GAP's rational `KillingMatrix` computes Sylvester inertia $(n_+, n_-, n_0)$ with zero floating-point drift—separating compact $(0, 6, 0)$, Lorentzian $(3, 3, 0)$, and reductive Standard Model $(0, 11, 1)$ algebras while rejecting non-reductive solvable impostors (Heisenberg, Borel).
3. **File-Backed GAP I/O:** Invokes GAP with `-q -b --quitonbreak` and writes JSON to a temp file via `OutputTextFile` with `SetPrintFormattingStatus(stream, false)` to prevent package banners, interactive `brk>` hangs, and column-80 line wraps from corrupting output.
4. **Targeted Counterexample Witnesses:** On `JACOBI_IDENTITY_FAILED`, `counterexample_witness["jacobiator_nonzero_components"]` identifies the exact failing generator triple $(T_i, T_j, T_k)$ and residual vector for targeted penalty feedback.

---

## 2. GAP `SLA` Branching & 5-Channel Anomaly Engine (`gap_sla_branching.py`)

Uses GAP's `SLA` package (`ProjectionMatrix`, `Branching`, `DynkinIndex`, `CartanType`, `LieAlgebraAndSubalgebras`) to verify `AlgebraicSpec.branching_rules` and exact 4D anomaly cancellation for coset embeddings $G \supset H$ (including reductive embeddings with $U(1)$ factors such as $E_6 \to SO(10) \times U(1)_\psi$ and $SU(5) \to SU(3)_C \times SU(2)_L \times U(1)_Y$).

### Key Design Constraints
- **Bourbaki Root-Order Normalization:** GAP's `SimpleLieAlgebra` does not always enumerate simple roots in Bourbaki order (e.g., $F_4$). The wrapper queries `CartanType(CartanMatrix(RootSystem(...))).enumeration` on both $L$ and $K$, permutes input highest weights into GAP order, and reindexes `ProjectionMatrix` and `Branching` outputs back to canonical Bourbaki order.
- **Automatic $U(1)$ Centralizer Extraction:** Extracts toral elements `cc` via `Intersection(CartanSubalgebra(L), LieCentralizer(L, K))` for SLA's 4-argument `Branching(L, K, cc, hw)` and appends the corresponding $U(1)$ projection rows.
- **Regular & Non-Regular Embeddings:**
  - `mode="regular_levi"` with `omit_bourbaki_roots` handles $U(1)$-spawning embeddings ($A_4$ omitting `[3]` $\to$ SM; $D_5$ omitting `[5]` $\to SU(5) \times U(1)_X$; $E_6$ omitting `[6]` $\to SO(10) \times U(1)_\psi$).
  - `mode="sla_database"` pulls equal-rank maximal or special S-subalgebras ($E_8 \supset E_6 \times SU(3)$, $SO(10) \supset SU(4) \times SU(2)_L \times SU(2)_R$, $E_6 \supset F_4$) directly from SLA's Cartan-aligned database.
- **Exact Rational 5-Channel Anomaly Engine:** Evaluates all local and global 4D anomaly channels in exact `Fraction` arithmetic:
  1. Non-abelian cubic $[G_a]^3$ (via $O(N)$ Okubo / Banks–Georgi closed form for $A_n, n \ge 2$).
  2. Mixed $[G_a]^2 U(1)_\alpha$ (via normalized Bourbaki Dynkin index $T(\lambda)$).
  3. Pure and mixed $U(1)^3$.
  4. Mixed gravitational $[\text{Grav}]^2 U(1)_\alpha$.
  5. Witten $\mathbb{Z}_2$ global parity for every $A_1 \cong SU(2)$ and $C_n \cong Sp(2n)$ factor.

---

## 3. Multi-Step GUT Breaking Chains (`gap_sla_chain.py`)

Verifies arbitrary multi-step symmetry-breaking chains and branching trees $G_0 \supset G_1 \supset \dots \supset G_m$ (such as $E_6 \to SO(10) \times U(1)_\psi \to SU(5) \times U(1)_\psi \times U(1)_\chi \to G_{\text{SM}} \times U(1)^2$, or parallel trees like $E_8 \to E_6 \times SU(3)_F$).

### Algebraic Invariants Enforced at Every Stage $s$
1. **Composed Weight & Coroot Maps:** Each step lifts its local Bourbaki-canonical `ProjectionMatrix` into a block-diagonal operator $\widehat{P}_s$ (leaving spectator simple factors and earlier $U(1)$ charges untouched) and composes $P_{\text{total}, s} = \widehat{P}_s P_{\text{total}, s-1}$.
2. **Exact UV Killing-Form Orthogonality & GUT Normalizations:** Using GAP's normalized simple-root bilinear form $\tilde{B}$ of $G_0$ (long roots squared length $2$), the exact UV coroot metric is $(G_{\text{coroot}})_{ij} = \frac{4}{\tilde{B}_{ii}\tilde{B}_{jj}}\tilde{B}_{ij} = G_{\text{weight}}^{-1}$. The verifier computes the exact rational Gram matrix:

$$
M_{U(1)} = P_{\text{total}}^{(U1)}\, G_{\text{coroot}}\, \big(P_{\text{total}}^{(U1)}\big)^T
$$

   asserting zero off-diagonal entries (zero tree-level kinetic mixing), zero cross-terms against surviving simple coroots ($P_{\text{total}}^{(K)} G_{\text{coroot}} (P_{\text{total}}^{(U1)})^T = 0$), and exact GUT normalization constants $k_\alpha = 2 (M_{U(1)})_{\alpha\alpha}$ (recovering $k_\psi = 24$, $k_\chi = 40$, and $k_Y = \frac{5}{3}$ on the canonical $E_6 \to \text{SM}$ chain).
3. **Equal-Rank Orientation Safety & Rational Gram–Schmidt:** Checks SLA's `ProjectionMatrix(L, K)` directly against `Coefficients(h_basis_L, cg_K[3])` to prevent transpose ambiguity on square equal-rank embeddings, and applies exact rational Gram–Schmidt over $G_{\text{coroot}}$ when a step spawns $\Delta t_s \ge 2$ abelian factors.

---

## 4. Lean 4 Formalization Plugins (`lean4_verifier_plugin/` & `lean4_sindy_conservation/`)

Artifacts promoted to `SYMBOLIC_PASS` can be upgraded to the terminal `FORMALLY_PROVEN` state by compiling standalone `.lean` proof files and checking them inside the Lean 4 kernel (`LEAN_TOOLCHAIN = "leanprover/lean4:v4.35.0"`).

### Minimal Trusted Computing Base (TCB) & Compiler Hardening
1. **Zero-Mathlib Constructive Core Prelude:** Every emitted `.lean` file embeds a pure Lean 4 `Init`-only prelude (`prelude_poly.py`, `prelude_csr.py`, `prelude_lie.py`, `prelude_rep.py`, `prelude_rep_rat.py`, `prelude_rep_sound.py`) containing:
   - A formally proved reflective multivariate polynomial normalizer (`PExpr.norm_sound` / `peq_of_norm` over `Int`, and polymorphic `PExpr.norm_sound_ring` / `peq_of_norm_ring` over any `CommRingLaw α`, simultaneously covering $\mathbb{Z}, \mathbb{Q}, \mathbb{R}, \mathbb{C}$).
   - An exact sparse CSR product verifier (`csrProductIsZeroChecked_sound`) for $\partial_1 \partial_2 = 0$ over $\mathbb{Z}$ and $\mathbb{F}_2$.
   - Exact Lie antisymmetry and Jacobi reflection soundness theorems (`checkLieAntisym_sound`, `checkLieJacobi_sound`).
   - A classical Lie-algebra representation & 5-channel 4D anomaly engine (`prelude_rep.py`, `prelude_rep_rat.py`, `prelude_rep_sound.py`) implementing closed-form Bourbaki Weyl dimension, doubled Dynkin index, and Okubo cubic anomaly formulas for $A_n, B_n, C_n, D_n$ using checked exact divisibility (`exactDiv` + `exactDiv_sound`, failing closed via `Option Int` on any non-integral quotient or non-positive denominator), exact-rational equivalence soundness (`RatPair.Equiv`, `ratNorm_sound`, `ratEq_sound`, proving `gcd`-reduced anomaly sums equivalent to division-free raw rational sums), and 5-channel reflection soundness theorems (`validSpectrum_sound`, `checkCubicNonAbelian_sound`, `checkMixedGaugeU1_sound`, `checkCubicU1_sound`, `checkMixedGravU1_sound`, `checkWittenZ2_sound`).
   - **Representation Prelude TCB & Provenance Boundary:** The closed-form Bourbaki Weyl/Dynkin/Okubo definitions in `prelude_rep.py` are part of the prelude's specification TCB—their integer evaluations, exact divisibility, rational reductions, and 5-channel anomaly cancellations are kernel-checked inside Lean 4, which is distinct from deriving finite-dimensional representation theory from abstract Lie-algebra modules. Accordingly, `plugin.py` enforces `require_gap_provenance` on legacy pre-computed scalar `ALGEBRAIC_SPEC` artifacts (which supply externally computed anomaly numbers), whereas explicit Dynkin-label spectra are certified directly from Bourbaki Dynkin labels in Lean while UV$\to$IR branching provenance itself remains anchored by GAP/SLA `SYMMETRY_CHAIN` parents when present.
   - Positive and negative `#guard` test suites verifying that every reflection checker accepts valid structures and rejects malformed/adversarial inputs (including non-divisible `den ∤ num` quotients and zero-denominator `RatPair` inputs).
2. **SymPy Outside the TCB:** `ExprAST` trees have rational denominators cleared *structurally* without calling `sp.expand`, so Lean 4 performs every algebraic expansion and equivalence proof itself.
3. **Strict Elaboration & Warnings-as-Errors:** Both per-artifact runs (`lean` with `STRICT_LEAN_CLI_FLAGS`) and exported Lake projects (`lakefile.toml` `[leanOptions]` + `lake --wfail build --no-ansi`) enforce `autoImplicit = false`, `relaxedAutoImplicit = false`, `linter.unusedVariables = true`, and reject any compiler or linter warning (`LEAN4_WARNING_REJECTED`).
4. **Approved Resource Overrides (D1):** Only two centralized, documented overrides are permitted — `APPROVED_MAX_REC_DEPTH = 8192` and `APPROVED_MAX_HEARTBEATS = 1_000_000` — scoped via `set_option ... in` around large sparse CSR $\partial^2 = 0$ and Lie-table Jacobi reflection `decide` proofs. Any other `maxHeartbeats`/`maxRecDepth` override is rejected by Gate 1.
5. **Fail-Closed Axiom Policy:** Only the three standard Lean kernel axioms `ALLOWED_KERNEL_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}` are permitted. Any theorem depending on `sorryAx`, `Lean.ofReduceBool` (`native_decide`), `Lean.trustCompiler`, or custom axioms is rejected.
6. **4-Gate Lake Export & Verification Pipeline (`intertwiner export-lean --verify` / `intertwiner verify-lean`):**
   - **Gate 1 (Static Scan & Umbrella Sync):** Strips nested `/- ... -/` comments, `--` comments, and string/char literals (preserving line numbers) and fails on any banned construct (`sorry`, `native_decide`, `unsafe`, `implemented_by`, `extern`, `axiom`, `Lean.trustCompiler`, `Lean.ofReduceBool`, `#eval`, unapproved `set_option` limits, or weakening of strict options), and verifies `IntertwinerProofs.lean` imports every module under `IntertwinerProofs/`.
   - **Gate 2 (Warnings-as-Errors Build):** Runs `lake --wfail build --no-ansi`.
   - **Gate 3 (Out-of-Process Native Auditor + Cross-Check):** Builds and runs the isolated `publication_audit` executable (`Audit/PublicationAudit.lean`, keeping `import Lean` out of proof `.olean`s), loading compiled `.olean`s via `Lean.importModules` (`trustLevel := 0`) to run transitive `Lean.collectAxioms` over every declaration and a guard-aware `MetaM` junk-value audit (catching unguarded division, unguarded `Nat` subtraction, and partial `!` lookups), plus `#print axioms` cross-checking via `AuditAxioms.lean`. *(Per-artifact blackboard verification uses Gate 1 static scan + strict `lean` CLI flags + `#print axioms` auditing to avoid building a `Lean`-importing binary per single artifact, while batch/export verification runs the full out-of-process native auditor.)*
   - **Gate 4 (Independent Multi-Kernel Replay):** Runs `lake check --paranoid` (`leanchecker-paranoid`, `lean4lean`, `nanoda`, `con-leche`, `con-ron`) by default during export verification (`--no-paranoid` and `--allow-no-sandbox` are explicit flags recorded in `manifest.json`).
7. **Optional Mathlib Lake Project:** Pass `--lake-dir /path/to/lake_project` to invoke `lake env lean` against a precompiled Mathlib `.olean` cache when formalizing transcendental or manifold theorems.

### Reading a Lake verification report

Run `intertwiner verify-lean "$LAKE_DIR" --json` for an existing export. The same verification fields appear in `manifest.json` after `export-lean --verify`. Each executed gate reports monotonic wall time in `elapsed_ms`. The top-level time also includes toolchain detection and orchestration. A skipped replay has no duration. A failure can prevent later gates from running.

The default `--timeout 180` applies separately to each build, audit or replay subprocess. Gate 3 can run several subprocesses. On timeout the report retains up to the last 2,048 characters of each captured stream in `stdout_tail` and `stderr_tail`. A stream containing a PostgreSQL URI or password assignment is withheld. Buffered output may be empty. Look under `gate3_audit.native_audit` for an auditor timeout and `gate3_audit.axiom_print_timeout` for a cross-check timeout.

Gate 4 maps Lake's display label `Lean paranoid` to `leanchecker-paranoid`. The `Lean default` kernel is separate. A start message yields `OBSERVED`, explicit acceptance yields `PASS`, and rejection or an interaction error yields `FAIL`. Missing evidence yields `NOT_OBSERVED`. The [report parser](../src/intertwiner/lean4_verifier_plugin/lake_reporting.py) examines both streams before truncation. An individual checker can accept before another times out. The gate still fails on timeout. Use the [verifier's](../src/intertwiner/lean4_verifier_plugin/lake_verify.py) overall `ok` field for the result.

### Universal SINDy Conservation & Symmetry Proofs (`lean4_sindy_conservation/`)
When Jet-Space SINDy discovers a polynomial vector field $F(x)$ and candidate invariants $h(x)$ (plus optional polynomial symmetry generators $L_a$), the plugin generates universal polymorphic Lean 4 theorems over `{α : Type} [CommRingLaw α]`:
- **Algebraic $\mathbb{Z} \to \mathbb{R}/\mathbb{Q}$ Lift:** Because `PExpr.norm_sound_ring` proves normal-form equality implies evaluation equality in *every* commutative ring `α`, all emitted conservation, symmetry-commutator, and Lie-closure theorems hold directly over $\mathbb{Z}, \mathbb{Q}, \mathbb{R}, \mathbb{C}$ (purely algebraic Lie-derivative cancellation; analytic ODE existence/uniqueness along trajectories remains outside scope).
- **In-Kernel Formal Differentiation (`PExpr.deriv`):** Partial derivatives and the polymorphic Lie derivative $\mathcal{L}_F(h) = \sum_i \frac{\partial h}{\partial x_i} F_i$ (`evalLieDerivRing`) are evaluated inside Lean 4.
- **Polynomial + Laurent Quotient Conservation & Non-Vacuity:** Pure polynomial invariants ($J_k, H$) reduce via `conservation_of_norm_ring`. Laurent invariants with negative powers (such as 1-loop RG invariants $b_2 a_1^{-1} - b_1 a_2^{-1}$) are structurally split into $h = P / M$ and proved universally via `quot_conservation_of_norm_ring` ($M \cdot \mathcal{L}_F(P) = P \cdot \mathcal{L}_F(M)$) with zero division, paired with existential non-vanishing (`existsNonZero`), non-constancy (`quotExistsNonConstant`), joint domain non-vacuity (`allDensNonZero`), and Jacobian functional-independence witnesses (never disconnected closed-numeral tautologies).
- **Symmetry Commutators & Lie Closure:** Emits componentwise universal polymorphic theorems proving $\mathcal{L}_{L_a}(F_j) = \mathcal{L}_F(L_{a,j})$ and $[L_a, L_b] = f^c_{ab} L_c$ alongside Lie antisymmetry and Jacobi identities.
- **Rejecting Approximate Invariants:** An approximate 1-loop invariant evaluated on a 2-loop flow ($\dot{h} = \mathcal{O}(a^3) \neq 0$) cleanly fails `by decide`, preserving `NUMERICAL_PASS` without ever mislabeling it `FORMALLY_PROVEN`.

---

## 5. Unified Verification Worker (`unified_blackboard_worker.py`)

`UnifiedGateDispatcher` merges `Lean4ConservationDispatcher` and `YukawaAwareGateDispatcher` via cooperative MRO (`Lean4ConservationDispatcher -> Lean4EnabledGateDispatcher -> YukawaAwareGateDispatcher -> VerificationGateDispatcher`) across all artifact kinds.

`UnifiedAsyncBlackboardWorker` runs as a lightweight `psycopg` v3 daemon:
- **True Event-Driven Wakeup:** Uses `listen_conn.notifies(timeout=...)` so jobs execute immediately on insert with zero busy-polling, claiming rows via `FOR UPDATE SKIP LOCKED` and running CPU/subprocess verifiers off the event loop with `asyncio.to_thread`.
- **Two-Stage Auto-Promotion:** Forwards both `requested_gate` and `current_epistemic_state` to `UnifiedGateDispatcher.evaluate(...)`. By default (unless `--no-auto-lean4` is set), whenever an `AUTO` gate grants `SYMBOLIC_PASS`, the worker automatically enqueues a priority-90 `LEAN4` promotion job.
