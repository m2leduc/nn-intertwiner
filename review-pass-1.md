# Code Review Pass 1 — `src/intertwiner`

**Date:** 2026-12-05
**Scope:** Exhaustive file-by-file review of all **33 files** in `src/intertwiner/` (31 Python files, 27,552 LOC + 2 PostgreSQL DDL files, 495 LOC), followed by a cross-file integration touch-point pass.
**Standard:** Publication-grade mathematical physics rigor (PRD / JHEP / CMP / PRX referee standard), formal verification soundness, security, and software engineering quality.

---

## Executive Summary & Publication-Readiness Verdict

`nn-intertwiner` is an impressively ambitious neuro-symbolic physics stack with substantial genuine mathematical substance: exact rational Machacek–Vaughn 1-loop/2-loop gauge $\beta$-functions, exact Brauer–Weyl $Cl(10,0)$ spinor representations and $16 \otimes 16 = 10_S \oplus 120_A \oplus \overline{126}_S$ bilinear decomposition, exact Autonne–Takagi seesaw matching, exact 2-loop Higgs quartic $\beta_\lambda^{(2)}$, exact Weinberg–Hall $\overline{\text{MS}}$ threshold matching, exact rational 5-channel chiral anomaly formulas (modulo $B_2/D_3$ gaps), genuine zero-Mathlib Lean 4 reflective polynomial proofs (`PExpr.norm_sound`), and exact $SU(2)$ quaternion gauge-equivariant lattice layers.

**However, the codebase is NOT yet ready to support publishable physics claims.** This review identified **35+ CRITICAL blockers** spanning four systemic failure modes:

1. **Publication-Fatal Physics & Mathematical Errors:**
   - **4× proton lifetime overestimate** in `spin10_unification_proton.py:623-636` (missing Fierz factor of 2 in $\Gamma(p \to e^+ \pi^0)$) + **swapped $U(1)_Y$ anomalous dimensions** (`23/20` vs `11/20`) in `A_SL`/`A_SR`.
   - **Wrong 1-loop Weinberg operator transpose** (`He.T @ Wnu + Wnu @ He`, breaking $U(3)_L$ covariance by ~20%), **swapped 2-loop non-commuting Yukawa matrix products** (`-HuHd - 0.25*HdHu` across all 4 sectors), **physically impossible quark hypercharge (`17/20 g1^2`) in gauge-singlet RHN `bMR_2`**, and **completely un-evolved Type-II seesaw $M_L$** in `rg_gauge_yukawa.py`.
   - **Internally inconsistent non-SUSY SM GUT quark Yukawas** (35$\sigma$ error on $y_b$ at $2\times 10^{16}$ GeV), **mislabeled NuFIT 6.0 IC19 vs IC24 dataset** ($35^\circ$ shift in $\delta_{CP}$), **broken `M3_10_126_120_scpv` Hermiticity**, and **unnormalized Higgs VEV norms** ($\sqrt{8}, \sqrt{24}, 1$) in `spin10_yukawa_observables.py` & `clifford_yukawa_higgs.py`.
   - **Broken `vector_rotation_matrix`** ($\det O = -1 \notin SO(10)$) and **missing `.conj()` in complex SVD** (`126bar_S` singlets violate $SU(3)_C\times U(1)_{\text{em}}$ by `0.742`) in `clifford_yukawa_higgs.py`, plus **wrong coadjoint intertwining equation** in `clifford_bridge_proposer.py` (fails on $\mathfrak{sl}(2,\mathbb{R})$).
   - **Weak-washout Boltzmann ODE cutoff flipping the sign of $\eta_B$** and **`OverflowError` crash** in analytic BDP efficiency at $K \gtrsim 1807$ in `spin10_leptogenesis_cosmo.py`.
   - **2D vs 4D physics contradiction** in `gnn_training_generator.py` and **inverted Yang-Mills $\beta$-function sign + fabricated QEC RG scale** in `equivariant_simplicial_gnn.py`.
   - **Disconnected unification/proton-decay gates**: the blackboard shooting pipeline (`spin10_yukawa_blackboard.py`, `rg_gauge_yukawa_blackboard.py`) runs 1-stage pure SM from unified `g_gut = (0.525, 0.525, 0.525)` (missing $g_3(M_Z)$ by ~20%) without ever calling `spin10_unification_proton.py`.

2. **Epistemic & Formal Verification Soundness Collapse:**
   - **SQL schema (`01_blackboard_schema.sql`)**: fail-open `COALESCE(..., 0) = 0` anomaly constraint, `producer_module = 'verifier'` INSERT bypass, and transaction-leaking `blackboard.internal_gate = 'on'`.
   - **Stage-1 gates (`blackboard_worker.py`)**: rubber-stamping self-declared JSON fields on standalone `ALGEBRAIC_SPEC`, `DYNAMICAL_INVARIANT` (ignoring `run_gap_lie_analysis` output!), and `BRIDGE_MORPHISM` (checking a hardcoded verifier-local singleton instead of payload data).
   - **Stage-2 Lean 4 (`lean4_verifier_plugin.py`, `lean4_sindy_conservation.py`)**: tautological `FORMALLY_PROVEN` on `0 = 0` and `p == canonicalize(p)`, silent skipping of non-Laurent invariants, vacuous proofs on algebraically zero denominators, **arbitrary Lean 4 code injection / OS RCE + proof forgery** via raw `gen.name`, and overclaiming formal integer Lie identities as analytic ODE conservation.
   - **GAP/SLA (`gap_sla_branching.py`, `gap_sla_chain.py`, `gap_lie_verifier.py`)**: equal-rank `ProjectionMatrix` orientation bug, independent per-rule $U(1)$ scaling allowing opposite-sign charges to pass, missed Witten $\mathbb{Z}_2$ anomaly for $B_2 \cong Sp(4)$, unhandled $D_5$ spinor outer automorphism, and GAP script code injection.

3. **ML Shortcut Learning & Numerical/Core Bugs:**
   - **Live `RecursionError`** in `blackboard_ast.py:_scale_ast`, non-commutative `mul` sorting, and invalid `wedge(F, F) = 0` for higher-grade forms.
   - **RealNVP `20,000x` normalizer blowup** from single-ordering batch sampling in `clifford_yukawa_generator.py`.
   - **Ambient-dimension & degree-2 target shortcuts** in `sindy_training_generator.py`; **Koopman EDMD sign flip**, **single-monomial invariant destruction**, and **broken pure-NumPy $\beta_1$ formula** in `jet_sindy_poincare.py`.

4. **Operational Reliability & Engineering Hygiene:**
   - Broken PostgreSQL `LISTEN` loop (`async for _ in asyncio.timeout(...)`), permanent `RUNNING` job deadlocks on crash, counterexample replay starvation in `intertwiner train all --dsn ...`, path-traversal gaps in `LocalArtifactStore`, plaintext libpq password leak in dashboard, and **4 failing pytest tests / 461 ruff errors / 195 mypy errors**.

---

## Baseline Automated Verification Telemetry

| Tool | Result | Notable Details |
|---|---|---|
| `pytest -v` (offline) | **4 FAILED, 14 PASSED, 4 SKIPPED** | (1) `test_rg_beta_generator_and_jet_sindy_recovery`: Banks–Zaks test asserted `1/326` vs exact `1/302`; (2) `test_clifford_bivector_spinor_and_yukawa_higgs`: `sl(2,R)` in `Cl(2,1)` rejected due to residual boost scale `0.99541` failing rational snap; (3) `test_coupled_rg_takagi_sindy_shooting_and_blob_store`: **`RecursionError` in `blackboard_ast.py:155` (`_scale_ast`)**; (4) `test_sindy_amortized_poincare_and_cegar_pruner`: `final_dim_mae = 0.344 >= 0.30` (flaky training threshold). |
| `ruff check src/intertwiner` | **461 errors** (CI step currently broken) | Includes **`F821` undefined name `Any`** (`rg_beta_generator.py:624`), **`B023` loop-variable capture** (`clifford_bridge_proposer.py:644`), 54 unused imports (`F401`), 308 `UP045`, 27 `UP035`, 22 `UP037`, 13 `B905`. |
| `mypy src/intertwiner` | **195 errors in 25 files** | Highest counts: `clifford_yukawa_generator.py` (39), `spin10_yukawa_observables.py` (21), `gap_lie_verifier.py` (19), `cli.py` (11), `blackboard_dashboard.py` (10), `unified_blackboard_worker.py` (9), `off_blackboard_store.py` (9). |

### Severity Legend
- **CRITICAL**: Produces mathematically/physically wrong publishable results, compromises formal proof soundness, enables RCE/injection, or causes runtime crashes/deadlocks.
- **HIGH**: Significant mathematical/statistical flaw, missing physical effect/check, major architectural/concurrency bug, or data corruption risk.
- **MEDIUM**: Edge-case bug, numerical conditioning weakness, code duplication/drift, or operational reliability gap.
- **LOW**: Code hygiene, documentation mismatch, unused imports, minor API polish.

---

# Part I: File-by-File Detailed Code Review (All 33 Files)

---

## Group 1: Core AST, Storage & SQL Schemas (6 Files)

### 1.1 `src/intertwiner/__init__.py` (3 lines) & `src/intertwiner/sql/__init__.py` (1 line)
- **Assessment:** Clean minimal package markers (`__version__ = "0.1.0"`).
- **[LOW]** No explicit `__all__` or synchronized version sourcing via `importlib.metadata.version("intertwiner")` (risks version drift vs `pyproject.toml:7`).

### 1.2 `src/intertwiner/sql/01_blackboard_schema.sql` (455 lines)
**Strengths:** Thoughtful domain enum modeling, `FOR UPDATE SKIP LOCKED` queue indexing, partial unique active-job index `uq_active_verification_job`, `verification_certificates` append-only trigger, and `v_cross_module_invariant_matches` collision view.

- **[CRITICAL] `L98-107` — Fail-open `chk_algebraic_anomaly_free_on_pass` constraint:**
  Uses `COALESCE((payload->'anomaly_cubic_gauge'->>'p')::INT, 0) = 0` (and likewise for `anomaly_mixed_grav`, `witten_su2_parity`). If any anomaly key is **omitted or NULL** in `payload`, `COALESCE` silently treats it as `0` (anomaly-free)! Change `COALESCE(..., 0)` to `COALESCE(..., 1)` (fail-closed) and use `BIGINT` (or `NUMERIC`) instead of 32-bit `INT`.
- **[CRITICAL] `L288-291` — Verification-gate bypass on `INSERT`:**
  `IF NEW.epistemic_state <> 'CONJECTURED' AND NEW.producer_module <> 'verifier'` allows any client to forge `producer_module = 'verifier'` on `INSERT` and inject `FORMALLY_PROVEN` artifacts with **zero** rows in `verification_certificates`. Require ALL inserts to start in `'CONJECTURED'` (or enforce existence of a certificate via deferred constraint trigger).
- **[CRITICAL] `L382` — Transaction-wide leak of `blackboard.internal_gate = 'on'`:**
  `PERFORM set_config('blackboard.internal_gate', 'on', true);` is never reset to `'off'` before `RETURN NEW;`. Any subsequent `UPDATE blackboard_artifacts SET epistemic_state = 'FORMALLY_PROVEN'` in the same transaction bypasses `trg_guard_artifact_immutability`. Worse, without role separation + `SECURITY DEFINER`, any DB session can call `SELECT set_config('blackboard.internal_gate', 'on', true)` directly. Reset `set_config(..., 'off', true)` in a `BEGIN ... EXCEPTION` wrapper and lock down via dedicated verifier role / `SECURITY DEFINER`.
- **[HIGH] `L296-301, L323-325` — Incomplete immutability & missing `DELETE` guard:**
  `trg_guard_artifact_immutability` freezes `canonical_hash, artifact_kind, payload, producer_module`, but allows mutating `artifact_id`, `model_version`, `precision_mode`, `ood_regime_tag`, `invariance_class`, `residual_l2`, `precision_floor`, and `created_at`. Furthermore, `BEFORE DELETE` is not forbidden on `blackboard_artifacts` despite header line 3 declaring `"Append-only"`.
- **[HIGH] `L402-429` — Contradictory `FAIL` certificate on `FORMALLY_PROVEN` artifact:**
  If a `FAIL` certificate is inserted for an already `FORMALLY_PROVEN` artifact, `trg_apply_verification_certificate` leaves the artifact `FORMALLY_PROVEN` while still inserting a `counterexample_feedback` row and emitting `pg_notify('blackboard_counterexamples', ...)`, creating silent DB state contradiction.
- **[MEDIUM] `L126-135` — `artifact_provenance` does not enforce DAG acyclicity and forbids multi-role edges:**
  `CHECK (child_hash <> parent_hash)` only blocks 1-cycles, not 2+ cycles; `PRIMARY KEY (child_hash, parent_hash)` prevents two distinct `relation_role`s between the same pair.

### 1.3 `src/intertwiner/sql/02_artifact_blobs_migration.sql` (40 lines)
**Strengths:** Clean many-to-many `artifact_blob_links` with `ON DELETE RESTRICT` on `blob_hash` and `ON DELETE CASCADE` on `artifact_hash`, plus `CHAR(64)` hex regex check.

- **[MEDIUM] `L13-21` — No immutability trigger & no `rel_path` traversal check:**
  `artifact_blobs` allows `UPDATE` (e.g., repointing `rel_path` to another file) and has no `CHECK (rel_path !~ '(^/|\\.\\.)')` constraint.
- **[LOW] `L7-11` — `blob_kind_enum` lacks `NEURAL_CHECKPOINT`:**
  Checkpoints in `training_generators_base.py` cannot be registered in `artifact_blobs` without a schema migration.

### 1.4 `src/intertwiner/blackboard_ast.py` (784 lines)
**Strengths:** Clean Pydantic S-expression model, exact `Fraction`/`SymPy` graded-lex polynomial canonicalizer, zero-dependency recursive-descent GAP/Sage parser, versioned SHA-256 domain separation (`exprast:v1:`).

- **[CRITICAL] `L153-156` — Infinite recursion (`RecursionError`) in `_scale_ast` (reproduced live in `pytest`):**
  When `node.op == "mul"` and `node.args[0]` is NOT a `rat` (e.g. `mul(a, b)` in a Laurent/non-polynomial sum), `_pull_scalar(node)` returns `(Fraction(1, 1), node)` unchanged, and `_scale_ast` recurses infinitely on `_scale_ast(coeff * 1, node)`. This crashes `test_coupled_rg_takagi_sindy_shooting_and_blob_store`. Fix: check `if c0 != 1 or core is not node:` or prepend `Rat(coeff)` directly onto `node.args` when `node.args[0].op != "rat"`.
- **[CRITICAL] `L23, L254-272, L377` — Non-commutative `mul` silently sorted as commutative:**
  `"mul"` is listed in `COMMUTATIVE_OPS` and `canonicalize_ast` sorts all `mul` factors lexicographically (`flat.sort(key=_sort_key)`). For non-commutative operators (`commutator`, `anticommutator`, `trace`, Clifford multivectors, matrices), $AB \neq BA$ and $\operatorname{Tr}(ABC) \neq \operatorname{Tr}(ACB)$. Likewise `ast_to_sympy` creates `sp.Symbol(..., commutative=True)`. Add explicit `"ncmul"` (or track commutativity) and do NOT reorder non-commutative products.
- **[CRITICAL] `L24, L325-331` — Mathematically wrong antisymmetry for `wedge` on higher-grade forms:**
  Unconditionally sets `wedge(A, A) -> 0` and `wedge(B, A) -> -wedge(A, B)`. For differential $p$- and $q$-forms, $\alpha \wedge \beta = (-1)^{pq} \beta \wedge \alpha$. For Yang-Mills curvature 2-form $F$, $F \wedge F \neq 0$ (the Pontryagin/instanton density $\operatorname{Tr}(F \wedge F)$!). Collapsing $F \wedge F \to 0$ is mathematically invalid whenever grades are unknown or even.
- **[HIGH] `L167, L238, L350` — Default `make_monic=True` collapses ALL nonzero constants to `Rat(1)`:**
  Calling `hash_expr_ast(Rat(41, 10))` (default `make_monic=True`) hashes to `Rat(1)`, causing catastrophic hash collisions in `expr_ast_index` for scalar constants (Casimirs, Dynkin indices, $\beta$-coefficients).
- **[HIGH] `L224-232` — `le` monic normalization broken for sums:**
  `_pull_scalar(norm_residual)` only handles `rat` and `mul`, NOT `add`. Thus `2*x - 4 <= 0` returns `c = 1` and fails to canonicalize to `x - 2 <= 0`.
- **[HIGH] `L57-58` — `ExactRational.from_float` silently zeros small physical numbers:**
  `if abs(val) < tol: return cls(p=0, q=1)` with default `tol=1e-9` silently snaps legitimate small physics quantities ($\eta_B \approx 6.1\times 10^{-10}$, $y_e^2 \approx 8.4\times 10^{-12}$, $m_u/v$) to `0`.
- **[MEDIUM] `L528-532` — GAP power emission syntax error:**
  Passing `parent_prec = _PREC["pow"]` to `rhs` emits `a^b^c` for `Op("pow", a, Op("pow", b, c))`, which is a syntax error in GAP (`^` is non-associative in GAP; requires `a^(b^c)`).
- **[MEDIUM] `L84-95, L245-251, L339-346, L638` — Validation & edge-case gaps:**
  `_validate_arity` allows `add`/`mul` with `0` args and leaf `sym`/`rat` with non-empty `args`; `pow(Rat(0), Rat(-1))` raises uncaught `ZeroDivisionError`; `diff(expr, var)` neither validates `var.op == "sym"` nor enforces linearity/Schwarz symmetry; `_CASParser` only supports `Rational((p, q))` (not 2-arg `Rational(p, q)`), lacks `<, >, >=`, and `sp.I`/`sp.pi` raise `TypeError` in `sympy_to_ast`.

### 1.5 `src/intertwiner/off_blackboard_store.py` (840 lines)
**Strengths:** Format-independent SHA-256 content addressing across Parquet and NPZ, pickle-free (`allow_pickle=False`), crash-safe atomic `fsync` + `os.replace`, explicit lossless `final_state` + variable-$n_R$ padding.

- **[HIGH] `L138-145, L247, L391, L589, L688` — Path traversal via unvalidated `blob_hash` and `rec.rel_path`:**
  Neither `blob_hash` (missing `^[0-9a-f]{64}$` validation) nor `rec.rel_path` (loaded from `.meta.json`) is checked to stay within `self.root`. A malicious or corrupted `.meta.json` with `rel_path: "/abs/path"` or `"../../../..."` causes `load_*` or `gc_unreferenced` to read or `unlink` arbitrary files outside `self.root`.
- **[HIGH] `L58, L60-62` — JSON `NaN`/`Infinity` rejection in Postgres & IEEE-754 `-0.0` hash splits:**
  `_canonical_json_bytes` omits `allow_nan=False`, emitting invalid JSON `NaN`/`Infinity` that PostgreSQL `JSONB` rejects in `register_blob_in_postgres`. `_le_bytes` does not canonicalize `-0.0` to `+0.0`, so mathematically equal arrays differing by signed zero produce distinct SHA-256 hashes.
- **[HIGH] `L662-678` — `verify_all()` silently passes unknown `blob_kind`:**
  No `else:` branch exists after the three `if/elif` checks, so an unrecognized or corrupted `blob_kind` is counted in `ok` (`verified_count`) without verification. Also never checks `rec.blob_hash == h`.
- **[MEDIUM] `L446, L544-581, L639-644, L706` — Coercion, concurrent format race, and connection pooling:**
  `loop_ord = 1 if int(meta["loop_order"]) == 1 else 2` silently coerces invalid values to `2`; concurrent writers storing `.parquet` and `.npz` for the same hash leave an orphaned file on disk that `gc_unreferenced` never deletes; `load_jet_trajectories` lacks bounds checks on `j_ord` and `t_i`; `register_blob_in_postgres` opens a fresh connection per call; `_hash_gut_boundary` couples blob hash to `boundary.content_hash()` implementation.

---

## Group 2: Clifford Algebra, Spinors & Yukawa/Higgs Engine (4 Files)

### 2.1 `src/intertwiner/clifford_bridge_proposer.py` (968 lines)
**Strengths:** Exact grade-resolved $\Lambda^2 Cl(p,q)$ bivector bracket tensor $S^c_{ab}$, exact $\operatorname{Spin}(p,q)$ adjoint rotor $\operatorname{Ad}_R = \exp(\operatorname{ad}_\theta)$, exact $\operatorname{Spin}(p,q)$-equivariant `SpinEquivariantBivectorLayer`, exact grade-4 exterior sign table.

- **[CRITICAL] `L631-656` — Wrong intertwining equation in `synthesize_clifford_casimirs`:**
  Solves $\rho(L_a) U = U \operatorname{ad}(L_a)$ instead of $\rho(L_a) U = -U \operatorname{ad}(L_a)^T$. Because $L_a(\tilde{h}) = (\rho_a U)^T h$, the current equation produces the *coadjoint* action $+\operatorname{ad}_a^T \tilde{h}$ rather than the adjoint action $-\operatorname{ad}_a \tilde{h}$. Only works by accident when $\operatorname{ad}_a^T = -\operatorname{ad}_a$ (orthonormal compact bases like $SO(3)$). **Empirically verified failure on $\mathfrak{sl}(2,\mathbb{R}) \hookrightarrow Cl(2,1)$:** emits non-invariant $x^2 + \frac{1}{4} yz$ instead of $x^2 + yz$ and fails $L_a(C_2) = 0$.
- **[HIGH] `L334-335` — `IndexError` crash on 1D algebras (`d == 1`):**
  Empty `torch.tensor([])` defaults to `float32` instead of `torch.long`, crashing whenever `d == 1` (e.g., $U(1)$), contradicting the explicit `d == 1` branch at `L486`.
- **[HIGH] `L393, L396-455` — Rank collapse & boost-scale drift in Stage 3/4 (causes live `pytest` failure):**
  (a) `min_sv` is evaluated *before* non-compact hyperbolic rotor alignment (`Ad_R`) and rational snapping (`W_rat`), never verifying the rank of `W_rat` itself (hyperbolic boosts can shrink `W_aligned` below `1e-7`).
  (b) As seen live in `test_clifford_bivector_spinor_and_yukawa_higgs`, for $\mathfrak{sl}(2,\mathbb{R}) \hookrightarrow Cl(2,1)$, Stage 3 L1 alignment stops at continuous boost scale $\lambda = 0.99541$ (`E -> \lambda E, F -> \lambda^{-1} F`), causing `ExactRational.from_float` to fail and `accepted=False`. Fix by balancing/normalizing continuous Cartan/boost scale symmetries before rational snapping.
- **[HIGH] `L642-647` — Reducible-algebra failure & loop-variable closure bug (`B023`):**
  Iterates over single nullspace vectors `v` requiring `U_cand.rank() == d`. For semisimple non-simple or reductive algebras (e.g. $\mathfrak{so}(4) = \mathfrak{su}(2)\oplus\mathfrak{su}(2)$), no single basis vector has rank $d$ (only linear combinations do). Also triggers ruff `B023` on `lambda r, c: v[...]`.
- **[MEDIUM] `L599-608, L707-720` — Dependent invariants abort synthesis; 4-form Pfaffians emitted without invariance check:**
  Redundant `conserved_invariants` make `sp.linsolve` underdetermined and abort `synthesize_clifford_casimirs`; for $n > 4$, individual 4-blade components `Cl_Pf4_ijkl` are not scalars and are emitted without checking $L_a(\text{Pf}_4) = 0$.
- **[LOW] `L78, L112, L179, L233, L302, L776`:** Angle brackets stripped in docstrings; mutates global `torch.manual_seed`; `propose_clifford_bridge_morphism` does not check Jacobi identity before optimizing; unused `Any`.

### 2.2 `src/intertwiner/clifford_spinor_bridge.py` (892 lines)
**Strengths:** Exact Brauer–Weyl $\Gamma_j$ construction in `complex128` for arbitrary $(p,q)$, exact chirality $\Gamma_\chi = \sigma_3^{\otimes r}$, exact Dirac adjoint $A$ and covariant spinor-to-bivector bilinear, exact Frobenius–Schur reality classification, and verified exact $Cl(10,0)$ $S^+ = \mathbf{16}$ SM + $U(1)_X$ quantum numbers ($Q = T_{3L} + Y$, $\sin^2\theta_W = 3/8$, all $13^3$ local anomaly traces identically zero).

- **[MEDIUM] `L161` — Device mismatch bug in `spin_rotor`:**
  `theta.to(dtype=torch.complex128)` omits `device=self.device`, raising `RuntimeError` when `theta` is on CPU and `self.device` is CUDA.
- **[MEDIUM] `L440-449, L862-891` — Non-perturbative Witten $SU(2)$ global anomaly unchecked & unnormalized tolerance:**
  `is_anomaly_free` only tests local perturbative traces $\operatorname{Tr}(T_a)$ and $\operatorname{Tr}(T_a\{T_b, T_c\})$; a single $SU(2)$ doublet in $Cl(4,0)$ passes `is_anomaly_free=True` despite violating $\pi_4(SU(2)) = \mathbb{Z}_2$. Absolute tolerance `tol=1e-7` is unnormalized against generator scaling.
- **[MEDIUM] `L452-454, L479-513` — Non-unitary Schur decomposition & basis-dependent center/Casimir:**
  `np.linalg.eig(C_rand)` assumes diagonalizability without verifying completeness ($\sum d_i = D_s$) or subspace invariance; `central_indices` only detects central generators aligned with individual basis vectors (missing linear combinations); `quadratic_trace_norm` uses non-orthogonal Chevalley Cartan generators `SU3_H0, SU3_H1` and is therefore not basis-invariant.
- **[LOW] `L139-140, L178-214, L244, L288, L683, L757-766`:** Silent fallback to `sm_u1x` on unknown `mode`; fragile positional slice `checks[:2]`; missing `A`/$\Gamma_\chi$ checks in `verify_clifford_axioms`; $A\Sigma_\alpha$ is anti-Hermitian so diagonal $\psi^\dagger A\Sigma_\alpha\psi$ is purely imaginary; dead code `L139-140`; 4 unused imports.

### 2.3 `src/intertwiner/clifford_yukawa_higgs.py` (926 lines)
**Strengths:** Exact $Cl(10,0)$ charge conjugation $C = \Gamma_1\Gamma_3\Gamma_5\Gamma_7\Gamma_9$ ($C^T = -C, C\Gamma_j C^{-1} = -\Gamma_j^T$), exact orthonormal 256-dim $10_S \oplus 120_A \oplus \overline{126}_S$ basis (`gram == I_256`), exact Georgi–Jarlskog $-3$ ratios on $\overline{126}_S$, consistent $SU(2)_L$-covariant reference phases, and exact stabilizer little-group solver recovering $45 \to 24 \to 12 \to 9$.

- **[CRITICAL] `L260` — Broken `vector_rotation_matrix` (einsum index transpose bug):**
  `O_c = torch.einsum("jab,iba->ij", gam.conj(), rot_gam) / 32.0` computes $\operatorname{Tr}(\Gamma_j^* R^{-1}\Gamma_i R)$ instead of $\operatorname{Tr}(\Gamma_j^\dagger R^{-1}\Gamma_i R)$ (`"jab,iab->ij"`). Empirically yields $\det(O) = -1 \notin SO(10)$, $O(0) = \operatorname{diag}(1,-1,\dots,1,-1) \neq I_{10}$, and **breaks the file's own `__main__` Test 2 (`cov10_err = 4.22`)**.
- **[CRITICAL] `L457-460` — Missing `.conj()` on complex SVD nullspace in `find_su3_u1em_neutral_vev_subspaces`:**
  For complex $A_{\text{sys}} = U\Sigma V^\dagger$, $\ker(A_{\text{sys}})$ is spanned by `Vh[rank:].conj()`, NOT `Vh[rank:]`. Because $\overline{126}_S$ is a **complex** representation, raw `Vh[rank:]` **violates $SU(3)_C \times U(1)_{\text{em}}$ invariance by `7.42e-01`** (drops to `2.63e-16` with `.conj()`).
- **[HIGH] `L382-393, L408-421` — Unnormalized canonical Higgs VEV operators:**
  In the orthonormal $SO(10)$ kinetic basis, $\|v_{10, H_{u,d}}\| = 2\sqrt{2}$, $\|v_{126, \Sigma_{u,d}}\| = 2\sqrt{6} \approx 4.90$, $\|v_{126, \Delta_{R,L}}\| = 1$, and $\|v_{120}\| = 1$. Downstream EW VEV sum rules ($\sum |s_{\text{EW}}|^2 = 1$) and Yukawa perturbativity bounds ($\max|Y| \le \sqrt{4\pi}$) silently mis-scale $10_H$ by $2\sqrt{2}$ and $\overline{126}_H$ by $2\sqrt{6}$ relative to $120_H$ and $\Delta_{R,L}$.
- **[MEDIUM] `L115, L287, L584, L633-708`:** Docstrings conflate fermion bilinear $126_S$ with Higgs $\overline{126}_S$; `adjoint_45_vevs` silently truncates imaginary parts via `.astype(np.float64)`; ~75 lines of Schur/anomaly logic duplicated from `clifford_spinor_bridge.py` with `central_u1_charges={}` left unpopulated.
- **[LOW] `L245, L760`:** `multi_generation_mass_matrix` does not support batch dims; `BridgeMorphism.morphism_kind` is labeled `"IR_SYMMETRY_ENHANCEMENT"` for UV-to-IR Higgs symmetry breaking; 5 unused imports.

### 2.4 `src/intertwiner/clifford_yukawa_generator.py` (1,462 lines)
**Strengths:** Exact bijective FP64 RealNVP affine coupling layers with exact standardization Jacobian, exact $\operatorname{Spin}(p,q)$-equivariant bivector denoiser, exact M1 Autonne–Takagi + Georgi–Jarlskog algebraic core.

- **[CRITICAL] `L805-809, L1113-1116` — Single-ordering batch sampling causes `20,000x` normalizer blowup:**
  `sample_synthetic` chooses **one** ordering (`NO` or `IO`) per oversampled attempt; for `batch_size = 128`, attempt 1 fills all 128 slots with a single ordering. Empirically verified on Test 3's own `seed=7`: `fit_normalizers` sees `0 NO / 128 IO`, clamps `cond_std[18] = 1e-4`, and maps NO inputs to **`+20,000.0`** in every RealNVP coupling layer! Sample balanced NO/IO splits and do not z-score binary indicator bits with a `1e-4` floor.
- **[HIGH] `L87-95` — Missing $(p,q)\leftrightarrow(q,p)$ symmetry in `_canonical_subalgebra_frame`:**
  `"so31"` only checks `p >= 3 and q >= 1`, misclassifying standard west-coast Lorentz signature **$Cl(1,3)$** as `feasible = False` (contradicting `_real_form_feature_vector`!). `"so4"` misses `q >= 4` and split $p \ge 3, q \ge 3$.
- **[HIGH] `L99-128, L1357` — Tautological feature leakage in `RealFormFeasibilityNet`:**
  Feature #9 (`k_pos <= amb_pos and k_neg <= amb_neg and sub_dim <= amb_dim`) is 100% identical to the binary label across all 20 default pairs (and Killing-inertia inequality is necessary, not sufficient in general, e.g. $\mathfrak{su}(3) \not\hookrightarrow \mathfrak{so}(5)$).
- **[HIGH] `L608-610, L621, L653-658` — Silent physical corruption in `invert_m1_boundary_to_theta`:**
  Silently strips complex phases via `np.real(...)` on $H_d/H_u$ and $S_u/D_R$; never checks M1 proportionality residuals or post-clamp reconstruction error; when `include_type_ii=True` and $M_L = 0$, leaves `log10_vL` at default **`-10.5`** (injecting a spurious $\sim 0.03$ eV neutrino mass!).
- **[HIGH] `L785-793, L914-947` — Hard-negative poisoning on 4 unhandled violation codes:**
  `LEPTOGENESIS_WRONG_BARYON_SIGN`, `COSMO_KAMLAND_ZEN_MBB_EXCLUDED`, `HIGH_CHI2_FIT`, and `RG_LANDAU_POLE_HIT` have no branch in `_sample_random_model`, so ordinary valid textures are silently labeled as contrastive hard negatives.
- **[MEDIUM] `L867, L873, L1088, L1165, L1225-1239, L1269-1270`:** Disables blob SHA-256 verification (`verify_hash=False`); `hybrid_median_chi2_gut` has selection bias (top $B$ of $2B$ vs all $B$ random); unnormalized `neg_logp_margin = -20.0`; checkpoint `arch_config` saves default kwargs instead of `flow.hidden_dim`/`flow.n_layers`; hyphenated `"M1-IO"` silently parsed as `"NO"`.

---

## Group 3: Spin(10) GUT Yukawa, Unification, Proton Decay & Leptogenesis (5 Files)

### 3.1 `src/intertwiner/spin10_yukawa_observables.py` (757 lines)
**Strengths:** Exact $Cl(10,0)$ Clebsch–Gordan sum rules ($+1, -3$), exact seesaw $M_\nu = M_L - M_{\nu D} M_R^{-1} M_{\nu D}^T$, exact Weyl-basis CKM/PMNS/4-quadrant $\delta_{CP}$/$m_{\beta\beta}$ extraction.

- **[CRITICAL] `L50-96` — Wrong non-SUSY SM GUT quark Yukawas (35$\sigma$ error on $y_b$) + un-run $M_Z$ NuFIT targets:**
  `y_d[2] = 9.63e-3` ($m_b = 1.68$ GeV, $m_b/m_\tau = 0.94$) and `y_u = (4.44e-6, 2.22e-3, 0.405)` are ~55–70% too high for non-SUSY SM at $2\times 10^{16}$ GeV ($y_b^{\text{SM}} \approx 5.7\times 10^{-3}$, $m_b/m_\tau \approx 0.56$), while `y_e`, `y_t`, and CKM are SM values and neutrino $\Delta m^2$ are un-run $M_Z$ values (omitting ~50–80% Weinberg running).
- **[CRITICAL] `L183-201, L403-471` — Broken `M3_10_126_120_scpv` Hermiticity & representation-biased VEV norms:**
  `v120_neutral_basis` comes from an unseparated 4D $SU(3)_C\times U(1)_{\text{em}}$ SVD nullspace mixing $Y=\pm 1/2$ doublets, aligned only by a single dominant probe. Hermiticity already fails at $2\times 10^{-7}$ on CPU and can break at $O(1)$ on CUDA/other LAPACKs. Simultaneously, unnormalized VEV norms ($\|v_{10}\| = \sqrt{8}, \|v_{126}\| = \sqrt{24}, \|v_{120}\| = 1$) distort `ew_norm` and penalize $Y_{120}$ perturbativity by $4\text{–}7\times$. Fix: project `120_A` explicitly into $Y = \pm 1/2$ eigenstates (and $SU(2)_R$/Pati–Salam irreps $(1,2,2)$ and $(15,2,2)$) with canonical unit normalization across all three Higgs irreps!
- **[HIGH] `L20-48` — Dataset mislabeling (NuFIT 6.0 IC19 labeled as IC24):**
  Numbers (`dm31_sq = +2.513e-3`, `delta_CP = 212° / 274°`) are **NuFIT 6.0 IC19 with SK-atm**, NOT IC24 with SK-atm (`+2.534e-3`, `177° / 285°` — a $35^\circ$ shift in $\delta_{CP}$ and $>1\sigma$ shift in $\Delta m^2_{3\ell}$).
- **[HIGH] `L299-473` — Undocumented $U(1)_{PQ}$ assumption & continuous flat gauge/scaling directions:**
  Three continuous redundant scaling directions exist in `M1`/`M3` (and full 9D $U(3)$ redundancy in `full_10_126_120`), creating exact zero eigenvalues in the Hessian that degrade L-BFGS curvature updates.
- **[HIGH] `L517-530, L569` — SVD instead of Autonne–Takagi for complex symmetric $M_\nu$:**
  Unstable in nearly-degenerate subspaces (common in IO where $(m_2-m_1)/m_1 \approx 1.5\%$); does not extract Majorana phases $\alpha_{21}, \alpha_{31}$.
- **[MEDIUM] `L267-269, L616-694`:** Non-Hermitian Tikhonov shift `M_R + eps*I` can still be singular; hardcoded $\sigma_J = 0.005$ overweights NuFIT $\delta_{CP}$ by ~5–9$\times$ and has a $\delta \leftrightarrow \pi-\delta$ degeneracy; entrywise $|Y_{ij}| \le \sqrt{4\pi}$ ignores spectral/group-enhanced perturbativity; `self.extractor` registered as child `nn.Module` bloats `state_dict()`.

### 3.2 `src/intertwiner/spin10_yukawa_optimizer.py` (667 lines)
**Strengths:** Well-structured 3-stage batched AdamW + elitist reseed + top-K L-BFGS + basin-hopping sweep architecture.

- **[HIGH] `L359-360` — Misleading DOF accounting:**
  Counts redundant/flat parameters (21–23 params vs 18 observables) with zero `dof = n_obs - n_phys_params` or underconstrained-model warning.
- **[HIGH] `L273-290` — Broken NaN fallback in strong-Wolfe L-BFGS & broad `RuntimeError` swallowing:**
  Returning detached `torch.tensor(1e12, requires_grad=True)` without `.backward()` leaves zero gradients and corrupts L-BFGS curvature pairs; `except RuntimeError: pass` silently swallows CUDA OOM errors.
- **[MEDIUM] `L167-176, L325-326, L461-475, L531-536`:** `_reseed_stalled_candidates` applies multiplicative jitter `0.12*|p|` to log-scale VEVs (`log10_vR` jumps $\pm 1.62$ decades = $40\times$!); `leptogenesis_ok` checks only `mr1 >= 1e9 GeV`; `flow_prior` initial ranking uses `reg_weight=0.0`; redundant double call to `build_yukawas_and_vevs()`.
- **[LOW] `L610, L623`:** `results.sort` breaks on `NaN` `chi2_total`; table column overflow on `sum_mnu`.

### 3.3 `src/intertwiner/spin10_yukawa_blackboard.py` (1,148 lines)
**Strengths:** Per-config shooting target memory (`targets_by_config`), dual-bridge provenance (`h_uv -> h_rg`), 3-blob persistence.

- **[CRITICAL] `L340-361, L429, L596-730` — Unification & proton decay completely unwired from blackboard pipeline:**
  Runs 1-stage pure SM from hardcoded `g_gut = (0.525, 0.525, 0.525)` (which misses $\alpha_1^{-1}(M_Z)$ by ~14% and $g_3(M_Z)$ by ~20%), never calls `spin10_unification_proton.py`, and lacks all 4 unification/proton-decay ops in `_YUKAWA_OP_TO_VIOLATION`.
- **[HIGH] `L184-197, L292` — Artificial $45_H$ $U(1)_Y$ VEV injection & inverted `morphism_kind`:**
  Injects `adjoint_45_vevs=[u1_y_45]` (single-step $SO(10)\to\text{SM}$, inconsistent with two-stage PS/LR unification) and labels UV-to-IR Higgs breaking as `"IR_SYMMETRY_ENHANCEMENT"`.
- **[HIGH] `L703, L975-987` — `BridgeMorphism` hash mismatch after post-hash mutation:**
  Mutates `rg_bridge_payload["source_hash"] = h_uv` *after* computing `rt.bridge_hash`, making `rt.bridge_hash != h_rg`.
- **[HIGH] `L511-577` — Global `self.hp` mutation & silent physical-hypothesis switching on repair:**
  Repairs mutate `self.hp` globally across all 16 configs, and silently flip `TypeI -> TypeI+II`, `M1 <-> M3`, or `IO -> NO`. Also gates `enforce_leptogenesis=True` without any $\eta_B$ term in the optimizer loss.
- **[MEDIUM] `L97-102, L125-130, L299, L654-656, L902-903`:** Broad `except Exception` swallows checkpoint integrity failures silently; `GUTYukawaBoundaryExport.content_hash()` excludes `v_ew_gev` and `M_nu_light_ev`; `_rat_ast` duplicated across 4 files.

### 3.4 `src/intertwiner/spin10_unification_proton.py` (1,055 lines)
**Strengths:** Exact rational Machacek–Vaughn 1/2-loop gauge $\beta$-systems for SM/PS/LR, exact 1-loop Weinberg–Hall $\overline{\text{MS}}$ matching shifts $-\Delta C_2/(12\pi)$, exact intermediate anomalous dimensions $\gamma_{\text{int}}$, exact $\hbar$ in GeV$\cdot$yr.

- **[CRITICAL] `L620-636` — Factor-of-4 error in proton decay width $\Gamma(p \to e^+ \pi^0)$:**
  Applies an extra `0.5` in `c_SR = 0.5*(1+|V_ud|^2)/r_X^2` and `c_SL = 0.5/r_X^2 + 0.5/r_X'^2` alongside `kin = m_p / (32*pi)`, omitting the Fierz factor of $2$ converting vector currents to scalar lattice operators ($W_0$). Overestimates $\tau(p \to e^+ \pi^0)$ by **4×**: for `PS_422`, reports $2.73\times 10^{35}$ yr (`BEYOND_HYPER_K_20YR`) instead of the true **$6.83\times 10^{34}$ yr (`TESTABLE_BY_HYPER_K_10YR`)**, and falsely passes Super-K for excluded models!
- **[CRITICAL] `L587-588` — Swapped $U(1)_Y$ anomalous dimensions between `A_SL` and `A_SR`:**
  Assigns `23/20` to `gamma_sm_SL` `(e, d^c)` and `11/20` to `gamma_sm_SR` `(e^c, d)`. Exact Abbott–Wise (1980) values are **`23/20` for `SR` (`e^c, d`)** and **`11/20` for `SL` (`e, d^c`)**.
- **[CRITICAL] `L204-221, L726-757, L816-886` — Physically inconsistent intermediate-stage Yukawa/scalar/$M_R$ RGEs above $M_I$:**
  Uses 1-Higgs-doublet SM Yukawa self-interactions (`1.5 Hu - 1.5 Hd + T`) instead of 2HDM bidoublet $\Phi(1,2,2)$ RGEs; omits $(15,2,2)\subset \overline{126}_H$ from `PS_422` gauge beta functions despite Yukawa fits requiring it; evolves $M_R$ above $M_I$ with SM-singlet RGE despite $SU(2)_R\times U(1)_{B-L}$ gauge charges; freezes $\lambda$ above $M_I$; never evolves Type-II $M_L$.
- **[HIGH] `L611-625, L884-886`:** Ignores $U_e$ and right-handed flavor rotations ($V_u, V_d, V_e$) in proton decay (invalid when $Y_{120}\neq 0$), omits $p \to K^+\bar{\nu}$ and updated Yoo et al. (2022) $W_0 = 0.151(26)\text{ GeV}^2$; `run_two_stage_coupled_gut_to_ir_rg` calls `extract_low_energy_observables` which drops `ordering="IO"`.
- **[MEDIUM] `L394-527, L593-606, L906-909`:** Omits 2-loop Yukawa contributions to gauge unification ($\tau_p$ sensitivity $1.5\text{–}4\times$); omits `threshold_shifts_gut` when recomputing `a_inv_gut_int` in proton decay; potential division by zero if $b_a = 0$; `_rat_ast_safe` silently returns `Rat(0)` on `NaN`/`Inf`.

### 3.5 `src/intertwiner/spin10_leptogenesis_cosmo.py` (915 lines)
**Strengths:** Exact Weyl-to-Dirac mass-basis rotation via Takagi factorization, exact Covi–Roulet–Vissani / Davidson–Nardi–Nir flavored CP asymmetries $\epsilon_{i,\alpha}$ (verified flavor sum rule & EFT limit), exact rational 2-flavor and 3-flavor spectator matrices $C_\ell, C_\phi$, exact Boltzmann rates $D(z), W_{ID}(z)$, accurate DESI DR2 / Planck / KamLAND-Zen / LEGEND thresholds.

- **[CRITICAL] `L352` — Boltzmann ODE weak-washout cutoff `z_max = 55.0` flips the sign of $\eta_B$:**
  At $K \ll 1$, $N_1$ decays around $z_{\text{decay}} \sim 1/\sqrt{K}$. Stopping at $z_{\max} = 55$ terminates mid-decay: empirically at $K = 10^{-3}$, `thermal` gives $\kappa = +0.761$ (24% low) and `zero` gives **$\kappa = -5.61\times 10^{-4}$ (wrong sign!)**. Fix: `z_max = max(55.0, 20.0 + 6.0 * math.log1p(K_tot), 12.0 / math.sqrt(max(K_tot, 1e-8)))`.
- **[CRITICAL] `L290-296` — Unhandled `OverflowError` crash & wrong $O(K)$ scaling in `_bdp_efficiency_analytic`:**
  For `initial_abundance="zero"`, `math.exp(0.5 * math.pi * K_pos / 4.0)` overflows at $K \gtrsim 1807$ (rewrite as `exp(-pi*K/4) - exp(-3*pi*K/8)`), and `kap_plus + kap_minus` scales as $O(K)$ instead of $O(K^2)$ ($117\times$ too high at $K = 0.01$).
- **[HIGH] `L509-525` — Wrong flavor projection in $N_2$-dominated leptogenesis & skipped quasi-degenerate $N_2$:**
  Projects $N_1$ washout into `reg_2` (the $M_2$ regime) instead of decohering $N_2$'s asymmetry into the $M_1$ flavor basis, erroneously wiping out the flavor-protected orthogonal direction in Spin(10) $N_2$ leptogenesis; skips $N_2$ completely when $M_2 < 3 M_1$ (including resonant regime).
- **[HIGH] `L94-95, L159-255, L437-549, L585-589`:** Omits Type-II $\Delta_L$ triplet contributions to $\epsilon_{1,\alpha}$ when `M_L_gev != 0`, omits $\Delta L = 1, 2$ scatterings, sets `C_PHI_1FLAV = 0`, evaluates $\epsilon_{1,\alpha}$ at $\mu \approx M_3$ instead of $\mu = M_1$, and trusts `rg_result.final_observables["m_nu_ev"]` without checking NO/IO ordering.
- **[MEDIUM] `L375, L409-412, L668-673`:** Crank–Nicolson is not L-stable for stiff transients; unused `du`; `_rat_ast_bounded` silently returns `Rat(0)` on `NaN`/`Inf`.

---

## Group 4: Renormalization Group (RG) Engine (3 Files)

### 4.1 `src/intertwiner/rg_beta_generator.py` (838 lines)
**Strengths:** Genuine first-principles Bourbaki group-invariant derivation of exact rational Machacek–Vaughn 1-loop $b_a$ and 2-loop $B_{ab}$ matrices across all simple Lie algebras, exact recursive Leibniz jet prolongation.

- **[HIGH] `L835-836` (and `tests/test_full_stack_integration.py:232`) — Arithmetic bug in Banks–Zaks self-test (causes live `pytest` failure):**
  For $SU(3), N_f = 16$ Dirac flavors: $b_0 = -1/3$, $B_{00} = -102 + \frac{38}{3}\cdot 16 = \mathbf{302/3} \implies a^* = \mathbf{1/302}$. The code's Machacek–Vaughn engine computes `1/302` correctly, but both `L835-836` and `test_full_stack_integration.py:232` assert `1/326`!
- **[HIGH] `L274-276, L343-443` — Missing Yukawa $-C_{ak} Y_k^2$ terms in 2-loop gauge $\beta$-functions:**
  Claims "exact 2-loop Machacek-Vaughn" on scalar-containing models (SM with Higgs) and fixed-point search without Yukawa contributions; must be explicitly documented as pure-gauge/zero-Yukawa 2-loop running.
- **[HIGH] `L352-357, L414-418, L588-671` — $U(1)$ kinetic mixing detected but ignored during integration:**
  When `has_kinetic_mixing == True`, `simulate_rg_trajectories` silently integrates invalid diagonal equations instead of evolving the upper-triangular gauge-coupling matrix $G$ (or raising).
- **[HIGH] `L624` — Undefined name `Any` (`ruff F821`):**
  `Any` is not imported (masked only by `from __future__ import annotations`).
- **[MEDIUM] `L105-110, L220, L367-387, L449-484, L630-647`:** `dual_coxeter_number("B", 1)` returns `1` (should be `2`); `real_scalar` allows nonzero $U(1)$ charges; `g_star_approx` forgets $1/\sqrt{k_\alpha}$ for $U(1)$s; `find_exact_2loop_fixed_points` omits Jacobian stability analysis; `solve_ivp` never checks `sol.success` or reports Landau poles; `raw_gauge_couplings_g` silently clamps $a_i < 0$ to `0.0`; missing `MatterMultiplet` shape/dimension checks.
- **[LOW] `L26, L654`:** Unused import `simple_algebra_dim`; negative `jet_order` unchecked.

### 4.2 `src/intertwiner/rg_gauge_yukawa.py` (861 lines)
**Strengths:** Verified 100% exact 1-loop gauge/Yukawa/$\lambda$/$M_R$, 2-loop gauge (including $\nu_R$ traces), 2-loop $\beta_\lambda^{(2)}$ (Buttazzo et al.), and 2-loop Yukawa gauge/quartic/trace/$g^4$ coefficients.

- **[CRITICAL] `L194-195` — Wrong transpose placement in 1-loop Weinberg operator $\beta_{W_\nu}^{(1)}$:**
  Code has `- 1.5 * (He.T @ Wnu + Wnu @ He) + 0.5 * (Hnu.T @ Wnu + Wnu @ Hnu)`. In the module's Weyl $L$-$R$ convention ($W_\nu \to U_L^T W_\nu U_L$, $H_f \to U_L^T H_f U_L^*$), this **violates $U(3)_L$ flavor covariance by `2.02e-01` (20%)**! Must be `- 1.5 * (He @ Wnu + Wnu @ He.T) + 0.5 * (Hnu @ Wnu + Wnu @ Hnu.T)`.
- **[CRITICAL] `L248, L261, L274, L287` — Swapped non-commuting 2-loop Yukawa matrix products across all 4 sectors:**
  Code has `1.5*Hu2 - HuHd - 0.25*HdHu + 2.75*Hd2` (and cyclic analogs for $Y_d, Y_e, Y_\nu$). Proven via exact Machacek–Vaughn (1984, Eq. 4.3) contraction and Hermitian conjugation of Luo–Xiao (2003, Eq. 7) that $L$-$R$ convention requires **`1.5*Hu2 - 0.25*HuHd - HdHu + 2.75*Hd2`**. Corrupts 2-loop CKM/PMNS and CP-violation evolution by $\frac{3}{4}[H_d, H_u]$.
- **[CRITICAL] `L332-342` — Wrong 2-loop heavy RHN Majorana mass $\beta_{M_R}^{(2)}$:**
  (1) `-(17/20) g_1^2` puts quark hypercharge (`17`) into an SM-singlet neutrino anomalous dimension (must be `(3/4) g_1^2` to satisfy $C_1(L)/C_2(L) = 1/5$ with `(15/4) g_2^2`); (2) `-0.5*(Rnu@Rnu) - 1.5*(Ynu^\dagger He Ynu)` contradicts exact Machacek–Vaughn Eq. 3.8 ($-\frac{1}{4} R_\nu^2 - \frac{1}{4} Y_\nu^\dagger H_e Y_\nu$); (3) omits 1PI Higgs-crossing term $\propto R_\nu^T M_R R_\nu$.
- **[CRITICAL] `L606-608, L689, L729` — Type-II seesaw $M_L$ is never RG-evolved:**
  Initializes $W_\nu(M_{\text{GUT}}) = 0$ and adds un-evolved `boundary.M_L_gev` directly at $M_Z$, missing ~20–40% running and flavor rotation. Initialize $W_\nu(M_{\text{GUT}}) = -M_L / v^2$ (for $M_\Delta \gtrsim M_{\text{GUT}}$).
- **[CRITICAL] `L95, L101, L109, L123` — `takagi_factorization` silently fails on small-norm matrices ($\|M\| \ll 1$):**
  Hardcoded `max(..., 1.0)` floor treats $10^{-11}$ GeV neutrino mass matrices as degenerate and passes the reconstruction guard with **14% relative error**.
- **[HIGH] `L519-539, L614, L697-703, L722-725`:** Uses raw SVD instead of Takagi on `M_nu_ev`; degenerate RHN decoupling misses remaining degenerate states if rootfinder lands slightly below threshold (`t_th < log(M_R2)`); `solve_ivp` `sol.success` never checked.
- **[MEDIUM] `L24, L116, L354, L365-370, L419, L461, L542-574, L799-807`:** `W.real + 0.37*W.imag` accidental degeneracy risk; 1-loop-only $W_\nu$ under `loop_order=2`; undocumented 2-component Weyl convention (Test 3 flips $\delta_{\text{CKM}}$ sign); unchecked `m_heavy == 0`; fragile `.view(np.float64)` requires C-contiguous `complex128`; fixed-step RK4 fallback vs `"adaptive RK4"` docstring.

### 4.3 `src/intertwiner/rg_gauge_yukawa_blackboard.py` (896 lines)
**Strengths:** Exact 1/2-loop single-generation loop-coupling `ExprAST` bundle, exact analytical matrix chain-rule derivatives for flavor traces and Jarlskog determinant $\operatorname{Im}\frac{1}{3}\operatorname{Tr}([H_u, H_d]^3)$.

- **[CRITICAL] `L359-361, L504-550, L565, L579-588` — Unscored $(g_1, g_2, g_3, \lambda)(M_Z)$ & unphysical unified SM default:**
  `score_mz_observables` completely ignores `g1_mz, g2_mz, g3_mz` and $\lambda(M_Z)$, while `verify_gut_boundary_at_mz` defaults to unified `g_gut = (0.525, 0.525, 0.525)` with pure SM running (landing at $g_3(M_Z) \approx 0.95$, 20% too low) and never exposes `intermediate_chain`.
- **[CRITICAL] `L289-303, L451-453, L594` — Inherits un-evolved Type-II $M_L$** (and omits `M_L` from `sum_mnu_sq_ev2`).
- **[HIGH] `L459, L461-466, L606, L638-656`:** Uses raw SVD instead of Takagi on `M_nu_ev`; `coupled_rg_neutrino_ordering_sign` gate is **tautological** (true by construction of the `[1,2,0]` sorting permutation!); Landau-pole blow-up crashes `_rat_ast_bounded` with `ValueError` despite `math.isfinite(chi2_mz)` guard.
- **[HIGH] `L82-184, L419-502` — Severe DRY duplication:** Copies `extract_low_energy_observables` from `rg_gauge_yukawa.py` and re-implements all 1/2-loop beta formulas manually.
- **[MEDIUM] `L226-228, L307-343, L352-366, L712-741`:** Undocumented rank-1 closure assumption for `loop_traces`; discontinuous `a_nu` concatenated across RHN thresholds in `jet_samples`; Antusch–Maurer (2013) $M_Z$ table misattributed to `"PDG 2024/2026"`; `refine_gut_targets_from_ir` has damping bias and strips `ckm_J` sign via `abs(...)`.

---

## Group 5: GAP Lie Algebra & SLA Branching/Chain Verifiers (3 Files)

### 5.1 `src/intertwiner/gap_lie_verifier.py` (764 lines)
**Strengths:** Exact Jacobiator, exact $\mathbb{Q}$-congruence Sylvester inertia (`exact_symmetric_inertia`), exact reductivity & compact real-form criteria, exact $\mathfrak{so}(p,q)$ Killing signature, clean file-backed GAP I/O (`SetPrintFormattingStatus(out, false)`).

- **[CRITICAL] `L284-316, L384-391, L400, L481-482` — `SemiSimpleType(S)` non-split `"fail"` silently matches pure-$U(1)$:**
  On non-split rational real forms, GAP's `SemiSimpleType(S)` can return `fail` (or time out building splitting fields), and `canonicalize_cartan_spec("fail")` silently returns `((), 0)` instead of raising `ValueError`.
- **[HIGH] `L272-316` — `canonicalize_cartan_spec` misclassifies $U(n)$ ($n \ge 2$) as abelian & silently drops garbage/exponents:**
  `"U(2)"` $\to$ `((), 2)` (dropping $A_1$!), `"U(1)^2"` $\to$ `((), 1)`, `"A1^3"` $\to$ `(("A1",), 0)`, invalid ranks `A0, E5, F3, G1` accepted, and arbitrary strings like `"invalid"` return `((), 0)`.
- **[HIGH] `L112-127, L643-652`:** Duplicate `generator_names` silently inject phantom central $U(1)$ generators; `lorentzian_clifford` policy compares subgroup inertia against parent `clifford_signature` even when `compare_against == "subgroup_cartan"`; undocumented rational-only restriction prevents Gell-Mann $\mathfrak{su}(3)$ ($\sqrt{3}/2$).
- **[MEDIUM] `L74-89, L191-252, L356, L453-454, L527-532`:** `_ARROW_KEY_RE` rejects `-` in position 2 (`"E+,E-->H"`); `_LATEX_KEY_RE` mis-splits multi-char indices; `exact_symmetric_inertia` does not validate matrix symmetry; `escaped_path` does not escape `\n`/`\r`; uncaught `JSONDecodeError`/`RuntimeError`; claims `"KILLING_FORM_SIGNATURE"` in `checked_axioms` even when unchecked under `reductive_any`.

### 5.2 `src/intertwiner/gap_sla_branching.py` (980 lines)
**Strengths:** Exact fundamental-weight Gram matrix $G = D B_{\text{norm}}^{-1} D$, exact Bourbaki Dynkin index $T(\lambda)$, exact Okubo/Banks–Georgi $SU(N)$ cubic anomaly $A(\lambda)$, exact SLA 4-argument `Branching(L, K, cc, hw)` $U(1)$ charge tracking.

- **[CRITICAL] `L430-435` — `ProjectionMatrix(L, K)` orientation bug for equal-rank subalgebras:**
  Checks only `Length(P_raw) <> rk_K`, which is always false when `rk_K == rk_L` (e.g., Pati–Salam $D_5 \supset A_3 \oplus A_1 \oplus A_1$, $E_8 \supset E_6 \oplus A_2$). Lacks the `P_coroot` orientation check present in `gap_sla_chain.py:318-328`.
- **[CRITICAL] `L384-415` — `sla_database` blindly selects `matches[1]` ignoring `expected_embedding_indices`:**
  Non-conjugate embeddings of the same Cartan type (distinct Dynkin indices or non-maximal subalgebras) are never disambiguated.
- **[CRITICAL] `L647-720, L807-811` — Independent per-rule $U(1)$ scaling allows contradictory charges to `PASS`:**
  Each `ReductiveBranchingRule` solves for its own rational scale $s \in \mathbb{Q}^\times$, so assigning $+Y$ to $\bar{\mathbf{5}}$ and $-Y$ to $\mathbf{10}$ falsely passes!
- **[CRITICAL] `L197-198, L664, L695, L799, L944` — Arbitrary factor ordering & unhandled $D_5$ spinor outer automorphism:**
  `flat_dynkin` and `dynkin_embedding_indices` depend on GAP's internal factor order; $D_5$ spinor nodes `{4,5}` can swap under GAP's `CartanType` (directly evidenced by `gap_sla_branching.py:944` using `[0,0,0,0,1]` vs `gap_sla_chain.py:1185` using `[0,0,0,1,0]` for the same $E_6 \to D_5 \oplus U(1)_\psi$ $\mathbf{27}$ branching!).
- **[HIGH] `L244-249, L269-282` — Witten $\mathbb{Z}_2$ global anomaly completely missed for $B_2 \cong Sp(4)$ (and $B_1$); cubic anomaly missed for $D_3 \cong A_3$:**
  GAP's `CartanType` returns `["B", 2]`, not `["C", 2]`, so every $Sp(4)$ factor skips the Witten check and reports `all_global_vanish = True`.
- **[HIGH] `L342-343, L357-370, L386, L503-504, L726-865`:** `regular_levi` omits `SetCartanSubalgebra(K, ...)` (violating SLA's precondition $H_K \subseteq H_L$); GAP script code injection via unsanitized `parent_family`/`target_semisimple_factors`/newlines in `out_json_path`; declared anomaly fields on `CosetAlgebraicSpec` are ignored (empty `chiral_spectrum` falsely claims anomaly axioms passed!); `hw_b` silently truncated if `len(hw_b) > parent_rank`.
- **[MEDIUM] `L51, L56, L567-606, L657-707`:** Zero/negative multiplicities break `Counter` diffing; no caching; missing `sla` package raises uncaught `RuntimeError`.

### 5.3 `src/intertwiner/gap_sla_chain.py` (1,339 lines)
**Strengths:** Exact UV coroot metric $G_{\text{coroot}} = G_{\text{weight}}^{-1}$, exact $U(1)$ GUT normalization $k_\alpha = 2(Q_\alpha, Q_\alpha)_{G_{\text{coroot}}}$ ($k_\psi=24, k_\chi=40, k_Y=5/3$), exact rational Gram–Schmidt preserving $q = P_{U(1)}\lambda$, and `P_coroot` orientation check.

- **[CRITICAL] `L268-300, L675-772, L1040-1045, L1185` — Inherits `sla_database` `matches[1]`, per-rule $U(1)$ scaling, $D_5$ spinor outer-automorphism fragility, and $B_2/D_3$ anomaly omissions** via ~90% copy-paste from `gap_sla_branching.py`.
- **[HIGH] `L1018-1035` — Mathematically false invariant (`PROJECTED_HIGHEST_WEIGHT_MISSING`):**
  Asserts that whenever $P_{\text{total}}\lambda_0$ is dominant for $K$, it must appear as a $K$-highest weight. **Disproved by counterexample:** $A_2 \supset s_1(\text{principal } A_1)$ ($P=[0,2]$) on $\mathbf{10}=[3,0]$ branches to $\mathbf{7}\oplus\mathbf{3}$ (highest weights $[6],[2]$), yet $P\lambda_0 = [0]$ is dominant and an interior weight, falsely failing valid non-Levi/Weyl-conjugated embeddings.
- **[HIGH] `L231-232, L245-258, L271, L319-328, L460-490` — GAP script code injection & missing `SetCartanSubalgebra(K, ...)`:**
  `run_gap_sla_step` interpolates unvalidated `parent_family` directly into GAP source; without `SetCartanSubalgebra(K, ...)`, `Coefficients(h_basis_L, hk)` can return `fail` and silently bypass `P_coroot`.
- **[HIGH] ~90% code duplication with `gap_sla_branching.py`** (directly caused the equal-rank orientation fix to drift).
- **[MEDIUM] `L48, L57, L553-568, L675-772, L782, L800-835, L958-996, L1118-1125`:** Empty `steps=[]` vacuously returns `PASS`; `step_results_override` emits `verifier_engine="GAP", verdict="PASS"` with no provenance flag; `orthogonalize_multi_u1=False` still hard-fails `U1_NOT_ORTHOGONAL_IN_UV_KILLING_METRIC`; `ChainStageReport` omits cumulative non-abelian Dynkin embedding indices $j_a$; duplicate `u1_labels` silently overwrite `gut_norms`; exponential $2^t$ scale search for multi-$U(1)$.

---

## Group 6: Jet-SINDy / AI Poincaré & Lean 4 Formalization (3 Files)

### 6.1 `src/intertwiner/jet_sindy_poincare.py` (1,267 lines)
*(Note: implements AI Poincaré + autonomous polynomial ODE SINDy on $J^1$, NOT relativistic Poincaré/Lorentz invariance or PDE Noether currents.)*
**Strengths:** Exact Lie bracket $[E_{k,p}, F]$ and $[L_a, L_b]$ formulas, clean residual AI Poincaré denoiser, variance-normalized idea for multi-scale flows.

- **[CRITICAL] `L601-612` — `discover_unnamed_invariants` destroys all single-monomial invariants:**
  Filters `col_std > 1e-12` (deleting exact conserved single monomials) and divides `D_raw / col_std`, which inflates a near-conserved monomial $\phi_p = c + \epsilon(t)$ to $O(1)$ singular value (`D_raw/col_std ~ \dot\epsilon/\epsilon ~ O(1)`), ejecting it from the nullspace! Normalize by RMS of $\nabla\phi_p$ (or RMS of $\phi_p$), not `std(Phi)`.
- **[CRITICAL] `L903` — Koopman EDMD sign flip on backward-time flows + `NaN` on negative real eigenvalues:**
  `np.log(mu_k) / abs(dt_mean)` flips the sign of every continuous-time Koopman eigenvalue on backward-time trajectories (e.g., UV$\to$IR RG flows where `dt_mean < 0`), and `np.log` on a real negative float returns `NaN` instead of `np.log(complex(mu_k))`. Also ignores non-uniform $\Delta t$ and squares $\kappa(\Psi_0)$ via normal equations.
- **[CRITICAL] `L973-979` — Mathematically broken pure-NumPy Betti $\beta_1$ fallback:**
  `max(0, edges - V + beta_0 - triangles)` computes $\beta_1 - \beta_2$ (a lower bound, contradicting both docstring and comment) and collapses to **`0`** on dense Vietoris–Rips cliques even for clean $S^1$ or $T^2$.
- **[HIGH] `L101-137, L248-258, L511-555, L614, L638-683, L709-821`:**
  - Discards all higher-order jet derivatives $x^{(r)}$ ($r \ge 2$) despite reporting `jet_order >= 2`.
  - STLSQ (`fit_jet_sindy`) forms normal equations, fails to zero `w` when all entries fall below threshold (`L534-535` breaks early returning dense unthresholded `w`!), amplifies roundoff noise on conserved coordinates $\dot{x}_i \approx 0$, and PySINDy branch destroys sparsity via dense re-projection.
  - `float_to_rational_safe` silently falls back to unconstrained `limit_denominator(10**6)` on `ValueError`, and reported residuals (`residual_l2`, `max_drift_dh_dt`, `commutator_residual_inf`) are measured on floats *before* rational snapping.
  - `svd(..., full_matrices=False)` truncates the right nullspace when $M < P$; `is_hilbert_weyl_basis` only checks polynomial vs Laurent; fixed `tol=1e-7` in `rref_sparsify` fails across multi-scale variables; `[L, F] = 0` uses pointwise trajectory SVD instead of exact polynomial coefficient matching and fails to separate trivial flow symmetry $L = F$; abelian `structure_constants = {}` is falsy downstream.
- **[MEDIUM] `L106-128, L175, L329-460, L827-861, L1045`:** AI Poincaré overfitting on 80-point single trajectories, hard/soft plateau mismatch, `max_invariants` truncation by neural estimate, global RNG mutation, unused `sympy`.

### 6.2 `src/intertwiner/lean4_sindy_conservation.py` (615 lines)
**Strengths:** Genuine zero-Mathlib in-kernel formal partial differentiation `PExpr.deriv` and Lie derivative `PExpr.lieDeriv`, compiling cleanly on Lean 4.35.0 with zero `sorry`/`axiom`/`native_decide`.

- **[CRITICAL — SECURITY & PROOF FORGERY] `L363` — Arbitrary Lean 4 code injection / OS RCE:**
  Interpolates raw unsanitized `gen.name` into `-- Symmetry generator {gen.name}`. A newline payload (`L1\n#eval IO.Process.run ...` or forged `#print axioms` output) achieves arbitrary OS command execution or spoofs `FORMALLY_PROVEN`! Use `safe_g` (strict `[A-Za-z0-9_]` whitelist).
- **[CRITICAL — FORMAL SOUNDNESS] `L47-105, L203-204, L313-349, L354-356, L383`:**
  1. **Formal scope overstatement:** Proves only algebraic cancellation of syntactic `PExpr.deriv` over `Int`, not analytic ODE conservation (`Real`, `HasDerivAt`, chain rule, non-vanishing denominator along trajectories). Scope certificate labels explicitly.
  2. **Vacuous proofs:** `bn.pexpr_src == "PExpr.c 0"` only checks syntax; an algebraically zero denominator like `(x - x)^{-1}` passes `quot_conservation_of_norm` vacuously for ANY numerator and vector field! Trivial constant invariants (`h = c` or `x - x`) also pass as `FORMALLY_PROVEN`. Add Lean obligations `den.norm != []` and `∃ k, (h.deriv k).norm != []`.
  3. **Silent partial verification:** Non-Laurent invariants (`L314`) and non-polynomial symmetries (`L355`) are silently skipped (`continue`), yet the entire artifact is still promoted to `FORMALLY_PROVEN`!
- **[CRITICAL — INTEGRATION] `L402-415, L436-441, L478-486` — Ad-hoc `vector_field_ast` schema & hash mismatch:**
  Injects `vector_field_ast` outside `DynamicalInvariantSpec` (stripped by Pydantic `model_validate`), causing `canonical_payload_hash` to diverge from `JetDiscoveryArtifacts.canonical_hash`.
- **[HIGH] `L237-242, L267-279, L357, L448-456`:** Missing `gen.vector_field_ast.keys()` in phase-symbol collection silently drops coordinates; identifier sanitization collisions (`"x-1"` vs `"x_1"` $\to$ `"v_x_1"`) shadow binders and collapse distinct variables in Lean theorems; fragile string split on `"open PhysicsBlackboard"`.
- **[MEDIUM] `L137-143, L358-364, L475`:** `verify_sindy_discovery` defaults to `require_symbolic_pass=False`; unbounded exponent unrolling in `_p_pow_clean` (OOM DoS); `D_L > 0` not certified; 4 unused imports.

### 6.3 `src/intertwiner/lean4_verifier_plugin.py` (1,081 lines)
**Strengths:** Genuine zero-Mathlib reflective polynomial prover (`PExpr.norm_sound`, verified clean on Lean 4.35.0), strict allowlist `#print axioms` auditor catching `sorryAx` / `Lean.ofReduceBool` / `Lean.trustCompiler` even on exit code 0, no mock/fake fallback when `lean` is absent, clean temp dir & timeout handling.

- **[CRITICAL — FORMAL SOUNDNESS] `L456-502, L536-593, L766-779` — Tautological `FORMALLY_PROVEN` certification:**
  - `ALGEBRAIC_SPEC`: defaults missing anomaly keys to `0` and proves `(0 : Int) = 0`, `(0 : Nat) % 2 = 0`, and `p == canonicalize(p)` — never computing anomalies or verifying Lie/Clifford invariance!
  - Base `DYNAMICAL_INVARIANT`: proves only `inv.expr == canonicalize_ast(inv.expr)`, certifying **completely false non-conserved polynomials** as `FORMALLY_PROVEN`!
  - `BRIDGE_MORPHISM`: proves only `ast == canonicalize(ast)` for polynomial dictionary entries and ignores non-polynomial `validity_constraints`.
- **[HIGH — FORMAL SOUNDNESS] `L213-232, L504-534` — CSR `DISCRETE_COMPLEX` missing shape/bounds/field checks:**
  `matB.getD p.1 []` silently treats out-of-bounds column indices as zero rows; mixed `(Z, GF2)` boundary pairs silently downgrade to mod-2 instead of failing; empty `matA` vacuously passes.
- **[HIGH] `L275-276, L384-432, L595-610, L739` — Empty bundle passes vacuously, public `theorem_name` injection, variable-shadowing collision:**
  `compile_expr_identities_bundle([])` passes with `ok == True`; `emit_lean_expr_identity_obligation` does not sanitize `theorem_name`; `_safe_lean_var` maps `"x-1"` and `"x_1"` to the same binder, collapsing distinct variables to diagonal equality!
- **[HIGH] `L251-264, L378-379, L704-718, L814`:** $O(\dim^5)$ kernel `by decide` in `checkLieJacobi` hits `maxHeartbeats` on $SO(10)$; unbounded exponent unrolling (OOM DoS); `lake env lean` timeout can orphan child `lean` process (needs `start_new_session=True` + process-group kill); uncaught `ValueError`/`ValidationError` in `verify_artifact`.
- **[MEDIUM] `L471, L480, L739, L930-949, L968-970`:** `enqueue_lean4_promotions` SQL omits `'BRIDGE_MORPHISM'`; warnings ignored in `ok`; `auto_promote_to_lean4` silently drops `TIMEOUT`/`UNDECIDED`; negative `q_val`/`witten` produce raw Lean syntax errors.
- **[LOW] `L12, L19, L39, L278-279`:** Unused `FORBIDDEN_AXIOMS`, dead `_fmt_int_lean`, 3 unused imports.

---

## Group 7: Equivariant Simplicial/Tanner GNN & Training Generators (4 Files)

### 7.1 `src/intertwiner/equivariant_simplicial_gnn.py` (1,008 lines)
**Strengths:** Exact $\partial_1\partial_2 = 0$ over $\mathbb{Z}$ and $H_X H_Z^T = 0 \pmod 2$, exact toric logical operators, exact $SU(2)$ unit-quaternion algebra and Wilson action, exact local $SU(2)$ gauge & edge-orientation equivariance in `GaugeEquivariantSimplicialLayer`, exact permutation & $\mathbb{Z}_2$-coset equivariance in `EquivariantTannerNeuralBP` (odd `tanh`/`atanh`, zero bias).

- **[CRITICAL] `L808-844` — Fabricated unphysical RG scale in `run_qec_tanner_rg_experiment`:**
  Sweeps physical error rate `p_err` at **fixed** lattice size $L$ while setting `t_vals.append(math.log(L) + 0.1 * idx_p)` and differentiating $dK/dt$ as RG $\beta$-functions for SINDy. Real-space RG requires comparing couplings across scales $L \to bL$ at fixed bare $p$.
- **[CRITICAL] `L703-741` — Inverted Yang-Mills $\beta$-function sign & uncoupled `t_log_mu` in `run_su2_simplicial_rg_experiment`:**
  Stout smearing increases $\langle P\rangle \to 1$ so `a_plaq` **decreases**, while `t_log_mu = -0.05 * step` decreases (UV $\to$ IR), yielding $da/d\log\mu > 0$ (IR-free — **opposite sign** of confining/asymptotically free Yang-Mills!). Furthermore, `t_log_mu` ignores `flow_dt`.
- **[HIGH] `L398-408` — Checkerboard Metropolis detailed-balance violation for odd $L$:**
  No `L % 2 == 0` guard; for odd $L$, `e_h(x, 0)` and `e_h(x, L-1)` share plaquette `f(x, L-1)` yet share `(x+y)%2` parity and update simultaneously.
- **[HIGH] `L110-155` — 1-WL orientation blindness & regular-complex hash collisions:**
  Drops all $\pm 1$ orientations in `d1, d2`, so $4\times 4$ torus, $2\times 8$ torus, $4\times 4$ Klein bottle, and disjoint tori receive identical `canonical_graph_hash`.
- **[MEDIUM] `L21-82, L438-480, L537-604, L635-655, L725-759`:** `GaugeEquivariantSimplicialLayer` never uses `d1_z`/`d2_z`/Hodge Laplacians (hardcoded 2D square grids); `EquivariantTannerNeuralBP` rebuilds CSR edges in Python on every `forward()` and hardcodes `float64`; `SparseMatrixCSR` declares `"Q"` but stores `int`, lacks bounds checks, and silently downgrades mixed `("Z", "GF2")` to mod-2; `batch_size=1` produces `NaN` std; boundary finite differences are 1st-order despite 2nd-order docstring.
- **[LOW] `L225-229, L315-322, L689, L804, L967`:** `quat_exp_imag` backward `0/0` risk inside `torch.where`; missing `.eval()`; `L=2` rectangle wraps torus; no MC acceptance/autocorrelation diagnostics.

### 7.2 `src/intertwiner/training_generators_base.py` (648 lines)
**Strengths:** Safe `torch.load(..., weights_only=True)`, crash-safe atomic writes, deterministic little-endian SHA-256 `hash_state_dict`, `FOR UPDATE SKIP LOCKED` claiming.

- **[HIGH] `L56-84` — Curriculum stage-skipping cascade bug:**
  `CurriculumState.update` checks global cumulative `steps_completed >= 10 * (stage + 1)` without resetting `ema_pass_rate` on promotion, causing consecutive-step cascades `0 -> 1 -> 2 -> 3 -> 4`.
- **[MEDIUM] `L144-287, L309-484`:**
  - `claim_feedback_from_postgres` marks rows `consumed_by_training = TRUE` *before* training succeeds (lost on crash; no lease/ack).
  - `hash_state_dict` crashes on `bfloat16` (`t.numpy()` unsupported).
  - `ContentAddressedCheckpointStore` lacks path-traversal validation on `model_family` and `checkpoint_hash`, lets `meta.json` go stale when identical weights update `latest_*.json`, and doesn't cross-check `meta` vs `bundle` fields on load.
  - `CounterexampleReplayBuffer` lacks `math.isfinite(priority)` check, samples with replacement, and has no persistence.
- **[LOW] `L53-54, L343, L565-597`:** `mix_batch` returns `batch_size + 1` when `positive_replay_ratio == 1.0`; docstring typo; no train/val/test holdout contract.

### 7.3 `src/intertwiner/gnn_training_generator.py` (1,198 lines)
**Strengths:** Exact 4D 2-loop $SU(2)$ coefficients ($b_0, B_0$), exact $\mathbb{F}_2$ RREF & CSS logical-$Z$ quotient basis, exact rotated surface & Tillich–Zémor HGP qLDPC codes (`[[34,4,3]]`, `[[58,16,3]]`), exact Tanner coset loss signs.

- **[CRITICAL] `L39-158, L236-286` — 2D lattice gauge physics vs 4D continuum RG target contradiction:**
  Simulates **2D** pure $SU(2)$ Wilson theory (exact area law $a_{\text{coarse}} \approx 4 a_{\text{fine}}$) and enforces the **2D** relation $\langle W_{2\times 1}\rangle = \langle P\rangle^2$, while supervising coarse plaquettes against **4D** logarithmic 2-loop Machacek–Vaughn RG targets (where $a_{\text{coarse}}$ grows only ~10% and area-law factorization is false)!
- **[HIGH] `L689-752` — Biased importance sampling & non-localized clusters:**
  Mutates zero-weight errors without updating `P_prop`, tempers weights by `^0.35`, mixes 50% unweighted clusters (`w=1`), and samples cluster qubits uniformly across all `n` qubits (not localized near checks, contradicting docstrings).
- **[HIGH] `L915-921` — Exponential gradient vanishing in `loss_coset` on dense RREF logicals:**
  `torch.prod(tanh(L_v/2))` over RREF logical operators of weight $O(n/2)$ vanishes exponentially with code size.
- **[MEDIUM] `L117-214, L332-361, L800-842, L1036-1064`:** Hardcoded `arch_config={"hidden_dim": 16}`; `ingest_verified_blobs` passes `verify_hash=False`; `format_counterexample` silently remaps unknown/OOD codes to `code_names[0]` with fabricated errors; `mine_stalled_syndromes` random `sample_id` breaks deduplication; `decode_positive_replay` `IndexError` on unknown codes; single-point OOD evaluation without `.eval()` or confidence intervals.

### 7.4 `src/intertwiner/sindy_training_generator.py` (1,470 lines)
**Strengths:** Exact 1/2-loop 7D SM RG equations (matching Buttazzo/Luo–Xiao), exact dynamical systems & invariants (Duffing, Euler rigid body, 1-loop SM Laurent, 4D incommensurate, 6D isotropic anharmonic), well-motivated temporal coherence features.

- **[CRITICAL] `L474-484, L976, L1438-1456` — Ambient-dimension target shortcut & invalid "held-out" audit:**
  Appends `D / MAX_AMBIENT_DIM` as a feature while across all 9 training families $D \in \{2,3,6,7\}$ uniquely determines `true_intrinsic_dim` (`2->1, 3->1, 6->2, 7->1`). The "held-out" audit evaluates exclusively on the same training families.
- **[CRITICAL] `L371-458, L573, L617` — Degree-2 target leakage in `SINDyPrunerNet.term_head`:**
  Only trained on `euler_rigid_3d` and `sm_rg_1loop_3d` (100% of true terms have degree 2, 0% degree 0/1) while `degs/2.0` is an input feature — catastrophically rejecting linear/constant terms on any general system.
- **[HIGH] `L227-229, L402-406, L647-664, L773-795, L938-947`:**
  - Unnormalized ridge `1e-10 * I` is 20–100% as large as $\sum a_1^4 \approx 4.9\times 10^{-10}$ on `sm_rg_1loop_3d`, severely biasing SINDy coefficients.
  - `_estimate_fd_derivatives` is dead code; `_add_noise` perturbs oracle analytical `dX` independently (hiding $O(\sigma/\Delta t)$ FD amplification); `complexity_nodes` leaks exact vs negative Hamiltonians.
  - **Hénon–Heiles KAM mislabeling:** labels all trajectories at $E \in [0.105, 0.138]$ as `d_int = 3`, whereas ~40–70% of that energy shell is regular 2D KAM tori (and $T=60, N=96$ is too short for 3D ergodicity).
  - **False rotation-invariance claim:** `compute_multiscale_pca_spectrum` applies coordinate-wise `(X-mean)/std` before SVD, breaking $O(D)$ rotation invariance.
- **[MEDIUM] `L55-85, L87-178, L818-888, L1204-1369`:** Denoiser supervised on `X_noisy` instead of `X_clean`; non-symplectic RK4 introduces secular energy drift on Hamiltonians; `ingest_verified_blobs` uses `verify_hash=False`, truncates `>8` symbols, and hardcodes `true_intrinsic_dim=1`; training-set metrics saved as final metrics (also fails flaky `pytest` threshold `0.344 >= 0.30`); duplicates 2-loop SM beta functions from `rg_gauge_yukawa_blackboard.py`.

---

## Group 8: Blackboard Orchestration, Workers, Dashboard & CLI (5 Files)

### 8.1 `src/intertwiner/blackboard_controller.py` (1,276 lines)
**Strengths:** Clean `BlackboardStore` protocol abstracting Postgres vs in-memory testing, structured MAP-Elites + UCB1 + counterexample-first repair loop.

- **[HIGH] `L968-1002, L1088, L1112-1160` — Systematic UCB1 reward distortion & self-collision farming:**
  `rg_sindy` submits **2** artifacts per 1 pull (`equivariant_gnn` + `jet_sindy`), earning up to $2\times$ reward and +5.0 cross-module bonus for matching its own outputs! Pre-verification novelty bonus (+0.5) lets refuted niches break even (`0.0`) and stay permanently recorded; unbounded rewards `[-0.5, +5.5+]` miscalibrate `exploration_c = 1.35`.
- **[HIGH] `L117-119, L465-525, L711-712, L959-1023`:**
  - `scored_hashes` prevents re-scoring epistemic upgrades (`NUMERICAL_PASS -> SYMBOLIC_PASS -> FORMALLY_PROVEN`) or later refutations.
  - `_coset_catalog` cycles 5 identical entries, poisoning `coset_chain` UCB1 with 0.0 reward after pull 5 due to content-address deduplication.
  - `InMemoryBlackboardStore` indexes `derived_exprs` under `"verifier"` instead of `producer_module`, manufacturing fake cross-module collisions (and omits SQL schema constraints).
  - `fetch_artifacts(limit=250)` truncates older artifacts on active blackboards, dropping scores and defaulting repair `cartan_type` to `"A4"`.
- **[MEDIUM] `L181-361, L507-515, L676-681, L796-875, L1033-1051, L1093-1190`:** Unhandled repair violation codes (`STAGE_ANOMALY_CANCELLATION_FAILED`, `JACOBI_IDENTITY_FAILED`, `NON_COMPACT_REAL_FORM`); `claim_counterexamples(mark_consumed=True)` ignores `after_id`; heavy synchronous PyTorch/AI-Poincaré runs on asyncio event loop; no connection pooling, error recovery, signal handling, or state persistence; dangling non-hash dummy strings (`"uv_spin10_cl10_0"`); `InMemoryBlackboardStore` can emit literal `"None"` violation code.
- **[LOW] `L5, L8, L17, L125, L1146`:** Unused imports & dead `tabu_signatures`; post-dump payload mutation `dyn_payload["source_complex_hash"] = h_cplx`; `print()` instead of `logging`.

### 8.2 `src/intertwiner/blackboard_worker.py` (972 lines)
**Strengths:** Clean `BlackboardGateway` + `VerificationGateDispatcher` separation, real `d_{k-1} d_k == 0` CSR check when boundary ops are provided, real GAP/SLA integration when `embedding` + `subgroup_cartan` are provided.

- **[CRITICAL] `L246-281` — Standalone `ALGEBRAIC_SPEC` gate rubber-stamps self-declared JSON as `SYMBOLIC_PASS`:**
  Without `embedding`/`subgroup_cartan`, only checks if producer wrote `p == 0`, passes silently if anomaly keys are omitted, never invokes SymPy, and awards `SYMBOLIC_PASS` under `"SYMPY"`.
- **[CRITICAL] `L552-622` — `BRIDGE_MORPHISM` gate is verification theater:**
  Trusts producer's self-reported `exact_symbolic_match` and `discrepancy_norm <= 1e-7` (`NaN` passes!); triggers `PYTORCH_SPINOR` via naive hash substring checks (`"cl_10_0"`, `"spin10"`, `"so10"`) that fail on SHA-256 hashes, and then only verifies `self._get_spin10_basis().cc.verify_axioms()` on a **hardcoded verifier-local singleton** — checking nothing from the bridge payload! Refuted-endpoint check bypassed if `parent_hashes` omitted.
- **[CRITICAL] `L406-547` — `DYNAMICAL_INVARIANT` trusts self-reported drift & ignores `run_gap_lie_analysis` result:**
  Trusts producer's `max_drift_dh_dt` without running any integrator (`verifier_engine="FP64_INTEGRATOR"`); at `L521-534`, calls `gap_an = run_gap_lie_analysis(...)` and **unconditionally returns `PASS` / `SYMBOLIC_PASS`** without inspecting a single attribute of `gap_an`!
- **[CRITICAL] `L865-884` — Broken `LISTEN` loop & unread notification leak:**
  `async for _ in asyncio.timeout(self.poll_interval_sec): break` throws `TypeError` every iteration (silently swallowed by `except Exception: pass`), never reads `listen_conn.notifies()`, and leaks notifications in socket buffers indefinitely.
- **[CRITICAL] `L738-863` — Permanent `RUNNING` job deadlock & unprotected cert persistence:**
  No stale `RUNNING` job reaper, and `INSERT INTO verification_certificates` is outside `try/except`, permanently deadlocking jobs on crash or DB error.
- **[HIGH] `L221-231, L290-320, L337-401, L428, L581, L744-761`:** `DISCRETE_COMPLEX` skips checks when `boundary_ops` lacks keys `1`/`2` while falsely claiming axioms checked; ignores `requested_gate` (steals `'LEAN4'` jobs); uncaught AST errors crash jobs instead of refuting; `UNDECIDED` marks job `DONE` stranding artifact in `CONJECTURED`; secondary RG calculation can crash valid `SYMMETRY_CHAIN` cert persistence.
- **[MEDIUM] `L128, L148, L168-171, L636-712, L776`:** Missing `artifact is None` guard; no reconnect/signal handling; lazy `_spin10_basis` mutation not thread-safe under `asyncio.to_thread`.

### 8.3 `src/intertwiner/unified_blackboard_worker.py` (307 lines)
**Strengths:** Fixes the `listen_conn.notifies(timeout=..., stop_after=1)` loop cleanly, wires cooperative MRO across `Lean4ConservationDispatcher` and `YukawaAwareGateDispatcher`, and auto-enqueues priority-90 `LEAN4` promotion jobs.

- **[CRITICAL] `L29-70` — Inherits all Stage-1 epistemic gate bypasses from `blackboard_worker.py`.**
- **[CRITICAL] `L110-268` — Same permanent `RUNNING` job deadlock & unprotected cert-insert transaction as `blackboard_worker.py`.**
- **[HIGH] `L110-285` — ~160-line copy-paste duplication of `AsyncBlackboardWorker.process_one_job`** with diverged fixes (plus `mypy` signature errors on `asyncio.to_thread(..., requested_gate=..., current_epistemic_state=...)` at `L166`).
- **[MEDIUM] `L112, L152, L249-285`:** `auto_promote_to_lean4=True` discards Stage-1 cert; non-Lean-formalizable `LEAN4` jobs burn 3 retries and fail instead of `UNDECIDED`; `lean_plugin.is_available()` runs inside open DB transaction; no guard skipping already-terminal artifacts; `assert` stripped under `python -O`; no reconnect/graceful shutdown.

### 8.4 `src/intertwiner/blackboard_dashboard.py` (1,072 lines)
**Strengths:** Clean dual Postgres/offline-blob CLI leaderboard surfacing rich phenomenological observables.

- **[HIGH] `L242-255` vs `L879` — Always prints `LEG1k=0`:**
  `_compute_pheno_rollup` never computes `"legend1k_testable"`, so `r_io.get('legend1k_testable', 0)` is permanently `0`.
- **[HIGH] `L195-235, L337-354, L430-431, L808-821` — Misleading `NO vs IO` verdict & unfiltered RG joins:**
  Computes `delta_chi2 = s_io - s_no` even when comparing `chi2_mz` vs `chi2_gut` (apples-to-oranges); `LEFT JOIN LATERAL` for `RG_FLOW_LIFT` has no `epistemic_state` filter (joins `REFUTED` RG children onto verified UV fits); SQL `LIMIT` truncates *before* splitting NO vs IO; rollup counts reflect only `[:top_k]` slice.
- **[HIGH] `L384-388, L406-407` — Falsy `0.0` short-circuiting with `or`:**
  Silently drops exact `0.0` values (e.g. $m_{\beta\beta} = 0$ cancellation in NO). Use explicit `is not None` helper.
- **[HIGH] `L724-800` — Offline RG row inconsistencies & error misreporting:**
  Mixes `M_I`/`tau_p` from unrelated `default_chain` with RG blob's `M_GUT`; empty `rg.states` raises `ValueError`; missing neutrino masses default to `0.0` (labeled `"UNDER_FLOOR"`/`"<LEG1k"`); any physics exception is misreported as `"SHA256_SCRUB" / "CORRUPT"`.
- **[MEDIUM] `L111, L116, L230, L302, L424-428, L522, L838-967, L1035-1057`:** Plaintext password leakage for libpq key-value DSNs (`password=...` has no `@`); `10.0 ** log10_tau_yr` overflows `>308.25`; `float(p)/float(q)` overflows huge rationals; `NaN` corrupts `sorted()`; `float("inf")` emits invalid JSON `Infinity`; terminal ANSI escape injection; hardcoded `'public.artifact_blobs'`; `--watch` runs synchronous ODEs on event loop.

### 8.5 `src/intertwiner/cli.py` (542 lines)
**Strengths:** Clean unified subcommand entrypoint (`init-db`, `worker`, `search`, `dashboard`, `train`) with `--json` output and `--resume` support.

- **[CRITICAL] `L14-20, L92-103, L137-395` — Counterexample replay starvation in `intertwiner train all --dsn ...`:**
  `ingest_postgres_feedback` destructively sets `consumed_by_training = TRUE` across overlapping `producer_module_enum` sets in sequential execution: `clifford` steals `bridge_opt` from `yukawa`; `yukawa` steals `rg_generator` from `sindy`; `su2_gnn` steals `equivariant_gnn` & `jet_sindy` from `qec_bp` & `sindy`.
- **[HIGH] `L27-38` — `init-db` non-idempotent & `Traversable` sorting bug (`mypy` error):**
  `sorted(p for p in sql_pkg.iterdir() ...)` fails on `ZipPath`/`MultiplexedPath` without `key=lambda p: p.name`; no schema migration table or idempotency; `_resolve_device("cuda")` omits `torch.cuda.is_available()` check.
- **[HIGH] `L157-166, L213-224, L259-263, L302-314, L360-369` — Broken `--resume` curriculum clobbering & private API coupling:**
  Dual-model families (`clifford`, `sindy`) overwrite the first model's restored curriculum with the second's; `yukawa` does not assert `arch_y["theta_dim"] == gen.codec.dim`; `su2_gnn` hardcodes `hidden_dim=16`; reaches into private `ckpt_store._meta_path`.
- **[HIGH] `L173-174, L229-230, L268-269, L320-321, L375-376, L461-528` — Falsy-zero CLI bugs & missing validation:**
  `steps or 120` silently overrides `--steps 0`; no lower-bound checks on numeric CLI flags.
- **[MEDIUM] `L66-68, L87-90, L102, L429-456, L477, L509`:** Couples to private `blackboard_dashboard._run_cli`; asymmetric default `--blob-dir` (`./blackboard_blobs` in `search` vs `None` in `train`); offline `search` silently ignores most flags; `train --loop-interval` lacks `try/except` & signal handling and blocks event loop on disk blob I/O; `json.dumps` allows `NaN`/`Infinity`.

---

# Part II: Overall Integration Touch-Point Audit

Examining how the 33 files compose across module boundaries reveals **six critical cross-cutting seams** where mismatches currently break scientific validity or system integrity:

### Seam 1: Clifford Higgs Basis $\leftrightarrow$ Spin(10) Yukawa Observables & Flow Generator
- **Unnormalized VEV Basis Propagation:** `clifford_yukawa_higgs.py` builds canonical VEV matrices with Frobenius norms $2\sqrt{2}$ (`10_H`), $2\sqrt{6}$ (`126bar_H` EW), and $1$ (`Delta_R/L`, `120_A`). `spin10_yukawa_observables.py` enforces $\sum |s_{\text{EW}}|^2 = 1$ directly on these unnormalized vectors, coupling private phase attributes (`_phase_u..nuL`) and distorting `Y120` perturbativity by $4\text{–}7\times$.
- **SVD Basis Non-Determinism (`120_A`):** `clifford_yukawa_higgs.py:find_su3_u1em_neutral_vev_subspaces()` returns an unseparated 4D SVD nullspace (with missing `.conj()` on `126bar_S`). `spin10_yukawa_observables.py` tries to phase-align it with a single probe, causing platform-dependent breakdown of `M3_10_126_120_scpv` Hermiticity.
- **State-Dict Bloat & Fragile Codec:** `BatchedSpin10YukawaTexture` registers `extractor` as a child `nn.Module` (leaking Clifford buffers into `YukawaFitResult.state_dict`), while `clifford_yukawa_generator.TextureParameterCodec` depends on exact `named_parameters()` ordering.

### Seam 2: UV Yukawa Fit $\leftrightarrow$ Coupled RG $\leftrightarrow$ Two-Stage Unification/Proton Decay $\leftrightarrow$ Leptogenesis/Cosmology
- **Broken End-to-End Phenomenology Wiring:** `spin10_yukawa_blackboard.py` and `rg_gauge_yukawa_blackboard.py` run 1-stage pure SM from unified `g_gut = (0.525, 0.525, 0.525)` (landing 20% off $g_3(M_Z)$) and **never invoke** `spin10_unification_proton.py`, nor map its 4 gate ops in `YukawaAwareGateDispatcher`.
- **Un-Evolved Type-II $M_L$ Everywhere:** Neither `rg_gauge_yukawa.py`, `rg_gauge_yukawa_blackboard.py`, nor `spin10_unification_proton.py` initializes $W_\nu(M_{\text{GUT}}) = -M_L/v^2$ for RG running; all three add raw GUT-scale `M_L_gev` directly at $M_Z$, and `spin10_leptogenesis_cosmo.py` ignores $\Delta_L$ triplet CP asymmetry when `M_L_gev != 0`.
- **Silent `NO` vs `IO` Ordering Drop:** `rg_gauge_yukawa.py:extract_low_energy_observables` and `spin10_unification_proton.py:run_two_stage_coupled_gut_to_ir_rg` always return ascending (NO) neutrino masses, silently corrupting `m_lightest` and $\Delta m^2_{3\ell}$ if passed into `spin10_leptogenesis_cosmo.evaluate_cosmology_and_0nubb(..., ordering="IO")`.
- **Unit & Convention Drift:** `m_betabeta` is in **eV** in `spin10_yukawa_observables.py` & `rg_gauge_yukawa.py` vs **meV** in `spin10_leptogenesis_cosmo.py` & `BridgeMorphism` symbols; `rg_gauge_yukawa.py` uses 2-component Weyl $L$-$R$ matrices (`Uu.T @ Ud.conj()`) while its own Test 3 constructs `Y_d` in Dirac convention.

### Seam 3: GAP/SLA Chain $\leftrightarrow$ Exact Gauge RG $\leftrightarrow$ Jet-SINDy $\leftrightarrow$ Lean 4
- **$D_5$ Chirality Convention Split:** `gap_sla_branching.py:944` uses `[0,0,0,0,1]` vs `gap_sla_chain.py:1185` using `[0,0,0,1,0]` for the same $E_6 \to D_5 \oplus U(1)_\psi$ $\mathbf{27}$ branching.
- **Missing Non-Abelian Embedding Indices:** `ChainStageReport` carries $U(1)$ `u1_gut_normalizations` ($k_\alpha$) to `rg_beta_generator.py`, but drops cumulative non-abelian Dynkin embedding indices $j_a$.
- **Ad-Hoc `vector_field_ast` Schema Split:** `DynamicalInvariantSpec` (`jet_sindy_poincare.py`) lacks `vector_field_ast`; `lean4_sindy_conservation.py` injects it post-hoc, mutating `canonical_payload_hash` and breaking round-trip Pydantic validation.
- **Unphysical GNN $\to$ SINDy Jet Handoff:** `equivariant_simplicial_gnn.py` feeds `jet_sindy_poincare.py` trajectories with inverted Yang-Mills $\beta$-signs and fabricated QEC RG scales.
- **AST Canonicalizer Breakage:** `blackboard_ast.py:_scale_ast` crashes with `RecursionError` when `jet_sindy_poincare.py` canonicalizes non-polynomial/Laurent invariants.

### Seam 4: End-to-End Epistemic Gate Soundness (SQL $\leftrightarrow$ Worker $\leftrightarrow$ Lean 4)
Every layer of the advertised certificate-gated hierarchy currently has a bypass:
1. **SQL (`01_blackboard_schema.sql`)**: fail-open `COALESCE(..., 0) = 0`, `producer_module = 'verifier'` INSERT bypass, transaction-leaking `blackboard.internal_gate`.
2. **Stage-1 Worker (`blackboard_worker.py`, `unified_blackboard_worker.py`)**: rubber-stamping self-declared JSON fields on `ALGEBRAIC_SPEC`, `DYNAMICAL_INVARIANT` (uninspected `gap_an`), and `BRIDGE_MORPHISM` (verifier-local singleton check).
3. **Stage-2 Lean 4 (`lean4_verifier_plugin.py`, `lean4_sindy_conservation.py`)**: tautological `0 = 0` and `p == canonicalize(p)` proofs promoted to `FORMALLY_PROVEN`, silent skipping of non-Laurent invariants, vacuous zero-denominator proofs, and Lean 4 code injection via `gen.name`.

### Seam 5: Blackboard Persistence, Provenance Hashing & Counterexample Replay
- **Post-Hash Payload Mutations:** Both `blackboard_controller.py:1146` and `spin10_yukawa_blackboard.py:976` mutate payloads *after* computing hashes.
- **Destructive Counterexample Starvation:** `cli.py train all --dsn ...` + `training_generators_base.claim_feedback_from_postgres` consume shared `producer_module_enum` partitions sequentially, starving downstream trainers (`yukawa`, `qec_bp`, `sindy`).
- **Disabled Integrity Verification on Replay:** All three training generators call `LocalArtifactStore.load_*(..., verify_hash=False)`, defeating SHA-256 tamper protection.
- **Cross-Module Collision Skew:** `InMemoryBlackboardStore` attributes derived expressions to `"verifier"` (diverging from PostgreSQL `v_cross_module_invariant_matches`), and `rg_sindy` submits two artifacts under distinct `producer_module`s to farm +5.0 self-collision rewards.

### Seam 6: Duplicated Sources of Truth (DRY Inventory)
| Duplicated Logic | Copies | Files | Observed Drift |
|---|---|---|---|
| Flavor observable extraction & $\chi^2$ | **4** | `spin10_yukawa_observables.py`, `rg_gauge_yukawa.py`, `rg_gauge_yukawa_blackboard.py`, `blackboard_dashboard.py` | Different NO/IO permutations, SVD vs Takagi, clamping floors, missing `weight_pmns_J`. |
| 1/2-loop SM RG beta functions | **3** | `rg_gauge_yukawa.py`, `rg_gauge_yukawa_blackboard.py`, `sindy_training_generator.py` | Risk of patching one copy while others stay buggy. |
| GAP SLA script builder & runner | **2** | `gap_sla_branching.py`, `gap_sla_chain.py` | Equal-rank `P_coroot` fix applied only to `gap_sla_chain.py`. |
| Async worker job loop | **2** | `blackboard_worker.py`, `unified_blackboard_worker.py` | Broken `asyncio.timeout` left unfixed in `blackboard_worker.py`. |
| `_rat_ast` bounded quantization | **4** | `spin10_yukawa_blackboard.py`, `rg_gauge_yukawa_blackboard.py`, `spin10_unification_proton.py`, `spin10_leptogenesis_cosmo.py` | Contradictory `NaN`/`Inf` behavior (raises vs silent `Rat(0)`). |
| Schur commutant & anomaly solver | **2** | `clifford_spinor_bridge.py`, `clifford_yukawa_higgs.py` | `central_u1_charges` dropped in `clifford_yukawa_higgs.py`. |

---

# Part III: Prioritized Remediation Roadmap

## P0 — Publication Blockers, Security & Formal Soundness (Fix Immediately)

### P0.1 Security & Core Stability
- [ ] **Fix Lean 4 code injection / RCE** (`lean4_sindy_conservation.py:363`, `lean4_verifier_plugin.py:384-432`): sanitize `gen.name` / `theorem_name` with strict `[A-Za-z0-9_]` whitelist and deduplicate sanitized variable identifiers (`_safe_lean_var`).
- [ ] **Fix GAP script code injection** (`gap_lie_verifier.py:356`, `gap_sla_branching.py:342,386`, `gap_sla_chain.py:231,271,460`): validate `parent_family in {"A".."G"}`, validate rank domains, reject control chars in `out_json_path`.
- [ ] **Fix `LocalArtifactStore` & `ContentAddressedCheckpointStore` path traversal** (`off_blackboard_store.py:138-145,247,391,589,688`, `training_generators_base.py:352-362`): enforce `^[0-9a-f]{64}$` hash regex, `^[A-Za-z0-9_.-]+$` `model_family`, and `resolved.is_relative_to(self.root)`.
- [ ] **Fix `_scale_ast` infinite recursion** (`blackboard_ast.py:153-156`) and add `allow_nan=False` to canonical JSON serializers (`off_blackboard_store.py:58`, `cli.py:449`).
- [ ] **Redact key-value libpq passwords** in `blackboard_dashboard.py:522`.

### P0.2 Mathematical Physics Correctness (Publication-Fatal Bugs)
- [ ] **Fix proton decay factor-of-4 error & swapped $U(1)_Y$ anomalous dimensions** (`spin10_unification_proton.py:587-588, 623-636`): remove extraneous `0.5` in `c_SR`/`c_SL` (restoring Fierz factor of 2) and swap `23/20` (`SR`) with `11/20` (`SL`).
- [ ] **Fix 3 critical QFT RG bugs in `rg_gauge_yukawa.py`**:
  1. `L194-195`: fix Weinberg operator transpose to `-1.5*(He @ Wnu + Wnu @ He.T) + 0.5*(Hnu @ Wnu + Wnu @ Hnu.T)`.
  2. `L248, 261, 274, 287`: swap non-commuting 2-loop Yukawa matrix products to `-0.25*HuHd - HdHu` (and analogs in $Y_d, Y_e, Y_\nu$).
  3. `L334-340`: fix 2-loop RHN `bMR_2` (`3/4 g_1^2`, `-1/4 Rnu^2 - 1/4 Ynu^H He Ynu`, plus 1PI crossing term) and validate against `PyR@TE` / Machacek–Vaughn.
  4. `L606-608, 689, 729`: initialize $W_\nu(M_{\text{GUT}}) = -M_L/v^2$ so Type-II seesaw evolves via RG; fix `takagi_factorization` (`L95, 123`) scale floor for small-norm matrices and replace raw SVD on `M_nu_ev` with Takagi.
- [ ] **Fix `Cl(10,0)` Clifford bugs**:
  1. `clifford_yukawa_higgs.py:260`: fix einsum `"jab,iba->ij"` $\to$ `"jab,iab->ij"`.
  2. `clifford_yukawa_higgs.py:459`: fix complex SVD nullspace `Vh[rank:]` $\to$ `Vh[rank:].conj()`.
  3. `clifford_bridge_proposer.py:631-656`: fix intertwining equation $\rho_a U = U \operatorname{ad}_a \to \rho_a U = -U \operatorname{ad}_a^T$ (and handle reducible algebras + `d == 1` `dtype=torch.long` + boost-scale normalization before rational snap).
- [ ] **Fix Spin(10) GUT targets, `120_A` basis, and canonical Higgs VEV normalization** (`clifford_yukawa_higgs.py:382-421`, `spin10_yukawa_observables.py:20-96, 183-201, 403-471`):
  1. Replace inconsistent $M_{\text{GUT}}$ quark targets with exact non-SUSY SM 2-loop run values (or run from $M_Z$ directly via two-stage unification) and fix NuFIT 6.0 IC19 vs IC24 labeling/values.
  2. Project `120_A` explicitly into $Y = \pm 1/2$ / Pati–Salam eigenstates and normalize all canonical $10_H, 120_A, \overline{126}_H$ VEV operators consistently in the $SO(10)$ kinetic metric so `M3_10_126_120_scpv` is guaranteed Hermitian and perturbativity is unbiased.
- [ ] **Wire two-stage unification & proton decay into blackboard shooting** (`spin10_yukawa_blackboard.py`, `rg_gauge_yukawa_blackboard.py`, `spin10_unification_proton.py`): replace unified 1-stage SM `g_gut=(0.525,0.525,0.525)` with two-stage `PS_422`/`LR_3221` unification, score $(g_1, g_2, g_3, \lambda)(M_Z)$, map all 4 unification/proton-decay ops in `YukawaAwareGateDispatcher`, and fix intermediate-stage 2HDM bidoublet + $(15,2,2)$ + $M_R$ RGEs.
- [ ] **Fix leptogenesis weak-washout sign flip & BDP overflow** (`spin10_leptogenesis_cosmo.py:290-296, 352, 509-525`): scale `z_max` with $12/\sqrt{K_{\text{tot}}}$, rewrite BDP `zero` formula without overflow and with correct $O(K^2)$ scaling, fix $N_2$ flavor decoherence into the $M_1$ basis, and add Type-II $\Delta_L$ CP asymmetry when `M_L_gev != 0`.
- [ ] **Fix GNN/Lattice RG physics contradictions** (`equivariant_simplicial_gnn.py:703-741, 808-844`, `gnn_training_generator.py:39-158, 236-286`): align 2D lattice targets with exact 2D $SU(2)$ Wilson blocking (or migrate to 4D hypercubic complex for 4D 2-loop Yang-Mills RG), fix stout-smearing RG flow sign / Lüscher flow-time coupling, and compute QEC RG flow across lattice sizes $L \to bL$ at fixed $p$.
- [ ] **Fix `blackboard_ast.py` algebraic soundness** (`L23-24, 167, 224-238, 254-272, 325-331`): distinguish commutative vs non-commutative multiplication, stop collapsing `wedge(F, F) -> 0` for unknown/even-grade forms, stop snapping nonzero constants to `Rat(1)` under `make_monic=True`, and fix `le` monic scaling.
- [ ] **Fix Jet-SINDy core mathematical bugs** (`jet_sindy_poincare.py:601-612, 903, 973-979`): fix single-monomial invariant destruction (`D_raw / col_std`), fix Koopman EDMD sign (`dt_mean` vs `abs(dt_mean)`) and negative real log, replace broken pure-NumPy $\beta_1$ formula with actual $\mathbb{F}_2$ Smith/Gauss boundary-rank computation $\beta_1 = \dim\ker\partial_1 - \operatorname{rank}\partial_2$, and fix STLSQ early-break dense return.

### P0.3 Epistemic Gate & Formal Verification Soundness
- [ ] **Harden SQL schema (`01_blackboard_schema.sql`)**: fail-closed `chk_algebraic_anomaly_free_on_pass`, remove `producer_module = 'verifier'` INSERT bypass, reset `blackboard.internal_gate` after certificate application + use `SECURITY DEFINER`, freeze all envelope metadata on `UPDATE`, and forbid `DELETE` on `blackboard_artifacts`.
- [ ] **Eliminate verification theater in `blackboard_worker.py`**: require real computation (never pass on self-reported `exact_symbolic_match`/`max_drift_dh_dt`/`p == 0`), inspect `gap_an` before passing `DYNAMICAL_INVARIANT`, verify actual bridge payload matrices (not verifier-local singleton), require non-empty `boundary_ops`/`conserved_invariants`, check `math.isfinite`, and filter `requested_gate`.
- [ ] **Eliminate tautological `FORMALLY_PROVEN` in Lean 4 plugins** (`lean4_verifier_plugin.py`, `lean4_sindy_conservation.py`): refuse `FORMALLY_PROVEN` when only `0 = 0` or `p == canonicalize(p)` was proved; fail (never silently skip) when any invariant/symmetry is non-formalizable; prove `den.norm != []` and non-constancy in Lean; reject empty bundles; validate CSR shapes/bounds/field equality; promote `vector_field_ast` to an official optional field on `DynamicalInvariantSpec`.
- [ ] **Fix GAP/SLA soundness bugs** (`gap_lie_verifier.py`, `gap_sla_branching.py`, `gap_sla_chain.py`): enforce single global $U(1)$ scale across all rules in a stage; backport `P_coroot` orientation check to `gap_sla_branching.py`; call `SetCartanSubalgebra(K, ...)` in `regular_levi`; disambiguate `sla_database` by `expected_embedding_indices`; add `B_2`/`B_1` to Witten $\mathbb{Z}_2$ and `D_3` to cubic anomaly; reject `"fail"`/`U(n>=2)`-as-abelian in `canonicalize_cartan_spec`; fix `PROJECTED_HIGHEST_WEIGHT_MISSING` for non-Levi embeddings; resolve $D_5$ spinor outer automorphism canonically.

---

## P1 — High-Impact Reliability, Concurrency & ML Integrity

- [ ] **Fix worker concurrency & deadlocks** (`blackboard_worker.py`, `unified_blackboard_worker.py`): deduplicate into one base worker using `listen_conn.notifies(...)`, add stale `RUNNING` job recovery (`locked_at`), wrap certificate persistence in `try/except`, add DB reconnect + `SIGINT`/`SIGTERM` handling.
- [ ] **Fix counterexample replay starvation** (`cli.py`, `training_generators_base.py`): replace destructive shared `consumed_by_training` claiming across overlapping producers with per-model-family cursors (`feedback_id > cursor`) or fan-out claiming + lease/ack semantics.
- [ ] **Fix ML training bugs & shortcuts**:
  - `clifford_yukawa_generator.py`: balance NO/IO sampling per batch, fix `Cl(1,3)`/`so4` signature symmetry, fix `invert_m1_boundary_to_theta` Type-II `log10_vL` & proportionality validation, remove leaky feature #9 from `RealFormFeasibilityNet`, handle all 4 counterexample violation codes.
  - `sindy_training_generator.py`: remove ambient-dimension and degree-2 shortcuts, add true held-out unseen dynamical families, normalize SINDy columns before ridge, switch Hamiltonian integrators to symplectic, verify Hénon–Heiles Lyapunov/KAM regimes, fix PCA rotation-invariance claim, supervise denoiser on `X_clean`.
  - `gnn_training_generator.py`: fix importance-sampling weights & cluster localization, reduce RREF logical weights before `loss_coset`, fix odd-$L$ checkerboard Metropolis guard (`L % 2 == 0`).
  - `training_generators_base.py`: fix `CurriculumState.update` stage-skipping cascade and `bfloat16` hashing.
  - Enable `verify_hash=True` in all three generators' `ingest_verified_blobs`.
- [ ] **Fix controller & dashboard analytical integrity**:
  - `blackboard_controller.py`: normalize per-pull UCB1 rewards, fix `rg_sindy` double-counting & self-collision farming, track highest scored epistemic state, fix `InMemoryBlackboardStore` `"verifier"` attribution, fix 250-row truncation & missing repair routes, move sync PyTorch calls to `asyncio.to_thread`.
  - `blackboard_dashboard.py`: populate `legend1k_testable`, enforce verified `epistemic_state` on `RG_FLOW_LIFT` joins and `NO vs IO` verdicts, prevent `chi2_mz` vs `chi2_gut` mixing, fix falsy `0.0` `or` chains, handle `OverflowError`/`NaN`/`Infinity`, strip ANSI escapes.

---

## P2 — Software Engineering Hygiene, DRY Refactoring & Green CI

- [ ] **Consolidate duplicated code** (see Seam 6 table): single canonical flavor-observable/Takagi extractor, single 1/2-loop SM RG beta function module, single GAP SLA runner/script builder, single `_rat_ast` helper, single worker base class, single Schur-commutant analyzer.
- [ ] **Fix all 4 failing `pytest` tests** (including Banks–Zaks `1/302` assertion in `rg_beta_generator.py:836` & `tests/test_full_stack_integration.py:232`, `blackboard_ast._scale_ast`, `sl(2,R)` boost alignment, and deterministic SINDy validation).
- [ ] **Fix `cli.py` bugs**: `key=lambda p: p.name` for `Traversable` sorting, `--resume` curriculum clobbering, `steps or 120` falsy-zero bug, `cuda` availability check, `init-db` idempotency, structured `logging` instead of `print()`.
- [ ] **Restore green CI**: fix all **461 `ruff` errors** (including `F821` and `B023`) and **195 `mypy` errors**, and add `mypy` + `tests/test_training_generators.py` to `.github/workflows/ci.yml` (note CI currently omits `test_training_generators.py`!).
- [ ] **Add targeted regression tests** for every P0 physics & soundness fix (proton decay $SU(5)$ benchmark, $U(3)_L$ covariance of $\beta_{W_\nu}^{(1)}$, non-commuting 2-loop Yukawa order, $Cl(10,0)$ `vector_rotation_matrix` & `126bar_S` singlets, $B_2$ Witten anomaly, Lean 4 injection/vacuous-denominator/tautology rejection, weak-washout leptogenesis sign).
