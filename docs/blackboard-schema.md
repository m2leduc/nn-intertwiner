# Symbolic Blackboard & Off-Blackboard Storage

The symbolic blackboard is an **append-only, content-addressed, epistemically gated registry** of canonical mathematical artifacts. It is explicitly *not* a feature store: raw floating-point latent vectors are schema-illegal. Heavy numerical arrays (Yukawa matrices, RG state trajectories, jet ensembles, and model weights) live in content-addressed files outside PostgreSQL and are referenced strictly by SHA-256 hash.

**Key source files:**
- `src/intertwiner/blackboard_ast.py` — `ExprAST` canonicalizer, SHA-256 hashing, and SymPy / GAP / SageMath adapters.
- `src/intertwiner/sql/01_blackboard_schema.sql` — PostgreSQL 16+ tables, JSONB indexes, certificate-only triggers, and cross-model collision views.
- `src/intertwiner/sql/02_artifact_blobs_migration.sql` — Off-blackboard blob registry tables.
- `src/intertwiner/off_blackboard_store.py` — Crash-safe SHA-256 NPZ/Parquet local artifact store (`LocalArtifactStore`).

---

## 1. Four Non-Negotiable Schema Rules

1. **Content-Addressed Canonicalization (Zero Duplicate Invariants):** Every record carries `canonical_hash = sha256(canonical_bytes(payload))`. If a Clifford model emits $x_1^2 + x_2^2$ and Jet-Space SINDy emits $2x_2^2 + 2x_1^2$, both normalize to the same monic, graded-lex polynomial before hashing so cross-model collisions are detected automatically.
2. **Typed Expression ASTs (No Raw LaTeX):** Modules never exchange free-form strings like `"\mathrm{Tr}(F^2)"`. Formulas are stored as typed `ExprAST` trees bound to explicit `SymbolDecl` entries declaring domain, symmetry irrep, and scaling dimension.
3. **Strict Invariance Tagging:** Every observable declares whether it is `STRICT_INVARIANT` (e.g., Casimir eigenvalue, Betti number, Wilson loop, conserved scalar) or `EQUIVARIANT_TENSOR` (paired with explicit group and irrep IDs). Unanchored arrays fail validation.
4. **Epistemic State Machine With Counterexample Retention:** Neural proposals enter as `CONJECTURED`. Downstream specialists consume only `SYMBOLIC_PASS` or `FORMALLY_PROVEN` records by default (or `NUMERICAL_PASS` in exploratory mode). Failed claims transition to `REFUTED` with a non-null `counterexample_witness`, preventing search loops from revisiting dead ends and feeding hard negatives back into training.

---

## 2. Canonical Record Types

All records share an immutable `BlackboardEnvelope` (`canonical_hash`, `artifact_kind`, `epistemic_state`, `producer_module`, `model_version`, `parent_hashes`, `ood_regime_tag`):

| Artifact Kind | Primary Producer | Core Payload Contents |
| --- | --- | --- |
| `ALGEBRAIC_SPEC` | Clifford / GAP | Cartan type, Clifford signature $(p, q, r)$, dominant highest-weight Dynkin irreps, branching rules, multivector invariant basis, 5-channel anomaly tags. |
| `DISCRETE_COMPLEX` | Equivariant GNN | Oriented sparse CSR boundary matrices ($\partial_1, \partial_2$ with $\partial_1\partial_2 = 0$), 1-WL canonical graph hash, gauge/QEC observables, `rg_trajectory`. |
| `DYNAMICAL_INVARIANT` | Jet-Space SINDy / AI Poincaré | `intrinsic_dim_est`, `invariant_count_gap`, `noise_scale_plateau`, `conserved_invariants`, `symmetry_generators`, `structure_constants`, Lyapunov/Koopman spectra, Betti numbers. |
| `BRIDGE_MORPHISM` | Clifford / Yukawa / RG | Cross-domain dictionary (`symbol_dictionary`), `morphism_kind` (e.g., `IR_SYMMETRY_ENHANCEMENT`, `RG_FLOW_LIFT`, Yukawa texture bridges), `source_hash`, `target_hash`, and explicit `commuting_checks`. |
| `VERIFICATION_CERTIFICATE` | Verification Worker | Immutable `verdict` (`PASS` / `FAIL`), `verifier_engine` (`SYMPY`, `GAP`, `LEAN4`, etc.), `granted_state`, and mandatory `counterexample_witness` on failure. |

---

## 3. Canonicalization Rules & `ExprAST` (`blackboard_ast.py`)

Before hashing, every producer passes its payload through deterministic canonicalization:

| Domain Payload | Canonicalization Transform | Prevents This Cross-Model Bug |
| --- | --- | --- |
| **`ExprAST` Polynomials** | Expand into reduced graded-lex normal form; divide by leading coefficient when `make_monic=True`; sort commutative children. | SINDy and Clifford/GATr discovering scalar multiples or reordered forms of the same Casimir and hashing them differently. |
| **`AlgebraicSpec` Irreps** | Express as dominant highest-weight Dynkin labels sorted lexicographically; normalize Cartan matrix ordering to Bourbaki convention. | Weight-basis permutations between GAP, SageMath, and Clifford multivector blades. |
| **`DiscreteComplexSpec` Graphs** | Canonical 1-WL vertex relabeling across 0-, 1-, and 2-cells with reordered `boundary_ops` CSR indices. | Isomorphic copies of the same Tanner graph or simplicial complex under vertex relabeling. |
| **`DynamicalInvariantSpec` Spectra** | Sort `lyapunov_spectrum` descending; sort `koopman_eigenvalues` by decay rate then frequency magnitude; snap residuals below `precision_floor` to `0`. | Floating-point ordering jitter invalidating dynamical fingerprints across runs. |
| **`ExactRational` Coefficients** | Reduce to coprime integers with a positive denominator. Check relative error on every nonzero float approximation. | A selected coefficient disappearing during conversion, or a failed approximation silently entering a hash. |

### Key `ExprAST` Design Guarantees
- **Scoped `make_monic`:** Use `make_monic=True` for `CandidateInvariant`, `InvariantPoly`, and equality constraints where overall nonzero rescaling leaves the invariant set unchanged. Use `make_monic=False` for `BridgeMorphism.symbol_dictionary` entries (e.g., $g_{\text{UV}} \mapsto \tfrac{1}{2} g_1^2 + \tfrac{3}{2} g_2^2$) where exact scalar normalization is physically meaningful. Recursive subexpressions inside sums or non-commutative brackets always keep `make_monic=False`.
- **Multilinear & Antisymmetric Operators:** `wedge`, `inner`, `commutator`, `anticommutator`, `trace`, and `diff` pull out rational scalars; antisymmetric ops sort arguments canonically with sign flips and collapse identical operands to `0`.
- **Strict reconstruction.** [`ExactRational.from_float`](../src/intertwiner/blackboard_ast/models.py) uses relative tolerance `1e-9` and an initial denominator limit of one million by default. It can widen the search for couplings smaller than the reciprocal limit. A failed reconstruction raises `ValueError`.
- **Quantization of measurements.** `rat_ast_bounded` uses a finite positive magnitude bound (default `1e12`) and relative tolerance `1e-3`. [SINDy fitting](../src/intertwiner/jet_sindy_poincare/basis.py) uses `1e-6` by default. Both may increase the initial denominator limit. When the scaled search reaches its precision cap for a tiny value, quantization can use its shortest round-tripping decimal fraction. Its denominator can exceed `1e18`. This preserves the measured float and does not establish its physical value exactly.
- **Zero handling.** Standalone conversion defaults to `zero_tol=1e-15` and maps magnitudes at or below this threshold to zero. SINDy uses `zero_tol=0` after selecting coefficients, so a surviving nonzero term must remain nonzero. Recomputing an affected fit may produce a different canonical AST and hash.
- **Bidirectional CAS Adapters:** `ast_to_gap` / `gap_to_ast` pipe expressions directly to `gap -q --norepl`; `sage_to_ast` uses `obj._sympy_()` without string round-tripping.

---

## 4. End-to-End Cross-Module Handoff Contract

```mermaid
sequenceDiagram
    participant CL as Clifford / GATr
    participant BB as Symbolic Blackboard
    participant GNN as Equivariant GNN
    participant SINDY as Jet-Space SINDy
    participant VER as Verifiers (GAP / SymPy / Lean 4)

    CL->>BB: Publish AlgebraicSpec (G/H coset & invariant basis)
    VER->>BB: Certify anomalies == 0 -> SYMBOLIC_PASS / FORMALLY_PROVEN
    GNN->>BB: Query verified AlgebraicSpec
    GNN->>BB: Publish DiscreteComplexSpec (d1*d2 = 0 + rg_trajectory)
    SINDY->>BB: Subscribe to rg_trajectory -> lift to FP64 jet space
    SINDY->>BB: Publish DynamicalInvariantSpec (invariants, f^c_ab, Betti)
    VER->>BB: Certify Jacobi / conservation -> SYMBOLIC_PASS / FORMALLY_PROVEN
    CL->>BB: Read structure_constants -> propose BridgeMorphism
```

---

## 5. PostgreSQL Epistemic State Machine (`01_blackboard_schema.sql`)

Three database-level guarantees enforce rigor even if a neural producer misbehaves:

1. **Certificate-Only State Transitions:** A `BEFORE UPDATE` trigger on `blackboard_artifacts` forbids direct `epistemic_state` mutations from client code unless `current_setting('blackboard.internal_gate', true) = 'on'`. Only inserting an immutable row into `verification_certificates` (via `t_apply_verification_certificate`) can promote an artifact to `NUMERICAL_PASS`, `SYMBOLIC_PASS`, or `FORMALLY_PROVEN`, or demote it to `REFUTED`.
2. **Cross-Model `ExprAST` Collision Indexing:** Every canonicalized `ExprAST` inside an artifact (Clifford Casimirs, RG 2-loop $\beta$-functions, SINDy conserved invariants, and `BridgeMorphism` dictionaries) is indexed by `expr_hash` in `expr_ast_index`. Cross-domain invariant discovery becomes an indexed SQL self-join via `v_cross_module_invariant_matches`.
3. **Automatic Counterexample Routing:** Every `verification_certificates` insert with `verdict = 'FAIL'` requires a non-null `counterexample_witness`, automatically populates `counterexample_feedback` for the originating producer's replay buffer, and emits a `pg_notify` event.

### Certificate grants and historical audit

The [certificate constraint](../src/intertwiner/sql/01_blackboard_schema.sql) requires an explicit `NUMERICAL_PASS`, `SYMBOLIC_PASS`, or `FORMALLY_PROVEN` grant on every `PASS`. Separate checks restrict the engine for symbolic and formal grants. All other verdicts require a null grant.

Before [migration 06](../src/intertwiner/sql/06_pass_requires_granted_state.sql), a null grant made the membership test evaluate to SQL `UNKNOWN`, which PostgreSQL accepts in a `CHECK`. This allowed a malformed certificate into the audit log. The promotion trigger left the artifact unchanged because the null grant had no higher rank. The [live regressions](../tests/test_integration_live.py) exercise both certificate insertion and artifact state.

Migration 06 replaces the constraint atomically and validates existing rows. If an old row violates it, PostgreSQL still enforces the new constraint on inserts, preserves the append-only history, and emits a warning. In that case `convalidated` remains false. A recorded migration alone does not establish that all historical rows satisfy the rule.

Use these read-only checks to identify affected certificates and inspect validation status.

```sql
SELECT cert_id, target_hash, verifier_engine, created_at
FROM verification_certificates
WHERE verdict = 'PASS' AND granted_state IS NULL
ORDER BY cert_id;

SELECT convalidated
FROM pg_constraint
WHERE conrelid = 'verification_certificates'::regclass
  AND conname = 'chk_pass_requires_granted_state';
```

Preserve the original records for audit. A missing grant conveys no certified state. If a result is still needed, rerun the appropriate verifier and record its actual outcome in a new certificate. This does not retroactively validate the old row.

### Common Operational SQL Queries

**Inspect recent discoveries:**
```sql
SELECT artifact_kind, epistemic_state, ood_regime_tag, producer_module
  FROM blackboard_artifacts
 ORDER BY created_at DESC
 LIMIT 25;
```

**Find cross-model invariant collisions (two distinct specialists emitting the exact same `ExprAST` hash):**
```sql
SELECT expr_hash, producers, artifact_kinds, canonical_ast
  FROM v_cross_module_invariant_matches;
```

**Claim unconsumed counterexample witnesses atomically for training replay:**
```sql
WITH batch AS (
    SELECT feedback_id
      FROM counterexample_feedback
     WHERE target_producer = 'jet_sindy'
       AND NOT consumed_by_training
     ORDER BY created_at ASC
     LIMIT 32
       FOR UPDATE SKIP LOCKED
)
UPDATE counterexample_feedback f
   SET consumed_by_training = TRUE, consumed_at = now()
  FROM batch
 WHERE f.feedback_id = batch.feedback_id
RETURNING f.target_hash, f.violation_code, f.witness;
```

---

## 6. Off-Blackboard Content-Addressed Blob Store (`off_blackboard_store.py`)

Heavy numerical artifacts—`GUTYukawaBoundaryExport` matrices, multi-threshold `CoupledRGResult` states, `JetSpaceSample` ensembles, and neural checkpoints—are stored in a sharded local directory (`blobs/<prefix>/<sha256>`) and linked to PostgreSQL rows via `artifact_blobs` and `artifact_blob_links` (`02_artifact_blobs_migration.sql`).

Key guarantees:
- **Format-Independent Content Addressing:** SHA-256 digests are computed over canonical UTF-8 JSON metadata plus explicit little-endian contiguous tensor buffers.
- **Lossless, Pickle-Free Storage (`allow_pickle=False`):** Variable right-handed neutrino counts ($n_R \in \{3, 2, 1, 0\}$) across decoupling segments in `CoupledRGResult` are stored as zero-padded dense tensors paired with an `n_active_rhn` vector and explicit `final_state` record.
- **Crash-Safe Atomic Writes & Read Scrubbing:** Blobs write to a same-directory temporary file, flush with `os.fsync`, and commit with `os.replace`. Reads recompute and verify SHA-256 by default.
- **Columnar Parquet With NPZ Fallback:** `JetSpaceSample` ensembles serialize to ZSTD-compressed Apache Parquet when `pyarrow` is installed (enabling fast column projection for Jet-Space SINDy) and fall back transparently to compressed NPZ otherwise.
- **Garbage Collection & Sync:** Because the blob tree is append-only and content-addressed, `rsync`/`rclone` transfers only new files, and `store.gc_unreferenced(referenced_hashes, dry_run=False)` safely reclaims blobs no longer referenced in `artifact_blob_links`.
