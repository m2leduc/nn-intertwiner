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

### Algebraic anomaly declarations and historical audit

For an `ALGEBRAIC_SPEC` to reach `SYMBOLIC_PASS` or `FORMALLY_PROVEN`, both declared rational anomalies must have integer numerator zero and nonzero integer denominator. Either denominator sign is valid. The Witten parity must be integer zero. Missing keys, JSON nulls, booleans, strings and decimal values fail this test. The rule applies to the **stored JSONB representation** seen by the [Stage 1 worker](../src/intertwiner/blackboard_worker/dispatcher.py). PostgreSQL can normalize the original spelling of a number before storage.

**F11.** The previous SQL check extracted unquoted text and cast it to `NUMERIC`. For example, PostgreSQL accepted `"NaN"`, `"1"`, `1.0` and `0.25` as nonzero denominators. A synthetic certificate could promote such a row even though the worker rejected its fields. The [live regressions](../tests/test_integration_live.py) test both promotion paths in rolled-back transactions. They establish a database defect without establishing that any deployed worker issued such a certificate.

In a separate PostgreSQL 16 rehearsal, the revised predicate and the worker's field check agreed on all 371,293 combinations of five fields drawn from 13 cases each. Each field was absent or held one of `null`, `true`, `false`, `0`, `1`, `-2`, `0.0`, `1.0`, `0.25`, `"0"`, `"1"`, `"NaN"`. Four combinations qualified, with each denominator independently set to 1 or −2 and all three other fields set to integer zero. This finite comparison complements the [Z3 models](math-review-protocol.md#checking-nullable-gates).

[Migration 08](../src/intertwiner/sql/08_exact_anomaly_declarations.sql) preserves JSON quotes and decimal scale when checking the five fields and requires a definite true result. It enforces new promotions, scans existing rows and warns if validation fails. It leaves history and the independent bridge constraint untouched. A valid declaration alone cannot earn a grant. Standalone declarations without independent verification remain `UNDECIDED`.

The first query identifies incompatible historical promotions before or after the upgrade. After 08, check the second query for validation status. A true flag before 08 only describes the older rule.

```sql
SELECT canonical_hash, epistemic_state, producer_module, model_version
FROM blackboard_artifacts
WHERE artifact_kind = 'ALGEBRAIC_SPEC'
  AND epistemic_state IN ('SYMBOLIC_PASS', 'FORMALLY_PROVEN')
  AND (
    (payload #> '{anomaly_cubic_gauge,p}')::text = '0'
    AND (payload #> '{anomaly_cubic_gauge,q}')::text ~ '^-?[1-9][0-9]*$' COLLATE "C"
    AND (payload #> '{anomaly_mixed_grav,p}')::text = '0'
    AND (payload #> '{anomaly_mixed_grav,q}')::text ~ '^-?[1-9][0-9]*$' COLLATE "C"
    AND (payload->'witten_su2_parity')::text = '0'
  ) IS NOT TRUE
ORDER BY canonical_hash;

SELECT convalidated
FROM pg_constraint
WHERE conrelid = 'blackboard_artifacts'::regclass
  AND conname = 'chk_algebraic_anomaly_free_on_pass';
```

Preserve any affected payloads and certificates for review. Check the underlying verification evidence before relying on those grants. If a result is needed again, submit a corrected artifact and verify it independently.

### Bridge endpoints and historical audit

Each `BRIDGE_MORPHISM` submission needs a nonempty `commuting_checks` array and two JSON strings, `source_hash` and `target_hash`. Both strings must be nonempty with no surrounding whitespace. The legacy field names cover two kinds of reference.

| Submitted value | Meaning | Verification |
| --- | --- | --- |
| Exactly 64 lowercase hexadecimal characters | Artifact reference | The worker looks up the digest alongside explicit provenance parents. A resolved `REFUTED` parent blocks verification. |
| Any other string of length 64 | Malformed digest | Rejected, even if the payload also supplies a label. |
| Valid string of another length | Descriptive label | No artifact lookup or implicit provenance edge. |

The [Higgs report](../src/intertwiner/clifford_yukawa_higgs/higgs_breaking.py) keeps absent hashes as `None`. Its `blackboard_payload()` method encodes a new submission using the label where a reference is absent. A fallback label of exactly 64 characters gets a `label:` prefix in the reference field. Original label metadata and the report hash stay unchanged. The [proposal engine](../src/intertwiner/blackboard_controller/proposal.py) preserves a real source digest and records it as a parent when available. The blackboard computes the artifact hash over the submitted content.

The [verification gate](../src/intertwiner/blackboard_worker/bridge_gates.py) never repairs a stored payload using label metadata. The database checks the array shape and endpoint syntax. It cannot establish the mathematical validity of a check or the existence of a referenced artifact. A missing lookup alone does not refute a bridge. Use explicit provenance edges for relationships that require referential integrity.

#### Why migrations 05 and 07 both change

The original 05 stopped on historical JSON null endpoints. It also allowed some missing keys because PostgreSQL accepts an `UNKNOWN` check result. [Migration 05](../src/intertwiner/sql/05_bridge_endpoint_hash_format.sql) now installs the strict constraint with `NOT VALID` so databases blocked at 04 can proceed through 06. [Migration 07](../src/intertwiner/sql/07_bridge_endpoint_contract.sql) installs the same rule even when the original 05 is already recorded, then validates existing rows. Both enforce new writes immediately. Only a historical check violation defers validation and produces a warning.

The December 20, 2026 UTC [original 05 audit](../tools/audit_bridge_05.sql) on one database found 361 affected bridges out of 2,355. All 361 came from `bridge_opt` / `spin10_yukawa_v1` and had two JSON null references, two labels, nonempty checks and `NUMERICAL_PASS` status. The snapshot showed no explicit parents, symbolic or formal grants, or recorded downstream dependencies for those bridges. These observations cannot establish that the original checks were sound. The audit tool reproduces the **original** 05 classification. Its accepted counts do not certify compliance with 07.

After the upgrade, inspect validation status and locate incompatible rows with these read-only queries. The whitespace list mirrors Python `str.strip()` even in the PostgreSQL C locale.

```sql
SELECT convalidated, pg_get_constraintdef(oid)
FROM pg_constraint
WHERE conrelid = 'blackboard_artifacts'::regclass
  AND conname = 'chk_bridge_requires_commuting_checks';

SELECT canonical_hash, epistemic_state, producer_module, model_version,
       ARRAY(SELECT job_id FROM verification_jobs
             WHERE target_hash = a.canonical_hash AND status IN ('PENDING', 'RUNNING')
             ORDER BY job_id) AS active_job_ids
FROM blackboard_artifacts AS a
WHERE artifact_kind = 'BRIDGE_MORPHISM'
  AND (
    CASE WHEN jsonb_typeof(payload->'commuting_checks') = 'array'
         THEN jsonb_array_length(payload->'commuting_checks') = 0
         ELSE TRUE END
    OR EXISTS (
      SELECT 1
      FROM (VALUES (payload->'source_hash'), (payload->'target_hash')) AS e(v)
      CROSS JOIN LATERAL (SELECT v #>> '{}' AS ref) AS t
      WHERE jsonb_typeof(v) IS DISTINCT FROM 'string'
         OR ref = ''
         OR ref <> btrim(ref,
            U&'\0009\000A\000B\000C\000D\001C\001D\001E\001F\0020\0085\00A0\1680\2000\2001\2002\2003\2004\2005\2006\2007\2008\2009\200A\2028\2029\202F\205F\3000')
         OR (char_length(ref) = 64 AND ref !~ '^[0-9a-f]{64}$' COLLATE "C")
    )
  )
ORDER BY canonical_hash;
```

If validation fails, `convalidated` stays false. Historical payloads, hashes, provenance, certificates and states remain in place. **Updates to an incompatible row also fail the check**, including a certificate trigger that tries to change its state. Review any `active_job_ids` before resuming workers. Retrying the same state change will fail again. If a result is needed again, regenerate a new submission from the original inputs and verify it independently. Never transfer the historical grant to the new artifact.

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
