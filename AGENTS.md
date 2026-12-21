# AGENTS.md — Engineering, Physics & Verification Standards for `nn-intertwiner`

This file defines mandatory conventions, invariants, and validation gates for all human contributors and AI agents working in this repository.

---

## 1. Repository Layout

- `src/intertwiner/` — Core neuro-symbolic physics stack (AST, off-blackboard content-addressed store, Clifford algebra & Spin(10) Higgs/Yukawa engine, RG/unification/proton-decay/leptogenesis physics, GAP/SLA Lie & branching verifiers, Jet-SINDy / AI Poincaré discovery, Lean 4 formalization, equivariant simplicial/Tanner GNNs, training generators, blackboard workers/controller/dashboard/CLI).
- `src/intertwiner/sql/` — PostgreSQL DDL schemas and migrations (`01_blackboard_schema.sql`, `02_artifact_blobs_migration.sql`).
- `tests/` — Offline and live integration/regression suites (`test_integration_*.py`, domain suites, and `tests/tools/`).
- `tools/physics_lint/` and `tools/ast_grep/` — Enforcement and advisory review rules, respectively.
- `scripts/` — Repository utility and figure-generation scripts (e.g., `scripts/generate_paper_figures.py`; Apache-2.0, checked by `ruff` and `ast-grep` in CI).
- `paper/` — Companion manuscript sources (`main.tex`, modular `sections/`, `tables/`, `figures/`, `references.bib`); **All Rights Reserved** under `paper/LICENSE` (do not relicense prose, figures, or tables under Apache-2.0 or CC-BY-4.0; keep `paper/build/` gitignored).
- `.github/workflows/ci.yml` — Automated CI checks.

---

## 2. Non-Negotiable Rules

1. **Never weaken tests or verification gates to make CI pass.** Fix the underlying mathematics, physics, or implementation instead.
2. **Never fabricate or rubber-stamp epistemic states.**
   - `SYMBOLIC_PASS` requires actual symbolic/exact verification (SymPy, GAP/SLA, exact rational algebra), never trusting self-declared JSON fields.
   - `FORMALLY_PROVEN` requires genuine non-tautological Lean 4 proofs (never `0 = 0`, never `p == canonicalize(p)`, never silently skipping unformalizable invariants, never vacuous zero-denominator proofs, and zero `sorry`/`axiom`/`native_decide`/`Lean.ofReduceBool`).
   - SQL gates must always **fail closed** (missing/NULL fields must fail, never default to `0`/pass).
3. **Never introduce code injection or path-traversal vulnerabilities.**
   - All identifiers interpolated into Lean 4 or GAP scripts must be strictly validated/sanitized (`[A-Za-z0-9_]` whitelists, validated Cartan family/rank domains, no control characters or quotes in file paths).
   - All content-addressed store hashes must match `^[0-9a-f]{64}$` and all resolved paths must satisfy `resolved.is_relative_to(root)`.
   - Never log or display plaintext database passwords (including libpq key-value `password=...` DSNs).
4. **Never serialize `NaN` or `Infinity` into JSON/PostgreSQL JSONB.** Always pass `allow_nan=False` and guard non-finite floats before rational quantization.
5. **Respect read-only review/audit documents.** Never modify review reports (e.g. `review-pass-1.md`) unless explicitly instructed by the user.

---

## 3. Mathematical Physics & Numerical Invariants

Any change touching physics, Lie algebra, or numerical modules must preserve these invariants:

- **Clifford & Spin(10) Higgs (`clifford_*.py`, `spin10_yukawa_*.py`):**
  - `vector_rotation_matrix` must satisfy $O(0) = I_{10}$ and $\det(O) = +1 \in SO(10)$.
  - Complex SVD nullspaces must take `.conj()` (`Vh[rank:].conj()`).
  - Canonical Higgs VEV operators across $10_H$, $\overline{126}_H$, and $120_A$ must use consistent unit Frobenius normalization in the $SO(10)$ kinetic basis, and $120_A$ neutral components must be explicitly projected into definite $Y = \pm 1/2$ eigenstates.
  - Complex symmetric neutrino mass matrices $M_\nu$ must be diagonalized via scale-invariant **Autonne–Takagi factorization** (never raw SVD), preserving NO vs IO ordering explicitly.
- **RG Evolution & Unification (`rg_*.py`, `spin10_unification_proton.py`, `spin10_leptogenesis_cosmo.py`):**
  - All 1-loop/2-loop Yukawa and Weinberg RGEs must follow the documented 2-component Weyl $L$-$R$ convention and satisfy exact $U(3)_L$ flavor covariance.
  - Type-II seesaw $M_L$ must be evolved via $W_\nu(M_{\text{GUT}}) = -M_L/v^2$, never added un-evolved at $M_Z$.
  - Proton decay $\Gamma(p \to e^+ \pi^0)$ must include the exact Fierz factor and exact Abbott–Wise $U(1)_Y$ anomalous dimensions (`23/20` for $A_{SR}$, `11/20` for $A_{SL}$).
  - Leptogenesis Boltzmann integration must scale `z_max` in the weak-washout regime ($K \ll 1$) and avoid floating-point overflow at large $K$.
- **GAP/SLA (`gap_*.py`):**
  - Equal-rank subalgebra embeddings must verify `P_coroot` orientation.
  - $U(1)$ scaling must be solved globally across all branching rules in a stage (never independently per rule).
  - Witten $\mathbb{Z}_2$ global anomaly checks must cover $A_1, B_1, B_2, C_n$, and cubic anomaly checks must cover $A_n$ ($n \ge 2$) and $D_3$.
- **AST & SINDy (`blackboard_ast.py`, `jet_sindy_poincare.py`):**
  - Never commute non-commutative products (`ncmul`) or collapse `wedge(F, F)` for unknown/even-grade forms.
  - Never snap nonzero scalar constants to `Rat(1)` under `make_monic=True`.
  - Keep single-monomial invariants in the nullspace, preserve signed `dt_mean` in Koopman EDMD, and compute exact $\mathbb{F}_2$ boundary ranks for $\beta_1$.
- **Lean 4 Emitters, Preludes & Export (`lean4_verifier_plugin/`, `lean4_sindy_conservation/`):**
  - All Lean 4 files in this repository are **generated** by Python emitters; never hand-edit `lean4_exported_proofs/` (it is gitignored disposable build output overwritten on export).
  - **Pinned Toolchain & Strict Options:** Keep `LEAN_TOOLCHAIN = "leanprover/lean4:v4.35.0"` as the single source of truth (aligned with CI). Enforce `autoImplicit = false`, `relaxedAutoImplicit = false`, `linter.unusedVariables = true`, and warnings-as-errors (`lake --wfail build` / `-DwarningAsError=true`) everywhere Lean runs.
  - **Banned Constructs & Approved Resource Policy (D1):** Zero `sorry`, `sorryAx`, `native_decide`, `unsafe`, `implemented_by`, `extern`, custom `axiom`, `Lean.trustCompiler`, `Lean.ofReduceBool`, or `#eval` in proof modules. Only `ALLOWED_KERNEL_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}` are permitted. Only the centralized, documented overrides `APPROVED_MAX_HEARTBEATS = 1_000_000` and `APPROVED_MAX_REC_DEPTH = 8_192` (for large CSR $\partial^2 = 0$ and Lie Jacobi reflection `decide` runs) are allowed, scoped via `set_option ... in` and whitelisted exclusively in Gate 1's comment-stripped static scanner.
  - **4-Gate Verification Pipeline & Export (D3):** Export verification (`intertwiner export-lean --verify` / `intertwiner verify-lean <lake_dir>`) runs Gate 1 (comment-stripped static scan + umbrella root import sync) → Gate 2 (`lake --wfail build --no-ansi`) → Gate 3 (isolated out-of-process `publication_audit` via `Lean.importModules` + `Lean.collectAxioms` + guard-aware junk-value audit + `#print axioms` cross-check) → Gate 4 (`lake check --paranoid` multi-kernel replay by default; `--no-paranoid` / `--allow-no-sandbox` are explicit flags recorded in `manifest.json`). Keep `import Lean` strictly inside `Audit/PublicationAudit.lean`, never in proof modules.
  - **Statement Fidelity & Non-Vacuity:** Never emit disconnected closed-numeral tautologies (e.g. `(1 : Int) > 0`). Bind every theorem to the payload's actual objects (CSR matrices, Lie tables, anomaly terms, vector fields, invariants). State algebraic conservation/symmetry/Lie-closure identities polymorphically over `{α : Type} [CommRingLaw α]` (so they lift simultaneously to $\mathbb{Z}, \mathbb{Q}, \mathbb{R}, \mathbb{C}$), maintain positive & negative `#guard` suites on reflection checkers, and emit non-vacuity witnesses (`existsNonZero`, `existsNonConstant`, joint `allDensNonZero`) for hypothesis-bearing obligations.
- **DRY Principle:** Keep a single canonical source of truth for flavor observable extraction, SM RG beta functions, GAP SLA execution, bounded rational AST conversion, and worker job loops.

---

## 4. Python Coding, Architecture & Typing Standards (Copy-Paste Ready)

Use these conventions for all generated or modified Python code (matches `pyproject.toml` `ruff` + `mypy` gates):

- **Architecture & Modularity:**
  - **Cohesive, bounded modules:** Keep each `.py` module focused on a single responsibility and target **≤ 400–500 LOC**. Never mix Pydantic/dataclass schemas, core mathematical/domain engines, external subprocess/DB adapters, and CLI/blackboard wiring in one file; split into focused submodules under a domain package with an explicit `__all__`.
  - **Small, single-purpose functions:** Target **≤ 60–80 LOC** per function/method with shallow nesting and early returns. Extract cohesive helpers for validation, computation, and certificate/result assembly.
  - **Clean dependency layering:** Maintain an acyclic dependency graph (`core` → `domain/physics/ml/formal` → `blackboard/orchestration` → `cli`). Place imports at module top level; use in-function deferred imports only to guard optional dependencies (`torch`, `psycopg`, `pyarrow`).
  - **DRY shared infrastructure:** Centralize cross-cutting helpers (strict JSON serialization, subprocess runners, DSN/SQL utilities, identifier validation) rather than duplicating them per module.
  - **No ad-hoc `__main__` runners:** Keep `if __name__ == "__main__":` blocks only in true CLI entrypoints (`cli`), never in library modules; put verification in `tests/`.
- **Target & Typing (`Python >= 3.12`):**
  - Start modules with `from __future__ import annotations` when using forward references; never reference unimported types (`Any`, `Literal`, etc.).
  - Use PEP 604 unions (`X | None`, `int | float`) instead of `Optional[X]` / `Union[X, Y]`, and builtin generics (`list[T]`, `dict[K, V]`, `tuple[...]`) instead of `typing.List`/`Dict`/`Tuple`.
  - Import abstract containers from `collections.abc` (`Sequence`, `Mapping`, `Callable`, `Iterable`), not `typing`.
  - Annotate all function signatures, class attributes, and empty containers (`items: list[str] = []`) so `mypy` passes with 0 errors. Never leave stale `# type: ignore` comments (`warn_unused_ignores = true`).
- **Lint Hygiene (`ruff` `E, F, I, W, UP, B`, `line-length = 110`):**
  - Keep imports sorted (stdlib / third-party / local) with zero unused imports (`F401`) and no f-strings without placeholders (`F541`).
  - Always pass `strict=True` to `zip(...)` (`B905`).
  - Never capture loop variables in lambdas/closures (`B023`); bind defaults (`lambda r, c, v=v: ...`).
  - Never use mutable default arguments (`B006`) or bare/overly broad `except Exception:` that swallows integrity/OOM errors.
- **Numerical, ML & Serialization Safety:**
  - Never serialize `NaN`/`Infinity` (`json.dumps(..., allow_nan=False)`) and always guard `math.isfinite(...)` before sorting, hashing, or rational quantization.
  - Check falsy-zero values explicitly with `is not None` (never `val or default` for floats/ints like `0.0` or `--steps 0`).
  - Use local RNGs (`np.random.default_rng(seed)`, `torch.Generator`) instead of mutating global RNG state; call `.eval()` during inference/validation; load PyTorch checkpoints with `weights_only=True`.
  - Prefer `logging` over `print()` in library/CLI modules; never run blocking sync I/O or heavy PyTorch/ODE loops directly on an `asyncio` event loop (use `asyncio.to_thread`).

---

## 5. Testing Standards

- **Domain-Scoped Suites:** Organize tests into domain subdirectories (`tests/core/`, `tests/formal/`, `tests/clifford_yukawa/`, `tests/rg_cosmo/`, `tests/ml_sindy/`, `tests/orchestration/`) with per-module suites (`test_<module>.py`), keeping cross-domain end-to-end pipelines in `tests/test_integration_*.py`, live external-tool tests in `tests/test_integration_live.py`, and repo-wide invariants in `tests/test_architecture_invariants.py`. Never create chronological `review_pass_*` catch-alls, "coverage-closure" files, or mix unrelated subsystems just to raise metrics.
- **Exhaust Execution Flows:** Cover both happy paths and error/exception/rejection branches. For rejections and exceptions, assert the specific exception type/message or `counterexample_witness["violation"]` code rather than only `verdict == "FAIL"` or `is not None`.
- **Structural Equality Over `len()` + `in`:** Prefer direct structural equality (`actual_list == expected_list`, `actual_dataclass == expected_dataclass`) over checking sizes followed by substring/membership probes. When outputs are referentially transparent, assert the full value; normalize non-deterministic fields (e.g., `dataclasses.replace(snap, generated_at_utc="NORMALIZED")` or fixed timestamps/UUIDs) before comparing the full structure.
- **No Tautological or Vacuous Assertions:** Never write `hasattr(...)` checks on imported symbols, no-op assertions, or `>= 0` checks where exact values or `math.isfinite(...)` apply.
- **Specialized Mathematical & Precision Assertions:**
  - **Exact algebra (`Fraction`, `ExactRational`, `ExprAST`, SymPy):** Assert exact structural/rational equality or `sp.simplify(lhs - rhs) == 0`—never approximate exact invariants with floats.
  - **NumPy arrays/matrices:** Use `np.testing.assert_allclose(actual, expected, rtol=..., atol=...)` (or `np.testing.assert_array_equal` for integer/exact arrays) instead of `np.max(np.abs(...)) < tol` or bare `np.allclose(...)`.
  - **PyTorch tensors:** Use `torch.testing.assert_close(actual, expected, rtol=..., atol=...)` (and `torch.isfinite(t).all()`) instead of `float(torch.max(torch.abs(...))) < tol` or bare `torch.allclose(...)`.
  - **Floating-point scalars:** Use `pytest.approx(expected, rel=..., abs=...)` or `math.isclose(...)` instead of ad-hoc `abs(a - b) < tol`.

---

## 6. Risk-based validation before completion

Run from the repository root. **At checkpoints, rerun the smallest test that exercises the change.** Before handoff, pass the most demanding applicable checks below. Reuse results only while the relevant code, inputs and environment are unchanged. Never run multiple full suites concurrently. Full offline tests and the 75% coverage floor remain mandatory in CI.

| Change | Local validation |
| --- | --- |
| Read-only review, prose or documentation only | Check the claims, links, examples or commands that changed. No routine pytest, type check or coverage run. |
| Test-only or isolated implementation change | Run the changed tests, the owning module's regression suite and direct consumer tests. Include a negative control for a defect fix. |
| Domain behavior or numerical algorithm | Add the affected domain tests, invariant/property checks and relevant cross-domain integrations. Verify numerical corrections against an independent reference. |
| Shared contracts, common infrastructure, dependency or collection changes, broad refactors, or uncertain impact after a short lookup | Run the full offline suite once with `.venv/bin/pytest -v`. |

For Python changes require zero errors from `.venv/bin/ruff check src tests tools` plus any changed scripts, and `.venv/bin/mypy src/intertwiner tools`. For physics or mathematics work follow the [review protocol](docs/math-review-protocol.md). For scanner changes also run both scanners and their fixtures as described in [scanner governance](docs/scanner-governance.md).

**Select tests with bounded queries.** Check changed paths, including staged and new files. Run the known owning test directly. For unclear consumers, follow the [test selection guide](docs/test-selection.md) with `rg` and ast-grep. If aliases, re-exports or same-named symbols leave ambiguity, use the [optional Pyright queries](docs/test-selection.md#when-a-language-server-helps) for one hop at a time. Mypy remains the required type checker. Do not build a repository-wide graph, collect runtime traces or start an LSP for every edit. Empty or ambiguous search results cannot establish that a change is safe. Widen the scope for dynamic dispatch, fixtures, generated code, subprocesses and external contracts.

**Live verification.** For changes to Lean 4, GAP/SLA or PostgreSQL code, run `.venv/bin/pytest -v --run-live` when the corresponding tools are available. This includes the offline suite, so run it once instead of scheduling a second full pass. When touching Lean emitters or preludes, also verify an existing exported Lake project. Report unavailable services and skipped checks.

```bash
# Live PostgreSQL inside agent-sandbox (no external forward needed; AF_UNIX is EPERM,
#     so always use TCP on 127.0.0.1). The packaged 16/main cluster is uninitialized — instead
#     run a scratch RAM-backed cluster in /tmp on port 5433:
#       export PATH=/usr/lib/postgresql/16/bin:$PATH
#       initdb -D /tmp/pgdata -U "$USER" -A trust --locale=C -E UTF8 -N
#       pg_ctl -D /tmp/pgdata -o "-c listen_addresses=127.0.0.1 -p 5433 -c unix_socket_directories=" -l /tmp/pg.log start
#       psql "host=127.0.0.1 port=5433 dbname=postgres user=$USER" -c "CREATE DATABASE intertwiner_test"
#     Initialize the schema BEFORE running the postgres-marked tests (test order runs the
#     worker test before the init-db idempotence test), then run the live suites:
#       export BLACKBOARD_TEST_DSN="host=127.0.0.1 port=5433 dbname=intertwiner_test user=$USER"
#       .venv/bin/intertwiner init-db --dsn "$BLACKBOARD_TEST_DSN"
#       .venv/bin/pytest -v --run-live                      # all live tests
#       .venv/bin/pytest -v --run-live -m postgres           # PostgreSQL tests only
#     Notes: /tmp/pgdata is RAM-backed and discarded on sandbox exit (re-init each session).
#     CI equivalent: .github/workflows/ci.yml `live-verification-gates` job (postgres:16
#     service on 127.0.0.1:5432, GAP+SLA, Lean v4.35.0); the offline lint/type/test job
#     (`Lint & Offline Integration`) runs on the single supported Python 3.12.

# When touching Lean 4 emitters/preludes, set LAKE_DIR to the existing exported project.
.venv/bin/intertwiner verify-lean "$LAKE_DIR"
```

**Coverage requires prior user permission.** Local coverage is optional. Never queue or start a coverage run without explicit approval, including as part of a combined validation command. CI enforces branch and line coverage. Never lower the floor or add blanket suppressions. When approved, use the following command in place of a duplicate offline run.

```bash
.venv/bin/pytest -v --cov=src/intertwiner --cov-branch --cov-report=term-missing:skip-covered --cov-fail-under=75
```

### Scanner governance

- Preserve the [authoritative physics lint](tools/physics_lint/) gate and the unfiltered [advisory scan](sgconfig.yml). No inline suppressions, silent scope reductions, cosmetic rewrites to evade detection, or bulk acceptance of findings.
- Obtain explicit human approval for changes to exceptions, suppression policy or scan scope. Identify the exact operation, mathematical justification and regression evidence. Never weaken a verification gate to clear a finding.
- Review changes to rules, fixtures, ignore files, lint drivers and CI invocations as verification changes. Test both a known violation and a legitimate control. Report unresolved findings separately from verified defects. A clean scan cannot confer a verification status.

### Reporting requirements

- Link modified files. State the selected scope and why, exact results for commands run, and significant omissions or blockers. Explicitly identify skipped live tests and decisions needing user input.
- Distinguish a focused pass from a full pass. Do not rerun expensive checks solely to populate a report.
