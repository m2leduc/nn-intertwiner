# Operations, CLI Reference & Testing

This guide covers local installation, Docker Compose deployment (PostgreSQL 16 + GAP/SLA + Lean 4), the `intertwiner` CLI, the CLI inspection dashboard, and the `pytest` / CI verification workflow.

---

## 1. Installation & Environment Setup

`intertwiner` targets **Python 3.12+** and uses `hatchling` (`pyproject.toml`) with optional extras:

| Extra | Packages Included | Purpose |
| --- | --- | --- |
| *(core)* | `numpy`, `scipy`, `sympy`, `pydantic`, `torch`, `jaxtyping`, `beartype` | Full offline physics stack, training generators, and CLI. |
| `[postgres]` | `psycopg[binary]>=3.2` | Live PostgreSQL 16 blackboard, worker, and counterexample claiming. |
| `[parquet]` | `pyarrow>=16.0` | ZSTD-compressed columnar Parquet for `JetSpaceSample` blobs. |
| `[dev]` | `pytest`, `pytest-asyncio`, `ruff`, `mypy` | Testing, linting, and static type checking. |
| `[all]` | All of the above | Recommended for local workstation development. |

### Local Editable Install
```bash
# With local CUDA PyTorch already installed:
pip install -e ".[all]"

# Or CPU-only (matches CI):
pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[all]"
```

### Cadabra proton-decay checks

Use the [isolated audit installation](cadabra-proton-audit.md#running-the-check) to reproduce the mandatory offline CI checks. This separate wheel under `build/` stays outside the project virtual environment and application containers.

---

## 2. Docker Compose Stack (PostgreSQL 16 + GAP/SLA + Lean 4)

The repository bundles a reproducible `Dockerfile` (Python 3.12 + GAP with official `sla` in `/usr/share/gap/pkg/sla` + `elan`/Lean 4 in `/opt/elan`). On first PostgreSQL boot with an empty data volume, [Docker Compose](../docker-compose.yml) mounts the [numbered SQL scripts](../src/intertwiner/sql/) for automatic initialization. Use `intertwiner init-db` to upgrade existing volumes.

```bash
# Run the full containerized stack (Postgres + Worker + Controller):
docker compose up -d

# Recommended local GPU workflow: run only PostgreSQL in Docker,
# and run intertwiner worker / search / train natively on your GPU:
docker compose up -d postgres

# Build GPU-enabled containers if desired:
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 docker compose build
```

### Checking the local CUDA runtime

Run this from the checkout root after changing PyTorch or CUDA packages. It checks the virtual environment and exercises a complex FP64 factorization on the GPU. Device discovery alone can succeed even when the first tensor allocation fails.

```bash
uv pip check --python .venv/bin/python
.venv/bin/python - <<'PY'
import torch
from intertwiner.spin10_yukawa_observables.takagi_torch import _takagi_neutrino_ordered

print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
matrix = torch.diag(torch.tensor([1j, 2, 3], device="cuda", dtype=torch.complex128)).requires_grad_()
_, masses = _takagi_neutrino_ordered(matrix, "NO")
masses.square().sum().backward()
torch.cuda.synchronize()
torch.testing.assert_close(matrix.grad, 2 * matrix)
print(masses.detach())
PY
```

For the [tested CUDA 13.2 environment](matrix-contracts.md#cuda-reference-and-rollout-decision), PyTorch loaded `libcudart.so.13` from `nvidia/cu13/lib`. That same directory supplied `libcufft.so.12`, `libcusolver.so.12` and `libcusparse.so.12`. Those component versions match the installed CUDA 13 dependencies. A `.so.12` suffix alone is insufficient evidence of a second CUDA runtime. The optional Docker build index above applies only to the container.

### Local GPU + Docker PostgreSQL Runbook

With PostgreSQL running via `sudo docker compose up -d postgres` (using the default `docker-compose.yml` DSN `postgresql://blackboard:blackboard_dev@127.0.0.1:5432/physics_blackboard`), activate Lean 4 once if installed via `elan`:

```bash
elan default leanprover/lean4:v4.35.0
lean --version
```

Then launch the four processes in separate terminals:

```bash
source .venv/bin/activate
export DSN="postgresql://blackboard:blackboard_dev@127.0.0.1:5432/physics_blackboard"

# Terminal 1: Verification worker (SymPy + GAP/SLA + Spinor/Yukawa + Lean 4) with log capture
mkdir -p blackboard_checkpoints/reports
intertwiner worker --dsn "$DSN" 2>&1 | tee blackboard_checkpoints/reports/worker_smoke.log

# Terminal 2: 4-arm NO/IO shooting search controller (loads latest flow/GNN/SINDy checkpoints)
intertwiner search \
  --dsn "$DSN" \
  --blob-dir ./blackboard_blobs \
  --ckpt-dir ./blackboard_checkpoints \
  --shooting-rounds 2 --rounds 0 --sleep 2.0

# Terminal 3: Background replay trainer (resumes latest checkpoints every 60s)
intertwiner train all \
  --dsn "$DSN" \
  --blob-dir ./blackboard_blobs \
  --ckpt-dir ./blackboard_checkpoints \
  --qec-iters 12 \
  --resume --loop-interval 60

# Terminal 4: Live CLI dashboard
intertwiner dashboard --dsn "$DSN" --watch 5
```

### Bounded Live Smoke Test & JSON Snapshot Export

For a bounded closed-loop verification pass (e.g., 12 search rounds $\to$ queue drain $\to$ one-shot `--resume` training $\to$ JSON export):

```bash
source .venv/bin/activate
export DSN="postgresql://blackboard:blackboard_dev@127.0.0.1:5432/physics_blackboard"

# 1. Bounded search (with Terminal 1 worker running)
intertwiner search \
  --dsn "$DSN" \
  --blob-dir ./blackboard_blobs \
  --ckpt-dir ./blackboard_checkpoints \
  --shooting-rounds 2 --rounds 12 --sleep 0.5

# 2. One-shot live feedback-consuming training pass
intertwiner train all \
  --dsn "$DSN" \
  --blob-dir ./blackboard_blobs \
  --ckpt-dir ./blackboard_checkpoints \
  --qec-iters 12 \
  --resume --json > blackboard_checkpoints/reports/train_live_1.json

# 3. Export live PostgreSQL + blob-verified dashboard snapshot
intertwiner dashboard \
  --dsn "$DSN" \
  --blob-dir ./blackboard_blobs \
  --verify-blobs --json > blackboard_checkpoints/reports/dashboard_live_1.json
```

> [!NOTE]
> Because `blackboard_artifacts` is content-addressed and `REFUTED` is a terminal epistemic state, wiping the PostgreSQL volume (`sudo docker compose down -v && sudo docker compose up -d postgres`) is recommended after fixing a verifier bug; your trained neural weights in `./blackboard_checkpoints/` remain intact.

### Stopping & Managing Docker Containers

```bash
# 1. Stop the four local CLI processes first with Ctrl-C in each terminal.

# 2. Stop PostgreSQL without removing the container (fast restart later):
sudo docker compose stop postgres

# 3. Stop and remove containers + network, KEEPING the pg_data volume (recommended):
sudo docker compose down

# 4. Full reset — stop, remove containers, AND WIPE the PostgreSQL database volume:
sudo docker compose down -v
```

---

## 3. CLI Reference (`intertwiner`)

Installed via `pyproject.toml` (`intertwiner = "intertwiner.cli:main"`), the CLI exposes five subcommands:

### `intertwiner init-db`
Applies the bundled SQL scripts in filename order and records completed scripts in `intertwiner_schema_migrations`. Repeated runs skip recorded scripts.
```bash
intertwiner init-db --dsn "postgresql://localhost/physics_blackboard"
```

For an existing Docker volume, keep PostgreSQL running and use the updated CLI against the same database. Take a verified backup and schedule a quiet window for table locks and validation scans. Pause producers and workers during the upgrade. Check for active jobs on historical violations before resuming with the updated code. No container restart or volume replacement is needed.

- If the original 05 stopped on `chk_bridge_requires_commuting_checks`, rerun `init-db` normally. Leave the migration ledger intact. Revised 05 protects new writes and lets the upgrade continue.
- Migration 06 enforces explicit grants for `PASS` certificates. See the [certificate audit procedure](blackboard-schema.md#certificate-grants-and-historical-audit) for historical violations.
- Migration 07 also covers databases that already recorded 05. It checks historical bridges and warns if any fail. Use the [bridge audit queries](blackboard-schema.md#bridge-endpoints-and-historical-audit) to check validation status and identify affected rows. Existing records are preserved.
- Migration 08 checks integer anomaly declarations on symbolic and formal algebraic promotions. The [anomaly audit queries](blackboard-schema.md#algebraic-anomaly-declarations-and-historical-audit) identify incompatible rows. An unvalidated bridge constraint from 07 does not block 08.

Warnings occur during migration. A later run that skips the recorded scripts will not repeat them.

### `intertwiner worker`
Runs `UnifiedAsyncBlackboardWorker` (SymPy + GAP/SLA + Spinor/Yukawa + auto-queued Lean 4 formalization).
```bash
intertwiner worker \
  --dsn "postgresql://localhost/physics_blackboard" \
  --gap-bin gap \
  --lean-bin lean
# Optional: --lake-dir /path/to/lake_project  --no-auto-lean4
```

#### Diagnosing failed Lean jobs

Run the [read-only diagnostic](../tools/audit_failed_lean_jobs.sql) from the checkout root with a role that can read the three blackboard tables.

```bash
psql -X -f tools/audit_failed_lean_jobs.sql "$DSN" > lean_jobs_audit.json
```

Compare each failed job's timestamps, attempt count and current artifact state with the other jobs and certificates for that target. Certificates refer to the target hash. A shared target alone cannot establish which job produced a certificate. The report omits raw errors, witness bodies and payloads.

An exhausted job can have status `FAILED` with a `TIMEOUT` certificate. `LEAN4_HEARTBEAT_TIMEOUT` indicates a limit on Lean computation. Increasing the wall-clock timeout alone will not change that budget. Check the actual certificate before treating a job failure as a refutation. When replaying, verify the canonical payload hash, rerun the symbolic gate and use the approved Lean settings. A successful offline replay leaves the original database state unchanged.

### `intertwiner search`
Runs the 4-arm NO/IO shooting `YukawaOuterSearchController`. Omit `--dsn` to run a zero-database in-memory smoke test.
```bash
# Zero-database closed-loop smoke test:
intertwiner search --rounds 6

# Production loop against PostgreSQL + LocalArtifactStore:
intertwiner search \
  --dsn "postgresql://localhost/physics_blackboard" \
  --blob-dir "./blackboard_blobs" \
  --shooting-rounds 3 \
  --max-chi2 25.0 \
  --max-mz-chi2 35.0 \
  --rounds 0 --sleep 2.0
```

### `intertwiner dashboard`
Inspects PostgreSQL (`blackboard_artifacts`, `verification_certificates`, `verification_jobs`, `counterexample_feedback`, `artifact_blobs`, `v_cross_module_invariant_matches`) or runs offline against `LocalArtifactStore`. Surfaces the NO vs. IO leaderboard ($\Delta\chi^2$, $\log_{10} M_I$, $\log_{10} M_{\text{GUT}}$, $\log_{10}\tau_p$, $\eta_B$, $\sum m_\nu$, $m_{\beta\beta}$) and aggregate phenomenological gate rollups.
```bash
# Built-in offline demo (populates temporary store, scrubs SHA-256, renders):
intertwiner dashboard

# Live PostgreSQL dashboard with 5-second refresh:
intertwiner dashboard \
  --dsn "postgresql://localhost/physics_blackboard" \
  --top 10 --watch 5

# Offline LocalArtifactStore inspection + SHA-256 integrity scrub:
intertwiner dashboard --blob-dir "./blackboard_blobs" --verify-blobs --top 15

# Machine-readable JSON snapshot for plotting or LaTeX export:
intertwiner dashboard --dsn "postgresql://localhost/physics_blackboard" --json > snapshot.json
```

### `intertwiner train`
Runs one-shot or background amortized training for any model family (`clifford`, `yukawa`, `su2_gnn`, `qec_bp`, `sindy`, or `all`).
```bash
# One-shot full suite against local blobs & checkpoints:
intertwiner train all \
  --blob-dir "./blackboard_blobs" \
  --ckpt-dir "./blackboard_checkpoints"

# Background replay trainer polling PostgreSQL counterexample_feedback every 60s:
intertwiner train all \
  --dsn "postgresql://localhost/physics_blackboard" \
  --blob-dir "./blackboard_blobs" \
  --ckpt-dir "./blackboard_checkpoints" \
  --resume --loop-interval 60

# Train a specific Yukawa texture mode with Type-II seesaw on CUDA:
intertwiner train yukawa --mode M3_10_126_120_scpv --type-ii --device cuda --json
```

---

## 4. Testing & CI Workflow

`tests/conftest.py` auto-gates external runtime markers so `pytest` runs cleanly offline by default:

| Marker | External Requirement |
| --- | --- |
| *(unmarked)* | Offline checks. The [Cadabra tests](../tests/tools/test_cadabra_proton_decay.py) run automatically with the isolated wheel installed. |
| `@pytest.mark.gap` | Live `gap` binary with the `sla` package installed (see [Live Tests](#live-tests---run-live)). |
| `@pytest.mark.lean4` | Live `lean` (Lean 4) binary on `PATH`. |
| `@pytest.mark.postgres` | `BLACKBOARD_TEST_DSN` env var + `psycopg` v3. |

### Running Tests Locally
```bash
# Full offline suite with the Cadabra audit required, as in CI
CADABRA_AUDIT_REQUIRED=1 .venv/bin/pytest -v

# Cadabra matching and pion channels only
CADABRA_AUDIT_REQUIRED=1 .venv/bin/pytest -q tests/tools/test_cadabra_proton_decay.py

# Static checks used by CI
ruff check src tests scripts tools
mypy src/intertwiner tools
```

### Live Tests (`--run-live`)

`pytest -v --run-live` additionally runs the `gap`, `lean4`, and `postgres` suites. Each marker is skipped
(not failed) when its prerequisite is missing, so check the skip summary to confirm what actually ran.

| Prerequisite | How `tests/conftest.py` detects it | Override |
| --- | --- | --- |
| GAP 4.12+ **with the `sla` package** | `gap` on `PATH` | `GAP_BINARY` |
| Lean 4 | `lean` on `PATH` (e.g. via `elan`) | `LEAN4_BINARY` |
| PostgreSQL 16 + `psycopg` v3 | `BLACKBOARD_TEST_DSN` is set | — |

> `conftest.py` only checks that the `gap` binary exists, not that `sla` loads. A GAP without SLA makes the
> E6 chain test return `UNDECIDED` with `violation: GAP_SLA_PACKAGE_MISSING` instead of skipping. Verify SLA
> with the check in [Installing GAP and SLA](#installing-gap-and-sla-native) first.

#### Installing GAP and SLA (native)

The Docker image already ships GAP with `sla` (see §2). For a native install:

```bash
sudo apt install gap            # the live suite was validated with GAP 4.12.1 + sla 1.6.3
gap --version
```

The `sla` package (Lie algebras: branching, `ProjectionMatrix`, highest-weight modules) is not part of the
minimal GAP package set. Install it into a user root, which GAP reads automatically from `~/.gap/pkg`:

```bash
mkdir -p ~/.gap/pkg
# Option 1: from inside GAP, via the PackageManager package
#   gap> InstallPackage("sla");
# Option 2: manually, from https://github.com/gap-packages/sla/releases
tar -xzf sla-1.6.3.tar.gz -C ~/.gap/pkg      # creates ~/.gap/pkg/sla-1.6.3
```

Verify it loads. Pipe the command into GAP: `gap -q -c '...'` runs the command and then drops into the
interactive prompt, which hangs a script.

```bash
echo 'Print(LoadPackage("sla"), "\n");' | gap -q      # must print: true
```

`fail` plus `sla package is not available` means GAP cannot see the package: check the directory name and
that it sits directly under a GAP root (`~/.gap/pkg/sla-<version>/PackageInfo.g`).
If you run the tests in a sandbox or container, make sure `~/.gap` is mounted into it as well.

For a one-off diagnostic of the E6 → SO(10) → SU(5) → SM chain with the full certificate, run
`python extracted_scripts/diag_e6_chain.py`; it should report `PASS` in a few seconds.

#### PostgreSQL for live tests

**Option A: Docker.** `docker compose up -d postgres` (§2) auto-applies both SQL migrations. Then:

```bash
export BLACKBOARD_TEST_DSN="postgresql://blackboard:blackboard_dev@127.0.0.1:5432/physics_blackboard"
pytest -v --run-live
```

**Option B: native PostgreSQL (Debian/Ubuntu).**

```bash
sudo apt install postgresql postgresql-client
sudo service postgresql start            # or: sudo pg_ctlcluster <ver> main start
pg_lsclusters                            # status must be "online"; note the Port column
sudo -u postgres createuser -s "$USER"   # superuser role matching your login name

createdb intertwiner_test
.venv/bin/python -c "import psycopg; print(psycopg.__version__)"   # psycopg v3 required
.venv/bin/intertwiner init-db --dsn "postgresql:///intertwiner_test"   # applies pending migrations

export BLACKBOARD_TEST_DSN="postgresql:///intertwiner_test"
.venv/bin/pytest -v --run-live
```

Troubleshooting:

- `createdb: command not found`: only the server package was installed; add `postgresql-client`.
- `connection to server on socket "/var/run/postgresql/.s.PGSQL.5432" failed: No such file or directory`:
  either the server is not running (start the cluster as above, particularly on systems without systemd
  such as WSL), or it listens on a different port. A DSN without `host`/`port` always uses the
  default port 5432 and the socket `/var/run/postgresql/.s.PGSQL.5432`. Debian/Ubuntu give a second cluster
  port 5433 (check the `Port` column of `pg_lsclusters`; `ls /var/run/postgresql` shows `.s.PGSQL.<port>`).
  Either export `PGPORT=5433` (honoured by `createdb`, `psql`, and psycopg) or put it in the DSN:
  `export BLACKBOARD_TEST_DSN="host=/var/run/postgresql port=5433 dbname=intertwiner_test"` and pass the
  same DSN to `intertwiner init-db --dsn ...`.
- `role "<user>" does not exist`: run the `createuser` step above.
- Live tests write to the database they are pointed at; use a dedicated database such as `intertwiner_test`,
  never a production blackboard.

### GitHub Actions CI (`.github/workflows/ci.yml`)
- **Offline checks** run on Python 3.12 with CPU PyTorch. The job installs the pinned Cadabra wheel separately and requires the proton-decay audit during offline pytest.
- **Live Verification Job (`main`, manual dispatch, or PRs labeled `run-live`):** Spins up a PostgreSQL 16 service container with GAP/SLA and Lean 4 to verify the live end-to-end promotion pipeline.

---

## 5. Repository Layout

```text
.
├── .github/workflows/ci.yml           # Offline matrix + live GAP/Lean4/Postgres CI
├── Dockerfile                         # Python 3.12 + GAP/SLA + Lean 4
├── docker-compose.yml                 # PostgreSQL 16 + worker + controller
├── pyproject.toml                     # Hatchling package config & optional extras
├── docs/                              # Project documentation
├── src/intertwiner/
│   ├── __init__.py
│   ├── cli.py                         # `intertwiner` CLI (init-db, worker, search, dashboard, train)
│   ├── blackboard_ast.py              # ExprAST canonicalizer, SHA-256 hashing, SymPy/GAP/Sage adapters
│   ├── blackboard_worker.py           # BlackboardGateway, VerificationGateDispatcher, base async worker
│   ├── unified_blackboard_worker.py   # UnifiedGateDispatcher & event-driven UnifiedAsyncBlackboardWorker
│   ├── blackboard_controller.py       # UCB1 + MAP-Elites outer search controller & repair compiler
│   ├── blackboard_dashboard.py        # Live Postgres & offline blob CLI leaderboard
│   ├── off_blackboard_store.py        # SHA-256 content-addressed NPZ/Parquet LocalArtifactStore
│   ├── gap_lie_verifier.py            # GAP Lie algebra, Jacobi, Killing inertia & Cartan verifier
│   ├── gap_sla_branching.py           # GAP SLA branching & exact 5-channel 4D anomaly engine
│   ├── gap_sla_chain.py               # Multi-step GUT breaking chain composer & U(1) Gram verifier
│   ├── lean4_verifier_plugin.py       # Zero-Mathlib Lean 4 reflective prover & axiom auditor
│   ├── lean4_sindy_conservation.py    # Universal Lean 4 conservation & symmetry commutator prover
│   ├── clifford_bridge_proposer.py    # Grade-resolved Cl(p,q) bivector embeddings & Casimirs
│   ├── clifford_spinor_bridge.py      # Brauer-Weyl Dirac/Weyl spinors & Schur commutant analyzer
│   ├── clifford_yukawa_higgs.py       # Cl(10,0) charge conjugation C, 10/120/126bar basis & little groups
│   ├── spin10_yukawa_observables.py   # Autograd-safe Cl(10,0) mass/seesaw & NO/IO NuFIT 6.0 chi2
│   ├── spin10_yukawa_optimizer.py     # Batched AdamW + elitist reseed + L-BFGS + basin-hopping sweep
│   ├── spin10_yukawa_blackboard.py    # 16-config NO/IO shooting controller & dual-bridge provenance
│   ├── rg_beta_generator.py           # Exact 1/2-loop gauge beta ExprAST & Leibniz jet prolongation
│   ├── rg_gauge_yukawa.py             # Coupled 1/2-loop SM+nuSM RG with sequential Takagi RHN decoupling
│   ├── rg_gauge_yukawa_blackboard.py  # Basis-invariant chain-rule jets & UV-IR M_Z round-trip gate
│   ├── spin10_unification_proton.py   # Two-stage PS/LR 2-loop unification & Super-K/Hyper-K d=6 proton decay
│   ├── spin10_leptogenesis_cosmo.py   # Flavored thermal leptogenesis eta_B, DESI sum(m_nu), 0nu2beta gates
│   ├── equivariant_simplicial_gnn.py  # SU(2) quaternion L-Exp simplicial GNN & Z2 Tanner Neural BP
│   ├── jet_sindy_poincare.py          # FP64 AI Poincare, variance-normalized SINDy & symmetry nullspace
│   ├── training_generators_base.py    # BaseTrainingGenerator, CounterexampleReplayBuffer, CheckpointStore
│   ├── clifford_yukawa_generator.py   # Clifford real-form & conditional RealNVP Yukawa flow trainer
│   ├── gnn_training_generator.py      # SU(2) 2-loop RG matching & multi-code CSS/qLDPC BP trainer
│   ├── sindy_training_generator.py    # 7-family dynamical curriculum & CEGAR SINDy pruner trainer
│   └── sql/
│       ├── 01_blackboard_schema.sql
│       ├── 02_artifact_blobs_migration.sql
│       ├── 03_indexes_and_immutability_migration.sql
│       ├── 04_schema_parity_and_index_alignment.sql
│       ├── 05_bridge_endpoint_hash_format.sql
│       ├── 06_pass_requires_granted_state.sql
│       ├── 07_bridge_endpoint_contract.sql
│       └── 08_exact_anomaly_declarations.sql
└── tests/
    ├── conftest.py
    ├── test_full_stack_integration.py
    └── test_training_generators.py
```
