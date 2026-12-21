# `intertwiner` Documentation

`intertwiner` (`nn-intertwiner`) is a single-GPU, certificate-gated neuro-symbolic physics stack for out-of-distribution (OOD) mathematical bridge discovery toward Grand Unified Theories (GUT). Rather than training a monolithic language model over physics text, it composes small, symmetry-constrained neural modules (25K–10M parameters) over an append-only, content-addressed symbolic blackboard verified by SymPy, GAP/SLA, and Lean 4.

## Documentation Map

| Guide | Contents |
| --- | --- |
| [Architecture & Design Principles](architecture.md) | Why modular neuro-symbolic engines beat monolithic LLMs, parameter scaling & grokking, OOD generalization, data regimes, and the four model-composition patterns. |
| [Symbolic Blackboard & Storage](blackboard-schema.md) | Content-addressed schema, `ExprAST` canonicalization and SHA-256 hashing, PostgreSQL epistemic state machine, cross-model collision indexing, and off-blackboard NPZ/Parquet blob storage. |
| [Verification & Formalization](verification-and-formalization.md) | GAP Lie-algebra classification, SLA branching & 5-channel anomaly checks, multi-step GUT chains, zero-Mathlib Lean 4 proof compilation, and the unified async verification worker. |
| [Physics Engines & Phenomenology](physics-engines.md) | Clifford/$\text{Spin}(10)$ spinor & Yukawa engines, NuFIT 6.0 NO/IO benchmarks, 1/2-loop coupled RG flows, two-stage Pati–Salam/Left–Right unification & proton decay, flavored leptogenesis & cosmology, equivariant simplicial/QEC GNNs, and Jet-Space SINDy / AI Poincaré. |
| [Search Loop & Training Generators](search-and-training.md) | UCB1 + MAP-Elites outer search controller, counterexample-to-repair compilation, UV–IR target shooting, and the three-family amortized training generators with CEGAR replay. |
| [Operations, CLI & Testing](operations-and-cli.md) | Installation, Docker Compose stack (PostgreSQL 16 + GAP/SLA + Lean 4), full `intertwiner` CLI reference, CLI dashboard, `pytest` offline/live suites, and CI workflows. |
| [Math review protocol](math-review-protocol.md) | Isolate a claim, verify it symbolically and probe its numerical limits. |
| [Scanner governance](scanner-governance.md) | Enforced rules, advisory findings, exception review, reproducible evidence and blind spots. |
| [Test selection](test-selection.md) | Choose local tests with short offline queries, expand for risk and preserve CI gates. |
| [Roadmap](roadmap.md) | Open physics completeness, neuro-symbolic autonomy, and repository engineering milestones. |
| [Companion Manuscript](../paper/README.md) | Modular LaTeX sources (`paper/main.tex`, sections, tables, figures), PDF build steps, and figure regeneration guide (`paper/LICENSE`: all rights reserved). |

## Quick Orientation

```mermaid
flowchart LR
    C["Outer Search Controller\n(UCB1 + MAP-Elites)"] -->|CONJECTURED| BB["Symbolic Blackboard\n(PostgreSQL + ExprAST Index)"]
    BB -->|LISTEN/NOTIFY| W["Unified Verification Worker\n(SymPy · GAP/SLA · PyTorch · Lean 4)"]
    W -->|VerificationCertificate| BB
    W -->|FAIL + Witness| FB["counterexample_feedback"]
    FB -->|Deterministic Repair| C
    FB -->|CEGAR Replay| TR["Training Generators\n(Clifford · GNN · SINDy)"]
    TR -->|SHA-256 Checkpoints| CS["Checkpoint & Blob Store\n(NPZ / Parquet / .pt)"]
    CS -->|Warm Starts & Weights| C
```

1. **Install locally:** `pip install -e ".[all]"` (see [Operations, CLI & Testing](operations-and-cli.md) for CUDA PyTorch and Docker setups).
2. **Run offline verification:** `pytest -v` exercises all core modules, training generators, and CLI entrypoints without requiring GAP, Lean 4, or PostgreSQL.
3. **Launch the full stack:** `docker compose up -d` starts PostgreSQL 16 with automatic DDL migrations, the unified verification worker, and the 4-arm NO/IO search controller.

> **Source Material:** These guides are organized from the original design transcript named `Neuro-SymbolicPhysicsStack.md`.
