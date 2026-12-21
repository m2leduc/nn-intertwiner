# nn-intertwiner

**A compact, single-GPU neuro-symbolic system for out-of-distribution mathematical bridge discovery toward Grand Unified Theories (GUT).**

`nn-intertwiner` pairs a lightweight AST transformer with three neuro-symbolic engines to search for structural connections across quantum error correction (QEC), Standard Model gauge structures, coset spaces, and unification candidates—without the footprint or failure modes of a full-scale LLM.

In representation theory, an *intertwiner* is a structure-preserving map between representations. This project treats unification search the same way: discovering and validating cross-domain mathematical bridges that generalize outside the training distribution.

## Core Architecture

* **AST Transformer:** Operates directly on typed mathematical syntax trees rather than flat token streams, trading LLM scale for structural inductive bias and single-GPU trainability.
* **Three Neuro-Symbolic Engines:** Couple learned neural proposals with exact symbolic manipulation and algebraic constraints so exploration stays grounded in valid mathematics.
* **OOD Bridge Discovery:** Searches beyond the training distribution for invariant-preserving maps, embeddings, and structural equivalences linking QEC, gauge theory, and coset geometry toward a complete GUT.

## Design Goals

* **Single-GPU native:** End-to-end training, search, and inference on a single local GPU.
* **Structure over scale:** Uses syntax-tree representations and algebraic invariants instead of brute-force text modeling.
* **Verifiable extrapolation:** Treats every OOD proposal as a formal hypothesis subject to exact symbolic verification rather than statistical fluency.

## Documentation & Manuscript

- **Technical documentation:** [`docs/README.md`](docs/README.md) (architecture, blackboard schema, verification/Lean 4 pipeline, physics engines, CLI & testing).
- **Companion manuscript sources:** [`paper/README.md`](paper/README.md) (`paper/main.tex`, modular sections, tables, figures, and figure generator [`scripts/generate_paper_figures.py`](scripts/generate_paper_figures.py); compiled PDF is kept out of git).
- **Archived evidence & checkpoints (`v0.1.0`):** Zenodo Dataset [`10.5281/zenodo.25465259`](https://doi.org/10.5281/zenodo.25465259) (reports, replay buffers, content-addressed blobs, verified 341-theorem Lean 4 proof export, and model checkpoints).

## Citation

Please cite via [`CITATION.cff`](CITATION.cff) (Martin Leduc, ORCID [`0009-0004-7104-8842`](https://orcid.org/0009-0004-7104-8842)):
- **Software (all versions, Concept DOI):** [`10.5281/zenodo.25465160`](https://doi.org/10.5281/zenodo.25465160)
- **Software (`v0.1.0`):** [`10.5281/zenodo.25465161`](https://doi.org/10.5281/zenodo.25465161)
- **Research data & checkpoints (`v0.1.0`):** [`10.5281/zenodo.25465259`](https://doi.org/10.5281/zenodo.25465259)

## Licensing

Three tiers apply to this repository:

- **Code, PostgreSQL schemas, scripts, and Lean 4 proofs** — Apache-2.0 (see `LICENSE`).
- **Research-data artifacts** (`blackboard_blobs/`, `blackboard_checkpoints/`, `checkpoints.txt`, and equivalent result JSON/NPZ) — CC-BY-4.0 (see `LICENSE-data`).
- **Paper manuscript, figures, and tables** (`paper/`) — © 2026 Martin Leduc, all rights reserved (see `paper/LICENSE`); figures and tables can be regenerated from the Apache-2.0-licensed generator scripts.

