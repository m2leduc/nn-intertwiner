# `intertwiner` — Module Dependency Summary

Package root: `src/intertwiner/` (28 functional Python modules, `__init__.py`, and `sql/` PostgreSQL schemas).  
Core runtime deps: `numpy`, `scipy`, `sympy`, `pydantic`, `torch`; optional: `psycopg`, `pyarrow`, `pysindy`, `ripser`, plus external `gap` and `lean` binaries.

## Architecture & Dependency Flow

```mermaid
flowchart TB
    CLI["cli (lazy dispatch) · blackboard_dashboard"]
    ORCH["unified_blackboard_worker · blackboard_controller · blackboard_worker"]
    STORE["off_blackboard_store · sql/ (PostgreSQL DDL)"]
    GENS["training_generators_base · gnn_training_generator · sindy_training_generator · clifford_yukawa_generator"]
    LEAN["lean4_verifier_plugin · lean4_sindy_conservation"]
    PHYS["spin10_yukawa_blackboard · rg_gauge_yukawa_blackboard · rg_gauge_yukawa<br/>spin10_unification_proton · spin10_leptogenesis_cosmo · spin10_yukawa_observables · spin10_yukawa_optimizer"]
    CLIF["clifford_yukawa_higgs · clifford_spinor_bridge · clifford_bridge_proposer"]
    DISC["equivariant_simplicial_gnn · jet_sindy_poincare · rg_beta_generator"]
    LIE["gap_sla_chain · gap_sla_branching · gap_lie_verifier"]
    AST["blackboard_ast (foundation)"]

    CLI --> ORCH & GENS & STORE & PHYS
    ORCH --> LEAN & PHYS & CLIF & DISC & LIE & AST
    GENS --> ORCH & STORE & PHYS & CLIF & DISC
    LEAN --> ORCH & DISC & LIE & AST
    STORE <--> PHYS
    STORE --> DISC
    PHYS --> CLIF & DISC & AST
    CLIF --> DISC & LIE & AST
    DISC --> LIE & AST
    LIE --> AST
```

## Module Dependency Matrix

| Subsystem | Module | Direct Internal Imports (`intertwiner.*`) | Key External Deps |
| :--- | :--- | :--- | :--- |
| **AST & Lie/GAP** | `blackboard_ast` | *(none — leaf foundation)* | `pydantic`, `sympy` |
| | `gap_lie_verifier` | `blackboard_ast` | `pydantic`, `gap` (CLI) |
| | `gap_sla_branching` | `gap_lie_verifier` | `pydantic`, `gap` (CLI) |
| | `gap_sla_chain` | `gap_lie_verifier`, `gap_sla_branching` | `pydantic`, `gap` (CLI) |
| **Discovery & GNN** | `rg_beta_generator` | `blackboard_ast`, `gap_sla_branching`, `gap_sla_chain` | `numpy`, `scipy`, `pydantic` |
| | `jet_sindy_poincare` | `blackboard_ast`, `gap_lie_verifier`, `gap_sla_branching`, `gap_sla_chain`, `rg_beta_generator` | `numpy`, `torch`, `pysindy`, `ripser`, `pydantic` |
| | `equivariant_simplicial_gnn` | `gap_lie_verifier`, `jet_sindy_poincare`, `rg_beta_generator` | `numpy`, `torch`, `pydantic` |
| **Clifford & Spin(10)** | `clifford_bridge_proposer` | `blackboard_ast`, `gap_lie_verifier`, `jet_sindy_poincare` | `numpy`, `torch` |
| | `clifford_spinor_bridge` | `blackboard_ast`, `clifford_bridge_proposer`, `gap_lie_verifier`, `jet_sindy_poincare` | `numpy`, `torch` |
| | `clifford_yukawa_higgs` | `blackboard_ast`, `clifford_bridge_proposer`, `clifford_spinor_bridge` | `numpy`, `torch` |
| | `rg_gauge_yukawa` | `spin10_yukawa_blackboard`, *lazy:* `spin10_unification_proton` | `numpy`, `scipy` |
| | `spin10_yukawa_observables` | `clifford_yukawa_higgs`, *lazy:* `rg_gauge_yukawa` | `numpy`, `torch` |
| | `spin10_yukawa_optimizer` | `clifford_yukawa_higgs`, `spin10_yukawa_observables`, *lazy:* `clifford_yukawa_generator` | `numpy`, `torch` |
| | `spin10_unification_proton` | `blackboard_ast`, `clifford_bridge_proposer`, `rg_gauge_yukawa`, `spin10_yukawa_blackboard` | `numpy` |
| | `spin10_leptogenesis_cosmo` | `blackboard_ast`, `clifford_bridge_proposer`, `rg_gauge_yukawa`, `spin10_yukawa_blackboard`, `spin10_yukawa_observables` | `numpy`, `scipy` |
| | `rg_gauge_yukawa_blackboard` | `blackboard_ast`, `clifford_bridge_proposer`, `jet_sindy_poincare`, `rg_beta_generator`, `rg_gauge_yukawa`, `spin10_unification_proton`, `spin10_yukawa_blackboard`, `spin10_yukawa_observables` | `numpy`, `sympy` |
| | `spin10_yukawa_blackboard` | `blackboard_ast`, `blackboard_controller`, `blackboard_worker`, `clifford_bridge_proposer`, `clifford_yukawa_higgs`, `off_blackboard_store`, `rg_gauge_yukawa_blackboard`, `spin10_yukawa_observables`, `spin10_yukawa_optimizer`, *lazy:* `clifford_yukawa_generator`, `spin10_leptogenesis_cosmo`, `training_generators_base` | `numpy`, `torch` |
| **Lean 4** | `lean4_verifier_plugin` | `blackboard_ast`, `blackboard_worker`, `equivariant_simplicial_gnn`, `gap_lie_verifier`, `jet_sindy_poincare` | `psycopg`, `pydantic`, `sympy`, `lean` (CLI) |
| | `lean4_sindy_conservation` | `blackboard_ast`, `blackboard_worker`, `gap_lie_verifier`, `jet_sindy_poincare`, `lean4_verifier_plugin` | `sympy` |
| **Blackboard & UI** | `off_blackboard_store` | `rg_beta_generator`, `rg_gauge_yukawa`, `rg_gauge_yukawa_blackboard`, `spin10_yukawa_blackboard` | `numpy`, `psycopg`, `pyarrow` |
| | `blackboard_worker` | `blackboard_ast`, `clifford_bridge_proposer`, `clifford_yukawa_higgs`, `equivariant_simplicial_gnn`, `gap_lie_verifier`, `gap_sla_branching`, `gap_sla_chain`, `jet_sindy_poincare`, `rg_beta_generator` | `psycopg`, `torch`, `numpy` |
| | `blackboard_controller` | `blackboard_worker`, `clifford_spinor_bridge`, `clifford_yukawa_higgs`, `equivariant_simplicial_gnn`, `gap_lie_verifier`, `gap_sla_branching`, `gap_sla_chain`, `jet_sindy_poincare` | `psycopg`, `torch`, `numpy` |
| | `unified_blackboard_worker` | `blackboard_worker`, `lean4_sindy_conservation`, `spin10_yukawa_blackboard` | `asyncio` |
| | `blackboard_dashboard` | `blackboard_ast`, `off_blackboard_store`, `rg_gauge_yukawa`, `rg_gauge_yukawa_blackboard`, `spin10_leptogenesis_cosmo`, `spin10_unification_proton`, `spin10_yukawa_blackboard`, `spin10_yukawa_observables` | `psycopg`, `numpy`, `http` (stdlib) |
| | `cli` | *lazy:* `blackboard_controller`, `blackboard_dashboard`, `clifford_bridge_proposer`, `clifford_yukawa_generator`, `clifford_yukawa_higgs`, `equivariant_simplicial_gnn`, `gnn_training_generator`, `off_blackboard_store`, `sindy_training_generator`, `spin10_yukawa_blackboard`, `spin10_yukawa_observables`, `training_generators_base`, `unified_blackboard_worker` | `argparse` |
| **Training Gens** | `training_generators_base` | `blackboard_controller`, `off_blackboard_store` | `psycopg`, `torch` |
| | `gnn_training_generator` | `blackboard_controller`, `equivariant_simplicial_gnn`, `off_blackboard_store`, `training_generators_base` | `numpy`, `scipy`, `torch` |
| | `sindy_training_generator` | `blackboard_controller`, `off_blackboard_store`, `rg_beta_generator`, `rg_gauge_yukawa`, `training_generators_base` | `numpy`, `torch` |
| | `clifford_yukawa_generator` | `blackboard_controller`, `clifford_bridge_proposer`, `clifford_yukawa_higgs`, `off_blackboard_store`, `rg_gauge_yukawa`, `spin10_yukawa_blackboard`, `spin10_yukawa_observables`, `training_generators_base`, *lazy:* `spin10_leptogenesis_cosmo` | `numpy`, `scipy`, `torch` |

## Key Coupling Notes
- **Clean DAG bottom half**: `blackboard_ast` → `gap_*` → `rg_beta_generator` → `jet_sindy_poincare` → `equivariant_simplicial_gnn` / `clifford_*` form an acyclic dependency core.
- **Spin(10) / Store cycles**: `spin10_yukawa_blackboard`, `rg_gauge_yukawa`, `rg_gauge_yukawa_blackboard`, `spin10_unification_proton`, and `off_blackboard_store` have mutual imports (partially broken via function-level lazy imports in `rg_gauge_yukawa`, `spin10_yukawa_observables`, `spin10_yukawa_optimizer`, and `spin10_yukawa_blackboard`).
- **Lazy CLI**: `cli.py` defers all 13 internal module imports until subcommand dispatch, keeping `intertwiner --help` fast and dependency-light.
