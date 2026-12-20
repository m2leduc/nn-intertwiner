from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from intertwiner.blackboard_ast import (
    ExactRational,
    ExprAST,
)
from intertwiner.rg_beta_generator import JetSpaceSample

logger = logging.getLogger(__name__)

# =============================================================================
# 1. Blackboard DynamicalInvariantSpec Schema (Matches Shared Blackboard)
# =============================================================================

class SymbolDecl(BaseModel):
    name: str
    domain: Literal["real", "complex", "integer", "gf2", "clifford_blade", "pauli", "lie_gen"] = "real"
    grade: int | None = None
    group_ref: str | None = None
    irrep_dynkin: list[int] | None = None
    scaling_dim: ExactRational | None = None

class SymmetryGenerator(BaseModel):
    name: str
    vector_field_ast: dict[str, ExprAST]
    commutator_residual_inf: float

class CandidateInvariant(BaseModel):
    expr: ExprAST
    complexity_nodes: int
    max_drift_dh_dt: float
    is_hilbert_weyl_basis: bool = False

class DynamicalInvariantSpec(BaseModel):
    source_complex_hash: str | None = None
    phase_symbols: list[SymbolDecl]
    jet_order: int
    ambient_dim: int
    intrinsic_dim_est: float
    invariant_count_gap: int
    noise_scale_plateau: tuple[float, float]
    vector_field_ast: dict[str, ExprAST] | None = None
    symmetry_generators: list[SymmetryGenerator] = Field(default_factory=list)
    structure_constants: dict[str, ExactRational] | None = None
    conserved_invariants: list[CandidateInvariant] = Field(default_factory=list)
    lyapunov_spectrum: list[float] = Field(default_factory=list)
    koopman_eigenvalues: list[tuple[float, float]] = Field(default_factory=list)
    betti_numbers: list[int] = Field(default_factory=list)

def hash_dynamical_spec(spec: DynamicalInvariantSpec) -> str:
    payload = spec.model_dump(mode="json")
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(b"dynspec:v1:" + raw).hexdigest()

# =============================================================================
# 2. JetSpaceSample Dataset Packing & Monomial/Laurent Feature Library
# =============================================================================

@dataclass(frozen=True)
class JetDataset:
    symbol_names: tuple[str, ...]
    jet_order: int
    t_list: tuple[np.ndarray, ...]      # Per-trajectory scale_log_mu arrays
    x_list: tuple[np.ndarray, ...]      # Per-trajectory (T_i, N) FP64 arrays
    xdot_list: tuple[np.ndarray, ...]   # Per-trajectory (T_i, N) FP64 arrays
    x_all: np.ndarray                   # Stacked (M, N)
    xdot_all: np.ndarray                # Stacked (M, N)

    @property
    def ambient_dim(self) -> int:
        return len(self.symbol_names)

def pack_jet_trajectories(
    trajectories: Sequence[Sequence[JetSpaceSample]],
    symbol_order: Sequence[str] | None = None,
) -> JetDataset:
    """Convert one or more JetSpaceSample trajectories into aligned FP64 arrays."""
    if not trajectories:
        raise ValueError("At least one non-empty JetSpaceSample trajectory is required.")
    for traj_idx, traj in enumerate(trajectories):
        if not traj:
            raise ValueError(
                f"Trajectory at index {traj_idx} is empty; all JetSpaceSample trajectories must be non-empty."
            )

    first = trajectories[0][0]
    names = tuple(symbol_order) if symbol_order is not None else tuple(sorted(first.jets.keys()))
    raw_jet_order = min(s.jet_order for traj in trajectories for s in traj)
    if raw_jet_order < 1:
        raise ValueError("JetSpaceSample trajectories require jet_order >= 1 (x and dx/dt).")
    if raw_jet_order > 1:
        logger.warning(
            "pack_jet_trajectories packs only order-1 jets (x, dx/dt); "
            "clamping jet_order from %d to 1.",
            raw_jet_order,
        )
        jet_order = 1
    else:
        jet_order = raw_jet_order

    t_list: list[np.ndarray] = []
    x_list: list[np.ndarray] = []
    xdot_list: list[np.ndarray] = []

    for traj in trajectories:
        t_arr = np.array([s.scale_log_mu for s in traj], dtype=np.float64)
        x_arr = np.array([[s.jets[n][0] for n in names] for s in traj], dtype=np.float64)
        xdot_arr = np.array([[s.jets[n][1] for n in names] for s in traj], dtype=np.float64)
        if not (np.all(np.isfinite(t_arr)) and np.all(np.isfinite(x_arr)) and np.all(np.isfinite(xdot_arr))):
            raise ValueError("JetSpaceSample trajectory contains non-finite values (NaN/Inf).")
        t_list.append(t_arr)
        x_list.append(x_arr)
        xdot_list.append(xdot_arr)

    return JetDataset(
        symbol_names=names,
        jet_order=jet_order,
        t_list=tuple(t_list),
        x_list=tuple(x_list),
        xdot_list=tuple(xdot_list),
        x_all=np.vstack(x_list),
        xdot_all=np.vstack(xdot_list),
    )
