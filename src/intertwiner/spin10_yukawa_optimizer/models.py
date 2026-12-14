from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from intertwiner.spin10_yukawa_observables import (
    NeutrinoOrdering,
    TextureMode,
)


class _NonFiniteLossError(Exception):
    """Internal sentinel raised inside L-BFGS closure on non-finite loss."""

# =============================================================================
# 1. Optimizer Configuration, Viability Gate & Result Dataclasses
# =============================================================================

@dataclass(frozen=True)
class OptimizerConfig:
    mode: TextureMode = "M1_10_126"
    ordering: NeutrinoOrdering = "NO"
    include_type_ii: bool = False
    weight_pmns_J: float = 0.0
    batch_size: int = 64
    adam_steps: int = 600
    adam_lr: float = 2.5e-2
    max_grad_norm: float = 15.0
    reseed_every: int = 150
    reseed_noise_scale: float = 0.12
    top_k_polish: int = 4
    lbfgs_steps: int = 80
    basin_hops: int = 3
    hop_noise_scale: float = 0.08
    reg_weight: float = 10.0
    seed: int = 42
    # Diagnostic-only single-sector lock (used by controlled scan scripts, never set by automatic repairs)
    locked_sign_sector: tuple[int, int, int, int] | None = None
    # Soft M3 batch-slot enrichment: preserves full 8-sector (x vL=+-1) coverage floor in leading slots
    priority_sign_sectors: tuple[tuple[int, int, int], ...] = ()

    @property
    def label(self) -> str:
        ss = "TypeI+II" if self.include_type_ii else "TypeI"
        cp = f"Jcp={self.weight_pmns_J:g}" if self.weight_pmns_J > 0 else "delta_pred"
        return f"{self.mode}|{self.ordering}|{ss}|{cp}"

@dataclass(frozen=True)
class ViabilityReport:
    max_yukawa_abs: float
    is_perturbative: bool
    color_universality_err: float
    mr1_gev: float
    mr3_gev: float
    leptogenesis_ok: bool
    sub_gut_mr_ok: bool
    type_ii_fraction: float
    sum_m_nu_ev: float
    all_gates_passed: bool
    max_yukawa_spec: float = 0.0

@dataclass(frozen=True)
class YukawaFitResult:
    config: OptimizerConfig
    chi2_total: float
    loss_total: float
    n_observables: int
    n_free_params: int
    chi2_breakdown: dict[str, float]
    viability: ViabilityReport
    # Extracted best-fit complex/real numpy arrays (ready for BridgeMorphism in Iteration 3)
    Y10: np.ndarray
    Y126: np.ndarray
    Y120: np.ndarray | None
    v10: np.ndarray
    v126: np.ndarray
    v120: np.ndarray | None
    M_u: np.ndarray
    M_d: np.ndarray
    M_e: np.ndarray
    M_nu_D: np.ndarray
    M_R: np.ndarray
    M_L: np.ndarray
    M_nu_light_ev: np.ndarray
    observables_summary: dict[str, Any]
    state_dict: dict[str, torch.Tensor]
    elapsed_sec: float
    n_effective_params: int = 0
    dof: int = 0
    is_underconstrained: bool = False
    v126_ew: np.ndarray | None = None
    v126_dr: np.ndarray | None = None
    v126_dl: np.ndarray | None = None
    secondary_fits: tuple[YukawaFitResult, ...] = ()
