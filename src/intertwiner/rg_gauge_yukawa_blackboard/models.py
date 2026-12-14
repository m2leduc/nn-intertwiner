from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Literal

from intertwiner.blackboard_ast import (
    ExprAST,
)
from intertwiner.clifford_bridge_proposer import (
    BridgeMorphism,
)
from intertwiner.rg_beta_generator import JetSpaceSample, RGFlowSample
from intertwiner.rg_gauge_yukawa import (
    CoupledRGResult,
)
from intertwiner.spin10_unification_proton import (
    ProtonDecayReport,
    TwoStageUnificationResult,
)
from intertwiner.spin10_yukawa_observables import NUFIT60_PRESETS, NeutrinoOrdering

ObservableSubset = Literal["loop_traces", "full_flavor_invariants"]

# =============================================================================
# 1. Exact 1-Loop & 2-Loop Coupled Gauge-Yukawa-Quartic ExprAST System
# =============================================================================

@dataclass(frozen=True)
class CoupledBetaASTBundle:
    include_neutrino_yukawa: bool
    symbol_names: tuple[str, ...]
    beta_asts_1loop: dict[str, ExprAST]
    beta_hashes_1loop: dict[str, str]
    beta_asts_2loop: dict[str, ExprAST]
    beta_hashes_2loop: dict[str, str]

# =============================================================================
# 3. Low-Energy MS-bar(M_Z) Benchmarks, UV-IR Round-Trip Gate & Target Shooting
# =============================================================================

@dataclass(frozen=True)
class LowEnergyMZBenchmarks:
    """
    SM MS-bar running masses and gauge/quartic couplings at mu = M_Z
    (Antusch & Maurer, JHEP 11 (2013) 115) and NuFIT 6.0 (IC19 + SK-atm)
    oscillation targets for Normal or Inverted Ordering.
    """
    mu_mz_gev: float = 91.1876
    v_ew_gev: float = 174.104
    ordering: NeutrinoOrdering = "NO"

    g1_mz: float = 0.461425
    g2_mz: float = 0.65184
    g3_mz: float = 1.2143
    lam_mz: float = 0.1291
    err_g1_mz: float = 0.0020
    err_g2_mz: float = 0.0030
    err_g3_mz: float = 0.0060
    err_lam_mz: float = 0.0100

    m_u_mz_gev: tuple[float, float, float] = (1.27e-3, 0.619, 171.7)
    m_d_mz_gev: tuple[float, float, float] = (2.90e-3, 0.055, 2.89)
    m_e_mz_gev: tuple[float, float, float] = (4.8657e-4, 0.102718, 1.74624)

    rel_err_u: tuple[float, float, float] = (0.20, 0.03, 0.015)
    rel_err_d: tuple[float, float, float] = (0.10, 0.07, 0.02)
    rel_err_e: tuple[float, float, float] = (0.01, 0.01, 0.01)

    ckm_s12: float = 0.22500
    ckm_s23: float = 0.04182
    ckm_s13: float = 0.00369
    ckm_J: float = 3.08e-5
    ckm_delta_rad: float = 1.144
    err_ckm_s12: float = 0.0010
    err_ckm_s23: float = 0.0010
    err_ckm_s13: float = 0.00018
    err_ckm_J: float = 0.15e-5
    err_ckm_delta_rad: float = 0.027

    # NuFIT 6.0 (IC19 + SK-atm) defaults (NO; call .nufit60("IO") for Inverted Ordering)
    dm21_sq_ev2: float = 7.49e-5
    dm3l_sq_ev2: float = +2.513e-3
    err_dm21_sq: float = 0.19e-5
    err_dm3l_sq: float = 0.020e-3
    pmns_sin2_12: float = 0.308
    pmns_sin2_23: float = 0.470
    pmns_sin2_13: float = 0.02215
    err_pmns_sin2_12: float = 0.0115
    err_pmns_sin2_23: float = 0.0150
    err_pmns_sin2_13: float = 0.00057

    @classmethod
    def nufit60(
        cls, ordering: NeutrinoOrdering = "NO", **overrides: float
    ) -> LowEnergyMZBenchmarks:
        _skip = {"pmns_delta_cp_rad", "err_pmns_delta_cp_rad"}
        preset: dict[str, Any] = {
            k: v for k, v in NUFIT60_PRESETS[ordering].items() if k not in _skip
        }
        preset.update(overrides)
        return cls(ordering=ordering, **preset)

    def with_ordering(self, ordering: NeutrinoOrdering) -> LowEnergyMZBenchmarks:
        if ordering == self.ordering:
            return self
        _skip = {"pmns_delta_cp_rad", "err_pmns_delta_cp_rad"}
        preset: dict[str, Any] = {
            k: v for k, v in NUFIT60_PRESETS[ordering].items() if k not in _skip
        }
        return dataclasses.replace(self, ordering=ordering, **preset)

@dataclass(frozen=True)
class UVToIRRoundTripReport:
    rg_result: CoupledRGResult
    chi2_mz_total: float
    chi2_mz_breakdown: dict[str, float]
    min_higgs_lambda: float
    min_higgs_lambda_mu_gev: float
    max_threshold_continuity_err: float
    rg_samples: tuple[RGFlowSample, ...]
    jet_samples: tuple[JetSpaceSample, ...]
    bridge: BridgeMorphism
    bridge_hash: str
    accepted: bool
    unification: TwoStageUnificationResult | None = None
    proton_decay: ProtonDecayReport | None = None
    jet_segments: tuple[tuple[JetSpaceSample, ...], ...] = ()
