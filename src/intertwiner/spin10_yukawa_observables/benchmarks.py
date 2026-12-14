from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import torch

TextureMode = Literal["M1_10_126", "M3_10_126_120_scpv", "full_10_126_120"]
NeutrinoOrdering = Literal["NO", "IO"]

# =============================================================================
# 1. GUT-Scale Target Benchmarks (Non-SUSY SM 2-Loop + NuFIT 6.0 IC19 NO / IO)
# =============================================================================

# Exact NuFIT 6.0 (2024, IC19 with SK atmospheric data) presets at M_Z.
# Note: when used as initial GUT-scale shooting targets, neutrino Delta m^2
# values are M_Z-scale references refined iteratively by RG shooting
# (Weinberg-operator running shifts Delta m^2 by ~50-80% between M_GUT and M_Z).
NUFIT60_PRESETS: dict[NeutrinoOrdering, dict[str, float]] = {
    "NO": {
        "dm21_sq_ev2": 7.49e-5,
        "err_dm21_sq": 0.19e-5,
        "dm3l_sq_ev2": +2.513e-3,          # Delta m^2_31 > 0
        "err_dm3l_sq": 0.020e-3,
        "pmns_sin2_12": 0.308,
        "err_pmns_sin2_12": 0.0115,
        "pmns_sin2_23": 0.470,
        "err_pmns_sin2_23": 0.0150,
        "pmns_sin2_13": 0.02215,
        "err_pmns_sin2_13": 0.00057,
        "pmns_delta_cp_rad": math.radians(212.0 - 360.0),  # -148 deg
        "err_pmns_delta_cp_rad": math.radians(34.0),       # NuFIT 6.0 IC19 + SK-atm ~1sigma
    },
    "IO": {
        "dm21_sq_ev2": 7.49e-5,
        "err_dm21_sq": 0.19e-5,
        "dm3l_sq_ev2": -2.484e-3,          # Delta m^2_32 < 0
        "err_dm3l_sq": 0.020e-3,
        "pmns_sin2_12": 0.308,
        "err_pmns_sin2_12": 0.0115,
        "pmns_sin2_23": 0.550,
        "err_pmns_sin2_23": 0.0135,
        "pmns_sin2_13": 0.02231,
        "err_pmns_sin2_13": 0.00056,
        "pmns_delta_cp_rad": math.radians(274.0 - 360.0),  # -86 deg
        "err_pmns_delta_cp_rad": math.radians(25.0),       # NuFIT 6.0 IC19 + SK-atm ~1sigma
    },
}

@dataclass(frozen=True)
class GUTTargetBenchmarks:
    """
    Non-SUSY SM 2-loop fermion Yukawa targets at M_GUT = 2e16 GeV
    (Antusch & Maurer, JHEP 11 (2013) 115, v_EW = 174.104 GeV) and
    NuFIT 6.0 (IC19 + SK-atm) M_Z neutrino reference parameters for Normal
    or Inverted Ordering (intended as initial UV targets refined by RG shooting).
    """
    v_ew_gev: float = 174.104
    ordering: NeutrinoOrdering = "NO"

    # Non-SUSY SM 2-loop running Yukawa couplings at M_GUT = 2e16 GeV (Antusch-Maurer 2013)
    # Note: y_b(M_GUT) ~ 5.70e-3 => m_b/m_tau ~ 0.555 in non-SUSY SM.
    y_u: tuple[float, float, float] = (2.80e-6, 1.41e-3, 0.405)
    y_d: tuple[float, float, float] = (6.56e-6, 1.30e-4, 5.70e-3)
    y_e: tuple[float, float, float] = (2.8691e-6, 6.0337e-4, 1.028e-2)

    rel_err_u: tuple[float, float, float] = (0.20, 0.03, 0.02)
    rel_err_d: tuple[float, float, float] = (0.10, 0.07, 0.02)
    rel_err_e: tuple[float, float, float] = (0.01, 0.01, 0.01)

    # Quark CKM at M_GUT = 2e16 GeV (non-SUSY SM 2-loop running; PDG 2024 delta_CKM = 1.144 +/- 0.027 rad
    # is RG-invariant to < 0.05 deg, while both s23 and s13 run up by ~1.17x so J scales by ~1.37x -> 4.07e-5)
    ckm_s12: float = 0.2254
    ckm_s23: float = 0.0485
    ckm_s13: float = 0.00420
    ckm_J: float = 4.07e-5
    ckm_delta_rad: float = 1.144
    err_ckm_s12: float = 0.0010
    err_ckm_s23: float = 0.0010
    err_ckm_s13: float = 0.00020
    err_ckm_J: float = 0.15e-5
    err_ckm_delta_rad: float = 0.027

    # NuFIT 6.0 (IC19 + SK-atm) M_Z neutrino defaults (Normal Ordering; use .nufit60("IO") for IO)
    dm21_sq_ev2: float = 7.49e-5
    dm3l_sq_ev2: float = +2.513e-3       # +dm31_sq (NO) or -|dm32_sq| (IO)
    err_dm21_sq: float = 0.19e-5
    err_dm3l_sq: float = 0.020e-3
    pmns_sin2_12: float = 0.308
    pmns_sin2_23: float = 0.470
    pmns_sin2_13: float = 0.02215
    err_pmns_sin2_12: float = 0.0115
    err_pmns_sin2_23: float = 0.0150
    err_pmns_sin2_13: float = 0.00057

    pmns_delta_cp_rad: float = math.radians(212.0 - 360.0)
    err_pmns_delta_cp_rad: float = math.radians(34.0)
    weight_pmns_J: float = 0.0

    # Representation-aware perturbativity bounds (unit-Frobenius ||E_R||_F = 1 basis):
    #   - 10_H: k_{10,u} = k_{10,d} = 1/sqrt(8), so Y_{10}^{lit} = Y_{10} / sqrt(8)
    #     (M_{u,d,e,nu} = (1/sqrt(8)) Y_{10} v_{10}).
    #   - 126bar_H: k_{126,u} = k_{126,d} = 1/sqrt(24) for quarks (-3/sqrt(24) = -sqrt(3/8)
    #     for leptons), while k_{126,R} = k_{126,L} = 1 (M_R = Y_{126} v_R = f_R v_R).
    #     Because the 1-loop Delta_R(10,1,3) Majorana self-coupling enters beta(f_R) with
    #     multiplicity 6 (6 f_R f_R^dag f_R / (16 pi^2)), requiring 6 ||Y_{126}||_2^2 / (4 pi) <= 1
    #     gives the tighter representation-aware bound ||Y_{126}||_2 <= sqrt(4*pi/6) ~ 1.447.
    #   - SM-level Yukawas Y_f = M_f / v_EW (f = u, d, e, nu) are bounded directly by
    #     max_sm_yukawa = sqrt(4*pi).
    max_yukawa_entry: float = math.sqrt(4.0 * math.pi)
    max_yukawa_126_spec: float = math.sqrt(4.0 * math.pi / 6.0)
    max_sm_yukawa: float = math.sqrt(4.0 * math.pi)
    min_mr1_gev: float = 1e9
    max_mr3_gev: float = 1e15

    def max_yukawa_for_rep(self, rep_key: str) -> float:
        """Return representation-aware spectral/entry perturbativity bound for Y10/Y126/Y120."""
        if rep_key == "Y126":
            return min(self.max_yukawa_entry, self.max_yukawa_126_spec)
        return self.max_yukawa_entry

    @classmethod
    def nufit60(
        cls,
        ordering: NeutrinoOrdering = "NO",
        *,
        weight_pmns_J: float = 0.0,
        **overrides: float,
    ) -> GUTTargetBenchmarks:
        preset: dict[str, float] = dict(NUFIT60_PRESETS[ordering])
        preset.update(overrides)
        return cls(
            ordering=ordering,
            weight_pmns_J=weight_pmns_J,
            dm21_sq_ev2=preset["dm21_sq_ev2"],
            dm3l_sq_ev2=preset["dm3l_sq_ev2"],
            err_dm21_sq=preset["err_dm21_sq"],
            err_dm3l_sq=preset["err_dm3l_sq"],
            pmns_sin2_12=preset["pmns_sin2_12"],
            pmns_sin2_23=preset["pmns_sin2_23"],
            pmns_sin2_13=preset["pmns_sin2_13"],
            err_pmns_sin2_12=preset["err_pmns_sin2_12"],
            err_pmns_sin2_23=preset["err_pmns_sin2_23"],
            err_pmns_sin2_13=preset["err_pmns_sin2_13"],
            pmns_delta_cp_rad=preset["pmns_delta_cp_rad"],
            err_pmns_delta_cp_rad=preset["err_pmns_delta_cp_rad"],
        )

    def with_ordering(self, ordering: NeutrinoOrdering) -> GUTTargetBenchmarks:
        """Preserve custom quark/lepton/CKM targets while swapping only the NuFIT 6.0 sector."""
        if ordering == self.ordering:
            return self
        preset = NUFIT60_PRESETS[ordering]
        return dataclasses.replace(
            self,
            ordering=ordering,
            dm21_sq_ev2=preset["dm21_sq_ev2"],
            dm3l_sq_ev2=preset["dm3l_sq_ev2"],
            err_dm21_sq=preset["err_dm21_sq"],
            err_dm3l_sq=preset["err_dm3l_sq"],
            pmns_sin2_12=preset["pmns_sin2_12"],
            pmns_sin2_23=preset["pmns_sin2_23"],
            pmns_sin2_13=preset["pmns_sin2_13"],
            err_pmns_sin2_12=preset["err_pmns_sin2_12"],
            err_pmns_sin2_23=preset["err_pmns_sin2_23"],
            err_pmns_sin2_13=preset["err_pmns_sin2_13"],
            pmns_delta_cp_rad=preset["pmns_delta_cp_rad"],
            err_pmns_delta_cp_rad=preset["err_pmns_delta_cp_rad"],
        )

    @property
    def dm31_sq_ev2(self) -> float:
        """Backwards-compatible alias: exact dm31_sq for NO, dm32_sq + dm21_sq for IO."""
        return self.dm3l_sq_ev2 if self.ordering == "NO" else (self.dm3l_sq_ev2 + self.dm21_sq_ev2)

    @property
    def m_u_gev(self) -> tuple[float, float, float]:
        return (self.y_u[0] * self.v_ew_gev, self.y_u[1] * self.v_ew_gev, self.y_u[2] * self.v_ew_gev)

    @property
    def m_d_gev(self) -> tuple[float, float, float]:
        return (self.y_d[0] * self.v_ew_gev, self.y_d[1] * self.v_ew_gev, self.y_d[2] * self.v_ew_gev)

    @property
    def m_e_gev(self) -> tuple[float, float, float]:
        return (self.y_e[0] * self.v_ew_gev, self.y_e[1] * self.v_ew_gev, self.y_e[2] * self.v_ew_gev)

# =============================================================================
# 2. Differentiable Cl(10,0) Mass-Matrix & Seesaw Extractor (Batched complex128)
# =============================================================================

@dataclass(frozen=True)
class ExtractedMassMatrices:
    M_u: torch.Tensor            # (..., 3, 3) GeV
    M_d: torch.Tensor            # (..., 3, 3) GeV
    M_e: torch.Tensor            # (..., 3, 3) GeV
    M_nu_D: torch.Tensor         # (..., 3, 3) GeV
    M_R: torch.Tensor            # (..., 3, 3) GeV (symmetric)
    M_L: torch.Tensor            # (..., 3, 3) GeV (symmetric)
    M_nu_light_ev: torch.Tensor  # (..., 3, 3) eV  (symmetric)
    color_universality_err: torch.Tensor  # (...) float64
    m_R_sv: torch.Tensor | None = None  # optional cached ascending singular values of M_R (..., 3)
