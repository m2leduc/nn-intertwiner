from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

from intertwiner.clifford_yukawa_higgs import Spin10SMMassAnalyzer, Spin10YukawaBasis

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

    # Quark CKM at M_GUT = 2e16 GeV (non-SUSY SM 2-loop running)
    ckm_s12: float = 0.2254
    ckm_s23: float = 0.0485
    ckm_s13: float = 0.00420
    ckm_J: float = 3.56e-5
    err_ckm_s12: float = 0.0010
    err_ckm_s23: float = 0.0010
    err_ckm_s13: float = 0.00020
    err_ckm_J: float = 0.15e-5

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

    max_yukawa_entry: float = math.sqrt(4.0 * math.pi)
    min_mr1_gev: float = 1e9
    max_mr3_gev: float = 1e15

    @classmethod
    def nufit60(
        cls,
        ordering: NeutrinoOrdering = "NO",
        *,
        weight_pmns_J: float = 0.0,
        **overrides: float,
    ) -> GUTTargetBenchmarks:
        preset: dict[str, object] = dict(NUFIT60_PRESETS[ordering])
        preset.update(overrides)
        return cls(ordering=ordering, weight_pmns_J=weight_pmns_J, **preset)  # type: ignore[arg-type]

    def with_ordering(self, ordering: NeutrinoOrdering) -> GUTTargetBenchmarks:
        """Preserve custom quark/lepton/CKM targets while swapping only the NuFIT 6.0 sector."""
        if ordering == self.ordering:
            return self
        preset: dict[str, object] = dict(NUFIT60_PRESETS[ordering])
        return dataclasses.replace(self, ordering=ordering, **preset)  # type: ignore[arg-type]

    @property
    def dm31_sq_ev2(self) -> float:
        """Backwards-compatible alias: exact dm31_sq for NO, dm32_sq + dm21_sq for IO."""
        return self.dm3l_sq_ev2 if self.ordering == "NO" else (self.dm3l_sq_ev2 + self.dm21_sq_ev2)

    @property
    def m_u_gev(self) -> tuple[float, float, float]:
        return tuple(y * self.v_ew_gev for y in self.y_u)  # type: ignore[return-value]

    @property
    def m_d_gev(self) -> tuple[float, float, float]:
        return tuple(y * self.v_ew_gev for y in self.y_d)  # type: ignore[return-value]

    @property
    def m_e_gev(self) -> tuple[float, float, float]:
        return tuple(y * self.v_ew_gev for y in self.y_e)  # type: ignore[return-value]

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

class DifferentiableSpin10MassExtractor(nn.Module):
    """
    Pure-PyTorch differentiable counterpart to Spin10SMMassAnalyzer.
    Slices (..., 3, 3, 16, 16) Cl(10,0) Yukawa tensors directly on GPU/CPU
    without breaking autograd, and evaluates Type-I + Type-II seesaw M_nu_light.
    """

    phase_u: torch.Tensor
    phase_d: torch.Tensor
    phase_e: torch.Tensor
    phase_nuD: torch.Tensor
    phase_nuR: torch.Tensor
    phase_nuL: torch.Tensor
    v10_Hu: torch.Tensor
    v10_Hd: torch.Tensor
    v126_Su: torch.Tensor
    v126_Sd: torch.Tensor
    v126_DR: torch.Tensor
    v126_DL: torch.Tensor
    v120_neutral_basis: torch.Tensor
    _E10_t: torch.Tensor
    _E120_t: torch.Tensor
    _E126_t: torch.Tensor

    def __init__(self, basis: Spin10YukawaBasis) -> None:
        super().__init__()
        self.basis = basis
        sm = Spin10SMMassAnalyzer(basis)
        dev = basis.device

        self.u_L_slots = tuple(sm.u_L_slots)
        self.u_Rc_slots = tuple(sm.u_Rc_slots)
        self.d_L_slots = tuple(sm.d_L_slots)
        self.d_Rc_slots = tuple(sm.d_Rc_slots)
        self.e_L_slot = sm.e_L_slot
        self.e_Rc_slot = sm.e_Rc_slot
        self.nu_L_slot = sm.nu_L_slot
        self.nu_Rc_slot = sm.nu_Rc_slot

        self.register_buffer("phase_u", torch.tensor(sm._phase_u, dtype=torch.complex128, device=dev))
        self.register_buffer("phase_d", torch.tensor(sm._phase_d, dtype=torch.complex128, device=dev))
        self.register_buffer("phase_e", torch.tensor(sm._phase_e, dtype=torch.complex128, device=dev))
        self.register_buffer("phase_nuD", torch.tensor(sm._phase_nuD, dtype=torch.complex128, device=dev))
        self.register_buffer("phase_nuR", torch.tensor(sm._phase_nuR, dtype=torch.complex128, device=dev))
        self.register_buffer("phase_nuL", torch.tensor(sm._phase_nuL, dtype=torch.complex128, device=dev))
        self.register_buffer("_E10_t", basis.E10_t, persistent=False)
        self.register_buffer("_E120_t", basis.E120_t, persistent=False)
        self.register_buffer("_E126_t", basis.E126_t, persistent=False)

        # Cache canonical unit-norm (||M||_F == 1) SM-neutral VEV basis vectors in
        # (10_S, 120_A, 126bar_S). The 120_A basis is explicitly projected into
        # definite Y_H = +/-1/2 and Pati-Salam (1,2,2)/(15,2,2) eigenstates with
        # deterministic phase locking so real w120 * (i * Y120_antisym) guarantees
        # strictly Hermitian M_u, M_d, M_e, M_nu_D to machine precision (< 1e-13).
        self.register_buffer("v10_Hu", sm.canonical_vev_coords("Hu_10")["v10"].to(dev))
        self.register_buffer("v10_Hd", sm.canonical_vev_coords("Hd_10")["v10"].to(dev))
        self.register_buffer("v126_Su", sm.canonical_vev_coords("Sigma_u_126")["v126"].to(dev))
        self.register_buffer("v126_Sd", sm.canonical_vev_coords("Sigma_d_126")["v126"].to(dev))
        self.register_buffer("v126_DR", sm.canonical_vev_coords("Delta_R_126")["v126"].to(dev))
        self.register_buffer("v126_DL", sm.canonical_vev_coords("Delta_L_126")["v126"].to(dev))
        v120_canon = torch.stack(
            [
                sm.canonical_vev_coords("Phi_u_1_120")["v120"].to(dev),
                sm.canonical_vev_coords("Phi_u_15_120")["v120"].to(dev),
                sm.canonical_vev_coords("Phi_d_1_120")["v120"].to(dev),
                sm.canonical_vev_coords("Phi_d_15_120")["v120"].to(dev),
            ],
            dim=0,
        )
        self.register_buffer("v120_neutral_basis", v120_canon)

    @property
    def device(self) -> torch.device:
        return self.phase_u.device

    def _contract_vev_local(
        self,
        *,
        v10: torch.Tensor | None = None,
        v120: torch.Tensor | None = None,
        v126: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dev = self.device
        parts: list[torch.Tensor] = []
        if v10 is not None:
            parts.append(torch.einsum("...a,aij->...ij", v10.to(device=dev, dtype=torch.complex128), self._E10_t))
        if v120 is not None:
            parts.append(torch.einsum("...a,aij->...ij", v120.to(device=dev, dtype=torch.complex128), self._E120_t))
        if v126 is not None:
            parts.append(torch.einsum("...a,aij->...ij", v126.to(device=dev, dtype=torch.complex128), self._E126_t))
        if not parts:
            return torch.zeros((16, 16), dtype=torch.complex128, device=dev)
        out = parts[0]
        for p in parts[1:]:
            out = out + p
        return out

    def contract_multi_gen(
        self,
        *,
        Y10: torch.Tensor | None = None,
        v10: torch.Tensor | None = None,
        Y126: torch.Tensor | None = None,
        v126: torch.Tensor | None = None,
        v126_parts: Sequence[torch.Tensor | None] | None = None,
        Y120: torch.Tensor | None = None,
        v120: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Batched Cl(10,0) Yukawa contraction matching Spin10YukawaBasis.multi_generation_mass_matrix:
          Y_R: (..., 3, 3)  complex128
          v_R: (..., dim_R) complex128
          v126_parts: optional scale-separated 126bar_S VEV components (EW, Delta_R, Delta_L)
                      contracted separately into (..., 16, 16) before summing to prevent FP64
                      cancellation between O(10^14 GeV) Delta_R and O(10^-10 GeV) Delta_L.
          out: (..., 3, 3, 16, 16) complex128
        """
        dev = self.device
        terms: list[torch.Tensor] = []
        if Y10 is not None and v10 is not None:
            Y10_c = Y10.to(device=dev, dtype=torch.complex128)
            Y_sym = 0.5 * (Y10_c + Y10_c.transpose(-1, -2))
            M_v = self._contract_vev_local(v10=v10)  # (..., 16, 16)
            terms.append(torch.einsum("...fg,...ij->...fgij", Y_sym, M_v))

        if Y126 is not None:
            active_parts = [p for p in (v126_parts or ()) if p is not None]
            if active_parts:
                Y126_c = Y126.to(device=dev, dtype=torch.complex128)
                Y_sym = 0.5 * (Y126_c + Y126_c.transpose(-1, -2))
                M_v = self._contract_vev_local(v126=active_parts[0])
                for part in active_parts[1:]:
                    M_v = M_v + self._contract_vev_local(v126=part)
                terms.append(torch.einsum("...fg,...ij->...fgij", Y_sym, M_v))
            elif v126 is not None:
                Y126_c = Y126.to(device=dev, dtype=torch.complex128)
                Y_sym = 0.5 * (Y126_c + Y126_c.transpose(-1, -2))
                M_v = self._contract_vev_local(v126=v126)  # (..., 16, 16)
                terms.append(torch.einsum("...fg,...ij->...fgij", Y_sym, M_v))

        if Y120 is not None and v120 is not None:
            Y120_c = Y120.to(device=dev, dtype=torch.complex128)
            Y_sym = 0.5 * (Y120_c - Y120_c.transpose(-1, -2))
            M_v = self._contract_vev_local(v120=v120)  # (..., 16, 16)
            terms.append(torch.einsum("...fg,...ij->...fgij", Y_sym, M_v))
        if not terms:
            raise ValueError("Provide at least one (Y_R, v_R) pair.")
        out = terms[0]
        for t in terms[1:]:
            out = out + t
        return out

    def extract(
        self,
        M_yukawa: torch.Tensor,
        *,
        mr_tikhonov_gev: float = 1e-6,
    ) -> ExtractedMassMatrices:
        """Differentiably slice (..., 3, 3, 16, 16) into SM fermion & seesaw matrices."""
        M_u_cols = torch.stack(
            [M_yukawa[..., self.u_L_slots[c], self.u_Rc_slots[c]] / self.phase_u[c] for c in range(3)],
            dim=-3,
        )
        M_d_cols = torch.stack(
            [M_yukawa[..., self.d_L_slots[c], self.d_Rc_slots[c]] / self.phase_d[c] for c in range(3)],
            dim=-3,
        )
        M_u = M_u_cols.mean(dim=-3)
        M_d = M_d_cols.mean(dim=-3)

        err_u = torch.amax(torch.abs(M_u_cols - M_u.unsqueeze(-3)), dim=(-3, -2, -1))
        err_d = torch.amax(torch.abs(M_d_cols - M_d.unsqueeze(-3)), dim=(-3, -2, -1))
        color_err = torch.maximum(err_u, err_d)

        M_e = M_yukawa[..., self.e_L_slot, self.e_Rc_slot] / self.phase_e
        M_nu_D = M_yukawa[..., self.nu_L_slot, self.nu_Rc_slot] / self.phase_nuD
        M_R_raw = M_yukawa[..., self.nu_Rc_slot, self.nu_Rc_slot] / self.phase_nuR
        M_L_raw = M_yukawa[..., self.nu_L_slot, self.nu_L_slot] / self.phase_nuL

        M_R = 0.5 * (M_R_raw + M_R_raw.transpose(-1, -2))
        M_L = 0.5 * (M_L_raw + M_L_raw.transpose(-1, -2))

        # Exact Type-I + Type-II seesaw: M_nu = M_L - M_nu_D M_R^{-1} M_nu_D^T (in eV).
        # Use singular-value Tikhonov floor s / (s^2 + eps^2) rather than non-Hermitian
        # M_R + eps*I so complex symmetric eigenvalues near -eps cannot cause singularities.
        U_r, s_r, Vh_r = torch.linalg.svd(M_R)
        eps_sq = float(mr_tikhonov_gev) ** 2
        s_inv = (s_r / (s_r * s_r + eps_sq)).to(torch.complex128)
        M_R_inv = torch.matmul(
            Vh_r.conj().transpose(-1, -2) * s_inv.unsqueeze(-2),
            U_r.conj().transpose(-1, -2),
        )
        M_nu_gev = M_L - torch.matmul(torch.matmul(M_nu_D, M_R_inv), M_nu_D.transpose(-1, -2))
        M_nu_gev = 0.5 * (M_nu_gev + M_nu_gev.transpose(-1, -2))
        M_nu_light_ev = M_nu_gev * 1e9

        return ExtractedMassMatrices(
            M_u=M_u,
            M_d=M_d,
            M_e=M_e,
            M_nu_D=M_nu_D,
            M_R=M_R,
            M_L=M_L,
            M_nu_light_ev=M_nu_light_ev,
            color_universality_err=color_err,
        )

# =============================================================================
# 3. Differentiable Batched Spin(10) Yukawa Texture Parameterization
# =============================================================================

class BatchedSpin10YukawaTexture(nn.Module):
    """
    Batched (B parallel candidates) Cl(10,0) Yukawa texture parameterization under
    the holomorphic Peccei-Quinn U(1)_PQ symmetry (coupling 16_i 16_j to complex
    10_H, 126bar_H, and 120_H without conjugate 10_H^* / 120_H^* couplings):
      - M1_10_126          : Diagonal positive Y126 + complex symmetric Y10 + 4 EW/seesaw VEVs
      - M3_10_126_120_scpv : Real symmetric Y10 + diagonal positive Y126 + imaginary antisym Y120
                             (spontaneous CP violation; yields strictly Hermitian M_f)
      - full_10_126_120    : General complex symmetric Y10, Y126 + complex antisymmetric Y120

    All VEVs are strictly linear combinations of the unit-Frobenius-norm
    SU(3)_C x U(1)_em-neutral Cl(10,0) singlets, guaranteeing exact color & charge
    conservation and representation-unbiased EW normalization.

    Flat / redundant parameter directions:
      - EW VEV sphere normalization introduces 1 radial scaling flat direction.
      - Relative sector rescalings coupled by the unit-sphere EW norm leave physical
        mass matrices invariant (N_reps - 1 additional flat directions: 1 in M1,
        2 in M3), and full_10_126_120 carries the full 9D U(3) flavor-basis
        redundancy. Use ``effective_physical_param_count()`` for honest
        degrees-of-freedom accounting.
    """

    extractor: DifferentiableSpin10MassExtractor
    y126_diag_signs: torch.Tensor
    vL_sign: torch.Tensor

    def __init__(
        self,
        extractor: DifferentiableSpin10MassExtractor,
        *,
        batch_size: int = 1,
        mode: TextureMode = "M1_10_126",
        include_type_ii: bool = False,
        v_ew_gev: float = 174.104,
        seed: int = 42,
    ) -> None:
        super().__init__()
        # Store extractor without registering as a child nn.Module so state_dict()
        # contains only texture parameters and is not bloated with Clifford buffers.
        object.__setattr__(self, "extractor", extractor)
        self.batch_size = batch_size
        self.mode = mode
        self.include_type_ii = include_type_ii
        self.v_ew_gev = v_ew_gev
        dev = extractor.device

        # Draw initial parameters on CPU first so identical seeds match across CPU & CUDA
        g = torch.Generator(device="cpu").manual_seed(seed)

        def _randn(*shape: int) -> torch.Tensor:
            return torch.randn(shape, dtype=torch.float64, generator=g).to(dev)

        # In M3_10_126_120_scpv, real O(3) flavor rotations preserve the Sylvester inertia
        # (signs) of real symmetric Y126 and real v_L; cover all sign sectors across batch slots.
        if mode == "M3_10_126_120_scpv":
            sign_rows = [
                [1.0 if ((b >> k) & 1) == 0 else -1.0 for k in range(3)]
                for b in range(batch_size)
            ]
            vl_signs = [1.0 if ((b // 8) % 2 == 0) else -1.0 for b in range(batch_size)]
        else:
            sign_rows = [[1.0, 1.0, 1.0] for _ in range(batch_size)]
            vl_signs = [1.0 for _ in range(batch_size)]
        self.register_buffer("y126_diag_signs", torch.tensor(sign_rows, dtype=torch.float64, device=dev))
        self.register_buffer("vL_sign", torch.tensor(vl_signs, dtype=torch.float64, device=dev))

        # Y126 diagonal log-magnitudes (always positive in canonical M1/M3 basis)
        self.log_y126_diag = nn.Parameter(
            torch.tensor([-5.5, -3.5, -1.5], dtype=torch.float64, device=dev)
            .unsqueeze(0)
            .repeat(batch_size, 1)
            + 0.4 * _randn(batch_size, 3)
        )
        # Optional off-diagonal Y126 (active only in full_10_126_120)
        self.y126_off_re = nn.Parameter(torch.zeros(batch_size, 3, dtype=torch.float64, device=dev))
        self.y126_off_im = nn.Parameter(torch.zeros(batch_size, 3, dtype=torch.float64, device=dev))

        # Y10 symmetric 6 independent entries: (00, 11, 22, 01, 02, 12)
        y10_init = torch.tensor([1e-4, 5e-3, 0.35, 1e-3, 2e-3, 2e-2], dtype=torch.float64, device=dev)
        self.y10_re = nn.Parameter(
            y10_init.unsqueeze(0).repeat(batch_size, 1)
            * torch.exp(0.3 * _randn(batch_size, 6))
        )
        self.y10_im = nn.Parameter(
            0.05 * y10_init.unsqueeze(0).repeat(batch_size, 1)
            * _randn(batch_size, 6)
        )

        # Y120 antisymmetric 3 independent entries: (01, 02, 12)
        self.y120_re = nn.Parameter(1e-2 * _randn(batch_size, 3))
        self.y120_im = nn.Parameter(1e-2 * _randn(batch_size, 3))

        # Neutral Higgs VEV coordinates (in units of v_EW = 174.1 GeV, except log10_vR)
        self.v10_u_scale = nn.Parameter(torch.ones(batch_size, dtype=torch.float64, device=dev))
        self.v10_d_scale = nn.Parameter(torch.full((batch_size,), 0.05, dtype=torch.float64, device=dev))
        self.v126_u_scale = nn.Parameter(torch.full((batch_size,), 0.25, dtype=torch.float64, device=dev))
        self.v126_d_scale = nn.Parameter(torch.full((batch_size,), 0.03, dtype=torch.float64, device=dev))
        self.v126_d_phase = nn.Parameter(_randn(batch_size) * 0.8)
        # Right-handed seesaw scale log10(v_R / GeV) ~ 13.5
        self.log10_vR = nn.Parameter(
            torch.full((batch_size,), 13.5, dtype=torch.float64, device=dev)
            + 0.4 * _randn(batch_size)
        )
        # Optional Type-II left-handed triplet VEV log10(|v_L| / GeV) ~ -10
        self.log10_vL = nn.Parameter(torch.full((batch_size,), -10.5, dtype=torch.float64, device=dev))
        self.vL_phase = nn.Parameter(torch.zeros(batch_size, dtype=torch.float64, device=dev))

        # 4 neutral complex doublets inside 120_A
        self.v120_re = nn.Parameter(0.05 * _randn(batch_size, 4))
        self.v120_im = nn.Parameter(0.05 * _randn(batch_size, 4))

        # Freeze inactive parameters cleanly per texture mode
        if mode == "M1_10_126":
            for p in (self.y126_off_re, self.y126_off_im, self.y120_re, self.y120_im, self.v120_re, self.v120_im):
                p.requires_grad_(False)
        elif mode == "M3_10_126_120_scpv":
            for p in (self.y126_off_re, self.y126_off_im, self.y10_im, self.y120_re, self.v126_d_phase, self.vL_phase, self.v120_im):
                p.requires_grad_(False)
        if not include_type_ii:
            self.log10_vL.requires_grad_(False)
            self.vL_phase.requires_grad_(False)

    @staticmethod
    def _pack_sym3(diag: torch.Tensor, off: torch.Tensor) -> torch.Tensor:
        """Assemble (B, 3, 3) symmetric matrix from diag (B, 3) and off (B, 3) = (01, 02, 12)."""
        r0 = torch.stack([diag[:, 0], off[:, 0], off[:, 1]], dim=-1)
        r1 = torch.stack([off[:, 0], diag[:, 1], off[:, 2]], dim=-1)
        r2 = torch.stack([off[:, 1], off[:, 2], diag[:, 2]], dim=-1)
        return torch.stack([r0, r1, r2], dim=-2)

    @staticmethod
    def _pack_antisym3(off: torch.Tensor) -> torch.Tensor:
        """Assemble (B, 3, 3) antisymmetric matrix from off (B, 3) = (01, 02, 12)."""
        z = torch.zeros_like(off[:, 0])
        r0 = torch.stack([z, off[:, 0], off[:, 1]], dim=-1)
        r1 = torch.stack([-off[:, 0], z, off[:, 2]], dim=-1)
        r2 = torch.stack([-off[:, 1], -off[:, 2], z], dim=-1)
        return torch.stack([r0, r1, r2], dim=-2)

    def build_yukawas_and_vevs(self) -> dict[str, torch.Tensor | None]:
        ex = self.extractor
        v_ew = self.v_ew_gev

        # 1. Y10 (symmetric)
        if self.mode == "M3_10_126_120_scpv":
            y10_c = self.y10_re.to(torch.complex128)
        else:
            y10_c = torch.complex(self.y10_re, self.y10_im)
        Y10 = self._pack_sym3(y10_c[:, :3], y10_c[:, 3:])

        # 2. Y126 (symmetric)
        y126_d = (
            self.y126_diag_signs * torch.exp(torch.clamp(self.log_y126_diag, -16.0, 2.0))
        ).to(torch.complex128)
        if self.mode == "full_10_126_120":
            y126_o = torch.complex(self.y126_off_re, self.y126_off_im)
        else:
            y126_o = torch.zeros((self.batch_size, 3), dtype=torch.complex128, device=y126_d.device)
        Y126 = self._pack_sym3(y126_d, y126_o)

        # 3. Neutral VEV vectors in Cl(10,0) (in GeV)
        # Enforce physical EW VEV unit-sphere normalization sum(|s_EW|^2) == 1 so
        # Yukawa perturbativity cannot be gamed by inflating EW VEV scales > v_EW.
        ew_sq = (
            self.v10_u_scale ** 2
            + self.v10_d_scale ** 2
            + self.v126_u_scale ** 2
            + self.v126_d_scale ** 2
        )
        if self.mode != "M1_10_126":
            ew_sq = ew_sq + torch.sum(self.v120_re ** 2, dim=-1)
            if self.mode == "full_10_126_120":
                ew_sq = ew_sq + torch.sum(self.v120_im ** 2, dim=-1)
        ew_norm = torch.sqrt(ew_sq + 1e-12)

        v10_u = self.v10_u_scale / ew_norm
        v10_d = self.v10_d_scale / ew_norm
        v126_u = self.v126_u_scale / ew_norm
        v126_d = self.v126_d_scale / ew_norm

        v10 = v_ew * (
            v10_u.unsqueeze(-1) * ex.v10_Hu.unsqueeze(0)
            + v10_d.unsqueeze(-1) * ex.v10_Hd.unsqueeze(0)
        )

        phase_d = (
            torch.ones(self.batch_size, dtype=torch.complex128, device=y126_d.device)
            if self.mode == "M3_10_126_120_scpv"
            else torch.exp(1j * self.v126_d_phase.to(torch.complex128))
        )
        vR_gev = torch.pow(10.0, torch.clamp(self.log10_vR, 9.0, 16.5)).to(torch.complex128)
        v126_ew = (
            v_ew * v126_u.unsqueeze(-1) * ex.v126_Su.unsqueeze(0)
            + v_ew * (v126_d * phase_d).unsqueeze(-1) * ex.v126_Sd.unsqueeze(0)
        )
        v126_dr = vR_gev.unsqueeze(-1) * ex.v126_DR.unsqueeze(0)
        v126_dl: torch.Tensor | None = None
        v126 = v126_ew + v126_dr
        if self.include_type_ii:
            phase_vL = (
                self.vL_sign.to(torch.complex128)
                if self.mode == "M3_10_126_120_scpv"
                else torch.exp(1j * self.vL_phase.to(torch.complex128))
            )
            vL_gev = (
                torch.pow(10.0, torch.clamp(self.log10_vL, -14.0, -6.0)).to(torch.complex128)
                * phase_vL
            )
            v126_dl = vL_gev.unsqueeze(-1) * ex.v126_DL.unsqueeze(0)
            v126 = v126 + v126_dl

        # 4. Optional Y120 (antisymmetric) & neutral 120_A VEVs
        Y120: torch.Tensor | None = None
        v120: torch.Tensor | None = None
        if self.mode != "M1_10_126":
            if self.mode == "M3_10_126_120_scpv":
                y120_o = 1j * self.y120_im.to(torch.complex128)
                w120 = (self.v120_re / ew_norm.unsqueeze(-1)).to(torch.complex128)
            else:
                y120_o = torch.complex(self.y120_re, self.y120_im)
                w120 = torch.complex(self.v120_re, self.v120_im) / ew_norm.unsqueeze(-1)
            Y120 = self._pack_antisym3(y120_o)
            v120 = v_ew * torch.einsum("bk,ka->ba", w120, ex.v120_neutral_basis)

        return {
            "Y10": Y10,
            "v10": v10,
            "Y126": Y126,
            "v126": v126,
            "v126_ew": v126_ew,
            "v126_dr": v126_dr,
            "v126_dl": v126_dl,
            "Y120": Y120,
            "v120": v120,
        }

    def effective_physical_param_count(self) -> tuple[int, int]:
        """
        Return (n_raw_active_params, n_effective_physical_params) per candidate,
        subtracting continuous flat scaling and flavor-basis redundancies.
        """
        n_raw = sum(
            p.numel() // self.batch_size for p in self.parameters() if p.requires_grad
        )
        if self.mode == "M1_10_126":
            n_redundant = 2   # 1 EW radial norm + 1 relative (10 vs 126) rescaling
        elif self.mode == "M3_10_126_120_scpv":
            n_redundant = 3   # 1 EW radial norm + 2 relative (10 vs 126 vs 120) rescalings
        else:
            n_redundant = 12  # 9D U(3) flavor redundancy + 1 EW radial + 2 relative rescalings
        return n_raw, max(1, n_raw - n_redundant)

    def forward_with_yukawas(
        self,
    ) -> tuple[ExtractedMassMatrices, dict[str, torch.Tensor | None]]:
        d = self.build_yukawas_and_vevs()
        M_full = self.extractor.contract_multi_gen(
            Y10=d["Y10"],
            v10=d["v10"],
            Y126=d["Y126"],
            v126=d["v126"],
            v126_parts=(d["v126_ew"], d["v126_dr"], d["v126_dl"]),
            Y120=d["Y120"],
            v120=d["v120"],
        )
        return self.extractor.extract(M_full), d

    def forward(self) -> ExtractedMassMatrices:
        return self.forward_with_yukawas()[0]

# =============================================================================
# 4. Phase-Invariant Flavor Observables (CKM, PMNS, Jarlskog, Seesaw) & Chi2
# =============================================================================

@dataclass(frozen=True)
class FlavorObservables:
    ordering: NeutrinoOrdering
    m_u_gev: torch.Tensor        # (..., 3) ascending
    m_d_gev: torch.Tensor        # (..., 3) ascending
    m_e_gev: torch.Tensor        # (..., 3) ascending
    m_nu_ev: torch.Tensor        # (..., 3) PDG mass-eigenstate order (m_1, m_2, m_3)
    m_R_gev: torch.Tensor        # (..., 3) ascending heavy RHN masses
    dm21_sq_ev2: torch.Tensor    # (...) m_2^2 - m_1^2 > 0
    dm31_sq_ev2: torch.Tensor    # (...) m_3^2 - m_1^2 (>0 NO, <0 IO)
    dm32_sq_ev2: torch.Tensor    # (...) m_3^2 - m_2^2 (>0 NO, <0 IO)
    dm3l_sq_ev2: torch.Tensor    # (...) dm31_sq (NO) or dm32_sq (IO)
    dm3l_sq_abs_ev2: torch.Tensor# (...) |dm3l_sq_ev2| > 0
    ckm_abs: torch.Tensor        # (..., 3, 3)
    ckm_s12: torch.Tensor
    ckm_s23: torch.Tensor
    ckm_s13: torch.Tensor
    ckm_J: torch.Tensor
    ckm_delta_rad: torch.Tensor
    pmns_abs: torch.Tensor       # (..., 3, 3) PDG column order (nu_1, nu_2, nu_3)
    pmns_sin2_12: torch.Tensor
    pmns_sin2_23: torch.Tensor
    pmns_sin2_13: torch.Tensor
    pmns_J: torch.Tensor
    pmns_delta_rad: torch.Tensor
    m_betabeta_ev: torch.Tensor
    majorana_alpha21_rad: torch.Tensor
    majorana_alpha31_rad: torch.Tensor

def _svd_ascending(M: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable complex SVD returning (U_asc, S_asc) sorted ascending (gen 1, 2, 3)."""
    U, S, _ = torch.linalg.svd(M)
    return U.flip(-1), S.flip(-1)

def _takagi_ascending(M: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Scale-invariant Autonne-Takagi factorization M = U_tak @ diag(s) @ U_tak.T
    with s ascending (s_0 <= s_1 <= s_2).
      - When autograd is disabled (evaluation), delegates to the exact block-Takagi
        solver in ``rg_gauge_yukawa.takagi_factorization`` (handles arbitrary
        degeneracies to FP64 machine precision).
      - When autograd is enabled (differentiable optimization), applies the exact
        complex-symmetric phase alignment U_tak = U * exp(i * arg(diag(U^H M U^*))/2)
        on top of differentiable complex SVD.
    """
    M_sym = 0.5 * (M + M.transpose(-1, -2))
    if not torch.is_grad_enabled() or not M_sym.requires_grad:
        from intertwiner.rg_gauge_yukawa import takagi_factorization

        orig_shape = M_sym.shape[:-2]
        flat = M_sym.detach().reshape(-1, M_sym.shape[-2], M_sym.shape[-1]).cpu().numpy()
        u_list = []
        s_list = []
        for idx in range(flat.shape[0]):
            u_np, s_np = takagi_factorization(flat[idx])
            u_list.append(u_np)
            s_list.append(s_np)
        u_out = torch.from_numpy(np.stack(u_list, axis=0)).to(
            dtype=torch.complex128, device=M_sym.device
        ).reshape(*orig_shape, M_sym.shape[-2], M_sym.shape[-1])
        s_out = torch.from_numpy(np.stack(s_list, axis=0)).to(
            dtype=torch.float64, device=M_sym.device
        ).reshape(*orig_shape, M_sym.shape[-1])
        return u_out, s_out

    U, s = _svd_ascending(M_sym)
    S = torch.matmul(torch.matmul(U.conj().transpose(-1, -2), M_sym), U.conj())
    diag_S = torch.diagonal(S, dim1=-2, dim2=-1)
    s_scale = torch.clamp(s[..., -1:], min=1e-300)
    safe_mask = torch.abs(diag_S) > (1e-30 * s_scale)
    safe_diag = torch.where(safe_mask, diag_S, torch.ones_like(diag_S))
    half_phase = 0.5 * torch.angle(safe_diag)
    phase_factor = torch.where(
        safe_mask,
        torch.exp(1j * half_phase.to(torch.complex128)),
        torch.ones_like(diag_S),
    )
    U_tak = U * phase_factor.unsqueeze(-2)
    return U_tak, s

def _takagi_neutrino_ordered(
    M_nu: torch.Tensor, ordering: NeutrinoOrdering
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Return (U_nu_pdg, m_nu_pdg) via Autonne-Takagi factorization in standard PDG
    eigenstate order (nu_1, nu_2, nu_3):
      - NO: (s_0, s_1, s_2) -> (m_1, m_2, m_3) with m_1 <= m_2 <= m_3.
      - IO: permute ascending Takagi by [1, 2, 0] -> (s_1, s_2, s_0) = (m_1, m_2, m_3)
            so m_3 <= m_1 <= m_2 and U_pmns columns align to PDG (1, 2, 3).
    """
    U_asc, s_asc = _takagi_ascending(M_nu)
    if ordering == "NO":
        return U_asc, s_asc
    perm = torch.tensor([1, 2, 0], dtype=torch.long, device=M_nu.device)
    return U_asc.index_select(-1, perm), s_asc.index_select(-1, perm)

def _wrap_rad_pi(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angle tensor in radians to (-pi, pi]."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))

def _extract_mixing_invariants(U_mix: torch.Tensor) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """
    Phase-invariant mixing angles, Jarlskog J, and exact 4-quadrant PDG delta
    from a unitary 3x3 mixing matrix U_mix of shape (..., 3, 3).
    """
    abs_U = torch.abs(U_mix)
    s13 = torch.clamp(abs_U[..., 0, 2], 0.0, 1.0 - 1e-12)
    c13_sq = torch.clamp(1.0 - s13 * s13, min=1e-12)
    c13 = torch.sqrt(c13_sq)
    s12 = torch.clamp(abs_U[..., 0, 1] / c13, 0.0, 1.0)
    s23 = torch.clamp(abs_U[..., 1, 2] / c13, 0.0, 1.0)

    # Exact rephasing-invariant quartet Q = U_01 U_12 U_02^* U_11^*
    Q = (
        U_mix[..., 0, 1]
        * U_mix[..., 1, 2]
        * U_mix[..., 0, 2].conj()
        * U_mix[..., 1, 1].conj()
    )
    J = Q.imag
    cos_scaled = Q.real + (
        (abs_U[..., 0, 1] ** 2) * (abs_U[..., 1, 2] ** 2) * (abs_U[..., 0, 2] ** 2)
    ) / c13_sq
    delta = torch.atan2(J, cos_scaled)
    return abs_U, s12, s23, s13, J, delta

def compute_flavor_observables(
    masses: ExtractedMassMatrices,
    *,
    ordering: NeutrinoOrdering = "NO",
) -> FlavorObservables:
    """Compute all 18+ flavor & seesaw observables in exact PDG NO or IO convention."""
    U_u, m_u = _svd_ascending(masses.M_u)
    U_d, m_d = _svd_ascending(masses.M_d)
    U_e, m_e = _svd_ascending(masses.M_e)
    U_nu, m_nu = _takagi_neutrino_ordered(masses.M_nu_light_ev, ordering)
    _, m_R = _svd_ascending(masses.M_R)

    V_ckm = torch.matmul(U_u.transpose(-1, -2), U_d.conj())
    U_pmns = torch.matmul(U_e.transpose(-1, -2), U_nu.conj())

    ckm_abs, ckm_s12, ckm_s23, ckm_s13, ckm_J, ckm_delta = _extract_mixing_invariants(V_ckm)
    pmns_abs, pmns_s12, pmns_s23, pmns_s13, pmns_J, pmns_delta = _extract_mixing_invariants(U_pmns)

    # Exact PDG Majorana phases from first row of Takagi-aligned U_PMNS:
    #   alpha_21 = 2 arg(U_e2 U_e1^*),  alpha_31 = 2 (arg(U_e3 U_e1^*) + delta)
    u_e1 = U_pmns[..., 0, 0]
    u_e2 = U_pmns[..., 0, 1]
    u_e3 = U_pmns[..., 0, 2]
    phi_e1 = torch.angle(torch.where(torch.abs(u_e1) > 1e-30, u_e1, torch.ones_like(u_e1)))
    phi_e2 = torch.angle(torch.where(torch.abs(u_e2) > 1e-30, u_e2, torch.ones_like(u_e2)))
    phi_e3 = torch.angle(torch.where(torch.abs(u_e3) > 1e-30, u_e3, torch.ones_like(u_e3)))
    alpha21_rad = _wrap_rad_pi(2.0 * (phi_e2 - phi_e1))
    alpha31_rad = _wrap_rad_pi(2.0 * (phi_e3 - phi_e1 + pmns_delta))

    dm21_sq = m_nu[..., 1] ** 2 - m_nu[..., 0] ** 2
    dm31_sq = m_nu[..., 2] ** 2 - m_nu[..., 0] ** 2
    dm32_sq = m_nu[..., 2] ** 2 - m_nu[..., 1] ** 2
    dm3l_sq = dm31_sq if ordering == "NO" else dm32_sq
    dm3l_abs = dm31_sq if ordering == "NO" else (-dm32_sq)

    M_nu_flavor = torch.matmul(
        torch.matmul(U_e.conj().transpose(-1, -2), masses.M_nu_light_ev), U_e.conj()
    )
    m_bb = torch.abs(M_nu_flavor[..., 0, 0])

    return FlavorObservables(
        ordering=ordering,
        m_u_gev=m_u,
        m_d_gev=m_d,
        m_e_gev=m_e,
        m_nu_ev=m_nu,
        m_R_gev=m_R,
        dm21_sq_ev2=dm21_sq,
        dm31_sq_ev2=dm31_sq,
        dm32_sq_ev2=dm32_sq,
        dm3l_sq_ev2=dm3l_sq,
        dm3l_sq_abs_ev2=dm3l_abs,
        ckm_abs=ckm_abs,
        ckm_s12=ckm_s12,
        ckm_s23=ckm_s23,
        ckm_s13=ckm_s13,
        ckm_J=ckm_J,
        ckm_delta_rad=ckm_delta,
        pmns_abs=pmns_abs,
        pmns_sin2_12=pmns_s12 ** 2,
        pmns_sin2_23=pmns_s23 ** 2,
        pmns_sin2_13=pmns_s13 ** 2,
        pmns_J=pmns_J,
        pmns_delta_rad=pmns_delta,
        m_betabeta_ev=m_bb,
        majorana_alpha21_rad=alpha21_rad,
        majorana_alpha31_rad=alpha31_rad,
    )

def compute_gut_chi2_loss(
    obs: FlavorObservables,
    target: GUTTargetBenchmarks,
    *,
    yukawas: dict[str, torch.Tensor | None] | None = None,
    reg_weight: float = 10.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute per-candidate chi2 supporting both NO (dm31_sq > 0) and IO (dm32_sq < 0)."""
    if obs.ordering != target.ordering:
        raise ValueError(
            f"Ordering mismatch: obs.ordering={obs.ordering!r} vs target.ordering={target.ordering!r}."
        )
    dev = obs.m_u_gev.device
    eps = 1e-18

    def _log_pull(pred: torch.Tensor, tgt: Sequence[float], rel_err: Sequence[float]) -> torch.Tensor:
        t = torch.tensor(tgt, dtype=torch.float64, device=dev)
        s = torch.tensor(rel_err, dtype=torch.float64, device=dev)
        return torch.sum(((torch.log(torch.clamp(pred, min=eps)) - torch.log(t)) / s) ** 2, dim=-1)

    chi2_u = _log_pull(obs.m_u_gev, target.m_u_gev, target.rel_err_u)
    chi2_d = _log_pull(obs.m_d_gev, target.m_d_gev, target.rel_err_d)
    chi2_e = _log_pull(obs.m_e_gev, target.m_e_gev, target.rel_err_e)

    chi2_ckm = (
        ((obs.ckm_s12 - target.ckm_s12) / target.err_ckm_s12) ** 2
        + ((obs.ckm_s23 - target.ckm_s23) / target.err_ckm_s23) ** 2
        + ((obs.ckm_s13 - target.ckm_s13) / target.err_ckm_s13) ** 2
        + ((obs.ckm_J - target.ckm_J) / target.err_ckm_J) ** 2
    )

    dm3l_tgt_abs = abs(target.dm3l_sq_ev2)
    chi2_dm = (
        ((torch.log(torch.clamp(obs.dm21_sq_ev2, min=1e-20)) - math.log(target.dm21_sq_ev2))
         / (target.err_dm21_sq / target.dm21_sq_ev2)) ** 2
        + ((torch.log(torch.clamp(obs.dm3l_sq_abs_ev2, min=1e-20)) - math.log(dm3l_tgt_abs))
           / (target.err_dm3l_sq / dm3l_tgt_abs)) ** 2
    )

    chi2_pmns = (
        ((obs.pmns_sin2_12 - target.pmns_sin2_12) / target.err_pmns_sin2_12) ** 2
        + ((obs.pmns_sin2_23 - target.pmns_sin2_23) / target.err_pmns_sin2_23) ** 2
        + ((obs.pmns_sin2_13 - target.pmns_sin2_13) / target.err_pmns_sin2_13) ** 2
    )

    if target.weight_pmns_J > 0.0:
        # 4-quadrant circular distance on delta_CP (avoids delta <-> pi - delta
        # degeneracy and uses NuFIT's actual angular uncertainty rather than an
        # over-tight hardcoded sigma_J = 0.005).
        delta_diff = _wrap_rad_pi(obs.pmns_delta_rad - target.pmns_delta_cp_rad)
        chi2_pmns = chi2_pmns + target.weight_pmns_J * (
            delta_diff / max(target.err_pmns_delta_cp_rad, 1e-6)
        ) ** 2

    chi2_phys = chi2_u + chi2_d + chi2_e + chi2_ckm + chi2_dm + chi2_pmns

    pen = torch.zeros_like(chi2_phys)
    if yukawas is not None:
        for k in ("Y10", "Y126", "Y120"):
            Y = yukawas.get(k)
            if Y is not None:
                pen = pen + torch.sum(torch.relu(torch.abs(Y) - target.max_yukawa_entry) ** 2, dim=(-2, -1))
                # Basis-invariant spectral norm perturbativity bound ||Y||_2 <= sqrt(4*pi)
                # For 3x3 skew-symmetric Y120, singular values are degenerate (s, s, 0) with s = ||Y120||_F / sqrt(2)
                if k == "Y120":
                    spec_norm = torch.sqrt(
                        0.5 * torch.sum(Y.real * Y.real + Y.imag * Y.imag, dim=(-2, -1)) + 1e-30
                    )
                else:
                    spec_norm = torch.linalg.svdvals(Y)[..., 0]
                pen = pen + torch.relu(spec_norm - target.max_yukawa_entry) ** 2
    pen = pen + torch.relu(math.log10(target.min_mr1_gev) - torch.log10(torch.clamp(obs.m_R_gev[..., 0], min=1.0))) ** 2
    pen = pen + torch.relu(torch.log10(torch.clamp(obs.m_R_gev[..., 2], min=1.0)) - math.log10(target.max_mr3_gev)) ** 2

    total_loss = chi2_phys + reg_weight * pen
    return total_loss, {
        "chi2_total": chi2_phys,
        "chi2_u": chi2_u,
        "chi2_d": chi2_d,
        "chi2_e": chi2_e,
        "chi2_ckm": chi2_ckm,
        "chi2_dm": chi2_dm,
        "chi2_pmns": chi2_pmns,
        "penalty": pen,
    }

# =============================================================================
# 5. Iteration-1 Verification Suite (Exactness, Autograd & Finite-Diff Check)
# =============================================================================

if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    basis = Spin10YukawaBasis(device=dev)
    extractor = DifferentiableSpin10MassExtractor(basis).to(dev)
    sm_ref = Spin10SMMassAnalyzer(basis)

    # 1. Exact equivalence vs. Spin10SMMassAnalyzer on a batched M1 texture
    model = BatchedSpin10YukawaTexture(extractor, batch_size=4, mode="M1_10_126", seed=7).to(dev)
    masses = model()
    assert float(torch.max(masses.color_universality_err).item()) < 1e-12

    d = model.build_yukawas_and_vevs()
    assert d["Y10"] is not None and d["v10"] is not None
    assert d["Y126"] is not None and d["v126"] is not None
    M0_ref = basis.multi_generation_mass_matrix(
        Y10=d["Y10"][0], v10=d["v10"][0], Y126=d["Y126"][0], v126=d["v126"][0]
    )
    rep_ref = sm_ref.extract_fermion_masses(M0_ref)
    diff_u = float(torch.max(torch.abs(masses.M_u[0].cpu() - torch.tensor(rep_ref.M_u))).item())
    diff_nu = float(torch.max(torch.abs(masses.M_nu_light_ev[0].cpu() - torch.tensor(rep_ref.M_nu_light) * 1e9)).item())
    assert diff_u < 1e-12 and diff_nu < 1e-10, (diff_u, diff_nu)
    print(f"[PASS] Differentiable extractor matches Spin10SMMassAnalyzer: dM_u={diff_u:.2e}, dM_nu={diff_nu:.2e} eV")

    # 2. Full autograd + finite-difference gradient check on chi2_total
    targets = GUTTargetBenchmarks()
    obs = compute_flavor_observables(masses)
    loss_vec, brk = compute_gut_chi2_loss(obs, targets, yukawas=d)
    loss_scalar = loss_vec.sum()
    loss_scalar.backward()

    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"

    # Finite-difference cross-check on y10_re[0, 3]
    eps_fd = 1e-7
    assert model.y10_re.grad is not None
    analytic_g = float(model.y10_re.grad[0, 3].item())
    with torch.no_grad():
        orig = float(model.y10_re[0, 3].item())
        model.y10_re[0, 3] = orig + eps_fd
        l_plus = float(compute_gut_chi2_loss(compute_flavor_observables(model()), targets, yukawas=model.build_yukawas_and_vevs())[0].sum().item())
        model.y10_re[0, 3] = orig - eps_fd
        l_minus = float(compute_gut_chi2_loss(compute_flavor_observables(model()), targets, yukawas=model.build_yukawas_and_vevs())[0].sum().item())
        model.y10_re[0, 3] = orig
    fd_g = (l_plus - l_minus) / (2.0 * eps_fd)
    rel_err = abs(analytic_g - fd_g) / max(1.0, abs(fd_g))
    assert rel_err < 1e-5, (analytic_g, fd_g, rel_err)
    print(
        f"[PASS] Complex128 SVD/seesaw autograd verified: analytic={analytic_g:.6e}, "
        f"fd={fd_g:.6e}, rel_err={rel_err:.2e}"
    )

    # 3. Verify M3 (10 + 126bar + 120_A) mode forward & backward cleanly
    m3 = BatchedSpin10YukawaTexture(extractor, batch_size=2, mode="M3_10_126_120_scpv", seed=11).to(dev)
    o3 = compute_flavor_observables(m3())
    l3, _ = compute_gut_chi2_loss(o3, targets, yukawas=m3.build_yukawas_and_vevs())
    l3.sum().backward()
    assert m3.y120_im.grad is not None and torch.isfinite(m3.y120_im.grad).all()
    print(f"[PASS] M3 (10_S + 126bar_S + 120_A) batched forward/backward verified; initial chi2={l3.detach().tolist()}")

