from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn as nn

from intertwiner.spin10_yukawa_observables.extractor import DifferentiableSpin10MassExtractor

from .benchmarks import ExtractedMassMatrices, NeutrinoOrdering, TextureMode

# =============================================================================
# 3. Differentiable Batched Spin(10) Yukawa Texture Parameterization
# =============================================================================

class BatchedSpin10YukawaTexture(nn.Module):
    """
    Batched (B parallel candidates) Cl(10,0) Yukawa texture parameterization under
    the holomorphic Peccei-Quinn U(1)_PQ symmetry (coupling 16_i 16_j to complex
    10_H, 126bar_H, and 120_H without conjugate 10_H^* / 120_H^* couplings):
      - M1_10_126          : Diagonal positive Y126 + complex symmetric Y10 + 4 EW/seesaw VEVs
      - M3_10_126_120_scpv : Real symmetric Y10 + diagonal signed Y126 (all 8 Sylvester
                             inertia sectors via y126_diag_signs, plus vL_sign for Type-I+II)
                             + imaginary antisymmetric Y120 (exact CP transformation law
                             CP: psi -> C bar(psi)^T, giving Hermitian M_f = M_f^dag)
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
        ordering: NeutrinoOrdering = "NO",
        include_type_ii: bool = False,
        v_ew_gev: float = 174.104,
        min_mr1_gev: float = 1e9,
        max_mr3_gev: float = 1e15,
        seed: int = 42,
    ) -> None:
        super().__init__()
        # Store extractor without registering as a child nn.Module so state_dict()
        # contains only texture parameters and is not bloated with Clifford buffers.
        object.__setattr__(self, "extractor", extractor)
        self.batch_size = batch_size
        self.mode = mode
        self.ordering: NeutrinoOrdering = ordering
        self.include_type_ii = include_type_ii
        self.v_ew_gev = v_ew_gev
        self.min_mr1_gev = float(min_mr1_gev)
        self.max_mr3_gev = float(max_mr3_gev)
        dev = extractor.device

        # Draw initial parameters on CPU first so identical seeds match across CPU & CUDA
        g = torch.Generator(device="cpu").manual_seed(seed)

        def _randn(*shape: int) -> torch.Tensor:
            return torch.randn(shape, dtype=torch.float64, generator=g).to(dev)

        def _randsign(*shape: int) -> torch.Tensor:
            return torch.where(
                torch.rand(shape, dtype=torch.float64, generator=g) < 0.5, -1.0, 1.0
            ).to(dev)

        # In M3_10_126_120_scpv, real O(3) flavor rotations preserve the Sylvester inertia
        # (signs) of real symmetric Y126 and real v_L; cover all sign sectors across batch slots.
        if mode == "M3_10_126_120_scpv":
            sign_rows = [
                [1.0 if ((b >> k) & 1) == 0 else -1.0 for k in range(3)]
                for b in range(batch_size)
            ]
            vl_signs = [
                (1.0 if ((b // 8) % 2 == 0) else -1.0) if include_type_ii else 1.0
                for b in range(batch_size)
            ]
        else:
            sign_rows = [[1.0, 1.0, 1.0] for _ in range(batch_size)]
            vl_signs = [1.0 for _ in range(batch_size)]
        self.register_buffer("y126_diag_signs", torch.tensor(sign_rows, dtype=torch.float64, device=dev))
        self.register_buffer("vL_sign", torch.tensor(vl_signs, dtype=torch.float64, device=dev))

        # Y126 diagonal log-magnitudes (always positive in canonical M1/M3 basis).
        # For IO (m_1 ~ m_2 ~ 0.05 eV >> m_3), seed quasi-degenerate pairs so both
        # Type-I and Type-I+II start inside inverted-ordering basins.
        if ordering == "IO":
            if batch_size > 1:
                half = batch_size // 2
                t_a = torch.tensor([-4.3, -4.1, -1.7], dtype=torch.float64, device=dev).unsqueeze(0).repeat(half, 1)
                t_b_vals = [-4.0, -3.8, -1.9] if include_type_ii else [-3.8, -3.6, -2.0]
                t_b = torch.tensor(t_b_vals, dtype=torch.float64, device=dev).unsqueeze(0).repeat(batch_size - half, 1)
                y126_center = torch.cat([t_a, t_b], dim=0)
            else:
                y126_center = torch.tensor([-4.3, -4.1, -1.7], dtype=torch.float64, device=dev).unsqueeze(0)
            y126_sigma = 0.55
        else:
            y126_center = (
                torch.tensor([-5.5, -3.5, -1.5], dtype=torch.float64, device=dev)
                .unsqueeze(0)
                .repeat(batch_size, 1)
            )
            y126_sigma = 0.4
        self.log_y126_diag = nn.Parameter(y126_center + y126_sigma * _randn(batch_size, 3))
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
        y120_init = torch.tensor([1e-3, 3e-3, 2e-2], dtype=torch.float64, device=dev).unsqueeze(0)
        self.y120_re = nn.Parameter(y120_init * _randn(batch_size, 3))
        self.y120_im = nn.Parameter(y120_init * _randn(batch_size, 3))

        # Neutral Higgs VEV coordinates (in units of v_EW = 174.1 GeV, except log10_vR)
        self.v10_u_scale = nn.Parameter(torch.clamp(1.0 + 0.15 * _randn(batch_size), min=0.25))
        self.v10_d_scale = nn.Parameter(
            0.05 * _randsign(batch_size) * torch.exp(0.35 * _randn(batch_size))
        )
        self.v126_u_scale = nn.Parameter(
            0.25 * _randsign(batch_size) * torch.exp(0.35 * _randn(batch_size))
        )
        v126_d_sign = (
            _randsign(batch_size)
            if mode == "M3_10_126_120_scpv"
            else torch.ones(batch_size, dtype=torch.float64, device=dev)
        )
        self.v126_d_scale = nn.Parameter(
            0.03 * v126_d_sign * torch.exp(0.35 * _randn(batch_size))
        )
        self.v126_d_phase = nn.Parameter(_randn(batch_size) * 1.2)
        # Right-handed seesaw scale log10(v_R / GeV) ~ 13.5
        self.log10_vR = nn.Parameter(
            torch.full((batch_size,), 13.5, dtype=torch.float64, device=dev)
            + 0.4 * _randn(batch_size)
        )
        # Optional Type-II left-handed triplet VEV log10(|v_L| / GeV)
        vl_center = -10.0 if (ordering == "IO" and include_type_ii) else -10.5
        self.log10_vL = nn.Parameter(
            torch.full((batch_size,), vl_center, dtype=torch.float64, device=dev)
            + 0.8 * _randn(batch_size)
        )
        self.vL_phase = nn.Parameter(_randn(batch_size) * 1.2)

        # 4 neutral complex doublets inside 120_A
        self.v120_re = nn.Parameter(0.05 * _randn(batch_size, 4))
        self.v120_im = nn.Parameter(0.05 * _randn(batch_size, 4))

        # Tight intermediate-scale M_R3 cap (e.g. PS_422 / LR_3221 Stage-1 f_R perturbativity):
        # seed log10_vR directly inside the perturbative [min_mr1_gev, max_mr3_gev] band and
        # allocate half of batch slots near the H_u - 3 S_u ~ 0 Dirac-cancellation manifold
        # (preserving all 8/16 M3 Sylvester sign sectors in both standard & cancellation halves).
        if self.max_mr3_gev < 1e14:
            self._init_tight_mr3_regime(_randn, dev)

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

    def _init_tight_mr3_regime(
        self,
        randn_fn: Callable[..., torch.Tensor],
        dev: torch.device,
    ) -> None:
        """
        Adapt initial parameters for tight intermediate-scale M_R3 caps (e.g. PS_422 / LR_3221):
          1. Allocate half of batch slots near the H_u - 3 S_u ~ 0 Dirac-cancellation manifold
             (Y10_33 ~ 1.07, |Y126_33| ~ 0.82, v10_u ~ 0.80, v126_u ~ +0.60 * s2) so m_t is
             preserved while m_{nu_D,3} starts suppressed (required for both Type-I and Type-I+II
             when M_R3 <= 10^{10-11} GeV).
          2. Set log10_vR directly from each slot's max |Y126| so initial M_R3 lands strictly
             inside [min_mr1_gev, 0.9 * max_mr3_gev] with ||f_R||_2 < sqrt(4*pi).
        """
        if (not math.isfinite(self.max_mr3_gev)) or self.max_mr3_gev <= 10.0:
            return
        B = self.batch_size
        hi = math.log10(self.max_mr3_gev)
        lo_raw = math.log10(max(self.min_mr1_gev, 10.0)) if math.isfinite(self.min_mr1_gev) else 9.0
        lo = min(lo_raw, hi - 0.15)
        upper_init = max(lo, hi - 0.05)

        with torch.no_grad():
            if B > 1:
                if self.mode == "M3_10_126_120_scpv":
                    n_full = 16 if self.include_type_ii else 8
                    if B >= 2 * n_full:
                        dirac_flags = [((b // n_full) % 2) == 1 for b in range(B)]
                    else:
                        dirac_flags = [b >= (B // 2) for b in range(B)]
                else:
                    dirac_flags = [b >= (B // 2) for b in range(B)]
                dirac_mask = torch.tensor(dirac_flags, dtype=torch.bool, device=dev)
                if bool(dirac_mask.any().item()):
                    # Exact Cl(10,0) cancellation: (1/sqrt(8)) Y10_33 v10_u - (3/sqrt(24)) Y126_33 v126_u = 0
                    # with Y10_33 > 0, v10_u > 0 requires sign(Y126_33 * v126_u) = +1.
                    y126_3_dirac = -0.20 + 0.25 * randn_fn(B)
                    y10_3_dirac = 1.07 * torch.exp(0.15 * randn_fn(B))
                    v10_u_dirac = torch.clamp(0.80 + 0.08 * randn_fn(B), min=0.25)
                    v126_u_dirac = (
                        0.60 * self.y126_diag_signs[:, 2] * torch.exp(0.15 * randn_fn(B))
                    )
                    self.log_y126_diag[:, 2] = torch.where(dirac_mask, y126_3_dirac, self.log_y126_diag[:, 2])
                    self.y10_re[:, 2] = torch.where(dirac_mask, y10_3_dirac, self.y10_re[:, 2])
                    self.v10_u_scale.copy_(torch.where(dirac_mask, v10_u_dirac, self.v10_u_scale))
                    self.v126_u_scale.copy_(torch.where(dirac_mask, v126_u_dirac, self.v126_u_scale))

            y126_max = torch.exp(torch.clamp(self.log_y126_diag, -16.0, 2.0)).amax(dim=-1)
            center = max(lo + 0.15, hi - 0.35) if (hi - lo) >= 0.40 else 0.5 * (lo + upper_init)
            mr3_log_init = torch.clamp(center + 0.25 * randn_fn(B), min=lo, max=upper_init)
            log10_vr_init = torch.clamp(mr3_log_init - torch.log10(y126_max), min=8.0, max=16.5)
            self.log10_vR.copy_(log10_vr_init)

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
        vR_gev = torch.pow(10.0, torch.clamp(self.log10_vR, 8.0, 16.5)).to(torch.complex128)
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
            n_redundant = 13  # 9D U(3) flavor + 1 EW radial + 2 relative rescalings + 1 Y120/v120 phase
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
