from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from intertwiner.clifford_yukawa_higgs import Spin10SMMassAnalyzer, Spin10YukawaBasis

from .benchmarks import ExtractedMassMatrices, NeutrinoOrdering, TextureMode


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
        ordering: NeutrinoOrdering = "NO",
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
        self.ordering: NeutrinoOrdering = ordering
        self.include_type_ii = include_type_ii
        self.v_ew_gev = v_ew_gev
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
            vl_signs = [1.0 if ((b // 8) % 2 == 0) else -1.0 for b in range(batch_size)]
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
