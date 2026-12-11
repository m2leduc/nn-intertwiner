from __future__ import annotations

import math

import numpy as np
import torch

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner.spin10_leptogenesis_cosmo import evaluate_flavored_leptogenesis
from intertwiner.spin10_yukawa_observables import (
    BatchedSpin10YukawaTexture,
    DifferentiableSpin10MassExtractor,
    NeutrinoOrdering,
    TextureMode,
)

from .codec import (
    TextureParameterCodec,
)


class _YukawaForwardSamplerMixin:
    """Sampling helpers for Spin10YukawaForwardGenerator."""

    rng: np.random.Generator
    device: torch.device
    _torch_gen: torch.Generator
    codec: TextureParameterCodec
    extractor: DifferentiableSpin10MassExtractor
    mode: TextureMode
    include_type_ii: bool
    vev_consts: dict[str, complex]

    def _sample_random_model(
        self,
        batch_size: int,
        *,
        difficulty: float = 0.0,
        ordering: NeutrinoOrdering = "NO",
        violation_bias: str | None = None,
    ) -> BatchedSpin10YukawaTexture:
        """Sample a physically structured (or deliberately violating) batched texture."""
        dev = self.device
        g = self._torch_gen
        spread = 0.75 - 0.35 * difficulty  # Narrows toward realistic hierarchies as curriculum advances

        model = BatchedSpin10YukawaTexture(
            self.extractor,
            batch_size=batch_size,
            mode=self.mode,
            include_type_ii=self.include_type_ii,
            seed=int(self.rng.integers(1, 100_000)),
        ).to(dev)

        with torch.no_grad():
            # Hierarchical diagonal Y126: for IO, place two near-degenerate seesaw scales
            # so m_3 << m_1 ~ m_2 (dm2_21 << |dm2_32| with dm2_32 < 0) is well represented.
            if ordering == "IO":
                base_l126 = torch.tensor([-4.3, -4.1, -1.7], dtype=torch.float64, device=dev)
                io_spread = torch.tensor(
                    [spread * 0.45, spread * 0.45, spread], dtype=torch.float64, device=dev
                )
                model.log_y126_diag.copy_(
                    base_l126.unsqueeze(0)
                    + io_spread.unsqueeze(0)
                    * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                )
            else:
                base_l126 = torch.tensor([-5.8, -3.6, -1.6], dtype=torch.float64, device=dev)
                model.log_y126_diag.copy_(
                    base_l126.unsqueeze(0)
                    + spread * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                )
            # Hierarchical symmetric Y10 with random signs & phases
            base_y10 = torch.tensor(
                [1.5e-4, 5e-3, 0.42, 1.2e-3, 2.5e-3, 2.2e-2], dtype=torch.float64, device=dev
            )
            signs = torch.where(
                torch.rand((batch_size, 6), device=dev, generator=g) < 0.5, -1.0, 1.0
            ).to(torch.float64)
            mag = base_y10.unsqueeze(0) * torch.exp(
                spread * torch.randn((batch_size, 6), dtype=torch.float64, device=dev, generator=g)
            )
            model.y10_re.copy_(signs * mag)
            if model.y10_im.requires_grad:
                model.y10_im.copy_(
                    0.4 * mag * torch.randn((batch_size, 6), dtype=torch.float64, device=dev, generator=g)
                )
            if model.y126_off_re.requires_grad:
                off_scale = torch.exp(
                    0.5 * (model.log_y126_diag[:, [0, 0, 1]] + model.log_y126_diag[:, [1, 2, 2]])
                )
                model.y126_off_re.copy_(
                    0.25 * off_scale * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                )
                model.y126_off_im.copy_(
                    0.25 * off_scale * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                )
            if model.y120_re.requires_grad or model.y120_im.requires_grad:
                base_y120 = torch.tensor([1.0e-3, 3.0e-3, 2.0e-2], dtype=torch.float64, device=dev)
                m120 = base_y120.unsqueeze(0) * torch.exp(
                    spread * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                )
                if model.y120_re.requires_grad:
                    model.y120_re.copy_(
                        m120 * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                    )
                if model.y120_im.requires_grad:
                    model.y120_im.copy_(
                        m120 * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                    )

            # Unit-sphere normalized EW VEV scales (including active 120_A VEVs)
            raw_ew_parts: list[torch.Tensor] = [
                torch.stack(
                    [
                        0.85 + 0.25 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g),
                        0.06 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g),
                        0.25 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g),
                        0.05 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g),
                    ],
                    dim=-1,
                )
            ]
            if model.v120_re.requires_grad:
                raw_ew_parts.append(
                    0.08 * torch.randn((batch_size, 4), dtype=torch.float64, device=dev, generator=g)
                )
            if model.v120_im.requires_grad:
                raw_ew_parts.append(
                    0.08 * torch.randn((batch_size, 4), dtype=torch.float64, device=dev, generator=g)
                )
            raw_ew = torch.cat(raw_ew_parts, dim=-1)
            ew_u = raw_ew / torch.clamp(torch.linalg.norm(raw_ew, dim=-1, keepdim=True), min=1e-6)
            model.v10_u_scale.copy_(ew_u[:, 0])
            model.v10_d_scale.copy_(ew_u[:, 1])
            model.v126_u_scale.copy_(ew_u[:, 2])
            if model.v126_d_phase.requires_grad:
                model.v126_d_scale.copy_(torch.abs(ew_u[:, 3]))
            else:
                model.v126_d_scale.copy_(ew_u[:, 3])
            col_off = 4
            if model.v120_re.requires_grad:
                model.v120_re.copy_(ew_u[:, col_off : col_off + 4])
                col_off += 4
            if model.v120_im.requires_grad:
                model.v120_im.copy_(ew_u[:, col_off : col_off + 4])
            if model.v126_d_phase.requires_grad:
                model.v126_d_phase.copy_(
                    (2.0 * math.pi) * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    - math.pi
                )

            model.log10_vR.copy_(
                13.2 + 1.0 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g)
            )
            if self.include_type_ii:
                model.log10_vL.copy_(
                    -10.5 + 0.8 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g)
                )
                if model.vL_phase.requires_grad:
                    model.vL_phase.copy_(
                        (2.0 * math.pi) * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                        - math.pi
                    )

            # Targeted hard-negative perturbation matching a PostgreSQL counterexample violation
            if violation_bias is not None:
                if violation_bias == "NON_PERTURBATIVE_YUKAWA":
                    model.y10_re[:, 2] = (
                        4.2 + torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g) * 2.0
                    )
                elif violation_bias in {"LEPTOGENESIS_SCALE_TOO_LOW", "LEPTOGENESIS_INSUFFICIENT_ETA_B"}:
                    model.log10_vR.copy_(
                        9.5 + 0.6 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                    model.log_y126_diag[:, 0] = -7.5
                elif violation_bias == "SUB_GUT_MR_EXCEEDED":
                    model.log10_vR.copy_(
                        15.6 + 0.8 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                    model.log_y126_diag[:, 2] = (
                        0.5 + 0.8 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                elif violation_bias == "LEPTOGENESIS_WRONG_BARYON_SIGN":
                    # Explicitly enforce eta_B < 0 via exact CP-phase conjugation whenever
                    # a sampled texture lands on the positive baryon-asymmetry branch.
                    masses_chk = model()
                    v_ew_chk = model.v_ew_gev
                    for b_i in range(batch_size):
                        b_chk = GUTYukawaBoundaryExport(
                            bridge_hash="neg_sign_chk",
                            config_label="neg_sign_chk",
                            v_ew_gev=v_ew_chk,
                            Y_u=masses_chk.M_u[b_i].cpu().numpy() / v_ew_chk,
                            Y_d=masses_chk.M_d[b_i].cpu().numpy() / v_ew_chk,
                            Y_e=masses_chk.M_e[b_i].cpu().numpy() / v_ew_chk,
                            Y_nu=masses_chk.M_nu_D[b_i].cpu().numpy() / v_ew_chk,
                            M_R_gev=masses_chk.M_R[b_i].cpu().numpy(),
                            M_L_gev=masses_chk.M_L[b_i].cpu().numpy(),
                            M_nu_light_ev=masses_chk.M_nu_light_ev[b_i].cpu().numpy(),
                        )
                        rep_chk = evaluate_flavored_leptogenesis(
                            b_chk, solver_mode="analytic_bdp", include_n2_contribution=False
                        )
                        if abs(rep_chk.eta_B_n1) < 1e-30:
                            # Break accidental CP conservation before checking/flipping baryon sign
                            for p_cp in (model.y10_im, model.y120_im):
                                if p_cp.requires_grad:
                                    p_cp.data[b_i].add_(0.05)
                            masses_nudged = model()
                            b_chk = GUTYukawaBoundaryExport(
                                bridge_hash="neg_sign_chk",
                                config_label="neg_sign_chk",
                                v_ew_gev=v_ew_chk,
                                Y_u=masses_nudged.M_u[b_i].cpu().numpy() / v_ew_chk,
                                Y_d=masses_nudged.M_d[b_i].cpu().numpy() / v_ew_chk,
                                Y_e=masses_nudged.M_e[b_i].cpu().numpy() / v_ew_chk,
                                Y_nu=masses_nudged.M_nu_D[b_i].cpu().numpy() / v_ew_chk,
                                M_R_gev=masses_nudged.M_R[b_i].cpu().numpy(),
                                M_L_gev=masses_nudged.M_L[b_i].cpu().numpy(),
                                M_nu_light_ev=masses_nudged.M_nu_light_ev[b_i].cpu().numpy(),
                            )
                            rep_chk = evaluate_flavored_leptogenesis(
                                b_chk, solver_mode="analytic_bdp", include_n2_contribution=False
                            )
                        if rep_chk.eta_B_n1 >= 0.0:
                            for p_cp in (
                                model.y10_im,
                                model.y126_off_im,
                                model.y120_im,
                                model.v126_d_phase,
                                model.vL_phase,
                                model.v120_im,
                            ):
                                if p_cp.requires_grad:
                                    p_cp.data[b_i].neg_()
                elif violation_bias in {"COSMO_DESI_SUM_MNU_EXCEEDED", "COSMO_PLANCK_SUM_MNU_EXCEEDED"}:
                    # Lower v_R pushes light neutrino masses above 0.064 eV
                    model.log10_vR.copy_(
                        10.8 + 0.4 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                elif violation_bias in {"COSMO_KAMLAND_ZEN_MBB_EXCLUDED", "COSMO_LEGEND_200_MBB_EXCLUDED"}:
                    # Quasi-degenerate heavy light-neutrino spectrum pushing m_bb above KamLAND-Zen bound
                    model.log10_vR.copy_(
                        10.2 + 0.5 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                    qd_l126 = torch.tensor([-4.2, -4.1, -3.9], dtype=torch.float64, device=dev)
                    model.log_y126_diag.copy_(
                        qd_l126.unsqueeze(0)
                        + 0.15 * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                    )
                    if self.include_type_ii:
                        model.log10_vL.copy_(
                            -9.2 + 0.3 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                        )
                elif violation_bias in {"HIGH_CHI2_FIT", "RG_MZ_CHI2_TOO_HIGH", "PROTON_DECAY_SUPER_K_EXCLUDED", "PROTON_DECAY_HYPER_K_EXCLUDED"}:
                    # Flattened / inverted fermion mass hierarchy guaranteeing poor flavor chi2
                    flat_y10 = 0.12 + 0.18 * torch.rand(
                        (batch_size, 6), dtype=torch.float64, device=dev, generator=g
                    )
                    model.y10_re.copy_(flat_y10)
                    model.log_y126_diag.copy_(
                        -2.4 + 0.25 * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                    )
                    model.v10_u_scale.copy_(torch.full((batch_size,), 0.65, dtype=torch.float64, device=dev))
                    model.v10_d_scale.copy_(torch.full((batch_size,), 0.65, dtype=torch.float64, device=dev))
                elif violation_bias in {"RG_LANDAU_POLE_HIT", "RG_HIGGS_INSTABILITY"}:
                    # Large O(3) Yukawas triggering a 1-loop/2-loop RG Landau pole below M_GUT
                    model.y10_re[:, 2] = (
                        2.8 + 0.9 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                    model.log_y126_diag[:, 2] = (
                        1.0 + 0.45 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                elif violation_bias == "RG_ORDERING_SIGN_FLIP":
                    # Deliberately inverted seesaw hierarchy relative to requested ordering
                    wrong_l126 = (
                        torch.tensor([-4.3, -4.1, -1.7], dtype=torch.float64, device=dev)
                        if ordering == "NO"
                        else torch.tensor([-5.8, -3.6, -1.6], dtype=torch.float64, device=dev)
                    )
                    model.log_y126_diag.copy_(
                        wrong_l126.unsqueeze(0)
                        + 0.2 * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                    )
                else:
                    raise ValueError(f"Unsupported violation_bias: {violation_bias!r}")

        return model
