from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from intertwiner.clifford_yukawa_higgs import Spin10SMMassAnalyzer, Spin10YukawaBasis

from .benchmarks import ExtractedMassMatrices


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

    def to_cpu_clone(self) -> DifferentiableSpin10MassExtractor:
        """
        Return a cached read-only CPU copy of this extractor's Clifford & SM buffers
        with zero recomputation of Spin10YukawaBasis or Spin10SMMassAnalyzer.
        """
        if self.device.type == "cpu":
            return self
        cached = self.__dict__.get("_cpu_clone")
        if isinstance(cached, DifferentiableSpin10MassExtractor):
            return cached
        clone = object.__new__(type(self))
        nn.Module.__init__(clone)
        clone.basis = self.basis
        clone.u_L_slots = self.u_L_slots
        clone.u_Rc_slots = self.u_Rc_slots
        clone.d_L_slots = self.d_L_slots
        clone.d_Rc_slots = self.d_Rc_slots
        clone.e_L_slot = self.e_L_slot
        clone.e_Rc_slot = self.e_Rc_slot
        clone.nu_L_slot = self.nu_L_slot
        clone.nu_Rc_slot = self.nu_Rc_slot
        non_persistent = self._non_persistent_buffers_set
        for name, buf in self.named_buffers(recurse=False):
            clone.register_buffer(
                name,
                buf.detach().to(device="cpu").clone(),
                persistent=(name not in non_persistent),
            )
        object.__setattr__(self, "_cpu_clone", clone)
        return clone

    def export_cpu_snapshot(self) -> dict[str, object]:
        """Serialize read-only CPU buffers & slot indices as plain NumPy arrays for worker init."""
        cpu_self = self.to_cpu_clone()
        return {
            "slots": {
                "u_L_slots": cpu_self.u_L_slots,
                "u_Rc_slots": cpu_self.u_Rc_slots,
                "d_L_slots": cpu_self.d_L_slots,
                "d_Rc_slots": cpu_self.d_Rc_slots,
                "e_L_slot": cpu_self.e_L_slot,
                "e_Rc_slot": cpu_self.e_Rc_slot,
                "nu_L_slot": cpu_self.nu_L_slot,
                "nu_Rc_slot": cpu_self.nu_Rc_slot,
            },
            "buffers": {
                name: (buf.detach().numpy().copy(), name not in cpu_self._non_persistent_buffers_set)
                for name, buf in cpu_self.named_buffers(recurse=False)
            },
        }

    @classmethod
    def from_cpu_snapshot(cls, snapshot: dict[str, object]) -> DifferentiableSpin10MassExtractor:
        """Reconstruct a CPU extractor directly from `export_cpu_snapshot()` without basis rebuild."""
        clone = object.__new__(cls)
        nn.Module.__init__(clone)
        slots = snapshot["slots"]
        assert isinstance(slots, dict)
        for k, v in slots.items():
            setattr(clone, k, v)
        buffers = snapshot["buffers"]
        assert isinstance(buffers, dict)
        for name, (arr, persistent) in buffers.items():
            clone.register_buffer(name, torch.from_numpy(arr.copy()), persistent=bool(persistent))
        return clone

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
            m_R_sv=s_r.flip(-1),
        )
