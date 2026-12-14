from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from intertwiner.rg_gauge_yukawa import takagi_factorization

from .benchmarks import ExtractedMassMatrices, GUTTargetBenchmarks, NeutrinoOrdering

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

def _takagi_exact_batch(M_sym: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run exact block-Takagi factorization over arbitrary leading batch dims."""
    orig_shape = M_sym.shape[:-2]
    n = M_sym.shape[-1]
    flat = M_sym.detach().reshape(-1, n, n).cpu().numpy()
    u_list = []
    s_list = []
    for idx in range(flat.shape[0]):
        u_np, s_np = takagi_factorization(flat[idx])
        u_list.append(u_np)
        s_list.append(s_np)
    u_out = torch.from_numpy(np.stack(u_list, axis=0)).to(
        dtype=torch.complex128, device=M_sym.device
    ).reshape(*orig_shape, n, n)
    s_out = torch.from_numpy(np.stack(s_list, axis=0)).to(
        dtype=torch.float64, device=M_sym.device
    ).reshape(*orig_shape, n)
    return u_out, s_out


class _TakagiAutogradFunction(torch.autograd.Function):
    """
    Differentiable Autonne-Takagi factorization M_sym = U_tak @ diag(s) @ U_tak.T:
      - Forward uses vectorized complex SVD + diagonal phase alignment on
        well-separated matrices and delegates degenerate / off-diagonal residual
        slices to ``rg_gauge_yukawa.takagi_factorization`` so train and eval match
        to FP64 precision across arbitrary degeneracies.
      - Backward uses the exact complex-symmetric implicit Wirtinger derivative
        dM -> U R U^T with scale-invariant Lorentzian broadening at degeneracies.
    """

    @staticmethod
    def forward(ctx: Any, M_sym: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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

        S_tak = torch.matmul(torch.matmul(U_tak.conj().transpose(-1, -2), M_sym), U_tak.conj())
        target_diag = torch.diag_embed(s.to(torch.complex128))
        tak_err = torch.amax(torch.abs(S_tak - target_diag), dim=(-2, -1))
        s_scale_flat = s_scale.squeeze(-1)
        if s.shape[-1] > 1:
            deg_gap = torch.amin(torch.abs(s[..., 1:] - s[..., :-1]), dim=-1)
            is_near_deg = deg_gap <= (1e-10 * s_scale_flat)
        else:
            is_near_deg = torch.zeros_like(s_scale_flat, dtype=torch.bool)
        m_finite = (
            torch.isfinite(M_sym.real).all(dim=(-2, -1))
            & torch.isfinite(M_sym.imag).all(dim=(-2, -1))
        )
        needs_exact = ((tak_err > (1e-10 * s_scale_flat)) | is_near_deg | (~torch.isfinite(tak_err))) & m_finite
        if bool(needs_exact.any().item()):
            orig_shape = M_sym.shape[:-2]
            n = M_sym.shape[-1]
            u_flat = U_tak.reshape(-1, n, n).clone()
            s_flat = s.reshape(-1, n).clone()
            m_flat = M_sym.reshape(-1, n, n)
            exact_idx = torch.nonzero(needs_exact.reshape(-1), as_tuple=False).squeeze(-1)
            u_repl, s_repl = _takagi_exact_batch(m_flat.index_select(0, exact_idx))
            u_flat.index_copy_(0, exact_idx, u_repl.to(dtype=U_tak.dtype))
            s_flat.index_copy_(0, exact_idx, s_repl.to(dtype=s.dtype))
            U_tak = u_flat.reshape(*orig_shape, n, n)
            s = s_flat.reshape(*orig_shape, n)

        ctx.save_for_backward(U_tak, s)
        return U_tak, s

    @staticmethod
    def backward(
        ctx: Any,
        grad_U: torch.Tensor | None,
        grad_s: torch.Tensor | None,
    ) -> torch.Tensor:
        U, s = ctx.saved_tensors
        n = s.shape[-1]
        s_scale = torch.clamp(s[..., -1:], min=1e-300)
        s_norm = s / s_scale
        scale_mat = s_scale.unsqueeze(-1)
        eps_sq = 1e-24

        if grad_U is not None:
            A = torch.matmul(U.conj().transpose(-1, -2), grad_U)
            A_re_skew = 0.5 * (A.real - A.real.transpose(-1, -2))
            A_im_sym = 0.5 * (A.imag + A.imag.transpose(-1, -2))
            s_diff = s_norm.unsqueeze(-2) - s_norm.unsqueeze(-1)  # (..., i, j) = (s_j - s_i) / s_scale
            s_sum = s_norm.unsqueeze(-2) + s_norm.unsqueeze(-1)   # (..., i, j) = (s_j + s_i) / s_scale
            inv_diff = (s_diff / (s_diff * s_diff + eps_sq)) / scale_mat
            inv_sum = (s_sum / (s_sum * s_sum + eps_sq)) / scale_mat
            R_re = A_re_skew * inv_diff
            R_im = A_im_sym * inv_sum
        else:
            R_re = torch.zeros((*s.shape[:-1], n, n), dtype=s.dtype, device=s.device)
            R_im = torch.zeros_like(R_re)

        if grad_s is not None:
            R_re = R_re + torch.diag_embed(grad_s)

        R = torch.complex(R_re, R_im)
        grad_M = torch.matmul(torch.matmul(U, R), U.transpose(-1, -2))
        return 0.5 * (grad_M + grad_M.transpose(-1, -2))


def _takagi_ascending(M: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Scale-invariant Autonne-Takagi factorization M = U_tak @ diag(s) @ U_tak.T
    with s ascending (s_0 <= s_1 <= s_2).
      - When autograd is disabled (evaluation), delegates to the exact block-Takagi
        solver in ``rg_gauge_yukawa.takagi_factorization`` (handles arbitrary
        degeneracies to FP64 machine precision).
      - When autograd is enabled (differentiable optimization), runs
        ``_TakagiAutogradFunction`` which preserves exact block-Takagi factors
        even on degenerate/near-degenerate blocks and computes exact complex-symmetric
        implicit gradients.
    """
    M_sym = 0.5 * (M + M.transpose(-1, -2))
    if not torch.is_grad_enabled() or not M_sym.requires_grad:
        return _takagi_exact_batch(M_sym)

    u_out, s_out = _TakagiAutogradFunction.apply(M_sym)
    return u_out, s_out

@functools.lru_cache(maxsize=16)
def _io_perm_tensor(device_str: str) -> torch.Tensor:
    """Return cached PDG Inverted Ordering permutation [1, 2, 0] on the requested device."""
    return torch.tensor([1, 2, 0], dtype=torch.long, device=torch.device(device_str))


@functools.lru_cache(maxsize=64)
def _cached_target_log_pulls(
    m_u: tuple[float, ...],
    rel_u: tuple[float, ...],
    m_d: tuple[float, ...],
    rel_d: tuple[float, ...],
    m_e: tuple[float, ...],
    rel_e: tuple[float, ...],
    device_str: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached FP64 (log_m, rel_err) target tensors on `device_str`."""
    dev = torch.device(device_str)
    return (
        torch.log(torch.tensor(m_u, dtype=torch.float64, device=dev)),
        torch.tensor(rel_u, dtype=torch.float64, device=dev),
        torch.log(torch.tensor(m_d, dtype=torch.float64, device=dev)),
        torch.tensor(rel_d, dtype=torch.float64, device=dev),
        torch.log(torch.tensor(m_e, dtype=torch.float64, device=dev)),
        torch.tensor(rel_e, dtype=torch.float64, device=dev),
    )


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
    perm = _io_perm_tensor(str(M_nu.device))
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

    log_m_u, rel_u_t, log_m_d, rel_d_t, log_m_e, rel_e_t = _cached_target_log_pulls(
        tuple(target.m_u_gev),
        tuple(target.rel_err_u),
        tuple(target.m_d_gev),
        tuple(target.rel_err_d),
        tuple(target.m_e_gev),
        tuple(target.rel_err_e),
        str(dev),
    )

    def _log_pull(pred: torch.Tensor, log_t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return torch.sum(((torch.log(torch.clamp(pred, min=eps)) - log_t) / s) ** 2, dim=-1)

    chi2_u = _log_pull(obs.m_u_gev, log_m_u, rel_u_t)
    chi2_d = _log_pull(obs.m_d_gev, log_m_d, rel_d_t)
    chi2_e = _log_pull(obs.m_e_gev, log_m_e, rel_e_t)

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
