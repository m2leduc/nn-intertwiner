"""Differentiable FP64 Autonne-Takagi factorization with zero-sync GPU Jacobi refinement."""
from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np
import torch

from intertwiner.rg_gauge_yukawa import takagi_factorization

from .benchmarks import NeutrinoOrdering


def _svd_ascending(M: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable complex SVD returning (U_asc, S_asc) sorted ascending (gen 1, 2, 3)."""
    U, S, _ = torch.linalg.svd(M)
    return U.flip(-1), S.flip(-1)


@functools.lru_cache(maxsize=16)
def _io_perm_tensor(device_str: str) -> torch.Tensor:
    """Return cached PDG Inverted Ordering permutation [1, 2, 0] on the requested device."""
    return torch.tensor([1, 2, 0], dtype=torch.long, device=torch.device(device_str))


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


def _takagi_2x2_batch(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Vectorized FP64 exact 2x2 unitary V such that V^H @ [[a, b], [b, d]] @ V^* is
    real, non-negative, and diagonal without squaring the condition number.
    """
    a_abs_raw = a.abs()
    b_abs_raw = b.abs()
    d_abs_raw = d.abs()
    scale = torch.maximum(torch.maximum(a_abs_raw, b_abs_raw), d_abs_raw)
    nz = scale > 0.0
    safe_scale = torch.where(nz, scale, torch.ones_like(scale))

    a_n = a / safe_scale
    b_n = b / safe_scale
    d_n = d / safe_scale

    p = a_n.abs()
    q = d_n.abs()
    zeros = torch.zeros_like(p)
    alpha = torch.where(p > 0.0, 0.5 * torch.atan2(a_n.imag, a_n.real), zeros)
    beta = torch.where(q > 0.0, 0.5 * torch.atan2(d_n.imag, d_n.real), zeros)
    ea = torch.complex(torch.cos(alpha), torch.sin(alpha))
    eb = torch.complex(torch.cos(beta), torch.sin(beta))

    ab_neg = -(alpha + beta)
    b_p = b_n * torch.complex(torch.cos(ab_neg), torch.sin(ab_neg))
    bp_nz = b_p.abs() > 0.0

    r = b_p.real
    u = b_p.imag
    d_minus = q - p
    d_plus = q + p
    s_minus = torch.where(d_minus < 0.0, -torch.ones_like(d_minus), torch.ones_like(d_minus))
    abs_d_minus = d_minus.abs()
    x = -r * d_plus * s_minus
    y = u * abs_d_minus
    rad = torch.hypot(x, y)

    phi_rad = torch.where(rad > 0.0, torch.atan2(y, x), torch.full_like(p, 0.5 * math.pi))
    theta_rad = torch.where(
        rad > 0.0,
        0.5 * torch.atan2(2.0 * rad, abs_d_minus * d_plus),
        0.5 * torch.atan2(2.0 * u, d_plus),
    )
    phi = torch.where(d_plus > 0.0, phi_rad, zeros)
    theta = torch.where(d_plus > 0.0, theta_rad, torch.full_like(p, 0.25 * math.pi))
    phi = torch.where(bp_nz, phi, zeros)
    theta = torch.where(bp_nz, theta, zeros)

    c = torch.cos(theta)
    s = torch.sin(theta)
    ep = torch.complex(torch.cos(phi), torch.sin(phi))
    em = ep.conj()

    v1_00 = ea * c
    v1_01 = -ea * em * s
    v1_10 = eb * ep * s
    v1_11 = eb * c

    # Final diagonal half-phase alignment of v1^H @ [[a_n, b_n], [b_n, d_n]] @ v1^*
    v1_00c, v1_01c = v1_00.conj(), v1_01.conj()
    v1_10c, v1_11c = v1_10.conj(), v1_11.conj()
    b00 = v1_00c * (a_n * v1_00c + b_n * v1_10c) + v1_10c * (b_n * v1_00c + d_n * v1_10c)
    b11 = v1_01c * (a_n * v1_01c + b_n * v1_11c) + v1_11c * (b_n * v1_01c + d_n * v1_11c)

    g0 = torch.where(b00.abs() > 0.0, 0.5 * torch.atan2(b00.imag, b00.real), zeros)
    g1 = torch.where(b11.abs() > 0.0, 0.5 * torch.atan2(b11.imag, b11.real), zeros)
    eg0 = torch.complex(torch.cos(g0), torch.sin(g0))
    eg1 = torch.complex(torch.cos(g1), torch.sin(g1))

    ones_c = torch.ones_like(v1_00)
    zeros_c = torch.zeros_like(v1_00)
    v00 = torch.where(nz, v1_00 * eg0, ones_c)
    v01 = torch.where(nz, v1_01 * eg1, zeros_c)
    v10 = torch.where(nz, v1_10 * eg0, zeros_c)
    v11 = torch.where(nz, v1_11 * eg1, ones_c)
    return v00, v01, v10, v11


def _takagi_jacobi_refine(
    U_init: torch.Tensor,
    S_init: torch.Tensor,
    m_finite: torch.Tensor,
    *,
    n_sweeps: int = 6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Branchless FP64 complex-symmetric 2x2 Jacobi Takagi refinement directly on GPU/CPU.
    Zero `.item()` host syncs and zero CPU transfers; eliminates off-diagonal residuals
    across exact 2-fold/3-fold degeneracies and near-degenerate blocks to FP64 precision.
    """
    n = S_init.shape[-1]
    S_cur = 0.5 * (S_init + S_init.transpose(-1, -2))
    U_cur = U_init.clone()

    if n >= 2:
        ones_c = torch.ones(S_cur.shape[:-2], dtype=S_cur.dtype, device=S_cur.device)
        zeros_c = torch.zeros_like(ones_c)
        sweeps = 1 if n == 2 else n_sweeps
        for _ in range(sweeps):
            for p in range(n - 1):
                for q in range(p + 1, n):
                    a = S_cur[..., p, p]
                    b = S_cur[..., p, q]
                    d = S_cur[..., q, q]
                    pair_scale = torch.clamp(torch.maximum(a.abs(), d.abs()), min=1e-300)
                    active = (b.abs() > (1e-15 * pair_scale)) & m_finite

                    v00, v01, v10, v11 = _takagi_2x2_batch(a, b, d)
                    v00 = torch.where(active, v00, ones_c)
                    v01 = torch.where(active, v01, zeros_c)
                    v10 = torch.where(active, v10, zeros_c)
                    v11 = torch.where(active, v11, ones_c)

                    # Right-multiply columns (p, q) of S_cur by V^*
                    v00c, v01c, v10c, v11c = v00.conj(), v01.conj(), v10.conj(), v11.conj()
                    sc_p = S_cur[..., :, p]
                    sc_q = S_cur[..., :, q]
                    new_cp = sc_p * v00c.unsqueeze(-1) + sc_q * v10c.unsqueeze(-1)
                    new_cq = sc_p * v01c.unsqueeze(-1) + sc_q * v11c.unsqueeze(-1)
                    S_cur[..., :, p] = new_cp
                    S_cur[..., :, q] = new_cq

                    # Left-multiply rows (p, q) of S_cur by V^H
                    sr_p = S_cur[..., p, :]
                    sr_q = S_cur[..., q, :]
                    new_rp = v00c.unsqueeze(-1) * sr_p + v10c.unsqueeze(-1) * sr_q
                    new_rq = v01c.unsqueeze(-1) * sr_p + v11c.unsqueeze(-1) * sr_q
                    S_cur[..., p, :] = new_rp
                    S_cur[..., q, :] = new_rq
                    S_cur = 0.5 * (S_cur + S_cur.transpose(-1, -2))

                    # Right-multiply columns (p, q) of U_cur by V
                    u_p = U_cur[..., :, p]
                    u_q = U_cur[..., :, q]
                    new_up = u_p * v00.unsqueeze(-1) + u_q * v10.unsqueeze(-1)
                    new_uq = u_p * v01.unsqueeze(-1) + u_q * v11.unsqueeze(-1)
                    U_cur[..., :, p] = new_up
                    U_cur[..., :, q] = new_uq

    diag_cur = torch.diagonal(S_cur, dim1=-2, dim2=-1)
    s_final = diag_cur.abs()
    zero_f = torch.zeros_like(s_final)
    final_phases = torch.where(s_final > 0.0, 0.5 * torch.atan2(diag_cur.imag, diag_cur.real), zero_f)
    U_cur = U_cur * torch.complex(torch.cos(final_phases), torch.sin(final_phases)).unsqueeze(-2)

    # Sort ascending by s_final while guarding non-finite slices
    safe_s = torch.where(m_finite.unsqueeze(-1), s_final, torch.zeros_like(s_final))
    order = torch.argsort(safe_s, dim=-1, stable=True)
    s_sorted = torch.gather(s_final, -1, order)
    u_sorted = torch.gather(U_cur, -1, order.unsqueeze(-2).expand_as(U_cur))

    # Match takagi_factorization convention for exact zero matrices (U = I, s = 0)
    is_zero = (s_sorted[..., -1] == 0.0) & m_finite
    eye = torch.eye(n, dtype=U_cur.dtype, device=U_cur.device).expand_as(u_sorted)
    u_sorted = torch.where(is_zero.unsqueeze(-1).unsqueeze(-1), eye, u_sorted)
    return u_sorted, s_sorted


class _TakagiAutogradFunction(torch.autograd.Function):
    """
    Differentiable Autonne-Takagi factorization M_sym = U_tak @ diag(s) @ U_tak.T:
      - Forward uses vectorized complex SVD + diagonal phase alignment. On CUDA,
        resolves degenerate/off-diagonal residuals purely on GPU via branchless
        FP64 complex-symmetric 2x2 Jacobi sweeps (zero `.item()` host syncs). On
        CPU, delegates only flagged degenerate slices to exact `takagi_factorization`.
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
        m_finite = (
            torch.isfinite(M_sym.real).all(dim=(-2, -1))
            & torch.isfinite(M_sym.imag).all(dim=(-2, -1))
        )

        if M_sym.device.type == "cuda":
            n_sw = max(6, 2 * M_sym.shape[-1])
            U_ref, s_ref = _takagi_jacobi_refine(U_tak, S_tak, m_finite, n_sweeps=n_sw)
            U_tak = torch.where(m_finite.unsqueeze(-1).unsqueeze(-1), U_ref, U_tak)
            s = torch.where(m_finite.unsqueeze(-1), s_ref, s)
            # Branchless residual guard: run a deeper Jacobi pass if any slice exceeds tol
            S_chk = torch.matmul(torch.matmul(U_tak.conj().transpose(-1, -2), M_sym), U_tak.conj())
            tak_err = torch.amax(torch.abs(S_chk - torch.diag_embed(s.to(torch.complex128))), dim=(-2, -1))
            needs_extra = (tak_err > (1e-10 * s_scale.squeeze(-1))) & m_finite
            U_ref2, s_ref2 = _takagi_jacobi_refine(U_tak, S_chk, needs_extra, n_sweeps=max(10, 3 * M_sym.shape[-1]))
            U_tak = torch.where(needs_extra.unsqueeze(-1).unsqueeze(-1), U_ref2, U_tak)
            s = torch.where(needs_extra.unsqueeze(-1), s_ref2, s)
        else:
            target_diag = torch.diag_embed(s.to(torch.complex128))
            tak_err = torch.amax(torch.abs(S_tak - target_diag), dim=(-2, -1))
            s_scale_flat = s_scale.squeeze(-1)
            if s.shape[-1] > 1:
                deg_gap = torch.amin(torch.abs(s[..., 1:] - s[..., :-1]), dim=-1)
                is_near_deg = deg_gap <= (1e-10 * s_scale_flat)
            else:
                is_near_deg = torch.zeros_like(s_scale_flat, dtype=torch.bool)
            needs_exact = (
                (tak_err > (1e-10 * s_scale_flat)) | is_near_deg | (~torch.isfinite(tak_err))
            ) & m_finite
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
            s_diff = s_norm.unsqueeze(-2) - s_norm.unsqueeze(-1)
            s_sum = s_norm.unsqueeze(-2) + s_norm.unsqueeze(-1)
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
      - When autograd is disabled (evaluation), delegates to exact `takagi_factorization`.
      - When autograd is enabled (differentiable optimization), runs `_TakagiAutogradFunction`.
    """
    if M.ndim < 2 or M.shape[-2] != M.shape[-1]:
        raise ValueError(f"Takagi factorization requires square matrices, got shape {tuple(M.shape)}.")
    if M.numel() == 0:
        # No slices to stack or diagonalize. Preserve batch axes and the autograd connection.
        empty = M.to(torch.complex128)
        return empty, empty.diagonal(dim1=-2, dim2=-1).real
    # The phase alignment and backward pass use complex FP64 even for real inputs.
    if M.dtype != torch.complex128:
        M = M.to(torch.complex128)
    M_sym = 0.5 * (M + M.transpose(-1, -2))
    if not torch.is_grad_enabled() or not M_sym.requires_grad:
        return _takagi_exact_batch(M_sym)

    u_out, s_out = _TakagiAutogradFunction.apply(M_sym)
    return u_out, s_out


def _takagi_neutrino_ordered(
    M_nu: torch.Tensor, ordering: NeutrinoOrdering
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Return (U_nu_pdg, m_nu_pdg) via Autonne-Takagi factorization in standard PDG
    eigenstate order (nu_1, nu_2, nu_3):
      - NO: (s_0, s_1, s_2) -> (m_1, m_2, m_3) with m_1 <= m_2 <= m_3.
      - IO: permute ascending Takagi by [1, 2, 0] -> (s_1, s_2, s_0) = (m_1, m_2, m_3).
    """
    if ordering not in ("NO", "IO"):
        raise ValueError(f"ordering must be 'NO' or 'IO', got {ordering!r}.")
    if M_nu.shape[-2:] != (3, 3):
        raise ValueError(f"Expected neutrino matrices of shape (..., 3, 3), got {tuple(M_nu.shape)}.")
    U_asc, s_asc = _takagi_ascending(M_nu)
    if ordering == "NO":
        return U_asc, s_asc
    perm = _io_perm_tensor(str(M_nu.device))
    return U_asc.index_select(-1, perm), s_asc.index_select(-1, perm)


__all__ = [
    "_TakagiAutogradFunction",
    "_io_perm_tensor",
    "_svd_ascending",
    "_takagi_2x2_batch",
    "_takagi_ascending",
    "_takagi_exact_batch",
    "_takagi_jacobi_refine",
    "_takagi_neutrino_ordered",
]
