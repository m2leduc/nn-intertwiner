from __future__ import annotations

import torch
import torch.nn as nn

from .complex import SparseMatrixCSR

# =============================================================================
# 5. Module B: Equivariant Tanner Graph Neural Belief Propagation (QEC / Z2)
# =============================================================================

class EquivariantTannerNeuralBP(nn.Module):
    """
    Permutation- and Z2-syndrome-equivariant Neural Belief Propagation over an
    arbitrary CSS parity-check matrix H (n_checks x n_qubits).
    Homogeneous weight sharing across all Tanner edges guarantees zero-shot OOD
    transfer across code distances (e.g., train at d=4, evaluate at d=8, 12).
    """

    def __init__(self, n_iters: int = 8) -> None:
        super().__init__()
        self.n_iters = n_iters
        # Shared per-iteration check/variable scaling & learnable damping parameters
        self.alpha_c2v = nn.Parameter(torch.ones(n_iters, dtype=torch.float64) * 0.9)
        self.beta_v2c = nn.Parameter(torch.ones(n_iters, dtype=torch.float64) * 0.85)
        self.logit_damp = nn.Parameter(torch.zeros(n_iters, dtype=torch.float64))
        self.gamma_out = nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
        self._edge_cache: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor]] = {}

    @staticmethod
    def _extract_tanner_edges(
        H_csr: SparseMatrixCSR, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        chk_list: list[int] = []
        var_list: list[int] = []
        for c in range(H_csr.shape[0]):
            for idx in range(H_csr.row_ptr[c], H_csr.row_ptr[c + 1]):
                chk_list.append(c)
                var_list.append(H_csr.col_idx[idx])
        return (
            torch.tensor(chk_list, dtype=torch.long, device=device),
            torch.tensor(var_list, dtype=torch.long, device=device),
        )

    def _get_tanner_edges(
        self, H_csr: SparseMatrixCSR, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (H_csr.topology_digest(), str(device))
        cached = self._edge_cache.get(key)
        if cached is None:
            if len(self._edge_cache) >= 64:
                self._edge_cache.clear()
            cached = self._extract_tanner_edges(H_csr, device)
            self._edge_cache[key] = cached
        return cached

    def forward(
        self,
        H_csr: SparseMatrixCSR,
        syndrome: torch.Tensor,
        channel_llr: torch.Tensor,
    ) -> torch.Tensor:
        """
        syndrome:    (B, n_checks) float in {0.0, 1.0}
        channel_llr: (B, n_qubits) float prior log((1-p)/p)
        returns:     (B, n_qubits) posterior LLR (>0 => no error, <0 => error)
        """
        if H_csr.field != "GF2":
            raise ValueError(
                f"EquivariantTannerNeuralBP requires a GF2 parity-check matrix, got field={H_csr.field!r}."
            )
        if channel_llr.ndim != 2:
            raise ValueError(
                f"channel_llr must be 2D (B, n_qubits), got shape {tuple(channel_llr.shape)}."
            )
        if syndrome.ndim != 2:
            raise ValueError(
                f"syndrome must be 2D (B, n_checks), got shape {tuple(syndrome.shape)}."
            )
        dev = channel_llr.device
        dtype = channel_llr.dtype
        B, n_vars = channel_llr.shape
        n_chks = H_csr.shape[0]
        if n_vars != H_csr.shape[1]:
            raise ValueError(
                f"channel_llr qubit count {n_vars} != H_csr.shape[1] ({H_csr.shape[1]})."
            )
        if syndrome.shape != (B, n_chks):
            raise ValueError(
                f"syndrome shape {tuple(syndrome.shape)} != expected {(B, n_chks)}."
            )
        chk_idx, var_idx = self._get_tanner_edges(H_csr, dev)
        n_edges = chk_idx.shape[0]

        # Syndrome parity sign (-1)^{s_c} per check
        syn_sign = 1.0 - 2.0 * syndrome.to(dtype=dtype)  # (B, n_chks)
        m_v2c = channel_llr[:, var_idx].clone()  # (B, n_edges)
        m_c2v = torch.zeros((B, n_edges), dtype=dtype, device=dev)

        for it in range(self.n_iters):
            # --- Check-to-Variable step (exact tanh product excluding self) ---
            t_in = torch.tanh(0.5 * torch.clamp(m_v2c, -18.0, 18.0))
            sign_t = torch.where(t_in < 0, -1.0, 1.0)
            log_abs = torch.log(torch.clamp(torch.abs(t_in), min=1e-12))

            # Aggregate per check via index_add_ (100% permutation-equivariant)
            neg_count = torch.zeros((B, n_chks), dtype=dtype, device=dev)
            neg_count.index_add_(1, chk_idx, (sign_t < 0).to(dtype))
            sum_log = torch.zeros((B, n_chks), dtype=dtype, device=dev)
            sum_log.index_add_(1, chk_idx, log_abs)

            # Cavity values excluding edge e itself
            excl_neg = neg_count[:, chk_idx] - (sign_t < 0).to(dtype)
            excl_sign = syn_sign[:, chk_idx] * torch.where((excl_neg % 2) > 0.5, -1.0, 1.0)
            excl_mag = torch.exp(torch.clamp(sum_log[:, chk_idx] - log_abs, max=0.0))
            prod_excl = torch.clamp(excl_sign * excl_mag, min=-1.0 + 1e-12, max=1.0 - 1e-12)

            damp = torch.sigmoid(self.logit_damp[it].to(dtype=dtype))
            m_c2v_new = self.alpha_c2v[it].to(dtype=dtype) * (2.0 * torch.atanh(prod_excl))
            m_c2v = (1.0 - damp) * m_c2v + damp * m_c2v_new

            # --- Variable-to-Check step (sum incoming checks excluding self) ---
            sum_c2v = torch.zeros((B, n_vars), dtype=dtype, device=dev)
            sum_c2v.index_add_(1, var_idx, m_c2v)
            m_v2c_new = channel_llr[:, var_idx] + self.beta_v2c[it].to(dtype=dtype) * (sum_c2v[:, var_idx] - m_c2v)
            m_v2c = (1.0 - damp) * m_v2c + damp * m_v2c_new

        total_c2v = torch.zeros((B, n_vars), dtype=dtype, device=dev)
        total_c2v.index_add_(1, var_idx, m_c2v)
        return channel_llr + self.gamma_out.to(dtype=dtype) * total_c2v
