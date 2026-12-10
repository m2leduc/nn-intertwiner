from __future__ import annotations

import math

import torch
import torch.nn as nn

from .complex import TorusCellComplex2D

# =============================================================================
# 3. Exact FP64 Unit-Quaternion SU(2) Primitives & Checkerboard Monte Carlo
# =============================================================================

def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact Hamilton product for SU(2) unit quaternions of shape (..., 4)."""
    a0, a1, a2, a3 = a.unbind(-1)
    b0, b1, b2, b3 = b.unbind(-1)
    return torch.stack(
        [
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ],
        dim=-1,
    )

def quat_inv(q: torch.Tensor) -> torch.Tensor:
    """Exact inverse q^{-1} = (q0, -q1, -q2, -q3) for unit quaternions."""
    return torch.stack([q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]], dim=-1)

def quat_orient(q: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply sign in {+1, -1}: +1 keeps q, -1 returns q^{-1}."""
    s = signs.to(dtype=q.dtype).unsqueeze(-1)
    q0 = q[..., :1]
    q_vec = q[..., 1:] * s
    return torch.cat([q0, q_vec], dim=-1)

def quat_exp_imag(v: torch.Tensor) -> torch.Tensor:
    """Exact SU(2) exponential exp(0, v) = (cos|v|, sinc(|v|/pi) * v) in FP64 with safe v=0 backward."""
    norm_sq = torch.sum(v * v, dim=-1, keepdim=True)
    small = norm_sq < 1e-12
    safe_norm_sq = torch.where(small, torch.ones_like(norm_sq), norm_sq)
    safe_norm = torch.sqrt(safe_norm_sq)
    sinc_val = torch.where(small, 1.0 - norm_sq / 6.0, torch.sin(safe_norm) / safe_norm)
    cos_val = torch.where(small, 1.0 - 0.5 * norm_sq, torch.cos(safe_norm))
    return torch.cat([cos_val, sinc_val * v], dim=-1)

def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=1e-15)

def random_su2(shape: tuple[int, ...], device: torch.device, gen: torch.Generator | None = None) -> torch.Tensor:
    """Haar-uniform SU(2) elements via isotropic Gaussian normalization on S^3."""
    raw = torch.randn(*shape, 4, dtype=torch.float64, device=device, generator=gen)
    return quat_normalize(raw)

def gauge_transform_links(
    complex_2d: TorusCellComplex2D,
    U: torch.Tensor,
    omega: torch.Tensor,
) -> torch.Tensor:
    """Apply local gauge transformation U_{u->v} -> Omega_u * U_{u->v} * Omega_v^{-1}."""
    om_u = omega[..., complex_2d.edge_src_t, :]
    om_v = omega[..., complex_2d.edge_dst_t, :]
    return quat_mul(quat_mul(om_u, U), quat_inv(om_v))

def compute_plaquette_holonomies(
    complex_2d: TorusCellComplex2D, U: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return untraced SU(2) plaquettes P_f (..., n2, 4) and gauge-invariant ReTr(P_f)/2."""
    pe = complex_2d.plaq_edges_t  # (n2, 4)
    ps = complex_2d.plaq_signs_t  # (n2, 4)
    u0 = quat_orient(U[..., pe[:, 0], :], ps[:, 0])
    u1 = quat_orient(U[..., pe[:, 1], :], ps[:, 1])
    u2 = quat_orient(U[..., pe[:, 2], :], ps[:, 2])
    u3 = quat_orient(U[..., pe[:, 3], :], ps[:, 3])
    P = quat_mul(quat_mul(quat_mul(u0, u1), u2), u3)
    return P, P[..., 0]

def compute_rect_wilson_loops(
    complex_2d: TorusCellComplex2D, U: torch.Tensor
) -> torch.Tensor:
    """Return gauge-invariant 2x1 Wilson loop traces ReTr(W_{2x1})/2 of shape (..., n2)."""
    re = complex_2d.rect_edges_t  # (n2, 6)
    rs = complex_2d.rect_signs_t  # (n2, 6)
    W = quat_orient(U[..., re[:, 0], :], rs[:, 0])
    for k in range(1, 6):
        W = quat_mul(W, quat_orient(U[..., re[:, k], :], rs[:, k]))
    return W[..., 0]

def compute_edge_staples(
    complex_2d: TorusCellComplex2D,
    U: torch.Tensor,
    edge_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute both staples S_{e,0}, S_{e,1} for selected edges (or all n1 edges): shape (..., K, 2, 4)."""
    if edge_indices is None:
        se = complex_2d.staple_edges_t  # (n1, 2, 3)
        ss = complex_2d.staple_signs_t  # (n1, 2, 3)
    else:
        se = complex_2d.staple_edges_t[edge_indices]  # (K, 2, 3)
        ss = complex_2d.staple_signs_t[edge_indices]  # (K, 2, 3)
    a = quat_orient(U[..., se[:, :, 0], :], ss[:, :, 0])
    b = quat_orient(U[..., se[:, :, 1], :], ss[:, :, 1])
    c = quat_orient(U[..., se[:, :, 2], :], ss[:, :, 2])
    return quat_mul(quat_mul(a, b), c)

def sample_su2_wilson_ensemble(
    complex_2d: TorusCellComplex2D,
    beta: float,
    *,
    batch_size: int = 16,
    n_sweeps: int = 80,
    step_eps: float = 0.55,
    seed: int = 42,
) -> torch.Tensor:
    """
    Vectorized checkerboard Metropolis sampler for 2D pure SU(2) Wilson gauge theory
    S[U] = -beta * sum_f (1/2) Tr(P_f). Exact detailed balance on 4 disjoint sublattices.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    L = complex_2d.L
    if L % 2 != 0:
        raise ValueError(
            f"Checkerboard Metropolis requires even L for exact detailed balance, got L={L}."
        )
    dev = complex_2d.device
    gen = torch.Generator(device=dev).manual_seed(seed)

    # Start near cold configuration for rapid thermalization at moderate/weak coupling
    U = torch.zeros((batch_size, complex_2d.n1, 4), dtype=torch.float64, device=dev)
    U[..., 0] = 1.0
    if beta < 2.0:
        U = random_su2((batch_size, complex_2d.n1), dev, gen)

    # Partition edges into 4 non-interacting sublattices (no two edges share a plaquette)
    sublattices: list[torch.Tensor] = []
    for orient in (0, 1):
        for parity in (0, 1):
            idxs = [
                orient * complex_2d.n0 + x * L + y
                for x in range(L)
                for y in range(L)
                if ((x + y) % 2 == parity)
            ]
            sublattices.append(torch.tensor(idxs, dtype=torch.long, device=dev))

    with torch.no_grad():
        for _ in range(n_sweeps):
            for sub_idx in sublattices:
                staples = compute_edge_staples(complex_2d, U, edge_indices=sub_idx)  # (B, K, 2, 4)
                staple_sum = staples.sum(dim=-2)                           # (B, K, 4)
                U_cur = U[:, sub_idx]

                # Propose symmetric SU(2) perturbation delta = exp(0, eps * N(0, I))
                v_prop = torch.randn(
                    (batch_size, len(sub_idx), 3), dtype=torch.float64, device=dev, generator=gen
                ) * step_eps
                U_prop = quat_normalize(quat_mul(quat_exp_imag(v_prop), U_cur))

                # Action change: dS = -beta * (U_prop - U_cur) . staple_sum
                dS = -beta * torch.sum((U_prop - U_cur) * staple_sum, dim=-1)
                accept_prob = torch.clamp(torch.exp(-dS), max=1.0)
                u_rand = torch.rand(
                    (batch_size, len(sub_idx)), dtype=torch.float64, device=dev, generator=gen
                )
                accept = (u_rand < accept_prob).unsqueeze(-1)
                U[:, sub_idx] = torch.where(accept, U_prop, U_cur)

    return U

# =============================================================================
# 4. Module A: Gauge-Equivariant Simplicial RG Layer & Block-Spin Coarse-Grainer
# =============================================================================

class GaugeEquivariantSimplicialLayer(nn.Module):
    """
    Exact SU(2) gauge-equivariant simplicial neural flow layer on (C_2 -> C_1 -> C_0):
      1. Computes invariant 2-cell (plaquette) traces w_f = ReTr(P_f)/2.
      2. Gathers incident plaquette features onto 1-cells via d2^T and computes
         strictly gauge-invariant scalar smearing weights rho_theta(w_{f1}, w_{f2}).
      3. Updates 1-cell SU(2) links via exact L-Exp covariant smearing:
             U'_e = exp(dt * sum_k rho_{e,k} * Im(S_{e,k} * U_e^{-1})) * U_e
      Guarantees U'(T_Omega U) == T_Omega U'(U) to FP64 machine precision (~1e-15).
    """

    def __init__(self, hidden_dim: int = 16, base_rate: float = 0.12) -> None:
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(2, hidden_dim, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, dtype=torch.float64),
            nn.Sigmoid(),
        )
        self.log_rate = nn.Parameter(torch.tensor(math.log(base_rate), dtype=torch.float64))

    def step_with_mean_weight(
        self, complex_2d: TorusCellComplex2D, U: torch.Tensor, *, dt: float = 1.0
    ) -> tuple[torch.Tensor, float]:
        _, plaq_tr = compute_plaquette_holonomies(complex_2d, U)         # (..., n2)
        staples = compute_edge_staples(complex_2d, U)                    # (..., n1, 2, 4)

        # Incident plaquette traces on each edge: shape (..., n1, 2)
        inc_tr = plaq_tr[..., complex_2d.staple_plaqs_t]
        mean_tr = inc_tr.mean(dim=-1, keepdim=True)
        # Per-staple gauge-invariant feature [w_f, |w_f - mean(w)|]
        feat = torch.stack([inc_tr, torch.abs(inc_tr - mean_tr)], dim=-1)  # (..., n1, 2, 2)
        rate = torch.exp(self.log_rate)
        weights = rate * self.gate_net(feat)                               # (..., n1, 2, 1)

        # Locally transforming su(2) algebra elements Im(S_{e,k} * U_e^{-1}) at edge source
        U_inv = quat_inv(U).unsqueeze(-2)                                  # (..., n1, 1, 4)
        local_hol = quat_mul(staples, U_inv)                               # (..., n1, 2, 4)
        alg_vec = torch.sum(weights * local_hol[..., 1:], dim=-2)          # (..., n1, 3)

        # Exact covariant L-Exp update preserving SU(2) manifold & local gauge symmetry
        E_upd = quat_exp_imag(dt * alg_vec)
        U_next = quat_normalize(quat_mul(E_upd, U))
        return U_next, float(weights.detach().mean().item())

    def forward(
        self, complex_2d: TorusCellComplex2D, U: torch.Tensor, *, dt: float = 1.0
    ) -> torch.Tensor:
        return self.step_with_mean_weight(complex_2d, U, dt=dt)[0]

def coarse_grain_su2_2x2(
    fine: TorusCellComplex2D,
    U_fine: torch.Tensor,
    *,
    coarse_complex: TorusCellComplex2D | None = None,
) -> tuple[TorusCellComplex2D, torch.Tensor]:
    """
    Exact gauge-equivariant 2x2 block-spin decimation (L -> L/2):
      U^coarse_h(X, Y) = U_h(2X, 2Y) * U_h(2X+1, 2Y)
      U^coarse_v(X, Y) = U_v(2X, 2Y) * U_v(2X, 2Y+1)
    """
    if fine.L % 2 != 0 or fine.L < 4:
        raise ValueError(f"2x2 coarse-graining requires even L >= 4, got {fine.L}.")
    L = fine.L
    Lc = L // 2
    if coarse_complex is not None:
        if coarse_complex.L != Lc:
            raise ValueError(f"coarse_complex.L={coarse_complex.L} != expected L/2={Lc}.")
        coarse = coarse_complex
    else:
        coarse = TorusCellComplex2D(Lc, device=fine.device)

    h1_idx, h2_idx, v1_idx, v2_idx = [], [], [], []
    for X in range(Lc):
        for Y in range(Lc):
            x, y = 2 * X, 2 * Y
            h1_idx.append(x * L + y)
            h2_idx.append(((x + 1) % L) * L + y)
            v1_idx.append(fine.n0 + x * L + y)
            v2_idx.append(fine.n0 + x * L + ((y + 1) % L))

    t_h1 = torch.tensor(h1_idx, dtype=torch.long, device=fine.device)
    t_h2 = torch.tensor(h2_idx, dtype=torch.long, device=fine.device)
    t_v1 = torch.tensor(v1_idx, dtype=torch.long, device=fine.device)
    t_v2 = torch.tensor(v2_idx, dtype=torch.long, device=fine.device)

    U_h = quat_mul(U_fine[..., t_h1, :], U_fine[..., t_h2, :])
    U_v = quat_mul(U_fine[..., t_v1, :], U_fine[..., t_v2, :])
    U_coarse = quat_normalize(torch.cat([U_h, U_v], dim=-2))
    return coarse, U_coarse
