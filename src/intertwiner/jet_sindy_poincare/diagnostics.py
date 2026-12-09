from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch

from intertwiner.rg_beta_generator import JetSpaceSample

from .basis import build_basis_terms, eval_basis_and_jacobian
from .models import DynamicalInvariantSpec, SymbolDecl, hash_dynamical_spec, pack_jet_trajectories
from .poincare import AIPoincareResult, estimate_intrinsic_dimension_ai_poincare
from .sindy import (
    SINDyVectorField,
    discover_symmetries_and_structure_constants,
    discover_unnamed_invariants,
    fit_jet_sindy,
)

_ripser_fn: Any = None
try:
    from ripser import ripser as _ripser_imported

    _ripser_fn = _ripser_imported
except ImportError:
    pass

# =============================================================================
# 7. Dynamical & Topological Fingerprints (Lyapunov, Koopman EDMD, Betti)
# =============================================================================

def estimate_lyapunov_spectrum(
    t_arr: np.ndarray,
    x_arr: np.ndarray,
    sindy_field: SINDyVectorField,
) -> list[float]:
    """Benettin QR tangent-space Lyapunov spectrum in FP64 along one trajectory."""
    T, N = x_arr.shape
    if T < 3:
        return [0.0] * N

    _, J_seq = sindy_field.eval_F_and_J(x_arr)
    Q = np.eye(N, dtype=np.float64)
    log_sum = np.zeros(N, dtype=np.float64)
    total_time = 0.0

    for k in range(T - 1):
        dt = float(t_arr[k + 1] - t_arr[k])
        if abs(dt) < 1e-15:
            continue
        # Midpoint RK2 tangent propagator for dQ/dt = J(t) Q
        J0, J1 = J_seq[k], J_seq[k + 1]
        Q_mid = Q + 0.5 * dt * (J0 @ Q)
        Q_next = Q + dt * (0.5 * (J0 + J1) @ Q_mid)
        Q, R = np.linalg.qr(Q_next)
        diag = np.abs(np.diag(R))
        diag = np.maximum(diag, 1e-300)
        log_sum += np.log(diag)
        total_time += abs(dt)

    if total_time < 1e-12:
        return [0.0] * N
    # Sign follows flow direction (t_end - t_start)
    direction = 1.0 if (t_arr[-1] >= t_arr[0]) else -1.0
    spec = sorted((direction * log_sum / total_time).tolist(), reverse=True)
    return [float(v) for v in spec]

def estimate_koopman_eigenvalues_edmd(
    t_arr: np.ndarray,
    x_arr: np.ndarray,
    *,
    obs_degree: int = 2,
    ridge_alpha: float = 1e-8,
    max_modes: int = 8,
) -> list[tuple[float, float]]:
    """
    Extended Dynamic Mode Decomposition (EDMD) in FP64 on lifted polynomial
    observables to extract continuous-time Koopman eigenvalues (re, im).
    """
    T, N = x_arr.shape
    if T < 5:
        return []
    dts = np.diff(t_arr)
    dt_mean = float(np.mean(dts))
    if abs(dt_mean) < 1e-15:
        return []

    # Resample onto a uniform time grid when trajectory spacing is non-uniform
    if float(np.std(dts)) > 1e-3 * abs(dt_mean):
        t_uni = np.linspace(float(t_arr[0]), float(t_arr[-1]), T, dtype=np.float64)
        if t_arr[-1] >= t_arr[0]:
            x_eval = np.column_stack([np.interp(t_uni, t_arr, x_arr[:, j]) for j in range(N)])
        else:
            t_rev = t_arr[::-1]
            x_eval = np.column_stack([np.interp(t_uni, t_rev, x_arr[::-1, j]) for j in range(N)])
        dt_mean = float(t_uni[1] - t_uni[0])
    else:
        x_eval = x_arr

    # Standardize state before polynomial lifting for numerical conditioning
    mu = np.mean(x_eval, axis=0)
    sd = np.std(x_eval, axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (x_eval - mu) / sd

    terms = build_basis_terms(N, obs_degree, include_constant=True, include_inverse=False)
    Psi, _ = eval_basis_and_jacobian(Z, terms)
    Psi_0, Psi_1 = Psi[:-1], Psi[1:]

    # Koopman operator K solving Psi_1 ~= Psi_0 @ K via direct SVD lstsq (no normal equations)
    n_obs = Psi_0.shape[1]
    if ridge_alpha > 0.0:
        A_aug = np.vstack([Psi_0, math.sqrt(ridge_alpha) * np.eye(n_obs, dtype=np.float64)])
        B_aug = np.vstack([Psi_1, np.zeros((n_obs, n_obs), dtype=np.float64)])
        K = np.linalg.lstsq(A_aug, B_aug, rcond=None)[0]
    else:
        K = np.linalg.lstsq(Psi_0, Psi_1, rcond=None)[0]

    eigs_disc = np.linalg.eigvals(K)
    cont: list[tuple[float, float]] = []
    for mu_k in eigs_disc:
        if abs(mu_k) < 1e-12:
            continue
        # Signed dt_mean preserves continuous-time eigenvalue sign on backward-time RG flows;
        # complex(mu_k) prevents NaN on negative real eigenvalues.
        lam = np.log(complex(mu_k)) / dt_mean
        re_val = 0.0 if abs(lam.real) < 1e-10 else float(lam.real)
        im_val = 0.0 if abs(lam.imag) < 1e-10 else float(lam.imag)
        cont.append((re_val, im_val))

    # Sort canonically by |re| ascending (slowest/conserved modes first), then |im|
    cont.sort(key=lambda z: (round(abs(z[0]), 6), round(abs(z[1]), 6), -z[1]))
    return cont[:max_modes]

def estimate_betti_numbers(
    X_manifold: np.ndarray, *, max_points: int = 160
) -> list[int]:
    """
    Compute Betti numbers [beta_0, beta_1(, beta_2)] on standardized manifold points.
    Uses `ripser` if installed; otherwise computes exact Vietoris-Rips beta_0 & beta_1
    on the adaptive k-NN radius complex in pure NumPy.
    """
    M = X_manifold.shape[0]
    idx = np.linspace(0, M - 1, min(max_points, M), dtype=int)
    pts = X_manifold[idx]
    std = np.std(pts, axis=0)
    active = std > 1e-10
    if not np.any(active):
        return [1, 0]
    Z = (pts[:, active] - np.mean(pts[:, active], axis=0)) / std[active]

    if _ripser_fn is not None:
        res = _ripser_fn(Z, maxdim=2)
        dgms = res["dgms"]
        bettis: list[int] = []
        for dim_k, dgm in enumerate(dgms):
            if dgm.size == 0:
                bettis.append(0)
                continue
            finite = dgm[np.isfinite(dgm[:, 1])]
            inf_count = int(np.sum(~np.isfinite(dgm[:, 1])))
            if dim_k == 0:
                # Count connected components surviving past median nearest-neighbor scale
                lifetimes = finite[:, 1] - finite[:, 0] if finite.size else np.array([])
                thresh = float(np.percentile(lifetimes, 95)) if lifetimes.size else 0.0
                bettis.append(inf_count + int(np.sum(lifetimes > 2.5 * max(thresh, 1e-6))))
            else:
                lifetimes = finite[:, 1] - finite[:, 0] if finite.size else np.array([])
                if lifetimes.size == 0:
                    bettis.append(0)
                else:
                    scale_ref = float(np.max(lifetimes))
                    bettis.append(int(np.sum(lifetimes > 0.35 * scale_ref)) if scale_ref > 0.2 else 0)
        return bettis

    # Pure-NumPy Vietoris-Rips fallback for beta_0 (connected components)
    dists = np.linalg.norm(Z[:, None, :] - Z[None, :, :], axis=-1)
    np.fill_diagonal(dists, np.inf)
    nn_radius = float(np.percentile(np.min(dists, axis=1), 90)) * 2.2
    adj = dists <= nn_radius

    visited = np.zeros(Z.shape[0], dtype=bool)
    beta_0 = 0
    for i in range(Z.shape[0]):
        if not visited[i]:
            beta_0 += 1
            stack = [i]
            visited[i] = True
            while stack:
                u = stack.pop()
                for v in np.flatnonzero(adj[u]):
                    if not visited[v]:
                        visited[v] = True
                        stack.append(int(v))

    # Exact F_2 boundary-rank computation for beta_1 = dim(ker d_1) - rank_{F_2}(d_2)
    # where dim(ker d_1) = E - V + beta_0 for any finite undirected graph.
    V = Z.shape[0]
    edge_idx: dict[tuple[int, int], int] = {}
    for u in range(V):
        for v_arr in np.flatnonzero(adj[u, u + 1 :]) + (u + 1):
            edge_idx[(u, int(v_arr))] = len(edge_idx)
    E = len(edge_idx)

    # Incremental XOR Gaussian elimination over F_2 on 2-simplex boundaries (triangles)
    d2_basis: dict[int, int] = {}
    for u in range(V):
        nbrs_u = np.flatnonzero(adj[u, u + 1 :]) + (u + 1)
        n_nbrs = len(nbrs_u)
        for iv in range(n_nbrs):
            v_i = int(nbrs_u[iv])
            e_uv = edge_idx[(u, v_i)]
            for iw in range(iv + 1, n_nbrs):
                w_i = int(nbrs_u[iw])
                if not adj[v_i, w_i]:
                    continue
                row_mask = (1 << e_uv) | (1 << edge_idx[(u, w_i)]) | (1 << edge_idx[(v_i, w_i)])
                while row_mask:
                    piv = row_mask.bit_length() - 1
                    existing = d2_basis.get(piv)
                    if existing is not None:
                        row_mask ^= existing
                    else:
                        d2_basis[piv] = row_mask
                        break

    rank_d2 = len(d2_basis)
    dim_ker_d1 = E - V + beta_0
    beta_1_exact = max(0, dim_ker_d1 - rank_d2)
    return [beta_0, beta_1_exact]

# =============================================================================
# 8. Unified Orchestrator: JetSpaceSample -> DynamicalInvariantSpec
# =============================================================================

@dataclass(frozen=True)
class JetDiscoveryArtifacts:
    spec: DynamicalInvariantSpec
    canonical_hash: str
    ai_poincare: AIPoincareResult
    sindy_field: SINDyVectorField

def analyze_jet_trajectories(
    trajectories: Sequence[Sequence[JetSpaceSample]],
    *,
    source_complex_hash: str | None = None,
    symbol_order: Sequence[str] | None = None,
    manifold_traj_index: int | None = 0,
    sindy_poly_degree: int = 3,
    sindy_threshold: float = 1e-3,
    sindy_backend: Literal["numpy_stlsq", "pysindy"] = "numpy_stlsq",
    invariant_poly_degree: int = 2,
    include_inverse_invariants: bool = True,
    sym_poly_degree: int = 1,
    ai_poincare_steps: int = 1500,
    seed: int = 42,
    device: torch.device | None = None,
) -> JetDiscoveryArtifacts:
    """
    Full single-GPU Jet-Space discovery pipeline:
      1. Packs JetSpaceSample trajectories in FP64.
      2. Runs AI Poincare on a single trajectory (manifold_traj_index=0) or all
         trajectories (manifold_traj_index=None) to measure intrinsic dim & gap.
      3. Fits sparse polynomial vector field via Jet-Space SINDy.
      4. Discovers functionally independent unnamed invariants (dh/dt = 0).
      5. Discovers continuous symmetry generators ([L, F] = 0) & structure constants.
      6. Computes Lyapunov spectrum, Koopman EDMD eigenvalues, and Betti numbers.
      7. Emits a validated, content-hashed DynamicalInvariantSpec record.
    """
    dataset = pack_jet_trajectories(trajectories, symbol_order=symbol_order)

    X_manifold = (
        dataset.x_list[manifold_traj_index]
        if manifold_traj_index is not None
        else dataset.x_all
    )

    poincare = estimate_intrinsic_dimension_ai_poincare(
        X_manifold,
        train_steps=ai_poincare_steps,
        seed=seed,
        device=device,
    )

    sindy_field = fit_jet_sindy(
        dataset,
        poly_degree=sindy_poly_degree,
        threshold=sindy_threshold,
        backend=sindy_backend,
    )

    invariants = discover_unnamed_invariants(
        dataset,
        max_poly_degree=invariant_poly_degree,
        include_inverse_couplings=include_inverse_invariants,
        max_invariants=max(1, poincare.invariant_count_gap),
    )

    sym_gens, struct_consts = discover_symmetries_and_structure_constants(
        dataset,
        sindy_field,
        max_sym_degree=sym_poly_degree,
    )

    traj_idx = manifold_traj_index if manifold_traj_index is not None else 0
    lyap = estimate_lyapunov_spectrum(dataset.t_list[traj_idx], dataset.x_list[traj_idx], sindy_field)
    koop = estimate_koopman_eigenvalues_edmd(dataset.t_list[traj_idx], dataset.x_list[traj_idx])
    betti = estimate_betti_numbers(X_manifold)

    spec = DynamicalInvariantSpec(
        source_complex_hash=source_complex_hash,
        phase_symbols=[SymbolDecl(name=n, domain="real") for n in dataset.symbol_names],
        jet_order=dataset.jet_order,
        ambient_dim=dataset.ambient_dim,
        intrinsic_dim_est=poincare.intrinsic_dim_est,
        invariant_count_gap=poincare.invariant_count_gap,
        noise_scale_plateau=poincare.noise_scale_plateau,
        vector_field_ast=dict(sindy_field.vector_field_asts),
        symmetry_generators=sym_gens,
        structure_constants=struct_consts,
        conserved_invariants=invariants,
        lyapunov_spectrum=lyap,
        koopman_eigenvalues=koop,
        betti_numbers=betti,
    )
    return JetDiscoveryArtifacts(
        spec=spec,
        canonical_hash=hash_dynamical_spec(spec),
        ai_poincare=poincare,
        sindy_field=sindy_field,
    )
