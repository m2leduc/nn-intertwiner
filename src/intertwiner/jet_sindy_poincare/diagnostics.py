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
from .poincare import (
    AIPoincareResult,
    estimate_intrinsic_dimension_ai_poincare,
    estimate_intrinsic_dimension_with_warm_start,
)
from .sindy import (
    InvariantScorerFn,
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

_scipy_expm: Any = None
_scipy_cubic_spline: Any = None
try:
    from scipy.interpolate import CubicSpline as _cubic_spline_imported
    from scipy.linalg import expm as _expm_imported

    _scipy_expm = _expm_imported
    _scipy_cubic_spline = _cubic_spline_imported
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
    """Benettin QR tangent-space Lyapunov spectrum in FP64 along one monotonic trajectory."""
    T, N = x_arr.shape
    if T < 3:
        return [0.0] * N

    dts = np.diff(t_arr)
    if not (np.all(dts >= 0.0) or np.all(dts <= 0.0)):
        raise ValueError(
            "estimate_lyapunov_spectrum requires a monotonic time array t_arr "
            "(all dt >= 0 or all dt <= 0)."
        )

    _, J_seq = sindy_field.eval_F_and_J(x_arr)
    Q = np.eye(N, dtype=np.float64)
    log_sum = np.zeros(N, dtype=np.float64)
    total_time = 0.0

    for k in range(T - 1):
        dt = float(t_arr[k + 1] - t_arr[k])
        if abs(dt) < 1e-15:
            continue
        J0, J1 = J_seq[k], J_seq[k + 1]
        if not (np.all(np.isfinite(J0)) and np.all(np.isfinite(J1))):
            continue
        j_norm = max(float(np.linalg.norm(J0, ord=2)), float(np.linalg.norm(J1, ord=2)))
        stiffness = abs(dt) * j_norm
        if not math.isfinite(stiffness):
            continue
        if stiffness <= 0.5:
            # Fast midpoint RK2 tangent propagator for dQ/dt = J(t) Q
            Q_mid = Q + 0.5 * dt * (J0 @ Q)
            Q_next = Q + dt * (0.5 * (J0 + J1) @ Q_mid)
            if not np.all(np.isfinite(Q_next)):
                continue
            Q, R = np.linalg.qr(Q_next)
            diag = np.maximum(np.abs(np.diag(R)), 1e-300)
            log_sum += np.log(diag)
            total_time += abs(dt)
        elif _scipy_expm is not None and stiffness <= 512.0:
            # A-stable sub-stepped matrix exponential with per-substep QR re-orthonormalization
            n_sub = min(64, max(2, int(math.ceil(stiffness / 8.0))))
            h_sub = dt / float(n_sub)
            step_ok = True
            Q_cur = Q
            sub_log = np.zeros(N, dtype=np.float64)
            for s in range(n_sub):
                alpha = (s + 0.5) / float(n_sub)
                J_sub = (1.0 - alpha) * J0 + alpha * J1
                M_sub = np.asarray(_scipy_expm(h_sub * J_sub), dtype=np.float64)
                if not np.all(np.isfinite(M_sub)):
                    step_ok = False
                    break
                Q_next = M_sub @ Q_cur
                if not np.all(np.isfinite(Q_next)):
                    step_ok = False
                    break
                Q_cur, R = np.linalg.qr(Q_next)
                sub_log += np.log(np.maximum(np.abs(np.diag(R)), 1e-300))
            if step_ok and np.all(np.isfinite(sub_log)):
                Q = Q_cur
                log_sum += sub_log
                total_time += abs(dt)
        elif stiffness > 512.0:
            # Extreme stiffness fallback (avoids float64 overflow in expm(h * J))
            J_mid = 0.5 * (J0 + J1)
            eigs_re = np.sort(np.linalg.eigvals(dt * J_mid).real)[::-1]
            if np.all(np.isfinite(eigs_re)):
                log_sum += np.clip(eigs_re, -1e6, 1e6)
                total_time += abs(dt)
        else:
            n_sub = min(256, max(2, int(math.ceil(stiffness / 0.25))))
            h_sub = dt / float(n_sub)
            step_ok = True
            Q_cur = Q
            sub_log = np.zeros(N, dtype=np.float64)
            for s in range(n_sub):
                a0 = s / float(n_sub)
                a1 = (s + 1) / float(n_sub)
                Ja = (1.0 - a0) * J0 + a0 * J1
                Jb = (1.0 - a1) * J0 + a1 * J1
                Q_mid = Q_cur + 0.5 * h_sub * (Ja @ Q_cur)
                Q_next = Q_cur + h_sub * (0.5 * (Ja + Jb) @ Q_mid)
                if not np.all(np.isfinite(Q_next)):
                    step_ok = False
                    break
                Q_cur, R = np.linalg.qr(Q_next)
                sub_log += np.log(np.maximum(np.abs(np.diag(R)), 1e-300))
            if step_ok and np.all(np.isfinite(sub_log)):
                Q = Q_cur
                log_sum += sub_log
                total_time += abs(dt)

    if total_time < 1e-12 or not np.all(np.isfinite(log_sum)):
        return [0.0] * N
    # Sign follows flow direction (t_end - t_start)
    direction = 1.0 if (t_arr[-1] >= t_arr[0]) else -1.0
    spec = sorted((direction * log_sum / total_time).tolist(), reverse=True)
    return [float(v) if math.isfinite(v) else 0.0 for v in spec]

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
    dts = np.diff(t_arr)
    if dts.size > 0 and not (np.all(dts >= 0.0) or np.all(dts <= 0.0)):
        raise ValueError(
            "estimate_koopman_eigenvalues_edmd requires a monotonic time array t_arr."
        )
    if T < 5:
        return []
    dt_mean = float(np.mean(dts))
    if abs(dt_mean) < 1e-15:
        return []

    # Resample onto a uniform time grid when trajectory spacing is non-uniform
    if float(np.std(dts)) > 1e-3 * abs(dt_mean):
        t_uni = np.linspace(float(t_arr[0]), float(t_arr[-1]), T, dtype=np.float64)
        t_inc = t_arr if t_arr[-1] >= t_arr[0] else t_arr[::-1]
        x_inc = x_arr if t_arr[-1] >= t_arr[0] else x_arr[::-1]
        if _scipy_cubic_spline is not None and bool(np.all(np.diff(t_inc) > 0.0)):
            cs = _scipy_cubic_spline(t_inc, x_inc, axis=0)
            x_eval = np.asarray(cs(t_uni), dtype=np.float64)
        else:
            x_eval = np.column_stack([np.interp(t_uni, t_inc, x_inc[:, j]) for j in range(N)])
        dt_mean = float(t_uni[1] - t_uni[0])
    else:
        x_eval = x_arr

    # Standardize state before polynomial lifting for numerical conditioning
    mu = np.mean(x_eval, axis=0)
    sd = np.std(x_eval, axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (x_eval - mu) / sd

    # Adapt observable degree & regularization when segment length T - 1 <= P
    eff_degree = max(1, int(obs_degree))
    while eff_degree > 1 and (T - 1) <= math.comb(N + eff_degree, eff_degree):
        eff_degree -= 1

    terms = build_basis_terms(N, eff_degree, include_constant=True, include_inverse=False)
    Psi, _ = eval_basis_and_jacobian(Z, terms)
    Psi_0, Psi_1 = Psi[:-1], Psi[1:]

    # Koopman operator K solving Psi_1 ~= Psi_0 @ K via direct SVD lstsq (no normal equations)
    n_obs = Psi_0.shape[1]
    eff_ridge = max(ridge_alpha, 1e-3) if (T - 1) <= n_obs else ridge_alpha
    if eff_ridge > 0.0:
        A_aug = np.vstack([Psi_0, math.sqrt(eff_ridge) * np.eye(n_obs, dtype=np.float64)])
        B_aug = np.vstack([Psi_1, np.zeros((n_obs, n_obs), dtype=np.float64)])
        K = np.linalg.lstsq(A_aug, B_aug, rcond=None)[0]
    else:
        K = np.linalg.lstsq(Psi_0, Psi_1, rcond=None)[0]

    eigs_disc = np.linalg.eigvals(K)
    cont: list[tuple[float, float]] = []
    for mu_k in eigs_disc:
        if abs(mu_k) < 1e-12:
            continue
        # Filter Nyquist-aliased negative-real discrete eigenvalues (Im(lambda) = +-pi/dt)
        if mu_k.real < 0.0 and abs(mu_k.imag) < 1e-10 * max(1.0, abs(mu_k.real)):
            continue
        # Signed dt_mean preserves continuous-time eigenvalue sign on backward-time RG flows
        lam = np.log(complex(mu_k)) / dt_mean
        if not (math.isfinite(lam.real) and math.isfinite(lam.imag)):
            continue
        re_val = 0.0 if abs(lam.real) < 1e-10 else float(lam.real)
        im_val = 0.0 if abs(lam.imag) < 1e-10 else float(lam.imag)
        cont.append((re_val, im_val))

    # Sort canonically by |re| ascending (slowest/conserved modes first), then |im|
    cont.sort(key=lambda z: (round(abs(z[0]), 6), round(abs(z[1]), 6), -z[1]))
    return cont[:max_modes]

def estimate_betti_numbers(
    X_manifold: np.ndarray,
    *,
    max_points: int = 160,
    max_dim: int = 1,
    backend: Literal["auto", "numpy", "ripser"] = "auto",
) -> list[int]:
    """
    Compute Betti numbers ``[beta_0, ..., beta_{max_dim}]`` (default ``[beta_0, beta_1]``,
    length 2 across all backends for deterministic content hashing) on standardized
    manifold points. ``backend="numpy"`` is canonical for content-hashed artifacts.
    """
    if max_dim < 0:
        raise ValueError(f"max_dim must be >= 0, got {max_dim}.")
    out_len = max_dim + 1
    M = X_manifold.shape[0]
    if M <= 1:
        return [1] + [0] * max_dim
    idx = np.linspace(0, M - 1, min(max_points, M), dtype=int)
    pts = X_manifold[idx]
    std = np.std(pts, axis=0)
    active = std > 1e-10
    if not np.any(active):
        return [1] + [0] * max_dim
    Z = (pts[:, active] - np.mean(pts[:, active], axis=0)) / std[active]

    use_ripser = (backend == "ripser") or (backend == "auto" and _ripser_fn is not None)
    if use_ripser:
        if _ripser_fn is None:
            raise ImportError("ripser is not installed; use backend='numpy' or 'auto'.")
        res = _ripser_fn(Z, maxdim=max_dim)
        dgms = res["dgms"]
        bettis: list[int] = []
        for dim_k in range(out_len):
            dgm = dgms[dim_k] if dim_k < len(dgms) else np.empty((0, 2), dtype=np.float64)
            if dgm.size == 0:
                bettis.append(0)
                continue
            finite = dgm[np.isfinite(dgm[:, 1])]
            inf_count = int(np.sum(~np.isfinite(dgm[:, 1])))
            lifetimes = finite[:, 1] - finite[:, 0] if finite.size else np.array([], dtype=np.float64)
            if dim_k == 0:
                # Median/IQR persistence threshold (robust even when >5% of H_0 bars are inter-cluster)
                if lifetimes.size == 0:
                    bettis.append(inf_count)
                else:
                    q25, q50, q75 = (float(v) for v in np.percentile(lifetimes, [25, 50, 75]))
                    iqr = q75 - q25
                    thresh = max(2.5 * q50, q75 + 3.0 * iqr, 1e-6)
                    bettis.append(inf_count + int(np.sum(lifetimes > thresh)))
            else:
                if lifetimes.size == 0:
                    bettis.append(0)
                else:
                    scale_ref = float(np.max(lifetimes))
                    bettis.append(int(np.sum(lifetimes > 0.35 * scale_ref)) if scale_ref > 0.2 else 0)
        return bettis

    # Pure-NumPy Vietoris-Rips fallback for beta_0 (connected components) & exact F_2 beta_1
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

    if max_dim == 0:
        return [beta_0]

    # Exact F_2 boundary-rank computation for beta_1 = dim(ker d_1) - rank_{F_2}(d_2)
    V = Z.shape[0]
    edge_idx: dict[tuple[int, int], int] = {}
    for u in range(V):
        for v_arr in np.flatnonzero(adj[u, u + 1 :]) + (u + 1):
            edge_idx[(u, int(v_arr))] = len(edge_idx)
    E = len(edge_idx)

    if max_dim > 2:
        raise NotImplementedError(
            f"NumPy Vietoris-Rips Betti backend supports max_dim <= 2 (got {max_dim}); "
            "install `ripser` for higher homology dimensions."
        )

    def _xor_insert_f2(basis: dict[int, int], row_mask: int) -> None:
        while row_mask:
            piv = row_mask.bit_length() - 1
            existing = basis.get(piv)
            if existing is not None:
                row_mask ^= existing
            else:
                basis[piv] = row_mask
                return

    # Vectorized common-neighbor triangle discovery + incremental XOR F_2 Gaussian elimination
    d2_basis: dict[int, int] = {}
    tri_idx: dict[tuple[int, int, int], int] = {}
    for u in range(V):
        nbrs_u = np.flatnonzero(adj[u, u + 1 :]) + (u + 1)
        for v_np in nbrs_u:
            v_i = int(v_np)
            e_uv = edge_idx[(u, v_i)]
            common = np.flatnonzero(adj[u, v_i + 1 :] & adj[v_i, v_i + 1 :]) + (v_i + 1)
            for w_np in common:
                w_i = int(w_np)
                if max_dim == 2:
                    tri_idx[(u, v_i, w_i)] = len(tri_idx)
                _xor_insert_f2(d2_basis, (1 << e_uv) | (1 << edge_idx[(u, w_i)]) | (1 << edge_idx[(v_i, w_i)]))

    rank_d2 = len(d2_basis)
    beta_1_exact = max(0, (E - V + beta_0) - rank_d2)
    if max_dim == 1:
        return [beta_0, beta_1_exact]

    # Exact F_2 boundary-rank computation for beta_2 = dim(ker d_2) - rank_{F_2}(d_3)
    d3_basis: dict[int, int] = {}
    for (u, v_i, w_i), t_uvw in tri_idx.items():
        common3 = np.flatnonzero(adj[u, w_i + 1 :] & adj[v_i, w_i + 1 :] & adj[w_i, w_i + 1 :]) + (w_i + 1)
        for z_np in common3:
            z_i = int(z_np)
            _xor_insert_f2(
                d3_basis,
                (1 << t_uvw)
                | (1 << tri_idx[(u, v_i, z_i)])
                | (1 << tri_idx[(u, w_i, z_i)])
                | (1 << tri_idx[(v_i, w_i, z_i)]),
            )
    return [beta_0, beta_1_exact, max(0, (len(tri_idx) - rank_d2) - len(d3_basis))]

# =============================================================================
# 8. Unified Orchestrator: JetSpaceSample -> DynamicalInvariantSpec
# =============================================================================

@dataclass(frozen=True)
class JetDiscoveryArtifacts:
    spec: DynamicalInvariantSpec
    canonical_hash: str
    ai_poincare: AIPoincareResult
    sindy_field: SINDyVectorField
    amortized_dim_est: float | None = None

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
    min_invariants: int = 0,
    sym_poly_degree: int = 1,
    ai_poincare_steps: int = 1500,
    amortized_dim_hint: float | None = None,
    invariant_scorer: InvariantScorerFn | None = None,
    pruner_min_prob: float | None = None,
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
    if manifold_traj_index is not None and not (0 <= manifold_traj_index < len(dataset.x_list)):
        raise ValueError(
            f"manifold_traj_index={manifold_traj_index} out of range for "
            f"{len(dataset.x_list)} packed trajectory(ies)."
        )

    X_manifold = (
        dataset.x_list[manifold_traj_index]
        if manifold_traj_index is not None
        else dataset.x_all
    )

    poincare, clamped_hint = estimate_intrinsic_dimension_with_warm_start(
        X_manifold,
        train_steps=ai_poincare_steps,
        amortized_dim_hint=amortized_dim_hint,
        seed=seed,
        device=device,
        estimator_fn=estimate_intrinsic_dimension_ai_poincare,
    )

    sindy_field = fit_jet_sindy(
        dataset,
        poly_degree=sindy_poly_degree,
        threshold=sindy_threshold,
        backend=sindy_backend,
    )

    traj_idx = manifold_traj_index if manifold_traj_index is not None else 0
    amortized_gap = (
        max(0, dataset.ambient_dim - int(round(clamped_hint))) if clamped_hint is not None else 0
    )
    inv_budget = max(min_invariants, poincare.invariant_count_gap, amortized_gap)
    invariants = discover_unnamed_invariants(
        dataset,
        max_poly_degree=invariant_poly_degree,
        include_inverse_couplings=include_inverse_invariants,
        max_invariants=inv_budget,
        invariant_scorer=invariant_scorer,
        pruner_min_prob=pruner_min_prob,
        score_traj_idx=traj_idx,
    )

    sym_gens, struct_consts = discover_symmetries_and_structure_constants(
        dataset,
        sindy_field,
        max_sym_degree=sym_poly_degree,
    )

    lyap = estimate_lyapunov_spectrum(dataset.t_list[traj_idx], dataset.x_list[traj_idx], sindy_field)
    koop = estimate_koopman_eigenvalues_edmd(dataset.t_list[traj_idx], dataset.x_list[traj_idx])
    betti = estimate_betti_numbers(X_manifold, backend="numpy")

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
        amortized_dim_est=clamped_hint,
    )
