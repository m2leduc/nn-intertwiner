"""Vietoris-Rips (pure-NumPy F_2) and optional Ripser Betti-number computation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


@dataclass(frozen=True)
class BettiDiagnostics:
    """Structured Betti-number output recording backend, radius, and optional multi-radius sweep."""

    betti_numbers: list[int]
    radius_used: float | None
    backend_used: Literal["numpy", "ripser"]
    max_dim: int
    n_points_used: int
    sweep: tuple[tuple[float, list[int]], ...] = ()


def _xor_insert_f2(basis: dict[int, int], row_mask: int) -> None:
    while row_mask:
        piv = row_mask.bit_length() - 1
        existing = basis.get(piv)
        if existing is not None:
            row_mask ^= existing
        else:
            basis[piv] = row_mask
            return


def _numpy_vr_betti_from_dists(dists: np.ndarray, *, max_dim: int, nn_radius: float) -> list[int]:
    """Compute exact F_2 Betti numbers [beta_0, ..., beta_{max_dim}] (max_dim <= 2) at one VR radius."""
    v_count = dists.shape[0]
    adj = dists <= nn_radius

    visited = np.zeros(v_count, dtype=bool)
    beta_0 = 0
    for i in range(v_count):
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

    if max_dim > 2:
        raise NotImplementedError(
            f"NumPy Vietoris-Rips Betti backend supports max_dim <= 2 (got {max_dim}); "
            "install `ripser` for higher homology dimensions."
        )

    edge_idx: dict[tuple[int, int], int] = {}
    for u in range(v_count):
        for v_arr in np.flatnonzero(adj[u, u + 1 :]) + (u + 1):
            edge_idx[(u, int(v_arr))] = len(edge_idx)
    e_count = len(edge_idx)

    # Vectorized common-neighbor triangle discovery + incremental XOR F_2 Gaussian elimination
    d2_basis: dict[int, int] = {}
    tri_idx: dict[tuple[int, int, int], int] = {}
    for u in range(v_count):
        nbrs_u = np.flatnonzero(adj[u, u + 1 :]) + (u + 1)
        for v_np in nbrs_u:
            v_i = int(v_np)
            e_uv = edge_idx[(u, v_i)]
            common = np.flatnonzero(adj[u, v_i + 1 :] & adj[v_i, v_i + 1 :]) + (v_i + 1)
            for w_np in common:
                w_i = int(w_np)
                if max_dim == 2:
                    tri_idx[(u, v_i, w_i)] = len(tri_idx)
                _xor_insert_f2(
                    d2_basis, (1 << e_uv) | (1 << edge_idx[(u, w_i)]) | (1 << edge_idx[(v_i, w_i)])
                )

    rank_d2 = len(d2_basis)
    beta_1_exact = max(0, (e_count - v_count + beta_0) - rank_d2)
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


def _ripser_betti(z_pts: np.ndarray, *, max_dim: int, ripser_fn: Any) -> list[int]:
    out_len = max_dim + 1
    res = ripser_fn(z_pts, maxdim=max_dim)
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


def compute_betti_diagnostics(
    X_manifold: np.ndarray,
    *,
    max_points: int = 160,
    max_dim: int = 1,
    backend: Literal["auto", "numpy", "ripser"] = "auto",
    radius: float | None = None,
    radii: Sequence[float] | None = None,
    ripser_fn: Any = None,
) -> BettiDiagnostics:
    """Compute Betti numbers and report the backend and Vietoris-Rips radius used.

    ``backend="auto"`` deterministically selects ``"numpy"`` (``"ripser"`` is opt-in only).
    Because Vietoris-Rips homology depends on the filtration radius, callers on
    higher-dimensional manifolds (e.g. a 2-torus ``T^2``) should supply an explicit
    ``radius`` or inspect ``radii`` for a multi-radius sweep.
    """
    if max_dim < 0:
        raise ValueError(f"max_dim must be >= 0, got {max_dim}.")
    if radius is not None and (not math.isfinite(radius) or radius <= 0.0):
        raise ValueError(f"Vietoris-Rips radius must be finite and > 0, got {radius!r}.")
    if radii is not None:
        for r_val in radii:
            if not math.isfinite(r_val) or r_val <= 0.0:
                raise ValueError(f"All Vietoris-Rips sweep radii must be finite and > 0, got {r_val!r}.")
    if backend == "ripser" and (radius is not None or radii is not None):
        raise ValueError(
            "Explicit radius/radii are only supported by the Vietoris-Rips 'numpy' backend."
        )
    if backend not in ("auto", "numpy", "ripser"):
        raise ValueError(f"Unknown Betti backend: {backend!r}.")

    use_ripser = backend == "ripser"
    backend_used: Literal["numpy", "ripser"] = "ripser" if use_ripser else "numpy"
    out_len = max_dim + 1
    m_pts = X_manifold.shape[0]
    if m_pts == 0:
        return BettiDiagnostics([0] * out_len, radius, backend_used, max_dim, 0)
    if m_pts == 1:
        return BettiDiagnostics([1] + [0] * max_dim, radius, backend_used, max_dim, 1)

    idx = np.linspace(0, m_pts - 1, min(max_points, m_pts), dtype=int)
    pts = X_manifold[idx]
    std = np.std(pts, axis=0)
    active = std > 1e-10
    if not np.any(active):
        return BettiDiagnostics([1] + [0] * max_dim, radius, backend_used, max_dim, int(pts.shape[0]))
    z_pts = (pts[:, active] - np.mean(pts[:, active], axis=0)) / std[active]

    if use_ripser:
        if ripser_fn is None:
            raise ImportError("ripser is not installed; use backend='numpy' or 'auto'.")
        bettis = _ripser_betti(z_pts, max_dim=max_dim, ripser_fn=ripser_fn)
        return BettiDiagnostics(bettis, None, "ripser", max_dim, int(z_pts.shape[0]))

    dists = np.linalg.norm(z_pts[:, None, :] - z_pts[None, :, :], axis=-1)
    np.fill_diagonal(dists, np.inf)
    nn_radius = float(radius) if radius is not None else float(np.percentile(np.min(dists, axis=1), 90)) * 2.2
    bettis = _numpy_vr_betti_from_dists(dists, max_dim=max_dim, nn_radius=nn_radius)

    sweep_results: list[tuple[float, list[int]]] = []
    if radii is not None:
        for r_val in radii:
            r_f = float(r_val)
            sweep_results.append((r_f, _numpy_vr_betti_from_dists(dists, max_dim=max_dim, nn_radius=r_f)))

    return BettiDiagnostics(
        betti_numbers=bettis,
        radius_used=nn_radius,
        backend_used="numpy",
        max_dim=max_dim,
        n_points_used=int(z_pts.shape[0]),
        sweep=tuple(sweep_results),
    )


__all__ = ["BettiDiagnostics", "compute_betti_diagnostics"]
