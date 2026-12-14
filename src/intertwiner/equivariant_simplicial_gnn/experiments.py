from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch

from intertwiner.gap_lie_verifier import AlgebraicSpecRef, canonicalize_cartan_spec
from intertwiner.rg_beta_generator import JetSpaceSample, RGFlowSample

from .complex import DiscreteComplexSpec, GaugeObservable, TorusCellComplex2D, hash_discrete_complex_spec
from .su2_lattice import (
    GaugeEquivariantSimplicialLayer,
    coarse_grain_su2_2x2,
    compute_plaquette_holonomies,
    compute_rect_wilson_loops,
    sample_su2_wilson_ensemble,
)
from .tanner_bp import EquivariantTannerNeuralBP

# =============================================================================
# 6. End-to-End Runners: AlgebraicSpecRef -> DiscreteComplexSpec + Jet Handoff
# =============================================================================

def discrete_complex_to_jet_samples(
    spec: DiscreteComplexSpec,
) -> list[JetSpaceSample]:
    """
    Convert DiscreteComplexSpec.rg_trajectory into JetSpaceSample records
    consumable directly by jet_sindy_poincare.analyze_jet_trajectories.
    """
    if not spec.rg_trajectory:
        raise ValueError("DiscreteComplexSpec.rg_trajectory is empty.")
    names = sorted(spec.rg_trajectory[0].couplings.keys())
    out: list[JetSpaceSample] = []
    for sample in spec.rg_trajectory:
        if sample.beta_estimates is None:
            raise ValueError("RGFlowSample requires beta_estimates to lift into jet_order=1.")
        out.append(
            JetSpaceSample(
                scale_log_mu=sample.scale_log_mu,
                jet_order=1,
                jets={
                    n: [float(sample.couplings[n]), float(sample.beta_estimates[n])]
                    for n in names
                },
            )
        )
    return out

def _safe_stderr(vals: torch.Tensor) -> float:
    n = int(vals.numel())
    if n <= 1:
        return 0.0
    return float(vals.std(unbiased=True).item() / math.sqrt(n))


def _estimate_derivatives_central(
    t_vals: Sequence[float],
    series: dict[str, list[float]],
    *,
    edge_order: Literal[1, 2] = 2,
) -> list[dict[str, float]]:
    """FP64 finite-difference beta estimates along a (possibly non-uniform) RG curve."""
    T = len(t_vals)
    names = list(series.keys())
    if T == 0:
        return []
    t_arr = np.asarray(t_vals, dtype=np.float64)
    dt_diffs = np.abs(np.diff(t_arr)) if T > 1 else np.zeros(0, dtype=np.float64)
    degenerate_t = T == 1 or bool(np.any(dt_diffs <= 1e-12))
    grads: dict[str, np.ndarray] = {}
    for n in names:
        y_arr = np.asarray(series[n], dtype=np.float64)
        if degenerate_t:
            grads[n] = np.zeros(T, dtype=np.float64)
        elif T == 2:
            dt = float(t_arr[1] - t_arr[0])
            slope = (float(y_arr[1] - y_arr[0]) / dt) if abs(dt) > 1e-15 else 0.0
            grads[n] = np.array([slope, slope], dtype=np.float64)
        else:
            grads[n] = np.gradient(y_arr, t_arr, edge_order=edge_order)
    return [{n: float(grads[n][k]) for n in names} for k in range(T)]

@dataclass(frozen=True)
class DiscreteComplexRunArtifacts:
    spec: DiscreteComplexSpec
    canonical_hash: str
    jet_samples: list[JetSpaceSample]

def run_su2_simplicial_rg_experiment(
    algebraic_spec: AlgebraicSpecRef,
    *,
    L: int = 8,
    beta_bare: float = 2.4,
    batch_size: int = 16,
    flow_steps: int = 48,
    flow_dt: float = 0.25,
    coarse_steps: int = 1,
    layer: GaugeEquivariantSimplicialLayer | None = None,
    seed: int = 42,
    device: torch.device | None = None,
) -> DiscreteComplexRunArtifacts:
    """
    Consume an SU(2) AlgebraicSpecRef (cartan_type='A1'), thermalize 2D SU(2)
    gauge configurations, run GaugeEquivariantSimplicialLayer gradient flow +
    2x2 block-spin coarse-graining, and publish a verified DiscreteComplexSpec.

    Tracks the 2D Lüscher gradient-flow running coupling along the ACTUAL
    integrated smearing time tau_eff = sum(flow_dt * mean(rho_theta)):
        a_GF(tau_eff) = tau_eff^2 * (1 - <P(tau_eff)>) / (6 pi^2),
        t_log_mu      = -0.5 * ln(8 * tau_eff)
    In 2D classical SU(2) (where [g_0^2] = M^2), a_GF(mu) ~ g_0^2 / mu^2 obeys
    classical dimensional scaling beta(a) = da/d(ln mu) ~= -2a in the scaling
    window a_lat << sqrt(8 * tau_eff) << L/2; zero smearing yields beta == 0.
    """
    simple_factors, _ = canonicalize_cartan_spec(algebraic_spec.cartan_type)
    if "A1" not in simple_factors:
        raise ValueError(
            f"SU(2) simplicial RG expects 'A1' in AlgebraicSpec.cartan_type, got {algebraic_spec.cartan_type!r}."
        )
    if flow_dt <= 0.0:
        raise ValueError(f"flow_dt must be positive, got {flow_dt}.")
    if flow_steps < 1:
        raise ValueError(f"flow_steps must be >= 1, got {flow_steps}.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cplx = TorusCellComplex2D(L, device=dev)
    rg_layer = (layer or GaugeEquivariantSimplicialLayer()).to(dev)
    was_training = rg_layer.training
    rg_layer.eval()

    U = sample_su2_wilson_ensemble(cplx, beta=beta_bare, batch_size=batch_size, seed=seed)

    # 1. Measure continuous gauge-equivariant Lüscher gradient-flow RG trajectory (UV -> IR)
    raw_points: list[tuple[float, float, float, float]] = []  # (tau_eff, t_log_mu, a_plaq, a_rect)
    observables: list[GaugeObservable] = []

    U_flow = U.clone()
    tau_eff = 0.0
    try:
        with torch.no_grad():
            # Bare (scale_level=0) observables measured strictly before any smearing
            _, w11_0 = compute_plaquette_holonomies(cplx, U_flow)
            w21_0 = compute_rect_wilson_loops(cplx, U_flow)
            p11_0 = w11_0.mean(dim=-1)
            p21_0 = w21_0.mean(dim=-1)
            observables.append(
                GaugeObservable(
                    kind="PLAQUETTE_AVG",
                    support_simplex_ids=list(range(min(8, cplx.n2))),
                    scale_level=0,
                    value=float(p11_0.mean().item()),
                    stderr=_safe_stderr(p11_0),
                )
            )
            observables.append(
                GaugeObservable(
                    kind="WILSON_LOOP",
                    support_simplex_ids=list(range(min(8, cplx.n2))),
                    scale_level=0,
                    value=float(p21_0.mean().item()),
                    stderr=_safe_stderr(p21_0),
                )
            )

            for _step in range(flow_steps):
                U_flow, mean_rho = rg_layer.step_with_mean_weight(cplx, U_flow, dt=flow_dt)
                step_tau = flow_dt * mean_rho
                if step_tau >= 1e-9:
                    tau_eff += step_tau
                elif tau_eff > 1e-8:
                    # Mid-trajectory flow stalled; stop so t_log_mu remains strictly monotonic.
                    break

                _, w11 = compute_plaquette_holonomies(cplx, U_flow)   # (B, n2)
                w21 = compute_rect_wilson_loops(cplx, U_flow)         # (B, n2)
                p11_per_cfg = w11.mean(dim=-1)
                p21_per_cfg = w21.mean(dim=-1)
                mean_11 = float(p11_per_cfg.mean().item())
                mean_21 = float(p21_per_cfg.mean().item())

                if tau_eff > 1e-8:
                    t_log_mu = -0.5 * math.log(8.0 * tau_eff)
                    flow_scale = tau_eff * tau_eff
                    a_plaq = max(1e-8, flow_scale * max(1e-8, 1.0 - mean_11) / (6.0 * (math.pi**2)))
                    a_rect = max(1e-8, flow_scale * max(1e-8, 1.0 - mean_21) / (24.0 * (math.pi**2)))
                    raw_points.append((tau_eff, t_log_mu, a_plaq, a_rect))
                else:
                    # Zero smearing: do not fabricate a running flow time or negative beta
                    a_plaq = max(1e-8, max(1e-8, 1.0 - mean_11) / (6.0 * (math.pi**2)))
                    a_rect = max(1e-8, max(1e-8, 1.0 - mean_21) / (24.0 * (math.pi**2)))
                    raw_points.append((0.0, 0.0, a_plaq, a_rect))

            # 2. Hierarchical 2x2 block-spin coarse-graining observables
            cur_cplx, cur_U = cplx, U_flow
            for lvl in range(1, coarse_steps + 1):
                if cur_cplx.L % 2 != 0 or cur_cplx.L < 4:
                    break
                cur_cplx, cur_U = coarse_grain_su2_2x2(cur_cplx, cur_U)
                _, w_coarse = compute_plaquette_holonomies(cur_cplx, cur_U)
                p_c = w_coarse.mean(dim=-1)
                observables.append(
                    GaugeObservable(
                        kind="PLAQUETTE_AVG",
                        support_simplex_ids=list(range(min(8, cur_cplx.n2))),
                        scale_level=lvl,
                        value=float(p_c.mean().item()),
                        stderr=_safe_stderr(p_c),
                    )
                )
    finally:
        if was_training:
            rg_layer.train()

    # Restrict positive-flow trajectories to the physical scaling window sqrt(8*tau) <= L/2
    # when sufficient points fall inside it (avoiding finite-volume wraparound artifacts).
    tau_max_window = (float(L) * float(L)) / 32.0
    pos_points = [pt for pt in raw_points if pt[0] > 1e-8]
    if pos_points:
        in_window = [pt for pt in pos_points if pt[0] <= tau_max_window]
        selected = in_window if len(in_window) >= 3 else pos_points
    else:
        selected = raw_points

    t_vals = [pt[1] for pt in selected]
    series: dict[str, list[float]] = {
        "a_su2_plaq": [pt[2] for pt in selected],
        "a_su2_rect": [pt[3] for pt in selected],
    }

    betas = _estimate_derivatives_central(t_vals, series)
    rg_trajectory = [
        RGFlowSample(
            scale_log_mu=t_vals[k],
            couplings={n: series[n][k] for n in series},
            beta_estimates=betas[k],
        )
        for k in range(len(t_vals))
    ]

    spec = DiscreteComplexSpec(
        complex_type="CELL_GAUGE_COMPLEX",
        canonical_graph_hash=cplx.canonical_graph_hash,
        algebraic_parent_hash=algebraic_spec.canonical_hash,
        max_dim=2,
        boundary_ops={1: cplx.d1_z, 2: cplx.d2_z},
        code_params=None,
        observables=observables,
        rg_trajectory=rg_trajectory,
    )
    return DiscreteComplexRunArtifacts(
        spec=spec,
        canonical_hash=hash_discrete_complex_spec(spec),
        jet_samples=discrete_complex_to_jet_samples(spec),
    )

def run_qec_tanner_rg_experiment(
    algebraic_spec: AlgebraicSpecRef,
    *,
    L: int = 6,
    lattice_sizes: Sequence[int] | None = None,
    p_bare: float | None = None,
    p_grid: Sequence[float] | None = None,
    n_shots: int = 256,
    decoder: EquivariantTannerNeuralBP | None = None,
    seed: int = 42,
    device: torch.device | None = None,
) -> DiscreteComplexRunArtifacts:
    """
    Build 2D [[2L^2, 2, L]] Z2 toric code Tanner complexes and evaluate zero-shot
    EquivariantTannerNeuralBP decoding along a genuine real-space RG flow across
    increasing lattice sizes L_1 < L_2 < ... at fixed bare physical error rate p_bare,
    with UV-to-IR scale_log_mu = -ln(L_k).
    """
    if n_shots < 1:
        raise ValueError(f"n_shots must be >= 1, got {n_shots}.")
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cplx_primary = TorusCellComplex2D(L, device=dev)
    bp = (decoder or EquivariantTannerNeuralBP(n_iters=8)).to(dev)
    was_training = bp.training
    bp.eval()
    rng = np.random.default_rng(seed)

    # Determine candidate bare error rates p for real-space RG flow across scales L_1 < ... < L_m
    if p_bare is not None:
        p_candidates = [float(np.clip(p_bare, 1e-4, 0.49))]
    elif p_grid is not None and len(p_grid) > 0:
        p_candidates = [float(np.clip(p, 1e-4, 0.49)) for p in p_grid]
    else:
        p_candidates = [0.025]

    if lattice_sizes is None:
        scales = tuple(sorted({max(2, L - 2), L, L + 1, L + 2, L + 3, L + 4}))
    else:
        scales = tuple(sorted({int(ell) for ell in lattice_sizes if int(ell) >= 2}))
        if not scales:
            raise ValueError("lattice_sizes must contain at least one integer >= 2.")

    observables: list[GaugeObservable] = []
    cplx_by_scale = {ell: (cplx_primary if ell == L else TorusCellComplex2D(ell, device=dev)) for ell in scales}
    hz_by_scale = {ell: cplx_by_scale[ell].hz_gf2.to_dense_int() for ell in scales}

    best_t_vals: list[float] = []
    best_series: dict[str, list[float]] = {"K_z2_eff": [], "syn_clear_eff": []}
    best_score = (-1, -1.0)  # (n_unsaturated, K_eff dynamic range)
    best_clamped = False
    best_qec_witness: dict[str, Any] | None = None

    try:
        with torch.no_grad():
            for p_fixed in p_candidates:
                prior_llr = math.log((1.0 - p_fixed) / p_fixed)
                cand_t: list[float] = []
                cand_k: list[float] = []
                cand_syn: list[float] = []
                cand_obs: list[GaugeObservable] = []
                cand_witness: dict[str, Any] | None = None
                n_unsat = 0
                hit_clamp = False

                for ell in scales:
                    cplx_s = cplx_by_scale[ell]
                    hz_dense = hz_by_scale[ell]
                    errors = (rng.random((n_shots, cplx_s.n1)) < p_fixed).astype(np.int64)
                    syndromes = (errors @ hz_dense.T) % 2

                    syn_t = torch.tensor(syndromes, dtype=torch.float64, device=dev)
                    llr_t = torch.full((n_shots, cplx_s.n1), prior_llr, dtype=torch.float64, device=dev)

                    post_llr = bp(cplx_s.hz_gf2, syn_t, llr_t).cpu().numpy()
                    pred_err = (post_llr < 0.0).astype(np.int64)
                    residual = errors ^ pred_err

                    syn_res = (residual @ hz_dense.T) % 2
                    unsat_rate = float(np.mean(np.any(syn_res != 0, axis=1)))
                    log_fail = np.any(((residual @ cplx_s.logical_z_ops.T) % 2) != 0, axis=1) | np.any(
                        syn_res != 0, axis=1
                    )
                    if ell == L and cand_witness is None and bool(np.any(log_fail)):
                        syn_unsat = np.any(syn_res != 0, axis=1)
                        fail_idxs = np.flatnonzero(syn_unsat)
                        if fail_idxs.size > 0:
                            f_idx = int(fail_idxs[0])
                            f_kind = "QEC_BP_STALLED_SYNDROME"
                        else:
                            f_idx = int(np.flatnonzero(log_fail)[0])
                            f_kind = "QEC_LOGICAL_COSET_FLIP"
                        cand_witness = {
                            "code_name": f"toric_d{L}",
                            "p_phys": float(p_fixed),
                            "true_error": [int(b) for b in errors[f_idx].tolist()],
                            "failure_kind": f_kind,
                        }
                    p_log = float(np.mean(log_fail))
                    if p_log <= 1e-4 or p_log >= 0.49:
                        hit_clamp = True
                    else:
                        n_unsat += 1
                    p_log_safe = float(np.clip(p_log, 1e-4, 0.4999))

                    # Real-space RG coupling K_eff(L) at fixed p_fixed with UV-to-IR scale t = -ln(L)
                    K_eff = 0.5 * math.log((1.0 - p_log_safe) / p_log_safe)
                    cand_t.append(-math.log(float(ell)))
                    cand_k.append(K_eff)
                    cand_syn.append(1.0 - unsat_rate)

                    cand_obs.append(
                        GaugeObservable(
                            kind="LOGICAL_OP",
                            support_simplex_ids=[int(i) for i in np.flatnonzero(cplx_s.logical_z_ops[0])],
                            scale_level=ell,
                            value=p_log,
                            stderr=math.sqrt(max(p_log * (1.0 - p_log), 0.0) / n_shots),
                        )
                    )
                    cand_obs.append(
                        GaugeObservable(
                            kind="STABILIZER_COSET",
                            support_simplex_ids=list(range(min(8, cplx_s.n2))),
                            scale_level=ell,
                            value=1.0 - unsat_rate,
                            stderr=math.sqrt(max(unsat_rate * (1.0 - unsat_rate), 0.0) / n_shots),
                        )
                    )

                span = (max(cand_k) - min(cand_k)) if cand_k else 0.0
                cand_score = (n_unsat, span)
                if cand_score > best_score:
                    best_score = cand_score
                    best_t_vals = cand_t
                    best_series = {"K_z2_eff": cand_k, "syn_clear_eff": cand_syn}
                    best_clamped = hit_clamp
                    observables = cand_obs
                    best_qec_witness = cand_witness
    finally:
        if was_training:
            bp.train()

    betas = _estimate_derivatives_central(
        best_t_vals, best_series, edge_order=(1 if best_clamped else 2)
    )
    rg_trajectory = [
        RGFlowSample(
            scale_log_mu=best_t_vals[k],
            couplings={n: best_series[n][k] for n in best_series},
            beta_estimates=betas[k],
        )
        for k in range(len(best_t_vals))
    ]

    spec = DiscreteComplexSpec(
        complex_type="TANNER_QEC",
        canonical_graph_hash=cplx_primary.canonical_graph_hash_gf2,
        algebraic_parent_hash=algebraic_spec.canonical_hash,
        max_dim=2,
        boundary_ops={1: cplx_primary.hx_gf2, 2: cplx_primary.d2_gf2},
        code_params={"n": cplx_primary.n1, "k": 2, "d_bound": L},
        observables=observables,
        rg_trajectory=rg_trajectory,
        qec_witness=best_qec_witness,
    )
    return DiscreteComplexRunArtifacts(
        spec=spec,
        canonical_hash=hash_discrete_complex_spec(spec),
        jet_samples=discrete_complex_to_jet_samples(spec),
    )
