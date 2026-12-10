from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

import numpy as np
import torch

from intertwiner.blackboard_ast import ExactRational

from .algebra import CliffordBivectorAlgebra
from .embedding_opt import (
    _align_rotor_for_rational_sparsity,
    _run_bivector_adam_lbfgs,
    _snap_and_verify_bivector_solution,
)
from .models import CliffordEmbeddingResult, CommutingCheck


def find_clifford_bivector_embedding(
    alg: CliffordBivectorAlgebra,
    generator_names: Sequence[str],
    tensor_1based: dict[tuple[int, int, int], Fraction],
    *,
    num_restarts: int = 12,
    adam_steps: int = 450,
    lbfgs_steps: int = 80,
    rotor_align_steps: int = 350,
    hom_tol: float = 1e-8,
    rat_tol: float = 1e-5,
    seed: int = 42,
) -> CliffordEmbeddingResult:
    """
    Search for an injective Lie-algebra homomorphism Phi: g_IR -> Lambda^2 Cl(p, q):
      1. Batched multi-start FP64 Adam minimizing ||[Phi(La), Phi(Lb)] - sum f^c_{ab} Phi(Lc)||^2
         with singular-value non-degeneracy guard.
      2. L-BFGS polish of the best candidate to ~1e-15 precision.
      3. Spin(p, q) adjoint rotor alignment (W' = W @ exp(ad_theta)^T) with L1 sparsity
         and unregularized boost-scale balancing to snap onto canonical rational Clifford blades.
      4. Exact Fraction verification of every commutation relation + rank & centralizer check.
    """
    rng_gen = torch.Generator(device="cpu").manual_seed(seed)
    d = len(generator_names)
    m = alg.m
    dev = alg.device

    if d == 0:
        return CliffordEmbeddingResult(
            signature=(alg.p, alg.q, 0),
            generator_names=(),
            W_float=np.zeros((0, m), dtype=np.float64),
            W_rational=None,
            homomorphism_loss_float=0.0,
            exact_symbolic_verified=False,
            bracket_checks=[],
            centralizer_dim=m,
            coset_complement_dim=m,
        )

    if d > m:
        return CliffordEmbeddingResult(
            signature=(alg.p, alg.q, 0),
            generator_names=tuple(generator_names),
            W_float=np.zeros((d, m), dtype=np.float64),
            W_rational=None,
            homomorphism_loss_float=float("inf"),
            exact_symbolic_verified=False,
            bracket_checks=[
                CommutingCheck(
                    source_op="dim(g_IR)",
                    target_op=f"dim(spin({alg.p},{alg.q}))",
                    discrepancy_norm=float(d - m),
                    exact_symbolic_match=False,
                )
            ],
            centralizer_dim=0,
            coset_complement_dim=m - d,
        )

    # Build FP64 structure-constant tensor f[a, b, c] = f^c_{ab} (0-indexed)
    f_np = np.zeros((d, d, d), dtype=np.float64)
    for (a1, b1, c1), val in tensor_1based.items():
        f_np[a1 - 1, b1 - 1, c1 - 1] = float(val)
    f_t = torch.tensor(f_np, dtype=torch.float64, device=dev)
    f_max = float(np.max(np.abs(f_np))) if f_np.size > 0 else 0.0
    # Only rescale extreme structure-constant scales (preserving exact unit/integer behavior)
    w_scale = f_max if (f_max > 0.0 and (f_max < 0.5 or f_max > 5.0)) else 1.0
    f_opt_t = f_t / w_scale
    hom_tol_eff = hom_tol * (w_scale * w_scale)
    min_sv_floor = 1e-3 * w_scale
    rat_zero_tol = rat_tol * min(1.0, w_scale)
    rat_max_den = min(10**6, max(120, int(math.ceil(120.0 / max(w_scale, 1e-4)))))

    # Pairs a < b for loss evaluation (explicit torch.long avoids float32 IndexError when d == 1)
    pair_a = torch.tensor(
        [a for a in range(d) for b in range(a + 1, d)], dtype=torch.long, device=dev
    )
    pair_b = torch.tensor(
        [b for a in range(d) for b in range(a + 1, d)], dtype=torch.long, device=dev
    )

    def _hom_residual_opt(W_batch: torch.Tensor) -> torch.Tensor:
        # Residual in rescaled coordinates W_tilde = W / w_scale against f_opt = f / w_scale
        # W_batch: (..., d, m)
        Wa = W_batch[..., pair_a, :]                                       # (..., P, m)
        Wb = W_batch[..., pair_b, :]                                       # (..., P, m)
        lhs = alg.bivector_bracket(Wa, Wb)                                 # (..., P, m)
        f_pairs = f_opt_t[pair_a, pair_b, :]                               # (P, d)
        rhs = torch.einsum("pc,...cm->...pm", f_pairs, W_batch)            # (..., P, m)
        return lhs - rhs

    # Identify generators whose independent positive rescaling W_k -> lambda_k W_k is
    # an exact Lie-algebra automorphism (e.g. d=1 U(1), central U(1)s, or nilpotent E in [H,E]=2E).
    free_scale_gens: list[int] = []
    for k in range(d):
        is_free = True
        for (a1, b1, c1), val in tensor_1based.items():
            if val == 0:
                continue
            net = (
                (1 if (a1 - 1) == k else 0)
                + (1 if (b1 - 1) == k else 0)
                - (1 if (c1 - 1) == k else 0)
            )
            if net != 0:
                is_free = False
                break
        if is_free:
            free_scale_gens.append(k)

    def _normalize_free_scales(W_arr: np.ndarray) -> np.ndarray:
        if not free_scale_gens or not np.all(np.isfinite(W_arr)):
            return W_arr
        W_out = W_arr.copy()
        for k in free_scale_gens:
            row = W_out[k]
            max_abs = float(np.max(np.abs(row))) if row.size > 0 else 0.0
            if max_abs > 1e-12:
                dom_idx = int(np.argmax(np.abs(row)))
                sgn = -1.0 if row[dom_idx] < 0.0 else 1.0
                W_out[k] = row / (sgn * max_abs)
        return W_out

    def _try_snap_exact(W_arr: np.ndarray) -> list[list[Fraction]] | None:
        if not np.all(np.isfinite(W_arr)):
            return None
        try:
            snapped = [
                [
                    Fraction(0)
                    if abs(float(W_arr[a, idx])) < rat_zero_tol
                    else ExactRational.from_float(
                        float(W_arr[a, idx]), tol=rat_tol, max_denominator=rat_max_den
                    ).to_fraction()
                    for idx in range(m)
                ]
                for a in range(d)
            ]
        except ValueError:
            return None
        W_rat_np = np.array([[float(x) for x in row] for row in snapped], dtype=np.float64)
        svals_rat = np.linalg.svd(W_rat_np, compute_uv=False)
        if svals_rat.size != d or float(svals_rat[-1]) <= min_sv_floor:
            return None
        for a in range(d):
            for b in range(a + 1, d):
                lhs_q = alg.exact_rational_bracket(snapped[a], snapped[b])
                rhs_q = [Fraction(0)] * m
                for c in range(d):
                    fc = tensor_1based.get((a + 1, b + 1, c + 1), Fraction(0))
                    if fc != 0:
                        for idx in range(m):
                            rhs_q[idx] += fc * snapped[c][idx]
                if lhs_q != rhs_q:
                    return None
        return snapped

    W_polished, hom_loss_val, min_sv = _run_bivector_adam_lbfgs(
        d,
        m,
        num_restarts,
        adam_steps,
        lbfgs_steps,
        rng_gen,
        dev,
        _hom_residual_opt,
    )
    W_polished, hom_loss_val, min_sv = _align_rotor_for_rational_sparsity(
        alg,
        W_polished,
        hom_loss_val,
        min_sv,
        d=d,
        m=m,
        hom_tol=hom_tol,
        rotor_align_steps=rotor_align_steps,
        w_scale=w_scale,
        free_scale_gens=free_scale_gens,
        dev=dev,
        hom_residual_fn=_hom_residual_opt,
        try_snap_exact_fn=_try_snap_exact,
        normalize_free_scales_fn=_normalize_free_scales,
    )
    return _snap_and_verify_bivector_solution(
        alg,
        generator_names,
        tensor_1based,
        W_polished,
        hom_loss_val,
        min_sv,
        f_t,
        d=d,
        m=m,
        w_scale=w_scale,
        hom_tol_eff=hom_tol_eff,
        min_sv_floor=min_sv_floor,
        rat_tol=rat_tol,
        try_snap_exact_fn=_try_snap_exact,
    )
