from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from intertwiner.blackboard_ast import (
    ExactRational,
)

from .algebra import CliffordBivectorAlgebra
from .models import CliffordEmbeddingResult, CommutingCheck


def _run_bivector_adam_lbfgs(
    d: int,
    m: int,
    num_restarts: int,
    adam_steps: int,
    lbfgs_steps: int,
    rng_gen: torch.Generator,
    dev: torch.device,
    hom_residual_fn: Any,
) -> tuple[torch.Tensor, float, float]:
    # --- Stage 1: Batched Multi-Start Adam ---
    W_init = torch.randn(
        (num_restarts, d, m), generator=rng_gen, dtype=torch.float64
    ).to(dev) * 0.8
    W_batch = nn.Parameter(W_init)
    opt = torch.optim.Adam([W_batch], lr=0.05)

    for _step in range(adam_steps):
        opt.zero_grad(set_to_none=True)
        res = hom_residual_fn(W_batch)
        hom_per_b = torch.sum(res * res, dim=(-2, -1))
        # Guard against collapse to the trivial 0 homomorphism or rank deficiency
        svals = torch.linalg.svdvals(W_batch)  # (B, d)
        rank_pen = torch.relu(0.75 - svals[:, -1]) ** 2 + 0.05 * torch.relu(svals[:, 0] - 4.0) ** 2
        loss = torch.sum(hom_per_b + 0.5 * rank_pen)
        loss.backward()
        opt.step()

    with torch.no_grad():
        res_all = hom_residual_fn(W_batch)
        hom_scores = torch.sum(res_all * res_all, dim=(-2, -1))
        svals_all = torch.linalg.svdvals(W_batch)
        # Prefer full-rank embeddings
        valid_scores = hom_scores + 1e3 * torch.relu(0.25 - svals_all[:, -1]) ** 2
        best_idx = int(torch.argmin(valid_scores).item())
        W_best_init = W_batch[best_idx].detach().clone()

    # --- Stage 2: L-BFGS Polish to Machine Precision ---
    W_single = nn.Parameter(W_best_init)
    lbfgs = torch.optim.LBFGS(
        [W_single], lr=1.0, max_iter=lbfgs_steps, tolerance_grad=1e-15, tolerance_change=1e-15,
        line_search_fn="strong_wolfe",
    )

    def _lbfgs_closure() -> torch.Tensor:
        lbfgs.zero_grad(set_to_none=True)
        res = hom_residual_fn(W_single)
        hom_l = torch.sum(res * res)
        sv = torch.linalg.svdvals(W_single)
        # Keep rank protected without biasing valid embeddings away from zero residual
        pen = 10.0 * (torch.relu(0.3 - sv[-1]) ** 2)
        tot = hom_l + pen
        tot.backward()
        return tot

    try:
        lbfgs.step(_lbfgs_closure)
    except RuntimeError:
        pass

    with torch.no_grad():
        W_polished = W_single.detach().clone()
        if not torch.isfinite(W_polished).all():
            W_polished = W_best_init.clone()
        if torch.isfinite(W_polished).all():
            hom_loss_val = float(torch.sqrt(torch.sum(hom_residual_fn(W_polished) ** 2)).item())
            min_sv = float(torch.linalg.svdvals(W_polished)[-1].item())
        else:
            hom_loss_val = float("inf")
            min_sv = 0.0
        if not math.isfinite(hom_loss_val):
            hom_loss_val = float("inf")

    return W_polished, hom_loss_val, min_sv


def _align_rotor_for_rational_sparsity(
    alg: CliffordBivectorAlgebra,
    W_polished: torch.Tensor,
    hom_loss_val: float,
    min_sv: float,
    *,
    d: int,
    m: int,
    hom_tol: float,
    rotor_align_steps: int,
    w_scale: float,
    free_scale_gens: Sequence[int],
    dev: torch.device,
    hom_residual_fn: Any,
    try_snap_exact_fn: Any,
    normalize_free_scales_fn: Any,
) -> tuple[torch.Tensor, float, float]:
    # --- Stage 3: Spin(p, q) Rotor Alignment for Canonical Rational Sparsity ---
    if hom_loss_val < hom_tol and min_sv > 0.1:
        free_set = set(free_scale_gens)
        non_free_idx = [k for k in range(d) if k not in free_set]

        def _scale_invariant_rows(W_mat: torch.Tensor) -> torch.Tensor:
            if not free_scale_gens:
                return W_mat
            rows_out = [
                W_mat[k] / torch.sqrt(torch.sum(W_mat[k] * W_mat[k]) + 1e-12)
                if k in free_set
                else W_mat[k]
                for k in range(d)
            ]
            return torch.stack(rows_out, dim=0)

        theta = nn.Parameter(torch.zeros(m, dtype=torch.float64, device=dev))
        opt_r = torch.optim.Adam([theta], lr=0.05)
        for _ in range(rotor_align_steps):
            opt_r.zero_grad(set_to_none=True)
            Ad = alg.spin_adjoint_matrix(theta)
            W_rot = _scale_invariant_rows(W_polished @ Ad.T)
            l1_smooth = torch.sum(torch.sqrt(W_rot * W_rot + 1e-10))
            # Mild damping on hyperbolic boost angles keeps non-compact frames finite
            boost_reg = 1e-4 * torch.sum((theta * alg.boost_mask_t) ** 2)
            (l1_smooth + boost_reg).backward()
            opt_r.step()

        # L-BFGS sharpening of the alignment rotor (with gentle boost damping)
        lbfgs_r = torch.optim.LBFGS(
            [theta], lr=1.0, max_iter=40, line_search_fn="strong_wolfe"
        )

        def _rotor_closure() -> torch.Tensor:
            lbfgs_r.zero_grad(set_to_none=True)
            Ad = alg.spin_adjoint_matrix(theta)
            W_rot = _scale_invariant_rows(W_polished @ Ad.T)
            loss_r = torch.sum(torch.sqrt(W_rot * W_rot + 1e-12)) + 1e-5 * torch.sum(
                (theta * alg.boost_mask_t) ** 2
            )
            loss_r.backward()
            return loss_r

        try:
            lbfgs_r.step(_rotor_closure)
        except RuntimeError:
            pass

        # Smooth boost-only Frobenius balancing to eliminate continuous Cartan/boost scale drift
        # (e.g. E -> lambda E, F -> lambda^{-1} F in sl(2,R) -> Cl(2,1) where boost_reg pulls lambda != 1).
        # Skip boost balancing when W_sparse (after free-scale normalization) already snaps cleanly.
        with torch.no_grad():
            W_sparse = (W_polished @ alg.spin_adjoint_matrix(theta).T).detach()
            if not torch.isfinite(W_sparse).all():
                W_sparse = W_polished.clone()
            if free_scale_gens:
                W_sparse = torch.tensor(
                    normalize_free_scales_fn(W_sparse.cpu().numpy()), dtype=torch.float64, device=dev
                )
            sparse_snaps = try_snap_exact_fn(W_sparse.cpu().numpy() * w_scale) is not None
        if alg.q > 0 and alg.p > 0 and not sparse_snaps and non_free_idx:
            theta_b = nn.Parameter(torch.zeros(m, dtype=torch.float64, device=dev))
            lbfgs_bal = torch.optim.LBFGS(
                [theta_b],
                lr=1.0,
                max_iter=50,
                tolerance_grad=1e-15,
                tolerance_change=1e-15,
                line_search_fn="strong_wolfe",
            )

            def _boost_balance_closure() -> torch.Tensor:
                lbfgs_bal.zero_grad(set_to_none=True)
                Ad_b = alg.spin_adjoint_matrix(theta_b * alg.boost_mask_t)
                W_bal = W_sparse @ Ad_b.T
                W_bal_nf = W_bal[non_free_idx]
                loss_b = torch.sum(W_bal_nf * W_bal_nf)
                loss_b.backward()
                return loss_b

            try:
                lbfgs_bal.step(_boost_balance_closure)
            except RuntimeError:
                pass
            with torch.no_grad():
                W_bal_cand = (
                    W_sparse @ alg.spin_adjoint_matrix(theta_b * alg.boost_mask_t).T
                ).detach()
                if torch.isfinite(W_bal_cand).all():
                    if free_scale_gens:
                        W_bal_cand = torch.tensor(
                            normalize_free_scales_fn(W_bal_cand.cpu().numpy()), dtype=torch.float64, device=dev
                        )
                    bal_hom = float(torch.sqrt(torch.sum(hom_residual_fn(W_bal_cand) ** 2)).item())
                    bal_svals = torch.linalg.svdvals(W_bal_cand)
                    if (
                        math.isfinite(bal_hom)
                        and bal_hom <= max(hom_tol, 10.0 * hom_loss_val)
                        and float(bal_svals[-1].item()) > 0.1
                        and float(bal_svals[0].item()) < 1e3
                    ):
                        W_sparse = W_bal_cand

            # Compact-only L1 alignment after boost balancing aligns remaining spatial axes
            # without disturbing the balanced boost norm (e.g. H -> [0, 2, 0] in Cl(2, 1)).
            compact_mask = 1.0 - alg.boost_mask_t
            if float(torch.sum(compact_mask).item()) > 0.0 and try_snap_exact_fn(W_sparse.cpu().numpy() * w_scale) is None:
                theta_c = nn.Parameter(torch.zeros(m, dtype=torch.float64, device=dev))
                lbfgs_c = torch.optim.LBFGS(
                    [theta_c], lr=1.0, max_iter=40, line_search_fn="strong_wolfe"
                )

                def _compact_closure() -> torch.Tensor:
                    lbfgs_c.zero_grad(set_to_none=True)
                    Ad_c = alg.spin_adjoint_matrix(theta_c * compact_mask)
                    W_c = _scale_invariant_rows(W_sparse @ Ad_c.T)
                    loss_c = torch.sum(torch.sqrt(W_c * W_c + 1e-12))
                    loss_c.backward()
                    return loss_c

                try:
                    lbfgs_c.step(_compact_closure)
                except RuntimeError:
                    pass
                with torch.no_grad():
                    W_c_cand = (W_sparse @ alg.spin_adjoint_matrix(theta_c * compact_mask).T).detach()
                    if torch.isfinite(W_c_cand).all():
                        if free_scale_gens:
                            W_c_cand = torch.tensor(
                                normalize_free_scales_fn(W_c_cand.cpu().numpy()), dtype=torch.float64, device=dev
                            )
                        c_hom = float(torch.sqrt(torch.sum(hom_residual_fn(W_c_cand) ** 2)).item())
                        c_svals = torch.linalg.svdvals(W_c_cand)
                        if math.isfinite(c_hom) and c_hom <= max(hom_tol, 10.0 * hom_loss_val) and float(c_svals[-1].item()) > 0.1:
                            W_sparse = W_c_cand

        with torch.no_grad():
            W_aligned = W_sparse
            if torch.isfinite(W_aligned).all():
                aligned_hom = float(torch.sqrt(torch.sum(hom_residual_fn(W_aligned) ** 2)).item())
                aligned_svals = torch.linalg.svdvals(W_aligned)
                aligned_min_sv = float(aligned_svals[-1].item())
                aligned_max_sv = float(aligned_svals[0].item())
                if (
                    math.isfinite(aligned_hom)
                    and aligned_hom <= max(hom_tol, 10.0 * hom_loss_val)
                    and aligned_min_sv > 0.1
                    and aligned_max_sv < 1e3
                ):
                    W_polished = W_aligned
                    hom_loss_val = aligned_hom
                    min_sv = aligned_min_sv

    # Apply exact free-scale normalization on abelian / nilpotent generators before snapping
    if hom_loss_val < hom_tol and min_sv > 0.1 and free_scale_gens:
        W_norm_np = normalize_free_scales_fn(W_polished.cpu().numpy())
        W_norm_t = torch.tensor(W_norm_np, dtype=torch.float64, device=dev)
        with torch.no_grad():
            norm_hom = float(torch.sqrt(torch.sum(hom_residual_fn(W_norm_t) ** 2)).item())
            norm_min_sv = float(torch.linalg.svdvals(W_norm_t)[-1].item())
            if math.isfinite(norm_hom) and norm_hom <= max(hom_tol, 10.0 * hom_loss_val) and norm_min_sv > 0.1:
                W_polished = W_norm_t
                hom_loss_val = norm_hom
                min_sv = norm_min_sv

    return W_polished, hom_loss_val, min_sv


def _snap_and_verify_bivector_solution(
    alg: CliffordBivectorAlgebra,
    generator_names: Sequence[str],
    tensor_1based: dict[tuple[int, int, int], Fraction],
    W_polished: torch.Tensor,
    hom_loss_val: float,
    min_sv: float,
    f_t: torch.Tensor,
    *,
    d: int,
    m: int,
    w_scale: float,
    hom_tol_eff: float,
    min_sv_floor: float,
    rat_tol: float,
    try_snap_exact_fn: Any,
) -> CliffordEmbeddingResult:
    # Unscale back to original structure-constant coordinates W = w_scale * W_tilde
    if w_scale != 1.0:
        W_polished = W_polished * w_scale
        hom_loss_val = hom_loss_val * (w_scale * w_scale)
        min_sv = min_sv * w_scale

    W_np = W_polished.cpu().numpy()

    # --- Stage 4: Exact Rational Snapping & Commutation Verification ---
    W_rat: list[list[Fraction]] | None = None
    exact_ok = False
    if hom_loss_val < hom_tol_eff and min_sv > min_sv_floor:
        W_rat = try_snap_exact_fn(W_np)

    checks: list[CommutingCheck] = []
    all_brackets_exact = (W_rat is not None) and (min_sv > min_sv_floor)

    for a in range(d):
        for b in range(a + 1, d):
            # Float discrepancy
            lhs_f = alg.bivector_bracket(W_polished[a], W_polished[b])
            rhs_f = torch.einsum("c,cm->m", f_t[a, b, :], W_polished)
            disc_f = float(torch.linalg.norm(lhs_f - rhs_f).item())
            safe_disc = disc_f if math.isfinite(disc_f) else 1e12

            exact_pair = False
            if W_rat is not None:
                lhs_q = alg.exact_rational_bracket(W_rat[a], W_rat[b])
                rhs_q = [Fraction(0)] * m
                for c in range(d):
                    fc = tensor_1based.get((a + 1, b + 1, c + 1), Fraction(0))
                    if fc != 0:
                        for idx in range(m):
                            rhs_q[idx] += fc * W_rat[c][idx]
                exact_pair = (lhs_q == rhs_q)
            if not exact_pair:
                all_brackets_exact = False

            checks.append(
                CommutingCheck(
                    source_op=f"[{generator_names[a]}, {generator_names[b]}]",
                    target_op=f"[Phi({generator_names[a]}), Phi({generator_names[b]})]_Cl({alg.p},{alg.q})",
                    discrepancy_norm=0.0 if exact_pair else safe_disc,
                    exact_symbolic_match=exact_pair,
                )
            )

    if d == 1:
        exact_single = (W_rat is not None) and (min_sv > min_sv_floor)
        checks.append(
            CommutingCheck(
                source_op=f"[{generator_names[0]}, {generator_names[0]}]",
                target_op=f"injective Phi({generator_names[0]}) in Cl({alg.p},{alg.q})",
                discrepancy_norm=0.0 if exact_single else (1.0 if min_sv <= min_sv_floor else rat_tol),
                exact_symbolic_match=exact_single,
            )
        )

    exact_ok = all_brackets_exact and len(checks) > 0

    # Compute dimension of the centralizer Z_{spin(p,q)}(Phi(g_IR)) = {X in Lambda^2 : [Phi(La), X] = 0}
    cent_dim = 0
    if hom_loss_val < hom_tol_eff and min_sv > min_sv_floor:
        # Stack ad(Phi(L_a)) of shape (d*m, m)
        ad_stack = torch.einsum("da,abc->dcb", W_polished, alg.S_t).reshape(d * m, m)
        svals_c = torch.linalg.svdvals(ad_stack).cpu().numpy()
        s_ref = max(float(svals_c[0]), 1e-15) if svals_c.size else 1.0
        cent_dim = int(np.sum(svals_c < 1e-7 * s_ref)) + max(0, m - len(svals_c))

    return CliffordEmbeddingResult(
        signature=(alg.p, alg.q, 0),
        generator_names=tuple(generator_names),
        W_float=W_np,
        W_rational=W_rat if exact_ok else None,
        homomorphism_loss_float=hom_loss_val,
        exact_symbolic_verified=exact_ok,
        bracket_checks=checks,
        centralizer_dim=cent_dim,
        coset_complement_dim=m - d,
    )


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
    min_sv_floor = 0.1 * w_scale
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
