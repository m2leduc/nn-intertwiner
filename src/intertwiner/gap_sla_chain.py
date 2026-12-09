from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

from pydantic import BaseModel, Field

from intertwiner.gap_lie_verifier import (
    ExactRational,
    VerificationCertificate,
    canonicalize_cartan_spec,
)
from intertwiner.gap_sla_branching import (
    AnomalyReport,
    BranchingTerm,
    ChiralMultiplet,
    CosetEmbeddingSpec,
    GapSlaDefinitiveRejectionError,
    ReductiveBranchingRule,
    StepGapResult,
    _canonical_factor_index_pairs,
    build_gap_sla_step_script,
    compare_branching_rules_global,
    compute_reductive_anomalies,
    fundamental_weight_gram_matrix,
    invert_rational_matrix,
    parse_simple_cartan,
    run_gap_sla_step,
)

__all__ = [
    "ChainAnalysis",
    "ChainStageReport",
    "ChainStepSpec",
    "StepGapResult",
    "SymmetryBreakingChainSpec",
    "bilinear_gram_q",
    "bilinear_inner_q",
    "build_gap_sla_step_script",
    "build_lifted_step_matrix",
    "compare_multi_u1_branching_rule",
    "compose_branching_terms",
    "coroot_metric_matrix",
    "invert_rational_matrix",
    "matmul_q",
    "matvec_q",
    "orthogonalize_and_scale_new_u1_rows",
    "primitive_integer_scale",
    "run_gap_sla_step",
    "transpose_q",
    "verify_symmetry_breaking_chain",
]

# =============================================================================
# 1. Multi-Step Symmetry-Breaking Chain Schema
# =============================================================================

class ChainStepSpec(BaseModel):
    """One symmetry-breaking transition inside a multi-step GUT chain."""
    step_name: str
    target_factor_index: int = 0  # Index into currently active simple factors
    target_subgroup_cartan: str   # Expected subgroup of the broken factor, e.g. "D5 + U1"
    embedding: CosetEmbeddingSpec
    u1_labels: list[str] = Field(default_factory=list)
    u1_scale_factors: list[ExactRational] | None = None  # Optional explicit charge scaling
    expected_branching_rules: list[ReductiveBranchingRule] = Field(default_factory=list)
    require_anomaly_free: bool = True

class SymmetryBreakingChainSpec(BaseModel):
    """Full UV -> ... -> IR symmetry-breaking chain attached to AlgebraicSpec."""
    canonical_hash: str
    uv_cartan_type: str  # Simple UV algebra G_0, e.g. "E6", "E8", "D5"
    steps: list[ChainStepSpec]
    chiral_spectrum: list[ChiralMultiplet] = Field(default_factory=list)
    orthogonalize_multi_u1: bool = True
    normalize_u1_primitive: bool = False  # If True and no explicit scale, clear denoms/GCD

# =============================================================================
# 2. Exact Rational Linear Algebra for Projection Composition & Orthogonality
# =============================================================================

def coroot_metric_matrix(
    simple_root_bilinear_mat: Sequence[Sequence[Fraction]],
) -> list[list[Fraction]]:
    """
    Exact UV Cartan coroot metric G_coroot[i][j] = (h_i, h_j) normalized so
    long roots have squared length 2:
        G_coroot[i][j] = 4 * B_norm[i][j] / (B_norm[i][i] * B_norm[j][j]).
    Satisfies G_coroot == fundamental_weight_gram_matrix(B)^(-1).
    """
    r = len(simple_root_bilinear_mat)
    max_sq = max(Fraction(simple_root_bilinear_mat[i][i]) for i in range(r))
    scale = Fraction(2, 1) / max_sq
    b_norm = [
        [Fraction(simple_root_bilinear_mat[i][j]) * scale for j in range(r)]
        for i in range(r)
    ]
    return [
        [
            Fraction(4, 1) * b_norm[i][j] / (b_norm[i][i] * b_norm[j][j])
            for j in range(r)
        ]
        for i in range(r)
    ]

def matmul_q(
    A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]
) -> list[list[Fraction]]:
    if not A or not B:
        return []
    m, k_a = len(A), len(A[0])
    k_b, n = len(B), len(B[0])
    if k_a != k_b:
        raise ValueError(f"Matrix dimension mismatch: ({m}x{k_a}) @ ({k_b}x{n})")
    return [
        [sum((A[i][k] * B[k][j] for k in range(k_a)), Fraction(0)) for j in range(n)]
        for i in range(m)
    ]

def matvec_q(A: Sequence[Sequence[Fraction]], v: Sequence[Fraction]) -> list[Fraction]:
    n_v = len(v)
    for r_idx, row in enumerate(A):
        if len(row) != n_v:
            raise ValueError(f"matvec_q row {r_idx} length {len(row)} != vector length {n_v}.")
    return [
        sum((A[i][j] * v[j] for j in range(n_v)), Fraction(0))
        for i in range(len(A))
    ]

def transpose_q(A: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    if not A:
        return []
    return [[A[r][c] for r in range(len(A))] for c in range(len(A[0]))]

def bilinear_inner_q(
    u: Sequence[Fraction], v: Sequence[Fraction], metric: Sequence[Sequence[Fraction]]
) -> Fraction:
    mv = matvec_q(metric, v)
    return sum((u[i] * mv[i] for i in range(len(u))), Fraction(0))

def bilinear_gram_q(
    rows_a: Sequence[Sequence[Fraction]],
    rows_b: Sequence[Sequence[Fraction]],
    metric: Sequence[Sequence[Fraction]],
) -> list[list[Fraction]]:
    """Compute rows_a @ metric @ rows_b^T in exact rational arithmetic."""
    if not rows_a or not rows_b:
        return []
    return matmul_q(matmul_q(rows_a, metric), transpose_q(rows_b))

def primitive_integer_scale(vec: Sequence[Fraction]) -> Fraction:
    """Return a nonzero rational factor s making s*vec a primitive integer vector."""
    if all(x == 0 for x in vec):
        return Fraction(1, 1)
    lcm_den = 1
    for x in vec:
        lcm_den = math.lcm(lcm_den, x.denominator)
    ints = [int(x * lcm_den) for x in vec]
    g = 0
    for val in ints:
        g = math.gcd(g, abs(val))
    first_nz = next(val for val in ints if val != 0)
    sign = -1 if first_nz < 0 else 1
    return Fraction(sign * lcm_den, g)

def orthogonalize_and_scale_new_u1_rows(
    new_u1_uv_rows: Sequence[Sequence[Fraction]],
    uv_coroot_metric: Sequence[Sequence[Fraction]],
    *,
    orthogonalize: bool = True,
    scale_factors: Sequence[Fraction] | None = None,
    normalize_primitive: bool = False,
) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
    """
    Apply exact rational Gram-Schmidt (if orthogonalize=True) and optional scalar
    normalization to newly spawned U(1) rows expressed in the UV coroot basis.

    Returns (transformed_uv_rows, transform_matrix_T) where:
        transformed_uv_rows == transform_matrix_T @ new_u1_uv_rows
    Applying the same transform_matrix_T to local U(1) charges preserves exact
    consistency with P_total.
    """
    dt = len(new_u1_uv_rows)
    if dt == 0:
        return [], []

    rows = [list(r) for r in new_u1_uv_rows]
    T = [[Fraction(1 if i == j else 0) for j in range(dt)] for i in range(dt)]

    if orthogonalize and dt > 1:
        for i in range(dt):
            for j in range(i):
                denom = bilinear_inner_q(rows[j], rows[j], uv_coroot_metric)
                if denom <= 0:
                    raise ValueError("Degenerate U(1) generator with non-positive Killing norm.")
                coeff = bilinear_inner_q(rows[i], rows[j], uv_coroot_metric) / denom
                if coeff != 0:
                    rows[i] = [rows[i][c] - coeff * rows[j][c] for c in range(len(rows[i]))]
                    T[i] = [T[i][c] - coeff * T[j][c] for c in range(dt)]

    # Verify every U(1) generator (including dt==1 and the final row) has positive Killing norm
    for i in range(dt):
        if bilinear_inner_q(rows[i], rows[i], uv_coroot_metric) <= 0:
            raise ValueError(
                f"Degenerate or linearly dependent U(1) generator at index {i} (non-positive Killing norm)."
            )

    if scale_factors is not None:
        if len(scale_factors) != dt:
            raise ValueError(f"Expected {dt} u1_scale_factors, got {len(scale_factors)}.")
        scales = list(scale_factors)
    elif normalize_primitive:
        scales = [primitive_integer_scale(r) for r in rows]
    else:
        scales = [Fraction(1, 1) for _ in range(dt)]

    for i, s in enumerate(scales):
        if s == 0:
            raise ValueError("U(1) scale factor cannot be zero.")
        if s != 1:
            rows[i] = [x * s for x in rows[i]]
            T[i] = [x * s for x in T[i]]

    return rows, T

# =============================================================================
# 3. Projection Composition, Inductive Branching & Multi-U(1) Comparator
# =============================================================================

@dataclass(frozen=True)
class ChainStageReport:
    step_index: int
    step_name: str
    active_simple_factors: tuple[tuple[str, int], ...]
    u1_labels: tuple[str, ...]
    step_lifted_matrix: list[list[Fraction]]      # P_hat_s
    composed_projection_matrix: list[list[Fraction]]  # P_total_s (from UV G_0)
    u1_killing_gram: list[list[Fraction]]         # P_U1 @ G_coroot @ P_U1^T
    u1_gut_normalizations: dict[str, Fraction]    # k_alpha = 2 * (Q_alpha, Q_alpha)_G0
    u1_semisimple_cross_gram: list[list[Fraction]]
    is_u1_orthogonal: bool
    is_u1_centralizing: bool
    branching_by_uv_hw: dict[tuple[int, ...], list[BranchingTerm]]
    anomaly_report: AnomalyReport | None
    active_dynkin_embedding_indices: tuple[Fraction, ...] = ()

@dataclass(frozen=True)
class ChainAnalysis:
    uv_type: str
    uv_coroot_metric: list[list[Fraction]]
    stages: tuple[ChainStageReport, ...]
    final_projection_matrix: list[list[Fraction]]
    final_u1_killing_gram: list[list[Fraction]]
    final_u1_gut_normalizations: dict[str, Fraction]
    combined_log_hash: str
    final_dynkin_embedding_indices: tuple[Fraction, ...] = ()
    used_step_results_override: bool = False

def build_lifted_step_matrix(
    active_factors: Sequence[tuple[str, int]],
    target_factor_index: int,
    existing_u1_dim: int,
    local_proj_k: Sequence[Sequence[Fraction]],
    local_proj_u1: Sequence[Sequence[Fraction]],
) -> list[list[Fraction]]:
    """
    Lift a local (r_K + dt) x r_a projection matrix for factor `target_factor_index`
    into a block matrix P_hat of shape (R_new + t_new) x (R_old + t_old).
    Row order: [left spectators, broken-factor children, right spectators,
                existing U(1)s, newly spawned U(1)s].
    """
    r_old = sum(rk for _, rk in active_factors)
    off = sum(rk for _, rk in active_factors[:target_factor_index])
    r_a = active_factors[target_factor_index][1]
    r_k = len(local_proj_k)
    dt = len(local_proj_u1)
    total_cols = r_old + existing_u1_dim

    def _zero_row() -> list[Fraction]:
        return [Fraction(0)] * total_cols

    rows: list[list[Fraction]] = []
    # 1. Left spectator simple factors
    for c in range(off):
        row = _zero_row()
        row[c] = Fraction(1)
        rows.append(row)
    # 2. Child simple factors of target_factor_index
    for r in range(r_k):
        row = _zero_row()
        for c in range(r_a):
            row[off + c] = local_proj_k[r][c]
        rows.append(row)
    # 3. Right spectator simple factors
    for c in range(off + r_a, r_old):
        row = _zero_row()
        row[c] = Fraction(1)
        rows.append(row)
    # 4. Existing U(1) factors (spectators)
    for u in range(existing_u1_dim):
        row = _zero_row()
        row[r_old + u] = Fraction(1)
        rows.append(row)
    # 5. Newly spawned U(1) factors
    for u in range(dt):
        row = _zero_row()
        for c in range(r_a):
            row[off + c] = local_proj_u1[u][c]
        rows.append(row)

    return rows

def compose_branching_terms(
    prev_terms: Sequence[BranchingTerm],
    target_factor_index: int,
    step_branching_map: dict[tuple[int, ...], list[BranchingTerm]],
    u1_transform_T: Sequence[Sequence[Fraction]],
) -> list[BranchingTerm]:
    """Inductively branch `prev_terms` on `target_factor_index` and merge duplicates."""
    merged: dict[
        tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...]],
        tuple[tuple[int, ...], int],
    ] = {}
    a = target_factor_index

    for term in prev_terms:
        w_a = term.factor_weights[a]
        for child in step_branching_map[w_a]:
            new_fw = term.factor_weights[:a] + child.factor_weights + term.factor_weights[a + 1 :]
            new_fd = term.factor_dims[:a] + child.factor_dims + term.factor_dims[a + 1 :]
            q_new_transformed = (
                tuple(matvec_q(u1_transform_T, child.u1_charges))
                if u1_transform_T
                else ()
            )
            new_q = term.u1_charges + q_new_transformed
            key = (new_fw, new_q)
            add_mult = term.multiplicity * child.multiplicity
            if key in merged:
                prev_fd, prev_m = merged[key]
                merged[key] = (prev_fd, prev_m + add_mult)
            else:
                merged[key] = (new_fd, add_mult)

    return [
        BranchingTerm(
            factor_weights=fw,
            factor_dims=fd,
            u1_charges=q,
            multiplicity=mult,
        )
        for (fw, q), (fd, mult) in sorted(merged.items())
    ]

def compare_multi_u1_branching_rule(
    expected_rule: ReductiveBranchingRule,
    actual_terms: Sequence[BranchingTerm],
    *,
    u1_matching: Literal["exact", "up_to_diagonal_scale", "ignore_u1"] = "up_to_diagonal_scale",
    simple_factors: Sequence[tuple[str, int]] = (),
    allow_d_spinor_automorphism: bool = True,
) -> dict[str, Any] | None:
    """Single-rule convenience wrapper around ``compare_branching_rules_global``."""
    diffs = compare_branching_rules_global(
        [expected_rule],
        {tuple(expected_rule.parent_irrep): list(actual_terms)},
        u1_matching=u1_matching,
        simple_factors=simple_factors,
        allow_d_spinor_automorphism=allow_d_spinor_automorphism,
    )
    return diffs[0] if diffs else None

# =============================================================================
# 4. Core Multi-Step Chain Verification Engine
# =============================================================================

def verify_symmetry_breaking_chain(
    spec: SymmetryBreakingChainSpec,
    *,
    u1_matching: Literal["exact", "up_to_diagonal_scale", "ignore_u1"] = "up_to_diagonal_scale",
    step_results_override: Sequence[StepGapResult] | None = None,
    gap_binary: str = "gap",
    timeout_sec_per_step: float = 60.0,
) -> tuple[VerificationCertificate, ChainAnalysis | None]:
    """
    Verify a multi-step GUT symmetry-breaking chain end-to-end:
      1. Composes Bourbaki-canonical SLA ProjectionMatrix maps across all steps
         and tracks cumulative non-abelian Dynkin embedding indices j_a.
      2. Verifies exact UV Killing-form orthogonality of all accumulated U(1)
         generators (when spec.orthogonalize_multi_u1=True) and zero coupling
         to surviving semisimple coroots.
      3. Verifies exact dimension conservation at every stage (and highest-weight
         projection consistency for regular_levi chains).
      4. Checks optional per-step branching rules under a SINGLE global U(1)
         scale per stage and exact 5-channel anomaly cancellation at every stage.

    Pass `step_results_override` to run pure exact verification on precomputed
    or synthetic StepGapResult objects without spawning GAP (useful for tests);
    provenance is explicitly recorded on both the certificate and ChainAnalysis.
    """
    used_override = step_results_override is not None
    checks_anomalies = bool(spec.chiral_spectrum) and any(st.require_anomaly_free for st in spec.steps)
    checked_axioms = [
        "CHAIN_SUBALGEBRA_CARTAN_MATCH",
        "PROJECTION_MATRIX_COMPOSITION_CONSISTENCY",
        *(["U1_KILLING_ORTHOGONALITY"] if spec.orthogonalize_multi_u1 else []),
        "U1_CENTRALIZES_SEMISIMPLE_COROOTS",
        "DIMENSION_CONSERVATION",
        *(["MULTI_STAGE_ANOMALY_CANCELLATION"] if checks_anomalies else []),
        *(["PROVENANCE_STEP_RESULTS_OVERRIDE"] if used_override else []),
    ]

    if not spec.steps:
        empty_hash = hashlib.sha256(f"empty_chain:{spec.canonical_hash}".encode()).hexdigest()
        return (
            VerificationCertificate(
                target_hash=spec.canonical_hash,
                verifier_engine="GAP_SLA_CHAIN",
                verdict="FAIL",
                checked_axioms=[],
                proof_or_log_hash=empty_hash,
                counterexample_witness={
                    "failures": [{"violation": "EMPTY_SYMMETRY_BREAKING_CHAIN"}]
                },
            ),
            None,
        )

    if step_results_override is not None and len(step_results_override) != len(spec.steps):
        raise ValueError(
            f"step_results_override has length {len(step_results_override)}, "
            f"expected {len(spec.steps)} to match spec.steps."
        )

    try:
        uv_fam, uv_rk = parse_simple_cartan(spec.uv_cartan_type)
    except ValueError as exc:
        return (
            VerificationCertificate(
                target_hash=spec.canonical_hash,
                verifier_engine="GAP_SLA_CHAIN",
                verdict="FAIL",
                checked_axioms=["CHAIN_SUBALGEBRA_CARTAN_MATCH"],
                proof_or_log_hash=hashlib.sha256(
                    f"chain_invalid_uv:{spec.canonical_hash}:{exc}".encode()
                ).hexdigest(),
                counterexample_witness={
                    "failures": [{"violation": "INVALID_UV_CARTAN_TYPE", "error": str(exc)}]
                },
            ),
            None,
        )
    all_uv_hws: list[tuple[int, ...]] = sorted({
        *(tuple(m.parent_irrep) for m in spec.chiral_spectrum),
        *(tuple(r.parent_irrep) for st in spec.steps for r in st.expected_branching_rules),
    })

    # Initialize UV state before Step 1
    active_factors: list[tuple[str, int]] = [(uv_fam, uv_rk)]
    active_dynkin_indices: list[Fraction] = [Fraction(1, 1)]
    active_bilinear_mats: list[list[list[Fraction]]] = []
    u1_labels: list[str] = []
    P_total: list[list[Fraction]] = [
        [Fraction(1 if i == j else 0) for j in range(uv_rk)] for i in range(uv_rk)
    ]
    uv_coroot_metric: list[list[Fraction]] = []
    uv_parent_dims: dict[tuple[int, ...], int] = {}

    # Track each UV irrep's current branched state across the chain
    current_branchings: dict[tuple[int, ...], list[BranchingTerm]] = {
        hw: [BranchingTerm(factor_weights=(hw,), factor_dims=(1,), u1_charges=(), multiplicity=1)]
        for hw in all_uv_hws
    }

    failures: list[dict[str, Any]] = []
    stage_reports: list[ChainStageReport] = []
    log_chunks: list[str] = []
    all_steps_regular_levi = True

    for s_idx, step in enumerate(spec.steps, start=1):
        if step.embedding.mode != "regular_levi":
            all_steps_regular_levi = False

        a = step.target_factor_index
        if not (0 <= a < len(active_factors)):
            failures.append({
                "step": step.step_name,
                "violation": "INVALID_TARGET_FACTOR_INDEX",
                "target_factor_index": a,
                "active_factors": [f"{f}{r}" for f, r in active_factors],
            })
            break

        fam_a, rk_a = active_factors[a]
        needed_factor_hws = sorted({
            term.factor_weights[a]
            for terms in current_branchings.values()
            for term in terms
        })

        # Fetch step branching & ProjectionMatrix from GAP SLA (or override)
        if step_results_override is not None:
            step_res = step_results_override[s_idx - 1]
        else:
            try:
                step_res = run_gap_sla_step(
                    fam_a,
                    rk_a,
                    step.target_subgroup_cartan,
                    step.embedding,
                    needed_factor_hws,
                    gap_binary=gap_binary,
                    timeout_sec=timeout_sec_per_step,
                )
            except subprocess.TimeoutExpired:
                return (
                    VerificationCertificate(
                        target_hash=spec.canonical_hash,
                        verifier_engine="GAP_SLA_CHAIN",
                        verdict="TIMEOUT",
                        checked_axioms=[],
                        proof_or_log_hash=hashlib.sha256(
                            f"chain_timeout:{spec.canonical_hash}:{s_idx}".encode()
                        ).hexdigest(),
                        counterexample_witness={
                            "violation": "GAP_SLA_STEP_TIMEOUT",
                            "step": step.step_name,
                        },
                    ),
                    None,
                )
            except GapSlaDefinitiveRejectionError as exc:
                failures.append({
                    "step": step.step_name,
                    "violation": exc.violation,
                    **exc.detail,
                })
                break
            except ValueError as exc:
                failures.append({
                    "step": step.step_name,
                    "violation": "INVALID_CHAIN_STEP_SPEC",
                    "error": str(exc),
                })
                break
            except (FileNotFoundError, RuntimeError, json.JSONDecodeError) as exc:
                err_msg = str(exc)
                violation = (
                    "GAP_SLA_PACKAGE_MISSING"
                    if "SLA package" in err_msg
                    else "GAP_SLA_STEP_EXECUTION_ERROR"
                )
                return (
                    VerificationCertificate(
                        target_hash=spec.canonical_hash,
                        verifier_engine="GAP_SLA_CHAIN",
                        verdict="UNDECIDED",
                        checked_axioms=[],
                        proof_or_log_hash=hashlib.sha256(
                            f"chain_error:{spec.canonical_hash}:{s_idx}:{err_msg}".encode()
                        ).hexdigest(),
                        counterexample_witness={
                            "violation": violation,
                            "step": step.step_name,
                            "error_type": type(exc).__name__,
                            "detail": err_msg,
                        },
                    ),
                    None,
                )

        log_chunks.append(step_res.gap_script + "\n---\n" + step_res.raw_json)

        # Capture UV coroot metric and exact UV parent irrep dimensions on Step 1
        if s_idx == 1:
            uv_coroot_metric = coroot_metric_matrix(step_res.parent_bilinear_mat)
            active_bilinear_mats = [step_res.parent_bilinear_mat]
            uv_parent_dims = dict(step_res.parent_dims_by_hw)

        # 1. Verify subgroup Cartan type and U(1) centralizer count for this step
        try:
            exp_simple, exp_u1 = canonicalize_cartan_spec(step.target_subgroup_cartan)
        except ValueError as exc:
            failures.append({
                "step": step.step_name,
                "violation": "INVALID_TARGET_SUBGROUP_CARTAN",
                "error": str(exc),
            })
            break
        try:
            got_simple, _ = canonicalize_cartan_spec(step_res.subgroup_semisimple_type_raw)
        except ValueError as exc:
            failures.append({
                "step": step.step_name,
                "violation": "SEMISIMPLE_TYPE_IDENTIFICATION_FAILED",
                "raw": step_res.subgroup_semisimple_type_raw,
                "error": str(exc),
            })
            break
        if got_simple != exp_simple or step_res.child_u1_dim != exp_u1:
            failures.append({
                "step": step.step_name,
                "violation": "SUBGROUP_CARTAN_MISMATCH",
                "expected_simple_factors": list(exp_simple),
                "expected_u1_dim": exp_u1,
                "discovered_simple_factors": list(got_simple),
                "discovered_u1_dim": step_res.child_u1_dim,
            })
            break

        if step.embedding.expected_embedding_indices is not None:
            exp_factors_parsed = sorted(
                (parse_simple_cartan(t) for t in exp_simple),
                key=lambda t: (-t[1], t[0]),
            )
            exp_idx = tuple(x.to_fraction() for x in step.embedding.expected_embedding_indices)
            if len(exp_idx) != len(step_res.child_simple_factors) or (
                _canonical_factor_index_pairs(step_res.child_simple_factors, step_res.dynkin_embedding_indices)
                != _canonical_factor_index_pairs(exp_factors_parsed, exp_idx)
            ):
                failures.append({
                    "step": step.step_name,
                    "violation": "DYNKIN_INDEX_MISMATCH",
                    "expected": [str(x) for x in exp_idx],
                    "discovered": [str(x) for x in step_res.dynkin_embedding_indices],
                })

        # 2. Lift and compose ProjectionMatrix: P_total_s = P_hat_s @ P_total_{s-1}
        rk_k = sum(r for _, r in step_res.child_simple_factors)
        dt = step_res.child_u1_dim
        local_p_k = step_res.local_projection_matrix[:rk_k]
        local_p_u1 = step_res.local_projection_matrix[rk_k:]

        # Lift raw new U(1) rows into UV coroot basis to orthogonalize/scale exactly
        off = sum(rk for _, rk in active_factors[:a])
        factor_a_uv_rows = P_total[off : off + rk_a]
        raw_new_u1_uv_rows = matmul_q(local_p_u1, factor_a_uv_rows) if dt > 0 else []

        user_scales = (
            [s.to_fraction() for s in step.u1_scale_factors]
            if step.u1_scale_factors is not None
            else None
        )
        try:
            _, u1_transform_T = orthogonalize_and_scale_new_u1_rows(
                raw_new_u1_uv_rows,
                uv_coroot_metric,
                orthogonalize=spec.orthogonalize_multi_u1,
                scale_factors=user_scales,
                normalize_primitive=spec.normalize_u1_primitive,
            )
        except ValueError as exc:
            failures.append({
                "step": step.step_name,
                "violation": "U1_ORTHOGONALIZATION_OR_SCALE_ERROR",
                "error": str(exc),
            })
            break
        transformed_local_p_u1 = matmul_q(u1_transform_T, local_p_u1) if dt > 0 else []

        P_hat = build_lifted_step_matrix(
            active_factors,
            a,
            len(u1_labels),
            local_p_k,
            transformed_local_p_u1,
        )
        P_total = matmul_q(P_hat, P_total)

        # Update active simple factors, cumulative Dynkin indices, bilinear forms, and U(1) labels
        parent_cum_j = active_dynkin_indices[a]
        child_cum_js = [parent_cum_j * j_loc for j_loc in step_res.dynkin_embedding_indices]
        if len(child_cum_js) != len(step_res.child_simple_factors):
            failures.append({
                "step": step.step_name,
                "violation": "DYNKIN_INDEX_COUNT_MISMATCH",
                "expected_factor_count": len(step_res.child_simple_factors),
                "discovered_index_count": len(step_res.dynkin_embedding_indices),
            })
            break

        active_factors = (
            active_factors[:a] + list(step_res.child_simple_factors) + active_factors[a + 1 :]
        )
        active_dynkin_indices = (
            active_dynkin_indices[:a] + child_cum_js + active_dynkin_indices[a + 1 :]
        )
        active_bilinear_mats = (
            active_bilinear_mats[:a]
            + list(step_res.child_bilinear_mats)
            + active_bilinear_mats[a + 1 :]
        )
        if step.u1_labels and len(step.u1_labels) != dt:
            failures.append({
                "step": step.step_name,
                "violation": "U1_LABEL_COUNT_MISMATCH",
                "expected_u1_dim": dt,
                "provided_u1_labels": list(step.u1_labels),
            })
            break
        step_u1_names = list(step.u1_labels) if step.u1_labels else [f"U1_s{s_idx}_{u}" for u in range(dt)]
        # Reject duplicate U(1) labels within this step or colliding with earlier stages
        existing_set = set(u1_labels)
        seen_step: set[str] = set()
        dup_labels: list[str] = []
        for lbl in step_u1_names:
            if lbl in existing_set or lbl in seen_step:
                dup_labels.append(lbl)
            seen_step.add(lbl)
        if dup_labels:
            failures.append({
                "step": step.step_name,
                "violation": "DUPLICATE_U1_LABELS",
                "duplicate_labels": dup_labels,
            })
            break
        u1_labels.extend(step_u1_names)

        # 3. Check UV Killing-form orthogonality of ALL accumulated U(1) generators
        r_active = sum(rk for _, rk in active_factors)
        p_k_rows = P_total[:r_active]
        p_u1_rows = P_total[r_active:]
        u1_gram = bilinear_gram_q(p_u1_rows, p_u1_rows, uv_coroot_metric)
        u1_k_cross = bilinear_gram_q(p_k_rows, p_u1_rows, uv_coroot_metric)

        is_u1_orth = all(
            u1_gram[i][j] == 0
            for i in range(len(u1_gram))
            for j in range(len(u1_gram))
            if i != j
        )
        is_u1_central = all(val == 0 for row in u1_k_cross for val in row)
        if any(u1_gram[i][i] <= 0 for i in range(len(u1_gram))):
            failures.append({
                "step": step.step_name,
                "violation": "DEGENERATE_U1_GENERATOR",
                "u1_labels": list(u1_labels),
                "u1_diag_norms": [str(u1_gram[i][i]) for i in range(len(u1_gram))],
            })

        if spec.orthogonalize_multi_u1 and not is_u1_orth:
            failures.append({
                "step": step.step_name,
                "violation": "U1_NOT_ORTHOGONAL_IN_UV_KILLING_METRIC",
                "u1_labels": list(u1_labels),
                "u1_killing_gram": [[str(x) for x in r] for r in u1_gram],
            })
        if not is_u1_central:
            failures.append({
                "step": step.step_name,
                "violation": "U1_DOES_NOT_CENTRALIZE_SEMISIMPLE_FACTORS",
                "u1_labels": list(u1_labels),
            })

        gut_norms = {
            u1_labels[i]: Fraction(2, 1) * u1_gram[i][i] for i in range(len(u1_labels))
        }

        # 4. Compose branching rules inductively & verify dimension (+ Levi HW projection)
        next_branchings: dict[tuple[int, ...], list[BranchingTerm]] = {}
        branch_step_failed = False
        for uv_hw, prev_terms in current_branchings.items():
            try:
                composed_terms = compose_branching_terms(
                    prev_terms, a, step_res.branching_by_parent_hw, u1_transform_T
                )
            except KeyError as exc:
                failures.append({
                    "step": step.step_name,
                    "violation": "MISSING_CHILD_BRANCHING_ENTRY",
                    "uv_irrep": list(uv_hw),
                    "missing_factor_hw": str(exc),
                })
                branch_step_failed = True
                break
            next_branchings[uv_hw] = composed_terms

            # Dimension conservation check against UV irrep dimension
            expected_dim = uv_parent_dims.get(uv_hw)
            got_dim = sum(t.total_dim * t.multiplicity for t in composed_terms)
            if expected_dim is None:
                failures.append({
                    "step": step.step_name,
                    "violation": "MISSING_UV_PARENT_DIM",
                    "uv_irrep": list(uv_hw),
                })
            elif got_dim != expected_dim:
                failures.append({
                    "step": step.step_name,
                    "violation": "DIMENSION_CONSERVATION_FAILED",
                    "uv_irrep": list(uv_hw),
                    "expected_uv_dim": expected_dim,
                    "sum_branched_dims": got_dim,
                })

            # Highest-weight projection invariant holds mathematically for pure
            # regular_levi chains (where Phi^+(K) <= Phi^+(L)), NOT in general
            # for non-Levi / Weyl-conjugated sla_database embeddings.
            if all_steps_regular_levi:
                proj_vec = matvec_q(P_total, [Fraction(x) for x in uv_hw])
                proj_k = proj_vec[:r_active]
                proj_u1 = tuple(proj_vec[r_active:])
                if all(x.denominator == 1 and x >= 0 for x in proj_k):
                    proj_k_ints = tuple(int(x) for x in proj_k)
                    matched_hw = any(
                        t.flat_dynkin == proj_k_ints and t.u1_charges == proj_u1
                        for t in composed_terms
                    )
                    if not matched_hw:
                        failures.append({
                            "step": step.step_name,
                            "violation": "PROJECTED_HIGHEST_WEIGHT_MISSING",
                            "uv_irrep": list(uv_hw),
                            "projected_dynkin": list(proj_k_ints),
                            "projected_u1": [str(q) for q in proj_u1],
                        })
                else:
                    failures.append({
                        "step": step.step_name,
                        "violation": "PROJECTED_HIGHEST_WEIGHT_INVALID",
                        "uv_irrep": list(uv_hw),
                        "projected_dynkin": [str(x) for x in proj_k],
                    })

        if branch_step_failed:
            break

        current_branchings = next_branchings

        # 5. Compare optional expected branching rules globally (single U(1) scale per stage)
        if step.expected_branching_rules:
            stage_branch_failures = compare_branching_rules_global(
                step.expected_branching_rules,
                current_branchings,
                u1_matching=u1_matching,
                simple_factors=active_factors,
            )
            for diff in stage_branch_failures:
                failures.append({"step": step.step_name, **diff})

        # 6. Evaluate exact 5-channel anomalies at this stage
        stage_anom: AnomalyReport | None = None
        if spec.chiral_spectrum:
            grams = [fundamental_weight_gram_matrix(b) for b in active_bilinear_mats]
            stage_terms: list[BranchingTerm] = []
            for mult_spec in spec.chiral_spectrum:
                for t in current_branchings[tuple(mult_spec.parent_irrep)]:
                    stage_terms.append(
                        BranchingTerm(
                            factor_weights=t.factor_weights,
                            factor_dims=t.factor_dims,
                            u1_charges=t.u1_charges,
                            multiplicity=t.multiplicity * mult_spec.multiplicity,
                        )
                    )
            stage_anom = compute_reductive_anomalies(
                active_factors, grams, len(u1_labels), stage_terms
            )
            if step.require_anomaly_free and not (
                stage_anom.all_local_vanish and stage_anom.all_global_vanish
            ):
                failures.append({
                    "step": step.step_name,
                    "violation": "STAGE_ANOMALY_CANCELLATION_FAILED",
                    "nonzero_anomalies": stage_anom.to_witness_dict(),
                })

        stage_reports.append(
            ChainStageReport(
                step_index=s_idx,
                step_name=step.step_name,
                active_simple_factors=tuple(active_factors),
                u1_labels=tuple(u1_labels),
                step_lifted_matrix=P_hat,
                composed_projection_matrix=P_total,
                u1_killing_gram=u1_gram,
                u1_gut_normalizations=gut_norms,
                u1_semisimple_cross_gram=u1_k_cross,
                is_u1_orthogonal=is_u1_orth,
                is_u1_centralizing=is_u1_central,
                branching_by_uv_hw=current_branchings,
                anomaly_report=stage_anom,
                active_dynkin_embedding_indices=tuple(active_dynkin_indices),
            )
        )

    combined_hash = hashlib.sha256("\n===\n".join(log_chunks).encode("utf-8")).hexdigest()
    final_stage = stage_reports[-1] if stage_reports else None

    analysis = ChainAnalysis(
        uv_type=f"{uv_fam}{uv_rk}",
        uv_coroot_metric=uv_coroot_metric,
        stages=tuple(stage_reports),
        final_projection_matrix=final_stage.composed_projection_matrix if final_stage else [],
        final_u1_killing_gram=final_stage.u1_killing_gram if final_stage else [],
        final_u1_gut_normalizations=final_stage.u1_gut_normalizations if final_stage else {},
        combined_log_hash=combined_hash,
        final_dynkin_embedding_indices=(
            final_stage.active_dynkin_embedding_indices if final_stage else ()
        ),
        used_step_results_override=used_override,
    )

    if failures:
        return (
            VerificationCertificate(
                target_hash=spec.canonical_hash,
                verifier_engine="GAP_SLA_CHAIN",
                verdict="FAIL",
                checked_axioms=checked_axioms,
                proof_or_log_hash=combined_hash,
                counterexample_witness={"failures": failures},
            ),
            analysis,
        )

    return (
        VerificationCertificate(
            target_hash=spec.canonical_hash,
            verifier_engine="GAP_SLA_CHAIN",
            verdict="PASS",
            checked_axioms=checked_axioms,
            proof_or_log_hash=combined_hash,
            counterexample_witness=None,
        ),
        analysis,
    )

# =============================================================================
# 5. Self-Test: Full E6 -> SO(10)xU(1)_psi -> SU(5)xU(1)^2 -> SM x U(1)^2 Chain
# =============================================================================

def _make_offline_e6_chain_steps() -> list[StepGapResult]:
    """
    Exact analytical StepGapResult fixtures for the canonical 3-step chain:
      E6 -> D5 x U(1)_psi -> A4 x U(1)_chi x U(1)_psi -> A2 x A1 x U(1)_Y x U(1)^2
    acting on the 27 = [1,0,0,0,0,0] representation of E6.
    """
    F = Fraction
    b_e6 = [
        [F(2), F(0), F(-1), F(0), F(0), F(0)],
        [F(0), F(2), F(0), F(-1), F(0), F(0)],
        [F(-1), F(0), F(2), F(-1), F(0), F(0)],
        [F(0), F(-1), F(-1), F(2), F(-1), F(0)],
        [F(0), F(0), F(0), F(-1), F(2), F(-1)],
        [F(0), F(0), F(0), F(0), F(-1), F(2)],
    ]
    b_d5 = [
        [F(2), F(-1), F(0), F(0), F(0)],
        [F(-1), F(2), F(-1), F(0), F(0)],
        [F(0), F(-1), F(2), F(-1), F(-1)],
        [F(0), F(0), F(-1), F(2), F(0)],
        [F(0), F(0), F(-1), F(0), F(2)],
    ]
    b_a4 = [
        [F(2), F(-1), F(0), F(0)],
        [F(-1), F(2), F(-1), F(0)],
        [F(0), F(-1), F(2), F(-1)],
        [F(0), F(0), F(-1), F(2)],
    ]
    b_a2 = [[F(2), F(-1)], [F(-1), F(2)]]
    b_a1 = [[F(2)]]

    # Step 1: E6 -> D5 x U(1)_psi (omit E6 root 6; D5 nodes [1,2,3,4,5] = E6 [1,3,4,2,5])
    p1 = [
        [F(1), F(0), F(0), F(0), F(0), F(0)],
        [F(0), F(0), F(1), F(0), F(0), F(0)],
        [F(0), F(0), F(0), F(1), F(0), F(0)],
        [F(0), F(1), F(0), F(0), F(0), F(0)],
        [F(0), F(0), F(0), F(0), F(1), F(0)],
        [F(-2), F(-3), F(-4), F(-6), F(-5), F(-4)],  # Q_psi = -3 * omega_6
    ]
    step1 = StepGapResult(
        parent_type="E6",
        parent_bilinear_mat=b_e6,
        parent_dims_by_hw={(1, 0, 0, 0, 0, 0): 27},
        subgroup_semisimple_type_raw="D5",
        child_simple_factors=(("D", 5),),
        child_u1_dim=1,
        dynkin_embedding_indices=(F(1),),
        local_projection_matrix=p1,
        child_bilinear_mats=(b_d5,),
        branching_by_parent_hw={
            (1, 0, 0, 0, 0, 0): [
                BranchingTerm(((1, 0, 0, 0, 0),), (10,), (F(-2),), 1),
                BranchingTerm(((0, 0, 0, 1, 0),), (16,), (F(1),), 1),
                BranchingTerm(((0, 0, 0, 0, 0),), (1,), (F(4),), 1),
            ]
        },
        raw_json="offline_step1",
        gap_script="offline_step1",
    )

    # Step 2: D5 -> A4 x U(1)_chi (omit D5 root 5; Q_chi = +4 * omega_5)
    p2 = [
        [F(1), F(0), F(0), F(0), F(0)],
        [F(0), F(1), F(0), F(0), F(0)],
        [F(0), F(0), F(1), F(0), F(0)],
        [F(0), F(0), F(0), F(1), F(0)],
        [F(2), F(4), F(6), F(3), F(5)],  # Q_chi
    ]
    step2 = StepGapResult(
        parent_type="D5",
        parent_bilinear_mat=b_d5,
        parent_dims_by_hw={(1, 0, 0, 0, 0): 10, (0, 0, 0, 1, 0): 16, (0, 0, 0, 0, 0): 1},
        subgroup_semisimple_type_raw="A4",
        child_simple_factors=(("A", 4),),
        child_u1_dim=1,
        dynkin_embedding_indices=(F(1),),
        local_projection_matrix=p2,
        child_bilinear_mats=(b_a4,),
        branching_by_parent_hw={
            (1, 0, 0, 0, 0): [
                BranchingTerm(((1, 0, 0, 0),), (5,), (F(2),), 1),
                BranchingTerm(((0, 0, 0, 1),), (5,), (F(-2),), 1),
            ],
            (0, 0, 0, 1, 0): [
                BranchingTerm(((0, 1, 0, 0),), (10,), (F(-1),), 1),
                BranchingTerm(((0, 0, 0, 1),), (5,), (F(3),), 1),
                BranchingTerm(((0, 0, 0, 0),), (1,), (F(-5),), 1),
            ],
            (0, 0, 0, 0, 0): [
                BranchingTerm(((0, 0, 0, 0),), (1,), (F(0),), 1),
            ],
        },
        raw_json="offline_step2",
        gap_script="offline_step2",
    )

    # Step 3: A4 -> A2 x A1 x U(1)_Y (omit A4 root 3; standard hypercharge Y)
    p3 = [
        [F(1), F(0), F(0), F(0)],
        [F(0), F(1), F(0), F(0)],
        [F(0), F(0), F(0), F(1)],
        [F(-1, 3), F(-2, 3), F(-1, 1), F(-1, 2)],  # Standard Y
    ]
    step3 = StepGapResult(
        parent_type="A4",
        parent_bilinear_mat=b_a4,
        parent_dims_by_hw={(1, 0, 0, 0): 5, (0, 0, 0, 1): 5, (0, 1, 0, 0): 10, (0, 0, 0, 0): 1},
        subgroup_semisimple_type_raw="A2 A1",
        child_simple_factors=(("A", 2), ("A", 1)),
        child_u1_dim=1,
        dynkin_embedding_indices=(F(1), F(1)),
        local_projection_matrix=p3,
        child_bilinear_mats=(b_a2, b_a1),
        branching_by_parent_hw={
            (1, 0, 0, 0): [
                BranchingTerm(((1, 0), (0,)), (3, 1), (F(-1, 3),), 1),
                BranchingTerm(((0, 0), (1,)), (1, 2), (F(1, 2),), 1),
            ],
            (0, 0, 0, 1): [
                BranchingTerm(((0, 1), (0,)), (3, 1), (F(1, 3),), 1),
                BranchingTerm(((0, 0), (1,)), (1, 2), (F(-1, 2),), 1),
            ],
            (0, 1, 0, 0): [
                BranchingTerm(((1, 0), (1,)), (3, 2), (F(1, 6),), 1),
                BranchingTerm(((0, 1), (0,)), (3, 1), (F(-2, 3),), 1),
                BranchingTerm(((0, 0), (0,)), (1, 1), (F(1, 1),), 1),
            ],
            (0, 0, 0, 0): [
                BranchingTerm(((0, 0), (0,)), (1, 1), (F(0),), 1),
            ],
        },
        raw_json="offline_step3",
        gap_script="offline_step3",
    )
    return [step1, step2, step3]

if __name__ == "__main__":
    e6_chain_spec = SymmetryBreakingChainSpec(
        canonical_hash="chain_e6_so10_su5_sm",
        uv_cartan_type="E6",
        steps=[
            ChainStepSpec(
                step_name="E6_to_SO10_x_U1psi",
                target_factor_index=0,
                target_subgroup_cartan="D5 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[6]),
                u1_labels=["U1_psi"],
            ),
            ChainStepSpec(
                step_name="SO10_to_SU5_x_U1chi",
                target_factor_index=0,
                target_subgroup_cartan="A4 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[5]),
                u1_labels=["U1_chi"],
            ),
            ChainStepSpec(
                step_name="SU5_to_SM",
                target_factor_index=0,
                target_subgroup_cartan="A2 + A1 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[3]),
                u1_labels=["U1_Y"],
            ),
        ],
        chiral_spectrum=[ChiralMultiplet(parent_irrep=[1, 0, 0, 0, 0, 0], multiplicity=1)],
    )

    # 1. Offline exact verification (runs everywhere without GAP)
    offline_steps = _make_offline_e6_chain_steps()
    cert, analysis = verify_symmetry_breaking_chain(
        e6_chain_spec, step_results_override=offline_steps
    )
    assert cert.verdict == "PASS" and analysis is not None, cert.counterexample_witness
    assert analysis.used_step_results_override is True
    assert analysis.final_dynkin_embedding_indices == (Fraction(1), Fraction(1))
    assert analysis.final_u1_gut_normalizations == {
        "U1_psi": Fraction(24, 1),
        "U1_chi": Fraction(40, 1),
        "U1_Y": Fraction(5, 3),
    }, analysis.final_u1_gut_normalizations
    assert len(analysis.stages[-1].branching_by_uv_hw[(1, 0, 0, 0, 0, 0)]) == 11

    # Verify G_coroot == G_weight^(-1) identity on E6
    g_wt = fundamental_weight_gram_matrix(offline_steps[0].parent_bilinear_mat)
    assert matmul_q(analysis.uv_coroot_metric, g_wt) == [
        [Fraction(1 if i == j else 0) for j in range(6)] for i in range(6)
    ]

    print("[PASS] Offline E6 -> SO(10)xU(1)_psi -> SU(5)xU(1)^2 -> SM x U(1)^2 verified:")
    print(f"       GUT normalizations : { {k: str(v) for k, v in analysis.final_u1_gut_normalizations.items()} }")
    print(f"       U(1) Killing Gram  : { [[str(x) for x in r] for r in analysis.final_u1_killing_gram] }")
    print(f"       Final SM multiplets: {len(analysis.stages[-1].branching_by_uv_hw[(1,0,0,0,0,0)])} irreps (dim 27)")

    # 2. Live GAP SLA verification (when `gap` with SLA is installed on PATH)
    if shutil.which("gap") is not None:
        live_cert, live_analysis = verify_symmetry_breaking_chain(
            e6_chain_spec.model_copy(update={"normalize_u1_primitive": True})
        )
        assert live_cert.verdict == "PASS" and live_analysis is not None, live_cert.counterexample_witness
        print("[PASS] Live GAP SLA 3-step E6 chain verified end-to-end!")
        print(f"       Final composed P_total ({len(live_analysis.final_projection_matrix)}x6):")
        for row in live_analysis.final_projection_matrix:
            print("        ", [str(x) for x in row])
        print(
            f"       U(1) Killing Gram (diagonal => zero mixing): "
            f"{ [[str(x) for x in r] for r in live_analysis.final_u1_killing_gram] }"
        )
    else:
        print("[INFO] `gap` binary not found on PATH; offline exact chain verification passed.")
