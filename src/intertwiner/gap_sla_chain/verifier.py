from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

from intertwiner.gap_lie_verifier import (
    VerificationCertificate,
    canonicalize_cartan_spec,
)
from intertwiner.gap_sla_branching import (
    AnomalyReport,
    BranchingTerm,
    GapSlaDefinitiveRejectionError,
    StepGapResult,
    _canonical_factor_index_pairs,
    compare_branching_rules_global,
    compute_reductive_anomalies,
    fundamental_weight_gram_matrix,
    parse_simple_cartan,
    run_gap_sla_step,
)

from .linalg import (
    bilinear_gram_q,
    build_lifted_step_matrix,
    compose_branching_terms,
    coroot_metric_matrix,
    matmul_q,
    matvec_q,
    orthogonalize_and_scale_new_u1_rows,
)
from .models import ChainAnalysis, ChainStageReport, SymmetryBreakingChainSpec

# =============================================================================
# 4. Core Multi-Step Chain Verification Engine
# =============================================================================

@dataclass
class _ChainState:
    active_factors: list[tuple[str, int]]
    active_dynkin_indices: list[Fraction]
    active_bilinear_mats: list[list[list[Fraction]]]
    u1_labels: list[str]
    P_total: list[list[Fraction]]
    uv_coroot_metric: list[list[Fraction]]
    uv_parent_dims: dict[tuple[int, ...], int]
    current_branchings: dict[tuple[int, ...], list[BranchingTerm]]
    failures: list[dict[str, Any]]
    stage_reports: list[ChainStageReport]
    log_chunks: list[str]
    all_steps_regular_levi: bool = True


def _fetch_chain_step(
    spec: SymmetryBreakingChainSpec,
    step: Any,
    s_idx: int,
    fam_a: str,
    rk_a: int,
    needed_factor_hws: list[tuple[int, ...]],
    step_results_override: Sequence[StepGapResult] | None,
    gap_binary: str,
    timeout_sec_per_step: float,
    failures: list[dict[str, Any]],
) -> tuple[StepGapResult | None, VerificationCertificate | None, bool]:
    if step_results_override is not None:
        return step_results_override[s_idx - 1], None, False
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
        return step_res, None, False
    except subprocess.TimeoutExpired:
        cert = VerificationCertificate(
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
        )
        return None, cert, True
    except GapSlaDefinitiveRejectionError as exc:
        failures.append({
            "step": step.step_name,
            "violation": exc.violation,
            **exc.detail,
        })
        return None, None, True
    except ValueError as exc:
        failures.append({
            "step": step.step_name,
            "violation": "INVALID_CHAIN_STEP_SPEC",
            "error": str(exc),
        })
        return None, None, True
    except (FileNotFoundError, RuntimeError, json.JSONDecodeError) as exc:
        err_msg = str(exc)
        violation = (
            "GAP_SLA_PACKAGE_MISSING"
            if "SLA package" in err_msg
            else "GAP_SLA_STEP_EXECUTION_ERROR"
        )
        cert = VerificationCertificate(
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
        )
        return None, cert, True


def _verify_step_cartan_and_dynkin(
    step: Any,
    step_res: StepGapResult,
    failures: list[dict[str, Any]],
) -> bool:
    # 1. Verify subgroup Cartan type and U(1) centralizer count for this step
    try:
        exp_simple, exp_u1 = canonicalize_cartan_spec(step.target_subgroup_cartan)
    except ValueError as exc:
        failures.append({
            "step": step.step_name,
            "violation": "INVALID_TARGET_SUBGROUP_CARTAN",
            "error": str(exc),
        })
        return False
    try:
        got_simple, _ = canonicalize_cartan_spec(step_res.subgroup_semisimple_type_raw)
    except ValueError as exc:
        failures.append({
            "step": step.step_name,
            "violation": "SEMISIMPLE_TYPE_IDENTIFICATION_FAILED",
            "raw": step_res.subgroup_semisimple_type_raw,
            "error": str(exc),
        })
        return False
    if got_simple != exp_simple or step_res.child_u1_dim != exp_u1:
        failures.append({
            "step": step.step_name,
            "violation": "SUBGROUP_CARTAN_MISMATCH",
            "expected_simple_factors": list(exp_simple),
            "expected_u1_dim": exp_u1,
            "discovered_simple_factors": list(got_simple),
            "discovered_u1_dim": step_res.child_u1_dim,
        })
        return False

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

    return True


def _compose_step_projection_and_u1(
    spec: SymmetryBreakingChainSpec,
    step: Any,
    s_idx: int,
    a: int,
    rk_a: int,
    step_res: StepGapResult,
    st: _ChainState,
) -> tuple[
    list[list[Fraction]],
    list[list[Fraction]],
    list[list[Fraction]],
    list[list[Fraction]],
    dict[str, Fraction],
    bool,
    bool,
    int,
] | None:
    active_factors = st.active_factors
    active_dynkin_indices = st.active_dynkin_indices
    active_bilinear_mats = st.active_bilinear_mats
    u1_labels = st.u1_labels
    P_total = st.P_total
    uv_coroot_metric = st.uv_coroot_metric
    failures = st.failures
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
        return None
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
        return None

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
        return None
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
        return None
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

    st.active_factors = active_factors
    st.active_dynkin_indices = active_dynkin_indices
    st.active_bilinear_mats = active_bilinear_mats
    st.P_total = P_total
    return u1_transform_T, P_hat, u1_gram, u1_k_cross, gut_norms, is_u1_orth, is_u1_central, r_active


def _verify_step_branching_and_anomalies(
    spec: SymmetryBreakingChainSpec,
    u1_matching: Literal["exact", "up_to_diagonal_scale", "ignore_u1"],
    step: Any,
    s_idx: int,
    a: int,
    step_res: StepGapResult,
    u1_transform_T: list[list[Fraction]],
    P_hat: list[list[Fraction]],
    u1_gram: list[list[Fraction]],
    u1_k_cross: list[list[Fraction]],
    gut_norms: dict[str, Fraction],
    is_u1_orth: bool,
    is_u1_central: bool,
    r_active: int,
    st: _ChainState,
) -> bool:
    active_factors = st.active_factors
    active_dynkin_indices = st.active_dynkin_indices
    u1_labels = st.u1_labels
    P_total = st.P_total
    active_bilinear_mats = st.active_bilinear_mats
    all_steps_regular_levi = st.all_steps_regular_levi
    uv_parent_dims = st.uv_parent_dims
    current_branchings = st.current_branchings
    failures = st.failures
    stage_reports = st.stage_reports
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
            return False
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
        return False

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
    st.current_branchings = current_branchings
    return True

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

    st = _ChainState(
        active_factors=active_factors,
        active_dynkin_indices=active_dynkin_indices,
        active_bilinear_mats=active_bilinear_mats,
        u1_labels=u1_labels,
        P_total=P_total,
        uv_coroot_metric=uv_coroot_metric,
        uv_parent_dims=uv_parent_dims,
        current_branchings=current_branchings,
        failures=failures,
        stage_reports=stage_reports,
        log_chunks=log_chunks,
    )

    for s_idx, step in enumerate(spec.steps, start=1):
        if step.embedding.mode != "regular_levi":
            st.all_steps_regular_levi = False

        a = step.target_factor_index
        if not (0 <= a < len(st.active_factors)):
            st.failures.append({
                "step": step.step_name,
                "violation": "INVALID_TARGET_FACTOR_INDEX",
                "target_factor_index": a,
                "active_factors": [f"{f}{r}" for f, r in st.active_factors],
            })
            break

        fam_a, rk_a = st.active_factors[a]
        needed_factor_hws = sorted({
            term.factor_weights[a]
            for terms in st.current_branchings.values()
            for term in terms
        })

        step_res, early_cert, should_stop = _fetch_chain_step(
            spec,
            step,
            s_idx,
            fam_a,
            rk_a,
            needed_factor_hws,
            step_results_override,
            gap_binary,
            timeout_sec_per_step,
            st.failures,
        )
        if early_cert is not None:
            return early_cert, None
        if should_stop or step_res is None:
            break

        st.log_chunks.append(step_res.gap_script + "\n---\n" + step_res.raw_json)
        if s_idx == 1:
            st.uv_coroot_metric = coroot_metric_matrix(step_res.parent_bilinear_mat)
            st.active_bilinear_mats = [step_res.parent_bilinear_mat]
            st.uv_parent_dims = dict(step_res.parent_dims_by_hw)

        if not _verify_step_cartan_and_dynkin(step, step_res, st.failures):
            break

        proj_out = _compose_step_projection_and_u1(spec, step, s_idx, a, rk_a, step_res, st)
        if proj_out is None:
            break
        u1_transform_T, P_hat, u1_gram, u1_k_cross, gut_norms, is_u1_orth, is_u1_central, r_active = proj_out

        if not _verify_step_branching_and_anomalies(
            spec,
            u1_matching,
            step,
            s_idx,
            a,
            step_res,
            u1_transform_T,
            P_hat,
            u1_gram,
            u1_k_cross,
            gut_norms,
            is_u1_orth,
            is_u1_central,
            r_active,
            st,
        ):
            break

    uv_coroot_metric = st.uv_coroot_metric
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
