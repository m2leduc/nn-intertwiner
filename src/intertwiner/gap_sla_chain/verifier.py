from __future__ import annotations

import hashlib
from collections.abc import Sequence
from fractions import Fraction
from typing import Any, Literal

from intertwiner.gap_lie_verifier import VerificationCertificate
from intertwiner.gap_sla_branching import (
    BranchingTerm,
    StepGapResult,
    parse_simple_cartan,
)

from .linalg import coroot_metric_matrix
from .models import ChainAnalysis, ChainStageReport, SymmetryBreakingChainSpec
from .step_checks import (
    _compose_step_projection_and_u1,
    _verify_step_branching_and_anomalies,
)
from .step_fetch import (
    _ChainState,
    _fetch_chain_step,
    _verify_step_cartan_and_dynkin,
)


def verify_symmetry_breaking_chain(
    spec: SymmetryBreakingChainSpec,
    *,
    u1_matching: Literal["exact", "up_to_diagonal_scale", "up_to_gl_basis", "ignore_u1"] = "up_to_diagonal_scale",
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
    checks_branching = bool(spec.chiral_spectrum) or any(
        st.expected_branching_rules for st in spec.steps
    )
    checks_anomalies = bool(spec.chiral_spectrum) and all(st.require_anomaly_free for st in spec.steps)
    checked_axioms = [
        "CHAIN_SUBALGEBRA_CARTAN_MATCH",
        "PROJECTION_MATRIX_COMPOSITION_CONSISTENCY",
        *(["U1_KILLING_ORTHOGONALITY"] if spec.orthogonalize_multi_u1 else []),
        "U1_CENTRALIZES_SEMISIMPLE_COROOTS",
        *(["DIMENSION_CONSERVATION"] if checks_branching else []),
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
        expected_parent_type = f"{fam_a}{rk_a}"
        if step_res.parent_type != expected_parent_type:
            st.failures.append({
                "step": step.step_name,
                "violation": "STEP_PARENT_TYPE_MISMATCH",
                "expected_parent_type": expected_parent_type,
                "got_parent_type": step_res.parent_type,
            })
            break
        if s_idx == 1:
            try:
                st.uv_coroot_metric = coroot_metric_matrix(step_res.parent_bilinear_mat)
            except (ValueError, ZeroDivisionError) as exc:
                st.failures.append({
                    "step": step.step_name,
                    "violation": "INVALID_UV_COROOT_METRIC",
                    "error": str(exc),
                })
                break
            st.active_bilinear_mats = [step_res.parent_bilinear_mat]
            st.uv_parent_dims = dict(step_res.parent_dims_by_hw)
        elif step_res.parent_bilinear_mat != st.active_bilinear_mats[a]:
            st.failures.append({
                "step": step.step_name,
                "violation": "STEP_PARENT_BILINEAR_MISMATCH",
                "expected_parent_type": expected_parent_type,
            })
            break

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
        only_budget = all(
            f.get("violation") == "U1_GL_SEARCH_BUDGET_EXHAUSTED" for f in failures
        )
        verdict: Literal["FAIL", "UNDECIDED"] = "UNDECIDED" if only_budget else "FAIL"
        witness_out: dict[str, Any] = (
            {"violation": "U1_GL_SEARCH_BUDGET_EXHAUSTED", "failures": failures}
            if only_budget
            else {"failures": failures}
        )
        return (
            VerificationCertificate(
                target_hash=spec.canonical_hash,
                verifier_engine="GAP_SLA_CHAIN",
                verdict=verdict,
                checked_axioms=checked_axioms,
                proof_or_log_hash=combined_hash,
                counterexample_witness=witness_out,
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
