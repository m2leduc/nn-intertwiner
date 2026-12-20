from __future__ import annotations

import hashlib
import json
import subprocess
from typing import Any, Literal

from intertwiner.gap_lie_verifier import (
    VerificationCertificate,
    canonicalize_cartan_spec,
)

from .anomalies import compute_reductive_anomalies, fundamental_weight_gram_matrix, parse_simple_cartan
from .models import (
    AnomalyReport,
    BranchingTerm,
    CosetAlgebraicSpec,
    GapSlaDefinitiveRejectionError,
    SlaBranchingAnalysis,
)
from .runner import run_gap_sla_branching
from .scripts import _canonical_factor_index_pairs
from .u1_solver import compare_branching_rules_global

# =============================================================================
# 5. Blackboard Verification Gate: Coset Branching + Anomaly Cancellation
# =============================================================================


def _evaluate_coset_cartan_branching_and_anomalies(
    spec: CosetAlgebraicSpec,
    analysis: SlaBranchingAnalysis,
    *,
    u1_matching: Literal[
        "exact", "up_to_diagonal_scale", "up_to_nonzero_scale", "up_to_gl_basis", "ignore_u1"
    ],
    require_anomaly_free: bool,
    checked_axioms: list[str],
    log_hash: str,
) -> tuple[VerificationCertificate, SlaBranchingAnalysis, AnomalyReport | None]:
    failures: list[dict[str, Any]] = []

    # 1. Verify subgroup Cartan type and U(1) centralizer rank
    exp_simple, exp_u1 = canonicalize_cartan_spec(spec.subgroup_cartan)
    if analysis.subgroup_semisimple_type_raw == "" and not analysis.simple_factors and analysis.u1_dim > 0:
        got_simple: tuple[str, ...] = ()
        if got_simple != exp_simple or analysis.u1_dim != exp_u1:
            failures.append({
                "violation": "SUBGROUP_CARTAN_MISMATCH",
                "expected_simple_factors": list(exp_simple),
                "expected_u1_dim": exp_u1,
                "discovered_simple_factors": list(got_simple),
                "discovered_u1_dim": analysis.u1_dim,
            })
    else:
        try:
            got_simple, _ = canonicalize_cartan_spec(analysis.subgroup_semisimple_type_raw)
        except ValueError as exc:
            failures.append({
                "violation": "SEMISIMPLE_TYPE_IDENTIFICATION_FAILED",
                "raw": analysis.subgroup_semisimple_type_raw,
                "error": str(exc),
            })
        else:
            if got_simple != exp_simple or analysis.u1_dim != exp_u1:
                failures.append({
                    "violation": "SUBGROUP_CARTAN_MISMATCH",
                    "expected_simple_factors": list(exp_simple),
                    "expected_u1_dim": exp_u1,
                    "discovered_simple_factors": list(got_simple),
                    "discovered_u1_dim": analysis.u1_dim,
                })

    # 2. Verify optional Dynkin embedding indices
    if spec.embedding.expected_embedding_indices is not None:
        exp_factors_parsed = sorted(
            (parse_simple_cartan(t) for t in exp_simple),
            key=lambda t: (-t[1], t[0]),
        )
        exp_idx = tuple(x.to_fraction() for x in spec.embedding.expected_embedding_indices)
        if len(exp_idx) != len(analysis.simple_factors) or (
            _canonical_factor_index_pairs(analysis.simple_factors, analysis.dynkin_embedding_indices)
            != _canonical_factor_index_pairs(exp_factors_parsed, exp_idx)
        ):
            failures.append({
                "violation": "DYNKIN_INDEX_MISMATCH",
                "expected_indices": [str(x) for x in exp_idx],
                "discovered_indices": [str(x) for x in analysis.dynkin_embedding_indices],
            })

    # 3. Verify all declared branching rules globally (single U(1) scale across all rules)
    branch_failures = compare_branching_rules_global(
        spec.branching_rules,
        analysis.branching_by_parent_hw,
        u1_matching=u1_matching,
        simple_factors=analysis.simple_factors,
    )
    failures.extend(branch_failures)

    # 4. Evaluate exact 5-channel anomalies on the branched chiral fermion spectrum
    anomaly_report: AnomalyReport | None = None
    if spec.chiral_spectrum:
        try:
            grams = [
                fundamental_weight_gram_matrix(b_mat) for b_mat in analysis.factor_bilinear_mats
            ]
        except (ValueError, ZeroDivisionError) as exc:
            failures.append({
                "violation": "ANOMALY_EVALUATION_ERROR",
                "stage": "weight_gram",
                "error": str(exc),
            })
            grams = []
        branched_spectrum: list[BranchingTerm] = []
        # A chiral-spectrum parent irrep with no computed branching is the same failure
        # mode as the branching-rule path (MISSING_PARENT_IRREP_BRANCHING); guard the lookup
        # instead of crashing with a bare KeyError, and skip anomaly evaluation on the
        # incomplete spectrum so no spurious anomaly witnesses are emitted.
        missing_hw = [
            tuple(m.parent_irrep)
            for m in spec.chiral_spectrum
            if tuple(m.parent_irrep) not in analysis.branching_by_parent_hw
        ]
        for mult_spec in spec.chiral_spectrum:
            for term in analysis.branching_by_parent_hw.get(tuple(mult_spec.parent_irrep), ()):
                branched_spectrum.append(
                    BranchingTerm(
                        factor_weights=term.factor_weights,
                        factor_dims=term.factor_dims,
                        u1_charges=term.u1_charges,
                        multiplicity=term.multiplicity * mult_spec.multiplicity,
                    )
                )

        if missing_hw:
            failures.append({
                "violation": "MISSING_PARENT_IRREP_BRANCHING",
                "parent_irrep": [list(h) for h in missing_hw],
                "context": "chiral_spectrum",
            })
        elif len(grams) == len(analysis.simple_factors):
            try:
                anomaly_report = compute_reductive_anomalies(
                    analysis.simple_factors, grams, analysis.u1_dim, branched_spectrum
                )
            except (ValueError, ZeroDivisionError) as exc:
                failures.append({
                    "violation": "ANOMALY_EVALUATION_ERROR",
                    "stage": "compute_reductive_anomalies",
                    "error": str(exc),
                })
                anomaly_report = None
            if anomaly_report is not None and require_anomaly_free and not (
                anomaly_report.all_local_vanish and anomaly_report.all_global_vanish
            ):
                failures.append({
                    "violation": "ANOMALY_CANCELLATION_FAILED",
                    "nonzero_anomalies": anomaly_report.to_witness_dict(),
                })

            if anomaly_report is not None:
                # Cross-check declared scalar anomaly fields on CosetAlgebraicSpec.
                # For a pure non-abelian spectrum (u1_dim == 0) with a single cubic-anomalous
                # simple factor, the Okubo cubic anomaly is scale-invariant so we check exact
                # rational equality. For multi-channel or U(1)-dependent spectra (where raw
                # GAP U(1) basis scale is arbitrary), only zero-vs-nonzero consistency is checked.
                declared_cubic = spec.anomaly_cubic_gauge.to_fraction()
                if analysis.u1_dim == 0 and len(anomaly_report.cubic_nonabelian) == 1:
                    exact_cubic = next(iter(anomaly_report.cubic_nonabelian.values()))
                    if declared_cubic != exact_cubic:
                        failures.append({
                            "violation": "DECLARED_CUBIC_ANOMALY_MISMATCH",
                            "declared_anomaly_cubic_gauge": str(declared_cubic),
                            "discovered_anomaly_cubic_gauge": str(exact_cubic),
                            "nonzero_anomalies": anomaly_report.to_witness_dict(),
                        })
                else:
                    local_gauge_nonzero = (
                        any(v != 0 for v in anomaly_report.cubic_nonabelian.values())
                        or any(v != 0 for v in anomaly_report.mixed_gauge_u1.values())
                        or any(v != 0 for v in anomaly_report.cubic_u1.values())
                    )
                    if (declared_cubic == 0 and local_gauge_nonzero) or (
                        declared_cubic != 0 and not local_gauge_nonzero
                    ):
                        failures.append({
                            "violation": "DECLARED_CUBIC_ANOMALY_MISMATCH",
                            "declared_anomaly_cubic_gauge": str(declared_cubic),
                            "nonzero_anomalies": anomaly_report.to_witness_dict(),
                        })

                declared_grav = spec.anomaly_mixed_grav.to_fraction()
                grav_nonzero = any(v != 0 for v in anomaly_report.mixed_grav_u1.values())
                if (declared_grav == 0 and grav_nonzero) or (
                    declared_grav != 0 and not grav_nonzero
                ):
                    failures.append({
                        "violation": "DECLARED_GRAV_ANOMALY_MISMATCH",
                        "declared_anomaly_mixed_grav": str(declared_grav),
                        "nonzero_anomalies": anomaly_report.to_witness_dict(),
                    })

                discovered_witten = (
                    1 if any(v != 0 for v in anomaly_report.witten_z2_by_factor.values()) else 0
                )
                if discovered_witten != spec.witten_su2_parity:
                    failures.append({
                        "violation": "DECLARED_WITTEN_PARITY_MISMATCH",
                        "declared_witten_su2_parity": spec.witten_su2_parity,
                        "discovered_witten_su2_parity": discovered_witten,
                        "witten_z2_by_factor": dict(anomaly_report.witten_z2_by_factor),
                    })
    elif require_anomaly_free:
        if (
            spec.anomaly_cubic_gauge.p != 0
            or spec.anomaly_mixed_grav.p != 0
            or spec.witten_su2_parity != 0
        ):
            failures.append({
                "violation": "NONZERO_DECLARED_ANOMALY_EMPTY_SPECTRUM",
                "declared_anomaly_cubic_gauge": str(spec.anomaly_cubic_gauge.to_fraction()),
                "declared_anomaly_mixed_grav": str(spec.anomaly_mixed_grav.to_fraction()),
                "declared_witten_su2_parity": spec.witten_su2_parity,
            })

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
                verifier_engine="GAP_SLA",
                verdict=verdict,
                checked_axioms=checked_axioms,
                proof_or_log_hash=log_hash,
                counterexample_witness=witness_out,
            ),
            analysis,
            anomaly_report,
        )

    return (
        VerificationCertificate(
            target_hash=spec.canonical_hash,
            verifier_engine="GAP_SLA",
            verdict="PASS",
            checked_axioms=checked_axioms,
            proof_or_log_hash=log_hash,
            counterexample_witness=None,
        ),
        analysis,
        anomaly_report,
    )

def verify_coset_branching_and_anomalies(
    spec: CosetAlgebraicSpec,
    *,
    u1_matching: Literal[
        "exact", "up_to_diagonal_scale", "up_to_nonzero_scale", "up_to_gl_basis", "ignore_u1"
    ] = "up_to_diagonal_scale",
    require_anomaly_free: bool = True,
    gap_binary: str = "gap",
    timeout_sec: float = 60.0,
) -> tuple[VerificationCertificate, SlaBranchingAnalysis | None, AnomalyReport | None]:
    """
    Verify an AlgebraicSpec coset embedding G -> H = K (+) u(1)^t using GAP SLA:
      1. Subalgebra Cartan classification & U(1) centralizer rank match.
      2. Optional Dynkin embedding index verification.
      3. Exact Branching(L, K, [cc,] hw) match against spec.branching_rules
         under a single global U(1) scale across all rules.
      4. Exact 5-channel 4D gauge/gravitational/Witten anomaly cancellation and
         declared-anomaly consistency on the branched chiral_spectrum (only
         claimed in checked_axioms when chiral_spectrum is non-empty).
    """
    checked_axioms = ["SLA_SUBALGEBRA_CARTAN_MATCH"]
    if spec.branching_rules or spec.chiral_spectrum:
        checked_axioms.append("SLA_PROJECTION_AND_BRANCHING")
    if spec.chiral_spectrum and require_anomaly_free:
        checked_axioms.extend([
            "GAUGE_CUBIC_ANOMALY_FREE",
            "MIXED_GRAV_U1_ANOMALY_FREE",
            "WITTEN_Z2_GLOBAL_ANOMALY_FREE",
        ])
    elif spec.chiral_spectrum:
        checked_axioms.append("DECLARED_ANOMALY_CONSISTENCY")

    all_hws = [r.parent_irrep for r in spec.branching_rules] + [
        m.parent_irrep for m in spec.chiral_spectrum
    ]

    try:
        analysis = run_gap_sla_branching(
            spec.cartan_type,
            spec.subgroup_cartan,
            spec.embedding,
            all_hws,
            gap_binary=gap_binary,
            timeout_sec=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        return (
            VerificationCertificate(
                target_hash=spec.canonical_hash,
                verifier_engine="GAP_SLA",
                verdict="TIMEOUT",
                checked_axioms=[],
                proof_or_log_hash=hashlib.sha256(
                    f"sla_timeout:{spec.canonical_hash}:{timeout_sec}".encode()
                ).hexdigest(),
                counterexample_witness={"violation": "GAP_SLA_TIMEOUT", "timeout_sec": timeout_sec},
            ),
            None,
            None,
        )
    except GapSlaDefinitiveRejectionError as exc:
        witness_def = {"violation": exc.violation, "failures": [{"violation": exc.violation, **exc.detail}]}
        return (
            VerificationCertificate(
                target_hash=spec.canonical_hash,
                verifier_engine="GAP_SLA",
                verdict="FAIL",
                checked_axioms=["SLA_SUBALGEBRA_CARTAN_MATCH"],
                proof_or_log_hash=hashlib.sha256(
                    f"sla_reject:{spec.canonical_hash}:{exc.violation}".encode()
                ).hexdigest(),
                counterexample_witness=witness_def,
            ),
            None,
            None,
        )
    except ValueError as exc:
        witness_val = {"violation": "INVALID_COSET_SPEC", "error": str(exc)}
        return (
            VerificationCertificate(
                target_hash=spec.canonical_hash,
                verifier_engine="GAP_SLA",
                verdict="FAIL",
                checked_axioms=["SLA_SUBALGEBRA_CARTAN_MATCH"],
                proof_or_log_hash=hashlib.sha256(
                    f"sla_invalid:{spec.canonical_hash}:{exc}".encode()
                ).hexdigest(),
                counterexample_witness=witness_val,
            ),
            None,
            None,
        )
    except FileNotFoundError as exc:
        return (
            VerificationCertificate(
                target_hash=spec.canonical_hash,
                verifier_engine="GAP_SLA",
                verdict="UNDECIDED",
                checked_axioms=[],
                proof_or_log_hash=hashlib.sha256(
                    f"sla_missing_bin:{spec.canonical_hash}:{gap_binary}".encode()
                ).hexdigest(),
                counterexample_witness={
                    "violation": "GAP_BINARY_NOT_FOUND",
                    "error_type": type(exc).__name__,
                    "detail": str(exc),
                },
            ),
            None,
            None,
        )
    except (RuntimeError, json.JSONDecodeError) as exc:
        err_msg = str(exc)
        if "SLA package" in err_msg:
            violation = "GAP_SLA_PACKAGE_MISSING"
        elif err_msg.startswith("GAP_SLA_SCRIPT_ERROR:"):
            violation = "GAP_SLA_SCRIPT_ERROR"
        else:
            violation = "GAP_SLA_EXECUTION_ERROR"
        return (
            VerificationCertificate(
                target_hash=spec.canonical_hash,
                verifier_engine="GAP_SLA",
                verdict="UNDECIDED",
                checked_axioms=[],
                proof_or_log_hash=hashlib.sha256(
                    f"sla_error:{spec.canonical_hash}:{err_msg}".encode()
                ).hexdigest(),
                counterexample_witness={
                    "violation": violation,
                    "error_type": type(exc).__name__,
                    "detail": err_msg,
                },
            ),
            None,
            None,
        )

    log_hash = hashlib.sha256(
        (analysis.gap_script + "\n---\n" + analysis.raw_json).encode("utf-8")
    ).hexdigest()

    return _evaluate_coset_cartan_branching_and_anomalies(
        spec,
        analysis,
        u1_matching=u1_matching,
        require_anomaly_free=require_anomaly_free,
        checked_axioms=checked_axioms,
        log_hash=log_hash,
    )
