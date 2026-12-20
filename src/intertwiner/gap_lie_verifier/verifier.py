from __future__ import annotations

import hashlib
import json
import subprocess
from typing import Any, Literal

from intertwiner._shared import canonical_sha256

from .algebra import (
    canonicalize_cartan_spec,
    compute_jacobiator,
    normalize_structure_constants,
    simple_cartan_dim,
    so_killing_signature,
)
from .models import AlgebraicSpecRef, DynamicalSpecRef, GapLieAnalysis, VerificationCertificate
from .runner import run_gap_lie_analysis

# =============================================================================
# 5. Blackboard Verification Gate: DynamicalInvariantSpec vs AlgebraicSpec
# =============================================================================


def _evaluate_killing_signature_failures(
    algebraic_spec: AlgebraicSpecRef,
    analysis: GapLieAnalysis,
    *,
    expected_u1_dim: int,
    expected_killing_signature: tuple[int, int, int] | None,
    real_form_policy: Literal["compact", "lorentzian_clifford", "semisimple_any", "reductive_any"],
) -> list[dict[str, Any]]:
    """Evaluate exact Killing-form signature invariants against policy or explicit signature."""
    failures: list[dict[str, Any]] = []
    n_pos, n_neg, n_zero = analysis.killing_signature
    target_sig = expected_killing_signature

    if target_sig is None and real_form_policy == "lorentzian_clifford":
        p, q, r = algebraic_spec.clifford_signature
        if r != 0:
            failures.append({
                "violation": "DEGENERATE_CLIFFORD_SIGNATURE",
                "clifford_signature": [p, q, r],
            })
        else:
            target_sig = so_killing_signature(p, q)

    if target_sig is not None:
        if analysis.killing_signature != target_sig:
            failures.append({
                "violation": "KILLING_SIGNATURE_MISMATCH",
                "expected_signature": list(target_sig),
                "discovered_signature": [n_pos, n_neg, n_zero],
            })
    elif real_form_policy == "compact":
        # Compact reductive Lie algebra: Killing form is negative-definite on S and 0 on Z(L)
        if n_pos != 0 or n_zero != expected_u1_dim:
            failures.append({
                "violation": "NON_COMPACT_REAL_FORM",
                "policy": "compact",
                "discovered_signature": [n_pos, n_neg, n_zero],
                "expected_n_pos": 0,
                "expected_n_zero": expected_u1_dim,
            })
    elif real_form_policy == "semisimple_any":
        if n_zero != 0:
            failures.append({
                "violation": "DEGENERATE_KILLING_FORM",
                "discovered_signature": [n_pos, n_neg, n_zero],
            })
    return failures


def _evaluate_gap_cartan_and_signature(
    dynamical_spec: DynamicalSpecRef,
    algebraic_spec: AlgebraicSpecRef,
    analysis: GapLieAnalysis,
    *,
    expected_simple: tuple[str, ...],
    expected_u1_dim: int,
    expected_killing_signature: tuple[int, int, int] | None,
    real_form_policy: Literal["compact", "lorentzian_clifford", "semisimple_any", "reductive_any"],
    checked_axioms: list[str],
    log_hash: str,
) -> tuple[VerificationCertificate, GapLieAnalysis]:
    # Step 3b: Handle GAP SemiSimpleType(S) = fail (e.g. non-split rational real form).
    # First check all exact invariants that GAP did compute (reductivity, center_dim,
    # total semisimple_dim, and Killing signature) before returning UNDECIDED.
    if analysis.semisimple_type_failed:
        exact_failures: list[dict[str, Any]] = []
        if not analysis.is_reductive:
            exact_failures.append({
                "violation": "NON_REDUCTIVE_RADICAL",
                "radical_dim": analysis.radical_dim,
                "center_dim": analysis.center_dim,
                "semisimple_type": analysis.semisimple_type_raw,
            })
        if analysis.center_dim != expected_u1_dim:
            exact_failures.append({
                "violation": "CENTER_DIM_MISMATCH",
                "expected_u1_dim": expected_u1_dim,
                "discovered_center_dim": analysis.center_dim,
            })
        expected_ss_dim = sum(simple_cartan_dim(tok) for tok in expected_simple)
        if analysis.semisimple_dim != expected_ss_dim:
            exact_failures.append({
                "violation": "SEMISIMPLE_DIM_MISMATCH",
                "expected_semisimple_dim": expected_ss_dim,
                "discovered_semisimple_dim": analysis.semisimple_dim,
            })
        exact_failures.extend(
            _evaluate_killing_signature_failures(
                algebraic_spec,
                analysis,
                expected_u1_dim=expected_u1_dim,
                expected_killing_signature=expected_killing_signature,
                real_form_policy=real_form_policy,
            )
        )
        partial_axioms = [ax for ax in checked_axioms if ax != "CARTAN_CLASSIFICATION_MATCH"]
        if exact_failures:
            return VerificationCertificate(
                target_hash=dynamical_spec.canonical_hash,
                verdict="FAIL",
                checked_axioms=partial_axioms,
                proof_or_log_hash=log_hash,
                counterexample_witness={
                    "algebraic_spec_hash": algebraic_spec.canonical_hash,
                    "discovered_killing_signature": list(analysis.killing_signature),
                    "failures": exact_failures,
                },
            ), analysis

        undecided_witness: dict[str, Any] = {
            "violation": "GAP_SEMISIMPLE_TYPE_UNDECIDED",
            "semisimple_dim": analysis.semisimple_dim,
            "gap_semisimple_type_raw": analysis.semisimple_type_raw,
            "discovered_killing_signature": list(analysis.killing_signature),
            "detail": (
                "GAP SemiSimpleType(S) returned fail (non-split rational real form); "
                "all computable dimension/signature invariants matched, but Cartan classification "
                "remains undetermined."
            ),
        }
        return VerificationCertificate(
            target_hash=dynamical_spec.canonical_hash,
            verdict="UNDECIDED",
            checked_axioms=partial_axioms,
            proof_or_log_hash=log_hash,
            counterexample_witness=undecided_witness,
        ), analysis

    # Step 4: Gate on Cartan classification & reductivity (Levi decomposition)
    failures: list[dict[str, Any]] = []

    if not analysis.is_reductive:
        failures.append({
            "violation": "NON_REDUCTIVE_RADICAL",
            "radical_dim": analysis.radical_dim,
            "center_dim": analysis.center_dim,
            "semisimple_type": analysis.semisimple_type_raw,
        })

    if (
        analysis.canonical_simple_factors != expected_simple
        or analysis.center_dim != expected_u1_dim
    ):
        failures.append({
            "violation": "CARTAN_TYPE_MISMATCH",
            "expected_simple_factors": list(expected_simple),
            "expected_u1_dim": expected_u1_dim,
            "discovered_simple_factors": list(analysis.canonical_simple_factors),
            "discovered_center_dim": analysis.center_dim,
            "discovered_radical_dim": analysis.radical_dim,
            "gap_semisimple_type_raw": analysis.semisimple_type_raw,
        })

    # Step 5: Gate on Killing form signature (real-form discrimination)
    failures.extend(
        _evaluate_killing_signature_failures(
            algebraic_spec,
            analysis,
            expected_u1_dim=expected_u1_dim,
            expected_killing_signature=expected_killing_signature,
            real_form_policy=real_form_policy,
        )
    )

    n_pos, n_neg, n_zero = analysis.killing_signature
    if failures:
        return VerificationCertificate(
            target_hash=dynamical_spec.canonical_hash,
            verdict="FAIL",
            checked_axioms=checked_axioms,
            proof_or_log_hash=log_hash,
            counterexample_witness={
                "algebraic_spec_hash": algebraic_spec.canonical_hash,
                "discovered_killing_signature": [n_pos, n_neg, n_zero],
                "failures": failures,
            },
        ), analysis

    return VerificationCertificate(
        target_hash=dynamical_spec.canonical_hash,
        verdict="PASS",
        checked_axioms=checked_axioms,
        proof_or_log_hash=log_hash,
        counterexample_witness=None,
    ), analysis

def verify_structure_constants_against_algebraic_spec(
    dynamical_spec: DynamicalSpecRef,
    algebraic_spec: AlgebraicSpecRef,
    *,
    compare_against: Literal["cartan_type", "subgroup_cartan"] = "cartan_type",
    expected_killing_signature: tuple[int, int, int] | None = None,
    real_form_policy: Literal[
        "compact", "lorentzian_clifford", "semisimple_any", "reductive_any"
    ] = "compact",
    gap_binary: str = "gap",
    timeout_sec: float = 30.0,
) -> tuple[VerificationCertificate, GapLieAnalysis | None]:
    """
    Verify DynamicalInvariantSpec.structure_constants against AlgebraicSpec via GAP.

    Note:
        Structure constants must be exact rationals over ``Q`` (irrational bases
        such as Gell-Mann ``su(3)`` must be transformed to a rational basis).

    Checks:
      1. Exact bracket antisymmetry (f^c_{ab} = -f^c_{ba}, f^c_{aa} = 0).
      2. Exact Jacobi identity via GAP TestJacobi(T).
      3. Reductivity / semisimplicity & exact Killing form inertia (n_+, n_-, n_0),
         when required by ``real_form_policy`` or ``expected_killing_signature``.
      4. Canonicalized Cartan classification match (incl. low-rank isomorphisms and U(1) center).
    """
    checks_killing = (
        expected_killing_signature is not None or real_form_policy != "reductive_any"
    )
    checked_axioms = [
        "LIE_ANTISYMMETRY",
        "JACOBI_IDENTITY",
        *(["KILLING_FORM_SIGNATURE"] if checks_killing else []),
        "CARTAN_CLASSIFICATION_MATCH",
    ]

    if (
        expected_killing_signature is None
        and real_form_policy == "lorentzian_clifford"
        and compare_against == "subgroup_cartan"
    ):
        raise ValueError(
            "real_form_policy='lorentzian_clifford' compares against the parent "
            "clifford_signature and cannot be used with compare_against='subgroup_cartan' "
            "unless expected_killing_signature is explicitly provided."
        )

    target_cartan_str = (
        algebraic_spec.subgroup_cartan
        if compare_against == "subgroup_cartan"
        else algebraic_spec.cartan_type
    )
    if not target_cartan_str:
        raise ValueError(f"AlgebraicSpec.{compare_against} is empty or None.")

    expected_simple, expected_u1_dim = canonicalize_cartan_spec(target_cartan_str)

    # Step 1: Normalize and check antisymmetry before invoking GAP
    names, tensor, antisym_witness = normalize_structure_constants(
        dynamical_spec.structure_constants,
        generator_names=dynamical_spec.generator_names,
    )
    dim = len(names)

    if antisym_witness is not None:
        log_hash = canonical_sha256(antisym_witness)
        return VerificationCertificate(
            target_hash=dynamical_spec.canonical_hash,
            verdict="FAIL",
            checked_axioms=["LIE_ANTISYMMETRY"],
            proof_or_log_hash=log_hash,
            counterexample_witness=antisym_witness,
        ), None

    if dim == 0:
        empty_witness: dict[str, Any] = {
            "violation": "EMPTY_ALGEBRA",
            "expected_cartan": target_cartan_str,
        }
        return VerificationCertificate(
            target_hash=dynamical_spec.canonical_hash,
            verdict="FAIL",
            checked_axioms=["LIE_ANTISYMMETRY"],
            proof_or_log_hash=hashlib.sha256(b"empty").hexdigest(),
            counterexample_witness=empty_witness,
        ), None

    # Step 2: Execute GAP subprocess
    try:
        analysis = run_gap_lie_analysis(
            dim, tensor, gap_binary=gap_binary, timeout_sec=timeout_sec
        )
    except subprocess.TimeoutExpired:
        return VerificationCertificate(
            target_hash=dynamical_spec.canonical_hash,
            verdict="TIMEOUT",
            checked_axioms=["LIE_ANTISYMMETRY"],
            proof_or_log_hash=hashlib.sha256(
                f"timeout:{dynamical_spec.canonical_hash}:{timeout_sec}".encode()
            ).hexdigest(),
            counterexample_witness={"violation": "GAP_TIMEOUT", "timeout_sec": timeout_sec},
        ), None
    except FileNotFoundError as exc:
        return VerificationCertificate(
            target_hash=dynamical_spec.canonical_hash,
            verdict="UNDECIDED",
            checked_axioms=["LIE_ANTISYMMETRY"],
            proof_or_log_hash=hashlib.sha256(
                f"gap_missing_bin:{dynamical_spec.canonical_hash}:{gap_binary}".encode()
            ).hexdigest(),
            counterexample_witness={
                "violation": "GAP_BINARY_NOT_FOUND",
                "error_type": type(exc).__name__,
                "detail": str(exc),
            },
        ), None
    except (RuntimeError, json.JSONDecodeError) as exc:
        err_witness: dict[str, Any] = {
            "violation": "GAP_EXECUTION_OR_PARSE_ERROR",
            "error_type": type(exc).__name__,
            "detail": str(exc),
        }
        return VerificationCertificate(
            target_hash=dynamical_spec.canonical_hash,
            verdict="UNDECIDED",
            checked_axioms=["LIE_ANTISYMMETRY"],
            proof_or_log_hash=hashlib.sha256(
                f"gap_error:{dynamical_spec.canonical_hash}:{exc}".encode()
            ).hexdigest(),
            counterexample_witness=err_witness,
        ), None

    log_hash = hashlib.sha256(
        (analysis.gap_script + "\n---\n" + analysis.raw_json).encode("utf-8")
    ).hexdigest()

    # Step 3: Gate on Jacobi identity
    if not analysis.jacobi_ok:
        cex = analysis.jacobi_counterexample
        if cex is None or not all(1 <= idx <= dim for idx in cex):
            return VerificationCertificate(
                target_hash=dynamical_spec.canonical_hash,
                verdict="UNDECIDED",
                checked_axioms=["LIE_ANTISYMMETRY"],
                proof_or_log_hash=log_hash,
                counterexample_witness={
                    "violation": "GAP_INVALID_JACOBI_COUNTEREXAMPLE",
                    "jacobi_counterexample": list(cex) if cex is not None else None,
                    "dim": dim,
                },
            ), analysis
        i, j, k = cex
        jac_vec = compute_jacobiator(tensor, dim, i, j, k)
        jac_witness: dict[str, Any] = {
            "violation": "JACOBI_IDENTITY_FAILED",
            "failing_triple_1based": [i, j, k],
            "failing_generators": [names[i - 1], names[j - 1], names[k - 1]],
            "jacobiator_nonzero_components": {
                names[m - 1]: str(val) for m, val in jac_vec.items()
            },
        }
        return VerificationCertificate(
            target_hash=dynamical_spec.canonical_hash,
            verdict="FAIL",
            checked_axioms=["LIE_ANTISYMMETRY", "JACOBI_IDENTITY"],
            proof_or_log_hash=log_hash,
            counterexample_witness=jac_witness,
        ), analysis

    return _evaluate_gap_cartan_and_signature(
        dynamical_spec,
        algebraic_spec,
        analysis,
        expected_simple=expected_simple,
        expected_u1_dim=expected_u1_dim,
        expected_killing_signature=expected_killing_signature,
        real_form_policy=real_form_policy,
        checked_axioms=checked_axioms,
        log_hash=log_hash,
    )
