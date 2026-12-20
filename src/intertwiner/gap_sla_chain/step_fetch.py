from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from intertwiner.gap_lie_verifier import (
    VerificationCertificate,
    canonicalize_cartan_spec,
)
from intertwiner.gap_sla_branching import (
    BranchingTerm,
    GapSlaDefinitiveRejectionError,
    StepGapResult,
    _canonical_factor_index_pairs,
    parse_simple_cartan,
    run_gap_sla_step,
)

from .models import ChainStageReport, SymmetryBreakingChainSpec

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
    except FileNotFoundError as exc:
        cert = VerificationCertificate(
            target_hash=spec.canonical_hash,
            verifier_engine="GAP_SLA_CHAIN",
            verdict="UNDECIDED",
            checked_axioms=[],
            proof_or_log_hash=hashlib.sha256(
                f"chain_missing_bin:{spec.canonical_hash}:{s_idx}:{gap_binary}".encode()
            ).hexdigest(),
            counterexample_witness={
                "violation": "GAP_BINARY_NOT_FOUND",
                "step": step.step_name,
                "error_type": type(exc).__name__,
                "detail": str(exc),
            },
        )
        return None, cert, True
    except (RuntimeError, json.JSONDecodeError) as exc:
        err_msg = str(exc)
        if "SLA package" in err_msg:
            violation = "GAP_SLA_PACKAGE_MISSING"
        elif err_msg.startswith("GAP_SLA_SCRIPT_ERROR:"):
            violation = "GAP_SLA_STEP_SCRIPT_ERROR"
        else:
            violation = "GAP_SLA_STEP_EXECUTION_ERROR"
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
    except ValueError as exc:
        failures.append({
            "step": step.step_name,
            "violation": "INVALID_CHAIN_STEP_SPEC",
            "error": str(exc),
        })
        return None, None, True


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
    if (
        step_res.subgroup_semisimple_type_raw == ""
        and not step_res.child_simple_factors
        and step_res.child_u1_dim > 0
    ):
        got_simple: tuple[str, ...] = ()
    else:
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
