from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from collections.abc import Sequence
from fractions import Fraction
from typing import Any, Literal

from intertwiner.gap_lie_verifier import (
    AlgebraicSpecRef,
    DynamicalSpecRef,
    compute_jacobiator,
    normalize_structure_constants,
    run_gap_lie_analysis,
    verify_structure_constants_against_algebraic_spec,
)
from intertwiner.jet_sindy_poincare import DynamicalInvariantSpec

from .models import (
    GateEvaluationResult,
    VerifierEngine,
    _safe_json_sha256,
)

logger = logging.getLogger(__name__)


class _StructureConstantGateMixin:
    """Structure-constant / Jacobi / GAP Lie subgate for dynamical invariants."""

    gap_binary: str
    gap_timeout_sec: float
    _has_gap: bool

    def _verify_structure_constants_subgate(
        self,
        target_hash: str,
        spec: DynamicalInvariantSpec,
        parents: Sequence[dict[str, Any]],
        axioms: list[str],
    ) -> tuple[
        GateEvaluationResult | None,
        bool,
        VerifierEngine,
        list[str],
        str,
        list[str],
        dict[tuple[int, int, int], Fraction],
    ]:
        assert spec.structure_constants is not None
        sc_passed = False
        sc_engine: VerifierEngine = "SYMPY"
        sc_axioms: list[str] = []
        sc_log_hash = ""
        sc_names: list[str] = []
        sc_tensor: dict[tuple[int, int, int], Fraction] = {}

        def _err(res: GateEvaluationResult) -> tuple[
            GateEvaluationResult | None,
            bool,
            VerifierEngine,
            list[str],
            str,
            list[str],
            dict[tuple[int, int, int], Fraction],
        ]:
            return res, sc_passed, sc_engine, sc_axioms, sc_log_hash, sc_names, sc_tensor

        gen_names = [g.name for g in spec.symmetry_generators] or None
        try:
            names, tensor, antisym_w = normalize_structure_constants(
                spec.structure_constants, generator_names=gen_names
            )
        except (ValueError, KeyError, TypeError) as exc:
            sc_err = {"violation": "INVALID_STRUCTURE_CONSTANTS", "error": str(exc)}
            return _err(GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="SYMPY",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=axioms + ["LIE_ANTISYMMETRY"],
                proof_or_log_hash=_safe_json_sha256(sc_err),
                counterexample_witness=sc_err,
                elapsed_ms=0,
            ))
        if antisym_w is not None:
            return _err(GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="GAP",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=axioms + ["LIE_ANTISYMMETRY"],
                proof_or_log_hash=_safe_json_sha256(antisym_w),
                counterexample_witness=antisym_w,
                elapsed_ms=0,
            ))
        sc_names = names
        sc_tensor = tensor

        # Check if any parent artifact is an AlgebraicSpec to compare Cartan type against
        alg_parent = next((p for p in parents if p.get("artifact_kind") == "ALGEBRAIC_SPEC"), None)
        has_alg_cartan = (
            alg_parent is not None
            and isinstance(alg_parent.get("payload"), dict)
            and "cartan_type" in alg_parent["payload"]
        )
        if self._has_gap and has_alg_cartan:
            assert alg_parent is not None
            alg_p = alg_parent["payload"]
            raw_sig = alg_p.get("clifford_signature", (0, 0, 0))
            sig_tup = (
                (int(raw_sig[0]), int(raw_sig[1]), int(raw_sig[2]))
                if isinstance(raw_sig, (list, tuple)) and len(raw_sig) == 3
                else (0, 0, 0)
            )
            rf_policy: Literal["compact", "lorentzian_clifford"] = (
                "lorentzian_clifford"
                if (sig_tup[0] > 0 and sig_tup[1] > 0 and sig_tup[2] == 0)
                else "compact"
            )
            alg_ref = AlgebraicSpecRef(
                canonical_hash=alg_parent["canonical_hash"],
                clifford_signature=sig_tup,
                cartan_type=alg_p["cartan_type"],
                subgroup_cartan=alg_p.get("subgroup_cartan"),
            )
            dyn_ref = DynamicalSpecRef(
                canonical_hash=target_hash,
                generator_names=names,
                structure_constants=spec.structure_constants,
            )
            cert, _ = verify_structure_constants_against_algebraic_spec(
                dyn_ref,
                alg_ref,
                real_form_policy=rf_policy,
                gap_binary=self.gap_binary,
                timeout_sec=self.gap_timeout_sec,
            )
            if cert.verdict != "PASS":
                return _err(GateEvaluationResult(
                    target_hash=target_hash,
                    verifier_engine="GAP",
                    verdict=cert.verdict,
                    granted_state=None,
                    checked_axioms=axioms + cert.checked_axioms,
                    proof_or_log_hash=cert.proof_or_log_hash,
                    counterexample_witness=cert.counterexample_witness,
                    elapsed_ms=0,
                ))
            sc_passed = True
            sc_engine = "GAP"
            sc_axioms = list(cert.checked_axioms)
            sc_log_hash = cert.proof_or_log_hash
        else:
            # Exact rational Jacobi check in Python even without an AlgebraicSpec parent
            dim = len(names)
            for i in range(1, dim + 1):
                for j in range(i + 1, dim + 1):
                    for k in range(j + 1, dim + 1):
                        jac = compute_jacobiator(tensor, dim, i, j, k)
                        if jac:
                            jac_witness: dict[str, Any] = {
                                "violation": "JACOBI_IDENTITY_FAILED",
                                "failing_generators": [names[i - 1], names[j - 1], names[k - 1]],
                                "jacobiator_nonzero_components": {
                                    names[m - 1]: str(v) for m, v in jac.items()
                                },
                            }
                            return _err(GateEvaluationResult(
                                target_hash=target_hash,
                                verifier_engine="SYMPY",
                                verdict="FAIL",
                                granted_state=None,
                                checked_axioms=axioms + ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY"],
                                proof_or_log_hash=_safe_json_sha256(jac_witness),
                                counterexample_witness=jac_witness,
                                elapsed_ms=0,
                            ))

            if has_alg_cartan and not self._has_gap:
                return _err(GateEvaluationResult(
                    target_hash=target_hash,
                    verifier_engine="GAP",
                    verdict="UNDECIDED",
                    granted_state=None,
                    checked_axioms=axioms + ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY", "GAP_BINARY_AVAILABLE"],
                    proof_or_log_hash=hashlib.sha256(b"gap_missing_cartan").hexdigest(),
                    counterexample_witness={"violation": "GAP_BINARY_NOT_FOUND"},
                    elapsed_ms=0,
                ))

            if self._has_gap:
                try:
                    gap_an = run_gap_lie_analysis(
                        dim, tensor, gap_binary=self.gap_binary, timeout_sec=self.gap_timeout_sec
                    )
                except subprocess.TimeoutExpired:
                    return _err(GateEvaluationResult(
                        target_hash=target_hash,
                        verifier_engine="GAP",
                        verdict="TIMEOUT",
                        granted_state=None,
                        checked_axioms=axioms + ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY"],
                        proof_or_log_hash=hashlib.sha256(
                            f"gap_timeout:{target_hash}:{self.gap_timeout_sec}".encode()
                        ).hexdigest(),
                        counterexample_witness={
                            "violation": "GAP_TIMEOUT",
                            "timeout_sec": self.gap_timeout_sec,
                        },
                        elapsed_ms=0,
                    ))
                except FileNotFoundError as exc:
                    return _err(GateEvaluationResult(
                        target_hash=target_hash,
                        verifier_engine="GAP",
                        verdict="UNDECIDED",
                        granted_state=None,
                        checked_axioms=axioms + ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY"],
                        proof_or_log_hash=hashlib.sha256(
                            f"gap_missing:{target_hash}:{self.gap_binary}".encode()
                        ).hexdigest(),
                        counterexample_witness={
                            "violation": "GAP_BINARY_NOT_FOUND",
                            "error_type": type(exc).__name__,
                            "detail": str(exc),
                        },
                        elapsed_ms=0,
                    ))
                except (RuntimeError, json.JSONDecodeError) as exc:
                    return _err(GateEvaluationResult(
                        target_hash=target_hash,
                        verifier_engine="GAP",
                        verdict="UNDECIDED",
                        granted_state=None,
                        checked_axioms=axioms + ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY"],
                        proof_or_log_hash=hashlib.sha256(
                            f"gap_error:{target_hash}:{exc}".encode()
                        ).hexdigest(),
                        counterexample_witness={
                            "violation": "GAP_EXECUTION_OR_PARSE_ERROR",
                            "error_type": type(exc).__name__,
                            "detail": str(exc),
                        },
                        elapsed_ms=0,
                    ))
                log_hash = hashlib.sha256(gap_an.raw_json.encode("utf-8")).hexdigest()
                if not gap_an.jacobi_ok:
                    gap_jac_witness: dict[str, Any] = {
                        "violation": "JACOBI_IDENTITY_FAILED",
                        "jacobi_counterexample": list(gap_an.jacobi_counterexample)
                        if gap_an.jacobi_counterexample is not None
                        else None,
                    }
                    return _err(GateEvaluationResult(
                        target_hash=target_hash,
                        verifier_engine="GAP",
                        verdict="FAIL",
                        granted_state=None,
                        checked_axioms=axioms + ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY"],
                        proof_or_log_hash=log_hash,
                        counterexample_witness=gap_jac_witness,
                        elapsed_ms=0,
                    ))
                if gap_an.semisimple_type_failed:
                    witness = {
                        "violation": "SEMISIMPLE_TYPE_IDENTIFICATION_FAILED",
                        "semisimple_type_raw": gap_an.semisimple_type_raw,
                    }
                    return _err(GateEvaluationResult(
                        target_hash=target_hash,
                        verifier_engine="GAP",
                        verdict="UNDECIDED",
                        granted_state=None,
                        checked_axioms=axioms + ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY", "KILLING_FORM_SIGNATURE"],
                        proof_or_log_hash=log_hash,
                        counterexample_witness=witness,
                        elapsed_ms=0,
                    ))
                sc_passed = True
                sc_engine = "GAP"
                sc_axioms = ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY", "KILLING_FORM_SIGNATURE"]
                sc_log_hash = log_hash
            else:
                sc_passed = True
                sc_engine = "SYMPY"
                sc_axioms = ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY"]
                # Bind the log hash to the actually-verified structure-constant tensor,
                # not just the target hash, so the certificate attests computed content.
                tensor_fingerprint = _safe_json_sha256(
                    [[list(k), str(v)] for k, v in sorted(sc_tensor.items())]
                )
                sc_log_hash = hashlib.sha256(
                    f"sympy_lie:{target_hash}:{tensor_fingerprint}".encode("ascii")
                ).hexdigest()
        return None, sc_passed, sc_engine, sc_axioms, sc_log_hash, sc_names, sc_tensor

