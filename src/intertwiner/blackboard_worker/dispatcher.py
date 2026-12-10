from __future__ import annotations

import hashlib
import logging
import shutil
import threading
import time
from collections.abc import Sequence
from typing import Any

from pydantic import ValidationError

# --- Local 9-module mathematical-physics stack ---
from intertwiner.blackboard_ast import ExprAST, canonicalize_ast
from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
from intertwiner.gap_sla_branching import CosetAlgebraicSpec, verify_coset_branching_and_anomalies
from intertwiner.gap_sla_chain import (
    SymmetryBreakingChainSpec,
    verify_symmetry_breaking_chain,
)
from intertwiner.rg_beta_generator import build_rg_system_from_stage

from .bridge_gates import _BridgeAndComplexGateMixin
from .dynamical_gates import _DynamicalInvariantMixin
from .models import (
    ArtifactKind,
    GateEvaluationResult,
    IndexedExpr,
    _safe_json_sha256,
)

logger = logging.getLogger(__name__)

# =============================================================================
# 2. Verification-Gate Dispatcher (Orchestrates All 9 Physics Modules)
# =============================================================================


class VerificationGateDispatcher(_DynamicalInvariantMixin, _BridgeAndComplexGateMixin):
    """
    Pure, stateless mathematical verification router.
    Takes an artifact record + optional parent artifact payloads and runs the
    exact verification suite from the 9-module local physics stack.
    """
    def __init__(
        self,
        *,
        gap_binary: str = "gap",
        gap_timeout_sec: float = 45.0,
        drift_tol: float = 1e-6,
        enable_spinor_screen: bool = True,
    ) -> None:
        self.gap_binary = gap_binary
        self.gap_timeout_sec = gap_timeout_sec
        self.drift_tol = drift_tol
        self.enable_spinor_screen = enable_spinor_screen
        self._has_gap = shutil.which(gap_binary) is not None
        self._spin10_basis: Spin10YukawaBasis | None = None
        self._spin10_lock = threading.Lock()

    def _get_spin10_basis(self) -> Spin10YukawaBasis:
        if self._spin10_basis is None:
            with self._spin10_lock:
                if self._spin10_basis is None:
                    self._spin10_basis = Spin10YukawaBasis()
        return self._spin10_basis

    def evaluate(
        self,
        *,
        canonical_hash: str,
        artifact_kind: ArtifactKind,
        payload: dict[str, Any],
        parents: Sequence[dict[str, Any]] = (),
        precision_floor: float | None = None,
    ) -> GateEvaluationResult:
        t0 = time.perf_counter()

        if artifact_kind == "ALGEBRAIC_SPEC":
            res = self._verify_algebraic_spec(canonical_hash, payload)
        elif artifact_kind == "SYMMETRY_CHAIN":
            res = self._verify_symmetry_chain(canonical_hash, payload)
        elif artifact_kind == "DISCRETE_COMPLEX":
            res = self._verify_discrete_complex(canonical_hash, payload)
        elif artifact_kind == "DYNAMICAL_INVARIANT":
            res = self._verify_dynamical_invariant(
                canonical_hash, payload, parents=parents, precision_floor=precision_floor
            )
        elif artifact_kind == "BRIDGE_MORPHISM":
            res = self._verify_bridge_morphism(canonical_hash, payload, parents=parents)
        else:
            raise ValueError(f"Unsupported artifact_kind: {artifact_kind}")

        elapsed = int((time.perf_counter() - t0) * 1000)
        return GateEvaluationResult(
            target_hash=res.target_hash,
            verifier_engine=res.verifier_engine,
            verdict=res.verdict,
            granted_state=res.granted_state,
            checked_axioms=res.checked_axioms,
            proof_or_log_hash=res.proof_or_log_hash,
            counterexample_witness=res.counterexample_witness,
            elapsed_ms=elapsed,
            derived_exprs=res.derived_exprs,
        )

    # -------------------------------------------------------------------------
    # Gate 1: ALGEBRAIC_SPEC -> gap_sla_branching.py + blackboard_ast.py
    # -------------------------------------------------------------------------
    @staticmethod
    def _validate_declared_anomalies_and_invariants(payload: dict[str, Any]) -> list[dict[str, Any]]:
        """Validate declared anomaly fields (present, well-formed, zero) and canonicalize invariant_basis ASTs."""
        failures: list[dict[str, Any]] = []
        for field_name in ("anomaly_cubic_gauge", "anomaly_mixed_grav"):
            if field_name not in payload or not isinstance(payload[field_name], dict):
                failures.append({"violation": f"MISSING_{field_name.upper()}"})
                continue
            val = payload[field_name]
            p_val = val.get("p")
            q_val = val.get("q")
            if (
                not isinstance(p_val, int)
                or isinstance(p_val, bool)
                or not isinstance(q_val, int)
                or isinstance(q_val, bool)
                or q_val == 0
            ):
                failures.append({"violation": f"MALFORMED_{field_name.upper()}", "value": val})
            elif p_val != 0:
                failures.append({"violation": f"NONZERO_{field_name.upper()}", "value": val})

        if "witten_su2_parity" not in payload:
            failures.append({"violation": "MISSING_WITTEN_SU2_PARITY"})
        else:
            w_val = payload["witten_su2_parity"]
            if not isinstance(w_val, int) or isinstance(w_val, bool):
                failures.append({"violation": "MALFORMED_WITTEN_SU2_PARITY", "value": w_val})
            elif w_val != 0:
                failures.append({"violation": "NONZERO_WITTEN_SU2_PARITY", "value": w_val})

        inv_basis = payload.get("invariant_basis", [])
        if not isinstance(inv_basis, list):
            failures.append({"violation": "INVALID_INVARIANT_BASIS", "error": "invariant_basis must be a list"})
        else:
            for idx, poly in enumerate(inv_basis):
                if not isinstance(poly, dict) or "expr" not in poly:
                    failures.append({"violation": "INVALID_INVARIANT_AST", "index": idx, "error": "Missing expr"})
                    continue
                try:
                    canonicalize_ast(ExprAST.model_validate(poly["expr"]), make_monic=True)
                except (ValidationError, ValueError, TypeError, KeyError) as exc:
                    failures.append(
                        {"violation": "INVALID_INVARIANT_AST", "label": poly.get("label"), "error": str(exc)}
                    )
        return failures

    def _verify_algebraic_spec(
        self, target_hash: str, payload: dict[str, Any]
    ) -> GateEvaluationResult:
        # Check whether this AlgebraicSpec carries a coset embedding for GAP SLA
        if "embedding" in payload and payload.get("subgroup_cartan"):
            missing_anom = [
                k
                for k in ("anomaly_cubic_gauge", "anomaly_mixed_grav", "witten_su2_parity")
                if k not in payload
            ]
            if missing_anom:
                witness: dict[str, Any] = {
                    "violation": "MISSING_DECLARED_ANOMALY_FIELDS",
                    "missing_fields": missing_anom,
                }
                return GateEvaluationResult(
                    target_hash=target_hash,
                    verifier_engine="GAP_SLA",
                    verdict="FAIL",
                    granted_state=None,
                    checked_axioms=["ALGEBRAIC_SPEC_SCHEMA"],
                    proof_or_log_hash=_safe_json_sha256(witness),
                    counterexample_witness=witness,
                    elapsed_ms=0,
                )
            coset_pre_failures = self._validate_declared_anomalies_and_invariants(payload)
            if coset_pre_failures:
                witness_pre = {
                    "violation": coset_pre_failures[0]["violation"],
                    "failures": coset_pre_failures,
                }
                return GateEvaluationResult(
                    target_hash=target_hash,
                    verifier_engine="GAP_SLA",
                    verdict="FAIL",
                    granted_state=None,
                    checked_axioms=["AST_CANONICALIZATION", "ANOMALY_FIELDS_PRESENT_AND_ZERO"],
                    proof_or_log_hash=_safe_json_sha256(witness_pre),
                    counterexample_witness=witness_pre,
                    elapsed_ms=0,
                )
            try:
                spec = CosetAlgebraicSpec.model_validate({**payload, "canonical_hash": target_hash})
            except (ValidationError, ValueError, TypeError) as exc:
                witness = {"violation": "INVALID_ALGEBRAIC_SPEC", "error": str(exc)}
                return GateEvaluationResult(
                    target_hash=target_hash,
                    verifier_engine="GAP_SLA",
                    verdict="FAIL",
                    granted_state=None,
                    checked_axioms=["ALGEBRAIC_SPEC_SCHEMA"],
                    proof_or_log_hash=_safe_json_sha256(witness),
                    counterexample_witness=witness,
                    elapsed_ms=0,
                )
            if not self._has_gap:
                return GateEvaluationResult(
                    target_hash=target_hash,
                    verifier_engine="GAP_SLA",
                    verdict="UNDECIDED",
                    granted_state=None,
                    checked_axioms=["GAP_BINARY_AVAILABLE"],
                    proof_or_log_hash=hashlib.sha256(b"gap_missing").hexdigest(),
                    counterexample_witness={"violation": "GAP_BINARY_NOT_FOUND"},
                    elapsed_ms=0,
                )
            cert, _, _ = verify_coset_branching_and_anomalies(
                spec, gap_binary=self.gap_binary, timeout_sec=self.gap_timeout_sec
            )
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="GAP_SLA",
                verdict=cert.verdict,
                granted_state="SYMBOLIC_PASS" if cert.verdict == "PASS" else None,
                checked_axioms=cert.checked_axioms,
                proof_or_log_hash=cert.proof_or_log_hash,
                counterexample_witness=cert.counterexample_witness,
                elapsed_ms=0,
            )

        # Standalone AlgebraicSpec without coset embedding: fail closed on missing/malformed
        # anomaly fields and never rubber-stamp self-declared JSON as SYMBOLIC_PASS.
        failures = self._validate_declared_anomalies_and_invariants(payload)

        log_hash = _safe_json_sha256(payload)
        if failures:
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="SYMPY",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=["AST_CANONICALIZATION", "ANOMALY_FIELDS_PRESENT_AND_ZERO"],
                proof_or_log_hash=log_hash,
                counterexample_witness={"violation": failures[0]["violation"], "failures": failures},
                elapsed_ms=0,
            )

        # Without a coset embedding / explicit representation spectrum to verify symbolically,
        # we cannot grant SYMBOLIC_PASS based on self-declared JSON fields alone.
        return GateEvaluationResult(
            target_hash=target_hash,
            verifier_engine="SYMPY",
            verdict="UNDECIDED",
            granted_state=None,
            checked_axioms=["AST_CANONICALIZATION", "ANOMALY_FIELDS_PRESENT_AND_ZERO"],
            proof_or_log_hash=log_hash,
            counterexample_witness={
                "violation": "UNVERIFIED_STANDALONE_ALGEBRAIC_SPEC",
                "reason": "Standalone ALGEBRAIC_SPEC lacks coset embedding or representation spectrum for symbolic verification.",
            },
            elapsed_ms=0,
        )

    # -------------------------------------------------------------------------
    # Gate 2: SYMMETRY_CHAIN -> gap_sla_chain.py + rg_beta_generator.py
    # -------------------------------------------------------------------------
    def _verify_symmetry_chain(
        self, target_hash: str, payload: dict[str, Any]
    ) -> GateEvaluationResult:
        try:
            spec = SymmetryBreakingChainSpec.model_validate({**payload, "canonical_hash": target_hash})
        except (ValidationError, ValueError, TypeError) as exc:
            witness = {"violation": "INVALID_SYMMETRY_CHAIN_SPEC", "error": str(exc)}
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="GAP_SLA_CHAIN",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=["SYMMETRY_CHAIN_SCHEMA"],
                proof_or_log_hash=_safe_json_sha256(witness),
                counterexample_witness=witness,
                elapsed_ms=0,
            )

        if not self._has_gap:
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="GAP_SLA_CHAIN",
                verdict="UNDECIDED",
                granted_state=None,
                checked_axioms=["GAP_BINARY_AVAILABLE"],
                proof_or_log_hash=hashlib.sha256(b"gap_missing").hexdigest(),
                counterexample_witness={"violation": "GAP_BINARY_NOT_FOUND"},
                elapsed_ms=0,
            )

        cert, analysis = verify_symmetry_breaking_chain(
            spec, gap_binary=self.gap_binary, timeout_sec_per_step=self.gap_timeout_sec
        )
        derived_exprs: list[IndexedExpr] = []
        if cert.verdict == "PASS" and analysis is not None and analysis.stages:
            # Automatically synthesize exact 1-loop/2-loop beta ExprASTs for cross-model matching.
            # Guard secondary RG calculation so it cannot crash valid SYMMETRY_CHAIN cert persistence.
            try:
                ir_stage = analysis.stages[-1]
                rg_sys = build_rg_system_from_stage(ir_stage, uv_fermion_spectrum=spec.chiral_spectrum)
                for name in rg_sys.coupling_names:
                    derived_exprs.append(
                        IndexedExpr(
                            expr_hash=rg_sys.beta_hashes_2loop[name],
                            role="beta_2loop",
                            label=f"{ir_stage.step_name}:{name}",
                            is_monic=False,
                            canonical_ast=rg_sys.beta_asts_2loop[name].model_dump(mode="json"),
                        )
                    )
            except (ValueError, TypeError, KeyError, ArithmeticError, RuntimeError) as exc:
                logger.warning(
                    "Secondary RG beta derivation failed for verified SYMMETRY_CHAIN %s: %s",
                    target_hash[:12],
                    exc,
                )

        return GateEvaluationResult(
            target_hash=target_hash,
            verifier_engine="GAP_SLA_CHAIN",
            verdict=cert.verdict,
            granted_state="SYMBOLIC_PASS" if cert.verdict == "PASS" else None,
            checked_axioms=cert.checked_axioms,
            proof_or_log_hash=cert.proof_or_log_hash,
            counterexample_witness=cert.counterexample_witness,
            elapsed_ms=0,
            derived_exprs=tuple(derived_exprs),
        )
