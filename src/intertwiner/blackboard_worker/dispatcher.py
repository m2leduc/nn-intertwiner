from __future__ import annotations

import hashlib
import logging
import math
import shutil
import threading
import time
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from pydantic import ValidationError

# --- Local 9-module mathematical-physics stack ---
from intertwiner.blackboard_ast import ExactRational, ExprAST, canonicalize_ast
from intertwiner.clifford_bridge_proposer import BridgeMorphism
from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
from intertwiner.equivariant_simplicial_gnn import (
    DiscreteComplexSpec,
    compute_wl_complex_hash,
)
from intertwiner.gap_sla_branching import CosetAlgebraicSpec, verify_coset_branching_and_anomalies
from intertwiner.gap_sla_chain import (
    SymmetryBreakingChainSpec,
    verify_symmetry_breaking_chain,
)
from intertwiner.rg_beta_generator import build_rg_system_from_stage, find_exact_2loop_fixed_points

from .dynamical_gates import _DynamicalInvariantMixin
from .models import (
    ArtifactKind,
    GateEvaluationResult,
    IndexedExpr,
    VerifierEngine,
    _safe_json_sha256,
)

logger = logging.getLogger(__name__)

# =============================================================================
# 2. Verification-Gate Dispatcher (Orchestrates All 9 Physics Modules)
# =============================================================================


class VerificationGateDispatcher(_DynamicalInvariantMixin):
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
        failures: list[dict[str, Any]] = []
        for field_name in ("anomaly_cubic_gauge", "anomaly_mixed_grav"):
            if field_name not in payload or not isinstance(payload[field_name], dict):
                failures.append({"violation": f"MISSING_{field_name.upper()}"})
                continue
            val = payload[field_name]
            p_val = val.get("p")
            q_val = val.get("q")
            if not isinstance(p_val, int) or isinstance(p_val, bool) or not isinstance(q_val, int) or isinstance(q_val, bool) or q_val == 0:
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
                _ = find_exact_2loop_fixed_points(rg_sys)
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

    # -------------------------------------------------------------------------
    # Gate 3: DISCRETE_COMPLEX -> equivariant_simplicial_gnn.py (d1 d2 == 0 & WL)
    # -------------------------------------------------------------------------
    def _verify_discrete_complex(
        self, target_hash: str, payload: dict[str, Any]
    ) -> GateEvaluationResult:
        try:
            spec = DiscreteComplexSpec.model_validate(payload)
        except (ValidationError, ValueError, TypeError) as exc:
            witness = {"violation": "INVALID_DISCRETE_COMPLEX_SPEC", "error": str(exc)}
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="CHAIN_COMPLEX",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=["DISCRETE_COMPLEX_SCHEMA"],
                proof_or_log_hash=_safe_json_sha256(witness),
                counterexample_witness=witness,
                elapsed_ms=0,
            )

        failures: list[dict[str, Any]] = []
        axioms = ["BOUNDARY_SQUARED_ZERO", "WL_CANONICAL_GRAPH_HASH", "RG_TRAJECTORY_FINITE"]

        # 1. Exact chain-complex identity d_{k-1} @ d_k == 0 for every consecutive pair.
        #    Fail closed if boundary_ops is empty or lacks consecutive pairs.
        dims = sorted(spec.boundary_ops.keys())
        checked_pairs = 0
        for k in dims:
            if (k - 1) in spec.boundary_ops:
                checked_pairs += 1
                d_prev = spec.boundary_ops[k - 1]
                d_cur = spec.boundary_ops[k]
                try:
                    is_zero = d_prev.matmul_is_zero(d_cur)
                except (ValueError, IndexError, TypeError) as exc:
                    failures.append({
                        "violation": "BOUNDARY_OP_INVALID",
                        "dimensions": [k - 1, k],
                        "error": str(exc),
                    })
                    continue
                if not is_zero:
                    failures.append({
                        "violation": "BOUNDARY_SQUARED_NONZERO",
                        "dimensions": [k - 1, k],
                    })
        if checked_pairs == 0:
            failures.append({
                "violation": "MISSING_BOUNDARY_OPS",
                "available_dims": dims,
            })

        # 2. Verify permutation-invariant WL graph hash matches boundary operators (require d1, d2)
        if 1 in spec.boundary_ops and 2 in spec.boundary_ops:
            try:
                recomputed_wl = compute_wl_complex_hash(spec.boundary_ops[1], spec.boundary_ops[2])
            except (ValueError, IndexError, TypeError) as exc:
                failures.append({"violation": "WL_HASH_COMPUTATION_ERROR", "error": str(exc)})
            else:
                if recomputed_wl != spec.canonical_graph_hash:
                    failures.append({
                        "violation": "WL_CANONICAL_HASH_MISMATCH",
                        "declared": spec.canonical_graph_hash,
                        "recomputed": recomputed_wl,
                    })
        else:
            failures.append({
                "violation": "MISSING_WL_BOUNDARY_PAIR",
                "available_dims": dims,
            })

        # 3. Validate RG trajectory finiteness & consistent symbol keys
        if spec.rg_trajectory:
            expected_keys = set(spec.rg_trajectory[0].couplings.keys())
            for idx, sample in enumerate(spec.rg_trajectory):
                if not math.isfinite(sample.scale_log_mu):
                    failures.append({"violation": "RG_NONFINITE_SCALE", "sample_index": idx})
                    break
                if set(sample.couplings.keys()) != expected_keys:
                    failures.append({"violation": "RG_KEY_DRIFT", "sample_index": idx})
                    break
                if not all(math.isfinite(v) for v in sample.couplings.values()):
                    failures.append({"violation": "RG_NONFINITE_COUPLING", "sample_index": idx})
                    break

        log_hash = hashlib.sha256(
            f"complex:{target_hash}:{spec.canonical_graph_hash}".encode("ascii")
        ).hexdigest()

        if failures:
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="CHAIN_COMPLEX",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=axioms,
                proof_or_log_hash=log_hash,
                counterexample_witness={"violation": failures[0]["violation"], "failures": failures},
                elapsed_ms=0,
            )
        return GateEvaluationResult(
            target_hash=target_hash,
            verifier_engine="CHAIN_COMPLEX",
            verdict="PASS",
            granted_state="SYMBOLIC_PASS",
            checked_axioms=axioms,
            proof_or_log_hash=log_hash,
            counterexample_witness=None,
            elapsed_ms=0,
        )

    # -------------------------------------------------------------------------
    # Gate 5: BRIDGE_MORPHISM -> clifford_spinor_bridge.py + clifford_yukawa_higgs.py
    # -------------------------------------------------------------------------
    def _verify_bridge_morphism(
        self,
        target_hash: str,
        payload: dict[str, Any],
        *,
        parents: Sequence[dict[str, Any]] = (),
    ) -> GateEvaluationResult:
        try:
            bridge = BridgeMorphism.model_validate(payload)
        except (ValidationError, ValueError, TypeError) as exc:
            witness = {"violation": "INVALID_BRIDGE_MORPHISM_SPEC", "error": str(exc)}
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="SYMPY",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=["BRIDGE_MORPHISM_SCHEMA"],
                proof_or_log_hash=_safe_json_sha256(witness),
                counterexample_witness=witness,
                elapsed_ms=0,
            )

        failures: list[dict[str, Any]] = []
        axioms = ["BRIDGE_COMMUTING_CHECKS", "BRIDGE_AST_CANONICAL", "BRIDGE_VALIDITY_CONSTRAINTS"]

        # 1. Reject bridges referencing any REFUTED parent artifact
        for p in parents:
            if p.get("epistemic_state") == "REFUTED":
                failures.append({
                    "violation": "REFUTED_ENDPOINT_DEPENDENCY",
                    "endpoint_hash": p["canonical_hash"],
                })

        # 2. Require explicit commuting_checks (mirrors SQL chk_bridge_requires_commuting_checks)
        if not bridge.commuting_checks:
            failures.append({"violation": "MISSING_COMMUTING_CHECKS"})

        # 3. Validate every commuting_check (guard NaN/Inf and negative norms)
        for chk in bridge.commuting_checks:
            norm_ok = math.isfinite(chk.discrepancy_norm) and 0.0 <= chk.discrepancy_norm <= 1e-7
            if (not chk.exact_symbolic_match) or (not norm_ok):
                failures.append({
                    "violation": "COMMUTING_DIAGRAM_DISCREPANCY",
                    "source_op": chk.source_op,
                    "target_op": chk.target_op,
                    "discrepancy_norm": chk.discrepancy_norm
                    if math.isfinite(chk.discrepancy_norm)
                    else str(chk.discrepancy_norm),
                })

        # 4. Canonicalize and validate all symbol_dictionary & validity_constraints ASTs
        rational_vals: dict[str, float] = {}
        for lbl, ast_obj in bridge.symbol_dictionary.items():
            try:
                canon = canonicalize_ast(ast_obj, make_monic=False)
                if canon.op == "rat" and isinstance(canon.value, ExactRational):
                    q_val = canon.value.q
                    if q_val == 0:
                        failures.append({"violation": "ZERO_DENOMINATOR_SYMBOL", "symbol": lbl})
                    else:
                        f_val = float(Fraction(canon.value.p, q_val))
                        if not math.isfinite(f_val):
                            failures.append({"violation": "NONFINITE_SYMBOL_VALUE", "symbol": lbl})
                        else:
                            rational_vals[lbl] = f_val
            except (ValidationError, ValueError, TypeError, OverflowError, RecursionError) as exc:
                failures.append({"violation": "INVALID_BRIDGE_SYMBOL_AST", "symbol": lbl, "error": str(exc)})

        for c_idx, c_ast in enumerate(bridge.validity_constraints):
            try:
                canonicalize_ast(c_ast, make_monic=False)
            except (ValidationError, ValueError, TypeError, RecursionError) as exc:
                failures.append({"violation": "INVALID_VALIDITY_CONSTRAINT_AST", "index": c_idx, "error": str(exc)})

        # 5. Inspect actual payload symbols for Spin(10) / Clifford / Yukawa invariants
        #    (never trigger via naive hash substrings or check only a verifier-local singleton).
        engine: VerifierEngine = "SYMPY"
        spin10_markers = any(
            k.startswith(("Cl_", "Yukawa_", "Spin10_", "Higgs_", "Unbroken_", "U1_Center_"))
            or k in ("unbroken_dim", "u1_center_dim")
            for k in bridge.symbol_dictionary
        )
        if self.enable_spinor_screen and spin10_markers:
            engine = "PYTORCH_SPINOR"
            axioms.append("SPIN10_PAYLOAD_INVARIANT_SCREEN")
            # Validate Spin(10) algebraic bounds on actual payload values
            for dim_key in ("Unbroken_Dim", "Unbroken_Gauge_Dim", "unbroken_dim"):
                if dim_key in rational_vals:
                    v_dim = rational_vals[dim_key]
                    if abs(v_dim - round(v_dim)) > 1e-9:
                        failures.append({
                            "violation": "SPIN10_NON_INTEGER_DIM",
                            "symbol": dim_key,
                            "value": v_dim,
                        })
                    elif not (0.0 <= v_dim <= 45.0):
                        failures.append({
                            "violation": "SPIN10_UNBROKEN_DIM_OUT_OF_RANGE",
                            "symbol": dim_key,
                            "value": v_dim,
                        })
            for u1_key in ("U1_Center_Dim", "u1_center_dim"):
                if u1_key in rational_vals:
                    v_u1 = rational_vals[u1_key]
                    if abs(v_u1 - round(v_u1)) > 1e-9:
                        failures.append({
                            "violation": "SPIN10_NON_INTEGER_DIM",
                            "symbol": u1_key,
                            "value": v_u1,
                        })
                    elif not (0.0 <= v_u1 <= 5.0):
                        failures.append({
                            "violation": "SPIN10_U1_RANK_OUT_OF_RANGE",
                            "symbol": u1_key,
                            "value": v_u1,
                        })
            if "Yukawa_Chi2_Total" in rational_vals and rational_vals["Yukawa_Chi2_Total"] < 0.0:
                failures.append({
                    "violation": "NEGATIVE_YUKAWA_CHI2",
                    "value": rational_vals["Yukawa_Chi2_Total"],
                })
            if "Yukawa_Max_Abs_Coupling" in rational_vals and rational_vals["Yukawa_Max_Abs_Coupling"] < 0.0:
                failures.append({
                    "violation": "NEGATIVE_YUKAWA_COUPLING",
                    "value": rational_vals["Yukawa_Max_Abs_Coupling"],
                })
            basis = self._get_spin10_basis()
            cc_ax = basis.cc.verify_axioms()
            if max(cc_ax.values()) > 1e-12:
                failures.append({"violation": "SPIN10_C_AXIOM_ERROR", "residuals": cc_ax})

        log_hash = _safe_json_sha256(bridge.model_dump(mode="json"))

        if failures:
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine=engine,
                verdict="FAIL",
                granted_state=None,
                checked_axioms=axioms,
                proof_or_log_hash=log_hash,
                counterexample_witness={"violation": failures[0]["violation"], "failures": failures},
                elapsed_ms=0,
            )

        # Bridge commuting_checks are producer-reported unless independently re-proved in
        # Stage-2 Lean 4; grant NUMERICAL_PASS (never rubber-stamp as SYMBOLIC_PASS).
        return GateEvaluationResult(
            target_hash=target_hash,
            verifier_engine=engine,
            verdict="PASS",
            granted_state="NUMERICAL_PASS",
            checked_axioms=axioms,
            proof_or_log_hash=log_hash,
            counterexample_witness=None,
            elapsed_ms=0,
        )
