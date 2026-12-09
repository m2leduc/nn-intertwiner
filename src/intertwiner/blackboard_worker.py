from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import random
import shutil
import signal
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

import sympy as sp
from pydantic import BaseModel, ValidationError

# --- Local 9-module mathematical-physics stack ---
from intertwiner.blackboard_ast import ExactRational, ExprAST, ast_to_sympy, canonicalize_ast, hash_expr_ast
from intertwiner.clifford_bridge_proposer import BridgeMorphism
from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis, analyze_higgs_breaking_pattern
from intertwiner.equivariant_simplicial_gnn import (
    DiscreteComplexSpec,
    compute_wl_complex_hash,
)
from intertwiner.gap_lie_verifier import (
    AlgebraicSpecRef,
    DynamicalSpecRef,
    compute_jacobiator,
    normalize_structure_constants,
    run_gap_lie_analysis,
    verify_structure_constants_against_algebraic_spec,
)
from intertwiner.gap_sla_branching import CosetAlgebraicSpec, verify_coset_branching_and_anomalies
from intertwiner.gap_sla_chain import (
    SymmetryBreakingChainSpec,
    verify_symmetry_breaking_chain,
)
from intertwiner.jet_sindy_poincare import DynamicalInvariantSpec
from intertwiner.rg_beta_generator import build_rg_system_from_stage, find_exact_2loop_fixed_points

logger = logging.getLogger(__name__)

# Optional PostgreSQL driver (allows offline dry-run self-test without psycopg installed)
psycopg: Any
dict_row: Any
Jsonb: Any
try:
    import psycopg as _psycopg
    from psycopg.rows import dict_row as _dict_row
    from psycopg.types.json import Jsonb as _Jsonb

    psycopg = _psycopg
    dict_row = _dict_row
    Jsonb = _Jsonb
except ImportError:
    psycopg = None
    dict_row = None
    Jsonb = None

ArtifactKind = Literal[
    "ALGEBRAIC_SPEC",
    "SYMMETRY_CHAIN",
    "DISCRETE_COMPLEX",
    "DYNAMICAL_INVARIANT",
    "BRIDGE_MORPHISM",
]
EpistemicState = Literal[
    "CONJECTURED", "NUMERICAL_PASS", "SYMBOLIC_PASS", "FORMALLY_PROVEN", "REFUTED"
]
VerifierEngine = Literal[
    "SYMPY",
    "GAP",
    "GAP_SLA",
    "GAP_SLA_CHAIN",
    "CHAIN_COMPLEX",
    "FP64_INTEGRATOR",
    "PYTORCH_SPINOR",
    "STIM_OOD",
    "LEAN4",
]
Verdict = Literal["PASS", "FAIL", "TIMEOUT", "UNDECIDED"]

# =============================================================================
# 1. Canonical Hashing & Embedded ExprAST Extraction
# =============================================================================

@dataclass(frozen=True)
class IndexedExpr:
    expr_hash: str
    role: str
    label: str
    is_monic: bool
    canonical_ast: dict[str, Any]

@dataclass(frozen=True)
class GateEvaluationResult:
    target_hash: str
    verifier_engine: VerifierEngine
    verdict: Verdict
    granted_state: EpistemicState | None
    checked_axioms: list[str]
    proof_or_log_hash: str
    counterexample_witness: dict[str, Any] | None
    elapsed_ms: int
    derived_exprs: tuple[IndexedExpr, ...] = ()

def canonical_payload_hash(artifact_kind: ArtifactKind, payload: dict[str, Any]) -> str:
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(f"bb:v1:{artifact_kind}:".encode("ascii") + raw).hexdigest()

def _sanitize_for_hash(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else f"nonfinite:{obj}"
    if isinstance(obj, dict):
        return {k: _sanitize_for_hash(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_hash(v) for v in obj]
    return obj

def _safe_json_sha256(obj: Any) -> str:
    raw = json.dumps(_sanitize_for_hash(obj), sort_keys=True, default=str, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

_MAX_STAGE1_AST_NODES = 4096

def _ast_node_count(node: ExprAST) -> int:
    return 1 + sum(_ast_node_count(a) for a in node.args)

def _is_sympy_zero(expr: sp.Basic) -> bool:
    """Fast exact zero check for polynomial/Laurent SymPy expressions without heuristic hangs."""
    expanded = sp.expand(expr)
    if expanded == 0:
        return True
    try:
        if sp.cancel(expanded) == 0:
            return True
    except Exception:
        return bool(sp.simplify(expanded) == 0)
    return False

def extract_indexed_exprs(
    artifact_kind: ArtifactKind, payload: dict[str, Any]
) -> list[IndexedExpr]:
    """Canonicalize and extract every ExprAST embedded inside a blackboard payload."""
    out: list[IndexedExpr] = []

    def _add(raw_expr: Any, role: str, label: str, make_monic: bool) -> None:
        ast_obj = ExprAST.model_validate(raw_expr)
        canon, digest = hash_expr_ast(ast_obj, make_monic=make_monic)
        out.append(
            IndexedExpr(
                expr_hash=digest,
                role=role,
                label=label,
                is_monic=make_monic,
                canonical_ast=canon.model_dump(mode="json"),
            )
        )

    if artifact_kind == "ALGEBRAIC_SPEC":
        for poly in payload.get("invariant_basis", []):
            _add(poly["expr"], "invariant_poly", poly.get("label", "poly"), make_monic=True)

    elif artifact_kind == "DYNAMICAL_INVARIANT":
        for idx, inv in enumerate(payload.get("conserved_invariants", [])):
            _add(inv["expr"], "conserved_invariant", f"inv_{idx}", make_monic=True)

    elif artifact_kind == "BRIDGE_MORPHISM":
        for sym_lbl, raw_ast in payload.get("symbol_dictionary", {}).items():
            # Keep exact rational scale for dictionaries, monic for Casimir/Pfaffian invariants
            is_inv = sym_lbl.startswith(("Cl_Casimir", "Cl_Pf4"))
            _add(raw_ast, "bridge_symbol", sym_lbl, make_monic=is_inv)

    return out

# =============================================================================
# 2. Verification-Gate Dispatcher (Orchestrates All 9 Physics Modules)
# =============================================================================

class VerificationGateDispatcher:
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
            except Exception as exc:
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
    # Gate 4: DYNAMICAL_INVARIANT -> jet_sindy_poincare.py + gap_lie_verifier.py
    # -------------------------------------------------------------------------
    def _verify_dynamical_invariant(
        self,
        target_hash: str,
        payload: dict[str, Any],
        *,
        parents: Sequence[dict[str, Any]] = (),
        precision_floor: float | None = None,
    ) -> GateEvaluationResult:
        try:
            spec = DynamicalInvariantSpec.model_validate(payload)
        except (ValidationError, ValueError, TypeError) as exc:
            witness = {"violation": "INVALID_DYNAMICAL_INVARIANT_SPEC", "error": str(exc)}
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="SYMPY",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=["DYNAMICAL_INVARIANT_SCHEMA"],
                proof_or_log_hash=_safe_json_sha256(witness),
                counterexample_witness=witness,
                elapsed_ms=0,
            )

        drift_limit = precision_floor if precision_floor is not None else self.drift_tol
        failures: list[dict[str, Any]] = []
        axioms = ["INVARIANT_AST_CANONICAL"]

        if not spec.conserved_invariants and not spec.structure_constants and not spec.symmetry_generators:
            empty_witness: dict[str, Any] = {"violation": "EMPTY_DYNAMICAL_INVARIANT"}
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="SYMPY",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=axioms,
                proof_or_log_hash=_safe_json_sha256(empty_witness),
                counterexample_witness=empty_witness,
                elapsed_ms=0,
            )

        # 1. Check conserved invariant drift bounds & AST validity
        for idx, inv in enumerate(spec.conserved_invariants):
            if (
                not math.isfinite(inv.max_drift_dh_dt)
                or inv.max_drift_dh_dt < 0.0
                or inv.max_drift_dh_dt > drift_limit
            ):
                failures.append({
                    "violation": "INVARIANT_DRIFT_EXCEEDED",
                    "invariant_index": idx,
                    "max_drift_dh_dt": inv.max_drift_dh_dt if math.isfinite(inv.max_drift_dh_dt) else str(inv.max_drift_dh_dt),
                    "limit": drift_limit,
                })
            try:
                canonicalize_ast(inv.expr, make_monic=True)
            except (ValidationError, ValueError, TypeError, RecursionError) as exc:
                failures.append({
                    "violation": "INVALID_INVARIANT_AST",
                    "invariant_index": idx,
                    "error": str(exc),
                })

        if failures:
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="SYMPY",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=axioms + ["INVARIANT_DRIFT_BOUND"],
                proof_or_log_hash=_safe_json_sha256(failures),
                counterexample_witness={"violation": failures[0]["violation"], "failures": failures},
                elapsed_ms=0,
            )

        # 2. If emergent structure_constants exist, gate via exact Jacobi + GAP Lie verifier!
        #    Never early-return PASS if conserved_invariants are also present (verify Step 3 too).
        sc_passed = False
        sc_engine: VerifierEngine = "SYMPY"
        sc_axioms: list[str] = []
        sc_log_hash = ""
        sc_names: list[str] = []
        sc_tensor: dict[tuple[int, int, int], Fraction] = {}
        if spec.structure_constants:
            gen_names = [g.name for g in spec.symmetry_generators] or None
            try:
                names, tensor, antisym_w = normalize_structure_constants(
                    spec.structure_constants, generator_names=gen_names
                )
            except (ValueError, KeyError, TypeError) as exc:
                sc_err = {"violation": "INVALID_STRUCTURE_CONSTANTS", "error": str(exc)}
                return GateEvaluationResult(
                    target_hash=target_hash,
                    verifier_engine="SYMPY",
                    verdict="FAIL",
                    granted_state=None,
                    checked_axioms=axioms + ["LIE_ANTISYMMETRY"],
                    proof_or_log_hash=_safe_json_sha256(sc_err),
                    counterexample_witness=sc_err,
                    elapsed_ms=0,
                )
            if antisym_w is not None:
                return GateEvaluationResult(
                    target_hash=target_hash,
                    verifier_engine="GAP",
                    verdict="FAIL",
                    granted_state=None,
                    checked_axioms=axioms + ["LIE_ANTISYMMETRY"],
                    proof_or_log_hash=_safe_json_sha256(antisym_w),
                    counterexample_witness=antisym_w,
                    elapsed_ms=0,
                )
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
                    return GateEvaluationResult(
                        target_hash=target_hash,
                        verifier_engine="GAP",
                        verdict=cert.verdict,
                        granted_state=None,
                        checked_axioms=axioms + cert.checked_axioms,
                        proof_or_log_hash=cert.proof_or_log_hash,
                        counterexample_witness=cert.counterexample_witness,
                        elapsed_ms=0,
                    )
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
                                return GateEvaluationResult(
                                    target_hash=target_hash,
                                    verifier_engine="SYMPY",
                                    verdict="FAIL",
                                    granted_state=None,
                                    checked_axioms=axioms + ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY"],
                                    proof_or_log_hash=_safe_json_sha256(jac_witness),
                                    counterexample_witness=jac_witness,
                                    elapsed_ms=0,
                                )

                if has_alg_cartan and not self._has_gap:
                    return GateEvaluationResult(
                        target_hash=target_hash,
                        verifier_engine="GAP",
                        verdict="UNDECIDED",
                        granted_state=None,
                        checked_axioms=axioms + ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY", "GAP_BINARY_AVAILABLE"],
                        proof_or_log_hash=hashlib.sha256(b"gap_missing_cartan").hexdigest(),
                        counterexample_witness={"violation": "GAP_BINARY_NOT_FOUND"},
                        elapsed_ms=0,
                    )

                if self._has_gap:
                    gap_an = run_gap_lie_analysis(
                        dim, tensor, gap_binary=self.gap_binary, timeout_sec=self.gap_timeout_sec
                    )
                    log_hash = hashlib.sha256(gap_an.raw_json.encode("utf-8")).hexdigest()
                    if not gap_an.jacobi_ok:
                        gap_jac_witness: dict[str, Any] = {
                            "violation": "JACOBI_IDENTITY_FAILED",
                            "jacobi_counterexample": list(gap_an.jacobi_counterexample)
                            if gap_an.jacobi_counterexample is not None
                            else None,
                        }
                        return GateEvaluationResult(
                            target_hash=target_hash,
                            verifier_engine="GAP",
                            verdict="FAIL",
                            granted_state=None,
                            checked_axioms=axioms + ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY"],
                            proof_or_log_hash=log_hash,
                            counterexample_witness=gap_jac_witness,
                            elapsed_ms=0,
                        )
                    if gap_an.semisimple_type_failed:
                        witness = {
                            "violation": "SEMISIMPLE_TYPE_IDENTIFICATION_FAILED",
                            "semisimple_type_raw": gap_an.semisimple_type_raw,
                        }
                        return GateEvaluationResult(
                            target_hash=target_hash,
                            verifier_engine="GAP",
                            verdict="UNDECIDED",
                            granted_state=None,
                            checked_axioms=axioms + ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY", "KILLING_FORM_SIGNATURE"],
                            proof_or_log_hash=log_hash,
                            counterexample_witness=witness,
                            elapsed_ms=0,
                        )
                    sc_passed = True
                    sc_engine = "GAP"
                    sc_axioms = ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY", "KILLING_FORM_SIGNATURE"]
                    sc_log_hash = log_hash
                else:
                    sc_passed = True
                    sc_engine = "SYMPY"
                    sc_axioms = ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY"]
                    sc_log_hash = hashlib.sha256(f"sympy_lie:{target_hash}".encode("ascii")).hexdigest()

            if not spec.conserved_invariants and not spec.symmetry_generators:
                return GateEvaluationResult(
                    target_hash=target_hash,
                    verifier_engine=sc_engine,
                    verdict="PASS",
                    granted_state="SYMBOLIC_PASS",
                    checked_axioms=axioms + sc_axioms,
                    proof_or_log_hash=sc_log_hash,
                    counterexample_witness=None,
                    elapsed_ms=0,
                )

        # 3. Verify conserved_invariants & symmetry_generators against vector_field_ast
        base_axioms = axioms + sc_axioms
        if spec.vector_field_ast:
            try:
                for vf_k, vf_node in spec.vector_field_ast.items():
                    if _ast_node_count(vf_node) > _MAX_STAGE1_AST_NODES:
                        failures.append({
                            "violation": "AST_COMPLEXITY_EXCEEDED",
                            "field": f"vector_field_ast[{vf_k!r}]",
                        })
                vf_sym: dict[sp.Symbol, sp.Expr] = {
                    sp.Symbol(k): ast_to_sympy(v) for k, v in spec.vector_field_ast.items()
                }
                declared_sym_set = set(vf_sym.keys())
                declared_name_set = set(spec.vector_field_ast.keys())
                for vf_s, f_expr in vf_sym.items():
                    vf_unknown = f_expr.free_symbols - declared_sym_set
                    if vf_unknown:
                        failures.append({
                            "violation": "UNDECLARED_VECTOR_FIELD_SYMBOL",
                            "component": vf_s.name,
                            "undeclared_symbols": sorted(s.name for s in vf_unknown),
                        })
                if not failures and not any(not _is_sympy_zero(f_expr) for f_expr in vf_sym.values()):
                    failures.append({"violation": "TRIVIAL_ZERO_VECTOR_FIELD"})

                all_exact_zero = True
                max_probe_drift = 0.0
                sym_list = sorted(vf_sym.keys(), key=lambda s: s.name)
                rng_probe = random.Random(20260101)
                probe_pts = [
                    {s: rng_probe.uniform(0.25, 1.85) for s in sym_list}
                    for _ in range(8)
                ]

                def _probe_rel_drift(
                    resid_expr: sp.Basic,
                    scale_terms: Sequence[sp.Basic],
                    fallback_expr: sp.Basic | None,
                    nonfinite_code: str,
                    meta: dict[str, Any],
                ) -> None:
                    nonlocal max_probe_drift
                    for pt in probe_pts:
                        val = complex(resid_expr.evalf(subs=pt))
                        if not (math.isfinite(val.real) and math.isfinite(val.imag)):
                            failures.append({"violation": nonfinite_code, **meta})
                            return
                        term_scale = 0.0
                        for t_expr in scale_terms:
                            t_val = complex(t_expr.evalf(subs=pt))
                            if math.isfinite(t_val.real) and math.isfinite(t_val.imag):
                                term_scale += abs(t_val)
                        if term_scale <= 1e-30:
                            if fallback_expr is not None:
                                fb_val = complex(fallback_expr.evalf(subs=pt))
                                term_scale = (
                                    max(1.0, abs(fb_val))
                                    if (math.isfinite(fb_val.real) and math.isfinite(fb_val.imag))
                                    else 1.0
                                )
                            else:
                                term_scale = 1.0
                        max_probe_drift = max(max_probe_drift, abs(val) / term_scale)

                for idx, inv in enumerate(spec.conserved_invariants):
                    if _ast_node_count(inv.expr) > _MAX_STAGE1_AST_NODES:
                        failures.append({"violation": "AST_COMPLEXITY_EXCEEDED", "invariant_index": idx})
                        continue
                    h_expr = ast_to_sympy(inv.expr)
                    unknown_syms = h_expr.free_symbols - declared_sym_set
                    if unknown_syms:
                        failures.append({
                            "violation": "UNDECLARED_INVARIANT_SYMBOL",
                            "invariant_index": idx,
                            "undeclared_symbols": sorted(s.name for s in unknown_syms),
                        })
                        continue
                    partials = {sym_var: sp.diff(h_expr, sym_var) for sym_var in vf_sym}
                    if not any(not _is_sympy_zero(d_expr) for d_expr in partials.values()):
                        failures.append({
                            "violation": "TRIVIAL_CONSTANT_INVARIANT",
                            "invariant_index": idx,
                        })
                        continue
                    term_list = [partials[sym_var] * f_expr for sym_var, f_expr in vf_sym.items()]
                    lie_deriv = sp.Add(*term_list) if term_list else sp.Integer(0)
                    if not _is_sympy_zero(lie_deriv):
                        all_exact_zero = False
                        _probe_rel_drift(
                            sp.expand(lie_deriv),
                            term_list,
                            h_expr,
                            "LIE_DERIVATIVE_NONFINITE",
                            {"invariant_index": idx},
                        )

                # Validate symmetry generators [L_a, F] = 0 and optional [L_a, L_b] = f^c_{ab} L_c
                compiled_sym_vfs: list[tuple[str, dict[sp.Symbol, sp.Expr]]] = []
                if spec.symmetry_generators and not failures:
                    vf_jac = {
                        s_out: {s_in: sp.diff(vf_sym[s_out], s_in) for s_in in sym_list}
                        for s_out in sym_list
                    }
                    for g_idx, gen in enumerate(spec.symmetry_generators):
                        if not math.isfinite(gen.commutator_residual_inf) or gen.commutator_residual_inf < 0.0:
                            failures.append({
                                "violation": "INVALID_SYMMETRY_RESIDUAL",
                                "generator": gen.name,
                            })
                            continue
                        bad_keys = set(gen.vector_field_ast.keys()) - declared_name_set
                        if bad_keys:
                            failures.append({
                                "violation": "UNDECLARED_SYMMETRY_SYMBOL",
                                "generator": gen.name,
                                "undeclared_symbols": sorted(bad_keys),
                            })
                            continue
                        g_sym: dict[sp.Symbol, sp.Expr] = {}
                        gen_bad = False
                        for s_var in sym_list:
                            raw_g = gen.vector_field_ast.get(s_var.name)
                            if raw_g is None:
                                g_sym[s_var] = sp.Integer(0)
                                continue
                            if _ast_node_count(raw_g) > _MAX_STAGE1_AST_NODES:
                                failures.append({
                                    "violation": "AST_COMPLEXITY_EXCEEDED",
                                    "generator": gen.name,
                                })
                                gen_bad = True
                                break
                            expr_g = ast_to_sympy(raw_g)
                            unk_g = expr_g.free_symbols - declared_sym_set
                            if unk_g:
                                failures.append({
                                    "violation": "UNDECLARED_SYMMETRY_SYMBOL",
                                    "generator": gen.name,
                                    "undeclared_symbols": sorted(s.name for s in unk_g),
                                })
                                gen_bad = True
                                break
                            g_sym[s_var] = expr_g
                        if gen_bad:
                            continue
                        if not any(not _is_sympy_zero(g_expr) for g_expr in g_sym.values()):
                            failures.append({
                                "violation": "TRIVIAL_ZERO_SYMMETRY_GENERATOR",
                                "generator": gen.name,
                            })
                            continue
                        compiled_sym_vfs.append((gen.name, g_sym))
                        for s_out in sym_list:
                            c_terms = [
                                *(g_sym[s_k] * vf_jac[s_out][s_k] for s_k in sym_list),
                                *(-vf_sym[s_k] * sp.diff(g_sym[s_out], s_k) for s_k in sym_list),
                            ]
                            comm_j = sp.Add(*c_terms) if c_terms else sp.Integer(0)
                            if not _is_sympy_zero(comm_j):
                                all_exact_zero = False
                                _probe_rel_drift(
                                    sp.expand(comm_j),
                                    c_terms,
                                    None,
                                    "SYMMETRY_COMMUTATOR_NONFINITE",
                                    {"generator": gen.name, "component": s_out.name, "generator_index": g_idx},
                                )

                    if sc_passed and sc_tensor and not failures and len(compiled_sym_vfs) == len(sc_names):
                        for a in range(len(compiled_sym_vfs)):
                            name_a, vf_a = compiled_sym_vfs[a]
                            for b in range(a + 1, len(compiled_sym_vfs)):
                                name_b, vf_b = compiled_sym_vfs[b]
                                for s_out in sym_list:
                                    lhs_terms = [
                                        *(vf_a[s_k] * sp.diff(vf_b[s_out], s_k) for s_k in sym_list),
                                        *(-vf_b[s_k] * sp.diff(vf_a[s_out], s_k) for s_k in sym_list),
                                    ]
                                    rhs_terms = [
                                        -sp.Rational(sc_tensor[(a + 1, b + 1, c + 1)].numerator, sc_tensor[(a + 1, b + 1, c + 1)].denominator)
                                        * compiled_sym_vfs[c][1][s_out]
                                        for c in range(len(compiled_sym_vfs))
                                        if (a + 1, b + 1, c + 1) in sc_tensor
                                    ]
                                    all_t = lhs_terms + rhs_terms
                                    diff_ab = sp.Add(*all_t) if all_t else sp.Integer(0)
                                    if not _is_sympy_zero(diff_ab):
                                        all_exact_zero = False
                                        _probe_rel_drift(
                                            sp.expand(diff_ab),
                                            all_t,
                                            None,
                                            "LIE_CLOSURE_NONFINITE",
                                            {"generators": [name_a, name_b], "component": s_out.name},
                                        )
                if failures:
                    return GateEvaluationResult(
                        target_hash=target_hash,
                        verifier_engine="SYMPY",
                        verdict="FAIL",
                        granted_state=None,
                        checked_axioms=base_axioms + ["SYMBOLIC_LIE_DERIVATIVE"],
                        proof_or_log_hash=_safe_json_sha256(failures),
                        counterexample_witness={"violation": failures[0]["violation"], "failures": failures},
                        elapsed_ms=0,
                    )
                if all_exact_zero:
                    return GateEvaluationResult(
                        target_hash=target_hash,
                        verifier_engine=sc_engine if (sc_passed and sc_engine == "GAP") else "SYMPY",
                        verdict="PASS",
                        granted_state="SYMBOLIC_PASS",
                        checked_axioms=base_axioms + ["SYMBOLIC_LIE_DERIVATIVE_ZERO"],
                        proof_or_log_hash=hashlib.sha256(f"sympy_lie_zero:{target_hash}:{sc_log_hash}".encode("ascii")).hexdigest(),
                        counterexample_witness=None,
                        elapsed_ms=0,
                    )
                if max_probe_drift <= drift_limit:
                    return GateEvaluationResult(
                        target_hash=target_hash,
                        verifier_engine="FP64_INTEGRATOR",
                        verdict="PASS",
                        granted_state="NUMERICAL_PASS",
                        checked_axioms=base_axioms + ["NUMERICAL_LIE_DERIVATIVE_BOUND"],
                        proof_or_log_hash=hashlib.sha256(f"num_lie:{target_hash}:{max_probe_drift:.3e}".encode("ascii")).hexdigest(),
                        counterexample_witness=None,
                        elapsed_ms=0,
                    )
                drift_witness: dict[str, Any] = {
                    "violation": "INVARIANT_DRIFT_EXCEEDED",
                    "computed_lie_derivative_norm": max_probe_drift,
                    "limit": drift_limit,
                }
                return GateEvaluationResult(
                    target_hash=target_hash,
                    verifier_engine="FP64_INTEGRATOR",
                    verdict="FAIL",
                    granted_state=None,
                    checked_axioms=base_axioms + ["NUMERICAL_LIE_DERIVATIVE_BOUND"],
                    proof_or_log_hash=_safe_json_sha256(drift_witness),
                    counterexample_witness=drift_witness,
                    elapsed_ms=0,
                )
            except Exception as exc:
                witness = {"violation": "LIE_DERIVATIVE_VERIFICATION_ERROR", "error": str(exc)}
                return GateEvaluationResult(
                    target_hash=target_hash,
                    verifier_engine="SYMPY",
                    verdict="FAIL",
                    granted_state=None,
                    checked_axioms=base_axioms + ["SYMBOLIC_LIE_DERIVATIVE"],
                    proof_or_log_hash=_safe_json_sha256(witness),
                    counterexample_witness=witness,
                    elapsed_ms=0,
                )

        # No structure_constants and no vector_field_ast: never trust self-reported max_drift_dh_dt!
        witness = {
            "violation": "UNVERIFIED_DRIFT_NO_VECTOR_FIELD",
            "reason": "Cannot verify max_drift_dh_dt without vector_field_ast or structure_constants.",
        }
        return GateEvaluationResult(
            target_hash=target_hash,
            verifier_engine="SYMPY",
            verdict="UNDECIDED",
            granted_state=None,
            checked_axioms=base_axioms,
            proof_or_log_hash=_safe_json_sha256(witness),
            counterexample_witness=witness,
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

# =============================================================================
# 3. PostgreSQL Write-Gateway & Async Verification-Gate Worker (psycopg v3)
# =============================================================================

class BlackboardGateway:
    """Thin write-gateway used by Clifford/GATr, GNN, and Jet-Space SINDy producers."""

    def __init__(self, dsn: str) -> None:
        if psycopg is None:
            raise ImportError("Install psycopg v3 (`pip install 'psycopg[binary]'`) to connect to PostgreSQL.")
        self.dsn = dsn

    async def submit_artifact(
        self,
        *,
        artifact_kind: ArtifactKind,
        payload_obj: BaseModel | dict[str, Any],
        producer_module: str,
        model_version: str,
        precision_mode: Literal["bf16", "fp32", "fp64", "exact"],
        ood_regime_tag: str,
        invariance_class: Literal["STRICT_INVARIANT", "EQUIVARIANT_TENSOR", "GAUGE_FIXED_REP"],
        parent_hashes: Sequence[str] = (),
        residual_l2: float | None = None,
        precision_floor: float | None = None,
    ) -> str:
        for fname, fval in (("residual_l2", residual_l2), ("precision_floor", precision_floor)):
            if fval is not None and (not math.isfinite(fval) or fval < 0.0):
                raise ValueError(f"{fname} must be finite and >= 0.0 when provided, got {fval!r}.")
        payload = (
            payload_obj.model_dump(mode="json")
            if isinstance(payload_obj, BaseModel)
            else dict(payload_obj)
        )
        c_hash = canonical_payload_hash(artifact_kind, payload)
        indexed_exprs = (
            []
            if invariance_class == "GAUGE_FIXED_REP"
            else extract_indexed_exprs(artifact_kind, payload)
        )

        async with await psycopg.AsyncConnection.connect(self.dsn) as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO blackboard_artifacts (
                            artifact_id, canonical_hash, artifact_kind, producer_module,
                            model_version, precision_mode, ood_regime_tag, invariance_class,
                            epistemic_state, residual_l2, precision_floor, payload
                        ) VALUES (
                            %s, %s, %s, %s, %s, %s, %s, %s, 'CONJECTURED', %s, %s, %s
                        )
                        ON CONFLICT (canonical_hash) DO NOTHING
                        """,
                        (
                            str(uuid.uuid4()),
                            c_hash,
                            artifact_kind,
                            producer_module,
                            model_version,
                            precision_mode,
                            ood_regime_tag,
                            invariance_class,
                            residual_l2,
                            precision_floor,
                            Jsonb(payload),
                        ),
                    )
                    for p_hash in parent_hashes:
                        await cur.execute(
                            """
                            INSERT INTO artifact_provenance (child_hash, parent_hash)
                            VALUES (%s, %s)
                            ON CONFLICT DO NOTHING
                            """,
                            (c_hash, p_hash),
                        )
                    for expr in indexed_exprs:
                        await cur.execute(
                            """
                            INSERT INTO expr_ast_index (
                                expr_hash, artifact_hash, role, label, is_monic, canonical_ast
                            ) VALUES (%s, %s, %s, %s, %s, %s)
                            ON CONFLICT DO NOTHING
                            """,
                            (
                                expr.expr_hash,
                                c_hash,
                                expr.role,
                                expr.label,
                                expr.is_monic,
                                Jsonb(expr.canonical_ast),
                            ),
                        )
        return c_hash

class AsyncBlackboardWorker:
    """
    Production PostgreSQL verification-gate daemon:
      - Claims jobs atomically via FOR UPDATE SKIP LOCKED filtered by `allowed_gates`.
      - Reclaims stale RUNNING jobs whose locks exceeded `stale_lock_timeout_sec`.
      - Runs CPU/GAP/PyTorch/Lean verification inside asyncio.to_thread.
      - Persists immutable verification_certificates inside guarded transactions.
      - Uses LISTEN blackboard_jobs (`listen_conn.notifies`) with reconnect & graceful shutdown.
    """

    def __init__(
        self,
        dsn: str,
        dispatcher: VerificationGateDispatcher | None = None,
        *,
        worker_id: str | None = None,
        poll_interval_sec: float = 2.0,
        stale_lock_timeout_sec: float = 300.0,
        allowed_gates: Sequence[str] = ("AUTO",),
        reconnect_backoff_sec: float = 2.0,
    ) -> None:
        if psycopg is None:
            raise ImportError(
                "Install psycopg v3 (`pip install 'psycopg[binary]'`) to run AsyncBlackboardWorker."
            )
        self.dsn = dsn
        self.dispatcher = dispatcher or VerificationGateDispatcher()
        self.worker_id = worker_id or f"gate-worker-{os.getpid()}"
        self.poll_interval_sec = max(0.1, float(poll_interval_sec))
        self.stale_lock_timeout_sec = max(10.0, float(stale_lock_timeout_sec))
        self.allowed_gates: tuple[str, ...] = tuple(allowed_gates) if allowed_gates else ("AUTO",)
        self.reconnect_backoff_sec = max(0.5, float(reconnect_backoff_sec))
        self._stop_event: asyncio.Event | None = None

    def request_stop(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()

    async def _reclaim_stale_jobs(self, conn: Any) -> int:
        """Reclaim jobs stuck in RUNNING past stale_lock_timeout_sec."""
        async with conn.transaction():
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE verification_jobs
                       SET status = CASE WHEN attempts < max_attempts THEN 'PENDING' ELSE 'FAILED' END,
                           error_text = COALESCE(error_text, 'Reclaimed stale RUNNING job lock'),
                           available_at = now(),
                           finished_at = CASE WHEN attempts < max_attempts THEN NULL ELSE now() END
                     WHERE status = 'RUNNING'
                       AND requested_gate = ANY(%s)
                       AND locked_at < now() - (%s || ' seconds')::INTERVAL
                    """,
                    (list(self.allowed_gates), str(self.stale_lock_timeout_sec)),
                )
                reclaimed = int(cur.rowcount or 0)
        if reclaimed > 0:
            logger.warning("[%s] Reclaimed %d stale RUNNING verification job(s).", self.worker_id, reclaimed)
        return reclaimed

    async def _evaluate_artifact(
        self,
        *,
        artifact: dict[str, Any],
        parents: Sequence[dict[str, Any]],
        requested_gate: str,
    ) -> GateEvaluationResult:
        """Run the dispatcher off the event loop. Subclasses may override to pass extra kwargs."""
        _ = requested_gate
        return await asyncio.to_thread(
            self.dispatcher.evaluate,
            canonical_hash=str(artifact["canonical_hash"]).strip(),
            artifact_kind=artifact["artifact_kind"],
            payload=artifact["payload"],
            parents=parents,
            precision_floor=artifact["precision_floor"],
        )

    async def _on_certificate_persisted(
        self,
        cur: Any,
        *,
        job: dict[str, Any],
        artifact: dict[str, Any],
        gate_res: GateEvaluationResult,
    ) -> None:
        """Hook called inside the certificate persistence transaction after marking the job DONE."""
        _ = (cur, job, artifact, gate_res)

    async def _mark_job_failed_or_retry(
        self, conn: Any, job: dict[str, Any], error_text: str, *, force_failed: bool = False
    ) -> None:
        retryable = (not force_failed) and int(job["attempts"]) < int(job["max_attempts"])
        backoff_sec = min(300, 5 * (2 ** int(job["attempts"])))
        async with conn.transaction():
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE verification_jobs
                       SET status = %s,
                           error_text = %s,
                           available_at = now() + (%s || ' seconds')::INTERVAL,
                           finished_at = CASE WHEN %s THEN NULL ELSE now() END
                     WHERE job_id = %s
                       AND worker_id = %s
                       AND status = 'RUNNING'
                    """,
                    (
                        "PENDING" if retryable else "FAILED",
                        error_text[:2000],
                        str(backoff_sec),
                        retryable,
                        job["job_id"],
                        self.worker_id,
                    ),
                )

    async def process_one_job(self, conn: Any) -> bool:
        """Claim and execute a single verification job. Returns True if a job was processed."""
        async with conn.transaction():
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """
                    WITH next_job AS (
                        SELECT job_id
                          FROM verification_jobs
                         WHERE status = 'PENDING'
                           AND available_at <= now()
                           AND requested_gate = ANY(%s)
                         ORDER BY priority DESC, available_at ASC
                         LIMIT 1
                           FOR UPDATE SKIP LOCKED
                    )
                    UPDATE verification_jobs j
                       SET status = 'RUNNING',
                           worker_id = %s,
                           locked_at = now(),
                           attempts = attempts + 1
                      FROM next_job
                     WHERE j.job_id = next_job.job_id
                    RETURNING j.job_id, j.target_hash, j.requested_gate,
                              j.attempts, j.max_attempts
                    """,
                    (list(self.allowed_gates), self.worker_id),
                )
                job = await cur.fetchone()
                if job is None:
                    return False

                await cur.execute(
                    """
                    SELECT canonical_hash, artifact_kind, epistemic_state,
                           invariance_class, precision_floor, payload
                      FROM blackboard_artifacts
                     WHERE canonical_hash = %s
                    """,
                    (job["target_hash"],),
                )
                artifact = await cur.fetchone()

                if artifact is None:
                    await cur.execute(
                        """
                        UPDATE verification_jobs
                           SET status = 'FAILED',
                               error_text = 'Target artifact not found in blackboard_artifacts',
                               finished_at = now()
                         WHERE job_id = %s
                        """,
                        (job["job_id"],),
                    )
                    return True

                # Skip already-terminal artifacts cleanly so duplicate jobs do not churn
                if artifact["epistemic_state"] in ("FORMALLY_PROVEN", "REFUTED"):
                    await cur.execute(
                        """
                        UPDATE verification_jobs
                           SET status = 'DONE',
                               error_text = NULL,
                               finished_at = now()
                         WHERE job_id = %s
                        """,
                        (job["job_id"],),
                    )
                    return True

                await cur.execute(
                    """
                    SELECT a.canonical_hash, a.artifact_kind, a.epistemic_state, a.payload
                      FROM artifact_provenance p
                      JOIN blackboard_artifacts a ON a.canonical_hash = p.parent_hash
                     WHERE p.child_hash = %s
                    """,
                    (job["target_hash"],),
                )
                parents = list(await cur.fetchall())
                if artifact["artifact_kind"] == "BRIDGE_MORPHISM" and isinstance(artifact["payload"], dict):
                    ep_hashes = [
                        str(h).strip()
                        for h in (
                            artifact["payload"].get("source_hash"),
                            artifact["payload"].get("target_hash"),
                        )
                        if isinstance(h, str) and len(h.strip()) == 64
                    ]
                    if ep_hashes:
                        seen_p = {str(p["canonical_hash"]).strip() for p in parents}
                        await cur.execute(
                            """
                            SELECT canonical_hash, artifact_kind, epistemic_state, payload
                              FROM blackboard_artifacts
                             WHERE canonical_hash = ANY(%s)
                            """,
                            (ep_hashes,),
                        )
                        for row in await cur.fetchall():
                            if str(row["canonical_hash"]).strip() not in seen_p:
                                parents.append(row)

        # Execute verification gate off the async event loop
        try:
            gate_res = await self._evaluate_artifact(
                artifact=artifact,
                parents=parents,
                requested_gate=str(job["requested_gate"]),
            )
        except Exception as exc:
            logger.exception("[%s] Verification failed for job %s: %s", self.worker_id, job["job_id"], exc)
            await self._mark_job_failed_or_retry(conn, job, str(exc))
            return True

        # Retry TIMEOUT and transient UNDECIDED verdicts with backoff before exhausting attempts
        violation_code = (
            str(gate_res.counterexample_witness.get("violation", ""))
            if isinstance(gate_res.counterexample_witness, dict)
            else ""
        )
        transient_undecided = violation_code == "NOT_AT_SYMBOLIC_PASS"
        if (
            (gate_res.verdict == "TIMEOUT" or (gate_res.verdict == "UNDECIDED" and transient_undecided))
            and int(job["attempts"]) < int(job["max_attempts"])
        ):
            await self._mark_job_failed_or_retry(
                conn, job, f"{gate_res.verdict}: {violation_code or 'transient verification retry'}"
            )
            return True

        # Persist immutable certificate inside a guarded transaction so DB errors never
        # leave the job permanently stuck in RUNNING.
        final_job_status = "FAILED" if gate_res.verdict == "TIMEOUT" else "DONE"
        final_err_text = (violation_code or "VERIFICATION_TIMEOUT") if final_job_status == "FAILED" else None
        try:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        UPDATE verification_jobs
                           SET status = %s, finished_at = now(), error_text = %s
                         WHERE job_id = %s
                           AND worker_id = %s
                           AND status = 'RUNNING'
                        """,
                        (final_job_status, final_err_text, job["job_id"], self.worker_id),
                    )
                    if (cur.rowcount or 0) == 0:
                        logger.warning(
                            "[%s] Lost ownership lock for job %s before persisting certificate; skipping stale write.",
                            self.worker_id,
                            job["job_id"],
                        )
                        return True
                    await cur.execute(
                        """
                        INSERT INTO verification_certificates (
                            target_hash, verifier_engine, verdict, granted_state,
                            checked_axioms, proof_or_log_hash, counterexample_witness, elapsed_ms
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            gate_res.target_hash,
                            gate_res.verifier_engine,
                            gate_res.verdict,
                            gate_res.granted_state,
                            gate_res.checked_axioms,
                            gate_res.proof_or_log_hash,
                            Jsonb(gate_res.counterexample_witness)
                            if gate_res.counterexample_witness is not None
                            else None,
                            gate_res.elapsed_ms,
                        ),
                    )
                    derived_to_index = (
                        () if artifact.get("invariance_class") == "GAUGE_FIXED_REP" else gate_res.derived_exprs
                    )
                    for expr in derived_to_index:
                        await cur.execute(
                            """
                            INSERT INTO expr_ast_index (
                                expr_hash, artifact_hash, role, label, is_monic, canonical_ast
                            ) VALUES (%s, %s, %s, %s, %s, %s)
                            ON CONFLICT DO NOTHING
                            """,
                            (
                                expr.expr_hash,
                                gate_res.target_hash,
                                expr.role,
                                expr.label,
                                expr.is_monic,
                                Jsonb(expr.canonical_ast),
                            ),
                        )
                    await self._on_certificate_persisted(
                        cur, job=job, artifact=artifact, gate_res=gate_res
                    )
        except Exception as exc:
            err_msg = str(exc)
            if any(
                tok in err_msg
                for tok in ("already FORMALLY_PROVEN", "already REFUTED", "Terminal epistemic_state")
            ):
                logger.info(
                    "[%s] Artifact for job %s already reached terminal state; closing job cleanly.",
                    self.worker_id,
                    job["job_id"],
                )
                try:
                    async with conn.transaction():
                        async with conn.cursor() as cur:
                            await cur.execute(
                                """
                                UPDATE verification_jobs
                                   SET status = 'DONE', finished_at = now(), error_text = NULL
                                 WHERE job_id = %s AND worker_id = %s AND status = 'RUNNING'
                                """,
                                (job["job_id"], self.worker_id),
                            )
                except Exception as close_exc:
                    logger.warning("[%s] Could not close terminal job %s: %s", self.worker_id, job["job_id"], close_exc)
                return True
            logger.exception(
                "[%s] Certificate persistence failed for job %s: %s", self.worker_id, job["job_id"], exc
            )
            try:
                await self._mark_job_failed_or_retry(conn, job, f"DB persistence error: {exc}")
            except Exception as rec_exc:
                logger.error(
                    "[%s] Could not release RUNNING lock for job %s: %s",
                    self.worker_id,
                    job["job_id"],
                    rec_exc,
                )
        return True

    async def run_forever(self) -> None:
        """Event-driven PostgreSQL LISTEN/NOTIFY loop with stale-lock reaping, reconnect & shutdown."""
        stop_event = asyncio.Event()
        self._stop_event = stop_event

        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop_event.set)
            except (NotImplementedError, RuntimeError):
                pass

        backoff = self.reconnect_backoff_sec
        while not stop_event.is_set():
            listen_conn = None
            work_conn = None
            try:
                listen_conn = await psycopg.AsyncConnection.connect(self.dsn, autocommit=True)
                work_conn = await psycopg.AsyncConnection.connect(self.dsn)
                await listen_conn.execute("LISTEN blackboard_jobs;")
                logger.info(
                    "[%s] Listening for verification jobs (gates=%s) on PostgreSQL...",
                    self.worker_id,
                    ",".join(self.allowed_gates),
                )
                backoff = self.reconnect_backoff_sec
                last_reap: float | None = None

                while not stop_event.is_set():
                    now_mono = time.monotonic()
                    if last_reap is None or (now_mono - last_reap >= max(10.0, self.stale_lock_timeout_sec / 4.0)):
                        await self._reclaim_stale_jobs(work_conn)
                        last_reap = now_mono

                    while not stop_event.is_set() and await self.process_one_job(work_conn):
                        pass
                    if stop_event.is_set():
                        break

                    async for _ in listen_conn.notifies(timeout=self.poll_interval_sec, stop_after=1):
                        break
            except asyncio.CancelledError:
                break
            except Exception as exc:
                if stop_event.is_set():
                    break
                logger.warning(
                    "[%s] PostgreSQL connection error (%s); reconnecting in %.1fs...",
                    self.worker_id,
                    exc,
                    backoff,
                )
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=backoff)
                except TimeoutError:
                    pass
                backoff = min(30.0, backoff * 2.0)
            finally:
                if work_conn is not None:
                    try:
                        await work_conn.close()
                    except Exception:
                        pass
                if listen_conn is not None:
                    try:
                        await listen_conn.close()
                    except Exception:
                        pass

# =============================================================================
# 4. Offline Dry-Run Verification Suite (Exercises All 5 Gates Without Postgres)
# =============================================================================

def _run_offline_dispatcher_smoke_test() -> None:
    from intertwiner.blackboard_ast import ExactRational
    from intertwiner.equivariant_simplicial_gnn import TorusCellComplex2D
    from intertwiner.jet_sindy_poincare import SymbolDecl

    dispatcher = VerificationGateDispatcher()

    # 1. DISCRETE_COMPLEX gate (valid d1 @ d2 == 0 & WL hash)
    cplx = TorusCellComplex2D(4)
    disc_payload = DiscreteComplexSpec(
        complex_type="CELL_GAUGE_COMPLEX",
        canonical_graph_hash=cplx.canonical_graph_hash,
        max_dim=2,
        boundary_ops={1: cplx.d1_z, 2: cplx.d2_z},
    ).model_dump(mode="json")
    h_disc = canonical_payload_hash("DISCRETE_COMPLEX", disc_payload)
    r_disc = dispatcher.evaluate(
        canonical_hash=h_disc, artifact_kind="DISCRETE_COMPLEX", payload=disc_payload
    )
    assert r_disc.verdict == "PASS" and r_disc.granted_state == "SYMBOLIC_PASS", r_disc
    print(f"[PASS] Gate DISCRETE_COMPLEX -> {r_disc.verdict} ({r_disc.granted_state}) in {r_disc.elapsed_ms}ms")

    # 2. DYNAMICAL_INVARIANT gate (deliberate Jacobi failure -> routes witness)
    bad_dyn = DynamicalInvariantSpec(
        source_complex_hash=h_disc,
        phase_symbols=[SymbolDecl(name="x")],
        jet_order=1,
        ambient_dim=1,
        intrinsic_dim_est=1.0,
        invariant_count_gap=0,
        noise_scale_plateau=(0.01, 0.1),
        structure_constants={
            "T1,T2->T3": ExactRational(p=1, q=1),
            "T2,T3->T1": ExactRational(p=1, q=1),
            "T3,T1->T1": ExactRational(p=1, q=1),  # Broken Jacobi identity
        },
    ).model_dump(mode="json")
    h_dyn = canonical_payload_hash("DYNAMICAL_INVARIANT", bad_dyn)
    r_dyn = dispatcher.evaluate(
        canonical_hash=h_dyn, artifact_kind="DYNAMICAL_INVARIANT", payload=bad_dyn
    )
    assert r_dyn.verdict == "FAIL" and r_dyn.counterexample_witness is not None
    assert r_dyn.counterexample_witness["violation"] == "JACOBI_IDENTITY_FAILED"
    print(f"[PASS] Gate DYNAMICAL_INVARIANT caught Jacobi defect -> witness={r_dyn.counterexample_witness}")

    # 3. BRIDGE_MORPHISM gate (Spin(10) -> SU(5) Higgs breaking bridge from clifford_yukawa_higgs.py)
    basis = Spin10YukawaBasis()
    from intertwiner.clifford_yukawa_higgs import Spin10SMMassAnalyzer
    sm_ana = Spin10SMMassAnalyzer(basis)
    higgs_rep = analyze_higgs_breaking_pattern(
        basis, stage_name="SO10_to_SU5", yukawa_vev_matrices=[sm_ana.M_Delta_R_126]
    )
    bridge_payload = higgs_rep.bridge.model_dump(mode="json")
    h_bridge = canonical_payload_hash("BRIDGE_MORPHISM", bridge_payload)
    r_bridge = dispatcher.evaluate(
        canonical_hash=h_bridge, artifact_kind="BRIDGE_MORPHISM", payload=bridge_payload
    )
    assert r_bridge.verdict == "PASS" and r_bridge.verifier_engine == "PYTORCH_SPINOR", r_bridge
    print(
        f"[PASS] Gate BRIDGE_MORPHISM (Spin(10) -> SU(5)) -> {r_bridge.verdict} "
        f"via {r_bridge.verifier_engine} in {r_bridge.elapsed_ms}ms"
    )

    # 4. ExprAST extraction check
    exprs = extract_indexed_exprs("BRIDGE_MORPHISM", bridge_payload)
    assert len(exprs) >= 5
    print(f"[PASS] Indexed {len(exprs)} canonical ExprAST entries for cross-module collision joins.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Symbolic Physics Blackboard Verification-Gate Worker")
    parser.add_argument("--dsn", type=str, default=None, help="PostgreSQL DSN (omit for offline smoke test)")
    parser.add_argument("--gap-bin", type=str, default="gap", help="Path to GAP executable")
    args = parser.parse_args()

    if args.dsn is None:
        _run_offline_dispatcher_smoke_test()
    else:
        worker = AsyncBlackboardWorker(
            dsn=args.dsn,
            dispatcher=VerificationGateDispatcher(gap_binary=args.gap_bin),
        )
        asyncio.run(worker.run_forever())

