from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel

# --- Local 9-module mathematical-physics stack ---
from intertwiner.blackboard_ast import ExprAST, canonicalize_ast, hash_expr_ast
from intertwiner.clifford_bridge_proposer import BridgeMorphism, CliffordBivectorAlgebra
from intertwiner.clifford_spinor_bridge import (
    CliffordSpinorRepresentation,
    analyze_spinor_embedding,
    propose_chiral_clifford_bridge,
)
from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis, analyze_higgs_breaking_pattern
from intertwiner.equivariant_simplicial_gnn import (
    DiscreteComplexSpec,
    SparseMatrixCSR,
    compute_wl_complex_hash,
)
from intertwiner.gap_lie_verifier import (
    AlgebraicSpecRef,
    DynamicalSpecRef,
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

# Optional PostgreSQL driver (allows offline dry-run self-test without psycopg installed)
try:
    import psycopg  # type: ignore[import-untyped]
    from psycopg.rows import dict_row  # type: ignore[import-untyped]
    from psycopg.types.json import Jsonb  # type: ignore[import-untyped]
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
    granted_state: Optional[EpistemicState]
    checked_axioms: list[str]
    proof_or_log_hash: str
    counterexample_witness: Optional[dict[str, Any]]
    elapsed_ms: int
    derived_exprs: tuple[IndexedExpr, ...] = ()

def canonical_payload_hash(artifact_kind: ArtifactKind, payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(f"bb:v1:{artifact_kind}:".encode("ascii") + raw).hexdigest()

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
        self._spin10_basis: Optional[Spin10YukawaBasis] = None

    def _get_spin10_basis(self) -> Spin10YukawaBasis:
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
        precision_floor: Optional[float] = None,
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
            spec = CosetAlgebraicSpec.model_validate({**payload, "canonical_hash": target_hash})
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

        # Standalone AlgebraicSpec without coset embedding: validate ASTs & exact anomaly fields
        failures: list[dict[str, Any]] = []
        for field_name in ("anomaly_cubic_gauge", "anomaly_mixed_grav"):
            if field_name in payload and payload[field_name].get("p", 0) != 0:
                failures.append({"violation": f"NONZERO_{field_name.upper()}", "value": payload[field_name]})
        if payload.get("witten_su2_parity", 0) != 0:
            failures.append({"violation": "NONZERO_WITTEN_SU2_PARITY", "value": payload["witten_su2_parity"]})

        for poly in payload.get("invariant_basis", []):
            try:
                canonicalize_ast(ExprAST.model_validate(poly["expr"]), make_monic=True)
            except Exception as exc:
                failures.append({"violation": "INVALID_INVARIANT_AST", "label": poly.get("label"), "error": str(exc)})

        log_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        if failures:
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="SYMPY",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=["AST_CANONICALIZATION", "ANOMALY_FIELDS_ZERO"],
                proof_or_log_hash=log_hash,
                counterexample_witness={"violation": failures[0]["violation"], "failures": failures},
                elapsed_ms=0,
            )
        return GateEvaluationResult(
            target_hash=target_hash,
            verifier_engine="SYMPY",
            verdict="PASS",
            granted_state="SYMBOLIC_PASS",
            checked_axioms=["AST_CANONICALIZATION", "ANOMALY_FIELDS_ZERO"],
            proof_or_log_hash=log_hash,
            counterexample_witness=None,
            elapsed_ms=0,
        )

    # -------------------------------------------------------------------------
    # Gate 2: SYMMETRY_CHAIN -> gap_sla_chain.py + rg_beta_generator.py
    # -------------------------------------------------------------------------
    def _verify_symmetry_chain(
        self, target_hash: str, payload: dict[str, Any]
    ) -> GateEvaluationResult:
        spec = SymmetryBreakingChainSpec.model_validate({**payload, "canonical_hash": target_hash})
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
            # Automatically synthesize exact 1-loop/2-loop beta ExprASTs for cross-model matching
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
        spec = DiscreteComplexSpec.model_validate(payload)
        failures: list[dict[str, Any]] = []
        axioms = ["BOUNDARY_SQUARED_ZERO", "WL_CANONICAL_GRAPH_HASH", "RG_TRAJECTORY_FINITE"]

        # 1. Exact chain-complex identity d_{k-1} @ d_k == 0 for every consecutive pair
        dims = sorted(spec.boundary_ops.keys())
        for k in dims:
            if (k - 1) in spec.boundary_ops:
                d_prev = spec.boundary_ops[k - 1]
                d_cur = spec.boundary_ops[k]
                if not d_prev.matmul_is_zero(d_cur):
                    failures.append({
                        "violation": "BOUNDARY_SQUARED_NONZERO",
                        "dimensions": [k - 1, k],
                    })

        # 2. Verify permutation-invariant WL graph hash matches boundary operators
        if 1 in spec.boundary_ops and 2 in spec.boundary_ops:
            recomputed_wl = compute_wl_complex_hash(spec.boundary_ops[1], spec.boundary_ops[2])
            if recomputed_wl != spec.canonical_graph_hash:
                failures.append({
                    "violation": "WL_CANONICAL_HASH_MISMATCH",
                    "declared": spec.canonical_graph_hash,
                    "recomputed": recomputed_wl,
                })

        # 3. Validate RG trajectory finiteness & consistent symbol keys
        if spec.rg_trajectory:
            expected_keys = set(spec.rg_trajectory[0].couplings.keys())
            for idx, sample in enumerate(spec.rg_trajectory):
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
        precision_floor: Optional[float] = None,
    ) -> GateEvaluationResult:
        spec = DynamicalInvariantSpec.model_validate(payload)
        drift_limit = precision_floor if precision_floor is not None else self.drift_tol
        failures: list[dict[str, Any]] = []
        axioms = ["INVARIANT_DRIFT_BOUND", "INVARIANT_AST_CANONICAL"]

        # 1. Check conserved invariant drift bounds & AST validity
        for idx, inv in enumerate(spec.conserved_invariants):
            if not math.isfinite(inv.max_drift_dh_dt) or inv.max_drift_dh_dt > drift_limit:
                failures.append({
                    "violation": "INVARIANT_DRIFT_EXCEEDED",
                    "invariant_index": idx,
                    "max_drift_dh_dt": inv.max_drift_dh_dt,
                    "limit": drift_limit,
                })
            canonicalize_ast(inv.expr, make_monic=True)

        if failures:
            log_hash = hashlib.sha256(json.dumps(failures, sort_keys=True).encode("utf-8")).hexdigest()
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="FP64_INTEGRATOR",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=axioms,
                proof_or_log_hash=log_hash,
                counterexample_witness={"violation": failures[0]["violation"], "failures": failures},
                elapsed_ms=0,
            )

        # 2. If emergent structure_constants exist, gate via GAP Lie verifier!
        if spec.structure_constants:
            gen_names = [g.name for g in spec.symmetry_generators] or None
            names, tensor, antisym_w = normalize_structure_constants(
                spec.structure_constants, generator_names=gen_names
            )
            if antisym_w is not None:
                return GateEvaluationResult(
                    target_hash=target_hash,
                    verifier_engine="GAP",
                    verdict="FAIL",
                    granted_state=None,
                    checked_axioms=axioms + ["LIE_ANTISYMMETRY"],
                    proof_or_log_hash=hashlib.sha256(
                        json.dumps(antisym_w, sort_keys=True).encode("utf-8")
                    ).hexdigest(),
                    counterexample_witness=antisym_w,
                    elapsed_ms=0,
                )

            # Check if any parent artifact is an AlgebraicSpec to compare Cartan type against
            alg_parent = next((p for p in parents if p.get("artifact_kind") == "ALGEBRAIC_SPEC"), None)
            if self._has_gap and alg_parent is not None:
                alg_p = alg_parent["payload"]
                alg_ref = AlgebraicSpecRef(
                    canonical_hash=alg_parent["canonical_hash"],
                    clifford_signature=tuple(alg_p.get("clifford_signature", (0, 0, 0))),
                    cartan_type=alg_p["cartan_type"],
                    subgroup_cartan=alg_p.get("subgroup_cartan"),
                )
                dyn_ref = DynamicalSpecRef(
                    canonical_hash=target_hash,
                    generator_names=names,
                    structure_constants=spec.structure_constants,
                )
                cert, _ = verify_structure_constants_against_algebraic_spec(
                    dyn_ref, alg_ref, gap_binary=self.gap_binary, timeout_sec=self.gap_timeout_sec
                )
                return GateEvaluationResult(
                    target_hash=target_hash,
                    verifier_engine="GAP",
                    verdict=cert.verdict,
                    granted_state="SYMBOLIC_PASS" if cert.verdict == "PASS" else None,
                    checked_axioms=axioms + cert.checked_axioms,
                    proof_or_log_hash=cert.proof_or_log_hash,
                    counterexample_witness=cert.counterexample_witness,
                    elapsed_ms=0,
                )

            # Standalone Jacobi check even without an AlgebraicSpec parent
            from intertwiner.gap_lie_verifier import compute_jacobiator
            dim = len(names)
            for i in range(1, dim + 1):
                for j in range(i + 1, dim + 1):
                    for k in range(j + 1, dim + 1):
                        jac = compute_jacobiator(tensor, dim, i, j, k)
                        if jac:
                            witness = {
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
                                proof_or_log_hash=hashlib.sha256(
                                    json.dumps(witness, sort_keys=True).encode("utf-8")
                                ).hexdigest(),
                                counterexample_witness=witness,
                                elapsed_ms=0,
                            )

            if self._has_gap:
                gap_an = run_gap_lie_analysis(
                    dim, tensor, gap_binary=self.gap_binary, timeout_sec=self.gap_timeout_sec
                )
                log_hash = hashlib.sha256(gap_an.raw_json.encode("utf-8")).hexdigest()
                return GateEvaluationResult(
                    target_hash=target_hash,
                    verifier_engine="GAP",
                    verdict="PASS",
                    granted_state="SYMBOLIC_PASS",
                    checked_axioms=axioms + ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY", "KILLING_FORM_SIGNATURE"],
                    proof_or_log_hash=log_hash,
                    counterexample_witness=None,
                    elapsed_ms=0,
                )

        # Pure numerical invariant verification (no structure_constants or GAP absent)
        log_hash = hashlib.sha256(f"fp64_dyn:{target_hash}".encode("ascii")).hexdigest()
        return GateEvaluationResult(
            target_hash=target_hash,
            verifier_engine="FP64_INTEGRATOR",
            verdict="PASS",
            granted_state="NUMERICAL_PASS",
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
        bridge = BridgeMorphism.model_validate(payload)
        failures: list[dict[str, Any]] = []
        axioms = ["BRIDGE_COMMUTING_CHECKS", "BRIDGE_AST_CANONICAL"]

        # 1. Reject bridges referencing any REFUTED parent artifact
        for p in parents:
            if p.get("epistemic_state") == "REFUTED":
                failures.append({
                    "violation": "REFUTED_ENDPOINT_DEPENDENCY",
                    "endpoint_hash": p["canonical_hash"],
                })

        # 2. Validate every commuting_check and canonicalize symbol_dictionary ASTs
        for chk in bridge.commuting_checks:
            if (not chk.exact_symbolic_match) or chk.discrepancy_norm > 1e-7:
                failures.append({
                    "violation": "COMMUTING_DIAGRAM_DISCREPANCY",
                    "source_op": chk.source_op,
                    "target_op": chk.target_op,
                    "discrepancy_norm": chk.discrepancy_norm,
                })
        for lbl, ast_obj in bridge.symbol_dictionary.items():
            canonicalize_ast(ast_obj, make_monic=False)

        # 3. Verify Cl(10,0) spinor & charge-conjugation invariants when targeting Spin(10)
        engine: VerifierEngine = "SYMPY"
        if self.enable_spinor_screen and (
            "cl_10_0" in bridge.target_hash.lower()
            or "spin10" in bridge.source_hash.lower()
            or "so10" in bridge.target_hash.lower()
        ):
            engine = "PYTORCH_SPINOR"
            axioms.append("SPIN10_CHARGE_CONJUGATION_AND_YUKAWA_BASIS")
            basis = self._get_spin10_basis()
            cc_ax = basis.cc.verify_axioms()
            if max(cc_ax.values()) > 1e-12:
                failures.append({"violation": "SPIN10_C_AXIOM_ERROR", "residuals": cc_ax})

        log_hash = hashlib.sha256(
            json.dumps(bridge.model_dump(mode="json"), sort_keys=True).encode("utf-8")
        ).hexdigest()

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

        return GateEvaluationResult(
            target_hash=target_hash,
            verifier_engine=engine,
            verdict="PASS",
            granted_state="SYMBOLIC_PASS",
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
        residual_l2: Optional[float] = None,
        precision_floor: Optional[float] = None,
    ) -> str:
        payload = (
            payload_obj.model_dump(mode="json")
            if isinstance(payload_obj, BaseModel)
            else dict(payload_obj)
        )
        c_hash = canonical_payload_hash(artifact_kind, payload)
        indexed_exprs = extract_indexed_exprs(artifact_kind, payload)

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
    Lightweight PostgreSQL verification-gate daemon:
      - Claims jobs atomically via FOR UPDATE SKIP LOCKED.
      - Runs CPU/GAP/PyTorch verification inside asyncio.to_thread.
      - Inserts immutable verification_certificates (DB triggers upgrade state & route witnesses).
      - Uses LISTEN blackboard_jobs for instant wakeup with fallback polling.
    """

    def __init__(
        self,
        dsn: str,
        dispatcher: Optional[VerificationGateDispatcher] = None,
        *,
        worker_id: Optional[str] = None,
        poll_interval_sec: float = 2.0,
    ) -> None:
        if psycopg is None:
            raise ImportError("Install psycopg v3 (`pip install 'psycopg[binary]'`) to run AsyncBlackboardWorker.")
        self.dsn = dsn
        self.dispatcher = dispatcher or VerificationGateDispatcher()
        self.worker_id = worker_id or f"gate-worker-{os.getpid()}"
        self.poll_interval_sec = poll_interval_sec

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
                    RETURNING j.job_id, j.target_hash, j.attempts, j.max_attempts
                    """,
                    (self.worker_id,),
                )
                job = await cur.fetchone()
                if job is None:
                    return False

                await cur.execute(
                    """
                    SELECT canonical_hash, artifact_kind, epistemic_state, precision_floor, payload
                      FROM blackboard_artifacts
                     WHERE canonical_hash = %s
                    """,
                    (job["target_hash"],),
                )
                artifact = await cur.fetchone()

                await cur.execute(
                    """
                    SELECT a.canonical_hash, a.artifact_kind, a.epistemic_state, a.payload
                      FROM artifact_provenance p
                      JOIN blackboard_artifacts a ON a.canonical_hash = p.parent_hash
                     WHERE p.child_hash = %s
                    """,
                    (job["target_hash"],),
                )
                parents = await cur.fetchall()

        # Execute verification gate off the async event loop
        try:
            gate_res = await asyncio.to_thread(
                self.dispatcher.evaluate,
                canonical_hash=artifact["canonical_hash"],
                artifact_kind=artifact["artifact_kind"],
                payload=artifact["payload"],
                parents=parents,
                precision_floor=artifact["precision_floor"],
            )
        except Exception as exc:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    retryable = job["attempts"] < job["max_attempts"]
                    backoff_sec = 5 * (2 ** job["attempts"])
                    await cur.execute(
                        """
                        UPDATE verification_jobs
                           SET status = %s,
                               error_text = %s,
                               available_at = now() + (%s || ' seconds')::INTERVAL,
                               finished_at = CASE WHEN %s THEN NULL ELSE now() END
                         WHERE job_id = %s
                        """,
                        ("PENDING" if retryable else "FAILED", str(exc), str(backoff_sec), retryable, job["job_id"]),
                    )
            return True

        # Persist immutable certificate (triggers epistemic_state update & counterexample routing)
        async with conn.transaction():
            async with conn.cursor() as cur:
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
                        Jsonb(gate_res.counterexample_witness) if gate_res.counterexample_witness is not None else None,
                        gate_res.elapsed_ms,
                    ),
                )
                for expr in gate_res.derived_exprs:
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
                await cur.execute(
                    """
                    UPDATE verification_jobs
                       SET status = 'DONE', finished_at = now(), error_text = NULL
                     WHERE job_id = %s
                    """,
                    (job["job_id"],),
                )
        return True

    async def run_forever(self) -> None:
        """Listen on PostgreSQL NOTIFY channel and drain jobs continuously."""
        listen_conn = await psycopg.AsyncConnection.connect(self.dsn, autocommit=True)
        work_conn = await psycopg.AsyncConnection.connect(self.dsn)
        try:
            await listen_conn.execute("LISTEN blackboard_jobs;")
            print(f"[{self.worker_id}] Listening for verification jobs on PostgreSQL...")
            while True:
                while await self.process_one_job(work_conn):
                    pass
                # Wait for NOTIFY or timeout fallback poll
                try:
                    async for _ in asyncio.timeout(self.poll_interval_sec):  # type: ignore[attr-defined]
                        break
                except Exception:
                    pass
                await asyncio.sleep(self.poll_interval_sec)
        finally:
            await work_conn.close()
            await listen_conn.close()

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

