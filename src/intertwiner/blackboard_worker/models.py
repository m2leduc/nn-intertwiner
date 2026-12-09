from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Literal

import sympy as sp

# --- Local 9-module mathematical-physics stack ---
from intertwiner.blackboard_ast import ExprAST, hash_expr_ast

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
