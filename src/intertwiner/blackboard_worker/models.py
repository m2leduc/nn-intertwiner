from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import sympy as sp

from intertwiner._shared import canonical_json_bytes, canonical_sha256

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
    raw = canonical_json_bytes(payload)
    return hashlib.sha256(f"bb:v1:{artifact_kind}:".encode("ascii") + raw).hexdigest()


def _safe_json_sha256(obj: Any) -> str:
    return canonical_sha256(obj)


def validate_declared_anomaly_fields(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Validate declared anomaly fields (present, integer rationals, and exact zero)."""
    failures: list[dict[str, Any]] = []
    for field_name in ("anomaly_cubic_gauge", "anomaly_mixed_grav"):
        if field_name not in payload or not isinstance(payload[field_name], Mapping):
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
            failures.append({"violation": f"MALFORMED_{field_name.upper()}", "value": dict(val)})
        elif p_val != 0:
            failures.append({"violation": f"NONZERO_{field_name.upper()}", "value": dict(val)})

    if "witten_su2_parity" not in payload:
        failures.append({"violation": "MISSING_WITTEN_SU2_PARITY"})
    else:
        w_val = payload["witten_su2_parity"]
        if not isinstance(w_val, int) or isinstance(w_val, bool):
            failures.append({"violation": "MALFORMED_WITTEN_SU2_PARITY", "value": w_val})
        elif w_val != 0:
            failures.append({"violation": "NONZERO_WITTEN_SU2_PARITY", "value": w_val})
    return failures


def _exception_cause_chain(exc: BaseException) -> list[str]:
    """
    Flatten the `__cause__`/`__context__` chain of `exc` into ``"Type: message"``
    strings (cycle-safe), so collapsed causes are preserved for diagnostics.
    """
    chain: list[str] = []
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(f"{type(cur).__name__}: {cur}")
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
    return chain


def _lie_derivative_error_result(
    target_hash: str, base_axioms: list[str], exc: BaseException
) -> GateEvaluationResult:
    """
    UNDECIDED result for an internal Lie-derivative verifier crash (e.g. SymPy raising on
    a pathological AST). This must NOT be a FAIL: a FAIL verdict would drive the artifact
    to the terminal REFUTED state via the certificate trigger. The full cause chain is
    preserved in the witness for diagnostics.
    """
    witness = {
        "violation": "LIE_DERIVATIVE_VERIFICATION_ERROR",
        "error_type": type(exc).__name__,
        "error": str(exc),
        "cause_chain": _exception_cause_chain(exc),
    }
    return GateEvaluationResult(
        target_hash=target_hash,
        verifier_engine="SYMPY",
        verdict="UNDECIDED",
        granted_state=None,
        checked_axioms=base_axioms + ["SYMBOLIC_LIE_DERIVATIVE"],
        proof_or_log_hash=_safe_json_sha256(witness),
        counterexample_witness=witness,
        elapsed_ms=0,
    )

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
    except (ValueError, TypeError, ArithmeticError, RecursionError):
        return bool(sp.simplify(expanded) == 0)
    return False

def resolve_drift_limit(drift_tol: float, precision_floor: float | None) -> float:
    """
    Resolve the invariant-drift gate limit. Fail closed: the producer-declared
    `precision_floor` may only tighten the worker's own `drift_tol`, never loosen it
    (a producer must not pass the gate by declaring an arbitrarily large floor).
    """
    if precision_floor is None:
        return drift_tol
    return min(float(precision_floor), drift_tol)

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
