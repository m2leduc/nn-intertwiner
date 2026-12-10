from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import shutil
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from intertwiner._shared import run_sandboxed_subprocess
from intertwiner.blackboard_ast import (
    ExprAST,
)
from intertwiner.blackboard_worker import (
    ArtifactKind,
    GateEvaluationResult,
)

from .compilers import (
    LeanObligationBundle,
    compile_algebraic_spec_obligations,
    compile_discrete_complex_obligations,
    compile_dynamical_invariant_obligations,
    compile_expr_identities_bundle,
)
from .olean_cache import (
    classify_lean_resource_exhaustion,
    prepare_cached_lean_source,
)
from .pexpr import (
    _collect_ast_symbols,
    _is_poly_expr_ast,
    _is_trivial_identity,
    _substitute_poly_symbols,
)
from .prelude import ALLOWED_KERNEL_AXIOMS

logger = logging.getLogger(__name__)

# =============================================================================
# 4. Lean 4 Subprocess Driver & Strict Axiom Audit
# =============================================================================

_NO_AXIOMS_RE = re.compile(r"^'([^']+)'\s+does not depend on any axioms\s*$")
_DEP_AXIOMS_RE = re.compile(r"^'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]\s*$")
_DIAG_RE = re.compile(r"^.+?:(\d+):(\d+):\s*(error|warning)(?:\([^)]*\))?:\s*(.+)$")

@dataclass(frozen=True)
class LeanRunReport:
    ok: bool
    timed_out: bool
    returncode: int
    theorem_axioms: dict[str, frozenset[str]]
    forbidden_axioms_found: dict[str, list[str]]
    missing_theorems: tuple[str, ...]
    diagnostics: list[dict[str, Any]]
    stdout: str
    stderr: str
    proof_log_hash: str

def parse_lean_axioms_and_diagnostics(
    stdout: str, stderr: str, expected_theorems: Sequence[str]
) -> tuple[dict[str, frozenset[str]], dict[str, list[str]], tuple[str, ...], list[dict[str, Any]]]:
    found_axioms: dict[str, frozenset[str]] = {}
    diagnostics: list[dict[str, Any]] = []

    for line in (stdout + "\n" + stderr).splitlines():
        s = line.strip()
        if not s:
            continue
        if m := _NO_AXIOMS_RE.match(s):
            found_axioms[m.group(1)] = frozenset()
            continue
        if m := _DEP_AXIOMS_RE.match(s):
            ax_set = frozenset(a.strip() for a in m.group(2).split(",") if a.strip())
            found_axioms[m.group(1)] = ax_set
            continue
        if m := _DIAG_RE.match(s):
            diagnostics.append({
                "line": int(m.group(1)),
                "col": int(m.group(2)),
                "severity": m.group(3),
                "message": m.group(4),
            })

    forbidden: dict[str, list[str]] = {}
    missing: list[str] = []
    for thm in expected_theorems:
        if thm not in found_axioms:
            missing.append(thm)
            continue
        disallowed = sorted(found_axioms[thm] - ALLOWED_KERNEL_AXIOMS)
        if disallowed:
            forbidden[thm] = disallowed

    return found_axioms, forbidden, tuple(missing), diagnostics

class Lean4VerifierPlugin:
    """
    Subprocess plugin invoking Lean 4 (`lean` or `lake env lean`) to formally
    certify blackboard artifacts and upgrade SYMBOLIC_PASS -> FORMALLY_PROVEN.
    """

    def __init__(
        self,
        *,
        lean_binary: str = "lean",
        lake_project_dir: str | Path | None = None,
        timeout_sec: float = 60.0,
    ) -> None:
        self.lean_binary = lean_binary
        self.lake_project_dir = Path(lake_project_dir) if lake_project_dir else None
        self.timeout_sec = timeout_sec

    def is_available(self) -> bool:
        if self.lake_project_dir is not None:
            return self.lake_project_dir.is_dir() and shutil.which("lake") is not None
        return shutil.which(self.lean_binary) is not None

    def run_lean_bundle(self, bundle: LeanObligationBundle) -> LeanRunReport:
        if not bundle.theorem_names:
            log_hash = hashlib.sha256(
                (bundle.lean_source + "\nEMPTY_BUNDLE").encode("utf-8")
            ).hexdigest()
            return LeanRunReport(
                ok=False,
                timed_out=False,
                returncode=-1,
                theorem_axioms={},
                forbidden_axioms_found={},
                missing_theorems=(),
                diagnostics=[{"severity": "error", "message": "Empty Lean obligation bundle (0 theorems)."}],
                stdout="",
                stderr="",
                proof_log_hash=log_hash,
            )

        if not self.is_available():
            raise FileNotFoundError(
                f"Lean 4 executable {self.lean_binary!r} not found on PATH. "
                "Install elan/Lean 4 (https://elan.lean-lang.org)."
            )

        with tempfile.TemporaryDirectory(prefix="lean4_bb_verify_") as tmpdir:
            lean_file = Path(tmpdir) / "Obligation.lean"
            sub_env: dict[str, str] | None = None

            if self.lake_project_dir is not None:
                lean_file.write_text(bundle.lean_source, encoding="utf-8")
                cmd = ["lake", "env", "lean", str(lean_file)]
                cwd = str(self.lake_project_dir)
            else:
                lean_exe = shutil.which(self.lean_binary) or self.lean_binary
                effective_src, cache_root = prepare_cached_lean_source(
                    bundle.lean_source,
                    lean_exe=lean_exe,
                    timeout_sec=self.timeout_sec,
                )
                lean_file.write_text(effective_src, encoding="utf-8")
                cmd = [lean_exe, str(lean_file)]
                cwd = tmpdir
                if cache_root is not None:
                    sub_env = dict(os.environ)
                    prev_lp = sub_env.get("LEAN_PATH", "")
                    sub_env["LEAN_PATH"] = f"{cache_root}{os.pathsep}{prev_lp}" if prev_lp else str(cache_root)

            res = run_sandboxed_subprocess(cmd, cwd=cwd, timeout_sec=self.timeout_sec, env=sub_env)
            if res.timed_out:
                log_hash = hashlib.sha256(
                    (bundle.lean_source + "\nTIMEOUT").encode("utf-8")
                ).hexdigest()
                return LeanRunReport(
                    ok=False,
                    timed_out=True,
                    returncode=-1,
                    theorem_axioms={},
                    forbidden_axioms_found={},
                    missing_theorems=bundle.theorem_names,
                    diagnostics=[{"severity": "error", "message": f"Lean 4 timed out after {self.timeout_sec}s"}],
                    stdout="",
                    stderr="",
                    proof_log_hash=log_hash,
                )

        stdout, stderr = res.stdout, res.stderr
        found_ax, forbidden, missing, diags = parse_lean_axioms_and_diagnostics(
            stdout, stderr, bundle.theorem_names
        )
        has_error_diag = any(d.get("severity") == "error" for d in diags)
        ok = (
            (res.returncode == 0)
            and (not forbidden)
            and (not missing)
            and (not has_error_diag)
            and bool(bundle.theorem_names)
        )
        log_hash = hashlib.sha256(
            (bundle.lean_source + "\n---STDOUT---\n" + stdout + "\n---STDERR---\n" + stderr).encode("utf-8")
        ).hexdigest()

        return LeanRunReport(
            ok=ok,
            timed_out=False,
            returncode=res.returncode,
            theorem_axioms=found_ax,
            forbidden_axioms_found=forbidden,
            missing_theorems=missing,
            diagnostics=diags,
            stdout=stdout,
            stderr=stderr,
            proof_log_hash=log_hash,
        )

    def compile_artifact_bundle(
        self, artifact_kind: ArtifactKind, payload: dict[str, Any]
    ) -> LeanObligationBundle:
        if artifact_kind == "ALGEBRAIC_SPEC":
            return compile_algebraic_spec_obligations(payload)
        if artifact_kind == "DISCRETE_COMPLEX":
            return compile_discrete_complex_obligations(payload)
        if artifact_kind == "DYNAMICAL_INVARIANT":
            return compile_dynamical_invariant_obligations(payload)
        if artifact_kind == "BRIDGE_MORPHISM":
            return self._compile_bridge_morphism_bundle(payload)
        raise ValueError(f"Lean4VerifierPlugin does not support artifact_kind={artifact_kind!r}.")

    def _compile_bridge_morphism_bundle(self, payload: dict[str, Any]) -> LeanObligationBundle:
        """
        Compile formal Lean 4 obligations for a BRIDGE_MORPHISM.
        Refuses epistemic scope inflation:
          - Every commuting_check must pass tolerance AND carry a formal polynomial
            `formal_equation` AST proved inside Lean 4 (never rubber-stamping
            unverified producer-reported booleans).
          - Every symbol_dictionary key must be referenced by at least one formally
            proved obligation, and polynomial symbol_dictionary definitions are
            substituted directly into the Lean 4 theorems.
          - Trivial identities (including `x + 0 = x`, `1 * x = x`) are rejected.
        """
        raw_checks = payload.get("commuting_checks")
        if not isinstance(raw_checks, list) or not raw_checks:
            raise ValueError(
                "BridgeMorphism must carry non-empty commuting_checks before Lean 4 certification."
            )

        raw_syms = payload.get("symbol_dictionary", {})
        if not isinstance(raw_syms, dict) or not raw_syms:
            raise ValueError(
                "BridgeMorphism symbol_dictionary must be a non-empty dict before Lean 4 certification."
            )
        poly_bindings: dict[str, ExprAST] = {}
        declared_keys: set[str] = set()
        for s_lbl, s_raw in raw_syms.items():
            if not isinstance(s_lbl, str) or not s_lbl:
                raise ValueError("BridgeMorphism symbol_dictionary keys must be non-empty strings.")
            declared_keys.add(s_lbl)
            s_ast = ExprAST.model_validate(s_raw)
            if _is_poly_expr_ast(s_ast):
                poly_bindings[s_lbl] = s_ast

        id_list: list[tuple[str, ExprAST, ExprAST]] = []
        covered_keys: set[str] = set()

        for c_idx, chk in enumerate(raw_checks):
            if not isinstance(chk, dict):
                raise ValueError(f"BridgeMorphism commuting_checks[{c_idx}] must be a dict.")
            norm_val = chk.get("discrepancy_norm")
            if (
                chk.get("exact_symbolic_match") is not True
                or not isinstance(norm_val, (int, float))
                or isinstance(norm_val, bool)
                or not math.isfinite(float(norm_val))
                or not (0.0 <= float(norm_val) <= 1e-7)
            ):
                raise ValueError(f"BridgeMorphism commuting_checks[{c_idx}] did not pass tolerance.")
            raw_eq = chk.get("formal_equation")
            if raw_eq is None:
                raise ValueError(
                    f"BridgeMorphism commuting_checks[{c_idx}] lacks a 'formal_equation' AST; "
                    "refusing to award FORMALLY_PROVEN on unverified producer-reported checks."
                )
            eq_ast = ExprAST.model_validate(raw_eq)
            if eq_ast.op != "eq" or len(eq_ast.args) != 2:
                raise ValueError(f"BridgeMorphism commuting_checks[{c_idx}].formal_equation must be an 'eq' AST.")
            eq_syms: set[str] = set()
            _collect_ast_symbols(eq_ast, eq_syms)
            covered_keys.update(eq_syms & declared_keys)
            lhs_sub = _substitute_poly_symbols(eq_ast.args[0], poly_bindings)
            rhs_sub = _substitute_poly_symbols(eq_ast.args[1], poly_bindings)
            if not (_is_poly_expr_ast(lhs_sub) and _is_poly_expr_ast(rhs_sub)):
                raise ValueError(
                    f"BridgeMorphism commuting_checks[{c_idx}].formal_equation is non-polynomial after symbol binding."
                )
            if _is_trivial_identity(eq_ast.args[0], eq_ast.args[1]) or _is_trivial_identity(lhs_sub, rhs_sub):
                raise ValueError(
                    f"BridgeMorphism commuting_checks[{c_idx}].formal_equation is syntactically trivial; "
                    "refusing tautological FORMALLY_PROVEN."
                )
            id_list.append((f"commuting_check_{c_idx}", lhs_sub, rhs_sub))

        raw_constraints = payload.get("validity_constraints", [])
        if not isinstance(raw_constraints, list):
            raise ValueError("BridgeMorphism validity_constraints must be a list.")
        for idx, raw_c in enumerate(raw_constraints):
            c_ast = ExprAST.model_validate(raw_c)
            if c_ast.op != "eq" or len(c_ast.args) != 2:
                raise ValueError(
                    f"BridgeMorphism validity_constraints[{idx}] is not an equality; "
                    "refusing partial FORMALLY_PROVEN."
                )
            c_syms: set[str] = set()
            _collect_ast_symbols(c_ast, c_syms)
            if not (c_syms & declared_keys):
                raise ValueError(
                    f"BridgeMorphism validity_constraints[{idx}] shares no symbols with "
                    "symbol_dictionary; refusing decoupled FORMALLY_PROVEN."
                )
            covered_keys.update(c_syms & declared_keys)
            lhs_sub = _substitute_poly_symbols(c_ast.args[0], poly_bindings)
            rhs_sub = _substitute_poly_symbols(c_ast.args[1], poly_bindings)
            if not (_is_poly_expr_ast(lhs_sub) and _is_poly_expr_ast(rhs_sub)):
                raise ValueError(
                    f"BridgeMorphism validity_constraints[{idx}] is not a polynomial equality; "
                    "refusing partial FORMALLY_PROVEN."
                )
            if _is_trivial_identity(c_ast.args[0], c_ast.args[1]) or _is_trivial_identity(lhs_sub, rhs_sub):
                continue
            id_list.append((f"constraint_{idx}", lhs_sub, rhs_sub))

        uncovered = sorted(declared_keys - covered_keys)
        if uncovered:
            raise ValueError(
                f"BridgeMorphism symbol_dictionary contains unverified observable(s) {uncovered} "
                "not bound by any formal Lean 4 obligation; refusing scope-inflated FORMALLY_PROVEN."
            )
        if not id_list:
            raise ValueError(
                "BridgeMorphism has no non-trivial formal polynomial obligations; "
                "refusing tautological FORMALLY_PROVEN."
            )
        return compile_expr_identities_bundle(id_list)

    def verify_artifact(
        self,
        *,
        canonical_hash: str,
        artifact_kind: ArtifactKind,
        payload: dict[str, Any],
        current_epistemic_state: str = "SYMBOLIC_PASS",
        require_symbolic_pass: bool = True,
    ) -> GateEvaluationResult:
        """
        Compile and run Lean 4 verification on an artifact, upgrading
        SYMBOLIC_PASS -> FORMALLY_PROVEN on clean kernel certification.
        """
        t0 = time.perf_counter()

        if require_symbolic_pass and current_epistemic_state != "SYMBOLIC_PASS":
            return GateEvaluationResult(
                target_hash=canonical_hash,
                verifier_engine="LEAN4",
                verdict="UNDECIDED",
                granted_state=None,
                checked_axioms=["REQUIRES_SYMBOLIC_PASS_PRECONDITION"],
                proof_or_log_hash=hashlib.sha256(
                    f"precond:{canonical_hash}:{current_epistemic_state}".encode()
                ).hexdigest(),
                counterexample_witness={
                    "violation": "NOT_AT_SYMBOLIC_PASS",
                    "current_epistemic_state": current_epistemic_state,
                },
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
            )

        try:
            bundle = self.compile_artifact_bundle(artifact_kind, payload)
        except (ValueError, ValidationError, KeyError, TypeError) as exc:
            return GateEvaluationResult(
                target_hash=canonical_hash,
                verifier_engine="LEAN4",
                verdict="UNDECIDED",
                granted_state=None,
                checked_axioms=["LEAN4_OBLIGATION_COMPILATION_REJECTED"],
                proof_or_log_hash=hashlib.sha256(
                    f"unformalizable:{canonical_hash}:{exc}".encode()
                ).hexdigest(),
                counterexample_witness={
                    "violation": "LEAN4_UNFORMALIZABLE",
                    "detail": str(exc),
                },
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
            )

        if not self.is_available():
            return GateEvaluationResult(
                target_hash=canonical_hash,
                verifier_engine="LEAN4",
                verdict="UNDECIDED",
                granted_state=None,
                checked_axioms=list(bundle.checked_axioms),
                proof_or_log_hash=hashlib.sha256(bundle.lean_source.encode("utf-8")).hexdigest(),
                counterexample_witness={"violation": "LEAN4_BINARY_NOT_FOUND"},
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
            )

        report = self.run_lean_bundle(bundle)
        elapsed = int((time.perf_counter() - t0) * 1000)

        if report.timed_out:
            return GateEvaluationResult(
                target_hash=canonical_hash,
                verifier_engine="LEAN4",
                verdict="TIMEOUT",
                granted_state=None,
                checked_axioms=list(bundle.checked_axioms),
                proof_or_log_hash=report.proof_log_hash,
                counterexample_witness={"violation": "LEAN4_TIMEOUT", "timeout_sec": self.timeout_sec},
                elapsed_ms=elapsed,
            )

        if not report.ok:
            res_exhaust = classify_lean_resource_exhaustion(
                returncode=report.returncode,
                stdout=report.stdout,
                stderr=report.stderr,
                diagnostics=report.diagnostics,
                forbidden_axioms_found=report.forbidden_axioms_found,
            )
            if res_exhaust is not None:
                res_verdict, res_violation, res_reason = res_exhaust
                return GateEvaluationResult(
                    target_hash=canonical_hash,
                    verifier_engine="LEAN4",
                    verdict=res_verdict,
                    granted_state=None,
                    checked_axioms=list(bundle.checked_axioms),
                    proof_or_log_hash=report.proof_log_hash,
                    counterexample_witness={
                        "violation": res_violation,
                        "resource_limit_reason": res_reason,
                        "returncode": report.returncode,
                        "diagnostics": report.diagnostics[:10],
                    },
                    elapsed_ms=elapsed,
                )
            violation = (
                "UNTRUSTED_AXIOM_DETECTED"
                if report.forbidden_axioms_found
                else ("MISSING_PROOF_OBLIGATION" if report.missing_theorems else "LEAN4_PROOF_REJECTED")
            )
            return GateEvaluationResult(
                target_hash=canonical_hash,
                verifier_engine="LEAN4",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=list(bundle.checked_axioms),
                proof_or_log_hash=report.proof_log_hash,
                counterexample_witness={
                    "violation": violation,
                    "returncode": report.returncode,
                    "forbidden_axioms": report.forbidden_axioms_found,
                    "missing_theorems": list(report.missing_theorems),
                    "diagnostics": report.diagnostics[:10],
                },
                elapsed_ms=elapsed,
            )

        return GateEvaluationResult(
            target_hash=canonical_hash,
            verifier_engine="LEAN4",
            verdict="PASS",
            granted_state="FORMALLY_PROVEN",
            checked_axioms=list(bundle.checked_axioms),
            proof_or_log_hash=report.proof_log_hash,
            counterexample_witness=None,
            elapsed_ms=elapsed,
        )
