from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from intertwiner.blackboard_ast import (
    ExprAST,
)
from intertwiner.blackboard_worker import (
    ArtifactKind,
    GateEvaluationResult,
    VerificationGateDispatcher,
)

from .compilers import (
    LeanObligationBundle,
    compile_algebraic_spec_obligations,
    compile_discrete_complex_obligations,
    compile_dynamical_invariant_obligations,
    compile_expr_identities_bundle,
)
from .pexpr import _collect_ast_symbols, _is_poly_expr_ast
from .prelude import ALLOWED_KERNEL_AXIOMS

psycopg: Any = None
try:
    import psycopg as _psycopg

    psycopg = _psycopg
except ImportError:
    pass

logger = logging.getLogger(__name__)

# =============================================================================
# 4. Lean 4 Subprocess Driver & Strict Axiom Audit
# =============================================================================

_NO_AXIOMS_RE = re.compile(r"^'([^']+)'\s+does not depend on any axioms\s*$")
_DEP_AXIOMS_RE = re.compile(r"^'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]\s*$")
_DIAG_RE = re.compile(r"^.+?:(\d+):(\d+):\s*(error|warning):\s*(.+)$")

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
            return shutil.which("lake") is not None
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
            lean_file.write_text(bundle.lean_source, encoding="utf-8")

            if self.lake_project_dir is not None:
                cmd = ["lake", "env", "lean", str(lean_file)]
                cwd = str(self.lake_project_dir)
            else:
                cmd = [shutil.which(self.lean_binary) or self.lean_binary, str(lean_file)]
                cwd = tmpdir

            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                stdout, stderr = proc.communicate(timeout=self.timeout_sec)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.communicate()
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
            except BaseException:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                raise

        found_ax, forbidden, missing, diags = parse_lean_axioms_and_diagnostics(
            stdout, stderr, bundle.theorem_names
        )
        has_error_diag = any(d.get("severity") == "error" for d in diags)
        ok = (
            (proc.returncode == 0)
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
            returncode=proc.returncode,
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
            # Require valid passing commuting_checks, well-formed symbol_dictionary, and
            # genuine non-tautological polynomial equational validity_constraints.
            raw_checks = payload.get("commuting_checks")
            if not isinstance(raw_checks, list) or not raw_checks:
                raise ValueError(
                    "BridgeMorphism must carry non-empty commuting_checks before Lean 4 certification."
                )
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

            raw_syms = payload.get("symbol_dictionary", {})
            if not isinstance(raw_syms, dict):
                raise ValueError("BridgeMorphism symbol_dictionary must be a dict.")
            bridge_syms: set[str] = set()
            for s_lbl, s_raw in raw_syms.items():
                if isinstance(s_lbl, str) and s_lbl:
                    bridge_syms.add(s_lbl)
                s_ast = ExprAST.model_validate(s_raw)
                _collect_ast_symbols(s_ast, bridge_syms)

            raw_constraints = payload.get("validity_constraints", [])
            if not isinstance(raw_constraints, list) or not raw_constraints:
                raise ValueError(
                    "BridgeMorphism has no validity_constraints; refusing tautological FORMALLY_PROVEN."
                )
            if not bridge_syms:
                raise ValueError(
                    "BridgeMorphism symbol_dictionary is empty; refusing unlinked validity_constraints."
                )
            id_list: list[tuple[str, ExprAST, ExprAST]] = []
            for idx, raw_c in enumerate(raw_constraints):
                c_ast = ExprAST.model_validate(raw_c)
                if (
                    c_ast.op != "eq"
                    or len(c_ast.args) != 2
                    or not (_is_poly_expr_ast(c_ast.args[0]) and _is_poly_expr_ast(c_ast.args[1]))
                ):
                    raise ValueError(
                        f"BridgeMorphism validity_constraints[{idx}] is not a polynomial equality; "
                        "refusing partial FORMALLY_PROVEN."
                    )
                if c_ast.args[0] == c_ast.args[1]:
                    continue  # Skip trivial syntactic reflexivity
                c_syms: set[str] = set()
                _collect_ast_symbols(c_ast, c_syms)
                if not (c_syms & bridge_syms):
                    raise ValueError(
                        f"BridgeMorphism validity_constraints[{idx}] shares no symbols with "
                        "symbol_dictionary; refusing decoupled FORMALLY_PROVEN."
                    )
                id_list.append((f"constraint_{idx}", c_ast.args[0], c_ast.args[1]))
            if not id_list:
                raise ValueError(
                    "BridgeMorphism validity_constraints are all syntactically trivial (lhs == rhs); "
                    "refusing tautological FORMALLY_PROVEN."
                )
            return compile_expr_identities_bundle(id_list)
        raise ValueError(f"Lean4VerifierPlugin does not support artifact_kind={artifact_kind!r}.")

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

# =============================================================================
# 5. Drop-In VerificationGateDispatcher Extension & PostgreSQL Enqueue Helper
# =============================================================================

class Lean4EnabledGateDispatcher(VerificationGateDispatcher):
    """
    Drop-in replacement for VerificationGateDispatcher in blackboard_worker.py.
    Supports two-stage epistemic promotion:
      - Stage 1 (requested_gate='AUTO'): fast SymPy/GAP/PyTorch -> SYMBOLIC_PASS
      - Stage 2 (requested_gate='LEAN4'): Lean 4 kernel -> FORMALLY_PROVEN
    """

    def __init__(
        self,
        *,
        lean_plugin: Lean4VerifierPlugin | None = None,
        auto_promote_to_lean4: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.lean_plugin = lean_plugin or Lean4VerifierPlugin()
        self.auto_promote_to_lean4 = auto_promote_to_lean4

    def evaluate(
        self,
        *,
        canonical_hash: str,
        artifact_kind: ArtifactKind,
        payload: dict[str, Any],
        parents: Sequence[dict[str, Any]] = (),
        precision_floor: float | None = None,
        requested_gate: str = "AUTO",
        current_epistemic_state: str = "CONJECTURED",
        inline_lean4: bool | None = None,
    ) -> GateEvaluationResult:
        if requested_gate == "LEAN4":
            return self.lean_plugin.verify_artifact(
                canonical_hash=canonical_hash,
                artifact_kind=artifact_kind,
                payload=payload,
                current_epistemic_state=current_epistemic_state,
                require_symbolic_pass=True,
            )

        # Stage 1: run standard fast symbolic/numerical gate
        sym_res = super().evaluate(
            canonical_hash=canonical_hash,
            artifact_kind=artifact_kind,
            payload=payload,
            parents=parents,
            precision_floor=precision_floor,
        )

        # Optional inline upgrade to FORMALLY_PROVEN when Lean 4 is available
        use_inline = self.auto_promote_to_lean4 if inline_lean4 is None else inline_lean4
        inline_eligible = (
            sym_res.verdict == "PASS" and sym_res.granted_state == "SYMBOLIC_PASS"
        )
        if (
            use_inline
            and inline_eligible
            and self.lean_plugin.is_available()
        ):
            lean_res = self.lean_plugin.verify_artifact(
                canonical_hash=canonical_hash,
                artifact_kind=artifact_kind,
                payload=payload,
                current_epistemic_state=sym_res.granted_state or "SYMBOLIC_PASS",
                require_symbolic_pass=True,
            )
            if lean_res.verdict == "PASS":
                return replace(
                    lean_res,
                    derived_exprs=sym_res.derived_exprs,
                    elapsed_ms=sym_res.elapsed_ms + lean_res.elapsed_ms,
                )
            if lean_res.verdict == "FAIL":
                return lean_res
            logger.warning(
                "Lean 4 inline promotion for %s (%s) returned %s (keeping Stage-1 %s): %s",
                artifact_kind,
                canonical_hash[:12],
                lean_res.verdict,
                sym_res.granted_state,
                lean_res.counterexample_witness,
            )
            return sym_res

        return sym_res

async def enqueue_lean4_promotions(dsn: str, *, limit: int = 25) -> int:
    """
    Queue requested_gate='LEAN4' jobs in PostgreSQL for all SYMBOLIC_PASS
    artifacts that have not yet been formally verified by Lean 4.
    """
    if psycopg is None:
        raise ImportError("Install psycopg v3 (`pip install 'psycopg[binary]'`) to enqueue PostgreSQL jobs.")

    async with await psycopg.AsyncConnection.connect(dsn) as conn:
        async with conn.transaction():
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO verification_jobs (target_hash, requested_gate, priority)
                    SELECT a.canonical_hash, 'LEAN4', 90
                      FROM blackboard_artifacts a
                     WHERE (
                           (
                               a.epistemic_state = 'SYMBOLIC_PASS'
                               AND a.artifact_kind IN ('ALGEBRAIC_SPEC', 'DISCRETE_COMPLEX', 'DYNAMICAL_INVARIANT')
                           )
                           OR (
                               a.epistemic_state = 'SYMBOLIC_PASS'
                               AND a.artifact_kind = 'BRIDGE_MORPHISM'
                               AND jsonb_typeof(a.payload->'validity_constraints') = 'array'
                               AND jsonb_array_length(a.payload->'validity_constraints') > 0
                           )
                     )
                       AND NOT EXISTS (
                           SELECT 1
                             FROM verification_certificates c
                            WHERE c.target_hash = a.canonical_hash
                              AND c.verifier_engine = 'LEAN4'
                              AND c.verdict IN ('PASS', 'FAIL')
                       )
                     ORDER BY a.updated_at ASC
                     LIMIT %s
                    ON CONFLICT DO NOTHING
                    """,
                    (limit,),
                )
                inserted = cur.rowcount or 0
                if inserted > 0:
                    await cur.execute("SELECT pg_notify('blackboard_jobs', 'LEAN4_BATCH');")
                return inserted
