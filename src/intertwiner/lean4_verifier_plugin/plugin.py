from __future__ import annotations

import hashlib
import logging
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

from intertwiner._shared import run_sandboxed_subprocess, sanitize_subprocess_env
from intertwiner.blackboard_worker import (
    ArtifactKind,
    GateEvaluationResult,
)

from .algebraic_compiler import has_dynkin_label_spectrum
from .bridge_compiler import compile_bridge_morphism_bundle
from .compilers import (
    LeanObligationBundle,
    compile_algebraic_spec_obligations,
    compile_discrete_complex_obligations,
    compile_dynamical_invariant_obligations,
)
from .olean_cache import (
    classify_lean_resource_exhaustion,
    prepare_cached_lean_source,
)
from .prelude import ALLOWED_KERNEL_AXIOMS
from .security import STRICT_LEAN_CLI_FLAGS, scan_lean_source_static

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
    static_violations: tuple[dict[str, Any], ...] = ()


_EXEC_ERR_TOKENS: tuple[str, ...] = (
    "unknown package", "unknown module", "invalid .olean", "olean",
    "elan:", "lake:", "toolchain", "no such file", "permission denied",
    "unknown option", "failed to read", "cannot find",
)


def _is_lean_exec_env_error(report: LeanRunReport) -> bool:
    """Detect non-proof CLI/loader/Lake environment errors before elaboration."""
    if report.returncode == 0 or report.diagnostics or report.theorem_axioms or report.forbidden_axioms_found:
        return False
    blob = f"{report.stderr}\n{report.stdout}".lower()
    return any(tok in blob for tok in _EXEC_ERR_TOKENS)


def _is_warning_rejection(report: LeanRunReport) -> bool:
    """Return True when failure was caused by a compiler/linter warning (warnings-as-errors)."""
    if any(d.get("severity") == "warning" for d in report.diagnostics):
        return True
    warning_markers = (
        "is not explicitly referenced",
        "unused variable",
        "this linter can be disabled",
    )
    diag_blob = "\n".join(str(d.get("message", "")) for d in report.diagnostics).lower()
    out_blob = f"{diag_blob}\n{report.stdout}\n{report.stderr}".lower()
    return any(marker in out_blob for marker in warning_markers)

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
    for thm, ax_set in found_axioms.items():
        disallowed = sorted(ax_set - ALLOWED_KERNEL_AXIOMS)
        if disallowed:
            forbidden[thm] = disallowed

    missing: list[str] = [thm for thm in expected_theorems if thm not in found_axioms]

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

        static_viols = scan_lean_source_static(bundle.lean_source, file_label="Obligation.lean")
        if static_viols:
            log_hash = hashlib.sha256(
                (bundle.lean_source + "\nSTATIC_SCAN_REJECTED").encode("utf-8")
            ).hexdigest()
            return LeanRunReport(
                ok=False,
                timed_out=False,
                returncode=-1,
                theorem_axioms={},
                forbidden_axioms_found={},
                missing_theorems=bundle.theorem_names,
                diagnostics=[
                    {
                        "line": int(v["line"]),
                        "col": 1,
                        "severity": "error",
                        "message": f"Static scan rejected token {v['token']!r}: {v['reason']}",
                    }
                    for v in static_viols
                ],
                stdout="",
                stderr="",
                proof_log_hash=log_hash,
                static_violations=tuple(static_viols),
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
                cmd = ["lake", "env", "lean", *STRICT_LEAN_CLI_FLAGS, str(lean_file)]
                cwd = str(self.lake_project_dir)
            else:
                lean_exe = shutil.which(self.lean_binary) or self.lean_binary
                effective_src, cache_root = prepare_cached_lean_source(
                    bundle.lean_source,
                    lean_exe=lean_exe,
                    timeout_sec=self.timeout_sec,
                )
                lean_file.write_text(effective_src, encoding="utf-8")
                cmd = [lean_exe, *STRICT_LEAN_CLI_FLAGS, str(lean_file)]
                cwd = tmpdir
                if cache_root is not None:
                    sub_env = sanitize_subprocess_env()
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
        has_error_or_warning_diag = any(d.get("severity") in {"error", "warning"} for d in diags)
        ok = (
            (res.returncode == 0)
            and (not forbidden)
            and (not missing)
            and (not has_error_or_warning_diag)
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
        return compile_bridge_morphism_bundle(payload)

    def verify_artifact(
        self,
        *,
        canonical_hash: str,
        artifact_kind: ArtifactKind,
        payload: dict[str, Any],
        current_epistemic_state: str = "CONJECTURED",
        require_symbolic_pass: bool = True,
        parents: Sequence[dict[str, Any]] | None = None,
        require_gap_provenance: bool = False,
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

        # Provenance boundary: legacy pre-computed scalar anomaly-sum specs trust externally
        # supplied per-multiplet invariants and therefore require a SYMBOLIC_PASS GAP/SLA parent.
        # Dynkin-label spectra bypass this gate because `prelude_rep.py` evaluates Bourbaki
        # Weyl/Dynkin/Okubo invariants inside Lean (exact-divisibility + reflection soundness);
        # UV->IR branching provenance itself remains anchored by GAP/SLA when parent chains exist.
        if artifact_kind == "ALGEBRAIC_SPEC" and require_gap_provenance and not has_dynkin_label_spectrum(payload):
            has_gap_parent = any(
                str(p.get("epistemic_state", "")) in ("SYMBOLIC_PASS", "FORMALLY_PROVEN")
                and (
                    str(p.get("artifact_kind", "")) == "SYMMETRY_CHAIN"
                    or str(p.get("producer_module", "")) in ("gap_sla_branching", "gap_sla_chain", "gap_lie_verifier")
                )
                for p in (parents or ())
            )
            if not has_gap_parent:
                return GateEvaluationResult(
                    target_hash=canonical_hash,
                    verifier_engine="LEAN4",
                    verdict="UNDECIDED",
                    granted_state=None,
                    checked_axioms=["REQUIRES_GAP_SLA_PROVENANCE"],
                    proof_or_log_hash=hashlib.sha256(
                        f"gap_prov:{canonical_hash}".encode()
                    ).hexdigest(),
                    counterexample_witness={
                        "violation": "MISSING_GAP_SLA_PROVENANCE",
                        "detail": (
                            "Legacy scalar ALGEBRAIC_SPEC FORMALLY_PROVEN promotion requires a "
                            "SYMBOLIC_PASS GAP/SLA parent artifact (or an explicit Dynkin-label "
                            "spectrum certified via prelude_rep.py)."
                        ),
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

        if report.static_violations:
            return GateEvaluationResult(
                target_hash=canonical_hash,
                verifier_engine="LEAN4",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=list(bundle.checked_axioms),
                proof_or_log_hash=report.proof_log_hash,
                counterexample_witness={
                    "violation": "LEAN4_FORBIDDEN_TOKEN",
                    "static_violations": list(report.static_violations),
                    "diagnostics": report.diagnostics[:10],
                },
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
            if _is_lean_exec_env_error(report):
                return GateEvaluationResult(
                    target_hash=canonical_hash,
                    verifier_engine="LEAN4",
                    verdict="UNDECIDED",
                    granted_state=None,
                    checked_axioms=list(bundle.checked_axioms),
                    proof_or_log_hash=report.proof_log_hash,
                    counterexample_witness={
                        "violation": "LEAN4_EXECUTION_ERROR",
                        "returncode": report.returncode,
                        "stderr_tail": report.stderr.strip()[-400:],
                        "stdout_tail": report.stdout.strip()[-400:],
                    },
                    elapsed_ms=elapsed,
                )
            if report.forbidden_axioms_found:
                violation = "UNTRUSTED_AXIOM_DETECTED"
            elif _is_warning_rejection(report):
                violation = "LEAN4_WARNING_REJECTED"
            elif report.missing_theorems:
                violation = "MISSING_PROOF_OBLIGATION"
            else:
                violation = "LEAN4_PROOF_REJECTED"
            witness_out: dict[str, Any] = {
                "violation": violation,
                "returncode": report.returncode,
                "forbidden_axioms": report.forbidden_axioms_found,
                "missing_theorems": list(report.missing_theorems),
                "diagnostics": report.diagnostics[:10],
            }
            if not report.diagnostics:
                if report.stderr.strip():
                    witness_out["stderr_tail"] = report.stderr.strip()[-400:]
                if report.stdout.strip():
                    witness_out["stdout_tail"] = report.stdout.strip()[-400:]
            return GateEvaluationResult(
                target_hash=canonical_hash,
                verifier_engine="LEAN4",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=list(bundle.checked_axioms),
                proof_or_log_hash=report.proof_log_hash,
                counterexample_witness=witness_out,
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
