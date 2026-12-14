from __future__ import annotations

import json
import logging
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from intertwiner._shared import run_sandboxed_subprocess

from .auditor import LEAN4_PUBLICATION_AUDITOR_SOURCE
from .plugin import parse_lean_axioms_and_diagnostics
from .security import (
    LEAN_TOOLCHAIN,
    STRICT_LEAN_CLI_FLAGS,
    render_lakefile_toml,
    scan_lean_source_static,
    verify_umbrella_imports,
)

logger = logging.getLogger(__name__)

_LEAN_VER_RE = re.compile(r"version\s+(\d+\.\d+\.\d+(?:-[^\s,)]+)?)")
_PARANOID_CHECKERS: tuple[str, ...] = (
    "leanchecker-paranoid",
    "lean4lean",
    "nanoda",
    "con-leche",
    "con-ron",
)


def _detect_lean_toolchain(lean_binary: str = "lean", *, strict: bool = False) -> str:
    """
    Detect the local Lean 4 toolchain version, falling back to pinned `LEAN_TOOLCHAIN`.
    Warns (or raises ValueError under `strict=True`) if the detected binary mismatches the pin.
    """
    lean_exe = shutil.which(lean_binary) or lean_binary
    detected: str | None = None
    try:
        res = run_sandboxed_subprocess([lean_exe, "--version"], timeout_sec=10.0)
        if not res.timed_out and res.returncode == 0 and (m := _LEAN_VER_RE.search(res.stdout)):
            detected = f"leanprover/lean4:v{m.group(1)}"
    except OSError:
        detected = None

    if detected is None:
        if strict:
            raise ValueError(
                f"Unable to detect local Lean 4 toolchain from {lean_binary!r}; "
                f"expected pinned {LEAN_TOOLCHAIN!r}."
            )
        return LEAN_TOOLCHAIN

    if detected != LEAN_TOOLCHAIN:
        if strict:
            raise ValueError(
                f"Local Lean 4 toolchain {detected!r} does not match pinned {LEAN_TOOLCHAIN!r}."
            )
        logger.warning(
            "Local Lean 4 toolchain %s differs from pinned %s.",
            detected,
            LEAN_TOOLCHAIN,
        )
    return detected


def _run_gate1_static(lake_dir: Path, *, lib_name: str = "IntertwinerProofs") -> dict[str, Any]:
    """Gate 1: comment-stripped static scan + umbrella root import sync."""
    lib_dir = lake_dir / lib_name
    root_file = lake_dir / f"{lib_name}.lean"
    targets: list[Path] = []
    if root_file.is_file():
        targets.append(root_file)
    if lib_dir.is_dir():
        targets.extend(sorted(lib_dir.rglob("*.lean")))

    violations: list[dict[str, Any]] = []
    for path in targets:
        rel = path.relative_to(lake_dir).as_posix()
        src = path.read_text(encoding="utf-8")
        violations.extend(scan_lean_source_static(src, allow_approved_limits=True, file_label=rel))

    missing_imports = verify_umbrella_imports(lake_dir, lib_name=lib_name)
    template_violations: list[str] = []
    lakefile_path = lake_dir / "lakefile.toml"
    expected_toml = render_lakefile_toml(lib_name=lib_name, include_auditor=True)
    if not lakefile_path.is_file():
        template_violations.append("lakefile.toml missing")
    elif lakefile_path.read_text(encoding="utf-8") != expected_toml:
        template_violations.append("lakefile.toml differs from canonical strict template")

    auditor_path = lake_dir / "Audit" / "PublicationAudit.lean"
    if auditor_path.is_file() and auditor_path.read_text(encoding="utf-8") != LEAN4_PUBLICATION_AUDITOR_SOURCE:
        template_violations.append("Audit/PublicationAudit.lean differs from canonical auditor template")

    ok = bool(targets) and not violations and not missing_imports and not template_violations
    return {
        "ok": ok,
        "scanned_files": len(targets),
        "static_violations": violations,
        "missing_umbrella_imports": missing_imports,
        "template_violations": template_violations,
    }


def _run_gate2_build(lake_exe: str, lake_dir: Path, *, timeout_sec: float) -> dict[str, Any]:
    """Gate 2: warnings-as-errors Lake build (`lake --wfail build --no-ansi`)."""
    proc = run_sandboxed_subprocess(
        [lake_exe, "--wfail", "build", "--no-ansi"],
        cwd=lake_dir,
        timeout_sec=timeout_sec,
    )
    if proc.timed_out:
        return {
            "ok": False,
            "returncode": -1,
            "error": f"`lake --wfail build --no-ansi` timed out after {timeout_sec}s.",
            "diagnostics": [],
        }
    _, _, _, diags = parse_lean_axioms_and_diagnostics(proc.stdout, proc.stderr, ())
    if proc.returncode != 0 and not diags:
        diags = [
            {"severity": "error", "message": ln.strip()}
            for ln in (proc.stdout + "\n" + proc.stderr).splitlines()
            if "error:" in ln.lower() or "warning:" in ln.lower() or "timeout" in ln.lower()
        ][:20]
    has_diag_fail = any(d.get("severity") in {"error", "warning"} for d in diags)
    return {
        "ok": proc.returncode == 0 and not has_diag_fail,
        "returncode": proc.returncode,
        "diagnostics": diags[:20],
    }


def _extract_last_json_object(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                parsed = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
    return None


def _run_gate3_audit(
    lake_exe: str,
    lake_dir: Path,
    *,
    strict_guards: bool,
    timeout_sec: float,
    expected_theorems: Sequence[str] | None,
    lib_name: str,
) -> dict[str, Any]:
    """Gate 3: out-of-process native Lean auditor + secondary `#print axioms` cross-check."""
    auditor_src = lake_dir / "Audit" / "PublicationAudit.lean"
    audit_axioms_file = lake_dir / "AuditAxioms.lean"
    native_result: dict[str, Any] | None = None
    native_ok = False

    if auditor_src.is_file():
        b_proc = run_sandboxed_subprocess(
            [lake_exe, "--wfail", "build", "--no-ansi", "publication_audit"],
            cwd=lake_dir,
            timeout_sec=timeout_sec,
        )
        if b_proc.timed_out or b_proc.returncode != 0:
            native_ok = False
            native_result = {
                "ok": False,
                "returncode": -1 if b_proc.timed_out else b_proc.returncode,
                "error": (
                    f"`lake --wfail build publication_audit` timed out after {timeout_sec}s."
                    if b_proc.timed_out
                    else (b_proc.stderr or b_proc.stdout).strip()[:400]
                ),
            }
        else:
            cmd = [lake_exe, "exe", "publication_audit"]
            if strict_guards:
                cmd.append("--strict-guards")
            cmd.append(lib_name)
            run_proc = run_sandboxed_subprocess(cmd, cwd=lake_dir, timeout_sec=timeout_sec)
            if run_proc.timed_out:
                native_ok = False
                native_result = {
                    "ok": False,
                    "returncode": -1,
                    "error": f"`lake exe publication_audit` timed out after {timeout_sec}s.",
                }
            else:
                parsed = _extract_last_json_object(run_proc.stdout)
                if parsed is None:
                    native_ok = False
                    native_result = {
                        "ok": False,
                        "returncode": run_proc.returncode,
                        "error": "Native auditor did not emit valid JSON.",
                        "stdout": run_proc.stdout[:400],
                        "stderr": run_proc.stderr[:400],
                    }
                else:
                    native_ok = (
                        run_proc.returncode == 0
                        and bool(parsed.get("ok", False))
                        and int(parsed.get("checked_theorems", 0)) > 0
                    )
                    native_result = {**parsed, "returncode": run_proc.returncode}
    else:
        native_result = {
            "ok": False,
            "error": "Missing required Audit/PublicationAudit.lean in Lake project.",
        }

    crosscheck_ok = False
    found_ax: dict[str, frozenset[str]] = {}
    forbidden: dict[str, list[str]] = {}
    missing: tuple[str, ...] = ()
    diags: list[dict[str, Any]] = []
    crosscheck_rc: int | None = None

    if audit_axioms_file.is_file():
        ax_proc = run_sandboxed_subprocess(
            [lake_exe, "env", "lean", *STRICT_LEAN_CLI_FLAGS, str(audit_axioms_file)],
            cwd=lake_dir,
            timeout_sec=timeout_sec,
        )
        if ax_proc.timed_out:
            crosscheck_ok = False
            diags = [{"severity": "error", "message": f"AuditAxioms.lean timed out after {timeout_sec}s."}]
        else:
            crosscheck_rc = ax_proc.returncode
            found_ax, forbidden, missing, diags = parse_lean_axioms_and_diagnostics(
                ax_proc.stdout, ax_proc.stderr, expected_theorems or ()
            )
            has_diag_fail = any(d.get("severity") in {"error", "warning"} for d in diags)
            crosscheck_ok = (
                ax_proc.returncode == 0
                and not forbidden
                and not missing
                and not has_diag_fail
            )
    else:
        diags = [{"severity": "error", "message": "Missing required AuditAxioms.lean in Lake project."}]

    if not auditor_src.is_file() and not audit_axioms_file.is_file():
        return {
            "ok": False,
            "error": "Neither Audit/PublicationAudit.lean nor AuditAxioms.lean found in Lake project.",
            "verified_theorems_count": 0,
            "forbidden_axioms": {},
            "missing_theorems": list(expected_theorems or ()),
            "junk_value_findings": [],
            "diagnostics": [],
        }

    merged_forbidden = dict(forbidden)
    if native_result and isinstance(native_result.get("forbidden_axioms"), dict):
        for k, v in native_result["forbidden_axioms"].items():
            merged_forbidden[str(k)] = list(v)

    verified_count = (
        int(native_result["checked_theorems"])
        if native_result and "checked_theorems" in native_result
        else len(found_ax)
    )
    junk_findings = (
        list(native_result["junk_value_findings"])
        if native_result and isinstance(native_result.get("junk_value_findings"), list)
        else []
    )
    return {
        "ok": native_ok and crosscheck_ok and verified_count > 0 and not merged_forbidden and not missing,
        "native_audit": native_result,
        "axiom_print_returncode": crosscheck_rc,
        "verified_theorems_count": verified_count,
        "axiom_print_theorems_count": len(found_ax),
        "forbidden_axioms": merged_forbidden,
        "missing_theorems": list(missing),
        "junk_value_findings": junk_findings,
        "diagnostics": diags[:20],
    }


def _parse_paranoid_checkers(combined_output: str, *, overall_ok: bool) -> dict[str, str]:
    statuses: dict[str, str] = {}
    lower = combined_output.lower()
    for checker in _PARANOID_CHECKERS:
        if checker in lower:
            if overall_ok:
                statuses[checker] = "PASS"
            else:
                # Inspect lines mentioning this checker
                lines = [ln for ln in lower.splitlines() if checker in ln]
                failed = any("error" in ln or "fail" in ln for ln in lines)
                statuses[checker] = "FAIL" if failed else "OBSERVED"
        else:
            statuses[checker] = "NOT_OBSERVED"
    return statuses


def _run_gate4_paranoid(
    lake_exe: str,
    lake_dir: Path,
    *,
    allow_no_sandbox: bool,
    timeout_sec: float,
) -> dict[str, Any]:
    """Gate 4: independent multi-kernel replay via `lake check --paranoid`."""
    cmd = [lake_exe, "check", "--paranoid"]
    if allow_no_sandbox:
        cmd.append("--inadvisably-no-sandbox")
    proc = run_sandboxed_subprocess(cmd, cwd=lake_dir, timeout_sec=timeout_sec)
    if proc.timed_out:
        return {
            "ok": False,
            "status": "TIMEOUT",
            "sandbox_disabled": allow_no_sandbox,
            "returncode": -1,
            "error": f"`{' '.join(cmd[1:])}` timed out after {timeout_sec}s.",
            "checkers": {},
        }

    combined = f"{proc.stdout}\n{proc.stderr}"
    lower = combined.lower()
    is_bwrap_blocked = (
        not allow_no_sandbox
        and proc.returncode != 0
        and (
            "bwrap:" in lower
            or "user namespace" in lower
            or "no permissions to create new namespace" in lower
            or "bubblewrap" in lower
        )
    )
    if is_bwrap_blocked:
        return {
            "ok": False,
            "status": "UNDECIDED_SANDBOX_UNAVAILABLE",
            "sandbox_disabled": False,
            "returncode": proc.returncode,
            "error": (
                "Host environment blocks unprivileged bwrap user namespaces for `lake check --paranoid`; "
                "run on a userns-enabled host or pass explicit `--allow-no-sandbox`."
            ),
            "detail": combined.strip()[:400],
            "checkers": {},
        }

    ok = proc.returncode == 0
    return {
        "ok": ok,
        "status": "PASS" if ok else "FAIL",
        "sandbox_disabled": allow_no_sandbox,
        "returncode": proc.returncode,
        "checkers": _parse_paranoid_checkers(combined, overall_ok=ok),
        "detail": "" if ok else combined.strip()[:500],
    }


def verify_lake_project(
    lake_dir: str | Path,
    *,
    paranoid: bool = True,
    allow_no_sandbox: bool = False,
    strict_guards: bool = True,
    strict_toolchain: bool = False,
    lean_binary: str = "lean",
    timeout_sec: float = 180.0,
    expected_theorems: Sequence[str] | None = None,
    lib_name: str = "IntertwinerProofs",
) -> dict[str, Any]:
    """
    Run the 4-gate Lean 4 verification pipeline on an exported Lake project:
      Gate 1: comment-stripped static scan + umbrella import sync
      Gate 2: `lake --wfail build --no-ansi`
      Gate 3: out-of-process native auditor (`publication_audit`) + `#print axioms` cross-check
      Gate 4: `lake check --paranoid` multi-kernel replay (enabled by default per D3)
    """
    out_path = Path(lake_dir).resolve()
    tc_file = out_path / "lean-toolchain"
    project_tc = tc_file.read_text(encoding="utf-8").strip() if tc_file.is_file() else ""
    if strict_toolchain:
        detected_tc = _detect_lean_toolchain(lean_binary, strict=True)
        if project_tc and project_tc != LEAN_TOOLCHAIN:
            raise ValueError(
                f"Project lean-toolchain {project_tc!r} does not match pinned {LEAN_TOOLCHAIN!r}."
            )
    else:
        detected_tc = _detect_lean_toolchain(lean_binary, strict=False)

    report: dict[str, Any] = {
        "lake_dir": str(out_path),
        "toolchain": project_tc or detected_tc,
        "pinned_toolchain": LEAN_TOOLCHAIN,
        "paranoid_enabled": paranoid,
        "sandbox_disabled": allow_no_sandbox,
        "strict_guards": strict_guards,
        "gates": {},
    }

    gate1 = _run_gate1_static(out_path, lib_name=lib_name)
    report["gates"]["gate1_static"] = gate1
    if not gate1["ok"]:
        report.update({
            "ok": False,
            "lake_build_ok": False,
            "verified_theorems_count": 0,
            "forbidden_axioms": {},
            "missing_theorems": list(expected_theorems or ()),
            "error": "Gate 1 static source scan or umbrella import sync failed.",
        })
        return report

    lake_exe = shutil.which("lake")
    if lake_exe is None:
        report.update({
            "ok": False, "lake_build_ok": False, "verified_theorems_count": 0,
            "forbidden_axioms": {}, "missing_theorems": list(expected_theorems or ()),
            "error": "`lake` binary not found on PATH.",
        })
        return report

    gate2 = _run_gate2_build(lake_exe, out_path, timeout_sec=timeout_sec)
    report["gates"]["gate2_build"] = gate2
    if not gate2["ok"]:
        report.update({
            "ok": False, "lake_build_ok": False, "lake_returncode": gate2.get("returncode", -1),
            "verified_theorems_count": 0, "forbidden_axioms": {},
            "missing_theorems": list(expected_theorems or ()), "diagnostics": gate2.get("diagnostics", []),
            **({"error": gate2["error"]} if "error" in gate2 else {}),
        })
        return report

    gate3 = _run_gate3_audit(
        lake_exe, out_path, strict_guards=strict_guards, timeout_sec=timeout_sec,
        expected_theorems=expected_theorems, lib_name=lib_name,
    )
    report["gates"]["gate3_audit"] = gate3
    if not gate3["ok"]:
        report.update({
            "ok": False, "lake_build_ok": False, "lake_returncode": gate3.get("axiom_print_returncode", 1),
            "verified_theorems_count": gate3.get("verified_theorems_count", 0),
            "forbidden_axioms": gate3.get("forbidden_axioms", {}),
            "missing_theorems": gate3.get("missing_theorems", []),
            "junk_value_findings": gate3.get("junk_value_findings", []),
            "diagnostics": gate3.get("diagnostics", []),
        })
        return report

    if paranoid:
        gate4 = _run_gate4_paranoid(
            lake_exe,
            out_path,
            allow_no_sandbox=allow_no_sandbox,
            timeout_sec=timeout_sec,
        )
        report["gates"]["gate4_paranoid"] = gate4
        gate4_ok = bool(gate4["ok"])
    else:
        report["gates"]["gate4_paranoid"] = {
            "ok": True,
            "status": "SKIPPED",
            "reason": "disabled_by_flag",
            "sandbox_disabled": False,
        }
        gate4_ok = True

    overall_ok = gate1["ok"] and gate2["ok"] and gate3["ok"] and gate4_ok
    report.update({
        "ok": overall_ok,
        "lake_build_ok": overall_ok,
        "lake_returncode": 0 if overall_ok else int(report["gates"]["gate4_paranoid"].get("returncode", 1)),
        "verified_theorems_count": gate3.get("verified_theorems_count", 0),
        "forbidden_axioms": gate3.get("forbidden_axioms", {}),
        "missing_theorems": gate3.get("missing_theorems", []),
        "junk_value_findings": gate3.get("junk_value_findings", []),
        "diagnostics": gate3.get("diagnostics", []),
    })
    return report


__all__ = [
    "_detect_lean_toolchain",
    "verify_lake_project",
]
