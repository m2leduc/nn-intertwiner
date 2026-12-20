"""Gate 1 static source scan, umbrella import sync, and Lake project layout integrity."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .auditor import LEAN4_PUBLICATION_AUDITOR_SOURCE
from .lake_reporting import timed_report
from .security import (
    render_lakefile_toml,
    scan_lean_source_static,
    verify_umbrella_imports,
)

_PRINT_AXIOMS_LINE_RE = re.compile(r"^#print\s+axioms\s+[A-Za-z_][A-Za-z0-9_.]*$")


def _validate_audit_axioms_file(
    audit_axioms_path: Path,
    *,
    lib_name: str,
    violations: list[dict[str, Any]],
    template_violations: list[str],
) -> bool:
    """Statically scan AuditAxioms.lean and enforce its strict import + #print axioms grammar."""
    if not audit_axioms_path.is_file():
        template_violations.append("AuditAxioms.lean missing")
        return False

    audit_src = audit_axioms_path.read_text(encoding="utf-8")
    violations.extend(
        scan_lean_source_static(audit_src, allow_approved_limits=False, file_label="AuditAxioms.lean")
    )
    expected_import = f"import {lib_name}"
    import_count = 0
    print_count = 0
    for lineno, raw_line in enumerate(audit_src.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line == expected_import:
            import_count += 1
        elif _PRINT_AXIOMS_LINE_RE.fullmatch(line):
            print_count += 1
        else:
            template_violations.append(
                f"AuditAxioms.lean:{lineno} contains disallowed line outside "
                f"`import {lib_name}` / `#print axioms <ident>` grammar"
            )
    if import_count != 1:
        template_violations.append(
            f"AuditAxioms.lean must contain exactly one `{expected_import}` line (found {import_count})"
        )
    if print_count == 0:
        template_violations.append("AuditAxioms.lean must contain at least one `#print axioms` directive")
    return True


@timed_report
def _run_gate1_static(lake_dir: Path, *, lib_name: str = "IntertwinerProofs") -> dict[str, Any]:
    """Gate 1: comment-stripped static scan + umbrella root import sync + Lake root/audit integrity."""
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

    if (lake_dir / "lakefile.lean").exists():
        template_violations.append("Rogue lakefile.lean is forbidden alongside lakefile.toml")

    allowed_root_lean = {f"{lib_name}.lean", "AuditAxioms.lean"}
    for root_lean in sorted(lake_dir.glob("*.lean")):
        if root_lean.name not in allowed_root_lean and root_lean.name != "lakefile.lean":
            template_violations.append(f"Unexpected root Lean file: {root_lean.name}")

    scanned_count = len(targets)
    if _validate_audit_axioms_file(
        lake_dir / "AuditAxioms.lean",
        lib_name=lib_name,
        violations=violations,
        template_violations=template_violations,
    ):
        scanned_count += 1

    audit_dir = lake_dir / "Audit"
    auditor_path = audit_dir / "PublicationAudit.lean"
    if not auditor_path.is_file():
        template_violations.append("Audit/PublicationAudit.lean missing")
    elif auditor_path.read_text(encoding="utf-8") != LEAN4_PUBLICATION_AUDITOR_SOURCE:
        template_violations.append("Audit/PublicationAudit.lean differs from canonical auditor template")
    if audit_dir.is_dir():
        for extra_audit in sorted(audit_dir.rglob("*.lean")):
            if extra_audit != auditor_path:
                rel_extra = extra_audit.relative_to(lake_dir).as_posix()
                template_violations.append(f"Unexpected Lean file under Audit/: {rel_extra}")

    ok = bool(targets) and not violations and not missing_imports and not template_violations
    return {
        "ok": ok,
        "scanned_files": scanned_count,
        "static_violations": violations,
        "missing_umbrella_imports": missing_imports,
        "template_violations": template_violations,
    }


__all__ = ["_run_gate1_static", "_validate_audit_axioms_file"]
