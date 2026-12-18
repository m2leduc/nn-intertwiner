"""Repository scan driver: apply rules, subtract the reviewed allow-list, report stale entries."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .allowlist import ALLOWLIST, AllowEntry
from .rules import Finding, check_python_source, check_sql_source

__all__ = ["PY_ROOTS", "SQL_ROOTS", "ScanReport", "apply_allowlist", "scan_repository"]

PY_ROOTS: tuple[str, ...] = ("src/intertwiner", "scripts")
SQL_ROOTS: tuple[str, ...] = ("src/intertwiner/sql",)
_MIN_REASON_LEN = 20


@dataclass(frozen=True)
class ScanReport:
    violations: tuple[Finding, ...]
    allowed: tuple[Finding, ...]
    stale_entries: tuple[AllowEntry, ...]
    invalid_entries: tuple[AllowEntry, ...]

    @property
    def ok(self) -> bool:
        return not (self.violations or self.stale_entries or self.invalid_entries)


def apply_allowlist(findings: Sequence[Finding], allowlist: Sequence[AllowEntry]) -> ScanReport:
    """Split findings into violations / allowed and detect stale or unjustified entries."""
    invalid = tuple(e for e in allowlist if len(e.reason.strip()) < _MIN_REASON_LEN)
    valid = {e.key: e for e in allowlist if e not in invalid}
    violations: list[Finding] = []
    allowed: list[Finding] = []
    used: set[tuple[str, str, str, str]] = set()
    for f in sorted(findings):
        key = (f.rule_id, f.path, f.scope, f.detail)
        if key in valid:
            allowed.append(f)
            used.add(key)
        else:
            violations.append(f)
    stale = tuple(e for k, e in valid.items() if k not in used)
    return ScanReport(tuple(violations), tuple(allowed), stale, invalid)


def _collect(root: Path) -> list[Finding]:
    findings: list[Finding] = []
    for rel_root in PY_ROOTS:
        for path in sorted((root / rel_root).rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            findings.extend(check_python_source(path.read_text(encoding="utf-8"), rel))
    for rel_root in SQL_ROOTS:
        for path in sorted((root / rel_root).rglob("*.sql")):
            rel = path.relative_to(root).as_posix()
            findings.extend(check_sql_source(path.read_text(encoding="utf-8"), rel))
    return findings


def scan_repository(root: Path, allowlist: Sequence[AllowEntry] = ALLOWLIST) -> ScanReport:
    """Scan ``PY_ROOTS`` / ``SQL_ROOTS`` under ``root`` against ``allowlist``."""
    return apply_allowlist(_collect(root), allowlist)
