"""CLI: ``python -m tools.physics_lint [--root DIR] [--json] [--no-allowlist]``; exit 1 on violations."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from .allowlist import ALLOWLIST
from .scan import ScanReport, scan_repository


def _render_text(report: ScanReport) -> str:
    lines = [f"{f.path}:{f.line}: {f.rule_id} [{f.scope}] {f.detail} -- {f.message}" for f in report.violations]
    lines += [f"STALE allow-list entry: {e.key}" for e in report.stale_entries]
    invalid_counts = Counter(e.key for e in report.invalid_entries)
    for key, count in invalid_counts.items():
        problem = f"duplicate key, {count} entries" if count > 1 else "reason too short"
        lines.append(f"INVALID allow-list entry ({problem}): {key}")
    lines.append(
        f"physics-lint: {len(report.violations)} violation(s), {len(report.allowed)} allow-listed, "
        f"{len(report.stale_entries)} stale, {len(report.invalid_entries)} invalid"
    )
    return "\n".join(lines)


def _render_json(report: ScanReport) -> str:
    payload = {
        "violations": [
            {"rule_id": f.rule_id, "path": f.path, "line": f.line, "scope": f.scope,
             "detail": f.detail, "message": f.message}
            for f in report.violations
        ],
        "allowed_count": len(report.allowed),
        "stale_entries": [list(e.key) for e in report.stale_entries],
        "invalid_entries": [list(e.key) for e in report.invalid_entries],
    }
    return json.dumps(payload, indent=2, allow_nan=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.physics_lint", description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root (default: cwd).")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    parser.add_argument(
        "--no-allowlist", action="store_true", help="Report every finding, ignoring reviewed exceptions."
    )
    args = parser.parse_args(argv)
    allowlist = () if args.no_allowlist else ALLOWLIST
    report = scan_repository(args.root.resolve(), allowlist=allowlist)
    sys.stdout.write((_render_json(report) if args.json else _render_text(report)) + "\n")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
