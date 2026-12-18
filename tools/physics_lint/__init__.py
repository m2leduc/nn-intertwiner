"""Physics & numerics lint rules for ``nn-intertwiner`` (CI-enforced through pytest).

Agents / developers: ``python -m tools.physics_lint`` (add ``--json`` for machine output).
"""

from __future__ import annotations

from .allowlist import ALLOWLIST, AllowEntry
from .rules import RULE_MESSAGES, Finding, check_python_source, check_sql_source
from .scan import ScanReport, apply_allowlist, scan_repository

__all__ = [
    "ALLOWLIST",
    "RULE_MESSAGES",
    "AllowEntry",
    "Finding",
    "ScanReport",
    "apply_allowlist",
    "check_python_source",
    "check_sql_source",
    "scan_repository",
]
