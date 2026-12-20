"""Diagnostic metadata for the Lake pipeline. Gate verdicts remain with the verifier."""
from __future__ import annotations

import re
from collections.abc import Callable
from functools import wraps
from time import perf_counter_ns
from typing import Any

from intertwiner._shared import SubprocessExecutionResult

_CHECKERS = ("leanchecker-paranoid", "lean4lean", "nanoda", "con-leche", "con-ron")
_TAIL_CHARS = 2048
_CREDENTIAL = re.compile(r"password\s*=|postgres(?:ql)?://", re.IGNORECASE)


def timed_report[**P](fn: Callable[P, dict[str, Any]]) -> Callable[P, dict[str, Any]]:
    """Measure wall time, including subprocess waits and early failure returns."""
    @wraps(fn)
    def measured(*args: P.args, **kwargs: P.kwargs) -> dict[str, Any]:
        start = perf_counter_ns()
        report = fn(*args, **kwargs)
        report["elapsed_ms"] = (perf_counter_ns() - start) / 1_000_000
        return report

    return measured


def _tail(stream: str) -> str:
    # Check before truncation so even a long quoted libpq password cannot leak.
    if _CREDENTIAL.search(stream):
        return "[redacted]"
    return stream[-_TAIL_CHARS:]


def timeout_details(proc: SubprocessExecutionResult) -> dict[str, str]:
    return {"status": "TIMEOUT", "stdout_tail": _tail(proc.stdout), "stderr_tail": _tail(proc.stderr)}


def _parse_paranoid_checkers(combined_output: str, *, overall_ok: bool) -> dict[str, str]:
    """Read explicit kernel events from Lake's Check.lean, independent of stream order."""
    lines = {line.strip().lower() for line in combined_output.splitlines()}
    statuses: dict[str, str] = {}
    for checker in _CHECKERS:
        names = (checker, "lean paranoid") if checker == "leanchecker-paranoid" else (checker,)
        # A started kernel or a passing process alone does not establish acceptance.
        if any(
            f"{name} kernel rejected the solution" in lines
            or f"error while interacting with {name} kernel" in lines
            or f"{name} fail" in lines
            or f"{name} failed" in lines
            for name in names
        ):
            status = "FAIL"
        elif any(f"{name} kernel accepts the solution" in lines for name in names):
            status = "PASS"
        elif overall_ok and any(f"{name} ok" in lines for name in names):
            status = "PASS"
        elif any(f"running {name} kernel on solution" in lines or f"{name} ok" in lines for name in names):
            status = "OBSERVED"
        else:
            status = "NOT_OBSERVED"
        statuses[checker] = status
    return statuses
