"""Serve local stdio requests with bounded execution in a fresh interpreter."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from functools import wraps
from threading import BoundedSemaphore
from typing import Any

from . import check_conservation, check_dimensions, check_lie_branching, check_smt

_CHECKS = {f.__name__: f for f in (check_conservation, check_dimensions, check_lie_branching, check_smt)}
_SLOTS = BoundedSemaphore(2)
_MAX_REQUEST_BYTES = 8192


def _run_worker() -> None:
    """Execute one check from a JSON stdin request and print a JSON response."""
    try:
        name, kwargs = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError) as exc:
        print(json.dumps({"error": f"invalid request: {exc}"}, allow_nan=False))
        return
    check = _CHECKS.get(name)
    if check is None:
        print(json.dumps({"error": f"unknown check: {name!r}"}, allow_nan=False))
        return
    try:
        response: dict[str, Any] = {"evidence": check(**kwargs)}
    except Exception as exc:
        response = {"error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(response, allow_nan=False))


def _bounded(check: Callable[..., Any]) -> Callable[..., Any]:
    timeout = 25 if check is check_lie_branching else 8

    @wraps(check)
    def run(**kwargs: Any) -> Any:
        request = json.dumps([check.__name__, kwargs], allow_nan=False)
        if len(request) > _MAX_REQUEST_BYTES:
            raise ValueError("request too large")
        with _SLOTS:
            try:
                result = subprocess.run(
                    [sys.executable, "-m", "tools.physics_review_mcp", "--worker"],
                    input=request,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                raise ValueError(f"worker timed out after {timeout}s") from None
        if result.returncode != 0:
            detail = result.stderr.strip() or f"exit code {result.returncode}"
            raise ValueError(f"worker crashed: {detail}")
        try:
            response = json.loads(result.stdout)
        except json.JSONDecodeError:
            raise ValueError(f"worker returned invalid JSON: {result.stdout[:200]!r}") from None
        if "error" in response:
            raise ValueError(response["error"])
        return response["evidence"]

    return run


def main() -> None:
    if sys.argv[1:] == ["--worker"]:
        _run_worker()
        return
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("physics-review")
    for check in _CHECKS.values():
        server.add_tool(_bounded(check))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
