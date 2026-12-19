from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from unittest.mock import patch

import pytest
from tools.physics_review_mcp import check_conservation, check_dimensions, check_lie_branching, check_smt
from tools.physics_review_mcp.__main__ import _bounded, _run_worker


def test_natural_units() -> None:
    assert check_dimensions("(m**2 + p**2)/v", {"m": 1, "p": 1, "v": 1}) == {"mass_power": 1}
    with pytest.raises(ValueError, match="inhomogeneous"):
        check_dimensions("m - m + t", {"m": 1, "t": -1})


def test_exact_flow() -> None:
    flow = {"x": "y", "y": "-x"}
    assert check_conservation("x**2+y**2", flow) == {"derivative": "0", "conserved": True}
    assert check_conservation("x", flow) == {"derivative": "y", "conserved": False}
    with pytest.raises(ValueError, match="nonconstant"):
        check_conservation("x-x", flow)


@pytest.mark.parametrize(
    ("expression", "reason"),
    [
        ("__import__('os')", "invalid characters"),
        ("x.__class__", "invalid characters"),
        ("x" * 257, "length"),
        ("f(x)", "unsupported expression"),
        ("x**100000", "power must"),
        ("(x**6)**6", "degree exceeds"),
        ("x/y", "unsupported operator"),
        ("z", "unknown name"),
    ],
)
def test_expression_rejection(expression: str, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        check_conservation(expression, {"x": "y", "y": "-x"})


def test_branching_rejection() -> None:
    with pytest.raises(ValueError, match="invalid Cartan"):
        check_lie_branching("A2", "A1;QUIT; + U1", 2, [1, 0])
    with pytest.raises(ValueError, match="invalid Dynkin"):
        check_lie_branching("A2", "A1 + U1", 2, [4, 0])


def test_smt() -> None:
    pytest.importorskip("z3")
    assert check_smt({"x": "Real"}, [">=", ["*", "x", "x"], 0]) == {"result": "valid"}
    assert check_smt({"x": "Int"}, [">=", ["%", "x", 3], 0]) == {"result": "valid"}
    assert check_smt({"x": "Int"}, ["implies", ["=", "x", 0], [">", "x", 0]]) == {
        "result": "counterexample",
        "values": {"x": "0"},
    }
    with pytest.raises(ValueError, match="positive literal"):
        check_smt({"x": "Int"}, ["=", ["%", "x", -1], 0])
    with pytest.raises(ValueError, match="invalid predicate node"):
        check_smt({"x": "Int"}, ["=", "__import__('os')", 0])


@pytest.mark.asyncio
async def test_stdio_review() -> None:
    mcp = pytest.importorskip("mcp")
    params = mcp.StdioServerParameters(
        command=sys.executable,
        env={"PYTHONPATH": os.environ.get("PYTHONPATH", "")},
        args=["-m", "tools.physics_review_mcp"],
    )
    async with mcp.client.stdio.stdio_client(params) as streams, mcp.ClientSession(*streams) as session:
        await session.initialize()
        assert sorted(t.name for t in (await session.list_tools()).tools) == [
            "check_conservation",
            "check_dimensions",
            "check_lie_branching",
            "check_smt",
        ]
        result = await session.call_tool("check_dimensions", {"expression": "m**2", "dimensions": {"m": 1}})
        assert result.structuredContent == {"mass_power": 2}
        rejected = await session.call_tool(
            "check_conservation", {"quantity": "__import__('os')", "flow": {"x": "1"}}
        )
        assert rejected.isError
        assert "invalid characters or length" in rejected.content[0].text
        valid = await session.call_tool(
            "check_smt", {"variables": {"x": "Int"}, "predicate": [">=", ["*", "x", "x"], 0]}
        )
        assert valid.structuredContent == {"result": "valid"}


def test_smt_missing_z3_raises_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """check_smt must raise ValueError (not ImportError) when z3 is unavailable."""
    monkeypatch.setitem(sys.modules, "z3", None)
    with pytest.raises(ValueError, match="z3-solver is required"):
        check_smt({"x": "Int"}, [">=", "x", 0])


def _call_worker(stdin_data: str) -> dict[str, object]:
    """Invoke the worker entrypoint with mocked stdin and capture its JSON stdout."""
    stdin = io.StringIO(stdin_data)
    stdout = io.StringIO()
    with patch("sys.stdin", stdin), patch("sys.stdout", stdout):
        _run_worker()
    return json.loads(stdout.getvalue())


def test_worker_unknown_check() -> None:
    response = _call_worker(json.dumps(["nonexistent_check", {}]))
    assert "error" in response
    assert "unknown check" in response["error"]


def test_worker_malformed_json() -> None:
    response = _call_worker("not valid json {{{")
    assert "error" in response
    assert "invalid request" in response["error"]


def test_worker_non_value_error() -> None:
    """A TypeError from wrong kwargs must be caught and returned as a structured error."""
    response = _call_worker(json.dumps(["check_dimensions", {"wrong_arg": 1}]))
    assert "error" in response
    assert "TypeError" in response["error"]


def test_worker_value_error() -> None:
    response = _call_worker(json.dumps(["check_dimensions", {"expression": "x", "dimensions": {}}]))
    assert "error" in response
    assert "expected 1 to 8 simple identifiers" in response["error"]


def test_worker_success() -> None:
    response = _call_worker(json.dumps(["check_dimensions", {"expression": "m**2", "dimensions": {"m": 1}}]))
    assert response == {"evidence": {"mass_power": 2}}


def test_bounded_worker_timeout() -> None:
    """Parent must convert subprocess.TimeoutExpired into a clean ValueError."""
    with patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="worker", timeout=8)):
        with pytest.raises(ValueError, match="worker timed out"):
            _bounded(check_dimensions)(expression="m", dimensions={"m": 1})


def test_bounded_worker_crash() -> None:
    """Parent must convert a non-zero worker exit into a clean ValueError."""
    crashed = subprocess.CompletedProcess(args=["worker"], returncode=1, stdout="", stderr="traceback here")
    with patch("subprocess.run", return_value=crashed):
        with pytest.raises(ValueError, match="worker crashed"):
            _bounded(check_dimensions)(expression="m", dimensions={"m": 1})


def test_bounded_worker_invalid_json() -> None:
    """Parent must convert malformed worker stdout into a clean ValueError."""
    bad = subprocess.CompletedProcess(args=["worker"], returncode=0, stdout="not json", stderr="")
    with patch("subprocess.run", return_value=bad):
        with pytest.raises(ValueError, match="invalid JSON"):
            _bounded(check_dimensions)(expression="m", dimensions={"m": 1})


def test_bounded_worker_error_response() -> None:
    """Parent must re-raise worker-reported errors as ValueError."""
    err = subprocess.CompletedProcess(
        args=["worker"], returncode=0, stdout=json.dumps({"error": "some failure"}), stderr=""
    )
    with patch("subprocess.run", return_value=err):
        with pytest.raises(ValueError, match="some failure"):
            _bounded(check_dimensions)(expression="m", dimensions={"m": 1})


def test_bounded_worker_success() -> None:
    """Parent must return the evidence payload on success."""
    ok = subprocess.CompletedProcess(
        args=["worker"], returncode=0, stdout=json.dumps({"evidence": {"mass_power": 2}}), stderr=""
    )
    with patch("subprocess.run", return_value=ok):
        result = _bounded(check_dimensions)(expression="m**2", dimensions={"m": 1})
    assert result == {"mass_power": 2}


def test_bounded_request_too_large() -> None:
    """Parent must reject oversized requests before spawning a subprocess."""
    with pytest.raises(ValueError, match="request too large"):
        _bounded(check_dimensions)(expression="x" * 9000, dimensions={"x": 1})
