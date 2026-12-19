"""Exercise the stdio client offline without installing Node or indexing the repository."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from tools.pyright_query import __main__ as cli
from tools.pyright_query import client

SOURCE = Path(client.__file__).resolve()
TARGET = {"uri": SOURCE.as_uri()}
START = {"line": 10, "character": 8}
METHOD = {"name": "request", "selectionRange": {"start": START}}


def stream(*messages: dict[str, Any]) -> asyncio.StreamReader:
    reader = asyncio.StreamReader()
    for msg in messages:
        data = json.dumps({"jsonrpc": "2.0", **msg}, allow_nan=False).encode()
        reader.feed_data(f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
    reader.feed_eof()
    return reader


def sent(writer: Mock) -> list[dict[str, Any]]:
    frames = []
    for call in writer.write.call_args_list:
        header, data = call.args[0].split(b"\r\n\r\n")
        assert header == f"Content-Length: {len(data)}".encode()
        frames.append(json.loads(data))
    return frames


@pytest.mark.asyncio
async def test_waits_for_workspace_and_applies_interpreter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    reader = stream(
        {"id": 1, "result": {"capabilities": {"workspaceSymbolProvider": True}}},
        {"method": "window/logMessage", "params": {"message": "starting"}},
        {"method": "workspace/configuration", "id": 0, "params": {"items": [{"section": "python"}]}},
        {"id": 2, "result": []},
        {"id": 3, "result": [{"name": "PyrightClient", "location": {"uri": "file:///other.py"}}]},
        {"id": 4, "result": [{"name": "PyrightClient", "location": TARGET}]},
    )
    writer = Mock(spec=asyncio.StreamWriter)
    await client.PyrightClient(reader, writer).initialize()
    messages = sent(writer)
    assert [m.get("method") for m in messages] == [
        "initialize",
        "initialized",
        "workspace/symbol",
        None,
        "workspace/symbol",
        "workspace/symbol",
    ]
    assert messages[3]["id"] == 0
    (settings,) = messages[3]["result"]
    assert settings["pythonPath"] == str(client.ROOT / ".venv/bin/python")
    assert settings["analysis"]["extraPaths"] == [str(client.ROOT / "src")]
    assert settings["analysis"]["include"] == ["src", "tools", "scripts", "tests"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "method", "key"),
    [
        ("callers", "callHierarchy/incomingCalls", "from"),
        ("callees", "callHierarchy/outgoingCalls", "to"),
        ("references", "textDocument/references", None),
    ],
)
async def test_qualified_query(action: str, method: str, key: str | None) -> None:
    item = {**METHOD, **TARGET}
    result = {"uri": (client.ROOT / "tests/example.py").as_uri(), "range": {"start": START}}
    replies: list[dict[str, Any]] = [{"id": 1, "result": [{"name": "PyrightClient", "children": [METHOD]}]}]
    if key:
        replies.extend([{"id": 2, "result": [item]}, {"id": 3, "result": [{key: result}]}])
    else:
        replies.append({"id": 2, "result": [result]})
    writer = Mock(spec=asyncio.StreamWriter)
    server = client.PyrightClient(stream(*replies), writer)
    server.capabilities = {
        "documentSymbolProvider": True,
        "callHierarchyProvider": {},
        "referencesProvider": True,
    }
    assert await cli.query(server, action, SOURCE, "PyrightClient.request") == [result]
    messages = sent(writer)
    assert messages[2]["params"]["position"] == START
    assert messages[-1]["method"] == method
    if key:
        assert messages[-1]["params"] == {"item": item}
    else:
        assert messages[-1]["params"]["context"] == {"includeDeclaration": False}


def test_scoped_locations_are_sorted_and_deduplicated() -> None:
    ref = {"uri": (client.ROOT / "tests/a b.py").as_uri(), "range": {"start": START}}
    items = [
        {**METHOD, **TARGET},
        ref,
        ref,
        {**ref, "range": {"start": {"line": 1}}},
        {**ref, "uri": "file:///tmp/other.py"},
        {**ref, "uri": "untitled:foo"},
        {**ref, "uri": (client.ROOT / ".venv/library.py").as_uri()},
        {**ref, "uri": (client.ROOT / "tests/../.venv/library.py").as_uri()},
    ]
    tests = [("tests/a b.py", 2, ""), ("tests/a b.py", 11, "")]
    assert cli.locations(items, True) == tests
    assert cli.locations(items, False) == [*tests, ("tools/pyright_query/client.py", 11, "request")]


@pytest.mark.parametrize("symbols", [[], [METHOD, METHOD]])
def test_reject_missing_or_ambiguous_definition(symbols: list[dict[str, Any]]) -> None:
    with pytest.raises(ValueError, match=f"found {len(symbols)} for 'request'"):
        cli.position(symbols, "request")


@pytest.mark.asyncio
async def test_reject_invalid_frames_and_server_errors() -> None:
    reader = asyncio.StreamReader()
    reader.feed_data(b"Content-Length: -1\r\n\r\n")
    with pytest.raises(ValueError, match="invalid LSP Content-Length"):
        await client._message(reader)
    writer = Mock(spec=asyncio.StreamWriter)
    server = client.PyrightClient(stream({"id": 1, "error": {"message": "failed"}}), writer)
    with pytest.raises(RuntimeError, match="initialize: failed"):
        await server.initialize()
    with pytest.raises(RuntimeError, match="does not advertise referencesProvider"):
        server.require("referencesProvider")


def test_cli_distinguishes_truncated_and_empty_queries(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["callers", str(SOURCE), "request", "--limit", "1"]
    monkeypatch.setattr(
        cli, "lookup", AsyncMock(side_effect=[[("tests/a.py", 2, "test_a"), ("tests/b.py", 3, "test_b")], []])
    )
    assert cli.main(args) == 0
    out, err = capsys.readouterr()
    assert out == "tests/a.py:2 test_a\n"
    assert "Showing 1 of 2 results" in err
    assert cli.main(args) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert "No matching project results" in err


def test_reject_external_target_and_missing_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(client, "SERVER", tmp_path / "missing")
    for path, message in [
        (client.ROOT / ".venv/other.py", "Expected an existing .py"),
        (SOURCE, "Local Pyright missing"),
    ]:
        with pytest.raises(SystemExit, match="2") as exc:
            cli.main(["callers", str(path), "request"])
        assert exc.value.code == 2
        assert message in capsys.readouterr().err


@pytest.mark.asyncio
async def test_failed_discovery_stops_server(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = Mock(spec=asyncio.subprocess.Process)
    proc.returncode = None
    proc.stdin = Mock(spec=asyncio.StreamWriter)
    proc.stdout = stream(
        {"id": 1, "result": {"capabilities": {"workspaceSymbolProvider": True}}},
        *({"id": n, "result": []} for n in range(2, 22)),
    )
    monkeypatch.setattr(client, "SERVER", SOURCE)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    with pytest.raises(RuntimeError, match="did not discover the workspace"):
        await cli.lookup("callers", SOURCE, "PyrightClient.request", False)
    proc.kill.assert_called_once_with()
    proc.communicate.assert_awaited_once_with()
