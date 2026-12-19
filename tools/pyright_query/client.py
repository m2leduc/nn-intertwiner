"""Single-request-at-a-time JSON-RPC client for Pyright over stdio."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

__all__ = ["ROOT", "SOURCES", "PyrightClient", "session"]

SOURCES = ("src", "tools", "scripts", "tests")

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / ".venv/node_modules/.bin/pyright-langserver"


async def _message(reader: asyncio.StreamReader) -> dict[str, Any]:
    headers = await reader.readuntil(b"\r\n\r\n")
    lengths = [
        int(line.split(b":", 1)[1])
        for line in headers.splitlines()
        if line.lower().startswith(b"content-length:")
    ]
    if len(lengths) != 1 or not 0 < lengths[0] <= 16 * 1024 * 1024:
        raise ValueError("Missing or invalid LSP Content-Length")
    message = json.loads(await reader.readexactly(lengths[0]))
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        raise ValueError("Invalid JSON-RPC message")
    return message


class PyrightClient:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.reader: asyncio.StreamReader = reader
        self.writer: asyncio.StreamWriter = writer
        self.serial: int = 0
        self.folder: dict[str, str] = {"name": ROOT.name, "uri": ROOT.as_uri()}
        self.capabilities: dict[str, Any] = {}

    async def send(self, **fields: Any) -> None:
        data = json.dumps({"jsonrpc": "2.0", **fields}, allow_nan=False).encode()
        self.writer.write(f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
        await self.writer.drain()

    async def _reply(self, msg: dict[str, Any]) -> None:
        if msg["method"] == "workspace/configuration":
            settings = {
                "python": {
                    "pythonPath": str(ROOT / ".venv/bin/python"),
                    "analysis": {
                        "extraPaths": [str(ROOT / "src")],
                        "include": SOURCES,
                        "diagnosticMode": "openFilesOnly",
                        "typeCheckingMode": "off",
                    },
                },
            }
            result = [settings.get(item.get("section")) for item in msg["params"]["items"]]
            await self.send(id=msg["id"], result=result)
        elif msg["method"] == "workspace/workspaceFolders":
            await self.send(id=msg["id"], result=[self.folder])
        else:
            await self.send(id=msg["id"], error={"code": -32601, "message": "Unsupported client method"})

    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self.serial += 1
        await self.send(id=self.serial, method=method, params=params)
        while True:
            msg = await _message(self.reader)
            if "method" in msg:
                if "id" in msg:
                    await self._reply(msg)
                continue
            if msg.get("id") != self.serial:
                raise ValueError("Unexpected JSON-RPC response ID")
            if "error" in msg:
                raise RuntimeError(f"{method}: {msg['error']['message']}")
            return msg["result"]

    async def initialize(self) -> None:
        info = await self.request(
            "initialize",
            {
                "processId": os.getpid(),
                "rootUri": self.folder["uri"],
                "workspaceFolders": [self.folder],
                "capabilities": {
                    "workspace": {"configuration": True, "workspaceFolders": True},
                    "textDocument": {"documentSymbol": {"hierarchicalDocumentSymbolSupport": True}},
                },
            },
        )
        self.capabilities = info["capabilities"]
        await self.send(method="initialized", params={})
        # The initialize reply precedes workspace discovery. A request at this
        # point can silently miss every caller outside the open document.
        self.require("workspaceSymbolProvider")
        uri = Path(__file__).resolve().as_uri()
        name = type(self).__name__
        for _ in range(20):
            hits = await self.request("workspace/symbol", {"query": name})
            if any(hit["name"] == name and hit["location"]["uri"] == uri for hit in hits or []):
                return
            await asyncio.sleep(0.1)
        raise RuntimeError("Pyright did not discover the workspace")

    def require(self, capability: str) -> None:
        if self.capabilities.get(capability) in (None, False):
            raise RuntimeError(f"Pyright does not advertise {capability}")


@asynccontextmanager
async def session() -> AsyncIterator[PyrightClient]:
    if not SERVER.is_file():
        raise FileNotFoundError("Local Pyright missing. See docs/test-selection.md for installation.")
    proc = await asyncio.create_subprocess_exec(
        str(SERVER), "--stdio", cwd=ROOT, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE
    )
    try:
        if proc.stdin is None or proc.stdout is None:
            raise RuntimeError("Pyright stdio unavailable")
        client = PyrightClient(proc.stdout, proc.stdin)
        await client.initialize()
        yield client
        await client.request("shutdown")
        await client.send(method="exit")
        await proc.wait()
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.communicate()
