"""Find direct Python callers, callees or references with local Pyright."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from .client import ROOT, SOURCES, PyrightClient, session

CALLS = {"callers": ("incomingCalls", "from"), "callees": ("outgoingCalls", "to")}
Row = tuple[str, int, str]


def project_file(path: Path) -> Path | None:
    resolved = path.resolve()
    if not resolved.is_relative_to(ROOT) or resolved.suffix != ".py":
        return None
    relative = resolved.relative_to(ROOT)
    return relative if relative.parts[0] in SOURCES else None


def position(symbols: list[dict[str, Any]], name: str) -> dict[str, int]:
    for part in name.split("."):
        matches = [sym for sym in symbols if sym["name"] == part]
        if len(matches) != 1:
            raise ValueError(f"Expected one definition of {name!r}, found {len(matches)} for {part!r}")
        symbol = matches[0]
        symbols = symbol.get("children", [])
    start: dict[str, int] = symbol["selectionRange"]["start"]
    return start


def locations(items: list[dict[str, Any]], tests_only: bool) -> list[Row]:
    rows: set[Row] = set()
    for item in items:
        uri = urlsplit(item["uri"])
        if uri.scheme != "file" or uri.netloc or not uri.path.startswith("/"):
            continue
        path = project_file(Path(unquote(uri.path)))
        if path is None or (tests_only and path.parts[0] != "tests"):
            continue
        span = item["selectionRange"] if "selectionRange" in item else item["range"]
        rows.add((path.as_posix(), span["start"]["line"] + 1, item.get("name", "")))
    return sorted(rows)


async def query(client: PyrightClient, action: str, path: Path, name: str) -> list[dict[str, Any]]:
    client.require("documentSymbolProvider")
    client.require("referencesProvider" if action == "references" else "callHierarchyProvider")
    doc = {"uri": path.as_uri()}
    await client.send(
        method="textDocument/didOpen",
        params={
            "textDocument": {
                **doc,
                "languageId": "python",
                "version": 1,
                "text": path.read_text(encoding="utf-8"),
            }
        },
    )
    symbols = await client.request("textDocument/documentSymbol", {"textDocument": doc})
    target = {"textDocument": doc, "position": position(symbols or [], name)}
    if action == "references":
        refs = await client.request(
            "textDocument/references", {**target, "context": {"includeDeclaration": False}}
        )
        return refs or []
    matches = await client.request("textDocument/prepareCallHierarchy", target)
    if not matches or len(matches) != 1:
        raise ValueError(f"No unique call hierarchy for {name!r}")
    method, key = CALLS[action]
    edges = await client.request(f"callHierarchy/{method}", {"item": matches[0]})
    return [edge[key] for edge in edges or []]


async def lookup(action: str, path: Path, name: str, tests_only: bool) -> list[Row]:
    source = project_file(path)
    if source is None or not (ROOT / source).is_file():
        raise ValueError(f"Expected an existing .py file under {', '.join(SOURCES)}")
    async with asyncio.timeout(30), session() as client:
        items = await query(client, action, ROOT / source, name)
    return locations(items, tests_only)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.pyright_query", description=__doc__)
    parser.add_argument("action", choices=[*CALLS, "references"])
    parser.add_argument("file", type=Path)
    parser.add_argument("symbol", help="Definition name, e.g. function or Class.method")
    parser.add_argument("--tests-only", action="store_true", help="Restrict results to tests/")
    parser.add_argument("--limit", type=int, default=25, help="Maximum rows displayed (default 25)")
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("--limit must be positive")
    try:
        rows = asyncio.run(lookup(args.action, args.file, args.symbol, args.tests_only))
    except TimeoutError:
        parser.error("Pyright query timed out after 30 seconds")
    except (OSError, asyncio.IncompleteReadError, RuntimeError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    if not rows:
        sys.stderr.write("No matching project results. Check other evidence before narrowing tests.\n")
        return 1
    for path, line, name in rows[: args.limit]:
        sys.stdout.write(f"{path}:{line} {name}".rstrip() + "\n")
    if len(rows) > args.limit:
        sys.stderr.write(f"Showing {args.limit} of {len(rows)} results. Increase --limit to see more.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
