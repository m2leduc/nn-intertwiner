#!/usr/bin/env python3
"""Non-destructive offline blob .meta.json sidecar backfill and integrity check."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from intertwiner._shared import (
    atomic_write_bytes,
    canonical_json_bytes,
    load_json_file,
    validate_sha256_hex,
)
from intertwiner.off_blackboard_store import LocalArtifactStore


def backfill_blob_metadata(blob_dir: str | Path, *, apply: bool = False) -> dict[str, Any]:
    """
    Enrich legacy `.meta.json` sidecars under `blob_dir` without modifying
    `.npz`/`.parquet`/`.pt` payloads or `blob_hash`, then run `store.verify_all()`.
    """
    store = LocalArtifactStore(blob_dir)
    scanned = 0
    updated: list[str] = []
    skipped: dict[str, str] = {}

    for h in store.list_blob_hashes():
        scanned += 1
        try:
            validate_sha256_hex(h, label="blob_hash")
            meta_path = store._meta_path(h)
            raw = load_json_file(meta_path)
            if not isinstance(raw, dict):
                skipped[h] = f"sidecar is not a JSON object ({type(raw).__name__})"
                continue
            if raw.get("blob_hash") != h:
                skipped[h] = f"blob_hash mismatch ({raw.get('blob_hash')!r} != {h!r})"
                continue

            enriched = dict(raw)
            changed = False
            if "schema_version" not in enriched:
                enriched["schema_version"] = 1
                changed = True
            if "metadata" not in enriched or not isinstance(enriched.get("metadata"), dict):
                enriched["metadata"] = {}
                changed = True

            fmt = enriched.get("storage_format")
            if isinstance(fmt, str):
                data_path = store._data_path(h, fmt)  # type: ignore[arg-type]
                if data_path.is_file():
                    expected_rel = data_path.relative_to(store.root).as_posix()
                    if "rel_path" not in enriched:
                        enriched["rel_path"] = expected_rel
                        changed = True
                    if "byte_size" not in enriched:
                        enriched["byte_size"] = data_path.stat().st_size
                        changed = True

            if changed:
                updated.append(h)
                if apply:
                    atomic_write_bytes(meta_path, canonical_json_bytes(enriched))
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            skipped[h] = str(exc)

    verify_report = store.verify_all()
    return {
        "blob_dir": str(store.root),
        "apply": apply,
        "scanned": scanned,
        "updated_count": len(updated),
        "updated_hashes": updated,
        "skipped": skipped,
        "verify": verify_report,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Backfill missing fields in legacy blob .meta.json sidecars non-destructively."
    )
    parser.add_argument("--blob-dir", default="./blackboard_blobs", help="LocalArtifactStore root directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Inspect without writing (default)")
    mode.add_argument("--apply", action="store_true", help="Atomically write enriched .meta.json sidecars")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    args = parser.parse_args(argv)

    report = backfill_blob_metadata(args.blob_dir, apply=bool(args.apply))
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        mode_lbl = "APPLY" if report["apply"] else "DRY-RUN"
        v = report["verify"]
        print(
            f"[{mode_lbl}] scanned={report['scanned']} updated={report['updated_count']} "
            f"skipped={len(report['skipped'])} verified={v['verified_count']} corrupt={v['corrupt_count']}"
        )
    return 1 if report["verify"]["corrupt_count"] > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
