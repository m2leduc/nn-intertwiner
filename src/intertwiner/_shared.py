"""Shared internal utilities for strict JSON serialization, atomic I/O, and CLI validation."""

from __future__ import annotations

import argparse
import json
import math
import os
import uuid
from pathlib import Path
from typing import Any

__all__ = [
    "atomic_write_bytes",
    "canonical_json_bytes",
    "non_negative_float",
    "positive_int",
    "sanitize_json",
]


def sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict RFC 8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return obj


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize `obj` as canonical ASCII JSON bytes, rejecting NaN/Infinity."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def atomic_write_bytes(dest: Path, data: bytes) -> None:
    """Atomically write `data` to `dest` via a sibling temp file and fsync + os.replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".tmp_{uuid.uuid4().hex}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def positive_int(value: str) -> int:
    """Argparse type validator for strictly positive integers."""
    iv = int(value)
    if iv <= 0:
        raise argparse.ArgumentTypeError(f"Expected a positive integer (> 0), got {value!r}.")
    return iv


def non_negative_float(value: str) -> float:
    """Argparse type validator for finite non-negative floats."""
    fv = float(value)
    if not math.isfinite(fv) or fv < 0.0:
        raise argparse.ArgumentTypeError(f"Expected a finite non-negative float (>= 0.0), got {value!r}.")
    return fv
