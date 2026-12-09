from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

pq: Any = None
try:
    import pyarrow.parquet as _pq

    pq = _pq
except ImportError:
    pass

BlobKind = Literal[
    "GUT_YUKAWA_BOUNDARY", "COUPLED_RG_RESULT", "JET_TRAJECTORY_ENSEMBLE", "NEURAL_CHECKPOINT"
]
StorageFormat = Literal["npz", "parquet", "pt"]
_ALL_STORAGE_FORMATS: tuple[StorageFormat, ...] = ("npz", "parquet", "pt")

class BlobIntegrityError(RuntimeError):
    """Raised when a loaded blob fails SHA-256 content verification."""

@dataclass(frozen=True)
class BlobRecord:
    blob_hash: str
    blob_kind: BlobKind
    storage_format: StorageFormat
    rel_path: str
    byte_size: int
    metadata: dict[str, Any]
    already_existed: bool

# =============================================================================
# 1. Deterministic Little-Endian Hashing & Atomic Disk Helpers
# =============================================================================

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

def _validate_blob_hash(blob_hash: str) -> str:
    if not isinstance(blob_hash, str) or not _SHA256_HEX_RE.match(blob_hash):
        raise ValueError(f"Invalid blob_hash (expected 64 lowercase hex chars): {blob_hash!r}")
    return blob_hash

def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")

def _le_bytes(arr: np.ndarray, dtype: Literal["<f8", "<c16", "<i4", "<i8"] = "<f8") -> bytes:
    c = np.ascontiguousarray(arr, dtype=dtype)
    if dtype in ("<f8", "<c16") and not np.all(np.isfinite(c)):
        raise ValueError(
            f"Non-finite array values (NaN/Inf) cannot be content-hashed (dtype={dtype})."
        )
    if dtype == "<f8":
        if np.any(c == 0.0):
            c = c.copy()
            c[c == 0.0] = 0.0
    elif dtype == "<c16":
        re_part = c.real
        im_part = c.imag
        if np.any(re_part == 0.0) or np.any(im_part == 0.0):
            re_c = re_part.copy()
            im_c = im_part.copy()
            re_c[re_c == 0.0] = 0.0
            im_c[im_c == 0.0] = 0.0
            c = np.ascontiguousarray(re_c + 1j * im_c, dtype="<c16")
    return c.tobytes()

def _hash_canonical_parts(domain_tag: str, meta: dict[str, Any], buffers: Sequence[bytes]) -> str:
    h = hashlib.sha256()
    h.update(f"offbb:v1:{domain_tag}:".encode("ascii"))
    meta_b = _canonical_json_bytes(meta)
    h.update(len(meta_b).to_bytes(8, "little"))
    h.update(meta_b)
    for buf in buffers:
        h.update(len(buf).to_bytes(8, "little"))
        h.update(buf)
    return h.hexdigest()

def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".tmp_{uuid.uuid4().hex}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise

def _atomic_create_bytes(dest: Path, data: bytes) -> bool:
    """Atomically create `dest` only if absent. Returns True if created, False if it already existed."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".tmp_{uuid.uuid4().hex}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(tmp, dest)
            return True
        except FileExistsError:
            return False
        except OSError as exc:
            if exc.errno in (errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV):
                if dest.exists():
                    return False
                os.replace(tmp, dest)
                return True
            raise
    finally:
        tmp.unlink(missing_ok=True)

def _atomic_write_npz(dest: Path, arrays: dict[str, np.ndarray], *, compressed: bool = True) -> None:
    """Write NPZ atomically via an open binary handle (avoids NumPy's auto-.npz suffix)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".tmp_{uuid.uuid4().hex}"
    saver: Any = np.savez_compressed if compressed else np.savez
    try:
        with open(tmp, "wb") as fh:
            saver(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise

def _atomic_write_parquet(dest: Path, table: Any, *, compression: str = "zstd") -> None:
    if pq is None:
        raise ImportError("pyarrow is required for Parquet storage.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".tmp_{uuid.uuid4().hex}"
    try:
        with open(tmp, "wb") as fh:
            pq.write_table(table, fh, compression=compression)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
