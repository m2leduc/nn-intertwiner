from __future__ import annotations

import logging
import pickle
import time
import zipfile
import zlib
from pathlib import Path
from typing import Any

from intertwiner._contracts import BlobSidecarMetaDict
from intertwiner._shared import (
    canonical_json_bytes as _canonical_json_bytes,
)
from intertwiner._shared import (
    load_json_file,
)

from .models import (
    _ALL_STORAGE_FORMATS,
    BlobIntegrityError,
    BlobKind,
    BlobRecord,
    StorageFormat,
    _atomic_create_bytes,
    _validate_blob_hash,
)
from .serializers import _DomainArtifactStoreMixin

logger = logging.getLogger(__name__)

# =============================================================================
# 2. Content-Addressed Local Artifact Store
# =============================================================================

class LocalArtifactStore(_DomainArtifactStoreMixin):
    """
    Sharded SHA-256 content-addressed store for heavy physics numerical artifacts:
      <root>/blobs/<h[:2]>/<h[2:4]>/<h>.<fmt>
      <root>/blobs/<h[:2]>/<h[2:4]>/<h>.meta.json
    """

    def __init__(self, root_dir: str | Path, *, compressed_npz: bool = True) -> None:
        self.root = Path(root_dir).resolve()
        self.blobs_dir = self.root / "blobs"
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.compressed_npz = compressed_npz

    def _shard_dir(self, blob_hash: str) -> Path:
        h = _validate_blob_hash(blob_hash)
        return self.blobs_dir / h[:2] / h[2:4]

    def _meta_path(self, blob_hash: str) -> Path:
        h = _validate_blob_hash(blob_hash)
        return self._shard_dir(h) / f"{h}.meta.json"

    def _data_path(self, blob_hash: str, fmt: StorageFormat) -> Path:
        h = _validate_blob_hash(blob_hash)
        return self._shard_dir(h) / f"{h}.{fmt}"

    def _resolve_rel_path(self, rel_path: str) -> Path:
        if (
            not isinstance(rel_path, str)
            or not rel_path
            or rel_path.startswith("/")
            or "\\" in rel_path
            or ".." in Path(rel_path).parts
        ):
            raise ValueError(f"Unsafe or invalid rel_path: {rel_path!r}")
        resolved = (self.root / rel_path).resolve()
        if not resolved.is_relative_to(self.root):
            raise ValueError(f"Path traversal detected: {rel_path!r} escapes store root {self.root}")
        return resolved

    def exists(self, blob_hash: str) -> bool:
        return self._meta_path(blob_hash).is_file()

    def get_record(self, blob_hash: str) -> BlobRecord:
        h = _validate_blob_hash(blob_hash)
        mp = self._meta_path(h)
        if not mp.is_file():
            raise FileNotFoundError(f"Blob {h} not found in {self.root}")
        raw = load_json_file(mp)
        if not isinstance(raw, dict):
            raise BlobIntegrityError(
                f"Sidecar for {h} must be a JSON object, got {type(raw).__name__}"
            )
        rec_hash = raw.get("blob_hash")
        if rec_hash != h:
            raise BlobIntegrityError(
                f"Sidecar blob_hash mismatch: requested {h}, sidecar has {rec_hash!r}"
            )
        storage_format = raw.get("storage_format")
        if storage_format not in _ALL_STORAGE_FORMATS:
            raise BlobIntegrityError(f"Unsupported storage_format in sidecar {h}: {storage_format!r}")
        rel_path = str(raw["rel_path"])
        expected_rel = self._data_path(h, storage_format).relative_to(self.root).as_posix()
        if rel_path != expected_rel:
            raise BlobIntegrityError(
                f"Sidecar rel_path mismatch for {h}: expected {expected_rel!r}, got {rel_path!r}"
            )
        self._resolve_rel_path(rel_path)
        return BlobRecord(
            blob_hash=rec_hash,
            blob_kind=raw["blob_kind"],
            storage_format=storage_format,
            rel_path=rel_path,
            byte_size=int(raw["byte_size"]),
            metadata=raw["metadata"],
            already_existed=True,
        )

    def _write_sidecar(
        self,
        *,
        blob_hash: str,
        blob_kind: BlobKind,
        storage_format: StorageFormat,
        data_path: Path,
        metadata: dict[str, Any],
    ) -> BlobRecord:
        rel_path = data_path.relative_to(self.root).as_posix()
        byte_size = data_path.stat().st_size
        sidecar: BlobSidecarMetaDict = {
            "schema_version": 1,
            "blob_hash": blob_hash,
            "blob_kind": blob_kind,
            "storage_format": storage_format,
            "rel_path": rel_path,
            "byte_size": byte_size,
            "metadata": metadata,
        }
        created = _atomic_create_bytes(self._meta_path(blob_hash), _canonical_json_bytes(sidecar))
        if not created:
            return self.get_record(blob_hash)
        return BlobRecord(
            blob_hash=blob_hash,
            blob_kind=blob_kind,
            storage_format=storage_format,
            rel_path=rel_path,
            byte_size=byte_size,
            metadata=metadata,
            already_existed=False,
        )

    def list_blob_hashes(self) -> list[str]:
        hashes: list[str] = []
        for mp in self.blobs_dir.rglob("*.meta.json"):
            hashes.append(mp.name.removesuffix(".meta.json"))
        return sorted(hashes)

    def verify_all(self) -> dict[str, Any]:
        """Scrub every stored blob against its SHA-256 content hash."""
        ok: list[str] = []
        corrupt: dict[str, str] = {}
        for h in self.list_blob_hashes():
            try:
                _validate_blob_hash(h)
                rec = self.get_record(h)
                if rec.blob_hash != h:
                    raise BlobIntegrityError(
                        f"Sidecar blob_hash mismatch: filename {h} vs metadata {rec.blob_hash}"
                    )
                self._resolve_rel_path(rec.rel_path)
                if rec.blob_kind == "GUT_YUKAWA_BOUNDARY":
                    self.load_gut_boundary(h, verify_hash=True)
                elif rec.blob_kind == "COUPLED_RG_RESULT":
                    self.load_coupled_rg_result(h, verify_hash=True)
                elif rec.blob_kind == "JET_TRAJECTORY_ENSEMBLE":
                    self.load_jet_trajectories(h, verify_hash=True)
                elif rec.blob_kind == "NEURAL_CHECKPOINT":
                    self.load_neural_checkpoint(h, verify_hash=True)
                else:
                    raise BlobIntegrityError(f"Unknown blob_kind: {rec.blob_kind!r}")
                ok.append(h)
            except (
                BlobIntegrityError,
                RuntimeError,
                ValueError,
                TypeError,
                OSError,
                KeyError,
                zipfile.BadZipFile,
                zlib.error,
                EOFError,
                pickle.PickleError,
                IndexError,
            ) as exc:
                corrupt[h] = str(exc)
        return {"verified_count": len(ok), "corrupt_count": len(corrupt), "corrupt": corrupt}

    def gc_unreferenced(
        self,
        referenced_hashes: set[str],
        *,
        dry_run: bool = True,
        orphan_grace_seconds: float = 3600.0,
    ) -> list[str]:
        """Remove local blobs not present in `referenced_hashes` (e.g. from PostgreSQL)."""
        orphans: list[str] = []
        seen_orphans: set[str] = set()
        now = time.time()
        for h in self.list_blob_hashes():
            try:
                _validate_blob_hash(h)
            except ValueError:
                logger.warning("Skipping stray non-SHA256 sidecar filename in blobs_dir: %r", h)
                continue
            if h not in referenced_hashes and h not in seen_orphans:
                meta_path = self._meta_path(h)
                try:
                    age = now - meta_path.stat().st_mtime
                except OSError:
                    continue
                if age < orphan_grace_seconds:
                    continue
                orphans.append(h)
                seen_orphans.add(h)
                if not dry_run:
                    try:
                        rec = self.get_record(h)
                        self._resolve_rel_path(rec.rel_path).unlink(missing_ok=True)
                    except (OSError, ValueError, BlobIntegrityError):
                        pass
                    for fmt in _ALL_STORAGE_FORMATS:
                        self._data_path(h, fmt).unlink(missing_ok=True)
                    meta_path.unlink(missing_ok=True)

        for fmt in _ALL_STORAGE_FORMATS:
            for dp in self.blobs_dir.rglob(f"*.{fmt}"):
                stem = dp.name.removesuffix(f".{fmt}")
                try:
                    _validate_blob_hash(stem)
                except ValueError:
                    continue
                if stem in referenced_hashes or self._meta_path(stem).is_file():
                    continue
                try:
                    age = now - dp.stat().st_mtime
                except OSError:
                    continue
                if age < orphan_grace_seconds:
                    continue
                if stem not in seen_orphans:
                    orphans.append(stem)
                    seen_orphans.add(stem)
                if not dry_run:
                    dp.unlink(missing_ok=True)

        return orphans
