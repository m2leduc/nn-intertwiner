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
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from intertwiner.rg_beta_generator import JetSpaceSample
    from intertwiner.rg_gauge_yukawa import CoupledRGResult
    from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport

# Optional columnar Parquet backend (clean NPZ fallback if absent)
pa: Any = None
pq: Any = None
try:
    import pyarrow as _pa
    import pyarrow.parquet as _pq

    pa = _pa
    pq = _pq
except ImportError:
    pass

# Optional PostgreSQL v3 driver for registering blobs alongside blackboard_artifacts
psycopg: Any = None
Jsonb: Any = None
try:
    import psycopg as _psycopg
    from psycopg.types.json import Jsonb as _Jsonb

    psycopg = _psycopg
    Jsonb = _Jsonb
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

# =============================================================================
# 2. Content-Addressed Local Artifact Store
# =============================================================================

class LocalArtifactStore:
    """
    Sharded SHA-256 content-addressed store for heavy physics numerical artifacts:
      /blobs///.
      /blobs///.meta.json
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
        raw = json.loads(mp.read_text(encoding="utf-8"))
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
        sidecar = {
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

    # -------------------------------------------------------------------------
    # A. GUTYukawaBoundaryExport (NPZ, complex128)
    # -------------------------------------------------------------------------
    @staticmethod
    def _hash_gut_boundary(b: GUTYukawaBoundaryExport) -> tuple[str, dict[str, Any]]:
        arrs = (
            b.Y_u,
            b.Y_d,
            b.Y_e,
            b.Y_nu,
            b.M_R_gev,
            b.M_L_gev,
            b.M_nu_light_ev,
        )
        meta = {
            "bridge_hash": b.bridge_hash,
            "config_label": b.config_label,
            "v_ew_gev": float(b.v_ew_gev),
            "boundary_content_hash": b.content_hash(),
            "shapes": [list(np.asarray(a).shape) for a in arrs],
        }
        bufs = [_le_bytes(a, "<c16") for a in arrs]
        return _hash_canonical_parts("GUT_YUKAWA_BOUNDARY", meta, bufs), meta

    def put_gut_boundary(self, boundary: GUTYukawaBoundaryExport) -> BlobRecord:
        blob_hash, meta = self._hash_gut_boundary(boundary)
        if self.exists(blob_hash):
            return self.get_record(blob_hash)

        data_path = self._data_path(blob_hash, "npz")
        arrays = {
            "Y_u": np.ascontiguousarray(boundary.Y_u, dtype="<c16"),
            "Y_d": np.ascontiguousarray(boundary.Y_d, dtype="<c16"),
            "Y_e": np.ascontiguousarray(boundary.Y_e, dtype="<c16"),
            "Y_nu": np.ascontiguousarray(boundary.Y_nu, dtype="<c16"),
            "M_R_gev": np.ascontiguousarray(boundary.M_R_gev, dtype="<c16"),
            "M_L_gev": np.ascontiguousarray(boundary.M_L_gev, dtype="<c16"),
            "M_nu_light_ev": np.ascontiguousarray(boundary.M_nu_light_ev, dtype="<c16"),
            "meta_json": np.frombuffer(_canonical_json_bytes(meta), dtype=np.uint8),
        }
        _atomic_write_npz(data_path, arrays, compressed=self.compressed_npz)
        return self._write_sidecar(
            blob_hash=blob_hash,
            blob_kind="GUT_YUKAWA_BOUNDARY",
            storage_format="npz",
            data_path=data_path,
            metadata=meta,
        )

    def load_gut_boundary(self, blob_hash: str, *, verify_hash: bool = True) -> GUTYukawaBoundaryExport:
        from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport

        rec = self.get_record(blob_hash)
        if rec.blob_kind != "GUT_YUKAWA_BOUNDARY":
            raise TypeError(f"Expected GUT_YUKAWA_BOUNDARY, got {rec.blob_kind}")
        data_path = self._resolve_rel_path(rec.rel_path)
        if verify_hash and data_path.stat().st_size != rec.byte_size:
            raise BlobIntegrityError(
                f"GUT_YUKAWA_BOUNDARY byte_size mismatch for {blob_hash}: "
                f"expected {rec.byte_size}, got {data_path.stat().st_size}"
            )
        with np.load(data_path, allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta_json"]).decode("utf-8"))
            out = GUTYukawaBoundaryExport(
                bridge_hash=str(meta["bridge_hash"]),
                config_label=str(meta["config_label"]),
                v_ew_gev=float(meta["v_ew_gev"]),
                Y_u=np.array(z["Y_u"], dtype=np.complex128),
                Y_d=np.array(z["Y_d"], dtype=np.complex128),
                Y_e=np.array(z["Y_e"], dtype=np.complex128),
                Y_nu=np.array(z["Y_nu"], dtype=np.complex128),
                M_R_gev=np.array(z["M_R_gev"], dtype=np.complex128),
                M_L_gev=np.array(z["M_L_gev"], dtype=np.complex128),
                M_nu_light_ev=np.array(z["M_nu_light_ev"], dtype=np.complex128),
            )
        if verify_hash:
            recomputed, _ = self._hash_gut_boundary(out)
            if recomputed != blob_hash:
                raise BlobIntegrityError(
                    f"GUT_YUKAWA_BOUNDARY hash mismatch: expected {blob_hash}, got {recomputed}"
                )
        return out

    # -------------------------------------------------------------------------
    # B. CoupledRGResult (NPZ, lossless variable-n_R packing + final_state)
    # -------------------------------------------------------------------------
    @staticmethod
    def _pack_rg_arrays(rg: CoupledRGResult) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        T = len(rg.states)
        max_nr = max(
            [rg.final_state.n_active_rhn, *(st.n_active_rhn for st in rg.states)],
            default=0,
        )

        scalars = np.empty((T, 5), dtype="<f8")
        n_active_rhn = np.empty((T,), dtype="<i4")
        Y_u = np.empty((T, 3, 3), dtype="<c16")
        Y_d = np.empty((T, 3, 3), dtype="<c16")
        Y_e = np.empty((T, 3, 3), dtype="<c16")
        Y_nu = np.zeros((T, 3, max_nr), dtype="<c16")
        M_R = np.zeros((T, max_nr, max_nr), dtype="<c16")
        W_nu = np.empty((T, 3, 3), dtype="<c16")

        for idx, st in enumerate(rg.states):
            scalars[idx] = [st.scale_log_mu, st.g1, st.g2, st.g3, st.lam]
            nr = st.n_active_rhn
            n_active_rhn[idx] = nr
            Y_u[idx] = st.Y_u
            Y_d[idx] = st.Y_d
            Y_e[idx] = st.Y_e
            if nr > 0:
                Y_nu[idx, :, :nr] = st.Y_nu
                M_R[idx, :nr, :nr] = st.M_R
            W_nu[idx] = st.W_nu

        # Store final_state explicitly so post-decoupling final_state is 100% lossless
        fs = rg.final_state
        fnr = fs.n_active_rhn
        final_scalars = np.array([fs.scale_log_mu, fs.g1, fs.g2, fs.g3, fs.lam], dtype="<f8")
        final_Y_u = np.ascontiguousarray(fs.Y_u, dtype="<c16")
        final_Y_d = np.ascontiguousarray(fs.Y_d, dtype="<c16")
        final_Y_e = np.ascontiguousarray(fs.Y_e, dtype="<c16")
        final_Y_nu = np.zeros((3, max_nr), dtype="<c16")
        final_M_R = np.zeros((max_nr, max_nr), dtype="<c16")
        final_W_nu = np.ascontiguousarray(fs.W_nu, dtype="<c16")
        if fnr > 0:
            final_Y_nu[:, :fnr] = fs.Y_nu
            final_M_R[:fnr, :fnr] = fs.M_R

        meta = {
            "loop_order": int(rg.loop_order),
            "num_states": T,
            "max_nr": max_nr,
            "final_n_active_rhn": fnr,
            "hit_landau_pole": bool(rg.hit_landau_pole),
            "thresholds": [
                {
                    "rhn_index_decoupled": int(ev.rhn_index_decoupled),
                    "threshold_mu_gev": float(ev.threshold_mu_gev),
                    "remaining_rhn_count": int(ev.remaining_rhn_count),
                    "matching_continuity_err": float(ev.matching_continuity_err),
                }
                for ev in rg.thresholds
            ],
            "final_observables": rg.final_observables,
        }

        arrays = {
            "t_grid": np.ascontiguousarray(rg.t_grid, dtype="<f8"),
            "scalars": scalars,
            "n_active_rhn": n_active_rhn,
            "Y_u": Y_u,
            "Y_d": Y_d,
            "Y_e": Y_e,
            "Y_nu": Y_nu,
            "M_R": M_R,
            "W_nu": W_nu,
            "final_scalars": final_scalars,
            "final_Y_u": final_Y_u,
            "final_Y_d": final_Y_d,
            "final_Y_e": final_Y_e,
            "final_Y_nu": final_Y_nu,
            "final_M_R": final_M_R,
            "final_W_nu": final_W_nu,
        }
        return arrays, meta

    @staticmethod
    def _hash_rg_arrays(arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> str:
        key_dtypes: list[tuple[str, Literal["<f8", "<c16", "<i4", "<i8"]]] = [
            ("t_grid", "<f8"),
            ("scalars", "<f8"),
            ("n_active_rhn", "<i4"),
            ("Y_u", "<c16"),
            ("Y_d", "<c16"),
            ("Y_e", "<c16"),
            ("Y_nu", "<c16"),
            ("M_R", "<c16"),
            ("W_nu", "<c16"),
            ("final_scalars", "<f8"),
            ("final_Y_u", "<c16"),
            ("final_Y_d", "<c16"),
            ("final_Y_e", "<c16"),
            ("final_Y_nu", "<c16"),
            ("final_M_R", "<c16"),
            ("final_W_nu", "<c16"),
        ]
        bufs = [_le_bytes(arrays[k], dt) for k, dt in key_dtypes]
        return _hash_canonical_parts("COUPLED_RG_RESULT", meta, bufs)

    def put_coupled_rg_result(self, rg_res: CoupledRGResult) -> BlobRecord:
        arrays, meta = self._pack_rg_arrays(rg_res)
        blob_hash = self._hash_rg_arrays(arrays, meta)
        if self.exists(blob_hash):
            return self.get_record(blob_hash)

        data_path = self._data_path(blob_hash, "npz")
        arrays_out = dict(arrays)
        arrays_out["meta_json"] = np.frombuffer(_canonical_json_bytes(meta), dtype=np.uint8)
        _atomic_write_npz(data_path, arrays_out, compressed=self.compressed_npz)
        return self._write_sidecar(
            blob_hash=blob_hash,
            blob_kind="COUPLED_RG_RESULT",
            storage_format="npz",
            data_path=data_path,
            metadata={
                "loop_order": meta["loop_order"],
                "num_states": meta["num_states"],
                "num_thresholds": len(meta["thresholds"]),
                "hit_landau_pole": meta["hit_landau_pole"],
                "mu_ir_gev": float(rg_res.final_state.mu_gev),
            },
        )

    def load_coupled_rg_result(self, blob_hash: str, *, verify_hash: bool = True) -> CoupledRGResult:
        from intertwiner.rg_gauge_yukawa import (
            CoupledRGResult,
            CoupledRGState,
            ThresholdDecouplingEvent,
        )

        rec = self.get_record(blob_hash)
        if rec.blob_kind != "COUPLED_RG_RESULT":
            raise TypeError(f"Expected COUPLED_RG_RESULT, got {rec.blob_kind}")
        data_path = self._resolve_rel_path(rec.rel_path)
        if verify_hash and data_path.stat().st_size != rec.byte_size:
            raise BlobIntegrityError(
                f"COUPLED_RG_RESULT byte_size mismatch for {blob_hash}: "
                f"expected {rec.byte_size}, got {data_path.stat().st_size}"
            )

        with np.load(data_path, allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta_json"]).decode("utf-8"))
            t_grid = np.array(z["t_grid"], dtype=np.float64)
            scalars = np.array(z["scalars"], dtype=np.float64)
            n_active = np.array(z["n_active_rhn"], dtype=np.int32)
            Y_u = np.array(z["Y_u"], dtype=np.complex128)
            Y_d = np.array(z["Y_d"], dtype=np.complex128)
            Y_e = np.array(z["Y_e"], dtype=np.complex128)
            Y_nu = np.array(z["Y_nu"], dtype=np.complex128)
            M_R = np.array(z["M_R"], dtype=np.complex128)
            W_nu = np.array(z["W_nu"], dtype=np.complex128)

            fsc = np.array(z["final_scalars"], dtype=np.float64)
            fnr = int(meta["final_n_active_rhn"])
            if len(t_grid) != len(n_active):
                raise BlobIntegrityError(
                    f"COUPLED_RG_RESULT length mismatch: t_grid={len(t_grid)} vs states={len(n_active)}"
                )
            max_nr_arr = int(Y_nu.shape[2]) if Y_nu.ndim == 3 else 0
            if fnr < 0 or fnr > int(z["final_Y_nu"].shape[1]):
                raise BlobIntegrityError(
                    f"Out-of-bounds final_n_active_rhn={fnr} in COUPLED_RG_RESULT {blob_hash}"
                )
            if np.any(n_active < 0) or np.any(n_active > max_nr_arr):
                raise BlobIntegrityError(
                    f"Out-of-bounds n_active_rhn in COUPLED_RG_RESULT {blob_hash}"
                )
            final_state = CoupledRGState(
                scale_log_mu=float(fsc[0]),
                g1=float(fsc[1]),
                g2=float(fsc[2]),
                g3=float(fsc[3]),
                lam=float(fsc[4]),
                Y_u=np.array(z["final_Y_u"], dtype=np.complex128),
                Y_d=np.array(z["final_Y_d"], dtype=np.complex128),
                Y_e=np.array(z["final_Y_e"], dtype=np.complex128),
                Y_nu=np.array(z["final_Y_nu"][:, :fnr], dtype=np.complex128),
                M_R=np.array(z["final_M_R"][:fnr, :fnr], dtype=np.complex128),
                W_nu=np.array(z["final_W_nu"], dtype=np.complex128),
            )

        states = tuple(
            CoupledRGState(
                scale_log_mu=float(scalars[i, 0]),
                g1=float(scalars[i, 1]),
                g2=float(scalars[i, 2]),
                g3=float(scalars[i, 3]),
                lam=float(scalars[i, 4]),
                Y_u=Y_u[i],
                Y_d=Y_d[i],
                Y_e=Y_e[i],
                Y_nu=Y_nu[i, :, : int(n_active[i])].copy(),
                M_R=M_R[i, : int(n_active[i]), : int(n_active[i])].copy(),
                W_nu=W_nu[i],
            )
            for i in range(len(n_active))
        )
        thresholds = tuple(
            ThresholdDecouplingEvent(
                rhn_index_decoupled=int(t["rhn_index_decoupled"]),
                threshold_mu_gev=float(t["threshold_mu_gev"]),
                remaining_rhn_count=int(t["remaining_rhn_count"]),
                matching_continuity_err=float(t["matching_continuity_err"]),
            )
            for t in meta["thresholds"]
        )
        raw_loop_ord = int(meta["loop_order"])
        if raw_loop_ord not in (1, 2):
            raise ValueError(
                f"Invalid loop_order in COUPLED_RG_RESULT metadata: {raw_loop_ord!r} (expected 1 or 2)."
            )
        loop_ord: Literal[1, 2] = 1 if raw_loop_ord == 1 else 2
        res = CoupledRGResult(
            loop_order=loop_ord,
            t_grid=t_grid,
            states=states,
            thresholds=thresholds,
            final_state=final_state,
            final_observables=dict(meta["final_observables"]),
            hit_landau_pole=bool(meta["hit_landau_pole"]),
        )

        if verify_hash:
            chk_arrays, chk_meta = self._pack_rg_arrays(res)
            recomputed = self._hash_rg_arrays(chk_arrays, chk_meta)
            if recomputed != blob_hash:
                raise BlobIntegrityError(
                    f"COUPLED_RG_RESULT hash mismatch: expected {blob_hash}, got {recomputed}"
                )
        return res

    # -------------------------------------------------------------------------
    # C. JetSpaceSample Trajectories (Parquet preferred, NPZ fallback; identical hash!)
    # -------------------------------------------------------------------------
    @staticmethod
    def _pack_jet_ensemble(
        trajectories: Sequence[Sequence[JetSpaceSample]],
        *,
        symbol_order: Sequence[str] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if not trajectories or not any(trajectories):
            raise ValueError("Cannot persist an empty JetSpaceSample ensemble.")

        names = (
            list(symbol_order)
            if symbol_order is not None
            else sorted({k for traj in trajectories for s in traj for k in s.jets.keys()})
        )
        max_order = max(s.jet_order for traj in trajectories for s in traj)

        traj_ids: list[int] = []
        step_idxs: list[int] = []
        t_vals: list[float] = []
        j_orders: list[int] = []
        n_rows = sum(len(t) for t in trajectories)

        # Dense FP64 tensor (n_rows, n_syms, max_order + 1), zero-padded past row jet_order
        jet_tensor = np.zeros((n_rows, len(names), max_order + 1), dtype="<f8")
        row_idx = 0
        for t_id, traj in enumerate(trajectories):
            for step_i, sample in enumerate(traj):
                j_ord = int(sample.jet_order)
                if j_ord < 0:
                    raise ValueError(f"Negative jet_order={j_ord} in trajectory {t_id} step {step_i}.")
                traj_ids.append(t_id)
                step_idxs.append(step_i)
                t_vals.append(float(sample.scale_log_mu))
                j_orders.append(j_ord)
                for s_idx, sym in enumerate(names):
                    if sym not in sample.jets:
                        raise ValueError(
                            f"Missing symbol {sym!r} in trajectory {t_id} step {step_i}."
                        )
                    vals = sample.jets[sym]
                    if len(vals) < j_ord + 1:
                        raise ValueError(
                            f"Symbol {sym!r} in trajectory {t_id} step {step_i} has {len(vals)} "
                            f"jet entries, expected at least jet_order + 1 ({j_ord + 1})."
                        )
                    for k in range(j_ord + 1):
                        jet_tensor[row_idx, s_idx, k] = float(vals[k])
                row_idx += 1

        arrays = {
            "traj_id": np.array(traj_ids, dtype="<i4"),
            "step_idx": np.array(step_idxs, dtype="<i4"),
            "scale_log_mu": np.array(t_vals, dtype="<f8"),
            "jet_order": np.array(j_orders, dtype="<i4"),
            "jet_tensor": jet_tensor,
        }
        meta = {
            "symbol_names": names,
            "max_jet_order": int(max_order),
            "num_trajectories": len(trajectories),
            "num_rows": n_rows,
        }
        return arrays, meta

    @staticmethod
    def _hash_jet_ensemble(arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> str:
        bufs = [
            _le_bytes(arrays["traj_id"], "<i4"),
            _le_bytes(arrays["step_idx"], "<i4"),
            _le_bytes(arrays["scale_log_mu"], "<f8"),
            _le_bytes(arrays["jet_order"], "<i4"),
            _le_bytes(arrays["jet_tensor"], "<f8"),
        ]
        return _hash_canonical_parts("JET_TRAJECTORY_ENSEMBLE", meta, bufs)

    def put_jet_trajectories(
        self,
        trajectories: Sequence[Sequence[JetSpaceSample]] | Sequence[JetSpaceSample],
        *,
        symbol_order: Sequence[str] | None = None,
        prefer_format: StorageFormat = "parquet",
    ) -> BlobRecord:
        from intertwiner.rg_beta_generator import JetSpaceSample

        # Accept either a single trajectory or a sequence of trajectories
        if trajectories and isinstance(trajectories[0], JetSpaceSample):
            ensemble: Sequence[Sequence[JetSpaceSample]] = [trajectories]  # type: ignore[list-item]
        else:
            ensemble = trajectories  # type: ignore[assignment]

        arrays, meta = self._pack_jet_ensemble(ensemble, symbol_order=symbol_order)
        blob_hash = self._hash_jet_ensemble(arrays, meta)
        if self.exists(blob_hash):
            return self.get_record(blob_hash)

        use_parquet = (prefer_format == "parquet") and (pa is not None) and (pq is not None)
        fmt: StorageFormat = "parquet" if use_parquet else "npz"
        data_path = self._data_path(blob_hash, fmt)

        if use_parquet:
            cols: dict[str, Any] = {
                "traj_id": pa.array(arrays["traj_id"], type=pa.int32()),
                "step_idx": pa.array(arrays["step_idx"], type=pa.int32()),
                "scale_log_mu": pa.array(arrays["scale_log_mu"], type=pa.float64()),
                "jet_order": pa.array(arrays["jet_order"], type=pa.int32()),
            }
            names = meta["symbol_names"]
            max_ord = int(meta["max_jet_order"])
            jt = arrays["jet_tensor"]
            for s_idx, _sym in enumerate(names):
                for r in range(max_ord + 1):
                    cols[f"c{s_idx}_d{r}"] = pa.array(jt[:, s_idx, r], type=pa.float64())

            table = pa.table(cols)
            schema_meta = dict(table.schema.metadata or {})
            schema_meta[b"offbb_meta_json"] = _canonical_json_bytes(meta)
            table = table.replace_schema_metadata(schema_meta)
            _atomic_write_parquet(data_path, table, compression="zstd")
        else:
            arrays_out = dict(arrays)
            arrays_out["meta_json"] = np.frombuffer(_canonical_json_bytes(meta), dtype=np.uint8)
            _atomic_write_npz(data_path, arrays_out, compressed=self.compressed_npz)

        rec = self._write_sidecar(
            blob_hash=blob_hash,
            blob_kind="JET_TRAJECTORY_ENSEMBLE",
            storage_format=fmt,
            data_path=data_path,
            metadata=meta,
        )
        if rec.already_existed and rec.storage_format != fmt:
            data_path.unlink(missing_ok=True)
        return rec

    def load_jet_trajectories(
        self, blob_hash: str, *, verify_hash: bool = True
    ) -> list[list[JetSpaceSample]]:
        from intertwiner.rg_beta_generator import JetSpaceSample

        rec = self.get_record(blob_hash)
        if rec.blob_kind != "JET_TRAJECTORY_ENSEMBLE":
            raise TypeError(f"Expected JET_TRAJECTORY_ENSEMBLE, got {rec.blob_kind}")
        data_path = self._resolve_rel_path(rec.rel_path)
        if verify_hash and data_path.stat().st_size != rec.byte_size:
            raise BlobIntegrityError(
                f"JET_TRAJECTORY_ENSEMBLE byte_size mismatch for {blob_hash}: "
                f"expected {rec.byte_size}, got {data_path.stat().st_size}"
            )

        if rec.storage_format == "parquet":
            if pq is None:
                raise ImportError("pyarrow is required to read Parquet blob.")
            table = pq.read_table(data_path)
            meta = json.loads(table.schema.metadata[b"offbb_meta_json"].decode("utf-8"))
            names: list[str] = list(meta["symbol_names"])
            max_ord = int(meta["max_jet_order"])
            traj_id = table["traj_id"].to_numpy(zero_copy_only=False).astype("<i4")
            step_idx = table["step_idx"].to_numpy(zero_copy_only=False).astype("<i4")
            scale_log_mu = table["scale_log_mu"].to_numpy(zero_copy_only=False).astype("<f8")
            jet_order = table["jet_order"].to_numpy(zero_copy_only=False).astype("<i4")
            n_rows = len(traj_id)
            jet_tensor = np.zeros((n_rows, len(names), max_ord + 1), dtype="<f8")
            for s_idx in range(len(names)):
                for r in range(max_ord + 1):
                    jet_tensor[:, s_idx, r] = (
                        table[f"c{s_idx}_d{r}"].to_numpy(zero_copy_only=False).astype("<f8")
                    )
        else:
            with np.load(data_path, allow_pickle=False) as z:
                meta = json.loads(bytes(z["meta_json"]).decode("utf-8"))
                names = list(meta["symbol_names"])
                max_ord = int(meta["max_jet_order"])
                traj_id = np.array(z["traj_id"], dtype="<i4")
                step_idx = np.array(z["step_idx"], dtype="<i4")
                scale_log_mu = np.array(z["scale_log_mu"], dtype="<f8")
                jet_order = np.array(z["jet_order"], dtype="<i4")
                jet_tensor = np.array(z["jet_tensor"], dtype="<f8")

        if verify_hash:
            arrays = {
                "traj_id": traj_id,
                "step_idx": step_idx,
                "scale_log_mu": scale_log_mu,
                "jet_order": jet_order,
                "jet_tensor": jet_tensor,
            }
            recomputed = self._hash_jet_ensemble(arrays, meta)
            if recomputed != blob_hash:
                raise BlobIntegrityError(
                    f"JET_TRAJECTORY_ENSEMBLE hash mismatch: expected {blob_hash}, got {recomputed}"
                )

        n_trajs = int(meta["num_trajectories"])
        if n_trajs < 0:
            raise ValueError(f"Invalid num_trajectories: {n_trajs}")
        tensor_max_ord = jet_tensor.shape[2] - 1 if jet_tensor.ndim == 3 else -1
        grouped: list[list[tuple[int, JetSpaceSample]]] = [[] for _ in range(n_trajs)]
        for row_i in range(len(traj_id)):
            t_i = int(traj_id[row_i])
            if t_i < 0 or t_i >= n_trajs:
                raise ValueError(
                    f"Row {row_i} has out-of-bounds traj_id={t_i} (num_trajectories={n_trajs})."
                )
            s_i = int(step_idx[row_i])
            j_ord = int(jet_order[row_i])
            if j_ord < 0 or j_ord > max_ord or j_ord > tensor_max_ord:
                raise ValueError(
                    f"Row {row_i} has out-of-bounds jet_order={j_ord} "
                    f"(max_jet_order={max_ord}, tensor_max={tensor_max_ord})."
                )
            jets = {
                sym: [float(jet_tensor[row_i, s_idx, r]) for r in range(j_ord + 1)]
                for s_idx, sym in enumerate(names)
            }
            grouped[t_i].append(
                (
                    s_i,
                    JetSpaceSample(
                        scale_log_mu=float(scale_log_mu[row_i]),
                        jet_order=j_ord,
                        jets=jets,
                    ),
                )
            )
        return [[sample for _, sample in sorted(traj, key=lambda x: x[0])] for traj in grouped]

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
                    data_path = self._resolve_rel_path(rec.rel_path)
                    if not data_path.is_file():
                        raise BlobIntegrityError(f"Missing NEURAL_CHECKPOINT blob file: {rec.rel_path}")
                    if data_path.stat().st_size != rec.byte_size:
                        raise BlobIntegrityError(
                            f"NEURAL_CHECKPOINT byte_size mismatch for {h}: "
                            f"expected {rec.byte_size}, got {data_path.stat().st_size}"
                        )
                else:
                    raise BlobIntegrityError(f"Unknown blob_kind: {rec.blob_kind!r}")
                ok.append(h)
            except Exception as exc:
                corrupt[h] = str(exc)
        return {"verified_count": len(ok), "corrupt_count": len(corrupt), "corrupt": corrupt}

    def gc_unreferenced(
        self, referenced_hashes: set[str], *, dry_run: bool = True
    ) -> list[str]:
        """Remove local blobs not present in `referenced_hashes` (e.g. from PostgreSQL)."""
        orphans = [h for h in self.list_blob_hashes() if h not in referenced_hashes]
        if not dry_run:
            for h in orphans:
                _validate_blob_hash(h)
                try:
                    rec = self.get_record(h)
                    self._resolve_rel_path(rec.rel_path).unlink(missing_ok=True)
                except Exception:
                    pass
                for fmt in _ALL_STORAGE_FORMATS:
                    self._data_path(h, fmt).unlink(missing_ok=True)
                self._meta_path(h).unlink(missing_ok=True)
        return orphans

# =============================================================================
# 3. Optional PostgreSQL Bridge Helper (Registers Blobs Alongside Blackboard)
# =============================================================================

async def register_blob_in_postgres(
    dsn: str | None,
    record: BlobRecord,
    *,
    artifact_hash: str | None = None,
    link_role: str = "numerical_payload",
    conn: Any = None,
) -> None:
    """Upsert blob metadata into artifact_blobs and optionally link to blackboard_artifacts."""
    if psycopg is None or Jsonb is None:
        raise ImportError("Install psycopg v3 (`pip install 'psycopg[binary]'`) for PostgreSQL registration.")
    _validate_blob_hash(record.blob_hash)
    if artifact_hash is not None:
        _validate_blob_hash(artifact_hash)

    async def _execute_with_conn(active_conn: Any) -> None:
        async with active_conn.transaction():
            async with active_conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO artifact_blobs (
                        blob_hash, blob_kind, storage_format, rel_path, byte_size, metadata
                    ) VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (blob_hash) DO NOTHING
                    """,
                    (
                        record.blob_hash,
                        record.blob_kind,
                        record.storage_format,
                        record.rel_path,
                        record.byte_size,
                        Jsonb(record.metadata),
                    ),
                )
                if artifact_hash is not None:
                    await cur.execute(
                        """
                        INSERT INTO artifact_blob_links (artifact_hash, blob_hash, link_role)
                        VALUES (%s, %s, %s)
                        ON CONFLICT DO NOTHING
                        """,
                        (artifact_hash, record.blob_hash, link_role),
                    )

    if conn is not None:
        await _execute_with_conn(conn)
        return
    if not dsn:
        raise ValueError("Either `dsn` or an existing `conn` must be provided.")
    async with await psycopg.AsyncConnection.connect(dsn) as new_conn:
        await _execute_with_conn(new_conn)

# =============================================================================
# 4. Self-Test: Exact Round-Trips, Cross-Format Hash Identity & Tamper Detection
# =============================================================================

if __name__ == "__main__":
    import tempfile

    from intertwiner.rg_gauge_yukawa import run_coupled_gut_to_ir_rg
    from intertwiner.rg_gauge_yukawa_blackboard import coupled_rg_to_jet_trajectories
    from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport

    with tempfile.TemporaryDirectory(prefix="offbb_store_test_") as tmpdir:
        store = LocalArtifactStore(tmpdir)

        # 1. GUTYukawaBoundaryExport round-trip + deduplication
        V_ckm = np.linalg.qr(np.array([
            [0.974, 0.225, 0.004 * np.exp(-1.1j)],
            [-0.225, 0.973, 0.042],
            [0.009, -0.041, 0.999],
        ], dtype=np.complex128))[0]
        boundary = GUTYukawaBoundaryExport(
            bridge_hash="bridge_demo_001",
            config_label="M1_10_126|TypeI|delta_pred",
            v_ew_gev=174.104,
            Y_u=np.diag([4.5e-6, 2.2e-3, 0.42]).astype(np.complex128),
            Y_d=V_ckm @ np.diag([1.0e-5, 2.0e-4, 9.6e-3]).astype(np.complex128),
            Y_e=np.diag([2.9e-6, 6.0e-4, 1.03e-2]).astype(np.complex128),
            Y_nu=np.array([
                [1e-4, 4e-3, 1.2e-2 * np.exp(0.6j)],
                [3e-3, 2.5e-2, 0.14],
                [8e-3, 6e-2, 0.40],
            ], dtype=np.complex128),
            M_R_gev=np.array([
                [3.0e10, 5.0e10 * np.exp(0.3j), 1.0e11],
                [5.0e10 * np.exp(0.3j), 6.0e11, 2.0e12],
                [1.0e11, 2.0e12, 4.0e13],
            ], dtype=np.complex128),
            M_L_gev=np.zeros((3, 3), dtype=np.complex128),
            M_nu_light_ev=np.eye(3, dtype=np.complex128) * 0.05,
        )

        rec_b1 = store.put_gut_boundary(boundary)
        rec_b2 = store.put_gut_boundary(boundary)
        assert (not rec_b1.already_existed) and rec_b2.already_existed
        assert rec_b1.blob_hash == rec_b2.blob_hash
        loaded_b = store.load_gut_boundary(rec_b1.blob_hash)
        assert np.array_equal(loaded_b.Y_d, boundary.Y_d)
        assert np.array_equal(loaded_b.M_R_gev, boundary.M_R_gev)
        print(f"[PASS] GUTYukawaBoundaryExport persisted ({rec_b1.byte_size} B, hash={rec_b1.blob_hash[:12]}...)")

        # 2. CoupledRGResult with 3 sequential RHN decouplings (n_R: 3 -> 2 -> 1 -> 0)
        rg_res = run_coupled_gut_to_ir_rg(boundary, loop_order=2, points_per_segment=25)
        rec_rg = store.put_coupled_rg_result(rg_res)
        loaded_rg = store.load_coupled_rg_result(rec_rg.blob_hash)
        assert len(loaded_rg.states) == len(rg_res.states)
        assert len(loaded_rg.thresholds) == len(rg_res.thresholds) == 3
        for s_orig, s_load in zip(rg_res.states, loaded_rg.states, strict=True):
            assert s_orig.n_active_rhn == s_load.n_active_rhn
            assert np.array_equal(s_orig.Y_nu, s_load.Y_nu)
            assert np.array_equal(s_orig.M_R, s_load.M_R)
            assert np.array_equal(s_orig.W_nu, s_load.W_nu)
        assert np.array_equal(loaded_rg.final_state.W_nu, rg_res.final_state.W_nu)
        print(
            f"[PASS] CoupledRGResult persisted ({rec_rg.byte_size} B, "
            f"{len(rg_res.states)} states across 3 RHN thresholds, hash={rec_rg.blob_hash[:12]}...)"
        )

        # 3. JetSpaceSample ensemble: verify identical hash across Parquet & NPZ
        _, jets_1 = coupled_rg_to_jet_trajectories(rg_res, subset="full_flavor_invariants")
        ensemble = [jets_1, jets_1[:15]]
        rec_j_pref = store.put_jet_trajectories(ensemble, prefer_format="parquet")
        loaded_j = store.load_jet_trajectories(rec_j_pref.blob_hash)
        assert len(loaded_j) == 2 and len(loaded_j[0]) == len(jets_1) and len(loaded_j[1]) == 15
        assert loaded_j[0][5].jets == jets_1[5].jets

        # Cross-check NPZ format in a second store yields the EXACT same content hash
        with tempfile.TemporaryDirectory(prefix="offbb_npz_cmp_") as tmp2:
            store_npz = LocalArtifactStore(tmp2)
            rec_j_npz = store_npz.put_jet_trajectories(ensemble, prefer_format="npz")
            assert rec_j_npz.blob_hash == rec_j_pref.blob_hash
            loaded_j_npz = store_npz.load_jet_trajectories(rec_j_npz.blob_hash)
            assert loaded_j_npz[0][5].jets == jets_1[5].jets
        print(
            f"[PASS] JetSpaceSample ensemble persisted ({rec_j_pref.storage_format}, {rec_j_pref.byte_size} B) "
            f"with format-independent SHA-256={rec_j_pref.blob_hash[:12]}..."
        )

        # 4. Full scrub + tamper detection + orphan GC
        scrub = store.verify_all()
        assert scrub["verified_count"] == 3 and scrub["corrupt_count"] == 0

        # Tamper with one array inside the boundary NPZ and confirm integrity error triggers
        tamper_path = store.root / rec_b1.rel_path
        with np.load(tamper_path, allow_pickle=False) as z:
            mod = {k: z[k].copy() for k in z.files}
        mod["Y_u"][2, 2] += 1e-6
        _atomic_write_npz(tamper_path, mod, compressed=True)

        tamper_caught = False
        try:
            store.load_gut_boundary(rec_b1.blob_hash, verify_hash=True)
        except BlobIntegrityError:
            tamper_caught = True
        assert tamper_caught
        orphans = store.gc_unreferenced({rec_rg.blob_hash, rec_j_pref.blob_hash}, dry_run=False)
        assert orphans == [rec_b1.blob_hash] and not store.exists(rec_b1.blob_hash)
        print("[PASS] Store scrub, SHA-256 tamper detection, and orphan GC verified.")

