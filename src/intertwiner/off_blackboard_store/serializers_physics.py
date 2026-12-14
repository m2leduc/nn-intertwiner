from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner._shared import canonical_json_bytes as _canonical_json_bytes

from .models import (
    BlobIntegrityError,
    BlobKind,
    BlobRecord,
    StorageFormat,
    _atomic_create_npz,
    _hash_canonical_parts,
    _le_bytes,
)

if TYPE_CHECKING:
    from intertwiner.rg_gauge_yukawa import CoupledRGResult

pa: Any = None
pq: Any = None
try:
    import pyarrow as _pa
    import pyarrow.parquet as _pq

    pa = _pa
    pq = _pq
except ImportError:
    pass


class _PhysicsArtifactStoreMixin:
    """Domain-specific NPZ/Parquet serializers mixed into LocalArtifactStore."""

    root: Path
    compressed_npz: bool

    def exists(self, blob_hash: str) -> bool:
        raise NotImplementedError

    def _meta_path(self, blob_hash: str) -> Path:
        raise NotImplementedError

    def _data_path(self, blob_hash: str, storage_format: StorageFormat) -> Path:
        raise NotImplementedError

    def _resolve_rel_path(self, rel_path: str) -> Path:
        raise NotImplementedError

    def get_record(self, blob_hash: str) -> BlobRecord:
        raise NotImplementedError

    def _write_sidecar(
        self,
        *,
        blob_hash: str,
        blob_kind: BlobKind,
        storage_format: StorageFormat,
        data_path: Path,
        metadata: dict[str, Any],
    ) -> BlobRecord:
        raise NotImplementedError

    # -------------------------------------------------------------------------
    # A. GUTYukawaBoundaryExport (NPZ, complex128)
    # -------------------------------------------------------------------------
    @staticmethod
    def _hash_gut_boundary(
        b: GUTYukawaBoundaryExport,
        *,
        sidecar_metadata: Mapping[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        arrs = (
            b.Y_u,
            b.Y_d,
            b.Y_e,
            b.Y_nu,
            b.M_R_gev,
            b.M_L_gev,
            b.M_nu_light_ev,
        )
        meta: dict[str, Any] = {
            "bridge_hash": b.bridge_hash,
            "config_label": b.config_label,
            "v_ew_gev": float(b.v_ew_gev),
            "boundary_content_hash": b.content_hash(),
            "shapes": [list(np.asarray(a).shape) for a in arrs],
        }
        hash_meta = dict(meta)
        if sidecar_metadata is not None:
            for k, v in sidecar_metadata.items():
                if k not in hash_meta:
                    hash_meta[k] = v
        bufs = [_le_bytes(a, "<c16") for a in arrs]
        return _hash_canonical_parts("GUT_YUKAWA_BOUNDARY", hash_meta, bufs), hash_meta

    def put_gut_boundary(
        self,
        boundary: GUTYukawaBoundaryExport,
        *,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> BlobRecord:
        blob_hash, sidecar_meta = self._hash_gut_boundary(
            boundary, sidecar_metadata=extra_metadata
        )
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
            "meta_json": np.frombuffer(_canonical_json_bytes(sidecar_meta), dtype=np.uint8),
        }
        _atomic_create_npz(data_path, arrays, compressed=self.compressed_npz)
        return self._write_sidecar(
            blob_hash=blob_hash,
            blob_kind="GUT_YUKAWA_BOUNDARY",
            storage_format="npz",
            data_path=data_path,
            metadata=sidecar_meta,
        )

    def load_gut_boundary(self, blob_hash: str, *, verify_hash: bool = True) -> GUTYukawaBoundaryExport:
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
            recomputed, _ = self._hash_gut_boundary(out, sidecar_metadata=rec.metadata)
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
        _atomic_create_npz(data_path, arrays_out, compressed=self.compressed_npz)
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
            final_Y_u = np.array(z["final_Y_u"], dtype=np.complex128)
            final_Y_d = np.array(z["final_Y_d"], dtype=np.complex128)
            final_Y_e = np.array(z["final_Y_e"], dtype=np.complex128)
            final_Y_nu = np.array(z["final_Y_nu"], dtype=np.complex128)
            final_M_R = np.array(z["final_M_R"], dtype=np.complex128)
            final_W_nu = np.array(z["final_W_nu"], dtype=np.complex128)
            if verify_hash:
                raw_arrays: dict[str, np.ndarray] = {
                    "t_grid": t_grid,
                    "scalars": scalars,
                    "n_active_rhn": n_active,
                    "Y_u": Y_u,
                    "Y_d": Y_d,
                    "Y_e": Y_e,
                    "Y_nu": Y_nu,
                    "M_R": M_R,
                    "W_nu": W_nu,
                    "final_scalars": fsc,
                    "final_Y_u": final_Y_u,
                    "final_Y_d": final_Y_d,
                    "final_Y_e": final_Y_e,
                    "final_Y_nu": final_Y_nu,
                    "final_M_R": final_M_R,
                    "final_W_nu": final_W_nu,
                }
                recomputed = self._hash_rg_arrays(raw_arrays, meta)
                if recomputed != blob_hash:
                    raise BlobIntegrityError(
                        f"COUPLED_RG_RESULT hash mismatch: expected {blob_hash}, got {recomputed}"
                    )

            fnr = int(meta["final_n_active_rhn"])
            if len(t_grid) != len(n_active):
                raise BlobIntegrityError(
                    f"COUPLED_RG_RESULT length mismatch: t_grid={len(t_grid)} vs states={len(n_active)}"
                )
            max_nr_arr = int(Y_nu.shape[2]) if Y_nu.ndim == 3 else 0
            if fnr < 0 or fnr > int(final_Y_nu.shape[1]):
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
                Y_u=final_Y_u,
                Y_d=final_Y_d,
                Y_e=final_Y_e,
                Y_nu=np.array(final_Y_nu[:, :fnr], dtype=np.complex128),
                M_R=np.array(final_M_R[:fnr, :fnr], dtype=np.complex128),
                W_nu=final_W_nu,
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

        return res
