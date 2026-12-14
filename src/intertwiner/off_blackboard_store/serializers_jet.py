from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from intertwiner._shared import canonical_json_bytes as _canonical_json_bytes

from .models import (
    BlobIntegrityError,
    BlobRecord,
    StorageFormat,
    _atomic_create_npz,
    _atomic_create_parquet,
    _hash_canonical_parts,
    _le_bytes,
)
from .serializers_physics import _PhysicsArtifactStoreMixin, pa, pq

if TYPE_CHECKING:
    from intertwiner.rg_beta_generator import JetSpaceSample


class _JetArtifactStoreMixin(_PhysicsArtifactStoreMixin):
    """JetSpaceSample trajectory Parquet/NPZ serializers."""

    @staticmethod
    def _pack_jet_ensemble(
        trajectories: Sequence[Sequence[JetSpaceSample]],
        *,
        symbol_order: Sequence[str] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if not trajectories or not any(trajectories):
            raise ValueError("Cannot persist an empty JetSpaceSample ensemble.")

        if symbol_order is not None:
            names = list(symbol_order)
            if len(set(names)) != len(names):
                raise ValueError(f"Duplicate symbol names in symbol_order: {names!r}")
        else:
            names = sorted({k for traj in trajectories for s in traj for k in s.jets.keys()})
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
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> BlobRecord:
        from intertwiner.rg_beta_generator import JetSpaceSample

        # Accept either a single trajectory or a sequence of trajectories
        if trajectories and isinstance(trajectories[0], JetSpaceSample):
            ensemble: Sequence[Sequence[JetSpaceSample]] = [cast(Sequence[JetSpaceSample], trajectories)]
        else:
            ensemble = cast(Sequence[Sequence[JetSpaceSample]], trajectories)

        arrays, meta = self._pack_jet_ensemble(ensemble, symbol_order=symbol_order)
        sidecar_meta = dict(meta)
        if extra_metadata:
            for k, v in extra_metadata.items():
                if k not in sidecar_meta:
                    sidecar_meta[k] = v
        blob_hash = self._hash_jet_ensemble(arrays, sidecar_meta)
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
            _atomic_create_parquet(data_path, table, compression="zstd")
        else:
            arrays_out = dict(arrays)
            arrays_out["meta_json"] = np.frombuffer(_canonical_json_bytes(meta), dtype=np.uint8)
            _atomic_create_npz(data_path, arrays_out, compressed=self.compressed_npz)

        rec = self._write_sidecar(
            blob_hash=blob_hash,
            blob_kind="JET_TRAJECTORY_ENSEMBLE",
            storage_format=fmt,
            data_path=data_path,
            metadata=sidecar_meta,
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
            recomputed = self._hash_jet_ensemble(arrays, rec.metadata)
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
