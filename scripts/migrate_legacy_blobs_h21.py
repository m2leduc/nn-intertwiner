#!/usr/bin/env python3
"""Migrate pre-H2.1 LocalArtifactStore blobs to H2.1 extra_metadata-authenticated hashes.

Pre-H2.1 blobs (GUT_YUKAWA_BOUNDARY and JET_TRAJECTORY_ENSEMBLE) were hashed without
`extra_metadata`. This script:
1. Authenticates each failing blob against its legacy v1 hash (without `extra_metadata`).
   Blobs that fail BOTH H2.1 and legacy v1 hashes are reported as genuinely corrupt and untouched.
2. Re-writes authenticated legacy blobs under their new H2.1 hash, verifies `verify_hash=True`,
   and moves the old-hash files into `<blob_dir>/.legacy_v1_backup/`.
3. Optionally updates `artifact_blobs` and `artifact_blob_links` in PostgreSQL (`--dsn`).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from intertwiner.off_blackboard_store import BlobIntegrityError, BlobRecord, LocalArtifactStore


def _legacy_jet_base_meta_and_arrays(
    store: LocalArtifactStore, rec: BlobRecord
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    data_path = store._resolve_rel_path(rec.rel_path)
    if rec.storage_format == "parquet":
        import pyarrow.parquet as pq

        table = pq.read_table(data_path)
        base_meta = json.loads(table.schema.metadata[b"offbb_meta_json"].decode("utf-8"))
        names: list[str] = list(base_meta["symbol_names"])
        max_ord = int(base_meta["max_jet_order"])
        n_rows = int(table.num_rows)
        jt = np.empty((n_rows, len(names), max_ord + 1), dtype="<f8")
        for s_idx in range(len(names)):
            for r in range(max_ord + 1):
                jt[:, s_idx, r] = table[f"c{s_idx}_d{r}"].to_numpy(zero_copy_only=False).astype("<f8")
        arrays: dict[str, np.ndarray] = {
            "traj_id": table["traj_id"].to_numpy(zero_copy_only=False).astype("<i4"),
            "step_idx": table["step_idx"].to_numpy(zero_copy_only=False).astype("<i4"),
            "scale_log_mu": table["scale_log_mu"].to_numpy(zero_copy_only=False).astype("<f8"),
            "jet_order": table["jet_order"].to_numpy(zero_copy_only=False).astype("<i4"),
            "jet_tensor": jt,
        }
        return base_meta, arrays

    with np.load(data_path, allow_pickle=False) as z:
        base_meta = json.loads(bytes(z["meta_json"]).decode("utf-8"))
        arrays = {
            "traj_id": np.array(z["traj_id"], dtype="<i4"),
            "step_idx": np.array(z["step_idx"], dtype="<i4"),
            "scale_log_mu": np.array(z["scale_log_mu"], dtype="<f8"),
            "jet_order": np.array(z["jet_order"], dtype="<i4"),
            "jet_tensor": np.array(z["jet_tensor"], dtype="<f8"),
        }
    return base_meta, arrays


def _backup_old_files(store: LocalArtifactStore, rec: BlobRecord, backup_dir: Path) -> None:
    backup_dir.mkdir(parents=True, exist_ok=True)
    meta_path = store._meta_path(rec.blob_hash)
    data_path = store._resolve_rel_path(rec.rel_path)
    if data_path.exists():
        shutil.move(str(data_path), str(backup_dir / data_path.name))
    if meta_path.exists():
        shutil.move(str(meta_path), str(backup_dir / meta_path.name))


def migrate_store(blob_dir: Path, *, dsn: str | None = None, dry_run: bool = False) -> None:
    store = LocalArtifactStore(blob_dir)
    backup_dir = blob_dir / ".legacy_v1_backup"

    already_valid = 0
    migrated: dict[str, BlobRecord] = {}
    corrupt: list[str] = []

    for h in store.list_blob_hashes():
        rec = store.get_record(h)
        try:
            if rec.blob_kind == "GUT_YUKAWA_BOUNDARY":
                store.load_gut_boundary(h, verify_hash=True)
            elif rec.blob_kind == "COUPLED_RG_RESULT":
                store.load_coupled_rg_result(h, verify_hash=True)
            elif rec.blob_kind == "JET_TRAJECTORY_ENSEMBLE":
                store.load_jet_trajectories(h, verify_hash=True)
            already_valid += 1
            continue
        except BlobIntegrityError:
            pass

        if rec.blob_kind == "GUT_YUKAWA_BOUNDARY":
            boundary = store.load_gut_boundary(h, verify_hash=False)
            legacy_hash, _ = store._hash_gut_boundary(boundary, sidecar_metadata=None)
            if legacy_hash != h:
                corrupt.append(f"{h} (GUT_YUKAWA_BOUNDARY legacy_hash={legacy_hash})")
                continue
            if dry_run:
                migrated[h] = rec
                continue
            new_rec = store.put_gut_boundary(boundary, extra_metadata=rec.metadata)
            store.load_gut_boundary(new_rec.blob_hash, verify_hash=True)
            if new_rec.blob_hash != h:
                _backup_old_files(store, rec, backup_dir)
            migrated[h] = new_rec

        elif rec.blob_kind == "JET_TRAJECTORY_ENSEMBLE":
            base_meta, arrays = _legacy_jet_base_meta_and_arrays(store, rec)
            legacy_hash = store._hash_jet_ensemble(arrays, base_meta)
            if legacy_hash != h:
                corrupt.append(f"{h} (JET_TRAJECTORY_ENSEMBLE legacy_hash={legacy_hash})")
                continue
            if dry_run:
                migrated[h] = rec
                continue
            ensemble = store.load_jet_trajectories(h, verify_hash=False)
            new_rec = store.put_jet_trajectories(
                ensemble,
                symbol_order=list(base_meta["symbol_names"]),
                prefer_format=rec.storage_format,
                extra_metadata=rec.metadata,
            )
            store.load_jet_trajectories(new_rec.blob_hash, verify_hash=True)
            if new_rec.blob_hash != h:
                _backup_old_files(store, rec, backup_dir)
            migrated[h] = new_rec

        else:
            corrupt.append(f"{h} ({rec.blob_kind})")

    if dsn and not dry_run:
        # Also recover old_h -> new_rec mappings for any files already moved to backup_dir
        if backup_dir.exists():
            for meta_file in sorted(backup_dir.glob("*.meta.json")):
                old_h = meta_file.name.removesuffix(".meta.json")
                if old_h in migrated:
                    continue
                try:
                    old_meta_doc = json.loads(meta_file.read_text(encoding="utf-8"))
                    old_kind = str(old_meta_doc.get("blob_kind", ""))
                    old_extra = dict(old_meta_doc.get("metadata", {}))
                    old_fmt = str(old_meta_doc.get("storage_format", ""))
                    old_data_path = backup_dir / f"{old_h}.{old_fmt}"
                    if not old_data_path.exists():
                        continue
                    if old_kind == "GUT_YUKAWA_BOUNDARY":
                        with np.load(old_data_path, allow_pickle=False) as z:
                            m = json.loads(bytes(z["meta_json"]).decode("utf-8"))
                            from intertwiner._contracts import GUTYukawaBoundaryExport

                            b = GUTYukawaBoundaryExport(
                                bridge_hash=str(m["bridge_hash"]),
                                config_label=str(m["config_label"]),
                                v_ew_gev=float(m["v_ew_gev"]),
                                Y_u=np.array(z["Y_u"], dtype=np.complex128),
                                Y_d=np.array(z["Y_d"], dtype=np.complex128),
                                Y_e=np.array(z["Y_e"], dtype=np.complex128),
                                Y_nu=np.array(z["Y_nu"], dtype=np.complex128),
                                M_R_gev=np.array(z["M_R_gev"], dtype=np.complex128),
                                M_L_gev=np.array(z["M_L_gev"], dtype=np.complex128),
                                M_nu_light_ev=np.array(z["M_nu_light_ev"], dtype=np.complex128),
                            )
                        new_h, _ = store._hash_gut_boundary(b, sidecar_metadata=old_extra)
                        if store.exists(new_h):
                            migrated[old_h] = store.get_record(new_h)
                    elif old_kind == "JET_TRAJECTORY_ENSEMBLE":
                        # Match by reading base_meta + arrays from backup file
                        if old_fmt == "parquet":
                            import pyarrow.parquet as pq

                            table = pq.read_table(old_data_path)
                            base_meta = json.loads(table.schema.metadata[b"offbb_meta_json"].decode("utf-8"))
                            names = list(base_meta["symbol_names"])
                            max_ord = int(base_meta["max_jet_order"])
                            jt = np.empty((int(table.num_rows), len(names), max_ord + 1), dtype="<f8")
                            for s_idx in range(len(names)):
                                for r in range(max_ord + 1):
                                    jt[:, s_idx, r] = table[f"c{s_idx}_d{r}"].to_numpy(zero_copy_only=False).astype("<f8")
                            arrays = {
                                "traj_id": table["traj_id"].to_numpy(zero_copy_only=False).astype("<i4"),
                                "step_idx": table["step_idx"].to_numpy(zero_copy_only=False).astype("<i4"),
                                "scale_log_mu": table["scale_log_mu"].to_numpy(zero_copy_only=False).astype("<f8"),
                                "jet_order": table["jet_order"].to_numpy(zero_copy_only=False).astype("<i4"),
                                "jet_tensor": jt,
                            }
                        else:
                            with np.load(old_data_path, allow_pickle=False) as z:
                                base_meta = json.loads(bytes(z["meta_json"]).decode("utf-8"))
                                arrays = {
                                    "traj_id": np.array(z["traj_id"], dtype="<i4"),
                                    "step_idx": np.array(z["step_idx"], dtype="<i4"),
                                    "scale_log_mu": np.array(z["scale_log_mu"], dtype="<f8"),
                                    "jet_order": np.array(z["jet_order"], dtype="<i4"),
                                    "jet_tensor": np.array(z["jet_tensor"], dtype="<f8"),
                                }
                        sidecar_meta = dict(base_meta)
                        for k, v in old_extra.items():
                            if k not in sidecar_meta:
                                sidecar_meta[k] = v
                        new_h = store._hash_jet_ensemble(arrays, sidecar_meta)
                        if store.exists(new_h):
                            migrated[old_h] = store.get_record(new_h)
                except (OSError, ValueError, KeyError):
                    continue

    pg_updated = 0
    if dsn and migrated and not dry_run:
        import psycopg

        with psycopg.connect(dsn) as conn:
            with conn.cursor() as cur:
                for old_h, new_rec in migrated.items():
                    if old_h == new_rec.blob_hash:
                        continue
                    cur.execute(
                        """
                        INSERT INTO artifact_blobs (
                            blob_hash, blob_kind, storage_format, rel_path, byte_size, metadata
                        ) VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                        ON CONFLICT (blob_hash) DO NOTHING
                        """,
                        (
                            new_rec.blob_hash,
                            new_rec.blob_kind,
                            new_rec.storage_format,
                            new_rec.rel_path,
                            new_rec.byte_size,
                            json.dumps(new_rec.metadata, allow_nan=False),
                        ),
                    )
                    # artifact_blobs and artifact_blob_links are append-only; insert new links
                    # pointing to new_rec.blob_hash alongside the legacy links.
                    cur.execute(
                        """
                        INSERT INTO artifact_blob_links (artifact_hash, blob_hash, link_role)
                        SELECT abl.artifact_hash, %s, abl.link_role
                        FROM artifact_blob_links abl
                        WHERE abl.blob_hash = %s
                        ON CONFLICT (artifact_hash, blob_hash, link_role) DO NOTHING
                        """,
                        (new_rec.blob_hash, old_h),
                    )
                    pg_updated += cur.rowcount
            conn.commit()

    print(
        f"Summary (dry_run={dry_run}): already_valid={already_valid}, "
        f"migrated={len(migrated)}, genuinely_corrupt={len(corrupt)}, pg_links_updated={pg_updated}"
    )
    if corrupt:
        print("Genuinely corrupt blobs (left untouched):")
        for item in corrupt[:20]:
            print(f"  - {item}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate pre-H2.1 blobs to H2.1 hashes.")
    parser.add_argument("--blob-dir", type=Path, default=Path("./blackboard_blobs"))
    parser.add_argument("--dsn", default=None, help="Optional PostgreSQL DSN to update artifact_blobs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    migrate_store(args.blob_dir, dsn=args.dsn, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
