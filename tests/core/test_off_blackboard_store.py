from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import intertwiner.off_blackboard_store.postgres as pg_mod
from intertwiner.off_blackboard_store import (
    BlobIntegrityError,
    BlobRecord,
    LocalArtifactStore,
    _canonical_json_bytes,
    _le_bytes,
    register_blob_in_postgres,
)
from intertwiner.rg_beta_generator import JetSpaceSample

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def test_local_store_empty_and_path_traversal_guards(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    assert store.list_blob_hashes() == []
    assert store.exists("a" * 64) is False

    with pytest.raises(FileNotFoundError, match="not found in"):
        store.get_record("a" * 64)

    for bad_rel in ["", "/etc/passwd", r"a\b", "../escape"]:
        with pytest.raises(ValueError, match="Unsafe or invalid rel_path"):
            store._resolve_rel_path(bad_rel)


def test_local_store_sidecar_corruption_and_gc(tmp_path: Path) -> None:
    from intertwiner.rg_beta_generator import JetSpaceSample

    store = LocalArtifactStore(tmp_path)
    trajs = [[JetSpaceSample(scale_log_mu=0.0, jet_order=1, jets={"g1": [0.5, -0.1]})]]
    rec = store.put_jet_trajectories(trajs, prefer_format="npz")
    h = rec.blob_hash
    assert rec.already_existed is False
    rec2 = store.put_jet_trajectories(trajs, prefer_format="npz")
    assert rec2.already_existed is True
    assert store.verify_all() == {"verified_count": 1, "corrupt_count": 0, "corrupt": {}}

    data_path = store.root / rec.rel_path
    orig_bytes = data_path.read_bytes()
    meta_path = store.blobs_dir / h[:2] / h[2:4] / f"{h}.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["byte_size"] = 999
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    res_size = store.verify_all()
    assert res_size["corrupt_count"] == 1 and "byte_size mismatch" in res_size["corrupt"][h]

    meta["byte_size"] = len(orig_bytes)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    data_path.unlink()
    res_missing = store.verify_all()
    assert res_missing["corrupt_count"] == 1 and "No such file or directory" in res_missing["corrupt"][h]

    for field, bad_val, err_msg in [
        ("blob_kind", "UNKNOWN_KIND", "Unknown blob_kind"),
        ("rel_path", "blobs/wrong/path.npz", "Sidecar rel_path mismatch"),
        ("storage_format", "exe", "Unsupported storage_format"),
        ("blob_hash", "c" * 64, "Sidecar blob_hash mismatch"),
    ]:
        bad_meta = dict(meta)
        bad_meta[field] = bad_val
        meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
        if field == "blob_kind":
            data_path.write_bytes(orig_bytes)
            assert err_msg in store.verify_all()["corrupt"][h]
        else:
            with pytest.raises(BlobIntegrityError, match=err_msg):
                store.get_record(h)

    assert store.gc_unreferenced(set(), dry_run=True, orphan_grace_seconds=0.0) == [h]
    assert store.exists(h) is True
    assert store.gc_unreferenced(set(), dry_run=False, orphan_grace_seconds=0.0) == [h]
    assert store.exists(h) is False


class _FakeCursor:
    def __init__(self, calls: list[tuple[str, tuple[Any, ...]]]) -> None:
        self.calls = calls

    async def __aenter__(self) -> _FakeCursor:
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None

    async def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        self.calls.append((sql.strip(), params))


class _FakeTx:
    async def __aenter__(self) -> _FakeTx:
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None


class _FakeConn:
    def __init__(self, calls: list[tuple[str, tuple[Any, ...]]]) -> None:
        self.calls = calls

    async def __aenter__(self) -> _FakeConn:
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None

    def transaction(self) -> _FakeTx:
        return _FakeTx()

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self.calls)


def _sample_blob_record() -> BlobRecord:
    return BlobRecord(
        blob_hash="d" * 64,
        blob_kind="NEURAL_CHECKPOINT",
        storage_format="pt",
        rel_path=f"blobs/dd/dd/{'d' * 64}.pt",
        byte_size=128,
        metadata={"epoch": 2},
        already_existed=False,
    )


def test_register_blob_in_postgres_validation_and_import_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = _sample_blob_record()
    monkeypatch.setattr(pg_mod, "psycopg", None)
    with pytest.raises(ImportError, match="Install psycopg v3"):
        asyncio.run(register_blob_in_postgres("postgresql://x", rec))

    monkeypatch.setattr(pg_mod, "psycopg", type("_FakePsycopg", (), {})())
    monkeypatch.setattr(pg_mod, "Jsonb", lambda obj: {"jsonb": obj})
    with pytest.raises(ValueError, match="Either `dsn` or an existing `conn`"):
        asyncio.run(register_blob_in_postgres(None, rec))


def test_register_blob_in_postgres_conn_and_dsn_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = _sample_blob_record()
    calls: list[tuple[str, tuple[Any, ...]]] = []

    class _FakeAsyncConnection:
        @staticmethod
        async def connect(dsn: str) -> _FakeConn:
            assert dsn == "postgresql://fake"
            return _FakeConn(calls)

    class _FakePsycopg:
        AsyncConnection = _FakeAsyncConnection

    monkeypatch.setattr(pg_mod, "psycopg", _FakePsycopg)
    monkeypatch.setattr(pg_mod, "Jsonb", lambda obj: {"jsonb": obj})

    expected_blob_row = (
        "INSERT",
        "artifact_blobs",
        ("d" * 64, "NEURAL_CHECKPOINT", "pt", f"blobs/dd/dd/{'d' * 64}.pt", 128, {"jsonb": {"epoch": 2}}),
    )

    conn = _FakeConn(calls)
    asyncio.run(register_blob_in_postgres(None, rec, artifact_hash="e" * 64, conn=conn))
    assert [(sql.split()[0], sql.split()[2], params) for sql, params in calls] == [
        expected_blob_row,
        ("INSERT", "artifact_blob_links", ("e" * 64, "d" * 64, "numerical_payload")),
    ]

    calls.clear()
    asyncio.run(register_blob_in_postgres("postgresql://fake", rec))
    assert [(sql.split()[0], sql.split()[2], params) for sql, params in calls] == [expected_blob_row]


def test_local_store_security_and_nan_guards(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "blobs")
    with pytest.raises(ValueError, match="Unsafe or invalid rel_path"):
        store._resolve_rel_path("../etc/passwd")
    with pytest.raises(ValueError, match="Invalid blob_hash"):
        store.get_record("not_a_valid_sha256_hash")
    with pytest.raises(ValueError, match="Out of range float values"):
        _canonical_json_bytes({"bad": float("nan")})
    with pytest.raises(ValueError, match="Non-finite array values"):
        _le_bytes(np.array([float("nan")]), "<f8")


def test_local_store_concurrent_cross_format_jet_trajectories(tmp_path: Path) -> None:
    st = LocalArtifactStore(tmp_path / "race_blobs")
    traj = [JetSpaceSample(scale_log_mu=float(i), jet_order=1, jets={"a": [float(i + 1), 0.5]}) for i in range(5)]
    out: list[BlobRecord] = []
    threads = [
        threading.Thread(target=lambda f=fmt: out.append(st.put_jet_trajectories([traj], prefer_format=f)))
        for fmt in ("parquet", "npz", "parquet", "npz")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({r.blob_hash for r in out}) == 1
    assert len(st.load_jet_trajectories(out[0].blob_hash, verify_hash=True)[0]) == 5


def test_sql_ddl_hardening_invariants() -> None:
    sql_dir = ROOT_DIR / "src" / "intertwiner" / "sql"
    schema_sql = (sql_dir / "01_blackboard_schema.sql").read_text(encoding="utf-8")
    blob_sql = (sql_dir / "02_artifact_blobs_migration.sql").read_text(encoding="utf-8")
    mig3_sql = (sql_dir / "03_indexes_and_immutability_migration.sql").read_text(encoding="utf-8")
    mig4_sql = (sql_dir / "04_schema_parity_and_index_alignment.sql").read_text(encoding="utf-8")
    mig8_sql = (sql_dir / "08_exact_anomaly_declarations.sql").read_text(encoding="utf-8")
    # Check the complete guard, including both nonzero denominators. JSON text
    # extraction (#>>) would silently accept quoted numbers again.
    anomaly_guard = """CONSTRAINT chk_algebraic_anomaly_free_on_pass
        CHECK (
            artifact_kind <> 'ALGEBRAIC_SPEC'
            OR epistemic_state NOT IN ('SYMBOLIC_PASS', 'FORMALLY_PROVEN')
            OR (
                (payload #> '{anomaly_cubic_gauge,p}')::text = '0'
                AND (payload #> '{anomaly_cubic_gauge,q}')::text ~ '^-?[1-9][0-9]*$' COLLATE "C"
                AND (payload #> '{anomaly_mixed_grav,p}')::text = '0'
                AND (payload #> '{anomaly_mixed_grav,q}')::text ~ '^-?[1-9][0-9]*$' COLLATE "C"
                AND (payload->'witten_su2_parity')::text = '0'
            ) IS TRUE
        )"""
    assert anomaly_guard in schema_sql
    for migration in (mig4_sql, mig8_sql):
        assert f"ADD {anomaly_guard} NOT VALID;" in migration
    assert "VALIDATE CONSTRAINT chk_algebraic_anomaly_free_on_pass" in mig8_sql
    assert "idx_artifacts_dynamical_gap" not in schema_sql
    for token in (
        "residual_l2 <> 'NaN'::DOUBLE PRECISION",
        "pg_advisory_xact_lock",
        "BEFORE INSERT ON artifact_provenance",
        "t_forbid_provenance_mutation",
        "t_forbid_expr_ast_mutation",
        "t_guard_counterexample_feedback_immutability",
        "chk_formally_proven_requires_lean4",
        "chk_symbolic_pass_requires_symbolic_engine",
        "CHECK (requested_gate IN ('AUTO', 'LEAN4'))",
        "idx_jobs_running_locked",
        "idx_artifacts_updated_at",
        "idx_artifacts_symbolic_pass_updated",
        "idx_artifacts_yukawa_bridge",
        "idx_certs_formal_created",
        "USING ERRCODE = 'P0002'",
        "ORDER BY e.artifact_hash, e.role, e.label",
        "ORDER BY a.artifact_kind::TEXT",
        "ORDER BY a.producer_module::TEXT",
        "ORDER BY e.artifact_hash",
        "a.invariance_class <> 'GAUGE_FIXED_REP'",
    ):
        assert token in schema_sql, f"Missing {token!r} in 01_blackboard_schema.sql"
    for token in (
        "chk_blob_kind_storage_format",
        "BEFORE UPDATE OR DELETE ON artifact_blobs",
        "BEFORE UPDATE OR DELETE ON artifact_blob_links",
        "t_forbid_blob_link_update",
        "REFERENCES blackboard_artifacts(canonical_hash) ON DELETE RESTRICT",
    ):
        assert token in blob_sql, f"Missing {token!r} in 02_artifact_blobs_migration.sql"
    for token in (
        "DROP INDEX IF EXISTS idx_artifacts_dynamical_gap",
        "idx_jobs_running_locked",
        "t_guard_counterexample_feedback_immutability",
        "ORDER BY a.artifact_kind::TEXT",
    ):
        assert token in mig3_sql, f"Missing {token!r} in 03_indexes_and_immutability_migration.sql"
    for token in (
        "idx_certs_formal_created",
        "chk_verification_jobs_requested_gate",
        "t_guard_artifact_immutability",
        "chk_algebraic_anomaly_free_on_pass",
        "ORDER BY a.artifact_kind::TEXT",
    ):
        assert token in mig4_sql, f"Missing {token!r} in 04_schema_parity_and_index_alignment.sql"


def test_neural_checkpoint_roundtrip_and_corruption_detection(tmp_path: Path) -> None:
    import torch

    store = LocalArtifactStore(tmp_path / "ckpt_blobs")
    sd = {
        "layer.weight": torch.tensor([[1.0, -2.0], [3.0, 4.0]], dtype=torch.float32),
        "layer.bias": torch.tensor([0.5, -0.5], dtype=torch.float32),
    }
    rec = store.put_neural_checkpoint(sd, metadata={"epoch": 3})
    assert rec.blob_kind == "NEURAL_CHECKPOINT"
    assert rec.storage_format == "pt"
    assert rec.already_existed is False
    assert store.put_neural_checkpoint(sd, metadata={"epoch": 3}).already_existed is True

    loaded = store.load_neural_checkpoint(rec.blob_hash, verify_hash=True)
    for k, expected_t in sd.items():
        torch.testing.assert_close(loaded[k], expected_t)
    assert store.verify_all() == {"verified_count": 1, "corrupt_count": 0, "corrupt": {}}

    # Same-size bit-flip corruption in .pt tensor payload must be caught by verify_all()
    data_path = store.root / rec.rel_path
    orig_bytes = data_path.read_bytes()
    # 1.0 in IEEE-754 float32 little-endian is 0x00 0x00 0x80 0x3f
    idx = orig_bytes.index(b"\x00\x00\x80\x3f")
    tampered = bytearray(orig_bytes)
    tampered[idx + 3] ^= 0x01
    data_path.write_bytes(bytes(tampered))
    res = store.verify_all()
    assert res["corrupt_count"] == 1
    assert rec.blob_hash in res["corrupt"]


def test_verify_all_handles_bad_zip_and_non_dict_sidecar(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "corrupt_blobs")
    trajs = [[JetSpaceSample(scale_log_mu=0.0, jet_order=0, jets={"g1": [0.5]})]]
    rec = store.put_jet_trajectories(trajs, prefer_format="npz")
    h = rec.blob_hash
    data_path = store.root / rec.rel_path
    # Corrupt .npz with exact same byte_size to trigger BadZipFile
    data_path.write_bytes(b"\x00" * rec.byte_size)
    res_zip = store.verify_all()
    assert res_zip["corrupt_count"] == 1 and h in res_zip["corrupt"]

    # Non-dict JSON sidecar (e.g. []) must be reported in corrupt, not crash with AttributeError
    meta_path = store.blobs_dir / h[:2] / h[2:4] / f"{h}.meta.json"
    meta_path.write_text("[]", encoding="utf-8")
    res_nondict = store.verify_all()
    assert res_nondict["corrupt_count"] == 1
    assert "must be a JSON object" in res_nondict["corrupt"][h]


def test_register_blob_in_postgres_rejects_nan_metadata_and_bad_rel_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pg_mod, "psycopg", type("_FakePsycopg", (), {})())
    monkeypatch.setattr(pg_mod, "Jsonb", lambda obj: {"jsonb": obj})

    bad_meta_rec = BlobRecord(
        blob_hash="d" * 64,
        blob_kind="NEURAL_CHECKPOINT",
        storage_format="pt",
        rel_path=f"blobs/dd/dd/{'d' * 64}.pt",
        byte_size=128,
        metadata={"nan": float("nan")},
        already_existed=False,
    )
    with pytest.raises(ValueError, match="Out of range float values"):
        asyncio.run(register_blob_in_postgres("postgresql://fake", bad_meta_rec))

    bad_path_rec = BlobRecord(
        blob_hash="d" * 64,
        blob_kind="NEURAL_CHECKPOINT",
        storage_format="pt",
        rel_path="../../etc/passwd",
        byte_size=128,
        metadata={"epoch": 1},
        already_existed=False,
    )
    with pytest.raises(ValueError, match="Invalid rel_path"):
        asyncio.run(register_blob_in_postgres("postgresql://fake", bad_path_rec))


def test_gc_unreferenced_skips_stray_meta_and_sweeps_orphan_data(tmp_path: Path) -> None:
    import os
    import time

    store = LocalArtifactStore(tmp_path / "gc_blobs")
    stray_meta = store.blobs_dir / "bad.meta.json"
    stray_meta.write_text("{}", encoding="utf-8")

    orphan_hash = "f" * 64
    orphan_data = store.blobs_dir / orphan_hash[:2] / orphan_hash[2:4] / f"{orphan_hash}.npz"
    orphan_data.parent.mkdir(parents=True, exist_ok=True)
    orphan_data.write_bytes(b"orphan")
    old_ts = time.time() - 7200.0
    os.utime(orphan_data, (old_ts, old_ts))

    found = store.gc_unreferenced(set(), dry_run=True, orphan_grace_seconds=3600.0)
    assert found == [orphan_hash]
    assert orphan_data.exists()

    removed = store.gc_unreferenced(set(), dry_run=False, orphan_grace_seconds=3600.0)
    assert removed == [orphan_hash]
    assert not orphan_data.exists()
    assert stray_meta.exists()


def test_put_jet_trajectories_rejects_duplicate_symbol_order(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "dup_sym_blobs")
    trajs = [[JetSpaceSample(scale_log_mu=0.0, jet_order=0, jets={"g1": [0.5]})]]
    with pytest.raises(ValueError, match="Duplicate symbol names"):
        store.put_jet_trajectories(trajs, symbol_order=["g1", "g1"], prefer_format="npz")


def test_neural_checkpoint_handles_0d_scalar_tensors_and_tampered_pickle(tmp_path: Path) -> None:
    import torch

    store = LocalArtifactStore(tmp_path / "ckpt_0d_blobs")
    sd = {
        "gamma_out": torch.tensor(0.25, dtype=torch.float64),
        "weight": torch.tensor([[1.0, -2.0]], dtype=torch.float32),
    }
    rec = store.put_neural_checkpoint(sd, metadata={"model": "tanner_bp"})
    loaded_sd = store.load_neural_checkpoint(rec.blob_hash, verify_hash=True)
    assert rec.metadata["model"] == "tanner_bp"
    torch.testing.assert_close(loaded_sd["gamma_out"], sd["gamma_out"])
    torch.testing.assert_close(loaded_sd["weight"], sd["weight"])
    assert store.verify_all()["corrupt_count"] == 0

    # Tamper .pt with a corrupt pickle payload; verify_all must record it rather than crash
    pt_path = store.root / rec.rel_path
    pt_path.write_bytes(b"\x80\x04\x95bad_pickle_payload")
    report = store.verify_all()
    assert report["corrupt_count"] == 1
    assert rec.blob_hash in report["corrupt"]


def test_gc_unreferenced_respects_grace_period_for_sidecar_blobs(tmp_path: Path) -> None:
    import os
    import time

    store = LocalArtifactStore(tmp_path / "gc_grace_sidecar")
    rec = store.put_jet_trajectories(
        [[JetSpaceSample(scale_log_mu=0.0, jet_order=0, jets={"g1": [0.5]})]],
        symbol_order=["g1"],
        prefer_format="npz",
    )

    # Freshly written sidecar blob must survive GC within grace period
    assert store.gc_unreferenced(set(), dry_run=False, orphan_grace_seconds=60.0) == []
    assert store.exists(rec.blob_hash) is True

    # Age the sidecar past the grace window and confirm GC sweeps it
    old_ts = time.time() - 120.0
    os.utime(store.blobs_dir / rec.blob_hash[:2] / rec.blob_hash[2:4] / f"{rec.blob_hash}.meta.json", (old_ts, old_ts))
    assert store.gc_unreferenced(set(), dry_run=False, orphan_grace_seconds=60.0) == [rec.blob_hash]
    assert store.exists(rec.blob_hash) is False


def test_verify_all_records_corrupt_truncated_coupled_rg_npz(tmp_path: Path) -> None:
    import numpy as np

    from intertwiner.rg_gauge_yukawa import CoupledRGResult, CoupledRGState

    store = LocalArtifactStore(tmp_path / "rg_corrupt_blobs")
    st = CoupledRGState(
        scale_log_mu=2.0,
        g1=0.45,
        g2=0.65,
        g3=1.2,
        lam=0.13,
        Y_u=np.eye(3, dtype=np.complex128),
        Y_d=np.eye(3, dtype=np.complex128),
        Y_e=np.eye(3, dtype=np.complex128),
        Y_nu=np.zeros((3, 0), dtype=np.complex128),
        M_R=np.zeros((0, 0), dtype=np.complex128),
        W_nu=np.zeros((3, 3), dtype=np.complex128),
    )
    rg = CoupledRGResult(
        loop_order=2,
        t_grid=np.array([2.0], dtype=np.float64),
        states=(st,),
        thresholds=(),
        final_state=st,
        final_observables={},
        hit_landau_pole=False,
    )
    rec = store.put_coupled_rg_result(rg)

    # Truncate final_scalars to shape (0,) in the .npz file; verify_all must record corruption, not crash
    npz_path = store.root / rec.rel_path
    with np.load(npz_path, allow_pickle=False) as z:
        arrays = {k: np.array(z[k]) for k in z.files}
    arrays["final_scalars"] = np.empty((0,), dtype="<f8")
    np.savez(npz_path, **arrays)

    report = store.verify_all()
    assert report["corrupt_count"] == 1
    assert rec.blob_hash in report["corrupt"]


def test_backfill_blob_metadata_dry_run_and_apply(tmp_path: Path) -> None:
    import sys

    from intertwiner._shared import canonical_json_bytes
    from intertwiner.rg_beta_generator import JetSpaceSample

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    sys.path.insert(0, str(scripts_dir))
    try:
        from backfill_blob_metadata import backfill_blob_metadata  # type: ignore[import-not-found]
    finally:
        sys.path.pop(0)

    store = LocalArtifactStore(tmp_path)
    t_grid = np.linspace(0.0, 1.0, 6, dtype=np.float64)
    trajs = [[JetSpaceSample(scale_log_mu=float(t), jet_order=1, jets={"x": [float(t), 1.0]}) for t in t_grid]]
    rec = store.put_jet_trajectories(trajs, symbol_order=["x"])

    meta_path = store._meta_path(rec.blob_hash)
    legacy = json.loads(meta_path.read_text(encoding="utf-8"))
    legacy.pop("schema_version", None)
    meta_path.write_bytes(canonical_json_bytes(legacy))

    dry = backfill_blob_metadata(tmp_path, apply=False)
    assert dry["updated_count"] == 1
    assert "schema_version" not in json.loads(meta_path.read_text(encoding="utf-8"))

    applied = backfill_blob_metadata(tmp_path, apply=True)
    assert applied["updated_count"] == 1
    assert applied["verify"]["corrupt_count"] == 0
    assert json.loads(meta_path.read_text(encoding="utf-8"))["schema_version"] == 1


def test_sidecar_extra_metadata_authenticated_in_blob_hash(tmp_path: Path) -> None:
    """H2.1: Tampering with sidecar extra_metadata on NPZ/Parquet blobs triggers BlobIntegrityError."""
    from intertwiner._contracts import GUTYukawaBoundaryExport
    from intertwiner._shared import canonical_json_bytes
    from intertwiner.rg_beta_generator import JetSpaceSample

    store = LocalArtifactStore(tmp_path)
    eye3 = np.eye(3, dtype=np.complex128)
    b = GUTYukawaBoundaryExport(
        bridge_hash="a" * 64,
        config_label="M1|NO|TypeI",
        v_ew_gev=174.104,
        Y_u=0.01 * eye3,
        Y_d=0.02 * eye3,
        Y_e=0.03 * eye3,
        Y_nu=0.04 * eye3,
        M_R_gev=1e10 * eye3,
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=1e-2 * eye3,
    )
    rec_b = store.put_gut_boundary(b, extra_metadata={"chi2_mz": 1.5, "y126_diag_signs": [1.0, -1.0, 1.0]})
    meta_b_path = store._meta_path(rec_b.blob_hash)
    side_b = json.loads(meta_b_path.read_text(encoding="utf-8"))
    side_b["metadata"]["chi2_mz"] = 999.0
    meta_b_path.write_bytes(canonical_json_bytes(side_b))
    with pytest.raises(BlobIntegrityError, match="hash mismatch"):
        store.load_gut_boundary(rec_b.blob_hash, verify_hash=True)

    t_grid = np.linspace(0.0, 1.0, 6, dtype=np.float64)
    trajs = [[JetSpaceSample(scale_log_mu=float(t), jet_order=1, jets={"x": [float(t), 1.0]}) for t in t_grid]]
    rec_j = store.put_jet_trajectories(trajs, symbol_order=["x"], extra_metadata={"family": "harmonic_2d"})
    meta_j_path = store._meta_path(rec_j.blob_hash)
    side_j = json.loads(meta_j_path.read_text(encoding="utf-8"))
    side_j["metadata"]["family"] = "tampered"
    meta_j_path.write_bytes(canonical_json_bytes(side_j))
    with pytest.raises(BlobIntegrityError, match="hash mismatch"):
        store.load_jet_trajectories(rec_j.blob_hash, verify_hash=True)
