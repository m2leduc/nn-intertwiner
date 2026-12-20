from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import intertwiner.blackboard_dashboard.pg_collector as pg_coll
import intertwiner.cli.commands as cli_cmds


def test_cli_init_db_migrations_and_sqlstate_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    executed: list[str] = []

    class _FakePgError(Exception):
        def __init__(self, sqlstate: str) -> None:
            super().__init__(sqlstate)
            self.sqlstate = sqlstate

    class _FakeCur:
        def __init__(
            self, *, already_applied: bool = False, fail_state: str | None = None,
            missing_sentinel: bool = False, fail_script: str = "CREATE TABLE blackboard_artifacts",
        ) -> None:
            self.already_applied = already_applied
            self.fail_state = fail_state
            self.missing_sentinel = missing_sentinel
            self.fail_script = fail_script

        def __enter__(self) -> _FakeCur:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            executed.append(sql.strip())
            if self.fail_state and self.fail_script in sql:
                raise _FakePgError(self.fail_state)

        def fetchall(self) -> list[tuple[str]]:
            if not self.already_applied:
                return []
            return [
                ("01_blackboard_schema.sql",),
                ("02_artifact_blobs_migration.sql",),
                ("03_indexes_and_immutability_migration.sql",),
                ("04_schema_parity_and_index_alignment.sql",),
                ("05_bridge_endpoint_hash_format.sql",),
                ("06_pass_requires_granted_state.sql",),
                ("07_bridge_endpoint_contract.sql",),
                ("08_exact_anomaly_declarations.sql",),
            ]

        def fetchone(self) -> tuple[str | None]:
            return (None,) if self.missing_sentinel else ("ok",)

    def _install_fake_psycopg(cur: _FakeCur) -> None:
        class _FakeConn:
            def add_notice_handler(self, handler: Any) -> None:
                assert handler is cli_cmds._log_migration_warning

            def __enter__(self) -> _FakeConn:
                return self

            def __exit__(self, *_a: Any) -> None:
                return None

            def cursor(self) -> _FakeCur:
                return cur

        monkeypatch.setitem(sys.modules, "psycopg", SimpleNamespace(Error=_FakePgError, connect=lambda _dsn, **_kw: _FakeConn()))

    _install_fake_psycopg(_FakeCur())
    cli_cmds.main(["init-db", "--dsn", "postgresql://fake"])
    assert any("pg_advisory_lock" in s for s in executed)
    assert any("pg_advisory_unlock" in s for s in executed)
    assert any("INSERT INTO intertwiner_schema_migrations" in s for s in executed)

    executed.clear()
    _install_fake_psycopg(_FakeCur(already_applied=True))
    cli_cmds.main(["init-db", "--dsn", "postgresql://fake"])
    assert not any("INSERT INTO intertwiner_schema_migrations" in s for s in executed)

    for name in cli_cmds._MIGRATION_SENTINELS:
        script = cli_cmds.resources.files("intertwiner.sql").joinpath(name).read_text(encoding="utf-8")
        _install_fake_psycopg(_FakeCur(fail_state="42P07", fail_script=script))
        cli_cmds.main(["init-db", "--dsn", "postgresql://fake"])

    _install_fake_psycopg(_FakeCur(fail_state="42P07", missing_sentinel=True))
    with pytest.raises(RuntimeError, match="required objects are missing"):
        cli_cmds.main(["init-db", "--dsn", "postgresql://fake"])

    # A pre-existing table cannot attest to the contents of a replacement CHECK.
    for name in (
        "05_bridge_endpoint_hash_format.sql",
        "06_pass_requires_granted_state.sql",
        "07_bridge_endpoint_contract.sql",
        "08_exact_anomaly_declarations.sql",
    ):
        script = cli_cmds.resources.files("intertwiner.sql").joinpath(name).read_text(encoding="utf-8")
        _install_fake_psycopg(_FakeCur(fail_state="42710", fail_script=script))
        with pytest.raises(RuntimeError, match=rf"{name}.*failing closed"):
            cli_cmds.main(["init-db", "--dsn", "postgresql://fake"])

    _install_fake_psycopg(_FakeCur(fail_state="42000"))
    with pytest.raises(_FakePgError, match="42000"):
        cli_cmds.main(["init-db", "--dsn", "postgresql://fake"])


def test_migration_warning_is_visible(caplog: pytest.LogCaptureFixture) -> None:
    cli_cmds._log_migration_warning(SimpleNamespace(severity_nonlocalized="NOTICE", message_primary="benign"))
    cli_cmds._log_migration_warning(SimpleNamespace(severity_nonlocalized="WARNING", message_primary="audit history"))
    assert caplog.messages == ["PostgreSQL migration warning: audit history"]


def test_cli_init_db_strict_and_unvalidated_summary(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class _AuditCur:
        def __init__(self, unvalidated_rows: list[tuple[str, str]]) -> None:
            self.unvalidated_rows = unvalidated_rows
            self.last_sql = ""

        def __enter__(self) -> _AuditCur:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def execute(self, sql: str, _params: Any = None) -> None:
            self.last_sql = sql

        def fetchall(self) -> list[tuple[Any, ...]]:
            if "FROM pg_constraint" in self.last_sql:
                return self.unvalidated_rows
            if "FROM intertwiner_schema_migrations" in self.last_sql:
                return [
                    ("01_blackboard_schema.sql",),
                    ("02_artifact_blobs_migration.sql",),
                    ("03_indexes_and_immutability_migration.sql",),
                    ("04_schema_parity_and_index_alignment.sql",),
                    ("05_bridge_endpoint_hash_format.sql",),
                    ("06_pass_requires_granted_state.sql",),
                    ("07_bridge_endpoint_contract.sql",),
                    ("08_exact_anomaly_declarations.sql",),
                ]
            return []

    class _AuditConn:
        def __init__(self, cur: _AuditCur) -> None:
            self._cur = cur

        def add_notice_handler(self, _handler: Any) -> None:
            return None

        def __enter__(self) -> _AuditConn:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def cursor(self) -> _AuditCur:
            return self._cur

    unval = [("verification_certificates", "chk_pass_requires_granted_state")]
    monkeypatch.setitem(
        sys.modules,
        "psycopg",
        SimpleNamespace(Error=RuntimeError, connect=lambda _dsn, **_kw: _AuditConn(_AuditCur(unval))),
    )
    caplog.clear()
    cli_cmds.main(["init-db", "--dsn", "postgresql://fake"])
    assert any("remain NOT VALID" in m and "chk_pass_requires_granted_state" in m for m in caplog.messages)

    with pytest.raises(RuntimeError, match="Strict init-db failed.*chk_pass_requires_granted_state"):
        cli_cmds.main(["init-db", "--dsn", "postgresql://fake", "--strict"])

    monkeypatch.setitem(
        sys.modules,
        "psycopg",
        SimpleNamespace(Error=RuntimeError, connect=lambda _dsn, **_kw: _AuditConn(_AuditCur([]))),
    )
    cli_cmds.main(["init-db", "--dsn", "postgresql://fake", "--strict"])


def test_cli_worker_dispatch_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    import intertwiner.unified_blackboard_worker as ubw

    monkeypatch.setattr(ubw, "UnifiedGateDispatcher", lambda **_kw: object())

    class _FakeWorker:
        captured_worker_id: str | None = None

        def __init__(self, **kw: Any) -> None:
            _FakeWorker.captured_worker_id = kw.get("worker_id")

        async def run_forever(self) -> None:
            return None

    monkeypatch.setattr(ubw, "UnifiedAsyncBlackboardWorker", _FakeWorker)
    cli_cmds.main(["worker", "--dsn", "postgresql://fake", "--worker-id", "pod-worker-42"])
    assert _FakeWorker.captured_worker_id == "pod-worker-42"


def test_dashboard_pg_collector_import_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_pg = pg_coll.psycopg
    monkeypatch.setattr(pg_coll, "psycopg", None)
    with pytest.raises(ImportError, match="Install psycopg v3"):
        asyncio.run(pg_coll.collect_postgres_snapshot("postgresql://fake"))
    monkeypatch.setattr(pg_coll, "psycopg", orig_pg)


def test_dashboard_pg_collector_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeCur:
        def __init__(self) -> None:
            self.last_sql = ""

        async def __aenter__(self) -> _FakeCur:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def execute(self, sql: str, _params: Any = None) -> None:
            self.last_sql = sql

        async def fetchone(self) -> dict[str, Any]:
            if "to_regclass" in self.last_sql:
                return {"has_blobs": False}
            return {"total": 0}

        async def fetchall(self) -> list[dict[str, Any]]:
            return []

    class _FakeConn:
        async def __aenter__(self) -> _FakeConn:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        def cursor(self, **_kw: Any) -> _FakeCur:
            return _FakeCur()

    class _FakePsycopg:
        class AsyncConnection:
            @staticmethod
            async def connect(_dsn: str) -> _FakeConn:
                return _FakeConn()

    from dataclasses import replace

    from intertwiner.blackboard_dashboard import DashboardSnapshot

    monkeypatch.setattr(pg_coll, "psycopg", _FakePsycopg)
    monkeypatch.setattr(pg_coll, "dict_row", object())
    snap = asyncio.run(pg_coll.collect_postgres_snapshot("postgresql://user:secret@localhost/db"))
    normalized = replace(snap, generated_at_utc="NORMALIZED")
    assert normalized == DashboardSnapshot(
        mode="postgres",
        source_label="postgresql://user:***@localhost/db",
        generated_at_utc="NORMALIZED",
        artifact_matrix={},
        job_queue_counts={},
        unconsumed_feedback_by_code={},
        no_fits=[],
        io_fits=[],
        no_vs_io_verdict={
            "no_count": 0,
            "io_count": 0,
            "comparison_scale": None,
            "best_no_hash": None,
            "best_no_chi2": None,
            "best_io_hash": None,
            "best_io_chi2": None,
            "delta_chi2_io_minus_no": None,
            "verdict": "INSUFFICIENT_DATA",
        },
        pheno_gate_rollup={
            "NO": {
                "total": 0,
                "proton_evaluated": 0,
                "super_k_pass": 0,
                "hyper_k_testable": 0,
                "eta_b_pos": 0,
                "eta_b_window": 0,
                "desi_dr2_pass": 0,
                "planck_pass": 0,
                "klz_pass": 0,
                "legend1k_testable": 0,
            },
            "IO": {
                "total": 0,
                "proton_evaluated": 0,
                "super_k_pass": 0,
                "hyper_k_testable": 0,
                "eta_b_pos": 0,
                "eta_b_window": 0,
                "desi_dr2_pass": 0,
                "planck_pass": 0,
                "klz_pass": 0,
                "legend1k_testable": 0,
            },
        },
        recent_certificates=[],
        cross_model_matches=[],
        blob_summary={"available": False, "by_kind": {}, "total_bytes": 0, "unlinked_blobs": 0},
    )


def test_dashboard_render_postgres_mode_and_self_demo(capsys: pytest.CaptureFixture[str]) -> None:
    import intertwiner.blackboard_dashboard.render as dash_render
    from intertwiner.blackboard_dashboard import DashboardSnapshot, render_dashboard_text

    snap = DashboardSnapshot(
        mode="postgres",
        source_label="postgresql://user@localhost/db",
        generated_at_utc="2026-12-09T00:00:00Z",
        artifact_matrix={"ALGEBRAIC_SPEC": {"SYMBOLIC_PASS": 2}},
        job_queue_counts={"DONE": 2},
        unconsumed_feedback_by_code={"ERR": 1},
        no_fits=[],
        io_fits=[],
        no_vs_io_verdict={
            "verdict": "NO_FAVORED",
            "best_no_chi2": 1.2,
            "best_io_chi2": 4.5,
            "no_count": 1,
            "io_count": 1,
        },
        pheno_gate_rollup={},
        recent_certificates=[],
        cross_model_matches=[
            {
                "expr_hash": "e" * 64,
                "artifact_count": 2,
                "producers": ["CLIFFORD_GATR", "JET_SINDY"],
                "artifact_kinds": ["ALGEBRAIC_SPEC", "DYNAMICAL_INVARIANT"],
                "expr_readable": "x = 0",
            }
        ],
        blob_summary={
            "available": True,
            "by_kind": {"COUPLED_RG_RESULT (npz)": {"count": 1, "bytes": 2048}},
            "total_bytes": 2048,
            "unlinked_blobs": 1,
            "verified_sha256": True,
            "corrupt_count": 0,
        },
    )
    txt = render_dashboard_text(snap)
    assert "CROSS-MODEL EXPRAST INVARIANT COLLISIONS" in txt
    assert "COUPLED_RG_RESULT (npz)" in txt
    assert "Unlinked orphans: 1" in txt
    assert "SHA-256 scrub corrupt: 0" in txt

    dash_render._run_self_demo()
    captured = capsys.readouterr().out
    assert "OFF-BLACKBOARD ARTIFACT BLOBS" in captured


def test_cli_train_all_and_resume_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import json

    from intertwiner.cli import main as cli_main
    from intertwiner.training_generators_base import ContentAddressedCheckpointStore

    ckpt_dir = tmp_path / "cli_ckpts"
    cli_main([
        "train",
        "all",
        "--ckpt-dir", str(ckpt_dir),
        "--steps", "4",
        "--batch-size", "4",
        "--device", "cpu",
        "--json",
    ])
    report = json.loads(capsys.readouterr().out)
    assert report["target"] == "all"
    assert set(report["results"].keys()) == {"clifford", "yukawa", "su2_gnn", "qec_bp", "sindy"}

    cstore = ContentAddressedCheckpointStore(ckpt_dir)
    for fam in ("clifford_feasibility", "su2_simplicial_rg", "qec_tanner_neural_bp", "amortized_ai_poincare", "sindy_cegar_pruner"):
        assert cstore.get_latest_hash(fam) is not None, f"Missing latest pointer for {fam}"

    cli_main([
        "train",
        "sindy",
        "--ckpt-dir", str(ckpt_dir),
        "--steps", "3",
        "--batch-size", "4",
        "--device", "cpu",
        "--resume",
        "--json",
    ])
    resumed = json.loads(capsys.readouterr().out)
    assert resumed["target"] == "sindy"
    assert "amortized_poincare" in resumed["results"]["sindy"]["manifests"]


def test_cli_resume_skips_legacy_clifford_feasibility_checkpoint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    import torch
    import torch.nn as nn

    from intertwiner.cli import main as cli_main
    from intertwiner.training_generators_base import ContentAddressedCheckpointStore

    class _LegacyFeasNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(10, 32, dtype=torch.float64),
                nn.SiLU(),
                nn.Linear(32, 32, dtype=torch.float64),
                nn.SiLU(),
                nn.Linear(32, 1, dtype=torch.float64),
            )

    ckpt_dir = tmp_path / "ckpts_legacy"
    cstore = ContentAddressedCheckpointStore(ckpt_dir)
    legacy_man = cstore.save(
        _LegacyFeasNet(),
        model_family="clifford_feasibility",
        producer_module="clifford_gatr",
        step=5,
        metrics={"accuracy": 0.5},
        arch_config={"in_dim": 10, "hidden_dim": 32},
    )

    cli_main([
        "train",
        "clifford",
        "--ckpt-dir", str(ckpt_dir),
        "--steps", "3",
        "--batch-size", "4",
        "--device", "cpu",
        "--resume",
        "--json",
    ])
    out = json.loads(capsys.readouterr().out)
    assert "feasibility" in out["results"]["clifford"]["manifests"]

    new_hash = cstore.get_latest_hash("clifford_feasibility")
    assert new_hash is not None and new_hash != legacy_man.checkpoint_hash
    new_meta = cstore.load_metadata(new_hash)
    assert new_meta["arch_config"].get("use_layernorm") is True


def test_dashboard_dsn_redaction_and_nonfinite_rollup(tmp_path: Path) -> None:
    from intertwiner.blackboard_dashboard import (
        YukawaFitRow,
        _compute_pheno_rollup,
        _redact_dsn,
        collect_offline_blob_snapshot,
    )
    from intertwiner.off_blackboard_store import LocalArtifactStore

    assert "supersecret" not in _redact_dsn("postgresql://user:supersecret@127.0.0.1:5432/db")
    assert "my_kv_secret" not in _redact_dsn("host=127.0.0.1 port=5432 user=admin password=my_kv_secret dbname=bb")
    assert "quoted secret" not in _redact_dsn("host=localhost password='quoted secret' dbname=bb")
    red = _redact_dsn("postgresql://alice:s3cr3t@host:badport/db?password=leak")
    assert "s3cr3t" not in red and "leak" not in red
    assert "s3cr3t" not in _redact_dsn("host=localhost sslpassword=s3cr3t dbname=bb")
    assert "[::1]:5432" in _redact_dsn("postgresql://u:pw@[::1]:5432/bb")

    inf_row = YukawaFitRow(
        artifact_hash="a" * 64, ordering="NO", epistemic_state="NUMERICAL_PASS", model_version="v1",
        ood_regime_tag="t", chi2_gut=1.0, chi2_mz=1.0, max_abs_y=1.0, type_ii_frac=0.0,
        log10_mr1=10.0, sum_mnu_mev=60.0, m_bb_mev=2.0, delta_cp_deg=0.0, min_lambda=0.0,
        linked_blobs=0, eta_b_x1e10=float("inf"),
    )
    assert _compute_pheno_rollup([inf_row], [])["NO"]["eta_b_pos"] == 0

    bs_bad = LocalArtifactStore(tmp_path / "corrupt_blobs")
    bad_meta = bs_bad.blobs_dir / "aa" / "aa" / ("a" * 64 + ".meta.json")
    bad_meta.parent.mkdir(parents=True, exist_ok=True)
    bad_meta.write_text("{corrupt json", encoding="utf-8")
    assert collect_offline_blob_snapshot(tmp_path / "corrupt_blobs").blob_summary["corrupt_count"] == 1


def test_cli_feedback_cursors_merge_and_parser_flags(tmp_path: Path) -> None:
    from intertwiner.cli import _load_feedback_cursors, _save_feedback_cursors, build_parser

    assert build_parser().parse_args(["train", "all", "--device", "cuda:0"]).device == "cuda:0"
    _save_feedback_cursors(tmp_path, {"yukawa": 128, "sindy": 96})
    assert _load_feedback_cursors(tmp_path) == {"yukawa": 128, "sindy": 96}

    cli_dir = tmp_path / "cli_ckpt"
    _save_feedback_cursors(cli_dir, {"yukawa_flow_M1_10_126_t1": 50, "sindy": 20})
    _save_feedback_cursors(cli_dir, {"yukawa_flow_M3_10_126_120_scpv_t2": 40, "sindy": 10})
    assert _load_feedback_cursors(cli_dir) == {
        "yukawa_flow_M1_10_126_t1": 50,
        "yukawa_flow_M3_10_126_120_scpv_t2": 40,
        "sindy": 20,
    }

    ns_s = build_parser().parse_args(["search", "--device", "cpu", "--chain", "LR_3221", "--sum-mnu-policy-io", "desi_dr2_w0wa"])
    assert ns_s.chain == "LR_3221" and ns_s.sum_mnu_policy_io == "desi_dr2_w0wa"
    ns_w = build_parser().parse_args(["worker", "--dsn", "postgresql://localhost/bb", "--poll-interval", "1.5", "--stale-lock-timeout", "120"])
    assert ns_w.poll_interval == 1.5 and ns_w.stale_lock_timeout == 120.0


def test_cli_dsn_env_fallback_keyboard_interrupt_and_device_validation(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import torch

    from intertwiner.cli.args import _resolve_device, build_parser

    monkeypatch.delenv("INTERTWINER_DSN", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(SystemExit, match="2") as exc_missing:
        cli_cmds.main(["init-db"])
    assert exc_missing.value.code == 2

    monkeypatch.setenv("INTERTWINER_DSN", "postgresql://env_user@localhost/bb")
    ns_env = build_parser().parse_args(["worker"])
    assert ns_env.dsn == "postgresql://env_user@localhost/bb"

    monkeypatch.setattr(
        cli_cmds,
        "_cmd_dashboard",
        lambda _args: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    with pytest.raises(SystemExit, match="130") as exc_kb:
        cli_cmds.main(["dashboard"])
    assert exc_kb.value.code == 130

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(ValueError, match="out of range"):
        _resolve_device("cuda:3")

    import intertwiner.spin10_yukawa_blackboard as syb

    async def _fake_smoke(rounds: int = 6) -> None:
        assert rounds == 2

    monkeypatch.setattr(syb, "_run_full_shooting_and_blob_test", _fake_smoke)
    with caplog.at_level("WARNING"):
        cli_cmds.main(["search", "--rounds", "2"])
    assert any("except --rounds are ignored" in rec.message for rec in caplog.records)


def test_cli_watermark_stale_cursor_expiry_and_replay_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import intertwiner.training_generators_base as tgb
    from intertwiner.cli.train_helpers import (
        _ack_feedback_watermarks,
        _load_persisted_replay,
        _save_feedback_cursors,
        _save_persisted_replay,
    )
    from intertwiner.clifford_yukawa_generator import CliffordRealFormGenerator

    acked: list[dict[str, int]] = []

    async def _fake_ack(_dsn: str, watermarks: dict[str, int]) -> int:
        acked.append(dict(watermarks))
        return len(watermarks)

    monkeypatch.setattr(tgb, "ack_feedback_watermark_in_postgres", _fake_ack)

    t0 = 1_000_000.0
    ckpt_dir = tmp_path / "wm_ckpts"
    _save_feedback_cursors(
        ckpt_dir,
        {"clifford": 10, "yukawa_flow_M1_10_126_t1": 50, "yukawa_flow_M3_10_126_120_scpv_t2": 5},
        active_keys=("clifford", "yukawa_flow_M1_10_126_t1", "yukawa_flow_M3_10_126_120_scpv_t2"),
        now=t0,
    )
    # While all three are fresh, bridge_opt is bounded by the minimum across all three (5)
    cursors = {"clifford": 10, "yukawa_flow_M1_10_126_t1": 50, "yukawa_flow_M3_10_126_120_scpv_t2": 5}
    asyncio.run(
        _ack_feedback_watermarks(
            "postgresql://fake",
            cursors,
            "yukawa_flow_M1_10_126_t1",
            ckpt_dir=ckpt_dir,
            active_families=("yukawa_flow_M1_10_126_t1",),
            stale_ttl_sec=3600.0,
            now=t0 + 60.0,
        )
    )
    assert acked[-1]["bridge_opt"] == 5

    # After stale_ttl_sec elapses and only M1 Yukawa refreshes its timestamp, stale clifford & M3 expire
    _save_feedback_cursors(
        ckpt_dir,
        {"yukawa_flow_M1_10_126_t1": 50},
        active_keys=("yukawa_flow_M1_10_126_t1",),
        now=t0 + 7200.0,
    )
    asyncio.run(
        _ack_feedback_watermarks(
            "postgresql://fake",
            cursors,
            "yukawa_flow_M1_10_126_t1",
            ckpt_dir=ckpt_dir,
            active_families=("yukawa_flow_M1_10_126_t1",),
            stale_ttl_sec=3600.0,
            now=t0 + 7200.0,
        )
    )
    assert acked[-1]["bridge_opt"] == 50

    # Replay persistence across --resume reloads earlier hard negatives
    gen1 = CliffordRealFormGenerator(seed=7)
    gen1.replay.add_negative("fb:1:deadbeef", "NON_COMPACT_REAL_FORM", {"feature_vec": [0.0] * 10})
    _save_persisted_replay(gen1, ckpt_dir, "clifford")

    gen2 = CliffordRealFormGenerator(seed=8)
    loaded = _load_persisted_replay(gen2, ckpt_dir, "clifford")
    assert loaded == {"negatives_loaded": 1, "positives_loaded": 0}
    assert gen2.replay.num_negatives == 1


def test_dashboard_matched_dof_verdict_and_offline_ordering_sign() -> None:
    import numpy as np

    from intertwiner._contracts import GUTYukawaBoundaryExport
    from intertwiner.blackboard_dashboard.models import YukawaFitRow, _compute_no_vs_io_verdict
    from intertwiner.blackboard_dashboard.offline_collector import _score_gut_boundary_offline

    def _mk_row(h: str, ordering: str, model: str, chi2: float, dof: int) -> YukawaFitRow:
        return YukawaFitRow(
            artifact_hash=h, ordering=ordering, epistemic_state="NUMERICAL_PASS",  # type: ignore[arg-type]
            model_version=model, ood_regime_tag=f"yukawa_{model}_{ordering}_TypeI",
            chi2_gut=chi2, chi2_mz=chi2, max_abs_y=0.8, type_ii_frac=0.0, log10_mr1=11.0,
            sum_mnu_mev=65.0, m_bb_mev=2.0, delta_cp_deg=200.0, min_lambda=0.01, linked_blobs=1,
            dof=dof,
        )

    # Unmatched DOF between NO (M1, dof=2) and IO (M3, dof=0) is explicitly annotated
    v_unmatched = _compute_no_vs_io_verdict(
        [_mk_row("a" * 64, "NO", "M1_10_126", 8.0, 2)],
        [_mk_row("b" * 64, "IO", "M3_10_126_120_scpv", 4.0, 0)],
    )
    assert "unmatched model/DOF" in v_unmatched["verdict"]

    # When a matched (model, dof) group exists, comparison stays within the matched group
    v_matched = _compute_no_vs_io_verdict(
        [_mk_row("a" * 64, "NO", "M1_10_126", 5.0, 2)],
        [_mk_row("b" * 64, "IO", "M1_10_126", 12.0, 2), _mk_row("c" * 64, "IO", "M3_10_126_120_scpv", 2.0, 0)],
    )
    assert "unmatched" not in v_matched["verdict"]
    assert v_matched["best_io_hash"] == "b" * 64
    assert "M1_10_126|TypeI|dof=2" in v_matched["matched_groups"]

    # Offline boundary scorer penalizes wrong neutrino ordering sign (NO masses scored as IO)
    b_no_mass = GUTYukawaBoundaryExport(
        bridge_hash="d" * 64,
        config_label="M1_10_126|IO|TypeI",
        v_ew_gev=174.104,
        Y_u=np.diag([1e-5, 4e-3, 0.5]).astype(np.complex128),
        Y_d=np.diag([2e-5, 4e-4, 0.01]).astype(np.complex128),
        Y_e=np.diag([3e-6, 6e-4, 0.01]).astype(np.complex128),
        Y_nu=np.zeros((3, 3), dtype=np.complex128),
        M_R_gev=np.diag([1e11, 1e12, 1e13]).astype(np.complex128),
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.diag([0.001, 0.0086, 0.050]).astype(np.complex128),  # NO spectrum!
    )
    sc_wrong = _score_gut_boundary_offline(b_no_mass, ordering="IO")
    assert sc_wrong["ordering_sign_ok"] is False
    assert sc_wrong["chi2_gut"] >= 1e6


def test_ack_watermarks_multifamily_yukawa_and_train_stop_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from intertwiner.cli.train import run_training_targets
    from intertwiner.cli.train_helpers import _ack_feedback_watermarks, _save_feedback_cursors

    ckpt_dir = tmp_path / "ckpts_wm"
    t0 = 1_700_000_000.0
    # M3 Yukawa trainer already ran and advanced cursor to 40; M1 was never trained
    _save_feedback_cursors(
        ckpt_dir,
        {"yukawa_flow_M3_10_126_120_scpv_t1": 40},
        active_keys=("yukawa_flow_M3_10_126_120_scpv_t1",),
        now=t0,
    )
    # Now clifford runs alone with default yukawa_cursor_key=M1 and advances clifford to 55
    _save_feedback_cursors(
        ckpt_dir,
        {"clifford": 55},
        active_keys=("clifford",),
        now=t0 + 10.0,
    )

    acked: list[dict[str, int]] = []

    async def _fake_ack(_dsn: str, watermarks: dict[str, int]) -> int:
        acked.append(dict(watermarks))
        return len(watermarks)

    monkeypatch.setattr(
        "intertwiner.training_generators_base.ack_feedback_watermark_in_postgres", _fake_ack
    )
    asyncio.run(
        _ack_feedback_watermarks(
            "postgresql://dummy/db",
            {"clifford": 55},
            "yukawa_flow_M1_10_126_t1",
            ckpt_dir=ckpt_dir,
            active_families=("clifford",),
            now=t0 + 20.0,
        )
    )
    # Must merge on-disk M3 cursor and NOT block bridge_opt on untrained default M1 key
    assert acked == [{"clifford_gatr": 55, "bridge_opt": 40}]

    # Verify stop_event stops run_training_targets("all") cleanly between families
    stop_ev = asyncio.Event()
    called_fams: list[str] = []

    async def _stub_clifford(**_kw: Any) -> tuple[dict[str, Any], int]:
        called_fams.append("clifford")
        stop_ev.set()
        return {
            "ingested": {"positives_ingested": 0, "negatives_ingested": 0},
            "metrics": {},
            "manifests": {},
            "elapsed_sec": 0.01,
        }, 10

    async def _fail_if_called(**_kw: Any) -> tuple[dict[str, Any], int]:
        raise AssertionError("Subsequent family should not run after stop_event is set")

    monkeypatch.setattr("intertwiner.cli.train._train_clifford_target", _stub_clifford)
    monkeypatch.setattr("intertwiner.cli.train._train_yukawa_target", _fail_if_called)
    monkeypatch.setattr("intertwiner.cli.train._train_su2_gnn_target", _fail_if_called)
    monkeypatch.setattr("intertwiner.cli.train._train_qec_bp_target", _fail_if_called)
    monkeypatch.setattr("intertwiner.cli.train._train_sindy_target", _fail_if_called)

    report = asyncio.run(
        run_training_targets("all", ckpt_dir=ckpt_dir, dsn=None, stop_event=stop_ev)
    )
    assert called_fams == ["clifford"]
    assert list(report["results"].keys()) == ["clifford"]


def test_clifford_cli_multi_signature_default_cycle_and_pairs(tmp_path: Path) -> None:
    """
    Verify Task #9:
      1. CLI parser accepts default (omitted), --clifford-sig cycle, and explicit p,q pairs.
      2. resolve_clifford_signature_specs fails closed on non-embedding / malformed inputs.
      3. run_training_targets("clifford") trains & checkpoints default (2,1)/sl2r, explicit
         multi-signature pairs (3,0)/su2, (3,1)/so31, (10,0)/so4, (10,0)/su2 (including 6-ch
         resume), and persisted cycle mode with exact Spin(p,q) equivariance (<1e-12).
    """
    from intertwiner.cli.args import build_parser
    from intertwiner.cli.train import run_training_targets
    from intertwiner.cli.train_clifford import resolve_clifford_signature_specs
    from intertwiner.training_generators_base import ContentAddressedCheckpointStore

    parser = build_parser()
    a_def = parser.parse_args(["train", "clifford"])
    assert a_def.clifford_sig is None and a_def.clifford_subalgebra is None
    a_cyc = parser.parse_args(["train", "clifford", "--clifford-sig", "cycle"])
    assert a_cyc.clifford_sig == ["cycle"]
    a_pairs = parser.parse_args(["train", "clifford", "--clifford-sig", "3,0", "3,1", "10,0:su2"])
    assert a_pairs.clifford_sig == ["3,0", "3,1", "10,0:su2"]

    # Rejection / fail-closed branches
    with pytest.raises(ValueError, match="does not embed"):
        resolve_clifford_signature_specs(["3,0:sl2r"])
    with pytest.raises(ValueError, match="out of supported range"):
        resolve_clifford_signature_specs(["2,0"])
    with pytest.raises(ValueError, match="out of supported range"):
        resolve_clifford_signature_specs(["17,0"])
    with pytest.raises(ValueError, match="Cannot combine"):
        resolve_clifford_signature_specs(["cycle", "3,0"])
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_clifford_signature_specs(["cycle"], clifford_subalgebra="su2")

    # Mode 1: Default (no --clifford-sig) -> (2,1)/sl2r
    ckpt_def = tmp_path / "ckpts_default"
    rep_def = asyncio.run(
        run_training_targets(
            "clifford",
            ckpt_dir=ckpt_def,
            steps=4,
            batch_size=8,
            seed=7,
            device_arg="cpu",
        )
    )
    cl_def = rep_def["results"]["clifford"]
    assert cl_def["metrics"]["denoiser_signature"] == "2,1"
    assert cl_def["metrics"]["denoiser_subalgebra"] == "sl2r"
    assert cl_def["metrics"]["rotor_equivariance_err"] < 1e-12
    assert cl_def["manifests"]["bivector_denoiser"]["model_family"] == "clifford_biv_2_1_sl2r"

    # Mode 2: Explicit multi-signature pairs (3,0), (3,1), (10,0) + explicit subalgebra (10,0:su2)
    ckpt_pairs = tmp_path / "ckpts_pairs"
    rep_pairs = asyncio.run(
        run_training_targets(
            "clifford",
            ckpt_dir=ckpt_pairs,
            steps=3,
            batch_size=8,
            seed=13,
            device_arg="cpu",
            clifford_sig=["3,0", "3,1", "10,0", "10,0:su2"],
        )
    )
    cl_pairs = rep_pairs["results"]["clifford"]
    assert cl_pairs["metrics"]["signatures_trained"] == [
        "3,0:su2",
        "3,1:so31",
        "10,0:so4",
        "10,0:su2",
    ]
    assert cl_pairs["metrics"]["max_rotor_equivariance_err"] < 1e-12
    cstore_p = ContentAddressedCheckpointStore(ckpt_pairs)
    for fam in (
        "clifford_biv_3_0_su2",
        "clifford_biv_3_1_so31",
        "clifford_biv_10_0_so4",
        "clifford_biv_10_0_su2",
    ):
        assert cstore_p.get_latest_hash(fam) is not None

    # Resume a 6-channel (3,1)/so31 checkpoint cleanly
    rep_resume = asyncio.run(
        run_training_targets(
            "clifford",
            ckpt_dir=ckpt_pairs,
            steps=2,
            batch_size=8,
            seed=17,
            device_arg="cpu",
            resume=True,
            clifford_sig=["3,1"],
        )
    )
    cl_res = rep_resume["results"]["clifford"]
    assert cl_res["metrics"]["denoiser_signature"] == "3,1"
    assert cl_res["metrics"]["denoiser_subalgebra"] == "so31"
    assert cl_res["manifests"]["bivector_denoiser"]["model_family"] == "clifford_biv_3_1_so31"
    assert cl_res["metrics"]["rotor_equivariance_err"] < 1e-12

    # Mode 3: Cycle mode rotates across canonical signatures via persisted cursor
    ckpt_cyc = tmp_path / "ckpts_cycle"
    seen_cycle: list[tuple[str, str]] = []
    for i in range(3):
        rep_c = asyncio.run(
            run_training_targets(
                "clifford",
                ckpt_dir=ckpt_cyc,
                steps=2,
                batch_size=8,
                seed=21 + i,
                device_arg="cpu",
                resume=(i > 0),
                clifford_sig="cycle",
            )
        )
        m_c = rep_c["results"]["clifford"]["metrics"]
        seen_cycle.append((str(m_c["denoiser_signature"]), str(m_c["denoiser_subalgebra"])))
        assert m_c["rotor_equivariance_err"] < 1e-12
    assert seen_cycle == [("2,1", "sl2r"), ("3,0", "su2"), ("3,1", "so31")]


def test_dashboard_redact_escaped_space_password_and_populated_pg_collector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib

    from intertwiner.blackboard_dashboard import pg_collector as pg_coll
    from intertwiner.blackboard_dashboard.models import _redact_dsn

    redacted = _redact_dsn(r"host=localhost dbname=bb password=foo\ bar user=alice")
    assert "foo" not in redacted and "bar" not in redacted
    assert "password=***" in redacted

    h_uv = "a" * 64
    h_rg = "b" * 64
    h_x = "c" * 64

    class _PopCur:
        def __init__(self) -> None:
            self.last_sql = ""

        async def __aenter__(self) -> _PopCur:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def execute(self, sql: str, _params: Any = None) -> None:
            self.last_sql = sql

        async def fetchone(self) -> dict[str, Any]:
            if "to_regclass" in self.last_sql:
                return {"has_blobs": True}
            if "orphan_cnt" in self.last_sql:
                return {"orphan_cnt": 2}
            return {"total": 0}

        async def fetchall(self) -> list[dict[str, Any]]:
            if "FROM blackboard_artifacts\n" in self.last_sql and "GROUP BY artifact_kind" in self.last_sql:
                return [{"kind": "BRIDGE_MORPHISM", "state": "SYMBOLIC_PASS", "cnt": 2}]
            if "FROM verification_jobs" in self.last_sql:
                return [{"status": "DONE", "cnt": 2}]
            if "FROM counterexample_feedback" in self.last_sql:
                return [{"violation_code": "ERR", "cnt": 1}]
            if "WITH ranked_fits AS" in self.last_sql:
                return [
                    {
                        "ordering": "NO",
                        "canonical_hash": h_uv,
                        "epistemic_state": "SYMBOLIC_PASS",
                        "model_version": "M3_NO",
                        "ood_regime_tag": "DESI_OK|MBB_OK|PROTON_OK",
                        "uv_residual_l2": 0.4,
                        "uv_sym_dict": {"Yukawa_Chi2_Total": {"op": "rat", "value": {"p": 2, "q": 5}}},
                        "rg_hash": h_rg,
                        "rg_state": "SYMBOLIC_PASS",
                        "rg_residual_l2": 0.5,
                        "rg_sym_dict": {"RG_Chi2_Total": {"op": "rat", "value": {"p": 1, "q": 2}}},
                        "linked_blobs": 1,
                    }
                ]
            if "FROM verification_certificates" in self.last_sql:
                return [
                    {
                        "cert_id": 1,
                        "target_hash": h_uv,
                        "artifact_kind": "BRIDGE_MORPHISM",
                        "ood_regime_tag": "tag",
                        "engine": "SYMPY",
                        "verdict": "PASS",
                        "granted_state": "SYMBOLIC_PASS",
                        "axiom_count": 2,
                        "elapsed_ms": 5,
                        "created_at": "2026-01-01",
                    }
                ]
            if "FROM v_cross_module_invariant_matches" in self.last_sql:
                return [
                    {
                        "expr_hash": h_x,
                        "artifact_count": 2,
                        "artifact_kinds": ["DYNAMICAL_INVARIANT"],
                        "producers": ["jet_sindy_poincare", "rg_gauge_yukawa"],
                        "artifact_hashes": [h_uv, h_rg],
                        "canonical_ast": {"op": "sym", "value": "x"},
                    }
                ]
            if "FROM artifact_blobs" in self.last_sql:
                return [{"kind": "COUPLED_RG_RESULT", "storage_format": "npz", "cnt": 3, "total_bytes": 1024}]
            return []

    class _PopConn:
        async def __aenter__(self) -> _PopConn:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        @contextlib.asynccontextmanager
        async def transaction(self) -> Any:
            yield

        def cursor(self, **_kw: Any) -> _PopCur:
            return _PopCur()

    class _PopPsycopg:
        class AsyncConnection:
            @staticmethod
            async def connect(_dsn: str) -> _PopConn:
                return _PopConn()

    monkeypatch.setattr(pg_coll, "psycopg", _PopPsycopg)
    monkeypatch.setattr(pg_coll, "dict_row", object())
    snap = asyncio.run(pg_coll.collect_postgres_snapshot("postgresql://u:s@localhost/db"))
    assert len(snap.no_fits) == 1
    assert snap.no_fits[0].chi2_gut == pytest.approx(0.4)
    assert snap.no_fits[0].chi2_mz == pytest.approx(0.5)
    assert len(snap.cross_model_matches) == 1
    assert snap.blob_summary["total_bytes"] == 1024
    assert snap.blob_summary["unlinked_blobs"] == 2


@pytest.mark.asyncio
async def test_ack_feedback_watermarks_seeds_legacy_cursor_timestamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import intertwiner.training_generators_base as tgb
    from intertwiner.cli.train_helpers import _ack_feedback_watermarks, _load_feedback_cursor_timestamps

    (tmp_path / "feedback_cursors.json").write_text(
        json.dumps({"clifford": 10, "yukawa_flow_legacy": 5}), encoding="utf-8"
    )
    acked: list[dict[str, int]] = []

    async def _fake_ack(_dsn: str, wms: dict[str, int]) -> int:
        acked.append(dict(wms))
        return 0

    monkeypatch.setattr(tgb, "ack_feedback_watermark_in_postgres", _fake_ack)
    cursors = {"clifford": 10, "yukawa_flow_legacy": 5}
    await _ack_feedback_watermarks(
        "postgresql://fake",
        cursors,
        "yukawa_flow_M1_10_126_t1",
        ckpt_dir=tmp_path,
        active_families=("clifford",),
        stale_ttl_sec=60.0,
        now=1000.0,
    )
    ts = _load_feedback_cursor_timestamps(tmp_path)
    assert ts["yukawa_flow_legacy"] == pytest.approx(1000.0)


@pytest.mark.asyncio
async def test_qec_bp_resume_preserves_n_iters_12(tmp_path: Path) -> None:
    import torch

    from intertwiner.cli.train_targets import _train_qec_bp_target
    from intertwiner.training_generators_base import ContentAddressedCheckpointStore

    ckpt_store = ContentAddressedCheckpointStore(tmp_path)
    res1, _ = await _train_qec_bp_target(
        ckpt_store=ckpt_store,
        blob_store=None,
        dsn=None,
        steps=2,
        batch_size=2,
        fam_seed=11,
        device=torch.device("cpu"),
        feedback_limit=8,
        resume=False,
        qec_iters=12,
        fam_cursor=0,
    )
    assert res1["metrics"]["n_iters"] == 12

    res2, _ = await _train_qec_bp_target(
        ckpt_store=ckpt_store,
        blob_store=None,
        dsn=None,
        steps=2,
        batch_size=2,
        fam_seed=12,
        device=torch.device("cpu"),
        feedback_limit=8,
        resume=True,
        qec_iters=None,
        fam_cursor=0,
    )
    assert res2["metrics"]["n_iters"] == 12


def test_cli_export_and_verify_lean_dispatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    import intertwiner.lean4_verifier_plugin.dispatcher as l4_disp
    import intertwiner.lean4_verifier_plugin.lake_verify as l4_lv

    export_calls: list[dict[str, Any]] = []

    async def _fake_export(**kwargs: Any) -> dict[str, Any]:
        export_calls.append(kwargs)
        ok = kwargs.get("limit", 10) != 99
        return {
            "exported_count": 1,
            "out_dir": str(kwargs["out_dir"]),
            "toolchain": kwargs["toolchain"],
            "modules": [{"module_name": "ModA", "artifact_kind": "ALGEBRAIC_SPEC", "theorems": ["thm1"]}],
            "lake_build_ok": ok,
            "verified_theorems_count": 1 if ok else 0,
        }

    monkeypatch.setattr(l4_disp, "export_formally_proven_to_lake", _fake_export)

    out_dir = tmp_path / "lake_out"
    cli_cmds.main(["export-lean", "--dsn", "postgresql://fake", "--out-dir", str(out_dir), "--verify", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["exported_count"] == 1
    assert payload["lake_build_ok"] is True
    assert export_calls[-1]["verify"] is True
    assert export_calls[-1]["paranoid"] is True

    cli_cmds.main(["export-lean", "--dsn", "postgresql://fake", "--out-dir", str(out_dir), "--verify"])
    text_out = capsys.readouterr().out
    assert "Exported 1 FORMALLY_PROVEN artifact(s)" in text_out
    assert "4-gate verify: ok=True" in text_out

    with pytest.raises(SystemExit, match="1"):
        cli_cmds.main(["export-lean", "--dsn", "postgresql://fake", "--out-dir", str(out_dir), "--verify", "--limit", "99"])
    capsys.readouterr()

    # verify-lean text + json + failure exit
    def _fake_verify_lake(lake_dir: str | Path, **_kw: Any) -> dict[str, Any]:
        ok = "fail" not in str(lake_dir)
        return {
            "lake_dir": str(lake_dir),
            "ok": ok,
            "verified_theorems_count": 3 if ok else 0,
            "gates": {"gate4_paranoid": {"status": "PASS" if ok else "FAIL"}},
        }

    monkeypatch.setattr(l4_lv, "verify_lake_project", _fake_verify_lake)
    cli_cmds.main(["verify-lean", str(tmp_path / "good"), "--no-paranoid", "--json"])
    v_json = json.loads(capsys.readouterr().out)
    assert v_json["ok"] is True
    assert v_json["verified_theorems_count"] == 3

    cli_cmds.main(["verify-lean", str(tmp_path / "good")])
    assert "ok=True (theorems=3, paranoid=PASS)" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="1"):
        cli_cmds.main(["verify-lean", str(tmp_path / "fail_dir")])
    capsys.readouterr()


def test_cli_search_with_dsn_and_dashboard_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import contextlib
    import json
    from dataclasses import asdict

    import intertwiner._shared as shared_mod
    import intertwiner.blackboard_controller as bc_mod
    import intertwiner.blackboard_dashboard.render as dash_render
    import intertwiner.spin10_yukawa_blackboard as syb_mod

    captured: dict[str, Any] = {}

    @contextlib.asynccontextmanager
    async def _fake_pool(_dsn: str, **_kw: Any) -> Any:
        yield object()

    class _FakeStore:
        def __init__(self, dsn: str, *, pool: Any = None) -> None:
            captured["dsn"] = dsn
            captured["pool"] = pool

    class _FakeCtrl:
        def __init__(self, store: Any, **kwargs: Any) -> None:
            captured["store"] = store
            captured["ctrl_kwargs"] = kwargs

        async def run(self, *, max_rounds: int | None, sleep_sec: float) -> None:
            captured["max_rounds"] = max_rounds
            captured["sleep_sec"] = sleep_sec

    monkeypatch.setattr(shared_mod, "open_async_pg_pool", _fake_pool)
    monkeypatch.setattr(bc_mod, "PostgresBlackboardStore", _FakeStore)
    monkeypatch.setattr(syb_mod, "YukawaOuterSearchController", _FakeCtrl)

    cli_cmds.main(
        [
            "search",
            "--dsn",
            "postgresql://fake",
            "--rounds",
            "0",
            "--chain",
            "none",
            "--blob-dir",
            str(tmp_path / "blobs"),
            "--ckpt-dir",
            str(tmp_path / "ckpts"),
            "--sleep",
            "0.25",
            "--seed",
            "77",
        ]
    )
    assert captured["dsn"] == "postgresql://fake"
    assert captured["max_rounds"] is None
    assert captured["sleep_sec"] == pytest.approx(0.25)
    assert captured["ctrl_kwargs"]["yukawa_hyperparams"].intermediate_chain is None
    assert captured["ctrl_kwargs"]["seed"] == 77

    # Dashboard CLI --json via both --blob-dir and --dsn
    from intertwiner.blackboard_dashboard.models import DashboardSnapshot

    fake_snap = DashboardSnapshot(
        mode="offline_blobs",
        source_label="test_blobs",
        generated_at_utc="2026-01-01T00:00:00Z",
        artifact_matrix={"HIGGS_SPECTRUM": {"SYMBOLIC_PASS": 1}},
        job_queue_counts={},
        unconsumed_feedback_by_code={},
        no_fits=[],
        io_fits=[],
        no_vs_io_verdict={"no_count": 1, "io_count": 0},
        pheno_gate_rollup={},
        recent_certificates=[],
        cross_model_matches=[],
        blob_summary={"total": 1, "corrupt_count": 0},
    )
    monkeypatch.setattr(dash_render, "collect_offline_blob_snapshot", lambda *_a, **_kw: fake_snap)

    async def _fake_pg_snap(*_a: Any, **_kw: Any) -> DashboardSnapshot:
        return fake_snap

    monkeypatch.setattr(dash_render, "collect_postgres_snapshot", _fake_pg_snap)

    cli_cmds.main(["dashboard", "--blob-dir", str(tmp_path), "--json"])
    blob_json = json.loads(capsys.readouterr().out)
    assert blob_json == asdict(fake_snap)

    cli_cmds.main(["dashboard", "--dsn", "postgresql://fake", "--json"])
    pg_json = json.loads(capsys.readouterr().out)
    assert pg_json["mode"] == "offline_blobs"
    assert pg_json["artifact_matrix"] == {"HIGGS_SPECTRUM": {"SYMBOLIC_PASS": 1}}

