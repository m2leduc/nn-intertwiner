from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from intertwiner._shared import canonical_json_bytes, validate_sha256_hex
from intertwiner.blackboard_ast import ExactRational, ExprAST
from intertwiner.blackboard_controller.stores import InMemoryBlackboardStore
from intertwiner.blackboard_worker.dispatcher import VerificationGateDispatcher
from intertwiner.cli.train_helpers import _ack_feedback_watermarks, _load_feedback_cursor_timestamps
from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis, analyze_higgs_breaking_pattern
from intertwiner.off_blackboard_store import LocalArtifactStore
from intertwiner.sindy_training_generator import SINDyTrajectoryGenerator


@pytest.mark.asyncio
async def test_inmemory_store_submit_rejects_unknown_parent_and_skips_gauge_fixed_derived() -> None:
    store = InMemoryBlackboardStore()
    unknown = "0" * 64
    with pytest.raises(ValueError, match="Unknown parent_hashes"):
        await store.submit(
            artifact_kind="ALGEBRAIC_SPEC",
            payload={"cartan_type": "A1"},
            producer_module="clifford_gatr",
            model_version="v1",
            precision_mode="exact",
            ood_regime_tag="test",
            invariance_class="STRICT_INVARIANT",
            parent_hashes=(unknown,),
        )
    assert store.artifacts == {}

    class _FakeDispatcher:
        def evaluate(self, **_kw: Any) -> Any:
            from intertwiner.blackboard_worker import GateEvaluationResult

            expr = ExprAST(op="sym", value="x")
            return GateEvaluationResult(
                target_hash=_kw["canonical_hash"],
                verifier_engine="SYMPY",
                verdict="PASS",
                granted_state="SYMBOLIC_PASS",
                checked_axioms=["TEST"],
                proof_or_log_hash="1" * 64,
                counterexample_witness=None,
                elapsed_ms=0,
                derived_exprs=[
                    type(
                        "_Idx",
                        (),
                        {"expr_hash": "a" * 64, "role": "TEST", "label": "x", "canonical_ast": expr},
                    )()
                ],
            )

    store_gf = InMemoryBlackboardStore(dispatcher=_FakeDispatcher())  # type: ignore[arg-type]
    await store_gf.submit(
        artifact_kind="ALGEBRAIC_SPEC",
        payload={"cartan_type": "A1"},
        producer_module="clifford_gatr",
        model_version="v1",
        precision_mode="exact",
        ood_regime_tag="test",
        invariance_class="GAUGE_FIXED_REP",
    )
    assert store_gf.expr_index == {}


def test_bridge_gate_verifies_formal_equation_and_fails_closed() -> None:
    dispatcher = VerificationGateDispatcher(enable_spinor_screen=False)
    bad_bridge = {
        "source_hash": None,
        "target_hash": None,
        "source_label": "src",
        "target_label": "tgt",
        "morphism_kind": "DUALITY_INTERTWINER",
        "symbol_dictionary": {"a": ExprAST(op="rat", value=ExactRational(p=2, q=1)).model_dump(mode="json")},
        "commuting_checks": [
            {
                "source_op": "X",
                "target_op": "Y",
                "discrepancy_norm": 0.0,
                "exact_symbolic_match": True,
                "formal_equation": ExprAST(
                    op="eq",
                    args=(
                        ExprAST(op="sym", value="a"),
                        ExprAST(op="rat", value=ExactRational(p=3, q=1)),
                    ),
                ).model_dump(mode="json"),
            }
        ],
        "validity_constraints": [],
        "metric_axioms": [],
    }
    res = dispatcher._verify_bridge_morphism("a" * 64, bad_bridge)
    assert res.verdict == "FAIL"
    assert res.counterexample_witness is not None
    assert res.counterexample_witness["violation"] == "COMMUTING_FORMAL_EQUATION_CONTRADICTION"

    good_bridge = {
        **bad_bridge,
        "commuting_checks": [
            {
                "source_op": "X",
                "target_op": "Y",
                "discrepancy_norm": 0.0,
                "exact_symbolic_match": True,
                "formal_equation": ExprAST(
                    op="eq",
                    args=(
                        ExprAST(op="sym", value="a"),
                        ExprAST(op="rat", value=ExactRational(p=2, q=1)),
                    ),
                ).model_dump(mode="json"),
            }
        ],
    }
    res_ok = dispatcher._verify_bridge_morphism("b" * 64, good_bridge)
    assert res_ok.verdict == "PASS"


def test_higgs_breaking_bridge_uses_labels_not_slug_hashes() -> None:
    basis = Spin10YukawaBasis()
    rep = analyze_higgs_breaking_pattern(basis, stage_name="test_stage")
    assert rep.bridge.source_hash is None
    assert rep.bridge.target_hash is None
    assert rep.bridge.source_label == "uv_spin10_cl10_0"
    assert rep.bridge.target_label is not None and "test_stage" in rep.bridge.target_label
    validate_sha256_hex(rep.bridge_hash, label="bridge_hash")


@pytest.mark.asyncio
async def test_ack_feedback_watermarks_seeds_legacy_cursor_timestamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "feedback_cursors.json").write_text(
        json.dumps({"clifford": 10, "yukawa_flow_legacy": 5}), encoding="utf-8"
    )
    acked: list[dict[str, int]] = []

    async def _fake_ack(_dsn: str, wms: dict[str, int]) -> int:
        acked.append(dict(wms))
        return 0

    import intertwiner.training_generators_base as tgb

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


def test_sindy_bool_true_intrinsic_dim_guard(tmp_path: Path) -> None:
    from intertwiner.rg_beta_generator import JetSpaceSample

    store = LocalArtifactStore(tmp_path)
    t_grid = np.linspace(0.0, 1.0, 16, dtype=np.float64)
    trajs = [
        [
            JetSpaceSample(scale_log_mu=float(t), jet_order=1, jets={"x": [float(t), 1.0], "y": [float(-t), -1.0]})
            for t in t_grid
        ]
    ]
    rec = store.put_jet_trajectories(trajs, symbol_order=["x", "y"])
    meta_path = store._meta_path(rec.blob_hash)
    sidecar = json.loads(meta_path.read_text(encoding="utf-8"))
    sidecar["metadata"]["true_intrinsic_dim"] = True
    meta_path.write_bytes(canonical_json_bytes(sidecar))

    gen = SINDyTrajectoryGenerator(families=("harmonic_2d",), n_points=8, seed=7)
    stats = gen.ingest_feedback((), blob_store=store, blob_limit=4)
    assert stats["positives_ingested"] == 1
    assert gen.replay.sample_positives(1)[0].payload["true_intrinsic_dim"] == 0


def test_backfill_blob_metadata_dry_run_and_apply(tmp_path: Path) -> None:
    from intertwiner.rg_beta_generator import JetSpaceSample

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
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
