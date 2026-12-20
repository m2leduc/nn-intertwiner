from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from intertwiner._contracts import (
    BlobSidecarMetaDict,
    CheckpointMetaDict,
    CounterexampleRow,
    GUTYukawaBoundaryExport,
    TrainReportDict,
)
from intertwiner._shared import sanitize_json, validate_sha256_hex
from intertwiner.blackboard_ast import ExactRational
from intertwiner.clifford_yukawa_generator import CliffordRealFormGenerator
from intertwiner.gap_lie_verifier import (
    AlgebraicSpecRef,
    DynamicalSpecRef,
    verify_structure_constants_against_algebraic_spec,
)
from intertwiner.off_blackboard_store import LocalArtifactStore
from intertwiner.rg_beta_generator import JetSpaceSample
from intertwiner.training_generators_base import ContentAddressedCheckpointStore


@pytest.mark.gap  # live external-tool test: exercises the real GAP Lie verifier end-to-end
def test_real_verifier_to_counterexample_to_generator_and_allow_nan_false() -> None:
    alg_a1 = AlgebraicSpecRef(canonical_hash="b" * 64, cartan_type="A1")
    # sl(2, R) non-compact structure constants ([e0, e1]=e1, [e0, e2]=-e2, [e1, e2]=e0)
    dyn_sl2r = DynamicalSpecRef(
        canonical_hash="a" * 64,
        generator_names=["e0", "e1", "e2"],
        structure_constants={
            "e0,e1->e1": ExactRational(p=1, q=1),
            "e0,e2->e2": ExactRational(p=-1, q=1),
            "e1,e2->e0": ExactRational(p=1, q=1),
        },
    )
    cert, _ = verify_structure_constants_against_algebraic_spec(
        dyn_sl2r, alg_a1, real_form_policy="compact"
    )
    assert cert.verdict == "FAIL"
    assert cert.counterexample_witness is not None

    row = CounterexampleRow(
        feedback_id=1,
        target_hash="a" * 64,
        target_producer="clifford_gatr",
        violation_code=str(cert.counterexample_witness["failures"][0]["violation"]),
        witness=cert.counterexample_witness,
    )
    dumped = json.dumps(sanitize_json(row.witness), allow_nan=False)
    assert "NON_COMPACT_REAL_FORM" in dumped

    gen = CliffordRealFormGenerator(seed=42)
    stats = gen.ingest_feedback([row])
    assert stats["negatives_ingested"] == 1


def test_storage_and_boundary_hash_round_trips_and_contracts(tmp_path: Path) -> None:
    # 1. GUTYukawaBoundaryExport deterministic content_hash + BlobSidecarMetaDict
    eye3 = np.eye(3, dtype=np.complex128)
    boundary = GUTYukawaBoundaryExport(
        bridge_hash="b" * 64,
        config_label="contract_test",
        v_ew_gev=174.0,
        Y_u=0.01 * eye3,
        Y_d=0.02 * eye3,
        Y_e=0.03 * eye3,
        Y_nu=0.04 * eye3,
        M_R_gev=1e14 * eye3,
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=1e-2 * eye3,
    )
    h1 = boundary.content_hash()
    h2 = boundary.content_hash()
    validate_sha256_hex(h1)
    assert h1 == h2

    blob_store = LocalArtifactStore(tmp_path / "blobs")
    t_grid = np.linspace(0.0, 1.0, 4, dtype=np.float64)
    trajs = [[JetSpaceSample(scale_log_mu=float(t), jet_order=1, jets={"x": [float(t), 1.0]}) for t in t_grid]]
    blob_rec = blob_store.put_jet_trajectories(trajs, symbol_order=["x"])
    sidecar: BlobSidecarMetaDict = json.loads(blob_store._meta_path(blob_rec.blob_hash).read_text(encoding="utf-8"))
    assert sidecar["blob_hash"] == blob_rec.blob_hash
    assert sidecar["schema_version"] == 1
    assert blob_store.verify_all()["corrupt_count"] == 0

    # 2. ContentAddressedCheckpointStore CheckpointMetaDict round-trip
    ckpt_store = ContentAddressedCheckpointStore(tmp_path / "ckpts")
    lin = nn.Linear(3, 2)
    man = ckpt_store.save(
        lin,
        model_family="contract_linear",
        producer_module="clifford_gatr",
        step=5,
        metrics={"loss": 0.125},
        arch_config={"in_features": 3, "out_features": 2},
    )
    meta: CheckpointMetaDict = ckpt_store.load_metadata(man.checkpoint_hash)
    assert meta["checkpoint_hash"] == man.checkpoint_hash
    assert meta["arch_config"] == {"in_features": 3, "out_features": 2}
    lin2 = nn.Linear(3, 2)
    ckpt_store.load_into(lin2, man.checkpoint_hash, device=torch.device("cpu"), verify_hash=True)
    torch.testing.assert_close(lin2.weight, lin.weight)

    # 3. TrainReportDict structural check
    report: TrainReportDict = {
        "target": "clifford",
        "device": "cpu",
        "ckpt_dir": str(tmp_path / "ckpts"),
        "blob_dir": None,
        "total_elapsed_sec": 0.5,
        "results": {
            "clifford": {
                "ingested": {"negatives_ingested": 0, "positives_ingested": 0},
                "metrics": {"loss": 0.1},
                "manifests": {},
                "elapsed_sec": 0.5,
                "buffer_sizes": {"positives": 0, "negatives": 0},
            }
        },
    }
    assert json.loads(json.dumps(report, allow_nan=False))["target"] == "clifford"
