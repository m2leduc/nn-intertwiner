from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner._shared import sanitize_json
from intertwiner.blackboard_controller.models import SearchMemory
from intertwiner.blackboard_controller.proposal_rg import _RgAndSindyProposalMixin
from intertwiner.cli.train_targets import _train_qec_bp_target
from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
from intertwiner.off_blackboard_store import LocalArtifactStore
from intertwiner.spin10_leptogenesis_cosmo import evaluate_flavored_leptogenesis
from intertwiner.spin10_yukawa_observables import (
    BatchedSpin10YukawaTexture,
    DifferentiableSpin10MassExtractor,
)
from intertwiner.training_generators_base import ContentAddressedCheckpointStore


@pytest.mark.asyncio
async def test_qec_bp_resume_preserves_n_iters_12(tmp_path: Path) -> None:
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


def test_m3_y126_diag_signs_restoration_and_chi2_mz_sorting() -> None:
    extractor = DifferentiableSpin10MassExtractor(Spin10YukawaBasis(device=torch.device("cpu")))
    mdl = BatchedSpin10YukawaTexture(
        extractor, batch_size=1, mode="M3_10_126_120_scpv", include_type_ii=True
    ).cpu()
    custom_signs = torch.tensor([[1.0, -1.0, 1.0]], dtype=torch.float64)
    mdl.y126_diag_signs.copy_(custom_signs)
    assert mdl.y126_diag_signs.shape == (1, 3)
    torch.testing.assert_close(mdl.y126_diag_signs, custom_signs)

    rows = [
        {"chi2_mz": 18.0, "chi2_gut": 2.0, "label": "worse_mz"},
        {"chi2_mz": 4.5, "chi2_gut": 9.0, "label": "best_mz"},
        {"chi2_mz": float("nan"), "chi2_gut": 0.1, "label": "nan_mz"},
    ]
    sorted_rows = sorted(
        rows,
        key=lambda r: (
            r["chi2_mz"] if math.isfinite(float(r["chi2_mz"])) else float("inf"),
            r["chi2_gut"] if math.isfinite(float(r["chi2_gut"])) else float("inf"),
        ),
    )
    assert [r["label"] for r in sorted_rows] == ["best_mz", "worse_mz", "nan_mz"]


def test_proposal_rg_degree_2_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_degs: list[int] = []

    class _DummyDynArt:
        class _Spec:
            invariant_count_gap = 1
            symmetry_generators: list[Any] = []

        spec = _Spec()

    def _fake_analyze(*_args: Any, **kwargs: Any) -> Any:
        captured_degs.append(int(kwargs["sindy_poly_degree"]))
        return _DummyDynArt()

    monkeypatch.setattr("intertwiner.blackboard_controller.proposal_rg.analyze_jet_trajectories", _fake_analyze)
    monkeypatch.setattr(
        "intertwiner.blackboard_controller.proposal_rg.attach_sindy_vector_field",
        lambda d: d,
    )

    class _DummyRG(_RgAndSindyProposalMixin):
        def __init__(self) -> None:
            import random

            self.rng = random.Random(42)
            self.np_rng = np.random.default_rng(42)
            self.device = torch.device("cpu")
            self._last_rg_model_version = "test"

        def _load_trained_su2_layer(self) -> tuple[Any, str]:
            return None, "test_su2"

        def _load_trained_qec_decoder(self) -> tuple[Any, str]:
            return None, "test_qec"

    dummy = _DummyRG()
    dummy._rg_mode_cursor = 5  # selects "exact_rg_1loop"
    mem = SearchMemory(sindy_poly_degree=3)
    dummy.build_rg_and_sindy_experiment(mem, [])
    assert captured_degs == [2]


def test_leptogenesis_report_arithmetic_and_nonfinite_sanitize() -> None:
    eye3 = np.eye(3, dtype=np.complex128)
    boundary = GUTYukawaBoundaryExport(
        bridge_hash="0" * 64,
        config_label="reg_test",
        v_ew_gev=174.0,
        Y_u=0.01 * eye3,
        Y_d=0.02 * eye3,
        Y_e=0.03 * eye3,
        Y_nu=0.05 * eye3,
        M_R_gev=np.diag([1e10, 1e12, 1e14]).astype(np.complex128),
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=1e-2 * eye3,
    )
    lep = evaluate_flavored_leptogenesis(boundary, include_n2_contribution=True)
    assert math.isfinite(lep.eta_B_total)
    assert lep.eta_B_total == pytest.approx(lep.eta_B_n1 + lep.eta_B_n2_est, rel=1e-12, abs=1e-30)
    assert lep.eta_B_ratio == pytest.approx(lep.eta_B_total / lep.eta_B_obs, rel=1e-12, abs=1e-12)

    # Non-finite stall telemetry sanitization must never emit NaN/Infinity into JSON
    sanitized = sanitize_json({"chi2_gut": float("nan"), "chi2_mz": float("inf"), "step": 5})
    dumped = json.dumps(sanitized, allow_nan=False)
    assert json.loads(dumped) == {"chi2_gut": None, "chi2_mz": None, "step": 5}
    StoreCls = LocalArtifactStore  # keep import verified
    assert StoreCls is not None
