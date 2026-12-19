"""VEV constraints passed from Yukawa fits to the Higgs stabilizer."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from intertwiner.clifford_yukawa_higgs import Spin10SMMassAnalyzer, Spin10YukawaBasis
from intertwiner.spin10_yukawa_blackboard.models import (
    _decompose_scale_separated_vev_matrices,
    package_yukawa_fit_as_bridge,
)
from intertwiner.spin10_yukawa_observables import DifferentiableSpin10MassExtractor
from intertwiner.spin10_yukawa_optimizer import (
    OptimizerConfig,
    YukawaFitResult,
    optimize_spin10_yukawa_texture,
)


@pytest.fixture(scope="module")
def extractor() -> DifferentiableSpin10MassExtractor:
    return DifferentiableSpin10MassExtractor(Spin10YukawaBasis(device=torch.device("cpu")))


@pytest.fixture(scope="module")
def legacy_fit(extractor: DifferentiableSpin10MassExtractor) -> YukawaFitResult:
    config = OptimizerConfig(batch_size=4, adam_steps=2, top_k_polish=1, lbfgs_steps=2, basin_hops=0)
    fit = optimize_spin10_yukawa_texture(extractor, config)
    # Known complex projections with three nonzero constraints, stored in the old format.
    return replace(
        fit,
        v10=extractor.v10_Hu.numpy(),
        v126=(3j * extractor.v126_DR - 2 * extractor.v126_Su).numpy(),
        v126_dr=None,
        v126_ew=None,
        v126_dl=None,
    )


@pytest.mark.parametrize("name", ["v126_DR", "v126_DL"])
@pytest.mark.parametrize("value", [0.0, 1e-20, math.nan, math.inf])
def test_legacy_bridge_rejects_invalid_projection_direction(
    extractor: DifferentiableSpin10MassExtractor,
    legacy_fit: YukawaFitResult,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    value: float,
) -> None:
    monkeypatch.setitem(extractor._buffers, name, torch.full_like(extractor.v126_DR, value))
    with pytest.raises(ValueError, match=rf"{name}.*norm"):
        package_yukawa_fit_as_bridge(extractor, legacy_fit)


def test_legacy_projections_preserve_phase_order_and_type_ii_direction(
    extractor: DifferentiableSpin10MassExtractor,
    legacy_fit: YukawaFitResult,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    analyzer = Spin10SMMassAnalyzer(extractor.basis)
    expected = [analyzer.M_Hu_10, 1j * analyzer.M_Delta_R_126, -analyzer.M_Sigma_u_126]
    # Rephasing a projection direction leaves its Hermitian projector unchanged.
    monkeypatch.setitem(extractor._buffers, "v126_DR", 2j * extractor.v126_DR)
    monkeypatch.setitem(extractor._buffers, "v126_DL", 0.25 * extractor.v126_DL)
    actual = _decompose_scale_separated_vev_matrices(extractor, legacy_fit)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)

    type_ii = replace(
        legacy_fit,
        config=replace(legacy_fit.config, include_type_ii=True),
        M_L=1e-10 * np.eye(3, dtype=np.complex128),
    )
    actual = _decompose_scale_separated_vev_matrices(extractor, type_ii)
    torch.testing.assert_close(actual, [*expected, analyzer.M_Delta_L_126], rtol=0, atol=1e-12)


def test_separated_fit_skips_zero_vevs_without_using_legacy_buffers(
    extractor: DifferentiableSpin10MassExtractor,
    legacy_fit: YukawaFitResult,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit = replace(
        legacy_fit,
        v10=np.zeros_like(legacy_fit.v10),
        v126_dr=(1e14 * extractor.v126_DR).numpy(),
        v126_ew=(10.0 * extractor.v126_Su).numpy(),
        v126_dl=np.zeros_like(legacy_fit.v126),
    )
    monkeypatch.setitem(extractor._buffers, "v126_DR", torch.zeros_like(extractor.v126_DR))
    monkeypatch.setitem(extractor._buffers, "v126_DL", torch.zeros_like(extractor.v126_DL))
    analyzer = Spin10SMMassAnalyzer(extractor.basis)
    actual = _decompose_scale_separated_vev_matrices(extractor, fit)
    torch.testing.assert_close(actual, [analyzer.M_Delta_R_126, analyzer.M_Sigma_u_126], rtol=0, atol=1e-12)

    invalid = replace(fit, v126_ew=np.full_like(fit.v126, np.nan))
    with pytest.raises(ValueError, match="VEV matrix.*non-finite norm"):
        _decompose_scale_separated_vev_matrices(extractor, invalid)
