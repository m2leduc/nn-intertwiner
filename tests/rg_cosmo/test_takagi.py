from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from jaxtyping import TypeCheckError

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner.rg_gauge_yukawa import run_coupled_gut_to_ir_rg, takagi_factorization
from intertwiner.spin10_leptogenesis_cosmo.cp_asymmetry import compute_active_rhn_cp_block
from intertwiner.spin10_unification_proton.stage1_rge import match_gut_boundary_to_stage1


@pytest.mark.parametrize("shape", [(), (3,), (0, 2), (1, 2), (3, 1), (2, 3, 3)])
def test_takagi_rejects_nonsquare_inputs_before_shortcuts(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="square matrix"):
        takagi_factorization(np.ones(shape, dtype=np.complex128))


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4])
def test_takagi_supports_changing_active_rank(n: int) -> None:
    spectrum = np.arange(1, n + 1, dtype=np.float64)
    matrix = np.diag(-spectrum)
    u, masses = takagi_factorization(matrix)
    assert u.shape == (n, n)
    assert (u.dtype, masses.dtype) == (np.complex128, np.float64)
    np.testing.assert_allclose(masses, spectrum, rtol=1e-14, atol=0)
    np.testing.assert_allclose(u @ np.diag(masses) @ u.T, matrix, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_cp_block_checks_precision_before_casting(dtype: type[np.generic]) -> None:
    matrix = np.eye(3)
    with pytest.raises(TypeCheckError, match="parameters"):
        compute_active_rhn_cp_block(matrix, matrix, matrix.astype(dtype))


def _gut_boundary(n: int) -> GUTYukawaBoundaryExport:
    yukawa = np.diag([0.001, 0.01, 0.1])
    return GUTYukawaBoundaryExport(
        bridge_hash="a" * 64, config_label="test", v_ew_gev=174.104,
        Y_u=yukawa, Y_d=yukawa, Y_e=yukawa, Y_nu=yukawa[:, :n],
        M_R_gev=np.diag(np.arange(1, n + 1, dtype=np.float64)) * 1e4,
        M_L_gev=yukawa * 1e-12, M_nu_light_ev=yukawa,
    )


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_rg_matches_active_majorana_dimension_to_neutrino_columns(n: int) -> None:
    boundary = _gut_boundary(n)
    result = run_coupled_gut_to_ir_rg(
        boundary, mu_gut_gev=1e6, mu_ir_gev=1e5, points_per_segment=3, loop_order=1
    )
    assert result.states[-1].M_R.shape == (n, n)
    assert result.states[-1].Y_nu.shape == (3, n)
    with pytest.raises(ValueError, match="M_R_gev must have shape"):
        run_coupled_gut_to_ir_rg(replace(boundary, M_R_gev=np.eye((n + 1) % 4)))


@pytest.mark.parametrize("shape", [(3,), (1, 3), (3, 4)])
def test_rg_rejects_invalid_neutrino_yukawa_axes(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="Y_nu must have shape"):
        run_coupled_gut_to_ir_rg(replace(_gut_boundary(3), Y_nu=np.ones(shape)))


@pytest.mark.parametrize("field", ["M_R_gev", "M_L_gev"])
@pytest.mark.parametrize("malformed", [False, True])
def test_rg_input_validation_precedes_casting_and_symmetrization(field: str, malformed: bool) -> None:
    bad = np.ones((1, 3)) if malformed else np.eye(3, dtype=np.float32)
    boundary = replace(_gut_boundary(3), **{field: bad})
    error = ValueError if malformed else TypeError
    message = f"{field} must have shape" if malformed else f"{field} must be float64 or complex128"
    with pytest.raises(error, match=message):
        run_coupled_gut_to_ir_rg(boundary)
    with pytest.raises(error, match=message):
        match_gut_boundary_to_stage1(
            boundary, "PS_422", alpha_inv_int_gut=np.full(3, 40.0), t_gut=36.0, v_R_gev=1e14
        )
