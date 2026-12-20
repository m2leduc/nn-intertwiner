"""Independent symbolic & tensor-contraction audit tests for SM+nuSM and Stage-1 RGEs (CP-9 / MN-R7)."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
from tools.rge_audit import (
    build_sm_nusm_model,
    derive_lr_stage1_betas,
    derive_ps_stage1_betas,
    derive_sm_nusm_betas,
    run_all_susy_oracles,
    sympy_buttazzo_quartic_coefficients,
    verify_model_invariants,
)

from intertwiner._shared import run_sandboxed_subprocess, sanitize_subprocess_env
from intertwiner.rg_gauge_yukawa import (
    INV_16PI2,
    INV_16PI2_SQ,
    CoupledRGState,
    compute_coupled_betas,
)
from intertwiner.spin10_unification_proton.stage1_rge import (
    compute_lr_stage1_betas,
    compute_ps_stage1_betas,
)


def _rand_cmat(rng: np.random.Generator, scale: float = 0.25) -> np.ndarray:
    return (rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))) * scale


def _rand_csym(rng: np.random.Generator, scale: float = 0.25) -> np.ndarray:
    mat = _rand_cmat(rng, scale=scale)
    return 0.5 * (mat + mat.T)


def test_rge_audit_isolation_no_intertwiner_imports() -> None:
    """Every module in tools/rge_audit/ must derive RGEs without importing intertwiner."""
    audit_dir = Path(__file__).resolve().parents[2] / "tools" / "rge_audit"
    py_files = sorted(audit_dir.glob("*.py"))
    assert len(py_files) >= 5
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("intertwiner"), f"{path} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert not node.module.startswith("intertwiner"), f"{path} imports from {node.module}"


def test_susy_oracles_certify_mv_engine() -> None:
    """Universal MV I-III engine must pass all 5 independent N=1 SUSY & Majorana oracles."""
    oracles = run_all_susy_oracles()
    expected_keys = {
        "wz_by1_err",
        "wz_by2_err",
        "wz_blam1_err",
        "wz_blam2_err",
        "maj1_by1_err",
        "maj1_blam1_err",
        "maj1_by2_err",
        "maj1_blam2_err",
        "sqed_m_1loop_err",
        "sqed_m_y4_err",
        "sqed_m_total_msbar_err",
        "sqed_m_gauge_only_err",
        "sqed_dterm_nc1_1loop_err",
        "sqed_dterm_nc1_2loop_err",
        "sqed_dterm_nc2_1loop_err",
        "sqed_dterm_nc2_2loop_err",
        "su2_bg1_err",
        "su2_bg2_err",
        "su2_byg1_err",
        "su2_byg2_msbar_err",
        "su2_dterm_1loop_err",
    }
    assert set(oracles.keys()) == expected_keys
    for name, err in oracles.items():
        assert err == pytest.approx(0.0, abs=1e-11), f"Oracle {name} failed with err={err:.3e}"


def test_rge_audit_cli_json_output() -> None:
    """CLI entrypoint python -m tools.rge_audit emits strict finite JSON summary."""
    root = Path(__file__).resolve().parents[2]
    result = run_sandboxed_subprocess(
        [sys.executable, "-m", "tools.rge_audit"],
        cwd=root,
        env=sanitize_subprocess_env(),
        timeout_sec=20,
    )
    assert not result.timed_out
    assert result.returncode == 0, result.stderr[-2000:]
    payload = json.loads(result.stdout)
    assert payload["max_oracle_error"] == pytest.approx(0.0, abs=1e-11)


def test_mv_engine_rejects_gauge_invariance_violation() -> None:
    """Negative control: perturbing a single Yukawa entry breaks SM gauge invariance and fails closed."""
    rng = np.random.default_rng(99)
    model = build_sm_nusm_model(
        _rand_cmat(rng),
        _rand_cmat(rng),
        _rand_cmat(rng),
        _rand_cmat(rng),
        _rand_csym(rng),
        0.13,
        0.46,
        0.65,
        1.18,
    )
    verify_model_invariants(model)
    broken_y0 = model.yukawas[0].copy()
    broken_y0[0, 18] += 0.1
    broken_y0[18, 0] += 0.1
    broken = type(model)(
        yukawas=(broken_y0, *model.yukawas[1:]),
        groups=model.groups,
        mass_matrix=model.mass_matrix,
        lam4=model.lam4,
    )
    with pytest.raises(ValueError, match="Gauge invariance violated"):
        verify_model_invariants(broken)


@pytest.mark.parametrize("seed", [2026, 2027])
def test_sm_nusm_1loop_and_2loop_gauge_quartic_yukawa_weinberg(seed: int) -> None:
    """Audit ALL 1-loop & 2-loop gauge, quartic, Yukawa, and 1-loop M_R/W_nu terms in rge.py."""
    rng = np.random.default_rng(seed)
    yu, yd, ye, ynu = (_rand_cmat(rng) for _ in range(4))
    mr, wnu = _rand_csym(rng), _rand_csym(rng)
    g1, g2, g3, lam = 0.461, 0.652, 1.184, 0.129

    state = CoupledRGState(
        scale_log_mu=0.0,
        g1=g1,
        g2=g2,
        g3=g3,
        lam=lam,
        Y_u=yu,
        Y_d=yd,
        Y_e=ye,
        Y_nu=ynu,
        M_R=mr,
        W_nu=wnu,
    )
    p1 = compute_coupled_betas(state, loop_order=1)
    p2 = compute_coupled_betas(state, loop_order=2)
    ref = derive_sm_nusm_betas(yu, yd, ye, ynu, mr, wnu, lam, g1, g2, g3)

    # 1-loop exact checks (all 10 couplings)
    assert p1[0] / INV_16PI2 == pytest.approx(ref.b1_1, rel=1e-13, abs=1e-13)
    assert p1[1] / INV_16PI2 == pytest.approx(ref.b2_1, rel=1e-13, abs=1e-13)
    assert p1[2] / INV_16PI2 == pytest.approx(ref.b3_1, rel=1e-13, abs=1e-13)
    assert p1[3] / INV_16PI2 == pytest.approx(ref.blam_1, rel=1e-13, abs=1e-13)
    np.testing.assert_allclose(p1[4] / INV_16PI2, ref.bYu_1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p1[5] / INV_16PI2, ref.bYd_1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p1[6] / INV_16PI2, ref.bYe_1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p1[7] / INV_16PI2, ref.bYnu_1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p1[8] / INV_16PI2, ref.bMR_1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p1[9] / INV_16PI2, ref.bWnu_1, rtol=1e-13, atol=1e-13)

    # 2-loop exact checks (gauge, Higgs quartic, and all 4 non-commuting 3x3 Yukawa matrices)
    assert (p2[0] - p1[0]) / INV_16PI2_SQ == pytest.approx(ref.b1_2, rel=1e-12, abs=1e-12)
    assert (p2[1] - p1[1]) / INV_16PI2_SQ == pytest.approx(ref.b2_2, rel=1e-12, abs=1e-12)
    assert (p2[2] - p1[2]) / INV_16PI2_SQ == pytest.approx(ref.b3_2, rel=1e-12, abs=1e-12)
    assert (p2[3] - p1[3]) / INV_16PI2_SQ == pytest.approx(ref.blam_2, rel=1e-11, abs=1e-11)
    np.testing.assert_allclose((p2[4] - p1[4]) / INV_16PI2_SQ, ref.bYu_2, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose((p2[5] - p1[5]) / INV_16PI2_SQ, ref.bYd_2, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose((p2[6] - p1[6]) / INV_16PI2_SQ, ref.bYe_2, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose((p2[7] - p1[7]) / INV_16PI2_SQ, ref.bYnu_2, rtol=1e-10, atol=1e-10)


def test_sympy_buttazzo_quartic_exact_rationals() -> None:
    """Verify exact rational Buttazzo (2013) -> SU(5) GUT g1 conversion in rge.py:204-211."""
    coeffs = sympy_buttazzo_quartic_coefficients()
    assert coeffs == {
        "lam3": sp.Rational(-312),
        "lam2_g1_2": sp.Rational(108, 5),
        "lam2_g2_2": sp.Rational(108),
        "lam_g1_4": sp.Rational(1887, 200),
        "lam_g1_2_g2_2": sp.Rational(117, 20),
        "lam_g2_4": sp.Rational(-73, 8),
        "g1_6": sp.Rational(-3411, 2000),
        "g1_4_g2_2": sp.Rational(-1677, 400),
        "g1_2_g2_4": sp.Rational(-289, 80),
        "g2_6": sp.Rational(305, 16),
    }


def test_sm_nusm_2loop_majorana_mass_pure_yukawa_and_isolated_gauge_discrepancy() -> None:
    """Verify pure-Yukawa bMR_2 is exact and isolate the exact rge.py:235 gauge-Yukawa discrepancy."""
    rng = np.random.default_rng(314)
    yu, yd, ye, ynu = (_rand_cmat(rng) for _ in range(4))
    mr, wnu = _rand_csym(rng), _rand_csym(rng)

    # 1. Pure-Yukawa (g=0) sector of bMR_2 matches exact MV II to 1e-12
    st0 = CoupledRGState(
        scale_log_mu=0.0, g1=0.0, g2=0.0, g3=0.0, lam=0.13,
        Y_u=yu, Y_d=yd, Y_e=ye, Y_nu=ynu, M_R=mr, W_nu=wnu,
    )
    p1_0 = compute_coupled_betas(st0, loop_order=1)
    p2_0 = compute_coupled_betas(st0, loop_order=2)
    ref0 = derive_sm_nusm_betas(yu, yd, ye, ynu, mr, wnu, 0.13, 0.0, 0.0, 0.0)
    np.testing.assert_allclose((p2_0[8] - p1_0[8]) / INV_16PI2_SQ, ref0.bMR_2, rtol=1e-12, atol=1e-12)

    # 2. With nonzero gauge couplings, the ENTIRE residual between exact MSbar and rge.py:235
    #    is isolated to ((51/40 - 3/4) g1^2 + (51/8 - 15/4) g2^2) R_nu = ((21/40) g1^2 + (21/8) g2^2) R_nu.
    g1, g2, g3, lam = 0.461, 0.652, 1.184, 0.129
    st = CoupledRGState(
        scale_log_mu=0.0, g1=g1, g2=g2, g3=g3, lam=lam,
        Y_u=yu, Y_d=yd, Y_e=ye, Y_nu=ynu, M_R=mr, W_nu=wnu,
    )
    p1 = compute_coupled_betas(st, loop_order=1)
    p2 = compute_coupled_betas(st, loop_order=2)
    ref = derive_sm_nusm_betas(yu, yd, ye, ynu, mr, wnu, lam, g1, g2, g3)
    bmr2_prod = (p2[8] - p1[8]) / INV_16PI2_SQ

    rnu = ynu.conj().T @ ynu
    d_gam = ((21.0 / 40.0) * g1 * g1 + (21.0 / 8.0) * g2 * g2) * rnu
    expected_discrepancy = d_gam.T @ mr + mr @ d_gam
    np.testing.assert_allclose(ref.bMR_2 - bmr2_prod, expected_discrepancy, rtol=1e-12, atol=1e-12)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "CP-9 fail-safe finding awaiting user approval: rge.py:235 uses (3/4 g1^2 + 15/4 g2^2) R_nu "
        "instead of exact MSbar (51/40 g1^2 + 51/8 g2^2) R_nu (see docs/rge-symbolic-audit.md)."
    ),
)
def test_sm_nusm_2loop_majorana_mass_exact_msbar() -> None:
    """Strict xfail until rge.py:235 is approved and patched to (51/40 g1^2 + 51/8 g2^2)."""
    rng = np.random.default_rng(314)
    yu, yd, ye, ynu = (_rand_cmat(rng) for _ in range(4))
    mr, wnu = _rand_csym(rng), _rand_csym(rng)
    g1, g2, g3, lam = 0.461, 0.652, 1.184, 0.129
    st = CoupledRGState(
        scale_log_mu=0.0, g1=g1, g2=g2, g3=g3, lam=lam,
        Y_u=yu, Y_d=yd, Y_e=ye, Y_nu=ynu, M_R=mr, W_nu=wnu,
    )
    p1 = compute_coupled_betas(st, loop_order=1)
    p2 = compute_coupled_betas(st, loop_order=2)
    ref = derive_sm_nusm_betas(yu, yd, ye, ynu, mr, wnu, lam, g1, g2, g3)
    np.testing.assert_allclose((p2[8] - p1[8]) / INV_16PI2_SQ, ref.bMR_2, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("has_delta_l", [False, True])
def test_stage1_lr_rge_exact_match(has_delta_l: bool) -> None:
    """Audit Stage-1 LR_3221 / LR_3221D 1-loop Yukawa/fR/fL betas and 2-loop gauge Y4."""
    rng = np.random.default_rng(42 + int(has_delta_l))
    yq1, yq2, yl1, yl2 = (_rand_cmat(rng) for _ in range(4))
    fr = _rand_csym(rng)
    fl = _rand_csym(rng) if has_delta_l else np.zeros((3, 3), dtype=np.complex128)
    wnu = _rand_csym(rng)
    g_sq = np.array([0.71, 0.43, 0.37, 0.29], dtype=np.float64)

    ref = derive_lr_stage1_betas(g_sq, yq1, yq2, yl1, yl2, fr, fl, has_delta_l=has_delta_l)
    dyq1, dyq2, dyl1, dyl2, dfr, dfl, _dwnu, y4_prod = compute_lr_stage1_betas(
        g_sq, yq1, yq2, yl1, yl2, fr, fl, wnu, has_delta_l=has_delta_l
    )
    np.testing.assert_allclose(dyq1 / INV_16PI2, ref.bYq1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dyq2 / INV_16PI2, ref.bYq2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dyl1 / INV_16PI2, ref.bYl1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dyl2 / INV_16PI2, ref.bYl2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dfr / INV_16PI2, ref.bfR, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dfl / INV_16PI2, ref.bfL, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(y4_prod, ref.y4_gauge, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("has_sigma_15", [False, True])
@pytest.mark.parametrize("has_delta_l", [False, True])
def test_stage1_ps_rge_exact_match(has_sigma_15: bool, has_delta_l: bool) -> None:
    """Audit Stage-1 PS_422 / PS_422D (all 4 Sigma_15 x Delta_L configurations) Yukawa & Y4."""
    rng = np.random.default_rng(123 + 2 * int(has_sigma_15) + int(has_delta_l))
    y1, y2 = _rand_cmat(rng), _rand_cmat(rng)
    z1 = _rand_cmat(rng) if has_sigma_15 else np.zeros((3, 3), dtype=np.complex128)
    z2 = _rand_cmat(rng) if has_sigma_15 else np.zeros((3, 3), dtype=np.complex128)
    fr = _rand_csym(rng)
    fl = _rand_csym(rng) if has_delta_l else np.zeros((3, 3), dtype=np.complex128)
    wnu = _rand_csym(rng)
    g_sq = np.array([0.61, 0.43, 0.37], dtype=np.float64)

    ref = derive_ps_stage1_betas(
        g_sq, y1, y2, z1, z2, fr, fl, has_sigma_15=has_sigma_15, has_delta_l=has_delta_l
    )
    dy1, dy2, dz1, dz2, dfr, dfl, _dwnu, y4_prod = compute_ps_stage1_betas(
        g_sq, y1, y2, z1, z2, fr, fl, wnu, has_sigma_15=has_sigma_15, has_delta_l=has_delta_l
    )
    np.testing.assert_allclose(dy1 / INV_16PI2, ref.bY1, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(dy2 / INV_16PI2, ref.bY2, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(dz1 / INV_16PI2, ref.bZ1, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(dz2 / INV_16PI2, ref.bZ2, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(dfr / INV_16PI2, ref.bfR, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(dfl / INV_16PI2, ref.bfL, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(y4_prod, ref.y4_gauge, rtol=1e-11, atol=1e-11)
