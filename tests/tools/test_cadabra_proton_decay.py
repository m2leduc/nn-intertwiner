"""Compare Cadabra's signed operator matching with the production p → lepton + pion widths."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner._shared import run_sandboxed_subprocess, sanitize_subprocess_env
from intertwiner.spin10_unification_proton import compute_proton_decay_e_pi0, solve_two_stage_unification
from intertwiner.spin10_unification_proton.models import M_PI0_GEV, M_PIPLUS_GEV, M_PROTON_GEV


@pytest.fixture(scope="module")
def coefficients() -> dict[str, int]:
    root = Path(__file__).resolve().parents[2]
    target = root / "build" / "cadabra-audit"
    if not target.is_dir():
        if os.environ.get("CADABRA_AUDIT_REQUIRED") == "1":
            pytest.fail("Cadabra audit wheel missing. See docs/cadabra-proton-audit.md")
        pytest.skip("Install the isolated wheel as described in docs/cadabra-proton-audit.md")
    env = sanitize_subprocess_env()
    env["PYTHONPATH"] = str(target)
    result = run_sandboxed_subprocess(
        [sys.executable, "-m", "tools.cadabra_audit"], cwd=root, env=env, timeout_sec=15
    )
    assert not result.timed_out, "Cadabra matching timed out"
    assert result.returncode == 0, result.stderr[-2000:]
    report = json.loads(result.stdout)
    assert report["cadabra2"] == "2.6.1"
    return report["coefficients"]


def test_matching_signs_and_chiralities(coefficients: dict[str, int]) -> None:
    assert coefficients == {
        "I_up": 1, "I_down": 1,
        "II_charged": 1, "III_charged": 1,
        "II_neutral": -1, "III_neutral": -1,
    }


def _boundary(
    u: np.ndarray, d: np.ndarray, e: np.ndarray, uc: np.ndarray, dc: np.ndarray, ec: np.ndarray
) -> GUTYukawaBoundaryExport:
    # Construct Yukawas from known mass eigenstates. No SVD in the reference calculation.
    spectrum = np.diag([0.001, 0.02, 0.4])
    return GUTYukawaBoundaryExport(
        bridge_hash="a" * 64, config_label="cadabra-audit", v_ew_gev=174.104,
        Y_u=u.conj() @ spectrum @ uc.conj().T,
        Y_d=d.conj() @ spectrum @ dc.conj().T,
        Y_e=e.conj() @ spectrum @ ec.conj().T,
        Y_nu=spectrum, M_R_gev=1e12 * np.eye(3), M_L_gev=np.zeros((3, 3)), M_nu_light_ev=np.eye(3),
    )


def _phase_space(meson: float) -> float:
    momentum = (M_PROTON_GEV**2 - meson**2) / (2 * M_PROTON_GEV)
    return momentum**2 / (8 * math.pi * M_PROTON_GEV)


@pytest.mark.parametrize(("seed", "x", "xp"), [(657, 1.25, 1.75), (658, 1.75, 0.8)])
def test_all_pion_channels_with_complex_flavor(
    coefficients: dict[str, int], seed: int, x: float, xp: float
) -> None:
    rng = np.random.default_rng(seed)

    def rotation() -> np.ndarray:
        raw = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        return np.linalg.qr(raw)[0]

    u, d, e, uc, dc, ec, nu = (rotation() for _ in range(7))
    unif = solve_two_stage_unification("PS_422")
    report = compute_proton_decay_e_pi0(
        unif, boundary=_boundary(u, d, e, uc, dc, ec), m_x_ratio=x, m_xprime_ratio=xp
    )
    # Rotate each current separately, retaining phases until both exchanges have been added.
    g2 = 4 * math.pi * unif.alpha_gut
    gx, gxp = g2 / (x * unif.m_gut_gev)**2, g2 / (xp * unif.m_gut_gev)**2
    vu, vd = uc[:, 0].conj(), dc[:, 0].conj()
    up, down = u[:, 0], d[:, 0]
    c = coefficients
    hadron = report.A_L * report.w0_lattice_gev2
    for lepton, width in enumerate((report.gamma_e_pi0_gev, report.gamma_mu_pi0_gev)):
        ve = ec[:, lepton].conj()
        right = gx * (
            c["I_up"] * (vu @ up) * (ve @ down) + c["I_down"] * (vu @ down) * (ve @ up)
        )
        left = (
            gx * c["II_charged"] * (vu @ up) * (vd @ e[:, lepton])
            + gxp * c["III_charged"] * (vd @ up) * (vu @ e[:, lepton])
        )
        expected = _phase_space(M_PI0_GEV) * hadron**2 * (
            abs(report.A_SR * right)**2 + abs(report.A_SL * left)**2
        )
        assert width == pytest.approx(expected, rel=2e-12, abs=0.0)

    # Sum the three final-state probabilities explicitly. Production uses unitarity instead.
    neutral = (
        gx * c["II_neutral"] * (vu @ down) * (vd @ nu)
        + gxp * c["III_neutral"] * (vd @ down) * (vu @ nu)
    )
    expected = _phase_space(M_PIPLUS_GEV) * 2 * (hadron * report.A_SL)**2 * np.vdot(neutral, neutral).real
    assert report.gamma_nu_piplus_gev == pytest.approx(expected, rel=2e-12, abs=0.0)


def test_equal_mass_destructive_interference(coefficients: dict[str, int]) -> None:
    # Real rotations give nonzero projections of opposite signs, each of magnitude 1/sqrt(10).
    identity = np.eye(3)
    dc = np.array([[1, -1, 0], [1, 1, 0], [0, 0, math.sqrt(2)]]) / math.sqrt(2)
    e = np.array([[1, 2, 0], [-2, 1, 0], [0, 0, math.sqrt(5)]]) / math.sqrt(5)
    boundary = _boundary(identity, identity, e, identity, dc, identity)
    unif = solve_two_stage_unification("PS_422")
    equal = compute_proton_decay_e_pi0(unif, boundary=boundary)
    split = compute_proton_decay_e_pi0(unif, boundary=boundary, m_xprime_ratio=2.0)
    first = -coefficients["II_charged"] / math.sqrt(10)
    second = coefficients["III_charged"] / math.sqrt(10)
    assert equal.c_LR_factor == pytest.approx(0.0, abs=1e-13)
    assert split.c_LR_factor == pytest.approx(abs(first + second / 4), rel=2e-12, abs=0.0)
    assert abs(first - second) == pytest.approx(2 / math.sqrt(10), rel=1e-14)
