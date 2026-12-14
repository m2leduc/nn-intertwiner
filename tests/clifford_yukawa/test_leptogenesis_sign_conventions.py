"""Analytical sign-convention lock tests for Spin(10) flavored leptogenesis & CP conjugation."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner.spin10_leptogenesis_cosmo import (
    compute_flavored_cp_asymmetries,
    evaluate_flavored_leptogenesis,
)
from intertwiner.spin10_leptogenesis_cosmo.constants import FlavorRegime
from intertwiner.spin10_leptogenesis_cosmo.cp_asymmetry import _loop_g_and_r_regulated
from intertwiner.spin10_yukawa_observables import (
    ExtractedMassMatrices,
    compute_flavor_observables,
)


def _random_unitary(rng: np.random.Generator, n: int = 3) -> np.ndarray:
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(z)
    diag_r = np.diag(r)
    phases = np.where(np.abs(diag_r) > 0.0, diag_r / np.abs(diag_r), 1.0)
    return (q * phases[np.newaxis, :]).astype(np.complex128)


def _make_cp_test_boundary(
    rng: np.random.Generator,
    *,
    include_type_ii: bool,
    m_r_scale: tuple[float, float, float] = (5.0e10, 8.0e11, 2.0e13),
) -> GUTYukawaBoundaryExport:
    v_ew = 174.104
    U_u = _random_unitary(rng)
    U_d = _random_unitary(rng)
    U_e = _random_unitary(rng)
    V_u = _random_unitary(rng)
    V_d = _random_unitary(rng)
    V_e = _random_unitary(rng)
    U_r = _random_unitary(rng)

    Y_u = U_u @ np.diag([2.0e-5, 3.0e-3, 0.55]) @ V_u.conj().T
    Y_d = U_d @ np.diag([4.0e-5, 8.0e-4, 1.5e-2]) @ V_d.conj().T
    Y_e = U_e @ np.diag([3.0e-6, 6.0e-4, 1.0e-2]) @ V_e.conj().T
    Y_nu = (
        rng.normal(scale=0.05, size=(3, 3)) + 1j * rng.normal(scale=0.05, size=(3, 3))
    ).astype(np.complex128)
    M_R = (U_r @ np.diag(m_r_scale) @ U_r.T).astype(np.complex128)
    M_R = 0.5 * (M_R + M_R.T)

    if include_type_ii:
        ml_raw = (
            rng.normal(scale=1.5e-11, size=(3, 3)) + 1j * rng.normal(scale=1.5e-11, size=(3, 3))
        ).astype(np.complex128)
        M_L = 0.5 * (ml_raw + ml_raw.T)
    else:
        M_L = np.zeros((3, 3), dtype=np.complex128)

    M_nu_gev = M_L - (v_ew ** 2) * (Y_nu @ np.linalg.inv(M_R) @ Y_nu.T)
    M_nu_gev = 0.5 * (M_nu_gev + M_nu_gev.T)
    return GUTYukawaBoundaryExport(
        bridge_hash="cp_sign_lock",
        config_label="cp_sign_lock",
        v_ew_gev=v_ew,
        Y_u=Y_u,
        Y_d=Y_d,
        Y_e=Y_e,
        Y_nu=Y_nu,
        M_R_gev=M_R,
        M_L_gev=M_L,
        M_nu_light_ev=M_nu_gev * 1e9,
    )


def _cp_conjugate_boundary(b: GUTYukawaBoundaryExport) -> GUTYukawaBoundaryExport:
    return GUTYukawaBoundaryExport(
        bridge_hash=f"{b.bridge_hash}_conj",
        config_label=f"{b.config_label}_conj",
        v_ew_gev=b.v_ew_gev,
        Y_u=b.Y_u.conj().copy(),
        Y_d=b.Y_d.conj().copy(),
        Y_e=b.Y_e.conj().copy(),
        Y_nu=b.Y_nu.conj().copy(),
        M_R_gev=b.M_R_gev.conj().copy(),
        M_L_gev=b.M_L_gev.conj().copy(),
        M_nu_light_ev=b.M_nu_light_ev.conj().copy(),
    )


@pytest.mark.parametrize("include_type_ii", [False, True])
def test_cp_conjugation_flips_jarlskog_eps_and_eta_b_exactly(include_type_ii: bool) -> None:
    """Under Y -> Y^*, M_R -> M_R^*, M_L -> M_L^*: J_CKM, J_PMNS, eps_{i,a}, eta_B all flip sign."""
    rng = np.random.default_rng(101 if not include_type_ii else 202)
    b = _make_cp_test_boundary(rng, include_type_ii=include_type_ii)
    b_cp = _cp_conjugate_boundary(b)

    # 1. CKM and PMNS Jarlskog invariants flip sign while masses & mixing magnitudes stay invariant
    def _to_obs(exp: GUTYukawaBoundaryExport) -> tuple[float, float, np.ndarray, np.ndarray]:
        v = exp.v_ew_gev
        mm = ExtractedMassMatrices(
            M_u=torch.tensor(exp.Y_u * v, dtype=torch.complex128).unsqueeze(0),
            M_d=torch.tensor(exp.Y_d * v, dtype=torch.complex128).unsqueeze(0),
            M_e=torch.tensor(exp.Y_e * v, dtype=torch.complex128).unsqueeze(0),
            M_nu_D=torch.tensor(exp.Y_nu * v, dtype=torch.complex128).unsqueeze(0),
            M_R=torch.tensor(exp.M_R_gev, dtype=torch.complex128).unsqueeze(0),
            M_L=torch.tensor(exp.M_L_gev, dtype=torch.complex128).unsqueeze(0),
            M_nu_light_ev=torch.tensor(exp.M_nu_light_ev, dtype=torch.complex128).unsqueeze(0),
            color_universality_err=torch.zeros((1,), dtype=torch.float64),
        )
        with torch.no_grad():
            obs = compute_flavor_observables(mm, ordering="NO")
        return (
            float(obs.ckm_J[0].item()),
            float(obs.pmns_J[0].item()),
            obs.ckm_abs[0].numpy(),
            obs.pmns_abs[0].numpy(),
        )

    j_ckm, j_pmns, ckm_abs, pmns_abs = _to_obs(b)
    j_ckm_c, j_pmns_c, ckm_abs_c, pmns_abs_c = _to_obs(b_cp)
    assert abs(j_ckm) > 1e-6 and abs(j_pmns) > 1e-6
    assert j_ckm_c == pytest.approx(-j_ckm, rel=1e-12, abs=1e-15)
    assert j_pmns_c == pytest.approx(-j_pmns, rel=1e-12, abs=1e-15)
    np.testing.assert_allclose(ckm_abs_c, ckm_abs, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pmns_abs_c, pmns_abs, rtol=1e-12, atol=1e-12)

    # 2. Flavored CP asymmetries flip sign identically across all (i, alpha); K and M_R invariant
    cp_orig = compute_flavored_cp_asymmetries(
        b.Y_e, b.Y_nu, b.M_R_gev, v_ew_gev=b.v_ew_gev, M_L_gev=b.M_L_gev
    )
    cp_conj = compute_flavored_cp_asymmetries(
        b_cp.Y_e, b_cp.Y_nu, b_cp.M_R_gev, v_ew_gev=b_cp.v_ew_gev, M_L_gev=b_cp.M_L_gev
    )
    assert np.max(np.abs(cp_orig.eps_matrix)) > 1e-10
    np.testing.assert_allclose(cp_conj.eps_matrix, -cp_orig.eps_matrix, rtol=1e-12, atol=1e-16)
    np.testing.assert_allclose(cp_conj.m_R_gev, cp_orig.m_R_gev, rtol=1e-12, atol=0.0)
    for fl in ("e", "mu", "tau"):
        assert cp_conj.K_1_by_flavor[fl] == pytest.approx(cp_orig.K_1_by_flavor[fl], rel=1e-12, abs=0.0)
        assert cp_conj.K_2_by_flavor[fl] == pytest.approx(cp_orig.K_2_by_flavor[fl], rel=1e-12, abs=0.0)
        assert cp_conj.eps_1_eft_by_flavor[fl] == pytest.approx(
            -cp_orig.eps_1_eft_by_flavor[fl], rel=1e-12, abs=1e-18
        )

    # 3. Signed eta_B flips cleanly across all flavor regimes, solver modes, and N_2 inclusion
    regimes: tuple[FlavorRegime, ...] = ("1_flavor", "2_flavor", "3_flavor")
    for regime in regimes:
        for solver_mode in ("boltzmann_ode", "analytic_bdp"):
            for include_n2 in (False, True):
                r_orig = evaluate_flavored_leptogenesis(
                    b,
                    regime_override=regime,
                    solver_mode=solver_mode,  # type: ignore[arg-type]
                    include_n2_contribution=include_n2,
                )
                r_conj = evaluate_flavored_leptogenesis(
                    b_cp,
                    regime_override=regime,
                    solver_mode=solver_mode,  # type: ignore[arg-type]
                    include_n2_contribution=include_n2,
                )
                assert abs(r_orig.eta_B_total) > 1e-15
                assert r_conj.eta_B_n1 == pytest.approx(-r_orig.eta_B_n1, rel=1e-11, abs=1e-22)
                assert r_conj.eta_B_n2_est == pytest.approx(-r_orig.eta_B_n2_est, rel=1e-11, abs=1e-22)
                assert r_conj.eta_B_total == pytest.approx(-r_orig.eta_B_total, rel=1e-11, abs=1e-22)


def test_type_i_full_vs_hierarchical_eft_and_basis_invariance() -> None:
    """In the M_1 << M_2 << M_3 limit, full Type-I eps_{1,a} matches EFT to <1e-4 & is basis-invariant."""
    # 1. Exact asymptotic loop signs: g(x) -> -3/(2*sqrt(x)) and r(x) -> -1/x for x >> 1
    for x in (1e6, 1e8, 1e10):
        g_val, r_val = _loop_g_and_r_regulated(x, 1e-6)
        assert g_val == pytest.approx(-1.5 / math.sqrt(x), rel=1e-5, abs=0.0)
        assert r_val == pytest.approx(-1.0 / x, rel=1e-5, abs=0.0)

    # 2. Hierarchical Type-I full vs EFT agreement (< 1e-4) in sign and magnitude per flavor.
    #    Leading-order flavor correction scales as O(M_1 / M_2), so M_2 / M_1 = 1e5 gives < 1e-4.
    rng = np.random.default_rng(303)
    b_hier = _make_cp_test_boundary(
        rng,
        include_type_ii=False,
        m_r_scale=(1.0e9, 1.0e14, 1.0e15),  # M_1/M_2 = 1e-5, x_21 = 1e10, x_31 = 1e12
    )
    cp_rep = compute_flavored_cp_asymmetries(
        b_hier.Y_e, b_hier.Y_nu, b_hier.M_R_gev, v_ew_gev=b_hier.v_ew_gev
    )
    for fl in ("e", "mu", "tau"):
        eps_full = cp_rep.eps_1_by_flavor[fl]
        eps_eft = cp_rep.eps_1_eft_by_flavor[fl]
        assert abs(eps_eft) > 1e-12
        assert eps_full * eps_eft > 0.0
        assert eps_full == pytest.approx(eps_eft, rel=1e-4, abs=0.0)
    assert cp_rep.eps_1_total == pytest.approx(sum(cp_rep.eps_1_eft_by_flavor.values()), rel=1e-4, abs=0.0)

    # 3. Exact U(3)_L x U(3)_eR x U(3)_nuR weak-basis invariance (including Type-II M_L)
    b_t2 = _make_cp_test_boundary(rng, include_type_ii=True)
    U_L = _random_unitary(rng)
    U_eR = _random_unitary(rng)
    V_R = _random_unitary(rng)
    cp_base = compute_flavored_cp_asymmetries(
        b_t2.Y_e, b_t2.Y_nu, b_t2.M_R_gev, v_ew_gev=b_t2.v_ew_gev, M_L_gev=b_t2.M_L_gev
    )
    cp_rot = compute_flavored_cp_asymmetries(
        U_L @ b_t2.Y_e @ U_eR.conj().T,
        U_L @ b_t2.Y_nu @ V_R.conj().T,
        V_R.conj() @ b_t2.M_R_gev @ V_R.conj().T,
        v_ew_gev=b_t2.v_ew_gev,
        M_L_gev=U_L @ b_t2.M_L_gev @ U_L.T,
    )
    np.testing.assert_allclose(cp_rot.eps_matrix, cp_base.eps_matrix, rtol=1e-11, atol=1e-16)
    for fl in ("e", "mu", "tau"):
        assert cp_rot.K_1_by_flavor[fl] == pytest.approx(cp_base.K_1_by_flavor[fl], rel=1e-11, abs=0.0)


def test_type_i_and_type_ii_delta_l_weinberg_sign_consistency() -> None:
    """
    Hambye-Senjanovic (2004) Weinberg-operator sign lock:
    In the hierarchical limit M_1 << M_2, M_3 with M_nu = M_L - v^2 Y_nu M_R^{-1} Y_nu^T,
    replacing heavy (N_2, N_3) by an equivalent triplet mass M_L = M_nu^{(I, heavy)}
    must produce the exact same flavored CP asymmetry eps_{1, alpha} (sign & magnitude),
    and setting M_L = -M_nu^{(I, heavy)} cancels eps_{1, alpha} to O(M_1/M_2, eps^2).
    """
    rng = np.random.default_rng(404)
    v_ew = 174.104
    U_e = _random_unitary(rng)
    V_e = _random_unitary(rng)
    Y_e = U_e @ np.diag([3.0e-6, 6.0e-4, 1.0e-2]) @ V_e.conj().T

    # Hierarchical diagonal M_R (M_1 / M_2 = 1e-5) with weak Yukawas so |eps| << 1
    m_r = np.array([1.0e9, 1.0e14, 1.0e15], dtype=np.float64)
    M_R = np.diag(m_r).astype(np.complex128)
    Y_nu = (
        rng.normal(scale=0.02, size=(3, 3)) + 1j * rng.normal(scale=0.02, size=(3, 3))
    ).astype(np.complex128)

    # Pure Type-I (N_2, N_3 active, M_L = 0)
    cp_type1 = compute_flavored_cp_asymmetries(Y_e, Y_nu, M_R, v_ew_gev=v_ew, M_L_gev=None)

    # Equivalent heavy Weinberg operator M_nu^{(I, heavy)} = -v^2 Y_nu[:, 1:] M_{R,23}^{-1} Y_nu[:, 1:]^T
    Y_heavy = Y_nu[:, 1:]
    M_nu_heavy = -(v_ew ** 2) * (Y_heavy @ np.diag(1.0 / m_r[1:]) @ Y_heavy.T)
    M_nu_heavy = 0.5 * (M_nu_heavy + M_nu_heavy.T)

    # Pure Type-II Delta_L with N_2, N_3 decoupled (zeroed columns 1, 2) and M_L = +M_nu_heavy
    Y_nu_n1_only = np.zeros_like(Y_nu)
    Y_nu_n1_only[:, 0] = Y_nu[:, 0]
    cp_type2_equiv = compute_flavored_cp_asymmetries(
        Y_e, Y_nu_n1_only, M_R, v_ew_gev=v_ew, M_L_gev=M_nu_heavy
    )
    assert np.all(np.isfinite(cp_type2_equiv.eps_matrix))
    np.testing.assert_array_equal(cp_type2_equiv.eps_matrix[1:, :], np.zeros((2, 3), dtype=np.float64))
    cp_type2_neg = compute_flavored_cp_asymmetries(
        Y_e, Y_nu_n1_only, M_R, v_ew_gev=v_ew, M_L_gev=-M_nu_heavy
    )
    # Combined Type-I + canceling M_L = -M_nu_heavy => net heavy Weinberg operator = 0 => eps_1 ~ 0
    cp_canceled = compute_flavored_cp_asymmetries(
        Y_e, Y_nu, M_R, v_ew_gev=v_ew, M_L_gev=-M_nu_heavy
    )

    for fl in ("e", "mu", "tau"):
        e1 = cp_type1.eps_1_by_flavor[fl]
        e1_eft = cp_type1.eps_1_eft_by_flavor[fl]
        e2 = cp_type2_equiv.eps_1_by_flavor[fl]
        e2_neg = cp_type2_neg.eps_1_by_flavor[fl]
        e_canc = cp_canceled.eps_1_by_flavor[fl]
        assert abs(e1) > 1e-12
        # Algebraic Hambye-Senjanovic identity: Delta_L matches Type-I EFT to O(eps^2)
        assert e2 == pytest.approx(e1_eft, rel=1e-11, abs=0.0)
        # Full Type-I vs equivalent Delta_L matches in sign and magnitude to < 1e-4
        assert e1 * e2 > 0.0
        assert e2 == pytest.approx(e1, rel=1e-4, abs=0.0)
        # Flipping M_L -> -M_L flips Delta_L CP asymmetry exactly
        assert e2_neg == pytest.approx(-e2, rel=1e-12, abs=1e-18)
        # Canceling heavy Weinberg operator cancels eps_{1, alpha} to < 1e-4
        assert abs(e_canc) <= 1e-4 * abs(e1)
