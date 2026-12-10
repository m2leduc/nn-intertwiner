from __future__ import annotations

import json
import math
from fractions import Fraction
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from intertwiner.blackboard_ast import ExactRational
from intertwiner.gap_sla_branching import BranchingTerm, ChiralMultiplet
from intertwiner.gap_sla_chain import ChainStageReport
from intertwiner.rg_beta_generator import (
    FixedPointCandidate,
    MatterMultiplet,
    build_rg_system_from_stage,
    find_exact_2loop_fixed_points,
)
from intertwiner.rg_beta_generator.solver import _classify_fixed_point_stability
from intertwiner.rg_gauge_yukawa import (
    INV_16PI2_SQ,
    CoupledRGState,
    _decouple_heaviest_rhn,
    compute_coupled_betas,
    run_coupled_gut_to_ir_rg,
)
from intertwiner.rg_gauge_yukawa_blackboard import refine_gut_targets_from_ir, verify_gut_boundary_at_mz
from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport
from intertwiner.spin10_yukawa_observables import GUTTargetBenchmarks


@pytest.mark.parametrize(
    ("names", "a_star", "jac", "is_phys", "inactive_b", "expected"),
    [
        (["g1"], [Fraction(-1, 2)], [[Fraction(1)]], False, (), "UNPHYSICAL"),
        (["g1"], [Fraction(1, 2)], [[Fraction(2)]], True, (), "IR_ATTRACTIVE"),
        (["g1"], [Fraction(1, 2)], [[Fraction(-2)]], True, (), "UV_ATTRACTIVE"),
        (["g1"], [Fraction(1, 2)], [[Fraction(0)]], True, (), "MARGINAL"),
        (["g1"], [Fraction(1, 2)], [[Fraction(2)]], True, [Fraction(-1)], "SADDLE"),
        (["g1"], [Fraction(1, 2)], [[Fraction(2)]], True, [Fraction(0)], "MARGINAL"),
        (
            ["g1", "g2"],
            [Fraction(1, 2), Fraction(1, 2)],
            [[Fraction(2), Fraction(0)], [Fraction(0), Fraction(-2)]],
            True,
            (),
            "SADDLE",
        ),
        (
            ["g1", "g2"],
            [Fraction(-1, 2), Fraction(1, 2)],
            [[Fraction(2), Fraction(0)], [Fraction(0), Fraction(2)]],
            False,
            (),
            "UNPHYSICAL",
        ),
        (["a"], [Fraction(1, 10**7)], [[Fraction(1, 1)]], True, (), "IR_ATTRACTIVE"),
    ],
)
def test_classify_fixed_point_stability(
    names: list[str],
    a_star: list[Fraction],
    jac: list[list[Fraction]],
    is_phys: bool,
    inactive_b: tuple[Fraction, ...] | list[Fraction],
    expected: str,
) -> None:
    _, stab = _classify_fixed_point_stability(names, a_star, jac, is_phys, inactive_b_eff=inactive_b)
    assert stab == expected


def test_fixed_point_candidate_json_and_validation_guards() -> None:
    fp = FixedPointCandidate(
        active_couplings=["a"],
        a_star={"a": ExactRational(p=-1, q=1)},
        g_star_approx={"a": None},
        is_physical_positive=False,
        jacobian_eigenvalues_real=[-1.0],
        stability="UNPHYSICAL",
    )
    assert json.dumps(fp.model_dump(mode="json"), allow_nan=False)
    with pytest.raises(ValidationError, match="factor_weights"):
        MatterMultiplet(field_kind="weyl_fermion", factor_weights=((-1, 0),), factor_dims=(3,))

    fake_rg_km: Any = SimpleNamespace(
        stage_name="km_stage",
        has_kinetic_mixing=True,
        kinetic_mixing_1loop={"u1a,u1b": Fraction(1, 5)},
        coupling_names=["u1a", "u1b"],
    )
    with pytest.raises(NotImplementedError, match="kinetic mixing"):
        find_exact_2loop_fixed_points(fake_rg_km)

    fake_rg_13: Any = SimpleNamespace(
        stage_name="too_many",
        has_kinetic_mixing=False,
        coupling_names=[f"g{i}" for i in range(13)],
    )
    with pytest.raises(ValueError, match="max 12 couplings"):
        find_exact_2loop_fixed_points(fake_rg_13)


def test_rg_beta_generator_dynkin_index_and_saddle_stability() -> None:
    st_j = ChainStageReport(
        step_index=1,
        step_name="j_saddle",
        active_simple_factors=(("A", 2), ("A", 1)),
        u1_labels=(),
        step_lifted_matrix=[],
        composed_projection_matrix=[],
        u1_killing_gram=[],
        u1_gut_normalizations={},
        u1_semisimple_cross_gram=[],
        is_u1_orthogonal=True,
        is_u1_centralizing=True,
        branching_by_uv_hw={
            (1, 0): [
                BranchingTerm(((1, 0), (0,)), (3, 1), (), 1),
                BranchingTerm(((0, 1), (0,)), (3, 1), (), 1),
            ]
        },
        anomaly_report=None,
        active_dynkin_embedding_indices=(Fraction(1), Fraction(3)),
    )
    rg_j = build_rg_system_from_stage(st_j, uv_fermion_spectrum=[ChiralMultiplet(parent_irrep=[1, 0], multiplicity=16)])
    a0 = rg_j.gut_boundary_a(1.0 / 25.0)
    assert (a0["a_A2_0"] / a0["a_A1_1"]) == pytest.approx(3.0, rel=0.0, abs=1e-12)
    bz_sub = next(fp for fp in find_exact_2loop_fixed_points(rg_j) if fp.active_couplings == ["a_A2_0"])
    assert bz_sub.stability == "SADDLE"


def _rand_cmat(rng: np.random.Generator, scale: float = 0.25) -> np.ndarray:
    return scale * (rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))


def _rand_unitary(rng: np.random.Generator) -> np.ndarray:
    Q, R = np.linalg.qr(_rand_cmat(rng, 1.0))
    d = np.diag(R)
    return Q * (d / np.abs(d))


def test_coupled_betas_flavor_covariance_and_noncommuting_2loop() -> None:
    rng = np.random.default_rng(2026)
    Y_u, Y_d, Y_e, Y_nu = _rand_cmat(rng, 0.4), _rand_cmat(rng, 0.15), _rand_cmat(rng, 0.12), _rand_cmat(rng, 0.2)
    M_R_raw = _rand_cmat(rng, 1e12)
    M_R = 0.5 * (M_R_raw + M_R_raw.T)
    W_raw = _rand_cmat(rng, 1e-13)
    W_nu = 0.5 * (W_raw + W_raw.T)
    U_L = _rand_unitary(rng)
    U_Q = _rand_unitary(rng)

    st = CoupledRGState(
        scale_log_mu=math.log(1e10), g1=0.48, g2=0.58, g3=0.72, lam=0.13,
        Y_u=Y_u, Y_d=Y_d, Y_e=Y_e, Y_nu=Y_nu, M_R=M_R, W_nu=W_nu,
    )
    st_rot = CoupledRGState(
        scale_log_mu=st.scale_log_mu, g1=st.g1, g2=st.g2, g3=st.g3, lam=st.lam,
        Y_u=Y_u, Y_d=Y_d, Y_e=U_L @ Y_e, Y_nu=U_L @ Y_nu, M_R=M_R, W_nu=U_L @ W_nu @ U_L.T,
    )
    beta_W = compute_coupled_betas(st, loop_order=1)[9]
    beta_W_rot = compute_coupled_betas(st_rot, loop_order=1)[9]
    expected_rot = U_L @ beta_W @ U_L.T
    np.testing.assert_allclose(beta_W_rot, expected_rot, rtol=1e-13, atol=1e-14 * float(np.linalg.norm(expected_rot)))

    st_q = CoupledRGState(
        scale_log_mu=st.scale_log_mu, g1=st.g1, g2=st.g2, g3=st.g3, lam=st.lam,
        Y_u=U_Q @ Y_u, Y_d=U_Q @ Y_d, Y_e=Y_e, Y_nu=Y_nu, M_R=M_R, W_nu=W_nu,
    )
    b_yu = compute_coupled_betas(st, loop_order=2)[4]
    b_yu_q = compute_coupled_betas(st_q, loop_order=2)[4]
    np.testing.assert_allclose(b_yu_q, U_Q @ b_yu, rtol=1e-12, atol=1e-13 * float(np.linalg.norm(b_yu)))
    Hu, Hd = Y_u @ Y_u.conj().T, Y_d @ Y_d.conj().T
    assert float(np.linalg.norm(Hu @ Hd - Hd @ Hu)) > 1e-4

    st_t = CoupledRGState(
        scale_log_mu=st.scale_log_mu, g1=st.g1, g2=st.g2, g3=st.g3, lam=st.lam,
        Y_u=Y_u, Y_d=Y_d.T, Y_e=Y_e, Y_nu=Y_nu, M_R=M_R, W_nu=W_nu,
    )
    b_yu_1 = compute_coupled_betas(st, loop_order=1)[4]
    b_yu_t1 = compute_coupled_betas(st_t, loop_order=1)[4]
    b_yu_t2 = compute_coupled_betas(st_t, loop_order=2)[4]
    assert float(np.linalg.norm((b_yu - b_yu_1) - (b_yu_t2 - b_yu_t1))) > 1e-7


def test_coupled_2loop_analytic_beta_lambda_and_neutrino_sector() -> None:
    yt, ytau, ynu, g1, g2, g3, lam, m3 = 0.935, 0.015, 0.30, 0.46, 0.65, 1.16, 0.126, 1e12
    st_lam = CoupledRGState(
        scale_log_mu=0.0, g1=0.0, g2=0.0, g3=g3, lam=lam,
        Y_u=np.diag([0.0, 0.0, yt]).astype(np.complex128),
        Y_d=np.zeros((3, 3), dtype=np.complex128),
        Y_e=np.zeros((3, 3), dtype=np.complex128),
        Y_nu=np.zeros((3, 0), dtype=np.complex128),
        M_R=np.zeros((0, 0), dtype=np.complex128),
        W_nu=np.zeros((3, 3), dtype=np.complex128),
    )
    blam2_num = (compute_coupled_betas(st_lam, loop_order=2)[3] - compute_coupled_betas(st_lam, loop_order=1)[3]) / INV_16PI2_SQ
    blam2_ref = (
        -312.0 * lam**3 - 144.0 * lam**2 * yt**2 - 3.0 * lam * yt**4
        + 80.0 * lam * g3**2 * yt**2 + 30.0 * yt**6 - 32.0 * g3**2 * yt**4
    )
    assert blam2_num == pytest.approx(blam2_ref, rel=0.0, abs=1e-11)

    st_nu = CoupledRGState(
        scale_log_mu=0.0, g1=g1, g2=g2, g3=0.0, lam=lam,
        Y_u=np.zeros((3, 3), dtype=np.complex128),
        Y_d=np.zeros((3, 3), dtype=np.complex128),
        Y_e=np.diag([0.0, 0.0, ytau]).astype(np.complex128),
        Y_nu=np.diag([0.0, 0.0, ynu]).astype(np.complex128),
        M_R=np.diag([1e10, 1e11, m3]).astype(np.complex128),
        W_nu=np.zeros((3, 3), dtype=np.complex128),
    )
    b1_nu = compute_coupled_betas(st_nu, loop_order=1)
    b2_nu = compute_coupled_betas(st_nu, loop_order=2)
    bmr2_num = float(np.real((b2_nu[8][2, 2] - b1_nu[8][2, 2]) / INV_16PI2_SQ))
    bmr2_ref = (0.5 * ynu**4 - 3.5 * ytau**2 * ynu**2 + 1.5 * g1**2 * ynu**2 + 7.5 * g2**2 * ynu**2) * m3
    assert bmr2_num == pytest.approx(bmr2_ref, rel=1e-12, abs=0.0)
    bynu2_num = float(np.real((b2_nu[7][2, 2] - b1_nu[7][2, 2]) / (INV_16PI2_SQ * ynu)))
    bynu2_ref = (
        -3.0 * ynu**4 - 1.75 * ynu**2 * ytau**2 + 1.75 * ytau**4
        + 6.0 * lam**2 - 12.0 * lam * ynu**2
        + (309.0 / 80.0) * g1**2 * ynu**2 + (165.0 / 16.0) * g2**2 * ynu**2
        - (93.0 / 80.0) * g1**2 * ytau**2 + (39.0 / 16.0) * g2**2 * ytau**2
        + (21.0 / 40.0) * g1**4 - (23.0 / 4.0) * g2**4 - (27.0 / 20.0) * g1**2 * g2**2
    )
    assert bynu2_num == pytest.approx(bynu2_ref, rel=0.0, abs=1e-12)


def test_type_ii_seesaw_ml_evolution_rhn_decoupling_and_target_refinement() -> None:
    v_ew = 174.104
    M_L_gut = np.diag([1e-11, 2e-11, 5e-11]).astype(np.complex128)
    boundary = GUTYukawaBoundaryExport(
        bridge_hash="c" * 64, config_label="type2_rg_test", v_ew_gev=v_ew,
        Y_u=np.diag([1e-5, 3e-3, 0.55]).astype(np.complex128),
        Y_d=np.diag([2e-5, 5e-4, 1.5e-2]).astype(np.complex128),
        Y_e=np.diag([2e-6, 5e-4, 1.0e-2]).astype(np.complex128),
        Y_nu=np.zeros((3, 3), dtype=np.complex128),
        M_R_gev=np.diag([1e13, 2e13, 5e13]).astype(np.complex128),
        M_L_gev=M_L_gut,
        M_nu_light_ev=M_L_gut * 1e9,
    )
    rg_res = run_coupled_gut_to_ir_rg(boundary, loop_order=1, points_per_segment=20, decouple_rhns=False)
    M_nu_ir = -(v_ew**2) * rg_res.final_state.W_nu
    assert float(np.linalg.norm(M_nu_ir - M_L_gut) / np.linalg.norm(M_L_gut)) > 0.05

    st_r2 = CoupledRGState(
        scale_log_mu=math.log(1e13), g1=0.5, g2=0.5, g3=0.5, lam=0.05,
        Y_u=np.eye(3, dtype=np.complex128) * 0.1, Y_d=np.eye(3, dtype=np.complex128) * 0.01,
        Y_e=np.eye(3, dtype=np.complex128) * 0.01, Y_nu=np.eye(3, dtype=np.complex128) * 0.2,
        M_R=np.diag([0.0, 1e11, 1e13]).astype(np.complex128), W_nu=np.zeros((3, 3), dtype=np.complex128),
    )
    next_st, ev = _decouple_heaviest_rhn(st_r2)
    assert next_st.n_active_rhn == 2 and ev.matching_continuity_err < 1e-13

    tgt0 = GUTTargetBenchmarks.nufit60("NO")
    b_bad = GUTYukawaBoundaryExport(
        bridge_hash="x", config_label="M1|NO|TypeI", v_ew_gev=174.104,
        Y_u=np.diag([1e-6, 1e-4, 0.05]).astype(np.complex128),
        Y_d=np.diag([1e-6, 1e-5, 1e-3]).astype(np.complex128),
        Y_e=np.diag([1e-6, 1e-4, 2e-3]).astype(np.complex128),
        Y_nu=np.diag([1e-3, 1e-2, 0.05]).astype(np.complex128),
        M_R_gev=np.diag([1e10, 1e11, 1e12]).astype(np.complex128),
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.diag([0.005, 0.010, 0.020]).astype(np.complex128),
    )
    rt = verify_gut_boundary_at_mz(b_bad, ordering="NO", loop_order=1, points_per_segment=10, max_mz_chi2_accept=1e9)
    assert refine_gut_targets_from_ir(tgt0, b_bad, rt, damping=0.6).y_u[2] > 0.35


def test_rg_blowup_initial_guard_scale_validation_and_fixed_point_perturbativity() -> None:
    from intertwiner.rg_gauge_yukawa import _integrate_segment_fp64

    # 1. Already-blown-up and non-finite initial states immediately report hit_landau=True
    blown_state = CoupledRGState(
        scale_log_mu=math.log(1e10),
        g1=0.5,
        g2=0.5,
        g3=15.0,
        lam=0.1,
        Y_u=np.eye(3, dtype=np.complex128) * 0.1,
        Y_d=np.zeros((3, 3), dtype=np.complex128),
        Y_e=np.zeros((3, 3), dtype=np.complex128),
        Y_nu=np.zeros((3, 0), dtype=np.complex128),
        M_R=np.zeros((0, 0), dtype=np.complex128),
        W_nu=np.zeros((3, 3), dtype=np.complex128),
    )
    states_b, hit_rhn_b, hit_landau_b = _integrate_segment_fp64(
        blown_state, math.log(91.1876), n_points=10, loop_order=2, blowup_cap=12.0
    )
    assert hit_landau_b is True and hit_rhn_b is False and len(states_b) == 1

    nan_state = CoupledRGState(
        scale_log_mu=math.log(1e10),
        g1=float("nan"),
        g2=0.5,
        g3=0.5,
        lam=0.1,
        Y_u=np.zeros((3, 3), dtype=np.complex128),
        Y_d=np.zeros((3, 3), dtype=np.complex128),
        Y_e=np.zeros((3, 3), dtype=np.complex128),
        Y_nu=np.zeros((3, 0), dtype=np.complex128),
        M_R=np.zeros((0, 0), dtype=np.complex128),
        W_nu=np.zeros((3, 3), dtype=np.complex128),
    )
    _, _, hit_landau_nan = _integrate_segment_fp64(
        nan_state, math.log(91.1876), n_points=10, loop_order=2
    )
    assert hit_landau_nan is True

    # 2. run_coupled_gut_to_ir_rg validates 0 < mu_ir_gev < mu_gut_gev
    boundary = GUTYukawaBoundaryExport(
        bridge_hash="s" * 64,
        config_label="scale_guard",
        v_ew_gev=174.104,
        Y_u=np.diag([1e-5, 1e-3, 0.5]).astype(np.complex128),
        Y_d=np.diag([1e-5, 1e-4, 1e-2]).astype(np.complex128),
        Y_e=np.diag([1e-6, 1e-4, 1e-2]).astype(np.complex128),
        Y_nu=np.zeros((3, 3), dtype=np.complex128),
        M_R_gev=np.diag([1e10, 1e11, 1e12]).astype(np.complex128),
        M_L_gev=np.zeros((3, 3), dtype=np.complex128),
        M_nu_light_ev=np.zeros((3, 3), dtype=np.complex128),
    )
    with pytest.raises(ValueError, match="mu_ir_gev must be finite and positive"):
        run_coupled_gut_to_ir_rg(boundary, mu_ir_gev=0.0, mu_gut_gev=1e16)
    with pytest.raises(ValueError, match="mu_gut_gev must be finite and positive"):
        run_coupled_gut_to_ir_rg(boundary, mu_ir_gev=91.1876, mu_gut_gev=-10.0)
    with pytest.raises(ValueError, match="Expected 0 < mu_ir_gev < mu_gut_gev"):
        run_coupled_gut_to_ir_rg(boundary, mu_ir_gev=1e16, mu_gut_gev=1e16)

    # 3. FixedPointCandidate.is_perturbative & RGSystemSpec.kinetic_mixing_1loop_normalized
    st_su3 = ChainStageReport(
        step_index=1,
        step_name="su3_bz",
        active_simple_factors=(("A", 2),),
        u1_labels=(),
        step_lifted_matrix=[],
        composed_projection_matrix=[],
        u1_killing_gram=[],
        u1_gut_normalizations={},
        u1_semisimple_cross_gram=[],
        is_u1_orthogonal=True,
        is_u1_centralizing=True,
        branching_by_uv_hw={
            (1, 0): [
                BranchingTerm(((1, 0),), (3,), (), 1),
                BranchingTerm(((0, 1),), (3,), (), 1),
            ]
        },
        anomaly_report=None,
        active_dynkin_embedding_indices=(Fraction(1),),
    )
    # N_f = 16 Dirac flavors of SU(3): perturbative Banks-Zaks fixed point (a* = 1/385, alpha* ~ 0.0326 < 1)
    rg_pert = build_rg_system_from_stage(
        st_su3, uv_fermion_spectrum=[ChiralMultiplet(parent_irrep=[1, 0], multiplicity=16)]
    )
    fp_pert = find_exact_2loop_fixed_points(rg_pert)[0]
    assert fp_pert.is_physical_positive is True and fp_pert.is_perturbative is True

    # N_f = 9 Dirac flavors of SU(3): positive 2-loop root a* = 5 / 32 ~ 0.156 (alpha* ~ 1.96 > 1, non-perturbative)
    rg_nonpert = build_rg_system_from_stage(
        st_su3, uv_fermion_spectrum=[ChiralMultiplet(parent_irrep=[1, 0], multiplicity=9)]
    )
    fp_nonpert = find_exact_2loop_fixed_points(rg_nonpert)[0]
    assert fp_nonpert.is_physical_positive is True and fp_nonpert.is_perturbative is False

    # Kinetic mixing normalization divides raw trace by sqrt(k_a * k_b)
    st_km = ChainStageReport(
        step_index=1,
        step_name="u1_km",
        active_simple_factors=(),
        u1_labels=("U1_a", "U1_b"),
        step_lifted_matrix=[],
        composed_projection_matrix=[],
        u1_killing_gram=[[Fraction(2), Fraction(0)], [Fraction(0), Fraction(8)]],
        u1_gut_normalizations={"U1_a": Fraction(4), "U1_b": Fraction(16)},
        u1_semisimple_cross_gram=[],
        is_u1_orthogonal=True,
        is_u1_centralizing=True,
        branching_by_uv_hw={},
        anomaly_report=None,
    )
    rg_km = build_rg_system_from_stage(
        st_km,
        extra_ir_matter=[
            MatterMultiplet(
                field_kind="weyl_fermion",
                factor_weights=(),
                factor_dims=(),
                u1_charges=(ExactRational(p=3, q=1), ExactRational(p=2, q=1)),
                multiplicity=1,
            )
        ],
    )
    assert rg_km.kinetic_mixing_1loop[("a_U1_a", "a_U1_b")] == Fraction(4, 1)
    assert rg_km.kinetic_mixing_1loop_normalized[("a_U1_a", "a_U1_b")] == pytest.approx(
        4.0 / math.sqrt(4.0 * 16.0), rel=1e-12, abs=0.0
    )
