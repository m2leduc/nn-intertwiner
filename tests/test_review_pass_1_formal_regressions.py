from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
import sympy as sp

# =============================================================================


def test_gap_lie_anomalies_global_u1_and_injection_rejection() -> None:
    from intertwiner.gap_lie_verifier import canonicalize_cartan_spec, validate_and_escape_gap_path
    from intertwiner.gap_sla_branching import (
        BranchingTerm,
        ReductiveBranchingRule,
        ReductiveIrrep,
        compare_branching_rules_global,
        compute_reductive_anomalies,
        fundamental_weight_gram_matrix,
        validate_simple_cartan,
    )

    # canonicalize_cartan_spec rejects garbage and handles U(2) = A1 + U(1)
    with pytest.raises(ValueError):
        canonicalize_cartan_spec("fail")
    assert canonicalize_cartan_spec("U(2)") == (("A1",), 1)

    # Witten Z_2 anomaly on B_2 (= Sp(4) ~ SO(5)): single spinor (0, 1) has odd Witten parity
    F = Fraction
    b2_gram = fundamental_weight_gram_matrix([[F(2), F(-1)], [F(-1), F(1)]])
    b2_anom = compute_reductive_anomalies(
        simple_factors=[("B", 2)],
        factor_weight_grams=[b2_gram],
        n_u1=0,
        spectrum_terms=[BranchingTerm(((0, 1),), (4,), (), 1)],
    )
    assert not b2_anom.all_global_vanish
    assert any(parity != 0 for parity in b2_anom.witten_z2_by_factor.values())

    # Cubic non-Abelian anomaly on D_3 (= SU(4)): single 4 = (0, 1, 0) is cubic-anomalous
    d3_gram = fundamental_weight_gram_matrix(
        [[F(2), F(-1), F(-1)], [F(-1), F(2), F(0)], [F(-1), F(0), F(2)]]
    )
    d3_anom = compute_reductive_anomalies(
        simple_factors=[("D", 3)],
        factor_weight_grams=[d3_gram],
        n_u1=0,
        spectrum_terms=[BranchingTerm(((0, 1, 0),), (4,), (), 1)],
    )
    assert not d3_anom.all_local_vanish
    assert any(v != 0 for v in d3_anom.cubic_nonabelian.values())

    # Global U(1) scale rejection on contradictory rules (rule 1 needs scale 2, rule 2 needs scale 3)
    from intertwiner.blackboard_ast import ExactRational

    rule1 = ReductiveBranchingRule(
        parent_irrep=[1, 0],
        children=[(ReductiveIrrep(dynkin_labels=[1], u1_charges=[ExactRational(p=1, q=1)]), 1)],
    )
    rule2 = ReductiveBranchingRule(
        parent_irrep=[0, 1],
        children=[(ReductiveIrrep(dynkin_labels=[1], u1_charges=[ExactRational(p=1, q=1)]), 1)],
    )
    actual_contradictory = {
        (1, 0): [BranchingTerm(((1,),), (2,), (Fraction(2),), 1)],
        (0, 1): [BranchingTerm(((1,),), (2,), (Fraction(3),), 1)],
    }
    mismatches = compare_branching_rules_global(
        [rule1, rule2],
        actual_contradictory,
        u1_matching="up_to_nonzero_scale",
        simple_factors=[("A", 1)],
    )
    assert len(mismatches) >= 1

    # GAP injection rejection in file paths and Cartan specs
    with pytest.raises(ValueError):
        validate_and_escape_gap_path('/tmp/x"; Exec("id"); #')
    with pytest.raises(ValueError):
        validate_and_escape_gap_path("/tmp/bad\npath")
    with pytest.raises(ValueError):
        validate_simple_cartan("A", 0)
    with pytest.raises(ValueError):
        validate_simple_cartan("Z", 3)


# =============================================================================
# 6. Jet-SINDy Single-Monomial, Koopman EDMD & Exact F_2 Betti_1 Regressions
# =============================================================================


def test_jet_sindy_single_monomial_koopman_and_f2_betti1() -> None:
    from intertwiner.jet_sindy_poincare import (
        discover_unnamed_invariants,
        estimate_betti_numbers,
        estimate_koopman_eigenvalues_edmd,
        pack_jet_trajectories,
    )
    from intertwiner.rg_beta_generator import JetSpaceSample

    # 1. Single-monomial invariant: x_0 = const (dx0/dt = 0, dx1/dt = x1) must be preserved
    t = np.linspace(0.0, 1.0, 30)
    trajs: list[list[JetSpaceSample]] = []
    for c0, c1 in [(0.5, 1.0), (1.2, 0.7), (2.0, -0.5)]:
        samples: list[JetSpaceSample] = []
        for ti in t:
            x1_val = float(c1 * math.exp(float(ti)))
            samples.append(
                JetSpaceSample(
                    scale_log_mu=float(ti),
                    jet_order=1,
                    jets={"x0": [float(c0), 0.0], "x1": [x1_val, x1_val]},
                )
            )
        trajs.append(samples)
    ds = pack_jet_trajectories(trajs, symbol_order=["x0", "x1"])
    invs = discover_unnamed_invariants(ds, max_poly_degree=1, include_inverse_couplings=False)
    assert len(invs) >= 1
    assert any(inv.max_drift_dh_dt < 1e-8 for inv in invs)

    # 2. Koopman EDMD: reversed time (dt_mean < 0) and damped decay exp(-0.5*t)
    t_fwd = np.linspace(0.0, 2.0, 40)
    x_fwd = np.column_stack([np.exp(-0.5 * t_fwd), np.exp(-1.5 * t_fwd)])
    modes_fwd = estimate_koopman_eigenvalues_edmd(t_fwd, x_fwd, obs_degree=1)
    modes_rev = estimate_koopman_eigenvalues_edmd(t_fwd[::-1], x_fwd[::-1], obs_degree=1)
    assert any(abs(re - (-0.5)) < 1e-3 and abs(im) < 1e-3 for re, im in modes_fwd)
    assert any(abs(re - (-0.5)) < 1e-3 and abs(im) < 1e-3 for re, im in modes_rev)

    # 3. Exact F_2 Betti_1: S^1 has beta_1 = 1; complete-like dense 8-point cluster K_8 has beta_1 = 0
    angles = np.linspace(0.0, 2.0 * math.pi, 40, endpoint=False)
    s1_pts = np.column_stack([np.cos(angles), np.sin(angles)])
    betti_s1 = estimate_betti_numbers(s1_pts, max_points=60)
    assert betti_s1[0] == 1 and betti_s1[1] == 1

    # Regular simplex / tight cluster of 8 points in R^7 (all pairwise distances identical => clique K_8)
    k8_pts = np.eye(8, dtype=np.float64)
    betti_k8 = estimate_betti_numbers(k8_pts, max_points=60)
    assert betti_k8[0] == 1 and betti_k8[1] == 0


# =============================================================================
# 7. Epistemic Soundness, DSN Redaction & Lean 4 Security/Vacuity Regressions
# =============================================================================


def test_epistemic_soundness_dsn_redaction_and_lean4_hardening() -> None:
    from intertwiner.blackboard_dashboard import _redact_dsn
    from intertwiner.blackboard_worker import VerificationGateDispatcher
    from intertwiner.jet_sindy_poincare import SymmetryGenerator
    from intertwiner.lean4_sindy_conservation import compile_sindy_conservation_bundle
    from intertwiner.lean4_verifier_plugin import compile_expr_identities_bundle

    dispatcher = VerificationGateDispatcher()

    # Stage-1 worker must refuse self-reported ALGEBRAIC_SPEC SYMBOLIC_PASS without real verification
    alg_res = dispatcher.evaluate(
        canonical_hash="a" * 64,
        artifact_kind="ALGEBRAIC_SPEC",
        payload={
            "algebra_name": "forged_spec",
            "symbolic_pass": True,
            "is_verified": True,
        },
    )
    assert alg_res.granted_state != "SYMBOLIC_PASS"

    # Stage-1 worker must reject BRIDGE_MORPHISM with NaN residual
    bridge_res = dispatcher.evaluate(
        canonical_hash="b" * 64,
        artifact_kind="BRIDGE_MORPHISM",
        payload={
            "source_hash": "1" * 64,
            "target_hash": "2" * 64,
            "morphism_kind": "DUALITY_INTERTWINER",
            "symbol_dictionary": {"x": {"op": "sym", "value": "x", "args": []}},
            "commuting_checks": [
                {
                    "source_op": "T1",
                    "target_op": "B1",
                    "discrepancy_norm": float("nan"),
                    "exact_symbolic_match": True,
                },
            ],
        },
    )
    assert bridge_res.verdict == "FAIL"
    assert bridge_res.granted_state != "SYMBOLIC_PASS"
    assert bridge_res.counterexample_witness is not None
    assert bridge_res.counterexample_witness["violation"] == "COMMUTING_DIAGRAM_DISCREPANCY"

    # _redact_dsn redacts both URI credentials and libpq key-value password=...
    uri_redacted = _redact_dsn("postgresql://user:supersecret@127.0.0.1:5432/db")
    assert "supersecret" not in uri_redacted
    kv_redacted = _redact_dsn("host=127.0.0.1 port=5432 user=admin password=my_kv_secret dbname=bb")
    assert "my_kv_secret" not in kv_redacted
    kv_quoted = _redact_dsn("host=localhost password='quoted secret' dbname=bb")
    assert "quoted secret" not in kv_quoted

    # compile_expr_identities_bundle([]) must raise ValueError (no vacuous empty bundle)
    with pytest.raises(ValueError):
        compile_expr_identities_bundle([])

    # Lean 4 gen.name code injection must be neutralized
    x, p = sp.symbols("x p")
    from intertwiner.blackboard_ast import sympy_to_ast

    malicious_gen = SymmetryGenerator(
        name="evil : True := trivial\naxiom backdoor : False\ndef _x",
        vector_field_ast={"x": sympy_to_ast(p), "p": sympy_to_ast(-x)},
        commutator_residual_inf=0.0,
    )
    bundle = compile_sindy_conservation_bundle(
        vector_field_asts={"x": sympy_to_ast(p), "p": sympy_to_ast(-x)},
        conserved_invariants=[sympy_to_ast(x**2 + p**2)],
        phase_symbol_order=["x", "p"],
        symmetry_generators=[malicious_gen],
        verify_symmetries=True,
    )
    assert "axiom backdoor" not in bundle.lean_source
    assert ": False" not in bundle.lean_source


@pytest.mark.lean4
def test_live_lean4_rejects_vacuous_zero_denom_and_passes_harmonic_oscillator() -> None:
    from intertwiner.blackboard_ast import Op, Rat, Sym, sympy_to_ast
    from intertwiner.lean4_sindy_conservation import (
        Lean4ConservationPlugin,
        compile_sindy_conservation_bundle,
    )

    plugin = Lean4ConservationPlugin()

    # 1. Valid harmonic oscillator conservation: dx/dt = p, dp/dt = -x, H = x^2 + p^2
    x, p = sp.symbols("x p")
    valid_bundle = compile_sindy_conservation_bundle(
        vector_field_asts={"x": sympy_to_ast(p), "p": sympy_to_ast(-x)},
        conserved_invariants=[sympy_to_ast(x**2 + p**2)],
        phase_symbol_order=["x", "p"],
    )
    valid_rep = plugin.run_lean_bundle(valid_bundle)
    assert valid_rep.ok, f"Expected valid harmonic oscillator proof to pass: {valid_rep.stderr}"

    # 2. Vacuous zero-denominator (x - x)^-1 must be rejected (either at compile time or by Lean 4)
    vacuous_inv = Op("pow", Op("add", Sym("x"), Op("mul", Rat(-1), Sym("x"))), Rat(-1))
    try:
        bad_bundle = compile_sindy_conservation_bundle(
            vector_field_asts={"x": sympy_to_ast(p), "p": sympy_to_ast(-x)},
            conserved_invariants=[vacuous_inv],
            phase_symbol_order=["x", "p"],
        )
    except ValueError:
        return
    bad_rep = plugin.run_lean_bundle(bad_bundle)
    assert not bad_rep.ok, "Lean 4 must reject vacuous (x - x)^-1 denominator conservation proof"
