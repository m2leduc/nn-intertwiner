from __future__ import annotations

import dataclasses
from fractions import Fraction
from typing import Any

import pytest
import sympy as sp
from pydantic import ValidationError

from intertwiner.blackboard_ast import (
    ExactRational,
    Op,
    Rat,
    Sym,
    sympy_to_ast,
)

# =============================================================================
# Batch 2 — Worker, Lean 4 & Conservation Soundness
# =============================================================================


def test_pass2_lean4_soundness_and_dos_guards() -> None:
    from intertwiner.jet_sindy_poincare import (
        CandidateInvariant,
        DynamicalInvariantSpec,
        SymbolDecl,
    )
    from intertwiner.lean4_sindy_conservation import compile_sindy_conservation_bundle
    from intertwiner.lean4_verifier_plugin import Lean4VerifierPlugin, _sanitize_lean_ident

    assert _sanitize_lean_ident("theorem") == "id_theorem"
    assert _sanitize_lean_ident("def") == "id_def"

    plugin = Lean4VerifierPlugin()
    x = sp.Symbol("x")
    eq_ok = Op("eq", Op("add", Sym("x"), Rat(0)), Sym("x")).model_dump(mode="json")
    base_alg: dict[str, Any] = {
        "clifford_signature": [3, 0, 0],
        "cartan_type": "A1",
        "subgroup_cartan": None,
        "symbols": [{"name": "x", "domain": "real"}],
        "invariant_basis": [{"label": "id", "grade": 0, "degree": 1, "expr": eq_ok}],
        "anomaly_cubic_gauge": {"p": 0, "q": 1},
        "anomaly_mixed_grav": {"p": 0, "q": 1},
        "witten_su2_parity": 0,
    }
    patches: list[dict[str, Any]] = [
        {"anomaly_cubic_gauge": {"p": 0.9, "q": 1}},
        {"anomaly_cubic_gauge": {"p": False, "q": 1}},
        {"witten_su2_parity": -2},
        {
            "invariant_basis": [
                {"label": "id", "grade": 0, "degree": 1, "expr": eq_ok},
                {
                    "label": "bad",
                    "grade": 0,
                    "degree": 0,
                    "expr": Op("lt", Rat(1), Rat(0)).model_dump(mode="json"),
                },
            ]
        },
        {"invariant_basis": [123]},
    ]
    for patch in patches:
        res = plugin.verify_artifact(
            canonical_hash="a" * 64,
            artifact_kind="ALGEBRAIC_SPEC",
            payload={**base_alg, **patch},
        )
        assert res.verdict != "PASS", (patch, res)

    # Base DYNAMICAL_INVARIANT refuses to skip conserved_invariants alongside structure_constants
    bad_dyn = DynamicalInvariantSpec(
        source_complex_hash="b" * 64,
        phase_symbols=[SymbolDecl(name="x")],
        jet_order=1,
        ambient_dim=1,
        intrinsic_dim_est=1.0,
        invariant_count_gap=1,
        noise_scale_plateau=(0.01, 0.1),
        structure_constants={
            "T1,T2->T3": ExactRational(p=1, q=1),
            "T2,T3->T1": ExactRational(p=1, q=1),
            "T3,T1->T2": ExactRational(p=1, q=1),
        },
        conserved_invariants=[
            CandidateInvariant(
                expr=sympy_to_ast(x**2), complexity_nodes=3, max_drift_dh_dt=0.0
            )
        ],
    ).model_dump(mode="json")
    assert (
        plugin.verify_artifact(
            canonical_hash="b" * 64,
            artifact_kind="DYNAMICAL_INVARIANT",
            payload=bad_dyn,
        ).verdict
        == "UNDECIDED"
    )

    # Nested pow DoS blocked before invoking Lean
    nested = Op("add", Sym("x"), Rat(1))
    for _ in range(3):
        nested = Op("pow", nested, Rat(64))
    dos_alg = {
        **base_alg,
        "invariant_basis": [
            {
                "label": "dos",
                "grade": 0,
                "degree": 1,
                "expr": Op("eq", nested, Rat(0)).model_dump(mode="json"),
            }
        ],
    }
    assert (
        plugin.verify_artifact(
            canonical_hash="c" * 64,
            artifact_kind="ALGEBRAIC_SPEC",
            payload=dos_alg,
        ).verdict
        == "UNDECIDED"
    )

    # Undeclared symbol in vector_field_ast rejected in SINDy conservation compiler
    with pytest.raises(ValueError, match="undeclared"):
        compile_sindy_conservation_bundle(
            {"x": Sym("typo_var")}, [sympy_to_ast(x**2)]
        )

# =============================================================================
# Batch 3 — GAP SLA, Chain, Clifford Spinor/Higgs & Bridge Proposer
# =============================================================================


def test_pass2_gap_sla_and_chain_hardening() -> None:
    from intertwiner.gap_lie_verifier import (
        build_gap_verification_script,
        canonicalize_cartan_spec,
        normalize_structure_constants,
        so_killing_signature,
    )
    from intertwiner.gap_sla_branching import (
        ChiralMultiplet,
        CosetEmbeddingSpec,
        ReductiveIrrep,
        _canonicalize_step_factor_order,
        build_gap_sla_step_script,
    )
    from intertwiner.gap_sla_chain import (
        ChainStepSpec,
        SymmetryBreakingChainSpec,
        _make_offline_e6_chain_steps,
        matvec_q,
        orthogonalize_and_scale_new_u1_rows,
        verify_symmetry_breaking_chain,
    )

    with pytest.raises(ValidationError):
        ReductiveIrrep(dynkin_labels=[-1, 0])
    with pytest.raises(ValidationError):
        ChiralMultiplet(parent_irrep=[1, -2, 0])

    # Deterministic identical-factor tie-breaking by descending parent Bourbaki projection rows
    _, d_idx, proj, _, _ = _canonicalize_step_factor_order(
        (("A", 1), ("A", 1)),
        (Fraction(2), Fraction(1)),
        [[Fraction(0), Fraction(1)], [Fraction(1), Fraction(0)]],
        ([[Fraction(2)]], [[Fraction(2)]]),
        {},
    )
    assert proj == [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]]
    assert d_idx == (Fraction(1), Fraction(2))

    scr = build_gap_sla_step_script(
        "D",
        5,
        CosetEmbeddingSpec(
            mode="sla_database",
            expected_embedding_indices=[ExactRational(p=1, q=1)] * 3,
        ),
        ("D3", "B1", "C1"),
        [[0, 0, 0, 1, 0]],
        "/tmp/d5.json",
    )
    assert "CorootMetricMat" in scr and "AMBIGUOUS_SUBALGEBRA_IN_SLA_DB" in scr
    assert "CARTAN_SUBALGEBRA_NOT_ALIGNED" in scr and "tri_nodes" in scr

    with pytest.raises(ValueError):
        matvec_q([[Fraction(1), Fraction(2)]], [Fraction(1)])
    with pytest.raises(ValueError):
        orthogonalize_and_scale_new_u1_rows(
            [[Fraction(1), Fraction(0)], [Fraction(2), Fraction(0)]],
            [[Fraction(2), Fraction(0)], [Fraction(0), Fraction(2)]],
        )

    steps = _make_offline_e6_chain_steps()
    spec_no_anom = SymmetryBreakingChainSpec(
        canonical_hash="no_anom_chain",
        uv_cartan_type="E6",
        steps=[
            ChainStepSpec(
                step_name="s1",
                target_subgroup_cartan="D5 + U1",
                embedding=CosetEmbeddingSpec(omit_bourbaki_roots=[6]),
                u1_labels=["U1_psi"],
                require_anomaly_free=False,
            ),
            ChainStepSpec(
                step_name="s2",
                target_subgroup_cartan="A4 + U1",
                embedding=CosetEmbeddingSpec(omit_bourbaki_roots=[5]),
                u1_labels=["U1_chi"],
                require_anomaly_free=False,
            ),
            ChainStepSpec(
                step_name="s3",
                target_subgroup_cartan="A2 + A1 + U1",
                embedding=CosetEmbeddingSpec(omit_bourbaki_roots=[3]),
                u1_labels=["U1_Y"],
                require_anomaly_free=False,
            ),
        ],
        chiral_spectrum=[ChiralMultiplet(parent_irrep=[1, 0, 0, 0, 0, 0])],
    )
    cert_na, _ = verify_symmetry_breaking_chain(spec_no_anom, step_results_override=steps)
    assert cert_na.verdict == "PASS" and "MULTI_STAGE_ANOMALY_CANCELLATION" not in cert_na.checked_axioms

    bad_steps = [
        steps[0],
        steps[1],
        dataclasses.replace(steps[2], dynkin_embedding_indices=(Fraction(1),)),
    ]
    cert_dj, _ = verify_symmetry_breaking_chain(spec_no_anom, step_results_override=bad_steps)
    assert cert_dj.verdict == "FAIL"
    assert cert_dj.counterexample_witness is not None
    assert cert_dj.counterexample_witness["failures"][0]["violation"] == "DYNKIN_INDEX_COUNT_MISMATCH"

    # gap_lie_verifier numeric key & bounds hardening
    names_lz, _, w_lz = normalize_structure_constants({"01,02->03": ExactRational(p=1, q=1)})
    assert w_lz is None and names_lz == ["01", "02", "03"]
    names_sp, _, _ = normalize_structure_constants({"1,1000->2": ExactRational(p=1, q=1)})
    assert len(names_sp) == 3
    with pytest.raises(ValueError):
        canonicalize_cartan_spec("A1^5000")
    with pytest.raises(ValueError):
        so_killing_signature(-1, 2)
    with pytest.raises(ValueError):
        build_gap_verification_script(3, {(1, 2, 4): Fraction(1)}, "/tmp/x.json")

