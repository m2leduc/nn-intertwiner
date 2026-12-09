from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from typing import Any

import pytest

import intertwiner.gap_lie_verifier.runner as gap_lie_runner
import intertwiner.gap_lie_verifier.verifier as gap_lie_verifier
import intertwiner.gap_sla_branching.runner as gap_sla_runner
import intertwiner.gap_sla_branching.verifier as gap_sla_verifier
from intertwiner.blackboard_ast import ExactRational
from intertwiner.gap_lie_verifier import (
    AlgebraicSpecRef,
    DynamicalSpecRef,
    GapLieAnalysis,
    build_gap_verification_script,
    run_gap_lie_analysis,
    validate_and_escape_gap_path,
    verify_structure_constants_against_algebraic_spec,
)
from intertwiner.gap_sla_branching import (
    BranchingTerm,
    ChiralMultiplet,
    CosetAlgebraicSpec,
    CosetEmbeddingSpec,
    GapSlaDefinitiveRejectionError,
    ReductiveBranchingRule,
    ReductiveIrrep,
    SlaBranchingAnalysis,
    run_gap_sla_step,
    verify_coset_branching_and_anomalies,
)


def test_gap_lie_runner_escaping_and_script_guards() -> None:
    assert validate_and_escape_gap_path(r"C:\tmp\out.json") == r"C:\\tmp\\out.json"
    for bad in ["", "bad\npath", 'bad"path', "bad'path"]:
        with pytest.raises(ValueError, match="cannot be empty|forbidden"):
            validate_and_escape_gap_path(bad)

    with pytest.raises(ValueError, match="non-negative"):
        build_gap_verification_script(-1, {}, "out.json")
    with pytest.raises(ValueError, match="out of bounds"):
        build_gap_verification_script(2, {(1, 3, 1): Fraction(1)}, "out.json")

    script = build_gap_verification_script(3, {(1, 2, 3): Fraction(1)}, "/tmp/out.json")
    assert "SetEntrySCTable(T, 1, 2, [1/1, 3]);;" in script


def test_gap_lie_runner_mocked_analysis(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        gap_lie_runner,
        "run_gap_json_script",
        lambda *_a, **_kw: ("script", "raw", {"jacobi_ok": False, "jacobi_triple": [1, 2, 3]}),
    )
    jac_fail = run_gap_lie_analysis(3, {})
    assert jac_fail.jacobi_ok is False
    assert jac_fail.jacobi_counterexample == (1, 2, 3)

    monkeypatch.setattr(
        gap_lie_runner,
        "run_gap_json_script",
        lambda *_a, **_kw: (
            "script",
            "raw",
            {
                "jacobi_ok": True,
                "dim": 3,
                "radical_dim": 0,
                "center_dim": 0,
                "is_abelian": False,
                "is_solvable": False,
                "is_reductive": True,
                "semisimple_dim": 3,
                "semisimple_type_failed": False,
                "semisimple_type": "A1",
                "killing_matrix": [
                    [[-2, 1], [0, 1], [0, 1]],
                    [[0, 1], [-2, 1], [0, 1]],
                    [[0, 1], [0, 1], [-2, 1]],
                ],
            },
        ),
    )
    ok_res = run_gap_lie_analysis(3, {(1, 2, 3): Fraction(1)})
    assert ok_res.jacobi_ok is True
    assert ok_res.canonical_simple_factors == ("A1",)
    assert ok_res.killing_signature == (0, 3, 0)


def _so3_dynamical_spec() -> DynamicalSpecRef:
    return DynamicalSpecRef(
        canonical_hash="h" * 64,
        generator_names=["J1", "J2", "J3"],
        structure_constants={
            "J1,J2->J3": ExactRational(p=1, q=1),
            "J2,J1->J3": ExactRational(p=-1, q=1),
            "J2,J3->J1": ExactRational(p=1, q=1),
            "J3,J2->J1": ExactRational(p=-1, q=1),
            "J3,J1->J2": ExactRational(p=1, q=1),
            "J1,J3->J2": ExactRational(p=-1, q=1),
        },
    )


def _gap_lie_analysis(
    *,
    jacobi_ok: bool = True,
    jacobi_counterexample: tuple[int, int, int] | None = None,
    killing_signature: tuple[int, int, int] = (0, 3, 0),
    semisimple_type_raw: str = "A1",
    canonical_simple_factors: tuple[str, ...] = ("A1",),
    semisimple_type_failed: bool = False,
) -> GapLieAnalysis:
    return GapLieAnalysis(
        dim=3,
        jacobi_ok=jacobi_ok,
        jacobi_counterexample=jacobi_counterexample,
        killing_matrix=[],
        killing_signature=killing_signature,
        radical_dim=0,
        center_dim=0,
        is_abelian=False,
        is_solvable=False,
        is_reductive=True,
        semisimple_dim=3,
        semisimple_type_raw=semisimple_type_raw,
        canonical_simple_factors=canonical_simple_factors,
        raw_json="{}",
        gap_script="s",
        semisimple_type_failed=semisimple_type_failed,
    )


def test_gap_lie_verifier_input_and_error_verdicts(monkeypatch: pytest.MonkeyPatch) -> None:
    alg = AlgebraicSpecRef(canonical_hash="a" * 64, clifford_signature=(3, 0, 0), cartan_type="A1")
    dyn = _so3_dynamical_spec()

    empty_dyn = DynamicalSpecRef(canonical_hash="e" * 64, generator_names=[], structure_constants={})
    cert_empty, _ = verify_structure_constants_against_algebraic_spec(empty_dyn, alg)
    assert cert_empty.verdict == "FAIL"
    assert cert_empty.counterexample_witness is not None
    assert cert_empty.counterexample_witness["violation"] == "EMPTY_ALGEBRA"

    with pytest.raises(ValueError, match="lorentzian_clifford"):
        verify_structure_constants_against_algebraic_spec(
            dyn, alg, compare_against="subgroup_cartan", real_form_policy="lorentzian_clifford"
        )

    def raise_timeout(*_a: Any, **_kw: Any) -> GapLieAnalysis:
        raise subprocess.TimeoutExpired(["gap"], 1.0)

    monkeypatch.setattr(gap_lie_verifier, "run_gap_lie_analysis", raise_timeout)
    assert verify_structure_constants_against_algebraic_spec(dyn, alg)[0].verdict == "TIMEOUT"

    def raise_json_err(*_a: Any, **_kw: Any) -> GapLieAnalysis:
        raise json.JSONDecodeError("bad", "", 0)

    monkeypatch.setattr(gap_lie_verifier, "run_gap_lie_analysis", raise_json_err)
    assert verify_structure_constants_against_algebraic_spec(dyn, alg)[0].verdict == "UNDECIDED"


def test_gap_lie_verifier_jacobi_reductive_and_signature_verdicts(monkeypatch: pytest.MonkeyPatch) -> None:
    alg = AlgebraicSpecRef(canonical_hash="a" * 64, clifford_signature=(3, 0, 0), cartan_type="A1")
    dyn = _so3_dynamical_spec()

    monkeypatch.setattr(
        gap_lie_verifier,
        "run_gap_lie_analysis",
        lambda *_a, **_kw: _gap_lie_analysis(
            jacobi_ok=False,
            jacobi_counterexample=(1, 2, 3),
            killing_signature=(0, 0, 3),
            semisimple_type_raw="",
            canonical_simple_factors=(),
        ),
    )
    assert verify_structure_constants_against_algebraic_spec(dyn, alg)[0].verdict == "FAIL"

    monkeypatch.setattr(
        gap_lie_verifier,
        "run_gap_lie_analysis",
        lambda *_a, **_kw: _gap_lie_analysis(
            semisimple_type_raw="fail",
            canonical_simple_factors=(),
            semisimple_type_failed=True,
        ),
    )
    assert verify_structure_constants_against_algebraic_spec(dyn, alg)[0].verdict == "UNDECIDED"

    monkeypatch.setattr(gap_lie_verifier, "run_gap_lie_analysis", lambda *_a, **_kw: _gap_lie_analysis())
    assert verify_structure_constants_against_algebraic_spec(dyn, alg)[0].verdict == "PASS"
    assert (
        verify_structure_constants_against_algebraic_spec(dyn, alg, expected_killing_signature=(2, 1, 0))[0].verdict
        == "FAIL"
    )


def test_gap_sla_runner_mocked_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    emb = CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[3])

    monkeypatch.setattr(
        gap_sla_runner,
        "run_gap_json_script",
        lambda *_a, **_kw: ("s", "{}", {"ok": False, "error": "SUBALGEBRA_NOT_FOUND_IN_SLA_DB"}),
    )
    with pytest.raises(GapSlaDefinitiveRejectionError, match="SUBALGEBRA_NOT_FOUND_IN_SLA_DB"):
        run_gap_sla_step("A", 4, "A2 + A1 + U1", emb, [[1, 0, 0, 0]])

    monkeypatch.setattr(
        gap_sla_runner,
        "run_gap_json_script",
        lambda *_a, **_kw: ("s", "{}", {"ok": False, "error": "OTHER_ERR"}),
    )
    with pytest.raises(RuntimeError, match="OTHER_ERR"):
        run_gap_sla_step("A", 4, "A2 + A1 + U1", emb, [[1, 0, 0, 0]])

    monkeypatch.setattr(
        gap_sla_runner,
        "run_gap_json_script",
        lambda *_a, **_kw: (
            "s",
            '{"ok":true}',
            {
                "ok": True,
                "parent_type": "A2",
                "parent_bilinear_mat": [[[2, 3], [1, 3]], [[1, 3], [2, 3]]],
                "subgroup_semisimple_type": "A1",
                "simple_factors": [["A", 1]],
                "u1_dim": 1,
                "dynkin_indices": [[1, 1]],
                "projection_matrix": [[[1, 1], [0, 1]], [[1, 1], [2, 1]]],
                "factor_bilinear_mats": [[[[1, 2]]]],
                "branchings": [
                    {
                        "parent_hw": [1, 0],
                        "parent_dim": 3,
                        "terms": [
                            {"factor_weights": [[1]], "factor_dims": [2], "u1_charges": [[1, 6]], "mult": 1},
                            {"factor_weights": [[0]], "factor_dims": [1], "u1_charges": [[-1, 3]], "mult": 1},
                        ],
                    }
                ],
            },
        ),
    )
    step = run_gap_sla_step(
        "A", 2, "A1 + U1", CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[2]), [[1, 0]]
    )
    assert step.child_simple_factors == (("A", 1),)
    assert step.child_u1_dim == 1


def test_gap_sla_verifier_mocked_verdicts(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = CosetAlgebraicSpec(
        canonical_hash="c" * 64,
        cartan_type="A2",
        subgroup_cartan="A1 + U1",
        embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[2]),
        branching_rules=[
            ReductiveBranchingRule(
                parent_irrep=[1, 0],
                children=[
                    (ReductiveIrrep(dynkin_labels=[1], u1_charges=[ExactRational(p=1, q=6)]), 1),
                    (ReductiveIrrep(dynkin_labels=[0], u1_charges=[ExactRational(p=-1, q=3)]), 1),
                ],
            )
        ],
        chiral_spectrum=[ChiralMultiplet(parent_irrep=[1, 0], multiplicity=1)],
    )

    def raise_to(*_a: Any, **_kw: Any) -> SlaBranchingAnalysis:
        raise subprocess.TimeoutExpired(["gap"], 1.0)

    monkeypatch.setattr(gap_sla_verifier, "run_gap_sla_branching", raise_to)
    assert verify_coset_branching_and_anomalies(spec)[0].verdict == "TIMEOUT"

    def raise_def_rej(*_a: Any, **_kw: Any) -> SlaBranchingAnalysis:
        raise GapSlaDefinitiveRejectionError("SUBALGEBRA_NOT_FOUND_IN_SLA_DB", detail={"ok": False})

    monkeypatch.setattr(gap_sla_verifier, "run_gap_sla_branching", raise_def_rej)
    assert verify_coset_branching_and_anomalies(spec)[0].verdict == "FAIL"

    monkeypatch.setattr(
        gap_sla_verifier,
        "run_gap_sla_branching",
        lambda *_a, **_kw: SlaBranchingAnalysis(
            parent_type="A2",
            subgroup_semisimple_type_raw="A1",
            simple_factors=(("A", 1),),
            u1_dim=1,
            dynkin_embedding_indices=(Fraction(1),),
            projection_matrix_bourbaki=[[Fraction(1), Fraction(0)], [Fraction(1), Fraction(2)]],
            factor_bilinear_mats=([[Fraction(1, 2)]],),
            branching_by_parent_hw={
                (1, 0): [
                    BranchingTerm(factor_weights=((1,),), factor_dims=(2,), u1_charges=(Fraction(1, 6),), multiplicity=1),
                    BranchingTerm(factor_weights=((0,),), factor_dims=(1,), u1_charges=(Fraction(-1, 3),), multiplicity=1),
                ]
            },
            raw_json="{}",
            gap_script="s",
        ),
    )
    cert_anom_fail, _, anom_rep = verify_coset_branching_and_anomalies(spec, require_anomaly_free=True)
    assert cert_anom_fail.verdict == "FAIL"
    assert anom_rep is not None
    assert not anom_rep.all_local_vanish


def test_gap_lie_anomalies_witten_and_cubic() -> None:
    from intertwiner.gap_sla_branching import compute_reductive_anomalies, fundamental_weight_gram_matrix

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

    d3_gram = fundamental_weight_gram_matrix([[F(2), F(-1), F(-1)], [F(-1), F(2), F(0)], [F(-1), F(0), F(2)]])
    d3_anom = compute_reductive_anomalies(
        simple_factors=[("D", 3)],
        factor_weight_grams=[d3_gram],
        n_u1=0,
        spectrum_terms=[BranchingTerm(((0, 1, 0),), (4,), (), 1)],
    )
    assert not d3_anom.all_local_vanish
    assert any(v != 0 for v in d3_anom.cubic_nonabelian.values())


def test_gap_lie_global_u1_scaling_and_injection_guards() -> None:
    from intertwiner.gap_lie_verifier import canonicalize_cartan_spec
    from intertwiner.gap_sla_branching import (
        ReductiveBranchingRule,
        ReductiveIrrep,
        compare_branching_rules_global,
        validate_simple_cartan,
    )

    with pytest.raises(ValueError, match="Invalid Cartan specification"):
        canonicalize_cartan_spec("fail")
    assert canonicalize_cartan_spec("U(2)") == (("A1",), 1)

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
    assert len(mismatches) == 1
    assert mismatches[0]["violation"] == "BRANCHING_GLOBAL_U1_SCALE_MISMATCH"

    with pytest.raises(ValueError, match="forbidden quote character"):
        validate_and_escape_gap_path('/tmp/x"; Exec("id"); #')
    with pytest.raises(ValueError, match="forbidden control character"):
        validate_and_escape_gap_path("/tmp/bad\npath")
    with pytest.raises(ValueError, match="expected rank >= 1"):
        validate_simple_cartan("A", 0)
    with pytest.raises(ValueError, match="Invalid simple Cartan family"):
        validate_simple_cartan("Z", 3)


def test_gap_lie_numeric_keys_and_cartan_guards() -> None:
    from intertwiner.gap_lie_verifier import (
        canonicalize_cartan_spec,
        normalize_structure_constants,
        so_killing_signature,
    )

    names_lz, _, w_lz = normalize_structure_constants({"01,02->03": ExactRational(p=1, q=1)})
    assert w_lz is None and names_lz == ["01", "02", "03"]
    names_sp, _, _ = normalize_structure_constants({"1,1000->2": ExactRational(p=1, q=1)})
    assert len(names_sp) == 3
    names_off, _, w_off = normalize_structure_constants(
        {"10,11->12": ExactRational(p=1), "11,12->10": ExactRational(p=1), "12,10->11": ExactRational(p=1)}
    )
    assert w_off is None and names_off == ["10", "11", "12"]

    with pytest.raises(ValueError, match="Cartan factor exponent"):
        canonicalize_cartan_spec("A1^5000")
    with pytest.raises(ValueError, match="must be non-negative"):
        so_killing_signature(-1, 2)
    with pytest.raises(ValueError, match="out of bounds"):
        build_gap_verification_script(3, {(1, 2, 4): Fraction(1)}, "/tmp/x.json")


def test_gap_sla_step_canonicalization_d4_triality_and_d2_fail() -> None:
    from pydantic import ValidationError

    from intertwiner.gap_sla_branching import (
        ChiralMultiplet,
        ReductiveBranchingRule,
        ReductiveIrrep,
        _canonical_factor_index_pairs,
        _canonicalize_step_factor_order,
        build_gap_sla_step_script,
        compare_branching_rules_global,
        verify_coset_branching_and_anomalies,
    )

    with pytest.raises(ValidationError, match="dynkin_labels"):
        ReductiveIrrep(dynkin_labels=[-1, 0])
    with pytest.raises(ValidationError, match="parent_irrep"):
        ChiralMultiplet(parent_irrep=[1, -2, 0])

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
        CosetEmbeddingSpec(mode="sla_database", expected_embedding_indices=[ExactRational(p=1, q=1)] * 3),
        ("D3", "B1", "C1"),
        [[0, 0, 0, 1, 0]],
        "/tmp/d5.json",
    )
    assert "CorootMetricMat" in scr and "AMBIGUOUS_SUBALGEBRA_IN_SLA_DB" in scr
    assert "CARTAN_SUBALGEBRA_NOT_ALIGNED" in scr and "tri_nodes" in scr

    assert _canonical_factor_index_pairs((("A", 1), ("A", 1)), (Fraction(3), Fraction(1))) == (
        _canonical_factor_index_pairs((("A", 1), ("A", 1)), (Fraction(1), Fraction(3)))
    )
    rule_d4 = ReductiveBranchingRule(
        parent_irrep=[1, 0, 0, 0, 0],
        children=[(ReductiveIrrep(dynkin_labels=[1, 0, 0, 0]), 1)],
    )
    actual_d4 = {(1, 0, 0, 0, 0): [BranchingTerm(((0, 0, 1, 0),), (8,), (), 1)]}
    assert compare_branching_rules_global([rule_d4], actual_d4, simple_factors=(("D", 4),)) == []

    with pytest.raises(ValueError, match="canonical SLA parent type"):
        build_gap_sla_step_script("D", 3, CosetEmbeddingSpec(mode="sla_database"), ("A2",), [[0, 1, 0]], "/tmp/d3.json")
    c_coset, _, _ = verify_coset_branching_and_anomalies(
        CosetAlgebraicSpec(
            canonical_hash="a" * 64,
            cartan_type="D2",
            subgroup_cartan="A1",
            embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[1]),
        )
    )
    assert c_coset.verdict == "FAIL" and c_coset.verifier_engine == "GAP_SLA"
