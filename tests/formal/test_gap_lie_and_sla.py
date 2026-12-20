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


def test_gap_sla_chiral_spectrum_missing_parent_irrep_is_guarded() -> None:
    # A chiral_spectrum entry whose parent highest weight has NO computed branching must
    # produce a MISSING_PARENT_IRREP_BRANCHING failure (same code as the branching-rule
    # path), not a bare KeyError — and anomaly evaluation is skipped on the incomplete
    # spectrum so no spurious anomaly witnesses are emitted.
    spec = CosetAlgebraicSpec(
        canonical_hash="d" * 64,
        cartan_type="A2",
        subgroup_cartan="A1 + U1",
        embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[2]),
        branching_rules=[],
        chiral_spectrum=[ChiralMultiplet(parent_irrep=[0, 1], multiplicity=1)],
    )
    analysis = SlaBranchingAnalysis(
        parent_type="A2",
        subgroup_semisimple_type_raw="A1",
        simple_factors=(("A", 1),),
        u1_dim=1,
        dynkin_embedding_indices=(Fraction(1),),
        projection_matrix_bourbaki=[[Fraction(1), Fraction(0)], [Fraction(1), Fraction(2)]],
        factor_bilinear_mats=([[Fraction(1, 2)]],),
        branching_by_parent_hw={
            (1, 0): [
                BranchingTerm(
                    factor_weights=((1,),), factor_dims=(2,),
                    u1_charges=(Fraction(1, 6),), multiplicity=1,
                )
            ]
        },
        raw_json="{}",
        gap_script="s",
    )
    cert, _an, anom = gap_sla_verifier._evaluate_coset_cartan_branching_and_anomalies(
        spec,
        analysis,
        u1_matching="up_to_nonzero_scale",
        require_anomaly_free=True,
        checked_axioms=["X"],
        log_hash="e" * 64,
    )
    assert cert.verdict == "FAIL"
    assert anom is None
    assert cert.counterexample_witness is not None
    failures = cert.counterexample_witness["failures"]
    assert failures[0]["violation"] == "MISSING_PARENT_IRREP_BRANCHING"
    assert failures[0]["parent_irrep"] == [[0, 1]]
    assert failures[0]["context"] == "chiral_spectrum"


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


def test_gap_lie_numeric_keys_and_cartan_guards(monkeypatch: pytest.MonkeyPatch) -> None:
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

    # CR-3: sparse keys {0, 2, 4} must NOT fabricate phantom central U(1) generators 1 and 3
    names_sparse, tensor_sparse, w_sparse = normalize_structure_constants(
        {"0,2->4": ExactRational(p=1), "2,4->0": ExactRational(p=1), "4,0->2": ExactRational(p=1)}
    )
    assert w_sparse is None and names_sparse == ["0", "2", "4"]
    assert len(tensor_sparse) == 6

    # Contiguous keys {0, 1, 2} still infer exactly 3 generators
    names_contig, _, w_contig = normalize_structure_constants(
        {"0,1->2": ExactRational(p=1), "1,2->0": ExactRational(p=1), "2,0->1": ExactRational(p=1)}
    )
    assert w_contig is None and names_contig == ["0", "1", "2"]

    # Sparse so(3) on {0, 2, 4} passes dim=3 (NOT phantom dim=5) into GAP and fails 'A1 + U1^2'
    import intertwiner.gap_lie_verifier.verifier as gap_ver_mod
    from intertwiner.gap_lie_verifier import (
        AlgebraicSpecRef,
        DynamicalSpecRef,
        GapLieAnalysis,
        verify_structure_constants_against_algebraic_spec,
    )

    sparse_sc = {"0,2->4": ExactRational(p=1), "2,4->0": ExactRational(p=1), "4,0->2": ExactRational(p=1)}
    seen_dims: list[int] = []

    def _mock_gap_analysis(dim: int, tensor: dict[tuple[int, int, int], Fraction], **_kw: object) -> GapLieAnalysis:
        seen_dims.append(dim)
        return GapLieAnalysis(
            dim=dim,
            jacobi_ok=True,
            jacobi_counterexample=None,
            killing_matrix=[],
            killing_signature=(0, 3, 0),
            radical_dim=0,
            center_dim=0,
            is_abelian=False,
            is_solvable=False,
            is_reductive=True,
            semisimple_dim=3,
            semisimple_type_raw="A1",
            canonical_simple_factors=("A1",),
            raw_json="{}",
            gap_script="",
        )

    monkeypatch.setattr(gap_ver_mod, "run_gap_lie_analysis", _mock_gap_analysis)
    cert_phantom, _ = verify_structure_constants_against_algebraic_spec(
        DynamicalSpecRef(canonical_hash="sparse_so3", generator_names=None, structure_constants=sparse_sc),
        AlgebraicSpecRef(canonical_hash="phantom_a1_u1_2", cartan_type="A1 + U1^2"),
    )
    assert seen_dims == [3]
    assert cert_phantom.verdict == "FAIL"
    assert cert_phantom.counterexample_witness is not None
    assert cert_phantom.counterexample_witness["failures"][0]["violation"] == "CARTAN_TYPE_MISMATCH"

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


def test_gap_sla_pass9_parent_aliases_bounds_unaligned_rank_cap_and_a1_u1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from intertwiner.gap_lie_verifier import normalize_structure_constants
    from intertwiner.gap_sla_branching import (
        build_gap_sla_step_script,
        validate_simple_cartan,
    )

    # 1. Canonical parent alias guard applies to regular_levi as well as sla_database
    for fam, rk, hint in [("B", 1, "A1"), ("C", 1, "A1"), ("C", 2, "B2"), ("D", 3, "A3")]:
        with pytest.raises(ValueError, match=f"canonical SLA parent type '{hint}'"):
            build_gap_sla_step_script(
                fam,
                rk,
                CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[1]),
                (),
                [[0] * rk],
                "/tmp/alias.json",
            )

    # 2. Unaligned Cartan tracking during expected_embedding_indices filtering
    scr_idx = build_gap_sla_step_script(
        "D",
        5,
        CosetEmbeddingSpec(mode="sla_database", expected_embedding_indices=[ExactRational(p=1, q=1)] * 3),
        ("A3", "A1", "A1"),
        [[0, 0, 0, 1, 0]],
        "/tmp/d5_idx.json",
    )
    assert "had_unaligned := false;;" in scr_idx
    assert "had_unaligned := true;;" in scr_idx
    assert "if had_unaligned then" in scr_idx

    # 3. Bounds check for explicit sla_subalg_index
    scr_oob = build_gap_sla_step_script(
        "D",
        5,
        CosetEmbeddingSpec(mode="sla_database", sla_subalg_index=999),
        ("A3", "A1", "A1"),
        [[0, 0, 0, 1, 0]],
        "/tmp/d5_oob.json",
    )
    assert "if 999 > Length(db.subalgs) then" in scr_oob
    assert "SUBALGEBRA_NOT_FOUND_IN_SLA_DB" in scr_oob

    # 4. Classical rank safety cap
    with pytest.raises(ValueError, match="exceeds safety cap"):
        validate_simple_cartan("A", 65)
    assert validate_simple_cartan("A", 65, max_rank=None) == ("A", 65)

    # 5. Pure-Cartan A1 -> U1 breaking in regular_levi mode (higher ranks still rejected)
    scr_a1 = build_gap_sla_step_script(
        "A",
        1,
        CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[1]),
        (),
        [[1], [2]],
        "/tmp/a1_u1.json",
    )
    assert '\\"subgroup_semisimple_type\\":\\"\\"' in scr_a1
    assert '\\"u1_dim\\":1' in scr_a1
    assert '\\"projection_matrix\\":[[[1,1]]]' in scr_a1
    with pytest.raises(ValueError, match="supported for A1 -> U1 only"):
        build_gap_sla_step_script(
            "A",
            2,
            CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[1, 2]),
            (),
            [[1, 0]],
            "/tmp/a2_u1.json",
        )

    # Verify A1 -> U1 coset spec passes verifier with empty subgroup_semisimple_type_raw
    monkeypatch.setattr(
        gap_sla_verifier,
        "run_gap_sla_branching",
        lambda *_a, **_kw: SlaBranchingAnalysis(
            parent_type="A1",
            subgroup_semisimple_type_raw="",
            simple_factors=(),
            u1_dim=1,
            dynkin_embedding_indices=(),
            projection_matrix_bourbaki=[[Fraction(1)]],
            factor_bilinear_mats=(),
            branching_by_parent_hw={
                (1,): [
                    BranchingTerm((), (), (Fraction(1),), 1),
                    BranchingTerm((), (), (Fraction(-1),), 1),
                ]
            },
            raw_json="{}",
            gap_script=scr_a1,
        ),
    )
    a1_spec = CosetAlgebraicSpec(
        canonical_hash="a1" * 32,
        cartan_type="A1",
        subgroup_cartan="U1",
        embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[1]),
        branching_rules=[
            ReductiveBranchingRule(
                parent_irrep=[1],
                children=[
                    (ReductiveIrrep(dynkin_labels=[], u1_charges=[ExactRational(p=1, q=2)]), 1),
                    (ReductiveIrrep(dynkin_labels=[], u1_charges=[ExactRational(p=-1, q=2)]), 1),
                ],
            )
        ],
        chiral_spectrum=[ChiralMultiplet(parent_irrep=[1], multiplicity=1)],
    )
    cert_a1, _, anom_a1 = verify_coset_branching_and_anomalies(a1_spec, require_anomaly_free=True)
    assert cert_a1.verdict == "PASS"
    assert anom_a1 is not None and anom_a1.all_local_vanish and anom_a1.all_global_vanish

    # 7. Exact rational cubic anomaly check for pure non-abelian single cubic factor when require_anomaly_free=False
    monkeypatch.setattr(
        gap_sla_verifier,
        "run_gap_sla_branching",
        lambda *_a, **_kw: SlaBranchingAnalysis(
            parent_type="A3",
            subgroup_semisimple_type_raw="A2",
            simple_factors=(("A", 2),),
            u1_dim=0,
            dynkin_embedding_indices=(Fraction(1),),
            projection_matrix_bourbaki=[[Fraction(1), Fraction(0), Fraction(0)], [Fraction(0), Fraction(1), Fraction(0)]],
            factor_bilinear_mats=([[Fraction(2), Fraction(-1)], [Fraction(-1), Fraction(2)]],),
            branching_by_parent_hw={
                (1, 0, 0): [
                    BranchingTerm(((1, 0),), (3,), (), 1),
                    BranchingTerm(((0, 0),), (1,), (), 1),
                ]
            },
            raw_json="{}",
            gap_script="s",
        ),
    )
    spec_bad_cubic = CosetAlgebraicSpec(
        canonical_hash="b1" * 32,
        cartan_type="A3",
        subgroup_cartan="A2",
        embedding=CosetEmbeddingSpec(mode="sla_database"),
        chiral_spectrum=[ChiralMultiplet(parent_irrep=[1, 0, 0], multiplicity=1)],
        anomaly_cubic_gauge=ExactRational(p=999, q=1),
    )
    cert_bad_cubic, _, _ = verify_coset_branching_and_anomalies(spec_bad_cubic, require_anomaly_free=False)
    assert cert_bad_cubic.verdict == "FAIL"
    assert cert_bad_cubic.counterexample_witness is not None
    assert cert_bad_cubic.counterexample_witness["failures"][0]["violation"] == "DECLARED_CUBIC_ANOMALY_MISMATCH"
    assert cert_bad_cubic.counterexample_witness["failures"][0]["discovered_anomaly_cubic_gauge"] == "1"

    spec_ok_cubic = spec_bad_cubic.model_copy(update={"anomaly_cubic_gauge": ExactRational(p=1, q=1)})
    cert_ok_cubic, _, _ = verify_coset_branching_and_anomalies(spec_ok_cubic, require_anomaly_free=False)
    assert cert_ok_cubic.verdict == "PASS"

    # 8. gap_lie_verifier checks center_dim, semisimple_dim, and killing_signature before UNDECIDED
    alg_a1 = AlgebraicSpecRef(canonical_hash="a" * 64, clifford_signature=(3, 0, 0), cartan_type="A1")
    alg_a2 = AlgebraicSpecRef(canonical_hash="b" * 64, clifford_signature=(3, 0, 0), cartan_type="A2")
    dyn = _so3_dynamical_spec()

    monkeypatch.setattr(
        gap_lie_verifier,
        "run_gap_lie_analysis",
        lambda *_a, **_kw: _gap_lie_analysis(
            semisimple_type_raw="fail",
            canonical_simple_factors=(),
            semisimple_type_failed=True,
            killing_signature=(2, 1, 0),
        ),
    )
    cert_nc, _ = verify_structure_constants_against_algebraic_spec(dyn, alg_a1, real_form_policy="compact")
    assert cert_nc.verdict == "FAIL"
    assert cert_nc.counterexample_witness is not None
    assert cert_nc.counterexample_witness["failures"][0]["violation"] == "NON_COMPACT_REAL_FORM"

    monkeypatch.setattr(
        gap_lie_verifier,
        "run_gap_lie_analysis",
        lambda *_a, **_kw: _gap_lie_analysis(
            semisimple_type_raw="fail",
            canonical_simple_factors=(),
            semisimple_type_failed=True,
        ),
    )
    cert_dim, _ = verify_structure_constants_against_algebraic_spec(dyn, alg_a2, real_form_policy="compact")
    assert cert_dim.verdict == "FAIL"
    assert cert_dim.counterexample_witness is not None
    assert cert_dim.counterexample_witness["failures"][0]["violation"] == "SEMISIMPLE_DIM_MISMATCH"

    # 9. Balanced parentheses enforcement on structure-constant tuple keys
    for bad_key in ["(1, 2, 3", "1, 2, 3)"]:
        with pytest.raises(ValueError, match="Unrecognized structure_constants key"):
            normalize_structure_constants({bad_key: ExactRational(p=1, q=1)})
    names_paren, _, w_paren = normalize_structure_constants({"(1, 2, 3)": ExactRational(p=1, q=1)})
    assert w_paren is None and names_paren == ["1", "2", "3"]
    names_bare, _, w_bare = normalize_structure_constants({"1, 2, 3": ExactRational(p=1, q=1)})
    assert w_bare is None and names_bare == ["1", "2", "3"]


def test_gap_u1_gl_basis_change_solver() -> None:
    from fractions import Fraction

    from intertwiner.blackboard_ast import ExactRational
    from intertwiner.gap_sla_branching import (
        BranchingTerm,
        ReductiveBranchingRule,
        ReductiveIrrep,
        compare_branching_rules_global,
    )

    # Actual GAP output in mixed U(1) basis (q1, q2); expected in rotated basis M = [[1, 1], [1, -1]]
    actual_by_hw = {
        (1, 0): [
            BranchingTerm(((1,),), (2,), (Fraction(1, 2), Fraction(1, 6)), 1),
            BranchingTerm(((0,),), (1,), (Fraction(-1, 2), Fraction(1, 2)), 1),
        ],
        (0, 1): [
            BranchingTerm(((1,),), (2,), (Fraction(0), Fraction(1, 3)), 1),
        ],
    }
    expected_rules = [
        ReductiveBranchingRule(
            parent_irrep=[1, 0],
            children=[
                (ReductiveIrrep(dynkin_labels=[1], u1_charges=[ExactRational(p=2, q=3), ExactRational(p=1, q=3)]), 1),
                (ReductiveIrrep(dynkin_labels=[0], u1_charges=[ExactRational(p=0, q=1), ExactRational(p=-1, q=1)]), 1),
            ],
        ),
        ReductiveBranchingRule(
            parent_irrep=[0, 1],
            children=[
                (ReductiveIrrep(dynkin_labels=[1], u1_charges=[ExactRational(p=1, q=3), ExactRational(p=-1, q=3)]), 1),
            ],
        ),
    ]
    # Diagonal-only rejects non-diagonal GL(2, Q) mix
    diag_fails = compare_branching_rules_global(
        expected_rules, actual_by_hw, u1_matching="up_to_diagonal_scale", simple_factors=(("A", 1),)
    )
    assert len(diag_fails) == 1
    assert diag_fails[0]["violation"] == "BRANCHING_GLOBAL_U1_SCALE_MISMATCH"

    # Full GL(2, Q) solver succeeds across all rules simultaneously
    assert (
        compare_branching_rules_global(
            expected_rules, actual_by_hw, u1_matching="up_to_gl_basis", simple_factors=(("A", 1),)
        )
        == []
    )
    # MJ-11: up_to_nonzero_scale is strictly diagonal (no silent GL(t, Q) fallback)
    nz_fails = compare_branching_rules_global(
        expected_rules, actual_by_hw, u1_matching="up_to_nonzero_scale", simple_factors=(("A", 1),)
    )
    assert len(nz_fails) == 1
    assert nz_fails[0]["violation"] == "BRANCHING_GLOBAL_U1_SCALE_MISMATCH"
    # Default matching mode matches gap_sla_chain ("up_to_diagonal_scale")
    def_fails = compare_branching_rules_global(
        expected_rules, actual_by_hw, simple_factors=(("A", 1),)
    )
    assert len(def_fails) == 1
    assert def_fails[0]["violation"] == "BRANCHING_GLOBAL_U1_SCALE_MISMATCH"

    # Contradictory second rule (inconsistent with M) must fail under GL(2, Q)
    bad_expected = [
        expected_rules[0],
        ReductiveBranchingRule(
            parent_irrep=[0, 1],
            children=[
                (ReductiveIrrep(dynkin_labels=[1], u1_charges=[ExactRational(p=5, q=1), ExactRational(p=1, q=1)]), 1),
            ],
        ),
    ]
    gl_fails = compare_branching_rules_global(
        bad_expected, actual_by_hw, u1_matching="up_to_gl_basis", simple_factors=(("A", 1),)
    )
    assert len(gl_fails) == 1
    assert gl_fails[0]["violation"] == "BRANCHING_GLOBAL_U1_GL_MISMATCH"


def test_cp5_budget_exhaustion_error_boundaries_and_anomaly_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect
    import subprocess
    from collections import Counter
    from fractions import Fraction

    import intertwiner.blackboard_worker.structure_gate as sg_mod
    import intertwiner.gap_lie_verifier.runner as gap_lie_runner
    import intertwiner.gap_lie_verifier.verifier as gap_lie_ver
    import intertwiner.gap_sla_branching.runner as sla_runner
    import intertwiner.gap_sla_branching.u1_gl_solver as gl_mod
    import intertwiner.gap_sla_branching.u1_solver as u1_mod
    import intertwiner.gap_sla_branching.verifier as sla_ver
    from intertwiner.blackboard_ast import ExactRational
    from intertwiner.blackboard_worker.worker import RETRYABLE_UNDECIDED_VIOLATIONS
    from intertwiner.gap_lie_verifier import (
        AlgebraicSpecRef,
        DynamicalSpecRef,
        GapLieAnalysis,
        verify_structure_constants_against_algebraic_spec,
    )
    from intertwiner.gap_sla_branching import (
        BranchingTerm,
        CosetAlgebraicSpec,
        CosetEmbeddingSpec,
        ReductiveBranchingRule,
        ReductiveIrrep,
        SlaBranchingAnalysis,
        compute_reductive_anomalies,
        fundamental_weight_gram_matrix,
        verify_coset_branching_and_anomalies,
    )
    from intertwiner.gap_sla_branching.models import StepGapResult
    from intertwiner.gap_sla_chain import (
        ChainStepSpec,
        SymmetryBreakingChainSpec,
        verify_symmetry_breaking_chain,
    )
    from intertwiner.jet_sindy_poincare import DynamicalInvariantSpec, SymbolDecl

    # 1. MJ-11: verify_coset_branching_and_anomalies defaults to up_to_diagonal_scale
    assert (
        inspect.signature(verify_coset_branching_and_anomalies).parameters["u1_matching"].default
        == "up_to_diagonal_scale"
    )

    # 2. MN-G5: max_trials exhaustion yields U1_GL_SEARCH_BUDGET_EXHAUSTED -> UNDECIDED
    expected_rules = [
        ReductiveBranchingRule(
            parent_irrep=[1, 0],
            children=[
                (ReductiveIrrep(dynkin_labels=[1], u1_charges=[ExactRational(p=2, q=3), ExactRational(p=1, q=3)]), 1),
                (ReductiveIrrep(dynkin_labels=[0], u1_charges=[ExactRational(p=0, q=1), ExactRational(p=-1, q=1)]), 1),
            ],
        ),
        ReductiveBranchingRule(
            parent_irrep=[0, 1],
            children=[
                (ReductiveIrrep(dynkin_labels=[1], u1_charges=[ExactRational(p=1, q=3), ExactRational(p=-1, q=3)]), 1),
            ],
        ),
    ]
    # Provide 2 distinct candidate targets on the same Dynkin irrep so trial 1 fails and branch 2 hits max_trials=1
    gl_res, gl_err = gl_mod._solve_global_u1_gl(
        [
            (
                expected_rules[0],
                Counter({
                    ((1,), (Fraction(1), Fraction(0))): 1,
                    ((1,), (Fraction(0), Fraction(1))): 1,
                }),
                [
                    ((1,), (Fraction(1), Fraction(0)), 1),
                    ((1,), (Fraction(0), Fraction(1)), 1),
                ],
            ),
            (
                ReductiveBranchingRule(
                    parent_irrep=[0, 1],
                    children=[
                        (ReductiveIrrep(dynkin_labels=[1], u1_charges=[ExactRational(p=5, q=1), ExactRational(p=1, q=1)]), 1),
                    ],
                ),
                Counter({((1,), (Fraction(5, 1), Fraction(1, 1))): 1}),
                [((1,), (Fraction(0), Fraction(1, 3)), 1)],
            ),
        ],
        2,
        max_trials=1,
    )
    assert gl_res is None and gl_err is not None
    assert gl_err["violation"] == "U1_GL_SEARCH_BUDGET_EXHAUSTED"

    # Outer-automorphism loop (D4 S_3 triality) preserves U1_GL_SEARCH_BUDGET_EXHAUSTED -> UNDECIDED in SLA & chain
    monkeypatch.setattr(
        u1_mod,
        "_solve_global_u1_gl",
        lambda *_a, **_kw: (None, {"violation": "U1_GL_SEARCH_BUDGET_EXHAUSTED", "max_trials": 1}),
    )
    actual_by_hw_d4 = {
        (1, 0): [
            BranchingTerm(((1, 0, 0, 0),), (8,), (Fraction(1, 2), Fraction(1, 6)), 1),
            BranchingTerm(((0, 0, 0, 0),), (1,), (Fraction(-1, 2), Fraction(1, 2)), 1),
        ],
        (0, 1): [
            BranchingTerm(((1, 0, 0, 0),), (8,), (Fraction(0), Fraction(1, 3)), 1),
        ],
    }
    expected_rules_d4 = [
        ReductiveBranchingRule(
            parent_irrep=[1, 0],
            children=[
                (ReductiveIrrep(dynkin_labels=[1, 0, 0, 0], u1_charges=[ExactRational(p=2, q=3), ExactRational(p=1, q=3)]), 1),
                (ReductiveIrrep(dynkin_labels=[0, 0, 0, 0], u1_charges=[ExactRational(p=0, q=1), ExactRational(p=-1, q=1)]), 1),
            ],
        ),
        ReductiveBranchingRule(
            parent_irrep=[0, 1],
            children=[
                (ReductiveIrrep(dynkin_labels=[1, 0, 0, 0], u1_charges=[ExactRational(p=1, q=3), ExactRational(p=-1, q=3)]), 1),
            ],
        ),
    ]
    spec_gl = CosetAlgebraicSpec(
        canonical_hash="a" * 64,
        cartan_type="A2",
        subgroup_cartan="D4 + U1^2",
        embedding=CosetEmbeddingSpec(mode="regular_levi", omit_simple_root_indices=[1]),
        branching_rules=expected_rules_d4,
    )
    d4_b = [[Fraction(2 if i == j else (-1 if (i, j) in {(0, 1), (1, 0), (1, 2), (2, 1), (1, 3), (3, 1)} else 0)) for j in range(4)] for i in range(4)]
    analysis_gl = SlaBranchingAnalysis(
        parent_type="A2",
        subgroup_semisimple_type_raw="D4",
        simple_factors=(("D", 4),),
        u1_dim=2,
        dynkin_embedding_indices=(Fraction(1),),
        projection_matrix_bourbaki=[],
        factor_bilinear_mats=(d4_b,),
        branching_by_parent_hw=actual_by_hw_d4,
        raw_json="{}",
        gap_script="s",
    )
    cert_gl, _, _ = sla_ver._evaluate_coset_cartan_branching_and_anomalies(
        spec_gl,
        analysis_gl,
        u1_matching="up_to_gl_basis",
        require_anomaly_free=True,
        checked_axioms=["X"],
        log_hash="b" * 64,
    )
    assert cert_gl.verdict == "UNDECIDED"
    assert cert_gl.counterexample_witness is not None
    assert cert_gl.counterexample_witness["violation"] == "U1_GL_SEARCH_BUDGET_EXHAUSTED"

    chain_spec = SymmetryBreakingChainSpec(
        canonical_hash="c" * 64,
        uv_cartan_type="A2",
        orthogonalize_multi_u1=False,
        steps=[
            ChainStepSpec(
                step_name="s1",
                target_factor_index=0,
                target_subgroup_cartan="D4 + U1^2",
                embedding=CosetEmbeddingSpec(mode="sla_database", subalgebra_index=1),
                expected_branching_rules=expected_rules_d4,
            )
        ],
    )
    step_gl = StepGapResult(
        parent_type="A2",
        parent_bilinear_mat=[[Fraction(2), Fraction(-1)], [Fraction(-1), Fraction(2)]],
        parent_dims_by_hw={(1, 0): 9, (0, 1): 8},
        subgroup_semisimple_type_raw="D4",
        child_simple_factors=(("D", 4),),
        child_u1_dim=2,
        dynkin_embedding_indices=(Fraction(1),),
        local_projection_matrix=[
            [Fraction(0), Fraction(0)],
            [Fraction(0), Fraction(0)],
            [Fraction(0), Fraction(0)],
            [Fraction(0), Fraction(0)],
            [Fraction(1), Fraction(0)],
            [Fraction(0), Fraction(1)],
        ],
        child_bilinear_mats=(d4_b,),
        branching_by_parent_hw=actual_by_hw_d4,
        raw_json="{}",
        gap_script="s",
    )
    cert_ch, _ = verify_symmetry_breaking_chain(
        chain_spec, u1_matching="up_to_gl_basis", step_results_override=[step_gl]
    )
    assert cert_ch.verdict == "UNDECIDED"
    assert cert_ch.counterexample_witness is not None
    assert cert_ch.counterexample_witness["violation"] == "U1_GL_SEARCH_BUDGET_EXHAUSTED"

    # 3. MN-G1 & MN-G2: malformed JSON -> RuntimeError (not ValueError), FileNotFoundError -> GAP_BINARY_NOT_FOUND
    monkeypatch.setattr(
        sla_runner,
        "run_gap_json_script",
        lambda *_a, **_kw: ("script", "{}", {"ok": True, "parent_bilinear_mat": "bad"}),
    )
    with pytest.raises(RuntimeError, match="Malformed GAP SLA JSON output"):
        sla_runner.run_gap_sla_step(
            "A", 2, "A1 + U1", CosetEmbeddingSpec(mode="regular_levi", omit_simple_root_indices=[1]), [[1, 0]]
        )

    monkeypatch.setattr(
        sla_runner,
        "run_gap_json_script",
        lambda *_a, **_kw: ("script", "{}", {"ok": False, "error": "CUSTOM_BAD_ARG"}),
    )
    with pytest.raises(RuntimeError, match="GAP_SLA_SCRIPT_ERROR: CUSTOM_BAD_ARG"):
        sla_runner.run_gap_sla_step(
            "A", 2, "A1 + U1", CosetEmbeddingSpec(mode="regular_levi", omit_simple_root_indices=[1]), [[1, 0]]
        )
    cert_scr, _, _ = verify_coset_branching_and_anomalies(
        CosetAlgebraicSpec(
            canonical_hash="d" * 64,
            cartan_type="A2",
            subgroup_cartan="A1 + U1",
            embedding=CosetEmbeddingSpec(mode="regular_levi", omit_simple_root_indices=[1]),
        )
    )
    assert cert_scr.verdict == "UNDECIDED"
    assert cert_scr.counterexample_witness is not None
    assert cert_scr.counterexample_witness["violation"] == "GAP_SLA_SCRIPT_ERROR"
    assert "GAP_SLA_SCRIPT_ERROR" not in RETRYABLE_UNDECIDED_VIOLATIONS
    assert "GAP_BINARY_NOT_FOUND" in RETRYABLE_UNDECIDED_VIOLATIONS

    monkeypatch.setattr(
        sla_runner,
        "run_gap_json_script",
        lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError("no gap")),
    )
    cert_nof, _, _ = verify_coset_branching_and_anomalies(
        CosetAlgebraicSpec(
            canonical_hash="d" * 64,
            cartan_type="A2",
            subgroup_cartan="A1 + U1",
            embedding=CosetEmbeddingSpec(mode="regular_levi", omit_simple_root_indices=[1]),
        )
    )
    assert cert_nof.verdict == "UNDECIDED"
    assert cert_nof.counterexample_witness is not None
    assert cert_nof.counterexample_witness["violation"] == "GAP_BINARY_NOT_FOUND"

    monkeypatch.setattr(
        gap_lie_runner,
        "run_gap_json_script",
        lambda *_a, **_kw: ("script", "{}", {"jacobi_ok": True, "killing_matrix": [[1, 0]]}),
    )
    with pytest.raises(RuntimeError, match="Malformed GAP JSON output"):
        gap_lie_runner.run_gap_lie_analysis(1, {})

    # Out-of-bounds jacobi_counterexample yields UNDECIDED instead of AssertionError/IndexError
    dyn_3 = DynamicalSpecRef(
        canonical_hash="e" * 64,
        generator_names=["x", "y", "z"],
        structure_constants={"x,y->z": ExactRational(p=1, q=1)},
    )
    alg_a1 = AlgebraicSpecRef(canonical_hash="f" * 64, cartan_type="A1")
    monkeypatch.setattr(
        gap_lie_ver,
        "run_gap_lie_analysis",
        lambda *_a, **_kw: GapLieAnalysis(
            dim=3,
            jacobi_ok=False,
            jacobi_counterexample=(1, 2, 9),
            killing_matrix=[],
            killing_signature=(0, 0, 3),
            radical_dim=0,
            center_dim=0,
            is_abelian=False,
            is_solvable=False,
            is_reductive=False,
            semisimple_dim=0,
            semisimple_type_raw="",
            canonical_simple_factors=(),
            raw_json="{}",
            gap_script="s",
        ),
    )
    cert_jbad, _ = verify_structure_constants_against_algebraic_spec(dyn_3, alg_a1)
    assert cert_jbad.verdict == "UNDECIDED"
    assert cert_jbad.counterexample_witness is not None
    assert cert_jbad.counterexample_witness["violation"] == "GAP_INVALID_JACOBI_COUNTEREXAMPLE"

    # structure_gate catches TimeoutExpired / FileNotFoundError / RuntimeError
    class _DummyGate(sg_mod._StructureConstantGateMixin):
        gap_binary = "gap"
        gap_timeout_sec = 1.0
        _has_gap = True

    gate = _DummyGate()
    dyn_spec = DynamicalInvariantSpec(
        phase_symbols=[SymbolDecl(name="x")],
        jet_order=1,
        ambient_dim=1,
        intrinsic_dim_est=1.0,
        invariant_count_gap=0,
        noise_scale_plateau=(0.01, 0.1),
        structure_constants={"L1,L2->L3": ExactRational(p=1, q=1)},
    )
    for exc, exp_verdict, exp_viol in [
        (subprocess.TimeoutExpired("gap", 1.0), "TIMEOUT", "GAP_TIMEOUT"),
        (FileNotFoundError("no gap"), "UNDECIDED", "GAP_BINARY_NOT_FOUND"),
        (RuntimeError("boom"), "UNDECIDED", "GAP_EXECUTION_OR_PARSE_ERROR"),
    ]:
        monkeypatch.setattr(sg_mod, "run_gap_lie_analysis", lambda *_a, _e=exc, **_kw: (_ for _ in ()).throw(_e))
        res = gate._verify_structure_constants_subgate("0" * 64, dyn_spec, [], [])[0]
        assert res is not None
        assert res.verdict == exp_verdict
        assert res.counterexample_witness is not None
        assert res.counterexample_witness["violation"] == exp_viol

    # 4. MN-G4: compute_reductive_anomalies validates factor counts, dims, U(1) len, and exact divmod
    a1_gram = fundamental_weight_gram_matrix([[Fraction(2)]])
    with pytest.raises(ValueError, match="factor count mismatch"):
        compute_reductive_anomalies(
            [("A", 1)], [a1_gram], 0, [BranchingTerm(((1,), (0,)), (2, 1), (), 1)]
        )
    with pytest.raises(ValueError, match="U\\(1\\) charge length mismatch"):
        compute_reductive_anomalies(
            [("A", 1)], [a1_gram], 1, [BranchingTerm(((1,),), (2,), (), 1)]
        )
    with pytest.raises(ValueError, match="must all be positive"):
        compute_reductive_anomalies(
            [("A", 1)], [a1_gram], 0, [BranchingTerm(((1,),), (0,), (), 1)]
        )
    with pytest.raises(ValueError, match="factor_weight_grams length"):
        compute_reductive_anomalies([("A", 1)], [], 0, [])
    with pytest.raises(ValueError, match="not evenly divisible"):
        bad_dc = BranchingTerm(((1,),), (2,), (), 1)
        monkeypatch.setattr(BranchingTerm, "total_dim", property(lambda _self: 3))
        compute_reductive_anomalies([("A", 1)], [a1_gram], 0, [bad_dc])
