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


def test_gap_lie_runner_script_escaping_and_mocked_analysis(monkeypatch: pytest.MonkeyPatch) -> None:
    assert validate_and_escape_gap_path(r"C:\tmp\out.json") == r"C:\\tmp\\out.json"
    for bad in ["", "bad\npath", 'bad"path', "bad'path"]:
        with pytest.raises(ValueError):
            validate_and_escape_gap_path(bad)

    with pytest.raises(ValueError, match="non-negative"):
        build_gap_verification_script(-1, {}, "out.json")
    with pytest.raises(ValueError, match="out of bounds"):
        build_gap_verification_script(2, {(1, 3, 1): Fraction(1)}, "out.json")

    script = build_gap_verification_script(3, {(1, 2, 3): Fraction(1)}, "/tmp/out.json")
    assert "SetEntrySCTable(T, 1, 2, [1/1, 3]);;" in script

    # Jacobi failure path from GAP JSON
    monkeypatch.setattr(
        gap_lie_runner,
        "run_gap_json_script",
        lambda *_a, **_kw: ("script", "raw", {"jacobi_ok": False, "jacobi_triple": [1, 2, 3]}),
    )
    jac_fail = run_gap_lie_analysis(3, {})
    assert jac_fail.jacobi_ok is False
    assert jac_fail.jacobi_counterexample == (1, 2, 3)

    # Jacobi pass + solvable + semisimple_type_failed path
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
                "semisimple_type_failed": True,
                "semisimple_type": "fail",
                "killing_matrix": [
                    [-2, 1], [0, 1], [0, 1],
                    [0, 1], [-2, 1], [0, 1],
                    [0, 1], [0, 1], [-2, 1],
                ],
            },
        ),
    )
    # 3x3 matrix shape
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


def test_gap_lie_verifier_all_verdict_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    alg = AlgebraicSpecRef(canonical_hash="a" * 64, clifford_signature=(3, 0, 0), cartan_type="A1")
    dyn = _so3_dynamical_spec()

    # Empty algebra -> FAIL
    empty_dyn = DynamicalSpecRef(canonical_hash="e" * 64, generator_names=[], structure_constants={})
    cert_empty, _ = verify_structure_constants_against_algebraic_spec(empty_dyn, alg)
    assert cert_empty.verdict == "FAIL"
    assert cert_empty.counterexample_witness is not None
    assert cert_empty.counterexample_witness["violation"] == "EMPTY_ALGEBRA"

    # lorentzian_clifford with subgroup_cartan without expected_killing_signature -> ValueError
    with pytest.raises(ValueError, match="lorentzian_clifford"):
        verify_structure_constants_against_algebraic_spec(
            dyn, alg, compare_against="subgroup_cartan", real_form_policy="lorentzian_clifford"
        )

    # Timeout -> TIMEOUT
    def raise_timeout(*_a: Any, **_kw: Any) -> GapLieAnalysis:
        raise subprocess.TimeoutExpired(["gap"], 1.0)

    monkeypatch.setattr(gap_lie_verifier, "run_gap_lie_analysis", raise_timeout)
    cert_to, _ = verify_structure_constants_against_algebraic_spec(dyn, alg)
    assert cert_to.verdict == "TIMEOUT"

    # Execution/parse error -> UNDECIDED
    def raise_json_err(*_a: Any, **_kw: Any) -> GapLieAnalysis:
        raise json.JSONDecodeError("bad", "", 0)

    monkeypatch.setattr(gap_lie_verifier, "run_gap_lie_analysis", raise_json_err)
    cert_err, _ = verify_structure_constants_against_algebraic_spec(dyn, alg)
    assert cert_err.verdict == "UNDECIDED"

    # Jacobi counterexample -> FAIL
    monkeypatch.setattr(
        gap_lie_verifier,
        "run_gap_lie_analysis",
        lambda *_a, **_kw: GapLieAnalysis(
            dim=3,
            jacobi_ok=False,
            jacobi_counterexample=(1, 2, 3),
            killing_matrix=[],
            killing_signature=(0, 0, 3),
            radical_dim=0,
            center_dim=0,
            is_abelian=False,
            is_solvable=False,
            is_reductive=True,
            semisimple_dim=3,
            semisimple_type_raw="",
            canonical_simple_factors=(),
            raw_json="{}",
            gap_script="s",
        ),
    )
    cert_jac, _ = verify_structure_constants_against_algebraic_spec(dyn, alg)
    assert cert_jac.verdict == "FAIL"

    # semisimple_type_failed -> UNDECIDED when reductive, FAIL when non-reductive
    monkeypatch.setattr(
        gap_lie_verifier,
        "run_gap_lie_analysis",
        lambda *_a, **_kw: GapLieAnalysis(
            dim=3,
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
            semisimple_type_raw="fail",
            canonical_simple_factors=(),
            raw_json="{}",
            gap_script="s",
            semisimple_type_failed=True,
        ),
    )
    cert_und, _ = verify_structure_constants_against_algebraic_spec(dyn, alg)
    assert cert_und.verdict == "UNDECIDED"

    # Compact PASS and non-compact FAIL
    monkeypatch.setattr(
        gap_lie_verifier,
        "run_gap_lie_analysis",
        lambda *_a, **_kw: GapLieAnalysis(
            dim=3,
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
            gap_script="s",
        ),
    )
    cert_pass, _ = verify_structure_constants_against_algebraic_spec(dyn, alg)
    assert cert_pass.verdict == "PASS"

    cert_sig_fail, _ = verify_structure_constants_against_algebraic_spec(
        dyn, alg, expected_killing_signature=(2, 1, 0)
    )
    assert cert_sig_fail.verdict == "FAIL"


def test_gap_sla_runner_and_verifier_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    emb = CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[3])

    # SLA definitive rejection error
    monkeypatch.setattr(
        gap_sla_runner,
        "run_gap_json_script",
        lambda *_a, **_kw: ("s", "{}", {"ok": False, "error": "SUBALGEBRA_NOT_FOUND_IN_SLA_DB"}),
    )
    with pytest.raises(GapSlaDefinitiveRejectionError):
        run_gap_sla_step("A", 4, "A2 + A1 + U1", emb, [[1, 0, 0, 0]])

    # Generic SLA script error
    monkeypatch.setattr(
        gap_sla_runner,
        "run_gap_json_script",
        lambda *_a, **_kw: ("s", "{}", {"ok": False, "error": "OTHER_ERR"}),
    )
    with pytest.raises(RuntimeError, match="OTHER_ERR"):
        run_gap_sla_step("A", 4, "A2 + A1 + U1", emb, [[1, 0, 0, 0]])

    # Minimal valid SLA JSON result (A2 -> A1 + U1 on fundamental [1, 0])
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
                            {
                                "factor_weights": [[1]],
                                "factor_dims": [2],
                                "u1_charges": [[1, 6]],
                                "mult": 1,
                            },
                            {
                                "factor_weights": [[0]],
                                "factor_dims": [1],
                                "u1_charges": [[-1, 3]],
                                "mult": 1,
                            },
                        ],
                    }
                ],
            },
        ),
    )
    step = run_gap_sla_step("A", 2, "A1 + U1", CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[2]), [[1, 0]])
    assert step.child_simple_factors == (("A", 1),)
    assert step.child_u1_dim == 1

    # Verifier timeout / definitive rejection / pass paths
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
    cert_to, _, _ = verify_coset_branching_and_anomalies(spec)
    assert cert_to.verdict == "TIMEOUT"

    def raise_def_rej(*_a: Any, **_kw: Any) -> SlaBranchingAnalysis:
        raise GapSlaDefinitiveRejectionError("SUBALGEBRA_NOT_FOUND_IN_SLA_DB", detail={"ok": False})

    monkeypatch.setattr(gap_sla_verifier, "run_gap_sla_branching", raise_def_rej)
    cert_rej, _, _ = verify_coset_branching_and_anomalies(spec)
    assert cert_rej.verdict == "FAIL"

    # Mocked analysis with non-zero anomaly should FAIL when require_anomaly_free=True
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
