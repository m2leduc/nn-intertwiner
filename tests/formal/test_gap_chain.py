from __future__ import annotations

import dataclasses
import json
import subprocess
from fractions import Fraction
from typing import Any

import pytest

import intertwiner.gap_sla_chain.step_fetch as step_fetch_mod
from intertwiner.gap_sla_branching import (
    ChiralMultiplet,
    CosetEmbeddingSpec,
    GapSlaDefinitiveRejectionError,
)
from intertwiner.gap_sla_chain import (
    ChainStepSpec,
    SymmetryBreakingChainSpec,
    _make_offline_e6_chain_steps,
    coroot_metric_matrix,
    matmul_q,
    matvec_q,
    orthogonalize_and_scale_new_u1_rows,
    verify_symmetry_breaking_chain,
)


def test_gap_chain_rational_linalg_and_u1_orthogonalization() -> None:
    assert matmul_q([], []) == []
    with pytest.raises(ValueError, match="Matrix dimension mismatch"):
        matmul_q([[Fraction(1)]], [[Fraction(1)], [Fraction(2)]])
    with pytest.raises(ValueError, match="matvec_q row"):
        matvec_q([[Fraction(1), Fraction(2)]], [Fraction(1)])
    with pytest.raises(ValueError, match="Degenerate or linearly dependent U\\(1\\) generator"):
        orthogonalize_and_scale_new_u1_rows(
            [[Fraction(1), Fraction(0)], [Fraction(2), Fraction(0)]],
            [[Fraction(2), Fraction(0)], [Fraction(0), Fraction(2)]],
        )

    g_coroot = coroot_metric_matrix([[Fraction(2), Fraction(-1)], [Fraction(-1), Fraction(2)]])
    assert g_coroot[0][0] == Fraction(2)


@pytest.mark.parametrize(
    ("exc_factory", "expected_verdict", "expected_violation"),
    [
        (lambda: subprocess.TimeoutExpired(["gap"], 1.0), "TIMEOUT", None),
        (
            lambda: GapSlaDefinitiveRejectionError("SUBALGEBRA_NOT_FOUND_IN_SLA_DB", detail={"ok": False}),
            None,
            "SUBALGEBRA_NOT_FOUND_IN_SLA_DB",
        ),
        (lambda: ValueError("bad rank"), None, "INVALID_CHAIN_STEP_SPEC"),
        (lambda: json.JSONDecodeError("bad", "", 0), "UNDECIDED", None),
    ],
)
def test_gap_chain_step_fetch_error_branches(
    monkeypatch: pytest.MonkeyPatch,
    exc_factory: Any,
    expected_verdict: str | None,
    expected_violation: str | None,
) -> None:
    spec = SymmetryBreakingChainSpec(
        canonical_hash="f" * 64,
        uv_cartan_type="A2",
        steps=[
            ChainStepSpec(
                step_name="step1",
                parent_factor_index=0,
                target_subgroup_cartan="A1 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[2]),
            )
        ],
    )

    def _raise(*_a: Any, **_kw: Any) -> Any:
        raise exc_factory()

    monkeypatch.setattr(step_fetch_mod, "run_gap_sla_step", _raise)
    failures: list[dict[str, Any]] = []
    res, cert, stop = step_fetch_mod._fetch_chain_step(
        spec, spec.steps[0], 1, "A", 2, [(1, 0)], None, "gap", 1.0, failures
    )
    assert res is None and stop is True
    if expected_verdict is not None:
        assert cert is not None and cert.verdict == expected_verdict
    if expected_violation is not None:
        assert cert is None and failures[0]["violation"] == expected_violation


def test_gap_chain_anomaly_toggle_dynkin_mismatch_and_d2_fail() -> None:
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

    c_chain, _ = verify_symmetry_breaking_chain(
        SymmetryBreakingChainSpec(
            canonical_hash="b" * 64,
            uv_cartan_type="D2",
            steps=[
                ChainStepSpec(
                    step_name="s1",
                    target_subgroup_cartan="A1",
                    embedding=CosetEmbeddingSpec(omit_bourbaki_roots=[1]),
                )
            ],
        )
    )
    assert c_chain.verdict == "FAIL" and c_chain.verifier_engine == "GAP_SLA_CHAIN"


def test_gap_chain_dimension_conservation_axiom_gating_and_a1_to_u1_step() -> None:
    from intertwiner.gap_sla_branching import BranchingTerm, StepGapResult

    steps = _make_offline_e6_chain_steps()
    spec_empty_spectrum = SymmetryBreakingChainSpec(
        canonical_hash="empty_spec_chain",
        uv_cartan_type="E6",
        steps=[
            ChainStepSpec(
                step_name="s1",
                target_subgroup_cartan="D5 + U1",
                embedding=CosetEmbeddingSpec(omit_bourbaki_roots=[6]),
                u1_labels=["U1_psi"],
            ),
            ChainStepSpec(
                step_name="s2",
                target_subgroup_cartan="A4 + U1",
                embedding=CosetEmbeddingSpec(omit_bourbaki_roots=[5]),
                u1_labels=["U1_chi"],
            ),
            ChainStepSpec(
                step_name="s3",
                target_subgroup_cartan="A2 + A1 + U1",
                embedding=CosetEmbeddingSpec(omit_bourbaki_roots=[3]),
                u1_labels=["U1_Y"],
            ),
        ],
        chiral_spectrum=[],
    )
    cert_empty, _ = verify_symmetry_breaking_chain(spec_empty_spectrum, step_results_override=steps)
    assert cert_empty.verdict == "PASS"
    assert "DIMENSION_CONSERVATION" not in cert_empty.checked_axioms

    # Multi-step chain ending with pure-Cartan A1 -> U1 (A2 -> A1 + U1 -> U1 + U1)
    F = Fraction
    step1_a2 = StepGapResult(
        parent_type="A2",
        parent_bilinear_mat=[[F(2), F(-1)], [F(-1), F(2)]],
        parent_dims_by_hw={(1, 0): 3},
        subgroup_semisimple_type_raw="A1",
        child_simple_factors=(("A", 1),),
        child_u1_dim=1,
        dynkin_embedding_indices=(F(1),),
        local_projection_matrix=[[F(1), F(0)], [F(1), F(2)]],
        child_bilinear_mats=([[F(2)]],),
        branching_by_parent_hw={
            (1, 0): [
                BranchingTerm(((1,),), (2,), (F(1),), 1),
                BranchingTerm(((0,),), (1,), (F(-2),), 1),
            ]
        },
        raw_json="{}",
        gap_script="s1",
    )
    step2_a1 = StepGapResult(
        parent_type="A1",
        parent_bilinear_mat=[[F(2)]],
        parent_dims_by_hw={(1,): 2, (0,): 1},
        subgroup_semisimple_type_raw="",
        child_simple_factors=(),
        child_u1_dim=1,
        dynkin_embedding_indices=(),
        local_projection_matrix=[[F(1)]],
        child_bilinear_mats=(),
        branching_by_parent_hw={
            (1,): [
                BranchingTerm((), (), (F(1),), 1),
                BranchingTerm((), (), (F(-1),), 1),
            ],
            (0,): [BranchingTerm((), (), (F(0),), 1)],
        },
        raw_json="{}",
        gap_script="s2",
    )
    spec_a2_cartan = SymmetryBreakingChainSpec(
        canonical_hash="a2_to_u1_u1",
        uv_cartan_type="A2",
        steps=[
            ChainStepSpec(
                step_name="A2_to_A1_U1",
                target_factor_index=0,
                target_subgroup_cartan="A1 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[2]),
                u1_labels=["U1_1"],
                require_anomaly_free=False,
            ),
            ChainStepSpec(
                step_name="A1_to_U1",
                target_factor_index=0,
                target_subgroup_cartan="U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[1]),
                u1_labels=["U1_2"],
                require_anomaly_free=False,
            ),
        ],
        chiral_spectrum=[ChiralMultiplet(parent_irrep=[1, 0], multiplicity=1)],
    )
    cert_c, an_c = verify_symmetry_breaking_chain(
        spec_a2_cartan, step_results_override=[step1_a2, step2_a1]
    )
    assert cert_c.verdict == "PASS"
    assert "DIMENSION_CONSERVATION" in cert_c.checked_axioms
    assert an_c is not None
    assert an_c.stages[-1].active_simple_factors == ()
    assert an_c.stages[-1].u1_labels == ("U1_1", "U1_2")
    assert an_c.stages[-1].is_u1_orthogonal is True
    assert an_c.final_u1_gut_normalizations == {"U1_1": F(12), "U1_2": F(4)}
