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


def test_gap_sla_chain_linalg_and_step_fetch_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    # Exact rational linalg guards
    assert matmul_q([], []) == []
    with pytest.raises(ValueError, match="Matrix dimension mismatch"):
        matmul_q([[Fraction(1)]], [[Fraction(1)], [Fraction(2)]])
    with pytest.raises(ValueError, match="matvec_q row"):
        matvec_q([[Fraction(1), Fraction(2)]], [Fraction(1)])

    g_coroot = coroot_metric_matrix([[Fraction(2), Fraction(-1)], [Fraction(-1), Fraction(2)]])
    assert g_coroot[0][0] == Fraction(2)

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
    step = spec.steps[0]

    # Timeout
    def raise_to(*_a: Any, **_kw: Any) -> Any:
        raise subprocess.TimeoutExpired(["gap"], 1.0)

    monkeypatch.setattr(step_fetch_mod, "run_gap_sla_step", raise_to)
    failures: list[dict[str, Any]] = []
    res, cert, stop = step_fetch_mod._fetch_chain_step(
        spec, step, 1, "A", 2, [(1, 0)], None, "gap", 1.0, failures
    )
    assert res is None and cert is not None and cert.verdict == "TIMEOUT" and stop is True

    # Definitive rejection
    def raise_def(*_a: Any, **_kw: Any) -> Any:
        raise GapSlaDefinitiveRejectionError("SUBALGEBRA_NOT_FOUND_IN_SLA_DB", detail={"ok": False})

    monkeypatch.setattr(step_fetch_mod, "run_gap_sla_step", raise_def)
    failures.clear()
    res, cert, stop = step_fetch_mod._fetch_chain_step(
        spec, step, 1, "A", 2, [(1, 0)], None, "gap", 1.0, failures
    )
    assert cert is None and stop is True and failures[0]["violation"] == "SUBALGEBRA_NOT_FOUND_IN_SLA_DB"

    # ValueError -> INVALID_CHAIN_STEP_SPEC
    def raise_val(*_a: Any, **_kw: Any) -> Any:
        raise ValueError("bad rank")

    monkeypatch.setattr(step_fetch_mod, "run_gap_sla_step", raise_val)
    failures.clear()
    _, _, stop = step_fetch_mod._fetch_chain_step(
        spec, step, 1, "A", 2, [(1, 0)], None, "gap", 1.0, failures
    )
    assert stop is True and failures[0]["violation"] == "INVALID_CHAIN_STEP_SPEC"

    # RuntimeError / JSONDecodeError -> GAP_SLA_EXECUTION_OR_PARSE_ERROR
    def raise_json(*_a: Any, **_kw: Any) -> Any:
        raise json.JSONDecodeError("bad", "", 0)

    monkeypatch.setattr(step_fetch_mod, "run_gap_sla_step", raise_json)
    failures.clear()
    _, cert_err, stop = step_fetch_mod._fetch_chain_step(
        spec, step, 1, "A", 2, [(1, 0)], None, "gap", 1.0, failures
    )
    assert stop is True and cert_err is not None and cert_err.verdict == "UNDECIDED"


def test_gap_chain_orthogonalize_and_anomaly_toggle_hardening() -> None:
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
