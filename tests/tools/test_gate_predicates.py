"""Optional Z3 models for the nullable gates exercised by test_integration_live.

These model predicate semantics, not the SQL parser, JSON decoder or physical
verification. A SQL CHECK rejects FALSE and accepts both TRUE and UNKNOWN.
"""

from __future__ import annotations

import pytest

z3 = pytest.importorskip("z3")

FALSE, UNKNOWN, TRUE = -1, 0, 1


def _sql_test(defined: z3.BoolRef, predicate: z3.BoolRef) -> z3.ArithRef:
    return z3.If(defined, z3.If(predicate, TRUE, FALSE), UNKNOWN)


def _assert_gate(
    domain: z3.BoolRef,
    accepted: z3.BoolRef,
    required: z3.BoolRef,
    unsafe: z3.BoolRef,
) -> None:
    """Check both directions, non-vacuity and a negative control for a weakened check."""
    solver = z3.Solver()
    solver.set(timeout=2000)
    solver.add(domain)
    assert solver.check(accepted) == z3.sat
    assert solver.check(z3.Not(accepted)) == z3.sat
    assert solver.check(unsafe, z3.Not(required)) == z3.sat
    result = solver.check(accepted != required)
    assert result == z3.unsat, solver.model() if result == z3.sat else solver.reason_unknown()


def test_pass_and_nonpass_grants() -> None:
    # NULL is distinct from all five epistemic states. The verdict is NOT NULL.
    passed = z3.Bool("passed")
    grant = z3.Int("grant")
    null, conjectured, numerical, symbolic, formal, refuted = range(6)
    present = grant != null
    membership = _sql_test(present, z3.Or(grant == numerical, grant == symbolic, grant == formal))
    nonpass_guard = z3.Or(passed, z3.Not(present))
    old = z3.And(z3.Or(z3.Not(passed), membership != FALSE), nonpass_guard)
    fixed = z3.And(old, z3.Implies(passed, present))
    expected = z3.If(passed, z3.And(present, grant != conjectured, grant != refuted), grant == null)
    _assert_gate(z3.And(grant >= null, grant <= refuted), fixed, expected, old)


def test_bridge_endpoint_and_check_shape() -> None:
    # -2 means absent, -1 means wrong JSON type (including JSON null).
    # Lengths, whitespace and digest validity are observations of decoded fields.
    checks = z3.Int("checks")
    lengths = z3.Ints("source_len target_len")
    terms = [z3.If(checks > 0, TRUE, FALSE)]  # CASE ... ELSE FALSE
    required = [checks >= 1]
    for length in lengths:
        padded = z3.Bool(f"{length}_padded")
        digest = z3.Bool(f"{length}_digest")
        terms.append(_sql_test(length != -2, z3.And(
            length > 0, z3.Not(padded), z3.Or(length != 64, digest),
        )))
        label = z3.And(length > 0, length != 64)
        reference = z3.And(length == 64, digest)
        required.append(z3.And(z3.Not(padded), z3.Or(label, reference)))
    # Without IS TRUE, a missing endpoint and otherwise valid fields can pass.
    _assert_gate(
        z3.And(checks >= -2, *[length >= -2 for length in lengths]),
        z3.And([term == TRUE for term in terms]),
        z3.And(required),
        z3.And([term != FALSE for term in terms]),
    )


def test_declared_anomalies_at_promotion() -> None:
    # Model the stored JSONB shape. A quoted integer was coercible under the
    # old NUMERIC cast. The new comparisons retain the JSON string quotes.
    missing, other, quoted, integer = range(4)
    domain, terms, worker, coerced = [], [], [], []
    for field in ("cubic_p", "cubic_q", "mixed_p", "mixed_q", "witten"):
        kind, value = z3.Ints(f"{field}_kind {field}_value")
        domain.append(z3.And(kind >= missing, kind <= integer))
        denominator = field.endswith("_q")
        sql_value = z3.Or(value < 0, value > 0) if denominator else value == 0
        terms.append(_sql_test(kind != missing, z3.And(kind == integer, sql_value)))
        worker.append(z3.And(kind == integer, value != 0 if denominator else value == 0))
        coerced.append(z3.And(z3.Or(kind == integer, kind == quoted), sql_value))
    fixed = z3.And([term == TRUE for term in terms])
    _assert_gate(z3.And(domain), fixed, z3.And(worker), z3.And(coerced))
    # Also require a counterexample if an absent key were allowed to propagate UNKNOWN.
    _assert_gate(z3.And(domain), fixed, z3.And(worker), z3.And([term != FALSE for term in terms]))
