from __future__ import annotations

from pathlib import Path

import pytest

from intertwiner._shared import SubprocessExecutionResult
from intertwiner.lean4_verifier_plugin import lake_reporting, lake_verify


def test_bundled_kernel_labels_and_explicit_evidence() -> None:
    output = """Lean default kernel accepts the solution
Running Lean paranoid kernel on solution
Lean paranoid kernel accepts the solution
Running lean4lean kernel on solution
nanoda kernel rejected the solution
Error while interacting with con-leche kernel
notcon-ron kernel accepts the solution
Downloading con-ron
"""
    assert lake_reporting._parse_paranoid_checkers(output, overall_ok=True) == {
        "leanchecker-paranoid": "PASS",
        "lean4lean": "OBSERVED",
        "nanoda": "FAIL",
        "con-leche": "FAIL",
        "con-ron": "NOT_OBSERVED",
    }
    unrelated = "Lean default kernel accepts the solution\nFound leanchecker-paranoid"
    statuses = lake_reporting._parse_paranoid_checkers(unrelated, overall_ok=True)
    assert statuses["leanchecker-paranoid"] == "NOT_OBSERVED"


def test_replay_timeout_preserves_completed_and_started_kernels(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stdout = "Lean paranoid kernel accepts the solution\n" + "x" * 3000
    proc = SubprocessExecutionResult(-1, stdout, "Running nanoda kernel on solution\n", True)
    monkeypatch.setattr(lake_verify, "run_sandboxed_subprocess", lambda *a, **kw: proc)
    ticks = iter([1_000_000, 4_250_000])
    monkeypatch.setattr(lake_reporting, "perf_counter_ns", lambda: next(ticks))
    result = lake_verify._run_gate4_paranoid("lake", tmp_path, allow_no_sandbox=False, timeout_sec=1)
    assert result["ok"] is False
    assert result["status"] == "TIMEOUT"
    assert result["elapsed_ms"] == 3.25
    assert result["stdout_tail"] == "x" * 2048
    assert result["stderr_tail"] == proc.stderr
    assert result["checkers"] == {
        "leanchecker-paranoid": "PASS",
        "lean4lean": "NOT_OBSERVED",
        "nanoda": "OBSERVED",
        "con-leche": "NOT_OBSERVED",
        "con-ron": "NOT_OBSERVED",
    }


def test_build_timeout_withholds_credentials_before_truncation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    proc = SubprocessExecutionResult(
        -1, "password = '" + "s" * 3000 + "'", "postgresql://user:secret@localhost/db", True
    )
    monkeypatch.setattr(lake_verify, "run_sandboxed_subprocess", lambda *a, **kw: proc)
    result = lake_verify._run_gate2_build("lake", tmp_path, timeout_sec=2)
    assert result["ok"] is False
    assert result["status"] == "TIMEOUT"
    assert result["stdout_tail"] == result["stderr_tail"] == "[redacted]"


@pytest.mark.parametrize("build_timeout", [True, False])
def test_independent_audit_timeouts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, build_timeout: bool
) -> None:
    (tmp_path / "Audit").mkdir()
    (tmp_path / "Audit" / "PublicationAudit.lean").touch()
    (tmp_path / "AuditAxioms.lean").touch()
    calls = [] if build_timeout else [SubprocessExecutionResult(0, "", "", False)]
    calls.extend([
        SubprocessExecutionResult(-1, "partial", "", True),
        SubprocessExecutionResult(-1, "", "partial crosscheck", True),
    ])
    monkeypatch.setattr(lake_verify, "run_sandboxed_subprocess", lambda *a, **kw: calls.pop(0))
    report = lake_verify._run_gate3_audit(
        "lake", tmp_path, strict_guards=True, timeout_sec=2, expected_theorems=None, lib_name="Proofs"
    )
    assert report["ok"] is False
    assert report["native_audit"]["status"] == "TIMEOUT"
    assert report["native_audit"]["stdout_tail"] == "partial"
    assert report["axiom_print_timeout"] == {
        "status": "TIMEOUT", "stdout_tail": "", "stderr_tail": "partial crosscheck"
    }
