"""Positive / negative fixtures for the repository physics lint rules (``tools.physics_lint``)."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest
from tools.physics_lint import (
    ALLOWLIST,
    AllowEntry,
    Finding,
    ScanReport,
    apply_allowlist,
    check_python_source,
    check_sql_source,
    scan_repository,
)
from tools.physics_lint.__main__ import _render_text, main


def _py(src: str) -> list[Finding]:
    return check_python_source(textwrap.dedent(src), "m.py")


# ----------------------------------------------------------------------------- PL001


def test_pl001_flags_nullspace_rows_without_conj() -> None:
    src = """
    import numpy as np
    def kernel(A, r):
        _, s, Vh = np.linalg.svd(A)
        rows = Vh[r:]
        cols = Vh.T[:, r:]
        block = Vh[r:, :2]
        return rows, cols, block
    """
    assert _py(src) == [
        Finding("PL001", "m.py", 5, "kernel", "Vh"),
        Finding("PL001", "m.py", 6, "kernel", "Vh"),
        Finding("PL001", "m.py", 7, "kernel", "Vh"),
    ]


def test_pl001_accepts_conjugated_nullspace_and_non_tail_slices() -> None:
    src = """
    import numpy as np
    def kernel(A, r):
        _, s, Vh = np.linalg.svd(A)
        a = Vh[r:].conj()
        b = np.conj(Vh[r:])
        c = Vh[r:].mH
        d = Vh[:r]
        e = Vh[0]
        f = Vh.conj().T[:, r:]
        return a, b, c, d, e, f
    """
    assert _py(src) == []


def test_pl001_is_scoped_per_function() -> None:
    src = """
    import numpy as np
    def outer(A, r):
        _, s, Vh = np.linalg.svd(A)
        def inner(Vh):
            return Vh[r:]
        return inner(Vh)
    def other(Vh, r):
        return Vh[r:]
    """
    assert _py(src) == []


# ----------------------------------------------------------------------------- PL002


def test_pl002_flags_left_vectors_with_discarded_vh() -> None:
    src = """
    import torch
    def mixing(M_nu):
        U, s, _ = torch.linalg.svd(M_nu)
        return U
    """
    assert _py(src) == [Finding("PL002", "m.py", 4, "mixing", "M_nu")]


def test_pl002_accepts_full_or_values_only_svd() -> None:
    src = """
    import numpy as np
    def ok(M):
        U, s, Vh = np.linalg.svd(M)
        _, s2, _ = np.linalg.svd(M)
        s3 = np.linalg.svd(M, compute_uv=False)
        return U, s, Vh, s2, s3
    """
    assert _py(src) == []


# ----------------------------------------------------------------------------- PL003 / PL005


def test_pl003_flags_explicit_inverses() -> None:
    src = """
    import numpy as np, scipy.linalg, torch
    class Solver:
        def step(self, A, B):
            x = np.linalg.inv(A) @ B
            y = scipy.linalg.inv(B)
            z = torch.inverse(A)
            return x, y, z
    """
    assert _py(src) == [
        Finding("PL003", "m.py", 5, "Solver.step", "A"),
        Finding("PL003", "m.py", 6, "Solver.step", "B"),
        Finding("PL003", "m.py", 7, "Solver.step", "A"),
    ]


def test_pl003_accepts_solve_and_pinv() -> None:
    assert _py("import numpy as np\nx = np.linalg.solve(A, b)\ny = np.linalg.pinv(A)\n") == []


def test_pl005_requires_literal_weights_only_true() -> None:
    src = """
    import torch
    a = torch.load(p)
    b = torch.load(p, weights_only=False)
    c = torch.load(p, weights_only=flag)
    d = torch.load(p, map_location="cpu", weights_only=True)
    """
    assert _py(src) == [
        Finding("PL005", "m.py", 3, "<module>", "torch.load"),
        Finding("PL005", "m.py", 4, "<module>", "torch.load"),
        Finding("PL005", "m.py", 5, "<module>", "torch.load"),
    ]


# ----------------------------------------------------------------------------- PL004 (SQL)


def test_pl004_flags_fail_open_coalesce_predicates() -> None:
    sql = textwrap.dedent(
        """
        CHECK (COALESCE((payload->>'p')::NUMERIC, 0) = 0)
        -- COALESCE(x, 0) = 0 inside a comment is ignored
        AND coalesce(f(a, b), 1) <> 0
        AND COALESCE(y, 2.5) != 2.5
        """
    )
    assert check_sql_source(sql, "s.sql") == [
        Finding("PL004", "s.sql", 2, "<sql>", "(payload->>'p')::NUMERIC"),
        Finding("PL004", "s.sql", 4, "<sql>", "f(a, b)"),
    ]


def test_pl004_accepts_fail_closed_and_non_numeric_defaults() -> None:
    sql = textwrap.dedent(
        """
        CHECK (COALESCE((payload->>'p')::NUMERIC, 1) = 0
           AND COALESCE((payload->>'q')::NUMERIC, 0) <> 0
           AND COALESCE(x, 0) = 10
           AND COALESCE(name, 'a,b') = 'a,b')
        v := COALESCE(w->>'violation', 'VERIFICATION_FAILED');
        """
    )
    assert check_sql_source(sql, "s.sql") == []


# ----------------------------------------------------------------------------- allow-list & CLI


def test_apply_allowlist_splits_and_reports_stale_and_invalid() -> None:
    hit = Finding("PL003", "a.py", 3, "f", "A")
    miss = Finding("PL003", "b.py", 9, "g", "B")
    good = AllowEntry("PL003", "a.py", "f", "A", "verified non-degenerate 2x2 Gram matrix")
    stale = AllowEntry("PL001", "c.py", "h", "Vh", "real input matrix, conj is identity")
    short = AllowEntry("PL003", "b.py", "g", "B", "ok")
    report = apply_allowlist([miss, hit], [good, stale, short])
    assert report == ScanReport(
        violations=(miss,), allowed=(hit,), stale_entries=(stale,), invalid_entries=(short,)
    )
    assert report.ok is False


def test_exception_covers_only_one_occurrence_even_on_the_same_line() -> None:
    entry = AllowEntry("PL002", "m.py", "seed", "M", "Takagi seed followed by phase alignment")
    src = "def seed(M):\n    U, s, _ = torch.linalg.svd(M)\n"
    hit = Finding("PL002", "m.py", 2, "seed", "M")
    assert apply_allowlist(_py(src), [entry]) == ScanReport((), (hit,), (), ())
    repeated = src.rstrip() + "; V, t, _ = torch.linalg.svd(M)\n"
    assert apply_allowlist(_py(repeated), [entry]) == ScanReport((hit,), (hit,), (), ())
    later = Finding("PL002", "m.py", 5, "seed", "M")
    assert apply_allowlist([later, hit], [entry]) == ScanReport((later,), (hit,), (), ())


@pytest.mark.parametrize("reason", ["Another sufficiently long justification", "short"])
def test_duplicate_keys_invalidate_every_copy(reason: str) -> None:
    hit = Finding("PL003", "a.py", 3, "f", "A")
    good = AllowEntry("PL003", "a.py", "f", "A", "verified non-degenerate 2x2 Gram matrix")
    duplicate = AllowEntry("PL003", "a.py", "f", "A", reason)
    entries = (good, duplicate)
    assert apply_allowlist([hit], entries) == ScanReport((hit,), (), (), entries)
    assert apply_allowlist([], entries) == ScanReport((), (), (), entries)
    assert apply_allowlist([hit], [good, good]) == ScanReport((hit,), (), (), (good, good))
    report = apply_allowlist([hit], entries)
    assert not report.ok
    assert _render_text(report).splitlines()[1:] == [
        f"INVALID allow-list entry (duplicate key, 2 entries): {good.key}",
        "physics-lint: 1 violation(s), 0 allow-listed, 0 stale, 2 invalid",
    ]


def _make_repo(tmp_path: Path, body: str) -> Path:
    pkg = tmp_path / "src" / "intertwiner"
    pkg.mkdir(parents=True)
    (pkg / "mod.py").write_text(textwrap.dedent(body), encoding="utf-8")
    (pkg / "sql").mkdir()
    (pkg / "sql" / "s.sql").write_text("CHECK (COALESCE(x, 0) = 0);\n", encoding="utf-8")
    return tmp_path


def test_scan_repository_on_synthetic_tree(tmp_path: Path) -> None:
    root = _make_repo(tmp_path, "import numpy as np\ny = np.linalg.inv(A)\n")
    report = scan_repository(root, allowlist=())
    assert report.violations == (
        Finding("PL003", "src/intertwiner/mod.py", 2, "<module>", "A"),
        Finding("PL004", "src/intertwiner/sql/s.sql", 1, "<sql>", "x"),
    )


def test_cli_json_output_and_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = _make_repo(tmp_path, "import torch\nm = torch.load(p)\n")
    assert main(["--root", str(root), "--json", "--no-allowlist"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "violations": [
            {"rule_id": "PL004", "path": "src/intertwiner/sql/s.sql", "line": 1, "scope": "<sql>",
             "detail": "x", "message": Finding("PL004", "", 0, "", "").message},
            {"rule_id": "PL005", "path": "src/intertwiner/mod.py", "line": 2, "scope": "<module>",
             "detail": "torch.load", "message": Finding("PL005", "", 0, "", "").message},
        ],
        "allowed_count": 0,
        "stale_entries": [],
        "invalid_entries": [],
    }


def test_cli_text_output_on_clean_tree(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path
    (root / "src" / "intertwiner").mkdir(parents=True)
    assert main(["--root", str(root), "--no-allowlist"]) == 0
    assert capsys.readouterr().out == (
        "physics-lint: 0 violation(s), 0 allow-listed, 0 stale, 0 invalid\n"
    )


def test_cli_text_output_reports_stale_default_allowlist(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _make_repo(tmp_path, "x = 1\n")
    assert main(["--root", str(root)]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"src/intertwiner/sql/s.sql:1: PL004 [<sql>] x -- {Finding('PL004', '', 0, '', '').message}"
    assert lines[1:-1] == [f"STALE allow-list entry: {e.key}" for e in ALLOWLIST]
    assert lines[-1] == (
        f"physics-lint: 1 violation(s), 0 allow-listed, {len(ALLOWLIST)} stale, 0 invalid"
    )
