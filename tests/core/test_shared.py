from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from intertwiner import _shared


def test_validate_sha256_hex_accepts_valid_and_rejects_invalid() -> None:
    valid = "a" * 64
    assert _shared.validate_sha256_hex(valid) == valid

    for bad in ["", "A" * 64, "a" * 63, "g" * 64, "../" + "a" * 61]:
        with pytest.raises(ValueError, match="expected 64 lowercase hex chars"):
            _shared.validate_sha256_hex(bad, label="digest")


def test_sanitize_json_and_hash_helpers() -> None:
    payload = {
        "ok": 1.5,
        "nan": float("nan"),
        "inf": float("inf"),
        "nested": [1, (float("-inf"), 2.0)],
    }
    assert _shared.sanitize_json(payload) == {
        "ok": 1.5,
        "nan": None,
        "inf": None,
        "nested": [1, [None, 2.0]],
    }
    for_hash = _shared.sanitize_for_hash(payload)
    assert for_hash["nan"] == "nonfinite:nan"
    assert for_hash["inf"] == "nonfinite:inf"
    assert for_hash["nested"][1][0] == "nonfinite:-inf"

    # stringify_nonfinite keeps the sign/finiteness class as a tagged string (never null)
    # and stays serializable under strict allow_nan=False.
    snf = _shared.stringify_nonfinite(payload)
    assert snf == {
        "ok": 1.5,
        "nan": "nonfinite:nan",
        "inf": "nonfinite:inf",
        "nested": [1, ["nonfinite:-inf", 2.0]],
    }
    assert _shared.sanitize_for_hash(payload) == snf
    _shared.canonical_json_bytes(snf)  # must not raise under allow_nan=False

    with pytest.raises(ValueError, match="Out of range float values"):
        _shared.canonical_json_bytes({"bad": math.nan})

    b1 = _shared.canonical_json_bytes({"b": 2, "a": 1})
    b2 = _shared.canonical_json_bytes({"a": 1, "b": 2})
    assert b1 == b2 == b'{"a":1,"b":2}'

    h1 = _shared.canonical_sha256(payload, prefix=b"v1:")
    h2 = _shared.canonical_sha256(payload, prefix=b"v2:")
    assert len(h1) == 64
    assert h1 != h2

    # Explicit deterministic value types succeed; unsupported objects fail fast
    det_h = _shared.canonical_sha256(
        {"p": Path("/tmp/x"), "f": Fraction(3, 4), "d": Decimal("1.25")}
    )
    assert len(det_h) == 64
    with pytest.raises(TypeError, match="not deterministically JSON-serializable"):
        _shared.canonical_sha256({"bad_set": {1, 2, 3}})


def test_canonical_le_bytes_signed_zero_and_nonfinite() -> None:
    b_pos = _shared.canonical_le_bytes(np.array([0.0], dtype=np.float64), "<f8")
    b_neg = _shared.canonical_le_bytes(np.array([-0.0], dtype=np.float64), "<f8")
    assert b_pos == b_neg

    c_pos = _shared.canonical_le_bytes(np.array([0.0 + 0.0j], dtype=np.complex128), "<c16")
    c_neg = _shared.canonical_le_bytes(np.array([-0.0 - 0.0j], dtype=np.complex128), "<c16")
    assert c_pos == c_neg

    with pytest.raises(ValueError, match="Non-finite array values"):
        _shared.canonical_le_bytes(np.array([complex(float("nan"), 0.0)]), "<c16")


def test_load_json_file_and_atomic_writes(tmp_path: Path) -> None:
    target = tmp_path / "sub" / "data.json"
    _shared.atomic_write_text(target, json.dumps({"x": 42}))
    assert _shared.load_json_file(target) == {"x": 42}

    bin_target = tmp_path / "sub" / "blob.bin"
    _shared.atomic_write_bytes(bin_target, b"\x00\x01\x02")
    assert bin_target.read_bytes() == b"\x00\x01\x02"

    # Interrupted atomic_write_binary must clean up temp file and preserve existing target
    with pytest.raises(RuntimeError, match="boom"):
        with _shared.atomic_write_binary(bin_target, suffix=".part") as fh:
            fh.write(b"partial")
            raise RuntimeError("boom")
    assert bin_target.read_bytes() == b"\x00\x01\x02"
    assert list(bin_target.parent.glob(".tmp_*")) == []


def test_run_sandboxed_subprocess_success_and_timeout() -> None:
    res = _shared.run_sandboxed_subprocess([sys.executable, "-c", "print('hello')"], timeout_sec=5.0)
    assert res.returncode == 0
    assert res.stdout.strip() == "hello"
    assert not res.timed_out

    res_to = _shared.run_sandboxed_subprocess(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        timeout_sec=0.1,
    )
    assert res_to.timed_out is True
    assert res_to.returncode == -1


def test_run_gap_json_script_error_and_success_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(_shared.shutil, "which", lambda _name: None)
    with pytest.raises(FileNotFoundError, match="not found on PATH"):
        _shared.run_gap_json_script(lambda out: out, gap_binary="missing-gap", not_found_hint="Install GAP.")

    monkeypatch.setattr(_shared.shutil, "which", lambda _name: "/usr/bin/fake-gap")

    # Timeout path
    monkeypatch.setattr(
        _shared,
        "run_sandboxed_subprocess",
        lambda _cmd, timeout_sec=30.0: _shared.SubprocessExecutionResult(
            returncode=-1, stdout="out", stderr="err", timed_out=True
        ),
    )
    with pytest.raises(subprocess.TimeoutExpired, match="timed out"):
        _shared.run_gap_json_script(lambda out: f"PrintTo({out!r}, 1);", timeout_sec=1.5)

    # Non-zero exit with custom formatter
    monkeypatch.setattr(
        _shared,
        "run_sandboxed_subprocess",
        lambda _cmd, timeout_sec=30.0: _shared.SubprocessExecutionResult(
            returncode=2, stdout="bad", stderr="fail", timed_out=False
        ),
    )
    with pytest.raises(RuntimeError, match="custom:2"):
        _shared.run_gap_json_script(
            lambda out: f"write {out}",
            error_formatter=lambda r: f"custom:{r.returncode}",
        )

    # Success path writing output JSON (and verifying default -o 2G memory cap)
    captured_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], timeout_sec: float = 30.0) -> _shared.SubprocessExecutionResult:
        captured_cmds.append(list(cmd))
        script_text = Path(cmd[-1]).read_text(encoding="utf-8")
        out_file = Path(script_text.strip())
        out_file.write_text('{"ok": true}', encoding="utf-8")
        return _shared.SubprocessExecutionResult(returncode=0, stdout="", stderr="", timed_out=False)

    monkeypatch.setattr(_shared, "run_sandboxed_subprocess", fake_run)
    script, raw, parsed = _shared.run_gap_json_script(lambda out: out)
    assert script.endswith("result.json")
    assert raw == '{"ok": true}'
    assert parsed == {"ok": True}
    assert "-o" in captured_cmds[-1]
    assert captured_cmds[-1][captured_cmds[-1].index("-o") + 1] == "2G"

    _shared.run_gap_json_script(lambda out: out, max_memory="512M")
    assert captured_cmds[-1][captured_cmds[-1].index("-o") + 1] == "512M"

    _shared.run_gap_json_script(lambda out: out, max_memory=None)
    assert "-o" not in captured_cmds[-1]

    for bad_mem in ["0", "0G", "-2G", "2X", "2G; rm -rf /"]:
        with pytest.raises(ValueError, match="Invalid GAP max_memory"):
            _shared.run_gap_json_script(lambda out: out, max_memory=bad_mem)


def test_ivp_attrs_and_cli_validators() -> None:
    def event_fn(_t: float, y: list[float]) -> float:
        return y[0]

    wrapped: Any = _shared.attach_ivp_event_attrs(event_fn, terminal=False, direction=1)
    assert wrapped is event_fn
    assert wrapped.terminal is False
    assert wrapped.direction == 1

    assert _shared.positive_int("3") == 3
    for bad_int in ["0", "-2"]:
        with pytest.raises(argparse.ArgumentTypeError, match="positive integer"):
            _shared.positive_int(bad_int)

    assert _shared.non_negative_int("0") == 0
    with pytest.raises(argparse.ArgumentTypeError, match="non-negative integer"):
        _shared.non_negative_int("-1")

    assert _shared.positive_float("1.5") == 1.5
    for bad_pfloat in ["0.0", "-1.0", "nan", "inf"]:
        with pytest.raises(argparse.ArgumentTypeError, match="positive float"):
            _shared.positive_float(bad_pfloat)

    assert _shared.non_negative_float("0.0") == 0.0
    assert _shared.non_negative_float("2.5") == 2.5
    for bad_float in ["-0.1", "nan", "inf"]:
        with pytest.raises(argparse.ArgumentTypeError, match="non-negative float"):
            _shared.non_negative_float(bad_float)


def test_cold_interpreter_import_isolation() -> None:
    for mod in (
        "blackboard_ast",
        "off_blackboard_store",
        "rg_gauge_yukawa",
        "rg_gauge_yukawa_blackboard",
        "spin10_yukawa_blackboard",
    ):
        subprocess.run([sys.executable, "-c", f"import intertwiner.{mod}"], check=True)


def test_sandboxed_subprocess_kills_grandchild_group_on_timeout_and_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import time

    pid_file = tmp_path / "grandchild.pid"
    spawn_script = (
        "import pathlib, subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8'); "
        "time.sleep(30)"
    )
    res = _shared.run_sandboxed_subprocess([sys.executable, "-c", spawn_script], timeout_sec=0.5)
    assert res.timed_out is True
    assert res.returncode == -1
    gpid = int(pid_file.read_text(encoding="utf-8").strip())
    # Wait briefly for OS reaping of killed grandchild in process group
    alive = True
    for _ in range(20):
        try:
            os.kill(gpid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            alive = False
            break
    assert alive is False

    # BaseException (e.g., KeyboardInterrupt) must also kill the entire process group
    pid_file2 = tmp_path / "grandchild2.pid"
    spawn_script2 = spawn_script.replace(str(pid_file), str(pid_file2))
    real_popen = subprocess.Popen

    class _AbortingPopen(real_popen):  # type: ignore[misc]
        def communicate(self, input: Any = None, timeout: float | None = None) -> tuple[str, str]:
            for _ in range(40):
                if pid_file2.is_file():
                    break
                time.sleep(0.025)
            raise KeyboardInterrupt("simulated SIGINT")

    monkeypatch.setattr(_shared.subprocess, "Popen", _AbortingPopen)
    with pytest.raises(KeyboardInterrupt, match="simulated SIGINT"):
        _shared.run_sandboxed_subprocess([sys.executable, "-c", spawn_script2], timeout_sec=5.0)
    gpid2 = int(pid_file2.read_text(encoding="utf-8").strip())
    alive2 = True
    for _ in range(20):
        try:
            os.kill(gpid2, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            alive2 = False
            break
    assert alive2 is False


def test_install_shutdown_signal_handlers_cleans_up() -> None:
    import asyncio
    import signal

    async def _exercise() -> tuple[list[int], list[int]]:
        added: list[int] = []
        removed: list[int] = []
        loop = asyncio.get_running_loop()
        orig_add = loop.add_signal_handler
        orig_rem = loop.remove_signal_handler

        def _rec_add(sig: int, cb: Any, *args: Any) -> None:
            added.append(int(sig))
            orig_add(sig, cb, *args)

        def _rec_rem(sig: int) -> bool:
            removed.append(int(sig))
            return orig_rem(sig)

        loop.add_signal_handler = _rec_add  # type: ignore[method-assign]
        loop.remove_signal_handler = _rec_rem  # type: ignore[method-assign]
        try:
            ev = asyncio.Event()
            with _shared.install_shutdown_signal_handlers(ev):
                assert added == [int(signal.SIGINT), int(signal.SIGTERM)]
                assert removed == []
            return added, removed
        finally:
            loop.add_signal_handler = orig_add  # type: ignore[method-assign]
            loop.remove_signal_handler = orig_rem  # type: ignore[method-assign]

    added, removed = asyncio.run(_exercise())
    assert added == [int(signal.SIGINT), int(signal.SIGTERM)]
    assert removed == [int(signal.SIGINT), int(signal.SIGTERM)]


def test_run_sandboxed_subprocess_strips_sensitive_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERTWINER_DSN", "postgresql://u:secret@host/db")
    monkeypatch.setenv("PGPASSWORD", "topsecret")
    monkeypatch.setenv("INTERTWINER_TEST_KEEP", "ok")
    res = _shared.run_sandboxed_subprocess(
        [
            sys.executable,
            "-c",
            "import os, json; print(json.dumps({k: os.environ.get(k) for k in ['INTERTWINER_DSN', 'PGPASSWORD', 'INTERTWINER_TEST_KEEP']}))",
        ],
        timeout_sec=5.0,
    )
    assert res.returncode == 0
    import json

    seen = json.loads(res.stdout.strip())
    assert seen == {"INTERTWINER_DSN": None, "PGPASSWORD": None, "INTERTWINER_TEST_KEEP": "ok"}

    res_explicit = _shared.run_sandboxed_subprocess(
        [
            sys.executable,
            "-c",
            "import os, json; print(json.dumps({k: os.environ.get(k) for k in ['INTERTWINER_DSN', 'API_SECRET', 'SAFE_EXPLICIT']}))",
        ],
        timeout_sec=5.0,
        env={"INTERTWINER_DSN": "postgresql://explicit:pw@h/db", "API_SECRET": "tok", "SAFE_EXPLICIT": "yes"},
    )
    assert res_explicit.returncode == 0
    assert json.loads(res_explicit.stdout.strip()) == {
        "INTERTWINER_DSN": None,
        "API_SECRET": None,
        "SAFE_EXPLICIT": "yes",
    }


def test_build_pg_options_preserves_existing_dsn_options() -> None:
    from intertwiner._shared_pg import _build_pg_options

    uri = "postgresql://user@localhost/db?options=-c%20search_path%3Dpublic"
    assert _build_pg_options(uri, 5000) == "-c search_path=public -c statement_timeout=5000"
    kv = "host=localhost dbname=bb options='-c work_mem=64MB'"
    assert _build_pg_options(kv, 5000) == "-c work_mem=64MB -c statement_timeout=5000"
    assert _build_pg_options("postgresql://user@localhost/db", 5000) == "-c statement_timeout=5000"
