"""Shared internal utilities for strict JSON serialization, hashing, atomic I/O, subprocesses, and CLI validation."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Literal

from intertwiner._shared_pg import (
    get_pg_error_cls,
    open_async_pg_connection,
    open_async_pg_pool,
)

if TYPE_CHECKING:
    import asyncio

    PGError: type[Exception]

__all__ = [
    "PGError",
    "SubprocessExecutionResult",
    "ast_rat_float",
    "atomic_write_binary",
    "atomic_write_bytes",
    "atomic_write_text",
    "attach_ivp_event_attrs",
    "canonical_json_bytes",
    "canonical_le_bytes",
    "canonical_sha256",
    "default_worker_id",
    "get_pg_error_cls",
    "install_shutdown_signal_handlers",
    "load_json_file",
    "non_negative_float",
    "non_negative_int",
    "open_async_pg_connection",
    "open_async_pg_pool",
    "parse_neutrino_ordering_tag",
    "positive_float",
    "positive_int",
    "run_gap_json_script",
    "run_sandboxed_subprocess",
    "sanitize_for_hash",
    "sanitize_json",
    "strict_jsonb",
    "stringify_nonfinite",
    "validate_sha256_hex",
]

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_GAP_MEMORY_RE = re.compile(r"^[1-9]\d*[kKmMgG]?$")


def validate_sha256_hex(value: str, label: str = "sha256") -> str:
    """Validate that `value` is a 64-character lowercase hexadecimal SHA-256 digest."""
    if not isinstance(value, str) or not _SHA256_HEX_RE.match(value):
        raise ValueError(f"Invalid {label}: expected 64 lowercase hex chars, got {value!r}.")
    return value


def __getattr__(name: str) -> Any:
    if name == "PGError":
        return get_pg_error_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@contextlib.contextmanager
def install_shutdown_signal_handlers(stop_event: asyncio.Event) -> Iterator[None]:
    """Register SIGINT/SIGTERM handlers to set `stop_event` and remove them on exit."""
    import asyncio

    loop = asyncio.get_running_loop()
    installed: list[signal.Signals] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
            installed.append(sig)
        except (NotImplementedError, RuntimeError):
            pass
    try:
        yield
    finally:
        for sig in installed:
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.remove_signal_handler(sig)


def sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict RFC 8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return obj


def stringify_nonfinite(obj: Any) -> Any:
    """
    Recursively replace non-finite floats (NaN/Inf) with tagged strings
    (``"nonfinite:nan"`` / ``"nonfinite:inf"`` / ``"nonfinite:-inf"``) so that strict
    RFC 8259 JSON keeps the sign and finiteness class of a diagnostic value instead
    of collapsing it to ``null`` (which destroys the diagnostic magnitude).
    """
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else f"nonfinite:{obj}"
    if isinstance(obj, dict):
        return {k: stringify_nonfinite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [stringify_nonfinite(v) for v in obj]
    return obj


def sanitize_for_hash(obj: Any) -> Any:
    """Recursively replace non-finite floats with tagged strings for collision-free hashing."""
    return stringify_nonfinite(obj)


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize `obj` as canonical ASCII JSON bytes, rejecting NaN/Infinity."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _strict_json_dumps(obj: Any) -> str:
    return json.dumps(obj, allow_nan=False, ensure_ascii=True)


def strict_jsonb(obj: Any, *, sanitize: bool = False, jsonb_cls: Any = None) -> Any:
    """
    Wrap `obj` for PostgreSQL JSONB with strict `allow_nan=False` validation.
    When `sanitize=True`, non-finite floats are replaced with `None` before serialization
    (preventing PostgreSQL `22P02` errors on diagnostic witnesses).
    """
    prepared = sanitize_json(obj) if sanitize else obj
    _strict_json_dumps(prepared)
    wrapper = jsonb_cls
    if wrapper is None:
        from psycopg.types.json import Jsonb as _PgJsonb

        wrapper = _PgJsonb
    try:
        return wrapper(prepared, dumps=_strict_json_dumps)
    except TypeError:
        return wrapper(prepared)


def default_worker_id(prefix: str) -> str:
    """Build a container-safe unique worker identifier (hostname + pid + random suffix)."""
    host = socket.gethostname() or "host"
    return f"{prefix}-{host}-{os.getpid()}-{uuid.uuid4().hex[:8]}"


def _canonical_json_default(obj: Any) -> str:
    """Serialize explicit deterministic value types; reject arbitrary objects."""
    if isinstance(obj, (Path, Fraction, Decimal)):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not deterministically JSON-serializable.")


def canonical_sha256(obj: Any, *, prefix: bytes = b"") -> str:
    """Hash `obj` deterministically as SHA-256 over canonical ASCII JSON."""
    raw = json.dumps(
        sanitize_for_hash(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=_canonical_json_default,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(prefix + raw).hexdigest()


def canonical_le_bytes(arr: Any, dtype: Literal["<f8", "<c16", "<i4", "<i8"] = "<f8") -> bytes:
    """Return contiguous little-endian bytes for `arr`, rejecting NaN/Inf and normalizing -0.0 -> +0.0."""
    import numpy as np

    c = np.ascontiguousarray(arr, dtype=dtype)
    if dtype in ("<f8", "<c16") and not np.all(np.isfinite(c)):
        raise ValueError(
            f"Non-finite array values (NaN/Inf) cannot be content-hashed (dtype={dtype})."
        )
    if dtype == "<f8":
        if np.any(c == 0.0):
            c = c.copy()
            c[c == 0.0] = 0.0
    elif dtype == "<c16":
        re_part = c.real
        im_part = c.imag
        if np.any(re_part == 0.0) or np.any(im_part == 0.0):
            re_c = re_part.copy()
            im_c = im_part.copy()
            re_c[re_c == 0.0] = 0.0
            im_c[im_c == 0.0] = 0.0
            c = np.ascontiguousarray(re_c + 1j * im_c, dtype="<c16")
    return bytes(c.tobytes())


def load_json_file(path: Path | str) -> Any:
    """Read and parse a UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextlib.contextmanager
def atomic_write_binary(dest: Path, *, suffix: str = "") -> Iterator[BinaryIO]:
    """Yield a sibling temp binary handle and atomically replace `dest` on clean exit."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".tmp_{uuid.uuid4().hex}{suffix}"
    try:
        with open(tmp, "wb") as fh:
            yield fh
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_bytes(dest: Path, data: bytes) -> None:
    """Atomically write `data` to `dest` via a sibling temp file and fsync + os.replace."""
    with atomic_write_binary(dest) as fh:
        fh.write(data)


def atomic_write_text(dest: Path, text: str, *, encoding: str = "utf-8") -> None:
    """Atomically write `text` to `dest` via a sibling temp file and fsync + os.replace."""
    atomic_write_bytes(dest, text.encode(encoding))


@dataclass(frozen=True)
class SubprocessExecutionResult:
    """Captured result from a process-group-isolated subprocess invocation."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    """Terminate an isolated subprocess group (falling back to proc.kill if killpg fails)."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except (PermissionError, OSError, AttributeError):
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()


_SENSITIVE_ENV_EXACT = frozenset({"INTERTWINER_DSN", "DATABASE_URL", "PGPASSWORD", "BLACKBOARD_TEST_DSN"})
_SENSITIVE_ENV_SUBSTRS = ("PASSWORD", "_SECRET", "_TOKEN", "_DSN")


def sanitize_subprocess_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a subprocess environment stripped of database credentials and secrets."""
    source = os.environ if env is None else env
    return {
        k: v
        for k, v in source.items()
        if k.upper() not in _SENSITIVE_ENV_EXACT
        and not any(tok in k.upper() for tok in _SENSITIVE_ENV_SUBSTRS)
    }


def run_sandboxed_subprocess(
    cmd: Sequence[str],
    *,
    cwd: str | Path | None = None,
    timeout_sec: float = 30.0,
    env: Mapping[str, str] | None = None,
) -> SubprocessExecutionResult:
    """Run `cmd` in an isolated session and kill its entire process group on timeout/abort."""
    effective_env = sanitize_subprocess_env(None) if env is None else dict(env)
    proc = subprocess.Popen(
        list(cmd),
        cwd=str(cwd) if cwd is not None else None,
        env=effective_env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        return SubprocessExecutionResult(
            returncode=int(proc.returncode),
            stdout=stdout,
            stderr=stderr,
            timed_out=False,
        )
    except subprocess.TimeoutExpired:
        _kill_process_group(proc)
        stdout_t, stderr_t = proc.communicate()
        return SubprocessExecutionResult(
            returncode=-1,
            stdout=stdout_t or "",
            stderr=stderr_t or "",
            timed_out=True,
        )
    except BaseException:
        _kill_process_group(proc)
        with contextlib.suppress(OSError):
            proc.wait(timeout=5.0)
        raise
    finally:
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()


def run_gap_json_script(
    build_script: Callable[[str], str],
    *,
    gap_binary: str = "gap",
    timeout_sec: float = 30.0,
    max_memory: str | None = "2G",
    temp_prefix: str = "gap_run_",
    script_name: str = "script.g",
    out_name: str = "result.json",
    not_found_hint: str = "",
    error_formatter: Callable[[SubprocessExecutionResult], str] | None = None,
) -> tuple[str, str, Any]:
    """Execute a generated GAP batch script in a temp directory and parse its JSON output."""
    if max_memory is not None:
        if not isinstance(max_memory, str) or not _GAP_MEMORY_RE.match(max_memory):
            raise ValueError(
                f"Invalid GAP max_memory {max_memory!r}; expected positive size like '2G' or '512M'."
            )

    resolved_bin = shutil.which(gap_binary)
    if resolved_bin is None:
        hint = f" {not_found_hint}" if not_found_hint else ""
        raise FileNotFoundError(f"GAP executable {gap_binary!r} not found on PATH.{hint}")

    with tempfile.TemporaryDirectory(prefix=temp_prefix) as tmpdir:
        out_path = Path(tmpdir) / out_name
        script_path = Path(tmpdir) / script_name
        script_text = build_script(str(out_path))
        script_path.write_text(script_text, encoding="utf-8")

        cmd = [resolved_bin, "-q", "-b", "--quitonbreak"]
        if max_memory is not None:
            cmd.extend(["-o", max_memory])
        cmd.append(str(script_path))
        res = run_sandboxed_subprocess(cmd, timeout_sec=timeout_sec)
        if res.timed_out:
            raise subprocess.TimeoutExpired(cmd, timeout_sec, output=res.stdout, stderr=res.stderr)
        if res.returncode != 0 or not out_path.exists():
            msg = (
                error_formatter(res)
                if error_formatter is not None
                else (
                    f"GAP exited with code {res.returncode}.\n"
                    f"STDOUT: {res.stdout.strip()}\nSTDERR: {res.stderr.strip()}"
                )
            )
            raise RuntimeError(msg)
        raw_json = out_path.read_text(encoding="utf-8")
        return script_text, raw_json, json.loads(raw_json)


def attach_ivp_event_attrs(
    fn: Callable[..., float], *, terminal: bool = True, direction: int = -1
) -> Callable[..., float]:
    """Attach `terminal` and `direction` attributes expected by scipy.integrate.solve_ivp."""
    target: Any = fn
    target.terminal = terminal
    target.direction = direction
    return fn


def positive_int(value: str) -> int:
    """Argparse type validator for strictly positive integers."""
    iv = int(value)
    if iv <= 0:
        raise argparse.ArgumentTypeError(f"Expected a positive integer (> 0), got {value!r}.")
    return iv


def non_negative_int(value: str) -> int:
    """Argparse type validator for non-negative integers (>= 0)."""
    iv = int(value)
    if iv < 0:
        raise argparse.ArgumentTypeError(f"Expected a non-negative integer (>= 0), got {value!r}.")
    return iv


def positive_float(value: str) -> float:
    """Argparse type validator for finite strictly positive floats (> 0.0)."""
    fv = float(value)
    if not math.isfinite(fv) or fv <= 0.0:
        raise argparse.ArgumentTypeError(f"Expected a finite positive float (> 0.0), got {value!r}.")
    return fv


def non_negative_float(value: str) -> float:
    """Argparse type validator for finite non-negative floats."""
    fv = float(value)
    if not math.isfinite(fv) or fv < 0.0:
        raise argparse.ArgumentTypeError(f"Expected a finite non-negative float (>= 0.0), got {value!r}.")
    return fv


def ast_rat_float(sym_dict: Any, *keys: str) -> float | None:
    """Decode a canonical ExprAST rational/numeric entry from a symbol_dictionary safely."""
    if not isinstance(sym_dict, Mapping):
        return None
    for key in keys:
        entry = sym_dict.get(key)
        if entry is None or isinstance(entry, bool):
            continue
        if isinstance(entry, (int, float)):
            fv = float(entry)
            if math.isfinite(fv):
                return fv
            continue
        if hasattr(entry, "model_dump"):
            entry = entry.model_dump()
        if isinstance(entry, Mapping):
            op, val = entry.get("op"), entry.get("value")
            if op == "rat" and isinstance(val, Mapping) and val.get("p") is not None and val.get("q"):
                try:
                    fv = float(Fraction(int(val["p"]), int(val["q"])))
                except (OverflowError, ZeroDivisionError, ValueError, TypeError):
                    continue
                if math.isfinite(fv):
                    return fv
            elif op in {"int", "float"} and isinstance(val, (int, float)) and not isinstance(val, bool):
                fv = float(val)
                if math.isfinite(fv):
                    return fv
    return None


def parse_neutrino_ordering_tag(tag: str) -> Literal["NO", "IO"]:
    """Infer 'NO' vs 'IO' from a model_version / ood_regime_tag / config_label string."""
    tokens = {t.upper() for t in str(tag).replace("|", "_").replace("-", "_").split("_") if t}
    return "IO" if "IO" in tokens else "NO"
