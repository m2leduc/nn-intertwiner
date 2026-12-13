from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from intertwiner._shared import atomic_write_text, run_sandboxed_subprocess

from .prelude import LEAN4_CORE_PRELUDE
from .security import STRICT_LEAN_CLI_FLAGS, STRICT_LEAN_OPTIONS_HEADER

logger = logging.getLogger(__name__)

_HEARTBEAT_TOKENS = (
    "maximum number of heartbeats",
    "(deterministic) timeout",
    "deterministic timeout",
)

_RESOURCE_TOKENS = (
    "maximum recursion depth",
    "deep recursion was detected",
    "out of memory",
    "std::bad_alloc",
    "memory allocation failed",
    "stack overflow",
)


def classify_lean_resource_exhaustion(
    *,
    returncode: int,
    stdout: str,
    stderr: str,
    diagnostics: Sequence[dict[str, Any]],
    forbidden_axioms_found: dict[str, list[str]],
) -> tuple[Literal["TIMEOUT", "UNDECIDED"], str, str] | None:
    """
    Detect Lean 4 deterministic resource exhaustion (heartbeats, recursion depth,
    OOM/SIGKILL) so valid artifacts are never permanently REFUTED as FAIL.

    Returns (verdict, violation_code, matched_reason) or None if the failure is
    a genuine mathematical/proof rejection (or forbidden axiom violation).
    """
    diag_text = "\n".join(str(d.get("message", "")) for d in diagnostics)
    err_diag_text = "\n".join(
        str(d.get("message", "")) for d in diagnostics if d.get("severity") == "error"
    ).lower()
    combined = f"{diag_text}\n{stdout}\n{stderr}".lower()

    # Genuine untrusted axioms (e.g. Lean.ofReduceBool, custom axioms, or explicit sorry) must FAIL.
    # Only allow resource-exhaustion classification when returncode != 0, the sole reported axiom
    # is compiler-synthesized `sorryAx`, AND a structured Lean error diagnostic reports exhaustion.
    if forbidden_axioms_found:
        all_axioms = {ax for axs in forbidden_axioms_found.values() for ax in axs}
        has_err_exhaust = any(tok in err_diag_text for tok in (*_HEARTBEAT_TOKENS, *_RESOURCE_TOKENS))
        if returncode == 0 or not all_axioms.issubset({"sorryAx"}) or not has_err_exhaust:
            return None

    for tok in _HEARTBEAT_TOKENS:
        if tok in combined:
            return ("TIMEOUT", "LEAN4_HEARTBEAT_TIMEOUT", tok)

    for tok in _RESOURCE_TOKENS:
        if tok in combined:
            return ("UNDECIDED", "LEAN4_RESOURCE_EXHAUSTED", tok)

    if returncode in (-9, 137):
        return ("UNDECIDED", "LEAN4_RESOURCE_EXHAUSTED", f"killed_signal_rc_{returncode}")

    return None


def _get_lean_version_tag(lean_exe: str) -> str:
    res = run_sandboxed_subprocess([lean_exe, "--version"], timeout_sec=10.0)
    if res.returncode == 0 and res.stdout.strip():
        return res.stdout.strip().splitlines()[0]
    return lean_exe


def _ensure_olean_module(
    *,
    lean_exe: str,
    cache_root: Path,
    module_name: str,
    source_text: str,
    extra_lean_path: Path | None = None,
    timeout_sec: float = 60.0,
) -> Path | None:
    """Compile `PhysicsBlackboard.<module_name>` into a cached `.olean` file."""
    pkg_dir = cache_root / "PhysicsBlackboard"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    lean_path = pkg_dir / f"{module_name}.lean"
    olean_path = pkg_dir / f"{module_name}.olean"
    if olean_path.is_file() and lean_path.is_file():
        return olean_path

    # Write source atomically and compile to a sibling temp .olean, then fsync + os.replace
    tmp_olean = pkg_dir / f".{module_name}_{uuid.uuid4().hex}.olean"
    try:
        atomic_write_text(lean_path, source_text)
        env = dict(os.environ)
        if extra_lean_path is not None:
            prev = env.get("LEAN_PATH", "")
            env["LEAN_PATH"] = f"{extra_lean_path}{os.pathsep}{prev}" if prev else str(extra_lean_path)
        res = run_sandboxed_subprocess(
            [lean_exe, *STRICT_LEAN_CLI_FLAGS, f"--root={cache_root}", "-o", str(tmp_olean), str(lean_path)],
            cwd=cache_root,
            timeout_sec=timeout_sec,
            env=env,
        )
        if res.timed_out or res.returncode != 0 or not tmp_olean.is_file():
            logger.debug(
                "Lean 4 prelude .olean precompilation for %s failed (rc=%s): %s",
                module_name,
                res.returncode,
                (res.stderr or res.stdout)[:300],
            )
            tmp_olean.unlink(missing_ok=True)
            return None
        with open(tmp_olean, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp_olean, olean_path)
        return olean_path
    except OSError as exc:
        logger.debug("Lean 4 prelude .olean cache I/O error: %s", exc)
        tmp_olean.unlink(missing_ok=True)
        return None
    except BaseException:
        tmp_olean.unlink(missing_ok=True)
        raise


_PRELUDE_SPLIT_MARKER = "\nopen PhysicsBlackboard\n"


def prepare_cached_lean_source(
    lean_source: str,
    *,
    lean_exe: str,
    cache_base_dir: Path | None = None,
    timeout_sec: float = 60.0,
) -> tuple[str, Path | None]:
    """
    If `lean_source` begins with `LEAN4_CORE_PRELUDE` (optionally followed by
    a conservation prelude before `open PhysicsBlackboard`), precompile the
    prelude into cached `.olean` module(s) and return `(rewritten_source, cache_root)`
    so `lean` imports the precompiled `.olean` via `LEAN_PATH` instead of
    re-elaborating all prelude theorems on every verification.

    Falls back cleanly to `(lean_source, None)` if caching fails or the source
    does not match the standard prelude layout.
    """
    if not lean_source.startswith(LEAN4_CORE_PRELUDE):
        return lean_source, None

    remainder = lean_source[len(LEAN4_CORE_PRELUDE) :]
    split_idx = remainder.find(_PRELUDE_SPLIT_MARKER)
    if split_idx < 0:
        return lean_source, None

    extra_prelude = remainder[:split_idx].strip()
    obligations_body = remainder[split_idx:]

    ver_tag = _get_lean_version_tag(lean_exe)
    flags_tag = " ".join(STRICT_LEAN_CLI_FLAGS)
    core_key = hashlib.sha256(f"{ver_tag}\n{flags_tag}\n{LEAN4_CORE_PRELUDE}".encode()).hexdigest()[:24]
    base_dir = cache_base_dir or (Path(tempfile.gettempdir()) / "intertwiner_lean4_olean_cache")
    core_root = base_dir / f"core_{core_key}"

    core_olean = _ensure_olean_module(
        lean_exe=lean_exe,
        cache_root=core_root,
        module_name="Core",
        source_text=LEAN4_CORE_PRELUDE,
        timeout_sec=timeout_sec,
    )
    if core_olean is None:
        return lean_source, None

    if not extra_prelude:
        return "import PhysicsBlackboard.Core\n" + STRICT_LEAN_OPTIONS_HEADER + obligations_body, core_root

    ext_key = hashlib.sha256(f"{core_key}\n{extra_prelude}".encode()).hexdigest()[:24]
    ext_mod = f"Ext_{ext_key[:12]}"
    ext_source = f"import PhysicsBlackboard.Core\n\n{STRICT_LEAN_OPTIONS_HEADER}\n{extra_prelude}\n"
    ext_olean = _ensure_olean_module(
        lean_exe=lean_exe,
        cache_root=core_root,
        module_name=ext_mod,
        source_text=ext_source,
        extra_lean_path=core_root,
        timeout_sec=timeout_sec,
    )
    if ext_olean is None:
        return (
            "import PhysicsBlackboard.Core\n"
            + STRICT_LEAN_OPTIONS_HEADER
            + "\n"
            + extra_prelude
            + "\n"
            + obligations_body,
            core_root,
        )

    return (
        f"import PhysicsBlackboard.{ext_mod}\n" + STRICT_LEAN_OPTIONS_HEADER + obligations_body,
        core_root,
    )
