from __future__ import annotations

import re
from pathlib import Path
from typing import Any

# =============================================================================
# Canonical Lean 4 Toolchain, Strict Options & Approved Resource Overrides
# =============================================================================

LEAN_TOOLCHAIN = "leanprover/lean4:v4.35.0"

# Approved overrides (Decision D1): required for large sparse CSR d^2 = 0
# (e.g. 128x64 torus complexes) and Lie-table Jacobi reflection `by decide` runs.
APPROVED_MAX_HEARTBEATS = 1_000_000
APPROVED_MAX_REC_DEPTH = 8_192

STRICT_LEAN_CLI_FLAGS: tuple[str, ...] = (
    "-DautoImplicit=false",
    "-DrelaxedAutoImplicit=false",
    "-Dlinter.unusedVariables=true",
    "-DwarningAsError=true",
)

STRICT_LEAN_OPTIONS_HEADER = (
    "set_option autoImplicit false\n"
    "set_option relaxedAutoImplicit false\n"
    "set_option linter.unusedVariables true\n"
)

APPROVED_LIMITS_HEADER = (
    "-- Approved limits (D1): large sparse CSR boundary (d^2 = 0) and Lie Jacobi reflection `decide` runs\n"
    f"set_option maxRecDepth {APPROVED_MAX_REC_DEPTH}\n"
    f"set_option maxHeartbeats {APPROVED_MAX_HEARTBEATS}\n"
)

APPROVED_LIMITS_SCOPED_PREFIX = (
    "-- Approved limits (D1): large sparse CSR boundary (d^2 = 0) and Lie Jacobi reflection `decide` runs\n"
    f"set_option maxRecDepth {APPROVED_MAX_REC_DEPTH} in\n"
    f"set_option maxHeartbeats {APPROVED_MAX_HEARTBEATS} in\n"
)

# =============================================================================
# Strict Metadata & Header Field Validators (Anti-Injection)
# =============================================================================

_CANONICAL_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_ARTIFACT_KIND_RE = re.compile(r"^[A-Z0-9_]{1,64}$")
_HEADER_FIELD_RE = re.compile(r"^[A-Za-z0-9_.:/+-]{1,128}$")
_TOOLCHAIN_RE = re.compile(r"^[A-Za-z0-9_.:/@+-]{1,128}$")


def validate_canonical_hash(value: str) -> str:
    """Validate a 64-char lowercase hex canonical hash before interpolating into Lean files."""
    if not isinstance(value, str) or not _CANONICAL_HASH_RE.fullmatch(value):
        raise ValueError(
            f"Invalid canonical_hash for Lean export: expected 64 lowercase hex chars, got {value!r}."
        )
    return value


def validate_artifact_kind(value: str) -> str:
    """Validate an artifact_kind token before interpolating into Lean filenames/headers."""
    if not isinstance(value, str) or not _ARTIFACT_KIND_RE.fullmatch(value):
        raise ValueError(
            f"Invalid artifact_kind for Lean export: expected [A-Z0-9_]{{1,64}}, got {value!r}."
        )
    return value


def validate_lean_header_field(value: str, field_name: str) -> str:
    """
    Strictly validate free-text metadata (e.g. ood_regime_tag, producer_module)
    before interpolating into generated Lean comments to prevent newline/code injection.
    """
    if not isinstance(value, str) or not _HEADER_FIELD_RE.fullmatch(value):
        raise ValueError(
            f"Invalid Lean header field {field_name!r}: must match {_HEADER_FIELD_RE.pattern!r} "
            f"(no newlines, whitespace, quotes, or control characters), got {value!r}."
        )
    return value


def validate_lean_toolchain(value: str) -> str:
    """Validate a lean-toolchain specifier (single line, no control chars or whitespace)."""
    if not isinstance(value, str) or not _TOOLCHAIN_RE.fullmatch(value):
        raise ValueError(
            f"Invalid Lean toolchain specifier: must match {_TOOLCHAIN_RE.pattern!r}, got {value!r}."
        )
    return value


# =============================================================================
# Hardened Lakefile Template
# =============================================================================


def render_lakefile_toml(
    *,
    package_name: str = "intertwiner_proofs",
    lib_name: str = "IntertwinerProofs",
    include_auditor: bool = True,
) -> str:
    """Render a hardened lakefile.toml with strict [leanOptions] and isolated auditor exe."""
    lines = [
        f'name = "{package_name}"',
        'version = "0.1.0"',
        f'defaultTargets = ["{lib_name}"]',
        "",
        "[leanOptions]",
        "autoImplicit = false",
        "relaxedAutoImplicit = false",
        "linter.unusedVariables = true",
        "warningAsError = true",
        "",
        "[[lean_lib]]",
        f'name = "{lib_name}"',
    ]
    if include_auditor:
        lines.extend([
            "",
            "# Out-of-process publication auditor (imports `Lean` without polluting proof .oleans)",
            "[[lean_exe]]",
            'name = "publication_audit"',
            'root = "Audit.PublicationAudit"',
            "supportInterpreter = true",
        ])
    return "\n".join(lines) + "\n"


# =============================================================================
# Gate 1: Comment- and String-Stripped Static Source Scanner & Umbrella Sync
# =============================================================================

_FORBIDDEN_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("sorry", re.compile(r"\bsorry\b"), "Unsound proof placeholder `sorry` is forbidden."),
    ("sorryAx", re.compile(r"\bsorryAx\b"), "Explicit reference to `sorryAx` is forbidden."),
    ("admit", re.compile(r"\badmit\b"), "Unsound tactic `admit` is forbidden."),
    ("native_decide", re.compile(r"\bnative_decide\b"), "`native_decide` bypasses the Lean kernel."),
    ("unsafe", re.compile(r"\bunsafe\b"), "`unsafe` declarations are forbidden."),
    ("implemented_by", re.compile(r"\bimplemented_by\b"), "`implemented_by` overrides are forbidden."),
    ("extern", re.compile(r"\bextern\b"), "`extern` FFI declarations are forbidden."),
    ("axiom", re.compile(r"\baxiom\b"), "Custom `axiom` declarations are forbidden."),
    ("Lean.trustCompiler", re.compile(r"\bLean\.trustCompiler\b"), "`Lean.trustCompiler` is forbidden."),
    ("Lean.ofReduceBool", re.compile(r"\bLean\.ofReduceBool\b"), "`Lean.ofReduceBool` is forbidden."),
    ("Lean.ofReduceNat", re.compile(r"\bLean\.ofReduceNat\b"), "`Lean.ofReduceNat` is forbidden."),
    ("#eval", re.compile(r"#eval\b"), "`#eval` execution in proof modules is forbidden."),
)

_SET_LIMIT_RE = re.compile(r"\bset_option\s+(maxHeartbeats|maxRecDepth)\s+([^\s]+)(?:\s+(in)\b)?")
_WEAKEN_STRICT_RE = re.compile(
    r"\bset_option\s+(autoImplicit\s+true|relaxedAutoImplicit\s+true|"
    r"linter\.unusedVariables\s+false|linter\.all\s+false|warningAsError\s+false)\b"
)
_IMPORT_RE = re.compile(r"^\s*import\s+([A-Za-z0-9_.]+)\s*$")


def strip_lean_comments_and_strings(source: str) -> str:
    """
    Strip nested `/- ... -/` block comments, `-- ...` line comments, plain/raw
    string literals (`"..."`, `r#"..."#`), and character literals from Lean 4 source
    while preserving exact line numbers and keeping `{expr}` holes inside `s!"..."`
    interpolated strings visible to the static scanner.
    """
    out: list[str] = []
    n = len(source)
    i = 0
    block_depth = 0
    in_line_comment = False
    in_string = False
    in_interp_string = False
    interp_brace_stack: list[int] = []
    raw_hashes = 0
    in_char = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            else:
                out.append(" ")
            i += 1
            continue

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        if raw_hashes > 0:
            if ch == '"' and source[i + 1 : i + 1 + raw_hashes] == "#" * raw_hashes:
                out.append(" " * (1 + raw_hashes))
                i += 1 + raw_hashes
                raw_hashes = 0
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                out.append("  " if nxt != "\n" else " \n")
                i += 2
            elif in_interp_string and ch == "{":
                in_string = False
                interp_brace_stack.append(1)
                out.append(" ")
                i += 1
            elif ch == '"':
                in_string = False
                in_interp_string = False
                out.append(" ")
                i += 1
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        if in_char:
            if ch == "\\" and i + 1 < n:
                out.append("  " if nxt != "\n" else " \n")
                i += 2
            elif ch == "'":
                in_char = False
                out.append(" ")
                i += 1
            elif ch == "\n":
                in_char = False
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line_comment = True
            out.append("  ")
            i += 2
            continue
        if ch == "/" and nxt == "-":
            block_depth = 1
            out.append("  ")
            i += 2
            continue
        if interp_brace_stack:
            if ch == "{":
                interp_brace_stack[-1] += 1
            elif ch == "}":
                interp_brace_stack[-1] -= 1
                if interp_brace_stack[-1] == 0:
                    interp_brace_stack.pop()
                    in_string = True
                    out.append(" ")
                    i += 1
                    continue
        if ch == "r" and nxt == "#":
            j = i + 1
            while j < n and source[j] == "#":
                j += 1
            if j < n and source[j] == '"':
                raw_hashes = j - (i + 1)
                out.append(" " * (j + 1 - i))
                i = j + 1
                continue
        if ch == "s" and nxt == "!" and i + 2 < n and source[i + 2] == '"':
            in_string = True
            in_interp_string = True
            out.append("   ")
            i += 3
            continue
        if ch == '"':
            in_string = True
            in_interp_string = False
            out.append(" ")
            i += 1
            continue
        if ch == "'":
            # Distinguish char literals like `'a'` or `'\n'` from Lean identifier primes like `x'`
            prev = source[i - 1] if i > 0 else ""
            if not (prev.isalnum() or prev in {"_", "'", ")"}):
                if i + 2 < n and (source[i + 2] == "'" or (nxt == "\\" and i + 3 < n and source[i + 3] == "'")):
                    in_char = True
                    out.append(" ")
                    i += 1
                    continue

        out.append(ch)
        i += 1

    return "".join(out)


def scan_lean_source_static(
    source: str,
    *,
    allow_approved_limits: bool = True,
    file_label: str = "<memory>",
) -> list[dict[str, Any]]:
    """
    Gate 1 static scan over comment/string-stripped Lean 4 source.
    Returns a list of violation dicts (empty list means clean).
    """
    stripped = strip_lean_comments_and_strings(source)
    violations: list[dict[str, Any]] = []
    approved_limits = {
        "maxHeartbeats": str(APPROVED_MAX_HEARTBEATS),
        "maxRecDepth": str(APPROVED_MAX_REC_DEPTH),
    }

    for lineno, line in enumerate(stripped.splitlines(), start=1):
        for tok, pat, reason in _FORBIDDEN_TOKEN_PATTERNS:
            if pat.search(line):
                violations.append({
                    "file": file_label,
                    "line": lineno,
                    "token": tok,
                    "reason": reason,
                })

    for m in _SET_LIMIT_RE.finditer(stripped):
        opt_name, opt_val, scoped_in = m.group(1), m.group(2), m.group(3)
        if not allow_approved_limits or approved_limits.get(opt_name) != opt_val or scoped_in != "in":
            lineno = stripped.count("\n", 0, m.start()) + 1
            reason = (
                f"Unscoped `set_option {opt_name} {opt_val}` without `in` is forbidden (D1)."
                if scoped_in != "in" and approved_limits.get(opt_name) == opt_val
                else (
                    f"Unapproved `set_option {opt_name} {opt_val}`; "
                    f"only approved value {approved_limits[opt_name]} with `in` is permitted (D1)."
                )
            )
            violations.append({
                "file": file_label,
                "line": lineno,
                "token": f"set_option {opt_name} {opt_val}",
                "reason": reason,
            })

    for m in _WEAKEN_STRICT_RE.finditer(stripped):
        lineno = stripped.count("\n", 0, m.start()) + 1
        norm_opt = " ".join(m.group(1).split())
        violations.append({
            "file": file_label,
            "line": lineno,
            "token": f"set_option {norm_opt}",
            "reason": f"Weakening strict Lean compiler option `{norm_opt}` is forbidden.",
        })

    return violations


def verify_umbrella_imports(lake_dir: Path, *, lib_name: str = "IntertwinerProofs") -> list[str]:
    """
    Verify that `<lake_dir>/<lib_name>.lean` imports every `.lean` module under
    `<lake_dir>/<lib_name>/`. Returns sorted list of missing module names.
    """
    root_file = lake_dir / f"{lib_name}.lean"
    lib_dir = lake_dir / lib_name
    if not root_file.is_file() or not lib_dir.is_dir():
        return [f"{lib_name}.lean (missing root or library directory)"]

    stripped = strip_lean_comments_and_strings(root_file.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for line in stripped.splitlines():
        if m := _IMPORT_RE.match(line):
            imported.add(m.group(1))

    missing: list[str] = []
    for mod_path in sorted(lib_dir.rglob("*.lean")):
        rel_parts = mod_path.relative_to(lake_dir).with_suffix("").parts
        mod_name = ".".join(rel_parts)
        if mod_name not in imported:
            missing.append(mod_name)
    return missing


__all__ = [
    "APPROVED_LIMITS_HEADER",
    "APPROVED_LIMITS_SCOPED_PREFIX",
    "APPROVED_MAX_HEARTBEATS",
    "APPROVED_MAX_REC_DEPTH",
    "LEAN_TOOLCHAIN",
    "STRICT_LEAN_CLI_FLAGS",
    "STRICT_LEAN_OPTIONS_HEADER",
    "render_lakefile_toml",
    "scan_lean_source_static",
    "strip_lean_comments_and_strings",
    "validate_artifact_kind",
    "validate_canonical_hash",
    "validate_lean_header_field",
    "validate_lean_toolchain",
    "verify_umbrella_imports",
]
