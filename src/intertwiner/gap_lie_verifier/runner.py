from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from .algebra import canonicalize_cartan_spec, exact_symmetric_inertia
from .models import GapLieAnalysis

# =============================================================================
# 4. GAP Script Generator & Subprocess Driver
# =============================================================================

def validate_and_escape_gap_path(path: str) -> str:
    """Reject control characters and quotes, and escape backslashes for GAP string literals."""
    if not path:
        raise ValueError("GAP output path cannot be empty.")
    for ch in path:
        if ord(ch) < 32 or ord(ch) == 127:
            raise ValueError(
                f"GAP path contains forbidden control character {ch!r} (code {ord(ch)})."
            )
        if ch in {'"', "'"}:
            raise ValueError(
                f"GAP path contains forbidden quote character {ch!r}."
            )
    return path.replace("\\", "\\\\")

def build_gap_verification_script(
    dim: int,
    tensor: dict[tuple[int, int, int], Fraction],
    out_json_path: str,
) -> str:
    """
    Generate a side-effect-free GAP script from validated integers/rationals only.
    No raw user strings are interpolated into GAP source code.
    """
    if dim < 0:
        raise ValueError(f"Lie algebra dimension must be non-negative, got {dim}.")

    # Group upper-triangular pairs (i < j) for SetEntrySCTable
    pair_entries: dict[tuple[int, int], list[tuple[Fraction, int]]] = {}
    for (i, j, k), coeff in sorted(tensor.items()):
        if not (1 <= i <= dim and 1 <= j <= dim and 1 <= k <= dim):
            raise ValueError(
                f"Structure constant index {(i, j, k)} out of bounds 1..{dim}."
            )
        if i < j and coeff != 0:
            pair_entries.setdefault((i, j), []).append((coeff, k))

    lines: list[str] = [
        f"T := EmptySCTable({int(dim)}, 0, \"antisymmetric\");;",
    ]
    for (i, j), terms in sorted(pair_entries.items()):
        flat_args = ", ".join(f"{c.numerator}/{c.denominator}, {k}" for c, k in terms)
        lines.append(f"SetEntrySCTable(T, {i}, {j}, [{flat_args}]);;")

    escaped_path = validate_and_escape_gap_path(out_json_path)
    lines.extend([
        f'out := OutputTextFile("{escaped_path}", false);;',
        "SetPrintFormattingStatus(out, false);;",
        "jac := TestJacobi(T);;",
        "if jac <> true then",
        '  AppendTo(out, "{\\"jacobi_ok\\":false,\\"jacobi_triple\\":[", jac[1], ",", jac[2], ",", jac[3], "]}");',
        "else",
        "  L := LieAlgebraByStructureConstants(Rationals, T);;",
        "  B := Basis(L);;",
        "  K := KillingMatrix(B);;",
        "  R := LieSolvableRadical(L);;",
        "  Zc := LieCentre(L);;",
        "  rad_dim := Dimension(R);;",
        "  ctr_dim := Dimension(Zc);;",
        "  is_ab := IsLieAbelian(L);;",
        "  is_solv := IsLieSolvable(L);;",
        "  is_red := (rad_dim = ctr_dim);;",
        "  ss_type_failed := false;;",
        "  if is_solv then",
        "    ss_dim := 0;;",
        '    ss_type := "";;',
        "  else",
        "    lev := LeviMalcevDecomposition(L);;",
        "    S := lev[1];;",
        "    ss_dim := Dimension(S);;",
        "    if ss_dim > 0 then",
        "      ss_type := SemiSimpleType(S);;",
        "      if ss_type = fail then",
        "        ss_type_failed := true;;",
        '        ss_type := "fail";;',
        "      fi;;",
        "    else",
        '      ss_type := "";;',
        "    fi;;",
        "  fi;;",
        '  AppendTo(out, "{\\"jacobi_ok\\":true,\\"dim\\":", Dimension(L));',
        '  AppendTo(out, ",\\"radical_dim\\":", rad_dim);',
        '  AppendTo(out, ",\\"center_dim\\":", ctr_dim);',
        '  AppendTo(out, ",\\"is_abelian\\":", is_ab);',
        '  AppendTo(out, ",\\"is_solvable\\":", is_solv);',
        '  AppendTo(out, ",\\"is_reductive\\":", is_red);',
        '  AppendTo(out, ",\\"semisimple_dim\\":", ss_dim);',
        '  AppendTo(out, ",\\"semisimple_type_failed\\":", ss_type_failed);',
        '  AppendTo(out, ",\\"semisimple_type\\":\\"", ss_type, "\\"");',
        '  AppendTo(out, ",\\"killing_matrix\\":[");',
        "  for r in [1..Length(K)] do",
        '    if r > 1 then AppendTo(out, ","); fi;',
        '    AppendTo(out, "[");',
        "    for c in [1..Length(K[r])] do",
        '      if c > 1 then AppendTo(out, ","); fi;',
        '      AppendTo(out, "[", NumeratorRat(K[r][c]), ",", DenominatorRat(K[r][c]), "]");',
        "    od;",
        '    AppendTo(out, "]");',
        "  od;",
        '  AppendTo(out, "]}");',
        "fi;;",
        "CloseStream(out);;",
        "QUIT;",
    ])
    return "\n".join(lines) + "\n"

def run_gap_lie_analysis(
    dim: int,
    tensor: dict[tuple[int, int, int], Fraction],
    *,
    gap_binary: str = "gap",
    timeout_sec: float = 30.0,
) -> GapLieAnalysis:
    """
    Execute GAP in quiet batch mode and parse the exact rational analysis.

    Requires rational structure constants over ``Q`` (GAP's
    ``LieAlgebraByStructureConstants(Rationals, T)``).
    """
    resolved_bin = shutil.which(gap_binary)
    if resolved_bin is None:
        raise FileNotFoundError(
            f"GAP executable {gap_binary!r} not found on PATH. "
            "Install GAP (e.g., `sudo apt install gap` or `conda install -c conda-forge gap`)."
        )

    with tempfile.TemporaryDirectory(prefix="gap_lie_verify_") as tmpdir:
        out_path = Path(tmpdir) / "result.json"
        script_path = Path(tmpdir) / "verify.g"
        script_text = build_gap_verification_script(dim, tensor, str(out_path))
        script_path.write_text(script_text, encoding="utf-8")

        proc = subprocess.Popen(
            [resolved_bin, "-q", "-b", "--quitonbreak", str(script_path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            raise
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise

        if proc.returncode != 0 or not out_path.exists():
            raise RuntimeError(
                f"GAP exited with code {proc.returncode}.\n"
                f"STDOUT: {stdout.strip()}\nSTDERR: {stderr.strip()}"
            )

        raw_json = out_path.read_text(encoding="utf-8")
        data = json.loads(raw_json)

    if not data["jacobi_ok"]:
        t = data["jacobi_triple"]
        return GapLieAnalysis(
            dim=dim,
            jacobi_ok=False,
            jacobi_counterexample=(int(t[0]), int(t[1]), int(t[2])),
            killing_matrix=[],
            killing_signature=(0, 0, dim),
            radical_dim=0,
            center_dim=0,
            is_abelian=False,
            is_solvable=False,
            is_reductive=False,
            semisimple_dim=0,
            semisimple_type_raw="",
            canonical_simple_factors=(),
            raw_json=raw_json,
            gap_script=script_text,
            semisimple_type_failed=False,
        )

    killing_mat = [
        [Fraction(int(num), int(den)) for num, den in row]
        for row in data["killing_matrix"]
    ]
    signature = exact_symmetric_inertia(killing_mat)
    ss_dim = int(data["semisimple_dim"])
    ss_raw = str(data["semisimple_type"]).strip()
    ss_failed = bool(data.get("semisimple_type_failed", False)) or (
        ss_raw.lower() == "fail"
    ) or (ss_dim > 0 and not ss_raw)

    if ss_failed:
        simple_factors: tuple[str, ...] = ()
    elif ss_raw:
        simple_factors, _ = canonicalize_cartan_spec(ss_raw)
    else:
        simple_factors = ()

    return GapLieAnalysis(
        dim=int(data["dim"]),
        jacobi_ok=True,
        jacobi_counterexample=None,
        killing_matrix=killing_mat,
        killing_signature=signature,
        radical_dim=int(data["radical_dim"]),
        center_dim=int(data["center_dim"]),
        is_abelian=bool(data["is_abelian"]),
        is_solvable=bool(data["is_solvable"]),
        is_reductive=bool(data["is_reductive"]),
        semisimple_dim=ss_dim,
        semisimple_type_raw=ss_raw,
        canonical_simple_factors=simple_factors,
        raw_json=raw_json,
        gap_script=script_text,
        semisimple_type_failed=ss_failed,
    )
