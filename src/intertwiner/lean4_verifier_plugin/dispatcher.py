from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from intertwiner._shared import open_async_pg_connection
from intertwiner.blackboard_worker import (
    ArtifactKind,
    GateEvaluationResult,
    VerificationGateDispatcher,
)

from .plugin import Lean4VerifierPlugin, parse_lean_axioms_and_diagnostics
from .prelude import LEAN4_CORE_PRELUDE

psycopg: Any = None
try:
    import psycopg as _psycopg

    psycopg = _psycopg
except ImportError:
    pass

logger = logging.getLogger(__name__)

# =============================================================================
# 5. Drop-In VerificationGateDispatcher Extension & PostgreSQL Enqueue Helper
# =============================================================================

class Lean4EnabledGateDispatcher(VerificationGateDispatcher):
    """
    Drop-in replacement for VerificationGateDispatcher in blackboard_worker.py.
    Supports two-stage epistemic promotion:
      - Stage 1 (requested_gate='AUTO'): fast SymPy/GAP/PyTorch -> SYMBOLIC_PASS
      - Stage 2 (requested_gate='LEAN4'): Lean 4 kernel -> FORMALLY_PROVEN
    """

    def __init__(
        self,
        *,
        lean_plugin: Lean4VerifierPlugin | None = None,
        auto_promote_to_lean4: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.lean_plugin = lean_plugin or Lean4VerifierPlugin()
        self.auto_promote_to_lean4 = auto_promote_to_lean4

    def evaluate(
        self,
        *,
        canonical_hash: str,
        artifact_kind: ArtifactKind,
        payload: dict[str, Any],
        parents: Sequence[dict[str, Any]] = (),
        precision_floor: float | None = None,
        requested_gate: str = "AUTO",
        current_epistemic_state: str = "CONJECTURED",
        inline_lean4: bool | None = None,
    ) -> GateEvaluationResult:
        if requested_gate == "LEAN4":
            return self.lean_plugin.verify_artifact(
                canonical_hash=canonical_hash,
                artifact_kind=artifact_kind,
                payload=payload,
                current_epistemic_state=current_epistemic_state,
                require_symbolic_pass=True,
            )

        # Stage 1: run standard fast symbolic/numerical gate
        sym_res = super().evaluate(
            canonical_hash=canonical_hash,
            artifact_kind=artifact_kind,
            payload=payload,
            parents=parents,
            precision_floor=precision_floor,
        )

        # Optional inline upgrade to FORMALLY_PROVEN when Lean 4 is available
        use_inline = self.auto_promote_to_lean4 if inline_lean4 is None else inline_lean4
        inline_eligible = (
            sym_res.verdict == "PASS" and sym_res.granted_state == "SYMBOLIC_PASS"
        )
        if (
            use_inline
            and inline_eligible
            and self.lean_plugin.is_available()
        ):
            lean_res = self.lean_plugin.verify_artifact(
                canonical_hash=canonical_hash,
                artifact_kind=artifact_kind,
                payload=payload,
                current_epistemic_state=sym_res.granted_state or "SYMBOLIC_PASS",
                require_symbolic_pass=True,
            )
            if lean_res.verdict == "PASS":
                return replace(
                    lean_res,
                    derived_exprs=sym_res.derived_exprs,
                    elapsed_ms=sym_res.elapsed_ms + lean_res.elapsed_ms,
                )
            if lean_res.verdict == "FAIL":
                return lean_res
            logger.warning(
                "Lean 4 inline promotion for %s (%s) returned %s (keeping Stage-1 %s): %s",
                artifact_kind,
                canonical_hash[:12],
                lean_res.verdict,
                sym_res.granted_state,
                lean_res.counterexample_witness,
            )
            return sym_res

        return sym_res

async def enqueue_lean4_promotions(dsn: str, *, limit: int = 25) -> int:
    """
    Queue requested_gate='LEAN4' jobs in PostgreSQL for all SYMBOLIC_PASS
    artifacts that have not yet been formally verified by Lean 4.
    """
    if psycopg is None:
        raise ImportError("Install psycopg v3 (`pip install 'psycopg[binary]'`) to enqueue PostgreSQL jobs.")

    async with await open_async_pg_connection(psycopg, dsn) as conn:
        async with conn.transaction():
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO verification_jobs (target_hash, requested_gate, priority)
                    SELECT a.canonical_hash, 'LEAN4', 90
                      FROM blackboard_artifacts a
                     WHERE (
                           (
                               a.epistemic_state = 'SYMBOLIC_PASS'
                               AND a.artifact_kind IN ('DISCRETE_COMPLEX', 'DYNAMICAL_INVARIANT')
                           )
                           OR (
                               a.epistemic_state = 'SYMBOLIC_PASS'
                               AND a.artifact_kind = 'ALGEBRAIC_SPEC'
                               AND jsonb_typeof(a.payload->'chiral_anomaly_terms') = 'array'
                               AND jsonb_array_length(a.payload->'chiral_anomaly_terms') > 0
                           )
                           OR (
                               a.epistemic_state = 'SYMBOLIC_PASS'
                               AND a.artifact_kind = 'BRIDGE_MORPHISM'
                               AND jsonb_typeof(a.payload->'validity_constraints') = 'array'
                               AND jsonb_array_length(a.payload->'validity_constraints') > 0
                               AND jsonb_typeof(a.payload->'commuting_checks') = 'array'
                               AND jsonb_array_length(a.payload->'commuting_checks') > 0
                               AND NOT EXISTS (
                                   SELECT 1
                                     FROM jsonb_array_elements(a.payload->'commuting_checks') cc
                                    WHERE jsonb_typeof(cc->'formal_equation') <> 'object'
                                       OR cc->'formal_equation'->>'op' <> 'eq'
                               )
                           )
                     )
                       AND NOT EXISTS (
                           SELECT 1
                             FROM verification_certificates c
                            WHERE c.target_hash = a.canonical_hash
                              AND c.verifier_engine = 'LEAN4'
                              AND c.verdict IN ('PASS', 'FAIL')
                       )
                     ORDER BY a.updated_at ASC
                     LIMIT %s
                    ON CONFLICT DO NOTHING
                    """,
                    (limit,),
                )
                inserted = cur.rowcount or 0
                if inserted > 0:
                    await cur.execute("SELECT pg_notify('blackboard_jobs', 'LEAN4_BATCH');")
                return inserted


_LEAN_VER_RE = re.compile(r"version\s+(\d+\.\d+\.\d+(?:-[^\s,)]+)?)")


def _detect_lean_toolchain(lean_binary: str = "lean") -> str:
    lean_exe = shutil.which(lean_binary) or lean_binary
    try:
        proc = subprocess.run(
            [lean_exe, "--version"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if proc.returncode == 0 and (m := _LEAN_VER_RE.search(proc.stdout)):
            return f"leanprover/lean4:v{m.group(1)}"
    except (OSError, subprocess.SubprocessError):
        pass
    return "leanprover/lean4:stable"


async def export_formally_proven_to_lake(
    *,
    dsn: str,
    out_dir: str | Path = "./lean4_exported_proofs",
    lean_binary: str = "lean",
    toolchain: str | None = None,
    limit: int = 500,
    verify: bool = False,
    timeout_sec: float = 180.0,
    plugin: Lean4VerifierPlugin | None = None,
    conservation_prelude: str | None = None,
    dedupe: bool = True,
) -> dict[str, Any]:
    """
    Export all FORMALLY_PROVEN blackboard artifacts from PostgreSQL into a standalone
    zero-Python Lean 4 Lake project and optionally run `lake build` + `#print axioms`.
    """
    if psycopg is None:
        raise ImportError("Install psycopg v3 (`pip install 'psycopg[binary]'`) to export from PostgreSQL.")

    active_plugin = plugin or Lean4VerifierPlugin(lean_binary=lean_binary)

    rows: list[tuple[str, ArtifactKind, str, str, dict[str, Any]]] = []
    async with await open_async_pg_connection(psycopg, dsn) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT canonical_hash, artifact_kind, producer_module, ood_regime_tag, payload
                  FROM blackboard_artifacts
                 WHERE epistemic_state = 'FORMALLY_PROVEN'
                 ORDER BY created_at ASC, canonical_hash ASC
                 LIMIT %s
                """,
                (limit,),
            )
            for c_hash, kind, prod, ood_tag, raw_payload in await cur.fetchall():
                payload = json.loads(raw_payload) if isinstance(raw_payload, str) else dict(raw_payload)
                rows.append((str(c_hash), kind, str(prod), str(ood_tag), payload))

    out_path = Path(out_dir).resolve()
    lib_dir = out_path / "IntertwinerProofs"
    lib_dir.mkdir(parents=True, exist_ok=True)
    for stale in lib_dir.glob("Proof_*.lean"):
        stale.unlink()

    resolved_tc = toolchain or _detect_lean_toolchain(lean_binary)
    (out_path / "lean-toolchain").write_text(resolved_tc + "\n", encoding="utf-8")
    (out_path / "lakefile.lean").write_text(
        "import Lake\nopen Lake DSL\n\npackage intertwiner_proofs\n\n@[default_target]\nlean_lib IntertwinerProofs\n",
        encoding="utf-8",
    )
    core_stripped = LEAN4_CORE_PRELUDE.strip()
    cons_stripped = conservation_prelude.strip() if conservation_prelude is not None else None
    (lib_dir / "Prelude.lean").write_text(core_stripped + "\n", encoding="utf-8")

    any_conservation = False
    modules_meta: list[dict[str, Any]] = []
    seen_body_to_idx: dict[str, int] = {}
    duplicate_count = 0
    root_imports = ["import IntertwinerProofs.Prelude"]
    expected_qualified_theorems: list[str] = []

    for c_hash, kind, prod, ood_tag, payload in rows:
        bundle = active_plugin.compile_artifact_bundle(kind, payload)
        body = bundle.lean_source.strip()
        uses_conservation = False
        if body.startswith(core_stripped):
            body = body[len(core_stripped) :].strip()
        if cons_stripped is not None and body.startswith(cons_stripped):
            body = body[len(cons_stripped) :].strip()
            uses_conservation = True

        body_sig = hashlib.sha256(f"{kind}\n{body}".encode()).hexdigest()
        if dedupe and body_sig in seen_body_to_idx:
            modules_meta[seen_body_to_idx[body_sig]]["duplicate_hashes"].append(c_hash)
            duplicate_count += 1
            continue

        if uses_conservation:
            any_conservation = True

        mod_stem = f"Proof_{kind.lower()}_{c_hash[:12]}"
        ns_name = f"IntertwinerProof_{c_hash[:16]}"
        imports = ["import IntertwinerProofs.Prelude"]
        if uses_conservation:
            imports.append("import IntertwinerProofs.ConservationPrelude")

        header = (
            f"-- Canonical Hash : {c_hash}\n"
            f"-- Artifact Kind  : {kind}\n"
            f"-- Producer       : {prod}\n"
            f"-- Regime Tag     : {ood_tag}\n"
            + "\n".join(imports)
            + f"\n\nnamespace {ns_name}\n\n"
        )
        footer = f"\nend {ns_name}\n"
        (lib_dir / f"{mod_stem}.lean").write_text(header + body + footer, encoding="utf-8")

        mod_name = f"IntertwinerProofs.{mod_stem}"
        root_imports.append(f"import {mod_name}")
        expected_qualified_theorems.extend(f"{ns_name}.{t}" for t in bundle.theorem_names)
        seen_body_to_idx[body_sig] = len(modules_meta)
        modules_meta.append({
            "canonical_hash": c_hash,
            "duplicate_hashes": [],
            "statement_sha256": body_sig,
            "artifact_kind": kind,
            "producer_module": prod,
            "ood_regime_tag": ood_tag,
            "module_name": mod_name,
            "namespace": ns_name,
            "theorems": list(bundle.theorem_names),
            "checked_axioms": list(bundle.checked_axioms),
        })

    if any_conservation and cons_stripped is not None:
        (lib_dir / "ConservationPrelude.lean").write_text(
            "import IntertwinerProofs.Prelude\n\n" + cons_stripped + "\n",
            encoding="utf-8",
        )
        root_imports.insert(1, "import IntertwinerProofs.ConservationPrelude")

    (out_path / "IntertwinerProofs.lean").write_text("\n".join(root_imports) + "\n", encoding="utf-8")

    audit_lines = ["import IntertwinerProofs", ""] + [
        f"#print axioms {thm}" for thm in expected_qualified_theorems
    ]
    audit_file = out_path / "AuditAxioms.lean"
    audit_file.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")

    report: dict[str, Any] = {
        "out_dir": str(out_path),
        "toolchain": resolved_tc,
        "exported_count": len(modules_meta),
        "total_proven_artifacts": len(rows),
        "deduplicated_count": duplicate_count,
        "modules": modules_meta,
    }

    if verify:
        lake_exe = shutil.which("lake")
        if lake_exe is None:
            report.update({
                "lake_build_ok": False,
                "verified_theorems_count": 0,
                "error": "`lake` binary not found on PATH.",
            })
        else:
            try:
                build_proc = subprocess.run(
                    [lake_exe, "build"],
                    cwd=str(out_path),
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                report.update({
                    "lake_build_ok": False,
                    "verified_theorems_count": 0,
                    "error": f"`lake build` timed out after {timeout_sec}s.",
                })
            else:
                if build_proc.returncode != 0:
                    _, _, _, build_diags = parse_lean_axioms_and_diagnostics(
                        build_proc.stdout, build_proc.stderr, ()
                    )
                    if not build_diags:
                        build_diags = [
                            {"severity": "error", "message": ln.strip()}
                            for ln in (build_proc.stdout + "\n" + build_proc.stderr).splitlines()
                            if "error:" in ln or "timeout" in ln
                        ][:20]
                    report.update({
                        "lake_build_ok": False,
                        "lake_returncode": build_proc.returncode,
                        "verified_theorems_count": 0,
                        "diagnostics": build_diags[:20],
                    })
                else:
                    try:
                        audit_proc = subprocess.run(
                            [lake_exe, "env", "lean", str(audit_file)],
                            cwd=str(out_path),
                            capture_output=True,
                            text=True,
                            timeout=timeout_sec,
                            check=False,
                        )
                    except subprocess.TimeoutExpired:
                        report.update({
                            "lake_build_ok": False,
                            "verified_theorems_count": 0,
                            "error": f"`lake env lean AuditAxioms.lean` timed out after {timeout_sec}s.",
                        })
                    else:
                        found_ax, forbidden, missing, diags = parse_lean_axioms_and_diagnostics(
                            audit_proc.stdout, audit_proc.stderr, expected_qualified_theorems
                        )
                        has_error_diag = any(d.get("severity") == "error" for d in diags)
                        build_ok = (
                            audit_proc.returncode == 0
                            and not forbidden
                            and not missing
                            and not has_error_diag
                        )
                        report.update({
                            "lake_build_ok": build_ok,
                            "lake_returncode": audit_proc.returncode,
                            "verified_theorems_count": len(found_ax),
                            "forbidden_axioms": forbidden,
                            "missing_theorems": list(missing),
                            "diagnostics": diags[:20],
                        })

    (out_path / "manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report
