from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import signal
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

import numpy as np

from intertwiner.blackboard_ast import ExprAST, ast_to_gap
from intertwiner.off_blackboard_store import BlobIntegrityError, LocalArtifactStore
from intertwiner.rg_gauge_yukawa import CoupledRGState, extract_low_energy_observables
from intertwiner.rg_gauge_yukawa_blackboard import (
    LowEnergyMZBenchmarks,
    score_mz_observables,
)
from intertwiner.spin10_leptogenesis_cosmo import (
    DESI_DR2_LCDM_SUM_MNU_EV,
    DESI_DR2_LENSING_SUM_MNU_EV,
    DESI_DR2_W0WA_SUM_MNU_EV,
    ETA_B_PLANCK_OBS,
    KAMLAND_ZEN_800_HIGH_MEV,
    KAMLAND_ZEN_800_LOW_MEV,
    LEGEND_1000_LOW_MEV,
    PLANCK_2018_LCDM_SUM_MNU_EV,
    evaluate_cosmology_and_0nubb,
    evaluate_flavored_leptogenesis,
)
from intertwiner.spin10_unification_proton import (
    HYPER_K_10YR_TAU_E_PI0_YR,
    HYPER_K_20YR_TAU_E_PI0_YR,
    SUPER_K_TAU_E_PI0_YR,
    IntermediateChain,
    TwoStageUnificationResult,
    compute_proton_decay_e_pi0,
    solve_two_stage_unification,
)
from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport
from intertwiner.spin10_yukawa_observables import GUTTargetBenchmarks, NeutrinoOrdering

psycopg: Any
dict_row: Any
try:
    import psycopg as _psycopg
    from psycopg.rows import dict_row as _dict_row

    psycopg = _psycopg
    dict_row = _dict_row
except ImportError:
    psycopg = None
    dict_row = None

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|[\x00-\x08\x0b-\x1f\x7f]")
_KV_PASSWORD_RE = re.compile(
    r"(?i)\b((?:ssl)?password\s*=\s*)(?:'(?:\\.|[^'])*'|\"(?:\\.|[^\"])*\"|\S+)"
)
_URI_CREDS_RE = re.compile(r"://[^/\s]+@")

def _strip_ansi(text: str) -> str:
    """Strip ANSI escape sequences and non-printable control characters from untrusted strings."""
    return _ANSI_ESCAPE_RE.sub("", text)

def _redact_dsn(dsn: str) -> str:
    """Redact passwords from both URI (postgresql://user:pass@host/db) and libpq key=value DSNs."""
    if "://" in dsn:
        try:
            parts = urlsplit(dsn)
            raw_host = parts.hostname or ""
            host_part = f"[{raw_host}]" if (":" in raw_host and not raw_host.startswith("[")) else raw_host
            if parts.port is not None:
                host_part = f"{host_part}:{parts.port}"
            if parts.username:
                netloc = f"{parts.username}:***@{host_part}" if parts.password is not None else f"{parts.username}@{host_part}"
            else:
                netloc = host_part
            return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
        except ValueError:
            # Malformed URI (e.g., invalid port or unescaped '@' in password): strip credentials & query
            redacted = _URI_CREDS_RE.sub("://***@", dsn).split("?", 1)[0]
            return _KV_PASSWORD_RE.sub(r"\1***", redacted)
    return _KV_PASSWORD_RE.sub(r"\1***", dsn)

def _first_not_none(*vals: float | None) -> float | None:
    for v in vals:
        if v is not None:
            return v
    return None

def _finite_or_inf(val: float | None) -> float:
    return val if (val is not None and math.isfinite(val)) else float("inf")

def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict RFC 8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj

# =============================================================================
# 1. Dashboard Report Dataclasses & Status Classifiers
# =============================================================================

@dataclass(frozen=True)
class YukawaFitRow:
    artifact_hash: str
    ordering: NeutrinoOrdering
    epistemic_state: str
    model_version: str
    ood_regime_tag: str
    chi2_gut: float | None
    chi2_mz: float | None
    max_abs_y: float | None
    type_ii_frac: float | None
    log10_mr1: float | None
    sum_mnu_mev: float | None
    m_bb_mev: float | None
    delta_cp_deg: float | None
    min_lambda: float | None
    linked_blobs: int
    # Unification, proton decay, flavored leptogenesis & cosmo/0nu2beta fields
    log10_m_i_gev: float | None = None
    log10_m_gut_gev: float | None = None
    log10_tau_p_yr: float | None = None
    proton_status: str = "-"
    eta_b_x1e10: float | None = None
    lepto_regime: int | None = None
    desi_status: str = "-"
    mbb_status: str = "-"
    rg_epistemic_state: str | None = None

@dataclass(frozen=True)
class DashboardSnapshot:
    mode: Literal["postgres", "offline_blobs"]
    source_label: str
    generated_at_utc: str
    artifact_matrix: dict[str, dict[str, int]]
    job_queue_counts: dict[str, int]
    unconsumed_feedback_by_code: dict[str, int]
    no_fits: list[YukawaFitRow]
    io_fits: list[YukawaFitRow]
    no_vs_io_verdict: dict[str, Any]
    pheno_gate_rollup: dict[str, dict[str, int]]
    recent_certificates: list[dict[str, Any]]
    cross_model_matches: list[dict[str, Any]]
    blob_summary: dict[str, Any]

def _ast_rat_float(sym_dict: dict[str, Any], key: str) -> float | None:
    """Decode a canonical {'op': 'rat', 'value': {'p': ..., 'q': ...}} ExprAST entry safely."""
    entry = sym_dict.get(key)
    if not isinstance(entry, dict) or entry.get("op") != "rat":
        return None
    val = entry.get("value")
    if not isinstance(val, dict):
        return None
    p, q = val.get("p"), val.get("q", 1)
    if p is None or not q:
        return None
    try:
        out = float(Fraction(int(p), int(q)))
    except (OverflowError, ZeroDivisionError, ValueError, TypeError):
        return None
    return out if math.isfinite(out) else None

_LOG10_SUPER_K = math.log10(SUPER_K_TAU_E_PI0_YR)
_LOG10_HYPER_K_10YR = math.log10(HYPER_K_10YR_TAU_E_PI0_YR)
_LOG10_HYPER_K_20YR = math.log10(HYPER_K_20YR_TAU_E_PI0_YR)

def _classify_proton_tag(log10_tau_yr: float | None) -> str:
    if log10_tau_yr is None or not math.isfinite(log10_tau_yr):
        return "-"
    if log10_tau_yr < _LOG10_SUPER_K:
        return "SK-EX"
    if log10_tau_yr <= _LOG10_HYPER_K_10YR:
        return "HK10"
    if log10_tau_yr <= _LOG10_HYPER_K_20YR:
        return "HK20"
    return ">HK20"

def _classify_desi_tag(
    sum_mnu_mev: float | None,
    ordering: str | None = None,
) -> str:
    if sum_mnu_mev is None or not math.isfinite(sum_mnu_mev):
        return "-"
    # Enforce physical oscillation minimum floor (NO >= 57.0 meV, IO >= 97.0 meV)
    phys_floor_mev = 97.0 if (ordering == "IO") else 57.0
    if sum_mnu_mev < phys_floor_mev:
        return "UNDER_FLOOR"
    s_ev = sum_mnu_mev * 1e-3
    if s_ev <= DESI_DR2_LCDM_SUM_MNU_EV:
        return "DESI"
    if s_ev <= DESI_DR2_LENSING_SUM_MNU_EV:
        return "LENS"
    if s_ev <= PLANCK_2018_LCDM_SUM_MNU_EV:
        return "PLK18"
    if s_ev <= DESI_DR2_W0WA_SUM_MNU_EV:
        return "w0wa"
    return "EXCL"

def _classify_mbb_tag(m_bb_mev: float | None) -> str:
    if m_bb_mev is None or not math.isfinite(m_bb_mev):
        return "-"
    if m_bb_mev > KAMLAND_ZEN_800_HIGH_MEV:
        return "KLZ-EX"
    if m_bb_mev > KAMLAND_ZEN_800_LOW_MEV:
        return "KLZ-B"
    if m_bb_mev >= LEGEND_1000_LOW_MEV:
        return "LEG1k"
    return "<LEG1k"


def _fmt_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{n} B"

def _fmt_num(val: float | None, fmt: str = ".2f", fallback: str = "-") -> str:
    if val is None or not math.isfinite(val):
        return fallback
    return format(val, fmt)

def _render_table(
    headers: Sequence[str], rows: Sequence[Sequence[str]], right_align: set[int] | None = None
) -> str:
    right = right_align or set()
    clean_headers = [_strip_ansi(h) for h in headers]
    clean_rows = [[_strip_ansi(c) for c in r] for r in rows]
    widths = [len(h) for h in clean_headers]
    for r in clean_rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))

    def _fmt_row(cells: Sequence[str]) -> str:
        parts = [
            cells[i].rjust(widths[i]) if i in right else cells[i].ljust(widths[i])
            for i in range(len(clean_headers))
        ]
        return " | ".join(parts)

    sep = "-+-".join("-" * w for w in widths)
    lines = [_fmt_row(clean_headers), sep]
    if not clean_rows:
        lines.append("(none)")
    else:
        lines.extend(_fmt_row(r) for r in clean_rows)
    return "\n".join(lines)

def _compute_no_vs_io_verdict(
    no_fits: Sequence[YukawaFitRow], io_fits: Sequence[YukawaFitRow]
) -> dict[str, Any]:
    """Compare NO vs IO strictly on the same energy scale (chi2_mz vs chi2_mz, or chi2_gut vs chi2_gut)."""
    no_mz = [r for r in no_fits if r.chi2_mz is not None and math.isfinite(r.chi2_mz)]
    io_mz = [r for r in io_fits if r.chi2_mz is not None and math.isfinite(r.chi2_mz)]
    no_gut = [r for r in no_fits if r.chi2_gut is not None and math.isfinite(r.chi2_gut)]
    io_gut = [r for r in io_fits if r.chi2_gut is not None and math.isfinite(r.chi2_gut)]

    comparison_scale: Literal["MZ", "GUT"] | None = None
    best_no: YukawaFitRow | None = None
    best_io: YukawaFitRow | None = None
    s_no: float | None = None
    s_io: float | None = None

    if no_mz and io_mz:
        comparison_scale = "MZ"
        best_no = min(no_mz, key=lambda r: _finite_or_inf(r.chi2_mz))
        best_io = min(io_mz, key=lambda r: _finite_or_inf(r.chi2_mz))
        s_no = best_no.chi2_mz
        s_io = best_io.chi2_mz
    elif no_gut and io_gut:
        comparison_scale = "GUT"
        best_no = min(no_gut, key=lambda r: _finite_or_inf(r.chi2_gut))
        best_io = min(io_gut, key=lambda r: _finite_or_inf(r.chi2_gut))
        s_no = best_no.chi2_gut
        s_io = best_io.chi2_gut
    else:
        # Single-ordering or incomparable scales (one has only MZ, the other only GUT)
        if no_mz:
            best_no = min(no_mz, key=lambda r: _finite_or_inf(r.chi2_mz))
            s_no = best_no.chi2_mz
        elif no_gut:
            best_no = min(no_gut, key=lambda r: _finite_or_inf(r.chi2_gut))
            s_no = best_no.chi2_gut
        if io_mz:
            best_io = min(io_mz, key=lambda r: _finite_or_inf(r.chi2_mz))
            s_io = best_io.chi2_mz
        elif io_gut:
            best_io = min(io_gut, key=lambda r: _finite_or_inf(r.chi2_gut))
            s_io = best_io.chi2_gut

    delta_io_minus_no: float | None = None
    preferred = "INSUFFICIENT_DATA"
    if (
        comparison_scale is not None
        and s_no is not None
        and s_io is not None
        and math.isfinite(s_no)
        and math.isfinite(s_io)
    ):
        delta_io_minus_no = s_io - s_no
        if abs(delta_io_minus_no) < 1.0:
            preferred = f"TIE ({comparison_scale}, |dchi2| < 1)"
        elif delta_io_minus_no > 0:
            preferred = f"NO favored ({comparison_scale}, dchi2 = +{delta_io_minus_no:.2f})"
        else:
            preferred = f"IO favored ({comparison_scale}, dchi2 = +{-delta_io_minus_no:.2f})"
    elif s_no is not None and s_io is not None:
        preferred = "INCOMPARABLE_SCALES (MZ vs GUT)"
    elif s_no is not None and math.isfinite(s_no):
        preferred = "NO_ONLY"
    elif s_io is not None and math.isfinite(s_io):
        preferred = "IO_ONLY"

    return {
        "no_count": len(no_fits),
        "io_count": len(io_fits),
        "comparison_scale": comparison_scale,
        "best_no_hash": best_no.artifact_hash if best_no else None,
        "best_no_chi2": s_no,
        "best_io_hash": best_io.artifact_hash if best_io else None,
        "best_io_chi2": s_io,
        "delta_chi2_io_minus_no": delta_io_minus_no,
        "verdict": preferred,
    }

def _compute_pheno_rollup(
    no_fits: Sequence[YukawaFitRow], io_fits: Sequence[YukawaFitRow]
) -> dict[str, dict[str, int]]:
    obs_x1e10 = ETA_B_PLANCK_OBS * 1e10

    def _tally(rows: Sequence[YukawaFitRow]) -> dict[str, int]:
        return {
            "total": len(rows),
            "proton_evaluated": sum(1 for r in rows if r.proton_status != "-"),
            "super_k_pass": sum(1 for r in rows if r.proton_status in ("HK10", "HK20", ">HK20")),
            "hyper_k_testable": sum(1 for r in rows if r.proton_status in ("HK10", "HK20")),
            "eta_b_pos": sum(
                1 for r in rows
                if r.eta_b_x1e10 is not None and math.isfinite(r.eta_b_x1e10) and r.eta_b_x1e10 > 0.0
            ),
            "eta_b_window": sum(
                1 for r in rows
                if r.eta_b_x1e10 is not None
                and math.isfinite(r.eta_b_x1e10)
                and (0.25 * obs_x1e10 <= r.eta_b_x1e10 <= 4.0 * obs_x1e10)
            ),
            "desi_dr2_pass": sum(1 for r in rows if r.desi_status == "DESI"),
            "planck_pass": sum(1 for r in rows if r.desi_status in ("DESI", "LENS", "PLK18")),
            "klz_pass": sum(1 for r in rows if r.mbb_status in ("KLZ-B", "LEG1k", "<LEG1k")),
            "legend1k_testable": sum(1 for r in rows if r.mbb_status == "LEG1k"),
        }

    return {"NO": _tally(no_fits), "IO": _tally(io_fits)}


async def collect_postgres_snapshot(
    dsn: str,
    *,
    top_k: int = 10,
    include_refuted: bool = False,
) -> DashboardSnapshot:
    if psycopg is None or dict_row is None:
        raise ImportError("Install psycopg v3 (`pip install 'psycopg[binary]'`) for PostgreSQL mode.")

    async with await psycopg.AsyncConnection.connect(dsn) as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            # 1. Artifact epistemic matrix
            await cur.execute(
                """
                SELECT artifact_kind::TEXT AS kind,
                       epistemic_state::TEXT AS state,
                       COUNT(*)::INT AS cnt
                  FROM blackboard_artifacts
                 GROUP BY artifact_kind, epistemic_state
                 ORDER BY artifact_kind, epistemic_state
                """
            )
            artifact_matrix: dict[str, dict[str, int]] = {}
            for r in await cur.fetchall():
                artifact_matrix.setdefault(r["kind"], {})[r["state"]] = int(r["cnt"])

            # 2. Verification job queue status
            await cur.execute("SELECT status, COUNT(*)::INT AS cnt FROM verification_jobs GROUP BY status")
            job_queue_counts = {r["status"]: int(r["cnt"]) for r in await cur.fetchall()}

            # 3. Unconsumed counterexample_feedback backlog
            await cur.execute(
                """
                SELECT violation_code, COUNT(*)::INT AS cnt
                  FROM counterexample_feedback
                 WHERE NOT consumed_by_training
                 GROUP BY violation_code
                 ORDER BY cnt DESC, violation_code ASC
                """
            )
            unconsumed_fb = {r["violation_code"]: int(r["cnt"]) for r in await cur.fetchall()}

            await cur.execute("SELECT to_regclass('artifact_blobs') IS NOT NULL AS has_blobs")
            has_blobs_row = await cur.fetchone()
            has_blobs = bool(has_blobs_row["has_blobs"]) if has_blobs_row is not None else False

            # 4. Top NO vs IO Spin(10) Yukawa fits (joining UV bridge + verified child RG_FLOW_LIFT + blobs)
            state_filter = (
                ""
                if include_refuted
                else "AND uv.epistemic_state IN ('NUMERICAL_PASS', 'SYMBOLIC_PASS', 'FORMALLY_PROVEN')"
            )
            rg_state_filter = (
                ""
                if include_refuted
                else "AND r.epistemic_state IN ('NUMERICAL_PASS', 'SYMBOLIC_PASS', 'FORMALLY_PROVEN')"
            )
            blob_join_sql = (
                """
                LEFT JOIN LATERAL (
                    SELECT COUNT(*)::INT AS blob_cnt
                      FROM artifact_blob_links bl
                     WHERE bl.artifact_hash IN (uv.canonical_hash, rg.canonical_hash)
                ) b_agg ON TRUE
                """
                if has_blobs
                else "LEFT JOIN LATERAL (SELECT 0::INT AS blob_cnt) b_agg ON TRUE"
            )

            per_ordering_limit = max(100, int(top_k) * 10)
            await cur.execute(
                f"""
                WITH ranked_fits AS (
                    SELECT uv.canonical_hash,
                           uv.epistemic_state::TEXT AS epistemic_state,
                           uv.model_version,
                           uv.ood_regime_tag,
                           uv.residual_l2           AS uv_residual_l2,
                           uv.payload->'symbol_dictionary' AS uv_sym_dict,
                           rg.canonical_hash        AS rg_hash,
                           rg.epistemic_state::TEXT AS rg_state,
                           rg.residual_l2           AS rg_residual_l2,
                           rg.payload->'symbol_dictionary' AS rg_sym_dict,
                           COALESCE(b_agg.blob_cnt, 0) AS linked_blobs,
                           ROW_NUMBER() OVER (
                               PARTITION BY (
                                   CASE
                                       WHEN COALESCE(
                                           (uv.payload->'symbol_dictionary'->'Yukawa_Neutrino_Ordering'->'value'->>'p')::NUMERIC,
                                           (rg.payload->'symbol_dictionary'->'RG_Neutrino_Ordering'->'value'->>'p')::NUMERIC
                                       ) < 0 THEN 'IO'
                                       WHEN COALESCE(
                                           (uv.payload->'symbol_dictionary'->'Yukawa_Neutrino_Ordering'->'value'->>'p')::NUMERIC,
                                           (rg.payload->'symbol_dictionary'->'RG_Neutrino_Ordering'->'value'->>'p')::NUMERIC
                                       ) > 0 THEN 'NO'
                                       WHEN upper(uv.model_version || '_' || uv.ood_regime_tag) ~ '(^|[|_])IO($|[|_])' THEN 'IO'
                                       ELSE 'NO'
                                   END
                               )
                               ORDER BY epistemic_state_rank(uv.epistemic_state) DESC,
                                        COALESCE(rg.residual_l2, uv.residual_l2) ASC NULLS LAST,
                                        uv.updated_at DESC
                           ) AS ord_rn
                      FROM blackboard_artifacts uv
                      LEFT JOIN LATERAL (
                          SELECT r.canonical_hash, r.epistemic_state, r.residual_l2, r.payload
                            FROM blackboard_artifacts r
                           WHERE r.artifact_kind = 'BRIDGE_MORPHISM'
                             AND r.payload->>'morphism_kind' = 'RG_FLOW_LIFT'
                             AND r.payload->>'source_hash' = uv.canonical_hash
                             {rg_state_filter}
                           ORDER BY epistemic_state_rank(r.epistemic_state) DESC,
                                    r.residual_l2 ASC NULLS LAST,
                                    r.updated_at DESC
                           LIMIT 1
                      ) rg ON TRUE
                      {blob_join_sql}
                     WHERE uv.artifact_kind = 'BRIDGE_MORPHISM'
                       AND uv.payload->'symbol_dictionary' ? 'Yukawa_Chi2_Total'
                       {state_filter}
                )
                SELECT canonical_hash, epistemic_state, model_version, ood_regime_tag,
                       uv_residual_l2, uv_sym_dict, rg_hash, rg_state,
                       rg_residual_l2, rg_sym_dict, linked_blobs
                  FROM ranked_fits
                 WHERE ord_rn <= %s
                """,
                (per_ordering_limit,),
            )
            raw_fits = await cur.fetchall()

            all_no_fits: list[YukawaFitRow] = []
            all_io_fits: list[YukawaFitRow] = []

            for r in raw_fits:
                uv_dict = r["uv_sym_dict"] if isinstance(r["uv_sym_dict"], dict) else {}
                rg_dict = r["rg_sym_dict"] if isinstance(r["rg_sym_dict"], dict) else {}

                ord_val = _first_not_none(
                    _ast_rat_float(uv_dict, "Yukawa_Neutrino_Ordering"),
                    _ast_rat_float(rg_dict, "RG_Neutrino_Ordering"),
                )
                if ord_val is not None:
                    ordering: NeutrinoOrdering = "IO" if ord_val < 0 else "NO"
                else:
                    tag_u = f"{r['model_version']}_{r['ood_regime_tag']}".upper()
                    ordering = "IO" if ("_IO_" in tag_u or tag_u.endswith("_IO") or "|IO|" in tag_u) else "NO"

                chi2_gut = _ast_rat_float(uv_dict, "Yukawa_Chi2_Total")
                if chi2_gut is None and r["uv_residual_l2"] is not None:
                    v_gut = float(r["uv_residual_l2"])
                    chi2_gut = v_gut if math.isfinite(v_gut) else None
                chi2_mz = _ast_rat_float(rg_dict, "RG_MZ_Chi2_Total")
                if chi2_mz is None and r["rg_residual_l2"] is not None:
                    v_mz = float(r["rg_residual_l2"])
                    chi2_mz = v_mz if math.isfinite(v_mz) else None

                sum_mnu_mev = _first_not_none(
                    _ast_rat_float(rg_dict, "Cosmo_Sum_Mnu_meV"),
                    _ast_rat_float(uv_dict, "Yukawa_Sum_Mnu_meV"),
                )

                m_bb_mev = _first_not_none(
                    _ast_rat_float(rg_dict, "Cosmo_M_BetaBeta_meV"),
                    _ast_rat_float(rg_dict, "RG_IR_M_BetaBeta_meV"),
                    _ast_rat_float(uv_dict, "Yukawa_M_BetaBeta_meV"),
                )

                log10_mi = _ast_rat_float(rg_dict, "GUT_Log10_M_I_GeV")
                log10_mgut = _ast_rat_float(rg_dict, "GUT_Log10_M_GUT_GeV")
                log10_taup = _ast_rat_float(rg_dict, "Proton_Log10_Tau_e_pi0_Yr")
                eta_b_10 = _ast_rat_float(rg_dict, "Lepto_Eta_B_x1e10")
                reg_f = _ast_rat_float(rg_dict, "Lepto_Flavor_Regime")

                fit_row = YukawaFitRow(
                    artifact_hash=r["canonical_hash"].strip(),
                    ordering=ordering,
                    epistemic_state=r["epistemic_state"],
                    model_version=r["model_version"],
                    ood_regime_tag=r["ood_regime_tag"],
                    chi2_gut=chi2_gut,
                    chi2_mz=chi2_mz,
                    max_abs_y=_ast_rat_float(uv_dict, "Yukawa_Max_Abs_Coupling"),
                    type_ii_frac=_ast_rat_float(uv_dict, "Yukawa_TypeII_Fraction"),
                    log10_mr1=_first_not_none(
                        _ast_rat_float(rg_dict, "Lepto_Log10_MR1_GeV"),
                        _ast_rat_float(uv_dict, "Yukawa_Log10_MR1_GeV"),
                    ),
                    sum_mnu_mev=sum_mnu_mev,
                    m_bb_mev=m_bb_mev,
                    delta_cp_deg=_ast_rat_float(uv_dict, "Yukawa_PMNS_DeltaCP_Deg"),
                    min_lambda=_ast_rat_float(rg_dict, "RG_Min_Higgs_Lambda") if rg_dict else None,
                    linked_blobs=int(r["linked_blobs"]),
                    log10_m_i_gev=log10_mi,
                    log10_m_gut_gev=log10_mgut,
                    log10_tau_p_yr=log10_taup,
                    proton_status=_classify_proton_tag(log10_taup),
                    eta_b_x1e10=eta_b_10,
                    lepto_regime=int(round(reg_f)) if reg_f is not None else None,
                    desi_status=_classify_desi_tag(sum_mnu_mev, ordering=ordering),
                    mbb_status=_classify_mbb_tag(m_bb_mev),
                    rg_epistemic_state=r["rg_state"],
                )
                (all_io_fits if ordering == "IO" else all_no_fits).append(fit_row)

            def _fit_sort_key(row: YukawaFitRow) -> tuple[int, float, float]:
                rank = {"FORMALLY_PROVEN": 0, "SYMBOLIC_PASS": 1, "NUMERICAL_PASS": 2, "CONJECTURED": 3, "REFUTED": 4}
                return (
                    rank.get(row.epistemic_state, 9),
                    _finite_or_inf(row.chi2_mz),
                    _finite_or_inf(row.chi2_gut),
                )

            all_no_fits = sorted(all_no_fits, key=_fit_sort_key)
            all_io_fits = sorted(all_io_fits, key=_fit_sort_key)
            no_fits = all_no_fits[:top_k]
            io_fits = all_io_fits[:top_k]

            # 5. Recent verification_certificates
            await cur.execute(
                """
                SELECT c.cert_id,
                       c.target_hash,
                       a.artifact_kind::TEXT      AS artifact_kind,
                       a.ood_regime_tag,
                       c.verifier_engine::TEXT    AS engine,
                       c.verdict::TEXT            AS verdict,
                       COALESCE(c.granted_state::TEXT, '-') AS granted_state,
                       COALESCE(array_length(c.checked_axioms, 1), 0)::INT AS axiom_count,
                       c.elapsed_ms,
                       c.created_at::TEXT         AS created_at
                  FROM verification_certificates c
                  JOIN blackboard_artifacts a ON a.canonical_hash = c.target_hash
                 ORDER BY (c.granted_state = 'FORMALLY_PROVEN') DESC NULLS LAST,
                          c.created_at DESC
                 LIMIT %s
                """,
                (max(12, top_k),),
            )
            recent_certs = [
                {**dict(r), "target_hash": r["target_hash"].strip()} for r in await cur.fetchall()
            ]

            # 6. Cross-model ExprAST collisions
            await cur.execute(
                """
                SELECT expr_hash,
                       artifact_count::INT AS artifact_count,
                       artifact_kinds,
                       producers,
                       artifact_hashes,
                       canonical_ast
                  FROM v_cross_module_invariant_matches
                 ORDER BY artifact_count DESC
                 LIMIT %s
                """,
                (top_k,),
            )
            cross_matches: list[dict[str, Any]] = []
            for r in await cur.fetchall():
                try:
                    expr_str = ast_to_gap(ExprAST.model_validate(r["canonical_ast"]))
                except Exception:
                    expr_str = json.dumps(r["canonical_ast"])[:60]
                cross_matches.append({
                    "expr_hash": r["expr_hash"].strip(),
                    "artifact_count": int(r["artifact_count"]),
                    "artifact_kinds": list(r["artifact_kinds"]),
                    "producers": list(r["producers"]),
                    "artifact_hashes": [h.strip() for h in r["artifact_hashes"]],
                    "expr_readable": expr_str,
                })

            # 7. Off-blackboard artifact_blobs summary
            blob_summary: dict[str, Any] = {"available": has_blobs, "by_kind": {}, "total_bytes": 0, "unlinked_blobs": 0}
            if has_blobs:
                await cur.execute(
                    """
                    SELECT blob_kind::TEXT AS kind,
                           storage_format,
                           COUNT(*)::INT   AS cnt,
                           COALESCE(SUM(byte_size), 0)::BIGINT AS total_bytes
                      FROM artifact_blobs
                     GROUP BY blob_kind, storage_format
                     ORDER BY blob_kind, storage_format
                    """
                )
                total_b = 0
                for r in await cur.fetchall():
                    key = f"{r['kind']} ({r['storage_format']})"
                    blob_summary["by_kind"][key] = {"count": int(r["cnt"]), "bytes": int(r["total_bytes"])}
                    total_b += int(r["total_bytes"])
                blob_summary["total_bytes"] = total_b

                await cur.execute(
                    """
                    SELECT COUNT(*)::INT AS orphan_cnt
                      FROM artifact_blobs b
                     WHERE NOT EXISTS (
                         SELECT 1 FROM artifact_blob_links l WHERE l.blob_hash = b.blob_hash
                     )
                    """
                )
                orphan_row = await cur.fetchone()
                blob_summary["unlinked_blobs"] = int(orphan_row["orphan_cnt"]) if orphan_row is not None else 0

    return DashboardSnapshot(
        mode="postgres",
        source_label=_redact_dsn(dsn),
        generated_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        artifact_matrix=artifact_matrix,
        job_queue_counts=job_queue_counts,
        unconsumed_feedback_by_code=unconsumed_fb,
        no_fits=no_fits,
        io_fits=io_fits,
        no_vs_io_verdict=_compute_no_vs_io_verdict(all_no_fits, all_io_fits),
        pheno_gate_rollup=_compute_pheno_rollup(all_no_fits, all_io_fits),
        recent_certificates=recent_certs,
        cross_model_matches=cross_matches,
        blob_summary=blob_summary,
    )

# =============================================================================
# 3. Offline LocalArtifactStore Collector (Zero-Database Inspection Mode)
# =============================================================================

def _infer_ordering_from_label(label: str) -> NeutrinoOrdering:
    tokens = {t.upper() for t in label.replace("|", "_").replace("-", "_").split("_")}
    return "IO" if "IO" in tokens else "NO"

def _infer_chain_from_label(
    label: str, default_chain: IntermediateChain = "PS_422"
) -> IntermediateChain:
    u = label.upper()
    chains: tuple[IntermediateChain, ...] = ("PS_422D", "LR_3221D", "PS_422", "LR_3221")
    for ch in chains:
        if ch in u:
            return ch
    return default_chain

def _score_gut_boundary_offline(
    b: GUTYukawaBoundaryExport, ordering: NeutrinoOrdering
) -> dict[str, Any]:
    """
    Pure-NumPy NO/IO GUT observable & chi2 scorer delegating flavor/Autonne-Takagi
    extraction directly to ``rg_gauge_yukawa.extract_low_energy_observables``.
    """
    tgt = GUTTargetBenchmarks.nufit60(ordering)
    v_ew = b.v_ew_gev

    M_nu_ev = b.M_nu_light_ev
    if float(np.max(np.abs(M_nu_ev))) < 1e-25 and float(np.linalg.norm(b.M_R_gev)) > 0:
        M_nu_D = v_ew * b.Y_nu
        U_r, s_r, Vh_r = np.linalg.svd(b.M_R_gev.astype(np.complex128))
        s_inv = s_r / (s_r * s_r + 1e-12)
        M_R_inv = (Vh_r.conj().T * s_inv[np.newaxis, :]) @ U_r.conj().T
        M_nu_gev = b.M_L_gev - M_nu_D @ M_R_inv @ M_nu_D.T
        M_nu_ev = 1e9 * 0.5 * (M_nu_gev + M_nu_gev.T)
    else:
        M_nu_ev = 0.5 * (M_nu_ev + M_nu_ev.T).astype(np.complex128)

    W_nu = -(M_nu_ev * 1e-9) / (v_ew ** 2)
    st = CoupledRGState(
        scale_log_mu=0.0,
        g1=0.0,
        g2=0.0,
        g3=0.0,
        lam=0.0,
        Y_u=b.Y_u.astype(np.complex128),
        Y_d=b.Y_d.astype(np.complex128),
        Y_e=b.Y_e.astype(np.complex128),
        Y_nu=np.zeros((3, 0), dtype=np.complex128),
        M_R=np.zeros((0, 0), dtype=np.complex128),
        W_nu=W_nu,
    )
    obs = extract_low_energy_observables(st, v_ew_gev=v_ew, M_L_gev=None, ordering=ordering)
    mR = np.linalg.svd(b.M_R_gev.astype(np.complex128), compute_uv=False)[::-1]

    dm21_sq = float(obs["dm21_sq_ev2"])
    dm3l_sq = float(obs["dm3l_sq_ev2"])

    def _log_pull(pred: Sequence[float], ref: Sequence[float], rel: Sequence[float]) -> float:
        return sum(
            ((math.log(max(float(p), 1e-30)) - math.log(t)) / s) ** 2
            for p, t, s in zip(pred, ref, rel, strict=True)
        )

    chi2 = (
        _log_pull(obs["m_u_gev"], tgt.m_u_gev, tgt.rel_err_u)
        + _log_pull(obs["m_d_gev"], tgt.m_d_gev, tgt.rel_err_d)
        + _log_pull(obs["m_e_gev"], tgt.m_e_gev, tgt.rel_err_e)
        + ((float(obs["ckm_s12"]) - tgt.ckm_s12) / tgt.err_ckm_s12) ** 2
        + ((float(obs["ckm_s23"]) - tgt.ckm_s23) / tgt.err_ckm_s23) ** 2
        + ((float(obs["ckm_s13"]) - tgt.ckm_s13) / tgt.err_ckm_s13) ** 2
        + ((float(obs["ckm_J"]) - tgt.ckm_J) / tgt.err_ckm_J) ** 2
        + ((math.log(max(dm21_sq, 1e-30)) - math.log(tgt.dm21_sq_ev2)) / (tgt.err_dm21_sq / tgt.dm21_sq_ev2)) ** 2
        + ((math.log(max(abs(dm3l_sq), 1e-30)) - math.log(abs(tgt.dm3l_sq_ev2))) / (tgt.err_dm3l_sq / abs(tgt.dm3l_sq_ev2))) ** 2
        + ((float(obs["pmns_sin2_12"]) - tgt.pmns_sin2_12) / tgt.err_pmns_sin2_12) ** 2
        + ((float(obs["pmns_sin2_23"]) - tgt.pmns_sin2_23) / tgt.err_pmns_sin2_23) ** 2
        + ((float(obs["pmns_sin2_13"]) - tgt.pmns_sin2_13) / tgt.err_pmns_sin2_13) ** 2
    )

    m_l_ev = b.M_L_gev * 1e9
    norm_l = float(np.linalg.norm(m_l_ev))
    norm_1 = float(np.linalg.norm(M_nu_ev - m_l_ev))
    max_y = max(
        float(np.max(np.abs(b.Y_u))),
        float(np.max(np.abs(b.Y_d))),
        float(np.max(np.abs(b.Y_e))),
        float(np.max(np.abs(b.Y_nu))),
    )
    return {
        "chi2_gut": chi2,
        "max_abs_y": max_y,
        "type_ii_frac": norm_l / (norm_l + norm_1 + 1e-30),
        "log10_mr1": math.log10(max(float(mR[0]), 1.0)),
        "sum_mnu_mev": 1e3 * float(sum(float(x) for x in obs["m_nu_ev"])),
        "m_bb_mev": 1e3 * float(obs["m_betabeta_ev"]),
        "delta_cp_deg": float(obs["pmns_delta_deg"]),
    }

def collect_offline_blob_snapshot(
    blob_dir: str | Path,
    *,
    top_k: int = 10,
    verify_blobs: bool = False,
    default_chain: IntermediateChain = "PS_422",
) -> DashboardSnapshot:
    store = LocalArtifactStore(blob_dir)
    hashes = store.list_blob_hashes()

    by_kind: dict[str, dict[str, int]] = {}
    total_bytes = 0
    corrupt_count = 0
    eval_error_count = 0
    all_no_fits: list[YukawaFitRow] = []
    all_io_fits: list[YukawaFitRow] = []
    rg_cert_summaries: list[dict[str, Any]] = []

    # Cache 2-loop unification solutions per intermediate chain across blobs
    unif_cache: dict[IntermediateChain, TwoStageUnificationResult] = {}

    def _get_unif(ch: IntermediateChain) -> TwoStageUnificationResult:
        if ch not in unif_cache:
            unif_cache[ch] = solve_two_stage_unification(chain=ch, loop_order=2)
        return unif_cache[ch]

    for h in hashes:
        blob_kind_label = "UNKNOWN"
        try:
            rec = store.get_record(h)
            blob_kind_label = rec.blob_kind
            k_key = f"{rec.blob_kind} ({rec.storage_format})"
            entry = by_kind.setdefault(k_key, {"count": 0, "bytes": 0})
            entry["count"] += 1
            entry["bytes"] += rec.byte_size
            total_bytes += rec.byte_size
            if rec.blob_kind == "GUT_YUKAWA_BOUNDARY":
                b = store.load_gut_boundary(h, verify_hash=verify_blobs)
                ordering = _infer_ordering_from_label(b.config_label)
                chain = _infer_chain_from_label(b.config_label, default_chain)
                sc = _score_gut_boundary_offline(b, ordering)

                unif = _get_unif(chain)
                pdecay = compute_proton_decay_e_pi0(unif, boundary=b)
                log10_taup = math.log10(max(pdecay.tau_e_pi0_yr, 1.0))

                eta_b_10: float | None = None
                lepto_reg: int | None = None
                if b.M_R_gev.shape == (3, 3) and b.Y_nu.shape == (3, 3) and float(np.linalg.norm(b.M_R_gev)) > 0:
                    lepto = evaluate_flavored_leptogenesis(b, solver_mode="boltzmann_ode")
                    eta_b_10 = lepto.eta_B_total * 1e10
                    lepto_reg = {"1_flavor": 1, "2_flavor": 2, "3_flavor": 3}[lepto.flavor_regime]

                cosmo = evaluate_cosmology_and_0nubb(b, ordering=ordering)
                sum_mnu_mev = cosmo.sum_m_nu_ev * 1e3
                m_bb_mev = cosmo.m_betabeta_mev

                row = YukawaFitRow(
                    artifact_hash=h,
                    ordering=ordering,
                    epistemic_state="OFFLINE_UV",
                    model_version=b.config_label.split("|")[0],
                    ood_regime_tag=b.config_label,
                    chi2_gut=sc["chi2_gut"],
                    chi2_mz=None,
                    max_abs_y=sc["max_abs_y"],
                    type_ii_frac=sc["type_ii_frac"],
                    log10_mr1=sc["log10_mr1"],
                    sum_mnu_mev=sum_mnu_mev,
                    m_bb_mev=m_bb_mev,
                    delta_cp_deg=sc["delta_cp_deg"],
                    min_lambda=None,
                    linked_blobs=1,
                    log10_m_i_gev=unif.log10_m_i_gev,
                    log10_m_gut_gev=unif.log10_m_gut_gev,
                    log10_tau_p_yr=log10_taup,
                    proton_status=_classify_proton_tag(log10_taup),
                    eta_b_x1e10=eta_b_10,
                    lepto_regime=lepto_reg,
                    desi_status=_classify_desi_tag(sum_mnu_mev, ordering=ordering),
                    mbb_status=_classify_mbb_tag(m_bb_mev),
                )
                (all_io_fits if ordering == "IO" else all_no_fits).append(row)

            elif rec.blob_kind == "COUPLED_RG_RESULT":
                rg = store.load_coupled_rg_result(h, verify_hash=verify_blobs)
                obs = rg.final_observables
                ordering_rg: NeutrinoOrdering = "IO" if obs.get("ordering") == "IO" else "NO"
                if "dm3l_sq_ev2" not in obs and "dm31_sq_ev2" in obs:
                    obs = {**obs, "ordering": ordering_rg, "dm3l_sq_ev2": obs["dm31_sq_ev2"]}
                chi2_mz, _ = score_mz_observables(obs, LowEnergyMZBenchmarks.nufit60(ordering_rg))
                if any(not math.isfinite(s.lam) for s in rg.states):
                    min_lam: float | None = None
                else:
                    min_lam = min((s.lam for s in rg.states), default=None)

                m_nu_raw = obs.get("m_nu_ev")
                sum_mnu_mev_rg: float | None = (
                    1e3 * sum(float(x) for x in m_nu_raw) if m_nu_raw else None
                )
                m_bb_raw = obs.get("m_betabeta_ev")
                m_bb_mev_rg: float | None = (
                    1e3 * float(m_bb_raw) if m_bb_raw is not None else None
                )
                delta_cp_raw = obs.get("pmns_delta_deg")
                delta_cp_rg: float | None = (
                    float(delta_cp_raw) if delta_cp_raw is not None else None
                )

                # Evaluate flavored leptogenesis from the lowest 3-RHN RG state if present
                eta_b_10_rg: float | None = None
                lepto_reg_rg: int | None = None
                three_rhn = [s for s in rg.states if s.n_active_rhn == 3]
                if three_rhn:
                    st3 = three_rhn[-1]
                    synth_b = GUTYukawaBoundaryExport(
                        bridge_hash=h, config_label=f"rg_{ordering_rg}", v_ew_gev=174.104,
                        Y_u=st3.Y_u, Y_d=st3.Y_d, Y_e=st3.Y_e, Y_nu=st3.Y_nu,
                        M_R_gev=st3.M_R, M_L_gev=np.zeros((3, 3), dtype=np.complex128),
                        M_nu_light_ev=np.zeros((3, 3), dtype=np.complex128),
                    )
                    lepto_rg = evaluate_flavored_leptogenesis(synth_b, rg_result=rg, solver_mode="boltzmann_ode")
                    eta_b_10_rg = lepto_rg.eta_B_total * 1e10
                    lepto_reg_rg = {"1_flavor": 1, "2_flavor": 2, "3_flavor": 3}[lepto_rg.flavor_regime]

                # Do not mix unrelated default_chain M_I / tau_p with a standalone RG blob's M_GUT
                log10_mgut_rg: float | None = (
                    math.log10(max(rg.states[0].mu_gev, 1.0)) if rg.states else None
                )

                row = YukawaFitRow(
                    artifact_hash=h,
                    ordering=ordering_rg,
                    epistemic_state="OFFLINE_RG2" if rg.loop_order == 2 else "OFFLINE_RG1",
                    model_version=f"coupled_rg_{rg.loop_order}L",
                    ood_regime_tag=f"rhn={len(rg.thresholds)}|{ordering_rg}",
                    chi2_gut=None,
                    chi2_mz=chi2_mz,
                    max_abs_y=None,
                    type_ii_frac=None,
                    log10_mr1=None,
                    sum_mnu_mev=sum_mnu_mev_rg,
                    m_bb_mev=m_bb_mev_rg,
                    delta_cp_deg=delta_cp_rg,
                    min_lambda=min_lam,
                    linked_blobs=1,
                    log10_m_i_gev=None,
                    log10_m_gut_gev=log10_mgut_rg,
                    log10_tau_p_yr=None,
                    proton_status="-",
                    eta_b_x1e10=eta_b_10_rg,
                    lepto_regime=lepto_reg_rg,
                    desi_status=_classify_desi_tag(sum_mnu_mev_rg, ordering=ordering_rg),
                    mbb_status=_classify_mbb_tag(m_bb_mev_rg),
                )
                (all_io_fits if ordering_rg == "IO" else all_no_fits).append(row)
                rg_cert_summaries.append({
                    "cert_id": len(rg_cert_summaries) + 1,
                    "target_hash": h,
                    "artifact_kind": "COUPLED_RG_RESULT",
                    "ood_regime_tag": f"{ordering_rg}|loop={rg.loop_order}|rhn={len(rg.thresholds)}",
                    "engine": "OFFLINE_SCRUB" if verify_blobs else "LOCAL_STORE",
                    "verdict": "FAIL" if rg.hit_landau_pole else "PASS",
                    "granted_state": f"chi2_MZ={chi2_mz:.1f}",
                    "axiom_count": len(rg.thresholds),
                    "elapsed_ms": None,
                })

            elif rec.blob_kind == "JET_TRAJECTORY_ENSEMBLE" and verify_blobs:
                store.load_jet_trajectories(h, verify_hash=True)
        except (BlobIntegrityError, json.JSONDecodeError, KeyError) as exc:
            corrupt_count += 1
            rg_cert_summaries.append({
                "cert_id": len(rg_cert_summaries) + 1,
                "target_hash": h,
                "artifact_kind": blob_kind_label,
                "ood_regime_tag": str(exc)[:40],
                "engine": "SHA256_SCRUB",
                "verdict": "FAIL",
                "granted_state": "CORRUPT",
                "axiom_count": 0,
                "elapsed_ms": None,
            })
        except Exception as exc:
            eval_error_count += 1
            rg_cert_summaries.append({
                "cert_id": len(rg_cert_summaries) + 1,
                "target_hash": h,
                "artifact_kind": blob_kind_label,
                "ood_regime_tag": str(exc)[:40],
                "engine": "OFFLINE_EVAL",
                "verdict": "FAIL",
                "granted_state": "EVAL_ERROR",
                "axiom_count": 0,
                "elapsed_ms": None,
            })

    def _off_sort(row: YukawaFitRow) -> tuple[float, float]:
        return (_finite_or_inf(row.chi2_mz), _finite_or_inf(row.chi2_gut))

    all_no_fits = sorted(all_no_fits, key=_off_sort)
    all_io_fits = sorted(all_io_fits, key=_off_sort)
    no_fits = all_no_fits[:top_k]
    io_fits = all_io_fits[:top_k]

    return DashboardSnapshot(
        mode="offline_blobs",
        source_label=str(Path(blob_dir).resolve()),
        generated_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        artifact_matrix={k: {"STORED": v["count"]} for k, v in by_kind.items()},
        job_queue_counts={},
        unconsumed_feedback_by_code={},
        no_fits=no_fits,
        io_fits=io_fits,
        no_vs_io_verdict=_compute_no_vs_io_verdict(all_no_fits, all_io_fits),
        pheno_gate_rollup=_compute_pheno_rollup(all_no_fits, all_io_fits),
        recent_certificates=rg_cert_summaries[: max(12, top_k)],
        cross_model_matches=[],
        blob_summary={
            "available": True,
            "by_kind": by_kind,
            "total_bytes": total_bytes,
            "unlinked_blobs": 0,
            "verified_sha256": verify_blobs,
            "corrupt_count": corrupt_count,
            "eval_error_count": eval_error_count,
        },
    )

# =============================================================================
# 4. Terminal Dashboard Renderer (Surfacing Unification, tau_p, eta_B, DESI, KLZ)
# =============================================================================

def render_dashboard_text(snap: DashboardSnapshot) -> str:
    out: list[str] = []
    bar = "=" * 124
    out.append(bar)
    out.append(
        f" SYMBOLIC PHYSICS BLACKBOARD DASHBOARD  |  mode={snap.mode}  |  {snap.generated_at_utc}"
    )
    out.append(f" source: {_strip_ansi(snap.source_label)}")
    out.append(bar)

    # 1. Artifact / Epistemic Status Summary
    out.append("\n[1] ARTIFACTS & EPISTEMIC STATE SUMMARY")
    if snap.mode == "postgres":
        states = ["CONJECTURED", "NUMERICAL_PASS", "SYMBOLIC_PASS", "FORMALLY_PROVEN", "REFUTED"]
        rows = [
            [kind, *(str(counts.get(s, 0)) for s in states), str(sum(counts.values()))]
            for kind, counts in sorted(snap.artifact_matrix.items())
        ]
        out.append(_render_table(["Kind", "CONJ", "NUM", "SYM", "PROVEN", "REFUTED", "TOTAL"], rows, right_align={1, 2, 3, 4, 5, 6}))
        if snap.job_queue_counts:
            out.append(
                "  Verification jobs  : "
                + ", ".join(f"{_strip_ansi(str(k))}={v}" for k, v in sorted(snap.job_queue_counts.items()))
            )
        if snap.unconsumed_feedback_by_code:
            out.append(
                "  Pending feedback   : "
                + ", ".join(f"{_strip_ansi(str(k))}={v}" for k, v in snap.unconsumed_feedback_by_code.items())
            )
    else:
        rows = [[k, str(v.get("STORED", 0))] for k, v in sorted(snap.artifact_matrix.items())]
        out.append(_render_table(["Blob Kind (Format)", "Count"], rows, right_align={1}))

    # 2. NO vs IO Spin(10) Leaderboard With Unification, tau_p, eta_B, DESI & KLZ/LEGEND
    v = snap.no_vs_io_verdict
    r_no = snap.pheno_gate_rollup.get("NO", {})
    r_io = snap.pheno_gate_rollup.get("IO", {})
    out.append("\n[2] SPIN(10) YUKAWA & PHENOMENOLOGY LEADERBOARD: NO vs IO")
    out.append(
        f"  Verdict: {v['verdict']}  "
        f"(NO best={_fmt_num(v['best_no_chi2'])}, IO best={_fmt_num(v['best_io_chi2'])})"
    )
    out.append(
        f"  Gates  : NO [SK={r_no.get('super_k_pass', 0)}/{r_no.get('proton_evaluated', r_no.get('total', 0))}, "
        f"etaB>0={r_no.get('eta_b_pos', 0)}, DESI={r_no.get('desi_dr2_pass', 0)}, KLZ={r_no.get('klz_pass', 0)}]  |  "
        f"IO [SK={r_io.get('super_k_pass', 0)}/{r_io.get('proton_evaluated', r_io.get('total', 0))}, "
        f"etaB>0={r_io.get('eta_b_pos', 0)}, DESI={r_io.get('desi_dr2_pass', 0)}, KLZ={r_io.get('klz_pass', 0)}, "
        f"LEG1k={r_io.get('legend1k_testable', 0)}]"
    )

    fit_headers = [
        "Hash", "State", "Config / Tag", "c2_GUT", "c2_MZ",
        "lgM_I", "lgMGUT", "lgTauP", "SK/HK", "etaB(e-10)",
        "sum_nu", "DESI", "m_bb", "KLZ/LEG",
    ]
    for title, fit_list in [("Normal Ordering (NO)", snap.no_fits), ("Inverted Ordering (IO)", snap.io_fits)]:
        out.append(f"\n  -- {title} --")
        f_rows = [
            [
                r.artifact_hash[:8],
                r.epistemic_state[:10],
                r.ood_regime_tag[:22],
                _fmt_num(r.chi2_gut, ".1f"),
                _fmt_num(r.chi2_mz, ".1f"),
                _fmt_num(r.log10_m_i_gev, ".2f"),
                _fmt_num(r.log10_m_gut_gev, ".2f"),
                _fmt_num(r.log10_tau_p_yr, ".2f"),
                r.proton_status,
                _fmt_num(r.eta_b_x1e10, "+.2f"),
                _fmt_num(r.sum_mnu_mev, ".1f"),
                r.desi_status,
                _fmt_num(r.m_bb_mev, ".2f"),
                r.mbb_status,
            ]
            for r in fit_list
        ]
        out.append(_render_table(fit_headers, f_rows, right_align={3, 4, 5, 6, 7, 9, 10, 12}))

    # 3. Formal & Symbolic Verification Certificates
    out.append("\n[3] VERIFICATION CERTIFICATES (LEAN 4 FORMALLY_PROVEN & RECENT AUDITS)")
    c_rows = [
        [
            str(c["cert_id"]),
            c["target_hash"][:10],
            c["artifact_kind"][:19],
            c["engine"][:14],
            c["verdict"],
            c["granted_state"][:15],
            str(c["axiom_count"]),
            f"{c['elapsed_ms']}ms" if c.get("elapsed_ms") is not None else "-",
        ]
        for c in snap.recent_certificates
    ]
    out.append(
        _render_table(
            ["ID", "Target", "Kind", "Engine", "Verdict", "State/Detail", "Axioms", "Time"],
            c_rows,
            right_align={0, 6, 7},
        )
    )

    # 4. Cross-Model ExprAST Collisions
    if snap.mode == "postgres":
        out.append("\n[4] CROSS-MODEL EXPRAST INVARIANT COLLISIONS (v_cross_module_invariant_matches)")
        m_rows = [
            [
                m["expr_hash"][:12],
                str(m["artifact_count"]),
                ",".join(m["producers"])[:26],
                ",".join(m["artifact_kinds"])[:28],
                m["expr_readable"][:44],
            ]
            for m in snap.cross_model_matches
        ]
        out.append(_render_table(["ExprHash", "Arts", "Producers", "Kinds", "Canonical Expr"], m_rows, right_align={1}))

    # 5. Off-Blackboard Blob Storage Summary
    bs = snap.blob_summary
    out.append("\n[5] OFF-BLACKBOARD ARTIFACT BLOBS (NPZ / PARQUET)")
    if not bs.get("available"):
        out.append("  artifact_blobs table not installed (run artifact_blobs_migration.sql).")
    else:
        b_rows = [
            [k, str(info["count"]), _fmt_bytes(info["bytes"])]
            for k, info in sorted(bs.get("by_kind", {}).items())
        ]
        out.append(_render_table(["Blob Kind (Format)", "Count", "Size"], b_rows, right_align={1, 2}))
        extra = f"  Total size: {_fmt_bytes(bs.get('total_bytes', 0))}"
        if "unlinked_blobs" in bs and snap.mode == "postgres":
            extra += f"  |  Unlinked orphans: {bs['unlinked_blobs']}"
        if bs.get("verified_sha256"):
            extra += f"  |  SHA-256 scrub corrupt: {bs.get('corrupt_count', 0)}"
        out.append(extra)

    out.append("\n" + bar)
    return "\n".join(out)

# =============================================================================
# 5. Built-In Offline Demo & CLI Entrypoint
# =============================================================================

def _run_self_demo() -> None:
    from intertwiner.rg_gauge_yukawa_blackboard import verify_gut_boundary_at_mz

    def _pdg_pmns(t: GUTTargetBenchmarks) -> np.ndarray:
        s12, c12 = math.sqrt(t.pmns_sin2_12), math.sqrt(1.0 - t.pmns_sin2_12)
        s23, c23 = math.sqrt(t.pmns_sin2_23), math.sqrt(1.0 - t.pmns_sin2_23)
        s13, c13 = math.sqrt(t.pmns_sin2_13), math.sqrt(1.0 - t.pmns_sin2_13)
        emd, epd = np.exp(-1j * t.pmns_delta_cp_rad), np.exp(+1j * t.pmns_delta_cp_rad)
        return np.array([
            [c12 * c13, s12 * c13, s13 * emd],
            [-s12 * c23 - c12 * s23 * s13 * epd, c12 * c23 - s12 * s23 * s13 * epd, s23 * c13],
            [s12 * s23 - c12 * c23 * s13 * epd, -c12 * s23 - s12 * c23 * s13 * epd, c23 * c13],
        ], dtype=np.complex128)

    with tempfile.TemporaryDirectory(prefix="bb_dash_demo_") as tmpdir:
        store = LocalArtifactStore(tmpdir)
        orderings: list[tuple[NeutrinoOrdering, str, float]] = [
            ("NO", "M1|NO|TypeI|PS_422", 1.00),
            ("IO", "M3|IO|TypeI+II|PS_422D", 1.04),
        ]
        for ordering, label, perturb in orderings:
            tgt = GUTTargetBenchmarks.nufit60(ordering)
            U_p = _pdg_pmns(tgt)
            if ordering == "NO":
                m_pdg = [0.002, math.sqrt(0.002**2 + tgt.dm21_sq_ev2), math.sqrt(0.002**2 + tgt.dm3l_sq_ev2)]
            else:
                dm_a = abs(tgt.dm3l_sq_ev2)
                m_pdg = [math.sqrt(0.002**2 + dm_a - tgt.dm21_sq_ev2), math.sqrt(0.002**2 + dm_a), 0.002]
            M_nu_ev = U_p.conj() @ np.diag(m_pdg) @ U_p.conj().T

            b = GUTYukawaBoundaryExport(
                bridge_hash=f"demo_{ordering}",
                config_label=label,
                v_ew_gev=tgt.v_ew_gev,
                Y_u=np.diag([y * perturb for y in tgt.y_u]).astype(np.complex128),
                Y_d=np.diag(tgt.y_d).astype(np.complex128),
                Y_e=np.diag(tgt.y_e).astype(np.complex128),
                Y_nu=np.array([
                    [2e-3 * np.exp(0.7j), 1.5e-2 * np.exp(-0.5j), 4e-2],
                    [6e-3 * np.exp(-1.1j), 3e-2 * np.exp(0.9j), 0.18],
                    [1.1e-2 * np.exp(0.4j), 4.5e-2 * np.exp(-0.3j), 0.42],
                ], dtype=np.complex128),
                M_R_gev=np.diag([2e10, 1e12, 5e13]).astype(np.complex128),
                M_L_gev=np.zeros((3, 3), dtype=np.complex128),
                M_nu_light_ev=M_nu_ev,
            )
            store.put_gut_boundary(b)
            rt = verify_gut_boundary_at_mz(
                b, ordering=ordering, loop_order=2, points_per_segment=15, max_mz_chi2_accept=1e6
            )
            store.put_coupled_rg_result(rt.rg_result)
            store.put_jet_trajectories(list(rt.jet_samples))

        snap = collect_offline_blob_snapshot(tmpdir, top_k=5, verify_blobs=True)
        assert snap.no_vs_io_verdict["no_count"] >= 2 and snap.no_vs_io_verdict["io_count"] >= 2
        assert snap.blob_summary["corrupt_count"] == 0
        print(render_dashboard_text(snap))

async def run_dashboard_cli(args: argparse.Namespace) -> None:
    if not args.dsn and not args.blob_dir:
        await asyncio.to_thread(_run_self_demo)
        return

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, RuntimeError):
            pass

    while not stop_event.is_set():
        try:
            if args.dsn:
                snap = await collect_postgres_snapshot(
                    args.dsn, top_k=args.top, include_refuted=args.include_refuted
                )
            else:
                snap = await asyncio.to_thread(
                    collect_offline_blob_snapshot,
                    args.blob_dir,
                    top_k=args.top,
                    verify_blobs=args.verify_blobs,
                    default_chain=args.chain,
                )

            if args.watch > 0 and not args.json:
                sys.stdout.write("\033[2J\033[H")
            if args.json:
                print(json.dumps(_sanitize_json(asdict(snap)), indent=2, default=str, allow_nan=False))
            else:
                print(render_dashboard_text(snap))
            sys.stdout.flush()
        except asyncio.CancelledError:
            break
        except Exception as exc:
            if args.watch <= 0:
                raise
            print(f"[WARN] Dashboard refresh failed: {exc}", file=sys.stderr)

        if args.watch <= 0:
            break
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=args.watch)
        except TimeoutError:
            pass

_run_cli = run_dashboard_cli

def _positive_int(value: str) -> int:
    iv = int(value)
    if iv < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {iv}")
    return iv

def _non_negative_float(value: str) -> float:
    fv = float(value)
    if not math.isfinite(fv) or fv < 0.0:
        raise argparse.ArgumentTypeError(f"must be a finite float >= 0, got {value!r}")
    return fv

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CLI Inspection Dashboard for Symbolic Physics Blackboard (PostgreSQL & Offline Blobs)"
    )
    parser.add_argument("--dsn", type=str, default=None, help="PostgreSQL DSN")
    parser.add_argument("--blob-dir", type=str, default=None, help="Offline LocalArtifactStore directory")
    parser.add_argument("--chain", type=str, default="PS_422", choices=["PS_422", "PS_422D", "LR_3221", "LR_3221D"], help="Default intermediate chain for offline blob unification/proton decay")
    parser.add_argument("--top", type=_positive_int, default=10, help="Max rows per leaderboard/section")
    parser.add_argument("--include-refuted", action="store_true", help="Include REFUTED fits in PG leaderboard")
    parser.add_argument("--verify-blobs", action="store_true", help="Run SHA-256 integrity scrub in offline mode")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON snapshot")
    parser.add_argument("--watch", type=_non_negative_float, default=0.0, help="Refresh interval in seconds (0 = one-shot)")
    asyncio.run(_run_cli(parser.parse_args()))

