from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

from intertwiner.spin10_leptogenesis_cosmo import (
    DESI_DR2_LCDM_SUM_MNU_EV,
    DESI_DR2_LENSING_SUM_MNU_EV,
    DESI_DR2_W0WA_SUM_MNU_EV,
    ETA_B_PLANCK_OBS,
    KAMLAND_ZEN_800_HIGH_MEV,
    KAMLAND_ZEN_800_LOW_MEV,
    LEGEND_1000_LOW_MEV,
    PLANCK_2018_LCDM_SUM_MNU_EV,
)
from intertwiner.spin10_unification_proton import (
    HYPER_K_10YR_TAU_E_PI0_YR,
    HYPER_K_20YR_TAU_E_PI0_YR,
    SUPER_K_TAU_E_PI0_YR,
)
from intertwiner.spin10_yukawa_observables import NeutrinoOrdering

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|[\x00-\x08\x0b-\x1f\x7f]")
_KV_PASSWORD_RE = re.compile(
    r"(?i)\b((?:ssl)?password\s*=\s*)(?:'(?:\\.|[^'])*'|\"(?:\\.|[^\"])*\"|(?:\\.|[^\s'\"])+)"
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
    dof: int | None = None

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

def _fit_model_group_key(row: YukawaFitRow) -> tuple[str, int | None]:
    """Extract normalized (texture_family_and_seesaw, dof) key for matched NO vs IO comparisons."""
    tag = f"{row.model_version}|{row.ood_regime_tag}".upper()
    if "M3_10_126_120" in tag or "M3" in tag:
        mode = "M3_10_126_120_scpv"
    elif "FULL_10_126_120" in tag:
        mode = "full_10_126_120"
    elif "M1_10_126" in tag or "M1" in tag:
        mode = "M1_10_126"
    else:
        mode = "generic"
    seesaw = "TypeI+II" if ("TYPEI+II" in tag or "_T2" in tag) else "TypeI"
    return (f"{mode}|{seesaw}", row.dof)


def _compute_no_vs_io_verdict(
    no_fits: Sequence[YukawaFitRow], io_fits: Sequence[YukawaFitRow]
) -> dict[str, Any]:
    """
    Compare NO vs IO strictly on the same energy scale (MZ vs MZ or GUT vs GUT),
    preferring matched `(model_family, dof)` groups so raw chi2 is not silently
    compared across models with different parameter counts.
    """
    no_mz = [r for r in no_fits if r.chi2_mz is not None and math.isfinite(r.chi2_mz)]
    io_mz = [r for r in io_fits if r.chi2_mz is not None and math.isfinite(r.chi2_mz)]
    no_gut = [r for r in no_fits if r.chi2_gut is not None and math.isfinite(r.chi2_gut)]
    io_gut = [r for r in io_fits if r.chi2_gut is not None and math.isfinite(r.chi2_gut)]

    comparison_scale: Literal["MZ", "GUT"] | None = None
    best_no: YukawaFitRow | None = None
    best_io: YukawaFitRow | None = None
    s_no: float | None = None
    s_io: float | None = None
    dof_matched = True
    matched_groups: dict[str, dict[str, Any]] = {}

    if no_mz and io_mz:
        comparison_scale = "MZ"
        no_pool, io_pool = no_mz, io_mz
    elif no_gut and io_gut:
        comparison_scale = "GUT"
        no_pool, io_pool = no_gut, io_gut
    else:
        no_pool, io_pool = [], []

    if comparison_scale is not None:
        chi2_attr = "chi2_mz" if comparison_scale == "MZ" else "chi2_gut"
        no_by_grp: dict[tuple[str, int | None], YukawaFitRow] = {}
        io_by_grp: dict[tuple[str, int | None], YukawaFitRow] = {}
        for r in no_pool:
            gk = _fit_model_group_key(r)
            if gk not in no_by_grp or _finite_or_inf(getattr(r, chi2_attr)) < _finite_or_inf(getattr(no_by_grp[gk], chi2_attr)):
                no_by_grp[gk] = r
        for r in io_pool:
            gk = _fit_model_group_key(r)
            if gk not in io_by_grp or _finite_or_inf(getattr(r, chi2_attr)) < _finite_or_inf(getattr(io_by_grp[gk], chi2_attr)):
                io_by_grp[gk] = r

        shared_keys = sorted(set(no_by_grp.keys()) & set(io_by_grp.keys()), key=lambda t: (t[0], -1 if t[1] is None else t[1]))
        for gk in shared_keys:
            rn, ri = no_by_grp[gk], io_by_grp[gk]
            cn, ci = getattr(rn, chi2_attr), getattr(ri, chi2_attr)
            glabel = f"{gk[0]}|dof={gk[1]}" if gk[1] is not None else gk[0]
            matched_groups[glabel] = {
                "best_no_hash": rn.artifact_hash,
                "best_no_chi2": cn,
                "best_io_hash": ri.artifact_hash,
                "best_io_chi2": ci,
                "delta_chi2_io_minus_no": ci - cn,
            }
        if shared_keys:
            best_gk = min(
                shared_keys,
                key=lambda gk: min(
                    _finite_or_inf(getattr(no_by_grp[gk], chi2_attr)),
                    _finite_or_inf(getattr(io_by_grp[gk], chi2_attr)),
                ),
            )
            best_no = no_by_grp[best_gk]
            best_io = io_by_grp[best_gk]
            s_no = getattr(best_no, chi2_attr)
            s_io = getattr(best_io, chi2_attr)
            dof_matched = True
        else:
            best_no = min(no_pool, key=lambda r: _finite_or_inf(getattr(r, chi2_attr)))
            best_io = min(io_pool, key=lambda r: _finite_or_inf(getattr(r, chi2_attr)))
            s_no = getattr(best_no, chi2_attr)
            s_io = getattr(best_io, chi2_attr)
            dof_matched = (
                best_no.dof == best_io.dof and _fit_model_group_key(best_no) == _fit_model_group_key(best_io)
            )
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
        suffix = "" if dof_matched else ", unmatched model/DOF"
        if abs(delta_io_minus_no) < 1.0:
            preferred = f"TIE ({comparison_scale}, |dchi2| < 1{suffix})"
        elif delta_io_minus_no > 0:
            preferred = f"NO favored ({comparison_scale}, dchi2 = +{delta_io_minus_no:.2f}{suffix})"
        else:
            preferred = f"IO favored ({comparison_scale}, dchi2 = +{-delta_io_minus_no:.2f}{suffix})"
    elif s_no is not None and s_io is not None:
        preferred = "INCOMPARABLE_SCALES (MZ vs GUT)"
    elif s_no is not None and math.isfinite(s_no):
        preferred = "NO_ONLY"
    elif s_io is not None and math.isfinite(s_io):
        preferred = "IO_ONLY"

    out: dict[str, Any] = {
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
    if matched_groups:
        out["matched_groups"] = matched_groups
    return out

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
