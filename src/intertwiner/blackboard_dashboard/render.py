from __future__ import annotations

import argparse
import asyncio
import json
import math
import signal
import sys
import tempfile
from dataclasses import asdict

import numpy as np

from intertwiner._shared import (
    open_async_pg_pool,
)
from intertwiner._shared import (
    sanitize_json as _sanitize_json,
)
from intertwiner.off_blackboard_store import LocalArtifactStore
from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport
from intertwiner.spin10_yukawa_observables import GUTTargetBenchmarks, NeutrinoOrdering

from .models import DashboardSnapshot, _fmt_bytes, _fmt_num, _render_table, _strip_ansi
from .offline_collector import collect_offline_blob_snapshot
from .pg_collector import collect_postgres_snapshot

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
        f"  Gates (top-N sample): NO [SK={r_no.get('super_k_pass', 0)}/{r_no.get('proton_evaluated', r_no.get('total', 0))}, "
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
    out.append(
        "  Scope note: DYNAMICAL_INVARIANT FORMALLY_PROVEN certifies ALGEBRAIC_Z Lie-derivative "
        "cancellation over Z (not analytic ODE flow over R)."
    )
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

    import contextlib

    async with contextlib.AsyncExitStack() as stack:
        pool = (
            await stack.enter_async_context(open_async_pg_pool(args.dsn, min_size=1, max_size=2))
            if (args.dsn and args.watch > 0)
            else None
        )
        while not stop_event.is_set():
            try:
                if args.dsn:
                    snap = await collect_postgres_snapshot(
                        args.dsn, top_k=args.top, include_refuted=args.include_refuted, pool=pool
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
