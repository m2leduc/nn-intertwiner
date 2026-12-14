from __future__ import annotations

import contextlib
import json
import math
import time
from collections.abc import AsyncIterator
from typing import Any

from intertwiner._shared import (
    ast_rat_float as _ast_rat_float,
)
from intertwiner._shared import (
    open_async_pg_connection,
    parse_neutrino_ordering_tag,
    sanitize_json,
)
from intertwiner.blackboard_ast import ExprAST, ast_to_gap
from intertwiner.spin10_yukawa_observables import NeutrinoOrdering

from .models import (
    DashboardSnapshot,
    YukawaFitRow,
    _classify_desi_tag,
    _classify_mbb_tag,
    _classify_proton_tag,
    _compute_no_vs_io_verdict,
    _compute_pheno_rollup,
    _finite_or_inf,
    _first_not_none,
    _redact_dsn,
)

psycopg: Any = None
dict_row: Any = None
try:
    import psycopg as _psycopg
    from psycopg.rows import dict_row as _dict_row

    psycopg = _psycopg
    dict_row = _dict_row
except ImportError:
    pass


async def _fetch_yukawa_fit_rows(
    cur: Any,
    *,
    has_blobs: bool,
    include_refuted: bool,
    top_k: int,
) -> tuple[list[YukawaFitRow], list[YukawaFitRow], list[YukawaFitRow], list[YukawaFitRow]]:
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
        rf"""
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
                                   CASE
                                       WHEN (uv.payload->'symbol_dictionary'->'Yukawa_Neutrino_Ordering'->'value'->>'p') ~ '^-?[0-9]+(\.[0-9]+)?$'
                                       THEN (uv.payload->'symbol_dictionary'->'Yukawa_Neutrino_Ordering'->'value'->>'p')::NUMERIC
                                   END,
                                   CASE
                                       WHEN (rg.payload->'symbol_dictionary'->'RG_Neutrino_Ordering'->'value'->>'p') ~ '^-?[0-9]+(\.[0-9]+)?$'
                                       THEN (rg.payload->'symbol_dictionary'->'RG_Neutrino_Ordering'->'value'->>'p')::NUMERIC
                                   END
                               ) < 0 THEN 'IO'
                               WHEN COALESCE(
                                   CASE
                                       WHEN (uv.payload->'symbol_dictionary'->'Yukawa_Neutrino_Ordering'->'value'->>'p') ~ '^-?[0-9]+(\.[0-9]+)?$'
                                       THEN (uv.payload->'symbol_dictionary'->'Yukawa_Neutrino_Ordering'->'value'->>'p')::NUMERIC
                                   END,
                                   CASE
                                       WHEN (rg.payload->'symbol_dictionary'->'RG_Neutrino_Ordering'->'value'->>'p') ~ '^-?[0-9]+(\.[0-9]+)?$'
                                       THEN (rg.payload->'symbol_dictionary'->'RG_Neutrino_Ordering'->'value'->>'p')::NUMERIC
                                   END
                               ) > 0 THEN 'NO'
                               WHEN upper(uv.model_version || '_' || uv.ood_regime_tag) ~ '(^|[|_])IO($|[|_])' THEN 'IO'
                               ELSE 'NO'
                           END
                       )
                       ORDER BY epistemic_state_rank(uv.epistemic_state) DESC,
                                (rg.residual_l2 IS NOT NULL) DESC,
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
            ordering = parse_neutrino_ordering_tag(f"{r['model_version']}_{r['ood_regime_tag']}")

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
        dof_f = _ast_rat_float(uv_dict, "Yukawa_DOF")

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
            dof=int(round(dof_f)) if dof_f is not None else None,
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
    return no_fits, io_fits, all_no_fits, all_io_fits


async def _fetch_cross_model_matches(cur: Any, *, top_k: int) -> list[dict[str, Any]]:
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
        except (ValueError, TypeError):
            expr_str = json.dumps(sanitize_json(r["canonical_ast"]), allow_nan=False)[:60]
        cross_matches.append({
            "expr_hash": r["expr_hash"].strip(),
            "artifact_count": int(r["artifact_count"]),
            "artifact_kinds": list(r["artifact_kinds"]),
            "producers": list(r["producers"]),
            "artifact_hashes": [h.strip() for h in r["artifact_hashes"]],
            "expr_readable": expr_str,
        })
    return cross_matches

@contextlib.asynccontextmanager
async def _acquire_dashboard_conn(dsn: str, pool: Any = None) -> AsyncIterator[Any]:
    if pool is not None:
        async with pool.connection() as conn:
            yield conn
        return
    async with await open_async_pg_connection(psycopg, dsn) as conn:
        yield conn


async def collect_postgres_snapshot(
    dsn: str,
    *,
    top_k: int = 10,
    include_refuted: bool = False,
    pool: Any = None,
) -> DashboardSnapshot:
    if psycopg is None or dict_row is None:
        raise ImportError("Install psycopg v3 (`pip install 'psycopg[binary]'`) for PostgreSQL mode.")

    async with _acquire_dashboard_conn(dsn, pool=pool) as conn:
        async with contextlib.AsyncExitStack() as stack:
            has_tx = callable(getattr(conn, "transaction", None))
            if has_tx:
                await stack.enter_async_context(conn.transaction())
            cur = await stack.enter_async_context(conn.cursor(row_factory=dict_row))
            if has_tx:
                await cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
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
            no_fits, io_fits, all_no_fits, all_io_fits = await _fetch_yukawa_fit_rows(
                cur, has_blobs=has_blobs, include_refuted=include_refuted, top_k=top_k
            )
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
            cross_matches = await _fetch_cross_model_matches(cur, top_k=top_k)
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
