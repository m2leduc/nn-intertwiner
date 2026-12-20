from __future__ import annotations

import argparse
import asyncio
import json
import logging
from collections.abc import Sequence
from importlib import resources
from typing import Any

from .args import _resolve_device, build_parser
from .train import _cmd_train

logger = logging.getLogger(__name__)

_MIGRATION_SENTINELS: dict[str, tuple[str, ...]] = {
    "01_blackboard_schema.sql": (
        "blackboard_artifacts",
        "artifact_provenance",
        "verification_certificates",
        "verification_jobs",
        "counterexample_feedback",
        "expr_ast_index",
        "v_cross_module_invariant_matches",
    ),
    "02_artifact_blobs_migration.sql": ("artifact_blobs", "artifact_blob_links"),
    "03_indexes_and_immutability_migration.sql": (
        "idx_jobs_running_locked",
        "idx_artifacts_updated_at",
        "idx_artifacts_symbolic_pass_updated",
        "idx_feedback_unconsumed",
    ),
    "04_schema_parity_and_index_alignment.sql": (
        "idx_certs_formal_created",
        "verification_jobs",
    ),
}

_MIGRATION_ADVISORY_LOCK_KEY = "intertwiner_schema_migrations"


def _log_migration_warning(diag: Any) -> None:
    if diag.severity_nonlocalized == "WARNING":
        logger.warning("PostgreSQL migration warning: %s", diag.message_primary)


def _cmd_init_db(dsn: str, *, strict: bool = False) -> None:
    if not dsn:
        raise ValueError("PostgreSQL DSN is required (--dsn or INTERTWINER_DSN / DATABASE_URL).")
    import inspect

    import psycopg

    sql_pkg = resources.files("intertwiner.sql")
    scripts = sorted((p for p in sql_pkg.iterdir() if p.name.endswith(".sql")), key=lambda p: p.name)
    connect_kwargs: dict[str, Any] = {"autocommit": True}
    try:
        sig = inspect.signature(psycopg.connect)
        if "connect_timeout" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            connect_kwargs["connect_timeout"] = 10
            connect_kwargs["options"] = "-c statement_timeout=60000"
    except (TypeError, ValueError):
        pass
    with psycopg.connect(dsn, **connect_kwargs) as conn:
        conn.add_notice_handler(_log_migration_warning)
        with conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_lock(hashtext(%s))", (_MIGRATION_ADVISORY_LOCK_KEY,))
            try:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS intertwiner_schema_migrations (
                        script_name TEXT PRIMARY KEY,
                        applied_at  TIMESTAMPTZ NOT NULL DEFAULT now()
                    )
                    """
                )
                cur.execute("SELECT script_name FROM intertwiner_schema_migrations")
                applied = {str(r[0]) for r in cur.fetchall()}

                for script in scripts:
                    if script.name in applied:
                        logger.info("Skipping already-applied migration %s", script.name)
                        continue
                    sql_text = script.read_text(encoding="utf-8")
                    try:
                        cur.execute(sql_text)
                    except psycopg.Error as exc:
                        # SQL scripts wrap statements in BEGIN; ... COMMIT;, so an error leaves
                        # the session in PQTRANS_INERROR until explicitly rolled back.
                        try:
                            cur.execute("ROLLBACK")
                        except psycopg.Error:
                            pass
                        # Handle idempotent bootstrap against an already-initialized database
                        if exc.sqlstate in ("42710", "42P07"):
                            sentinels = _MIGRATION_SENTINELS.get(script.name)
                            if not sentinels:
                                raise RuntimeError(
                                    f"Migration {script.name} failed with {exc.sqlstate} and has no "
                                    f"registered _MIGRATION_SENTINELS entry (failing closed)."
                                ) from exc
                            missing_objs: list[str] = []
                            for sentinel in sentinels:
                                cur.execute("SELECT to_regclass(%s)", (sentinel,))
                                row_s = cur.fetchone()
                                if row_s is None or row_s[0] is None:
                                    missing_objs.append(sentinel)
                            if missing_objs:
                                raise RuntimeError(
                                    f"Migration {script.name} failed with {exc.sqlstate}, "
                                    f"and required objects are missing: {missing_objs}."
                                ) from exc
                            logger.info(
                                "Migration %s objects already exist (sqlstate=%s); recording as applied.",
                                script.name,
                                exc.sqlstate,
                            )
                        else:
                            raise
                    cur.execute(
                        """
                        INSERT INTO intertwiner_schema_migrations (script_name)
                        VALUES (%s)
                        ON CONFLICT (script_name) DO NOTHING
                        """,
                        (script.name,),
                    )
                    logger.info("Applied migration %s", script.name)
                cur.execute(
                    """
                    SELECT c.conrelid::regclass::text, c.conname
                    FROM pg_constraint c
                    JOIN pg_namespace n ON n.oid = c.connamespace
                    WHERE NOT c.convalidated
                      AND n.nspname = current_schema()
                    ORDER BY c.conrelid::regclass::text, c.conname
                    """
                )
                unvalidated = [(str(r[0]), str(r[1])) for r in cur.fetchall() if len(r) >= 2]
                if unvalidated:
                    summary = ", ".join(f"{tbl}.{con}" for tbl, con in unvalidated)
                    logger.warning(
                        "%d constraint(s) remain NOT VALID (unvalidated historical rows): %s. "
                        "Audit legacy rows before running VALIDATE CONSTRAINT.",
                        len(unvalidated),
                        summary,
                    )
                    if strict:
                        raise RuntimeError(
                            f"Strict init-db failed: unvalidated NOT VALID constraint(s): {summary}"
                        )
            finally:
                try:
                    cur.execute("SELECT pg_advisory_unlock(hashtext(%s))", (_MIGRATION_ADVISORY_LOCK_KEY,))
                except psycopg.Error:
                    pass

def _cmd_worker(args: argparse.Namespace) -> None:
    if not args.dsn:
        raise ValueError("PostgreSQL DSN is required (--dsn or INTERTWINER_DSN / DATABASE_URL).")
    from intertwiner.unified_blackboard_worker import (
        UnifiedAsyncBlackboardWorker,
        UnifiedGateDispatcher,
    )

    dispatcher = UnifiedGateDispatcher(
        gap_binary=args.gap_bin,
        lean_binary=args.lean_bin,
        lake_project_dir=args.lake_dir,
    )
    worker = UnifiedAsyncBlackboardWorker(
        dsn=args.dsn,
        dispatcher=dispatcher,
        worker_id=getattr(args, "worker_id", None),
        poll_interval_sec=args.poll_interval,
        stale_lock_timeout_sec=args.stale_lock_timeout,
        auto_enqueue_lean4=(not args.no_auto_lean4),
    )
    asyncio.run(worker.run_forever())

def _cmd_search(args: argparse.Namespace) -> None:
    from intertwiner.blackboard_controller import PostgresBlackboardStore
    from intertwiner.spin10_yukawa_blackboard import (
        YukawaAdaptiveHyperparams,
        YukawaOuterSearchController,
        _run_full_shooting_and_blob_test,
    )

    if not args.dsn:
        logger.warning(
            "Running offline in-memory shooting demo (--dsn omitted); all hyperparameter, "
            "chain, device, and storage flags except --rounds are ignored."
        )
        demo_rounds = args.rounds if args.rounds > 0 else 6
        asyncio.run(_run_full_shooting_and_blob_test(rounds=demo_rounds))
        return

    from intertwiner._shared import open_async_pg_pool

    device = _resolve_device(args.device)
    hp = YukawaAdaptiveHyperparams(
        batch_size=args.batch_size,
        adam_steps=args.adam_steps,
        shooting_rounds=args.shooting_rounds,
        max_chi2_accept=args.max_chi2,
        max_mz_chi2_accept=args.max_mz_chi2,
        intermediate_chain=None if args.chain == "none" else args.chain,
        threshold_eta_budget=float(getattr(args, "threshold_eta", 0.0)),
        sum_mnu_policy=args.sum_mnu_policy,
        sum_mnu_policy_io=args.sum_mnu_policy_io,
    )
    max_r = None if args.rounds <= 0 else args.rounds

    async def _run_with_pool() -> None:
        async with open_async_pg_pool(args.dsn) as pool:
            store = PostgresBlackboardStore(args.dsn, pool=pool)
            ctrl = YukawaOuterSearchController(
                store,
                blob_root_dir=args.blob_dir,
                ckpt_root_dir=args.ckpt_dir,
                yukawa_hyperparams=hp,
                seed=getattr(args, "seed", 42),
                device=device,
            )
            await ctrl.run(max_rounds=max_r, sleep_sec=args.sleep)

    asyncio.run(_run_with_pool())

def _cmd_dashboard(args: argparse.Namespace) -> None:
    from intertwiner.blackboard_dashboard import run_dashboard_cli

    asyncio.run(run_dashboard_cli(args))

def _cmd_export_lean(args: argparse.Namespace) -> None:
    from intertwiner.lean4_sindy_conservation.plugin import Lean4ConservationPlugin
    from intertwiner.lean4_sindy_conservation.prelude import LEAN4_CONSERVATION_PRELUDE
    from intertwiner.lean4_verifier_plugin.dispatcher import export_formally_proven_to_lake

    report = asyncio.run(
        export_formally_proven_to_lake(
            dsn=args.dsn,
            out_dir=args.out_dir,
            lean_binary=args.lean_bin,
            toolchain=args.toolchain,
            limit=args.limit,
            verify=args.verify,
            paranoid=not getattr(args, "no_paranoid", False),
            allow_no_sandbox=getattr(args, "allow_no_sandbox", False),
            strict_guards=not getattr(args, "no_strict_guards", False),
            strict_toolchain=not getattr(args, "no_strict_toolchain", False),
            timeout_sec=getattr(args, "timeout", 180.0),
            plugin=Lean4ConservationPlugin(lean_binary=args.lean_bin),
            conservation_prelude=LEAN4_CONSERVATION_PRELUDE,
        )
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(
            f"Exported {report['exported_count']} FORMALLY_PROVEN artifact(s) to {report['out_dir']} "
            f"(toolchain={report['toolchain']})"
        )
        for mod in report["modules"]:
            print(f"  - {mod['module_name']} ({mod['artifact_kind']}, theorems={len(mod['theorems'])})")
        if args.verify:
            print(
                f"4-gate verify: ok={report['lake_build_ok']} "
                f"(verified_theorems={report['verified_theorems_count']})"
            )
    if args.verify and not report.get("lake_build_ok", False):
        raise SystemExit(1)


def _cmd_verify_lean(args: argparse.Namespace) -> None:
    from intertwiner.lean4_verifier_plugin.lake_verify import verify_lake_project

    report = verify_lake_project(
        args.lake_dir,
        paranoid=not args.no_paranoid,
        allow_no_sandbox=args.allow_no_sandbox,
        strict_guards=not args.no_strict_guards,
        strict_toolchain=not getattr(args, "no_strict_toolchain", False),
        lean_binary=args.lean_bin,
        timeout_sec=args.timeout,
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        g4_status = report.get("gates", {}).get("gate4_paranoid", {}).get("status", "NOT_RUN")
        print(
            f"Lean 4 verification ({report['lake_dir']}): ok={report['ok']} "
            f"(theorems={report.get('verified_theorems_count', 0)}, paranoid={g4_status})"
        )
    if not report.get("ok", False):
        raise SystemExit(1)

def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in ("init-db", "worker", "export-lean") and not args.dsn:
        parser.error("--dsn is required (or set INTERTWINER_DSN / DATABASE_URL)")
    try:
        if args.command == "init-db":
            _cmd_init_db(args.dsn, strict=bool(getattr(args, "strict", False)))
        elif args.command == "worker":
            _cmd_worker(args)
        elif args.command == "search":
            _cmd_search(args)
        elif args.command == "dashboard":
            _cmd_dashboard(args)
        elif args.command == "train":
            _cmd_train(args)
        elif args.command == "export-lean":
            _cmd_export_lean(args)
        elif args.command == "verify-lean":
            _cmd_verify_lean(args)
    except KeyboardInterrupt:
        logger.info("Interrupted by user; shutting down cleanly.")
        raise SystemExit(130) from None
