from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

# Ensure repository root and src/ layout are importable when running `pytest` from any directory
ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
for _p in (SRC_DIR, ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-live",
        action="store_true",
        default=False,
        help="Enable live external-tool tests (gap, lean4, postgres) when binaries/DSN are present.",
    )

def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "gap: requires live GAP + SLA binary on PATH")
    config.addinivalue_line("markers", "lean4: requires live Lean 4 binary on PATH")
    config.addinivalue_line("markers", "postgres: requires BLACKBOARD_TEST_DSN and psycopg v3")

def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    run_live = bool(config.getoption("--run-live"))
    has_gap = shutil.which(os.environ.get("GAP_BINARY", "gap")) is not None
    has_lean = shutil.which(os.environ.get("LEAN4_BINARY", "lean")) is not None
    has_pg_dsn = bool(os.environ.get("BLACKBOARD_TEST_DSN"))
    try:
        import psycopg  # noqa: F401
        has_psycopg = True
    except ImportError:
        has_psycopg = False

    skip_opt_in = pytest.mark.skip(reason="Live external test (pass --run-live to enable)")
    skip_no_gap = pytest.mark.skip(reason="GAP binary not found on PATH")
    skip_no_lean = pytest.mark.skip(reason="Lean 4 binary not found on PATH")
    skip_no_pg = pytest.mark.skip(reason="Set BLACKBOARD_TEST_DSN and install psycopg v3")

    for item in items:
        if "gap" in item.keywords:
            if not run_live:
                item.add_marker(skip_opt_in)
            elif not has_gap:
                item.add_marker(skip_no_gap)
        if "lean4" in item.keywords:
            if not run_live:
                item.add_marker(skip_opt_in)
            elif not has_lean:
                item.add_marker(skip_no_lean)
        if "postgres" in item.keywords:
            if not run_live:
                item.add_marker(skip_opt_in)
            elif not (has_pg_dsn and has_psycopg):
                item.add_marker(skip_no_pg)


@pytest.fixture(scope="session")
def ensure_live_postgres_schema() -> None:
    """Apply bundled SQL migrations once before the first live PostgreSQL test."""
    from intertwiner.cli import _cmd_init_db

    _cmd_init_db(os.environ["BLACKBOARD_TEST_DSN"])


