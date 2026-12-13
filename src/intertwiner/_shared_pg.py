"""Lazy PostgreSQL connection, pool, and error-class utilities."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from typing import Any

__all__ = [
    "_UninstalledPostgresError",
    "get_pg_error_cls",
    "open_async_pg_connection",
    "open_async_pg_pool",
]


class _UninstalledPostgresError(Exception):
    """Sentinel exception type used when optional psycopg is not installed."""


_CACHED_PG_ERROR: type[Exception] | None = None


def get_pg_error_cls() -> type[Exception]:
    """Lazily resolve `psycopg.Error` without eagerly importing psycopg at module load."""
    global _CACHED_PG_ERROR
    if _CACHED_PG_ERROR is None:
        try:
            import psycopg as _psycopg_mod

            _CACHED_PG_ERROR = _psycopg_mod.Error
        except ImportError:
            _CACHED_PG_ERROR = _UninstalledPostgresError
    return _CACHED_PG_ERROR


async def open_async_pg_connection(
    psycopg_mod: Any,
    dsn: str,
    *,
    autocommit: bool = False,
    connect_timeout: int = 10,
    statement_timeout_ms: int | None = None,
) -> Any:
    """
    Open an async psycopg v3 connection with TCP keepalives and timeouts when the
    underlying connector accepts libpq keyword arguments (falling back cleanly for mocks).
    """
    import inspect

    connect_fn = psycopg_mod.AsyncConnection.connect
    kwargs: dict[str, Any] = {}
    if autocommit:
        kwargs["autocommit"] = True
    try:
        sig = inspect.signature(connect_fn)
        accepts_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if accepts_varkw or "connect_timeout" in sig.parameters:
            kwargs["connect_timeout"] = int(connect_timeout)
            kwargs["keepalives"] = 1
            kwargs["keepalives_idle"] = 30
            kwargs["keepalives_interval"] = 10
            kwargs["keepalives_count"] = 3
            if statement_timeout_ms is not None and statement_timeout_ms > 0:
                kwargs["options"] = f"-c statement_timeout={int(statement_timeout_ms)}"
    except (TypeError, ValueError):
        pass
    return await connect_fn(dsn, **kwargs)


@contextlib.asynccontextmanager
async def open_async_pg_pool(
    dsn: str,
    *,
    min_size: int = 1,
    max_size: int = 4,
    connect_timeout: int = 10,
    statement_timeout_ms: int | None = None,
) -> AsyncIterator[Any]:
    """
    Open an async psycopg_pool.AsyncConnectionPool when `psycopg_pool` is installed,
    yielding `None` otherwise so callers can fall back to `open_async_pg_connection`.
    """
    try:
        from psycopg_pool import AsyncConnectionPool
    except ImportError:
        yield None
        return

    conn_kwargs: dict[str, Any] = {
        "connect_timeout": int(connect_timeout),
        "keepalives": 1,
        "keepalives_idle": 30,
        "keepalives_interval": 10,
        "keepalives_count": 3,
    }
    if statement_timeout_ms is not None and statement_timeout_ms > 0:
        conn_kwargs["options"] = f"-c statement_timeout={int(statement_timeout_ms)}"

    pool = AsyncConnectionPool(
        conninfo=dsn,
        min_size=min_size,
        max_size=max_size,
        open=False,
        kwargs=conn_kwargs,
    )
    await pool.open()
    try:
        yield pool
    finally:
        await pool.close()
