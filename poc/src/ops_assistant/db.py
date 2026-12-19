"""Async PostgreSQL pool, connected as the limited app role (RLS applies)."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from .config import settings

pool = AsyncConnectionPool(settings.db_conninfo, min_size=1, max_size=10, open=False)


@asynccontextmanager
async def scoped_connection(
    role: str, customer_id: str | None, username: str
) -> AsyncIterator[AsyncConnection]:
    """A transaction carrying the caller's identity, so RLS filters every query.

    The identity always comes from the verified login token, never from user or LLM input.
    """
    async with pool.connection() as conn:
        async with conn.transaction():
            await conn.execute(
                "SELECT set_config('app.role', %s, true), set_config('app.customer_id', %s, true), "
                "set_config('app.username', %s, true)",
                (role, customer_id or "", username),
            )
            yield conn
