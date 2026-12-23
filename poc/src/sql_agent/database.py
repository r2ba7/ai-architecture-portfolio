"""PostgreSQL access as the read-only role ops_sql_agent.

Every query runs in its own READ ONLY transaction that is always rolled back, with the caller's
identity set for Row-Level Security. The model's SQL goes through DECLARE CURSOR on the extended
protocol, so PostgreSQL accepts exactly one SELECT and nothing else.
"""

import asyncio
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from psycopg import AsyncConnection, sql
from psycopg_pool import AsyncConnectionPool

from . import settings
from .tables import CUSTOMER_ROLE, STAFF_ROLES, STAFF_TABLES

CURSOR_NAME = "agent_query"
CUSTOMER_ID = re.compile(r"[A-Za-z0-9]{1,10}")


@dataclass(frozen=True)
class Identity:
    """Who is asking. Comes from the verified login token only."""

    role: str
    customer_id: str | None = None

    def __post_init__(self) -> None:
        if self.role == CUSTOMER_ROLE:
            if not self.customer_id or not CUSTOMER_ID.fullmatch(self.customer_id):
                raise ValueError("A customer needs a valid customer_id")
        elif self.role not in STAFF_ROLES or self.customer_id is not None:
            raise ValueError("Invalid identity")


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    description: str | None
    primary_key: bool
    references: str | None  # "table.column"


@dataclass(frozen=True)
class Table:
    name: str
    description: str
    columns: tuple[Column, ...]

    @property
    def column_names(self) -> set[str]:
        return {c.name for c in self.columns}


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list[Any]] = field(default_factory=list)
    truncated: bool = False
    total: int | None = None  # all rows, from a COUNT query, if there were more than shown


@dataclass(frozen=True)
class Name:
    """A name in the database, and where it is: "Geitost" is a product, products.product_id = 60."""

    name: str
    kind: str  # "a product"
    table: str
    column: str
    value: Any  # the id, or the name itself for a country or a city


# (kind, table, id column, SELECT id, name). An employee is also found by the last name alone.
NAME_SOURCES = [
    ("a customer", "customers", "customer_id", "SELECT customer_id, company_name FROM customers"),
    ("an employee", "employees", "employee_id",
     "SELECT employee_id, first_name || ' ' || last_name FROM employees"),
    ("an employee", "employees", "employee_id", "SELECT employee_id, last_name FROM employees"),
    ("a product", "products", "product_id", "SELECT product_id, product_name FROM products"),
    ("a category", "categories", "category_id", "SELECT category_id, category_name FROM categories"),
    ("a supplier", "suppliers", "supplier_id", "SELECT supplier_id, company_name FROM suppliers"),
    ("a shipper", "shippers", "shipper_id", "SELECT shipper_id, company_name FROM shippers"),
]
PLACE_TABLES = ("customers", "suppliers", "employees")  # their country and city columns


CATALOG_SQL = """
SELECT c.relname, obj_description(c.oid, 'pg_class'),
       a.attname, format_type(a.atttypid, a.atttypmod), col_description(c.oid, a.attnum),
       EXISTS (SELECT 1 FROM pg_constraint p
               WHERE p.conrelid = c.oid AND p.contype = 'p' AND a.attnum = ANY (p.conkey)),
       (SELECT r.relname || '.' || ra.attname
        FROM pg_constraint f
        JOIN pg_class r ON r.oid = f.confrelid
        JOIN pg_attribute ra ON ra.attrelid = r.oid AND ra.attnum = f.confkey[1]
        WHERE f.conrelid = c.oid AND f.contype = 'f' AND f.conkey = ARRAY[a.attnum]
        LIMIT 1)
FROM pg_class c
JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped
WHERE c.relnamespace = 'public'::regnamespace AND c.relname = ANY (%s)
ORDER BY c.relname, a.attnum
"""


class Database:
    def __init__(self, conninfo: str = settings.DB_CONNINFO) -> None:
        self._pool = AsyncConnectionPool(conninfo, min_size=1, max_size=5, open=False)
        self._catalog: dict[str, Table] = {}
        self._today: date | None = None
        self._names: list[Name] = []

    async def open(self) -> None:
        await self._pool.open()

    async def close(self) -> None:
        await self._pool.close()

    @asynccontextmanager
    async def transaction(self, identity: Identity) -> AsyncIterator[AsyncConnection]:
        async with self._pool.connection(timeout=10) as conn:
            async with conn.transaction(force_rollback=True):
                await conn.execute("SET TRANSACTION READ ONLY")
                # SET LOCAL, not set_config(): this role may not execute set_config().
                for name, value in (
                    ("app.role", identity.role),
                    ("app.customer_id", identity.customer_id or ""),
                    ("statement_timeout", str(settings.QUERY_TIMEOUT_MS)),
                ):
                    await conn.execute(sql.SQL("SET LOCAL {} = {}").format(
                        sql.SQL(".").join(map(sql.Identifier, name.split("."))), sql.Literal(value)))
                yield conn

    async def run_select(self, identity: Identity, query: str, max_rows: int) -> QueryResult:
        """Run one SELECT and fetch at most max_rows rows."""
        async with asyncio.timeout(settings.QUERY_TIMEOUT_MS / 1000 + 5):
            async with self.transaction(identity) as conn:
                # Plan for reading the whole result, not only the first rows of the cursor.
                await conn.execute("SET LOCAL cursor_tuple_fraction = 1")
                async with conn.cursor(name=CURSOR_NAME) as cur:
                    await cur.execute(query)
                    rows = await cur.fetchmany(max_rows + 1)
                    return QueryResult(
                        columns=[d.name for d in cur.description or []],
                        rows=[[clean_value(v) for v in row] for row in rows[:max_rows]],
                        truncated=len(rows) > max_rows,
                    )

    async def catalog(self) -> dict[str, Table]:
        """Northwind tables with the descriptions stored in PostgreSQL (read once)."""
        if not self._catalog:
            async with self.transaction(Identity(STAFF_ROLES[0])) as conn:
                found = await (await conn.execute(CATALOG_SQL, (list(STAFF_TABLES),))).fetchall()
            columns: dict[str, list[Column]] = {}
            descriptions: dict[str, str] = {}
            for table, table_text, *column in found:
                descriptions[table] = table_text or ""
                columns.setdefault(table, []).append(Column(*column))
            self._catalog = {
                t: Table(t, descriptions[t], tuple(columns[t])) for t in STAFF_TABLES if t in columns
            }
        return self._catalog

    async def names(self) -> list[Name]:
        """Every name of a customer, employee, product, category, supplier, shipper, country and
        city, with where it is (read once). Who may see which is decided by the caller."""
        if not self._names:
            found: list[Name] = []
            async with self.transaction(Identity(STAFF_ROLES[0])) as conn:
                for kind, table, column, query in NAME_SOURCES:
                    rows = await (await conn.execute(query)).fetchall()
                    found += [Name(" ".join(str(n).split()), kind, table, column, i) for i, n in rows if n]
                for place in ("country", "city"):
                    for table in PLACE_TABLES:
                        query = sql.SQL("SELECT DISTINCT {} FROM {}").format(
                            sql.Identifier(place), sql.Identifier(table))
                        rows = await (await conn.execute(query)).fetchall()
                        found += [Name(" ".join(v.split()), f"a {place}", table, place, " ".join(v.split()))
                                  for v, in rows if v and v.strip()]
            self._names = found
        return self._names

    async def today(self) -> date:
        """The simulated current date (see settings.SIMULATED_TODAY)."""
        if settings.SIMULATED_TODAY:
            return date.fromisoformat(settings.SIMULATED_TODAY)
        if self._today is None:
            async with self.transaction(Identity(STAFF_ROLES[0])) as conn:
                row = await (await conn.execute("SELECT max(order_date)::date FROM orders")).fetchone()
            if not row or row[0] is None:
                raise RuntimeError("The orders table is empty")
            self._today = row[0]
        return self._today

    async def health(self) -> str:
        async with self.transaction(Identity(STAFF_ROLES[0])) as conn:
            await conn.execute("SELECT 1 FROM orders LIMIT 1")
        return "ok"


def clean_value(value: Any) -> Any:
    """JSON-safe value of bounded size."""
    if isinstance(value, Decimal):
        if not value.is_finite():
            return str(value)
        return int(value) if value == value.to_integral_value() else float(value)
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, datetime) and value.time() == datetime.min.time():
        return value.date().isoformat()
    if isinstance(value, datetime | date):
        return value.isoformat(sep=" ") if isinstance(value, datetime) else value.isoformat()
    if isinstance(value, bytes | memoryview):
        return "<binary>"
    text = str(value)
    return text if len(text) <= settings.MAX_CELL else text[: settings.MAX_CELL] + "..."
