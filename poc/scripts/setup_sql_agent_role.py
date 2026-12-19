"""Create `ops_sql_agent`, the read-only PostgreSQL role used by the SQL agent.

Idempotent. Run it again after scripts/setup_db.py, which recreates the Northwind tables.

1. Role: login only, no superuser / BYPASSRLS / CREATEDB / CREATEROLE, read-only transactions
   by default, statement timeout, SELECT on the Northwind tables and nothing else.
2. Second lock on the RLS identity: RLS trusts the settings app.role / app.customer_id, and by
   default any SELECT can change them with set_config(). EXECUTE on it is revoked from PUBLIC
   and granted to ops_app only (the Backend's scoped_connection needs it). The SQL agent sets
   its identity with SET LOCAL, which a SELECT can't do.
3. COMMENT ON TABLE / COLUMN: the descriptions the agent's schema tools show to the LLM.
4. Checks that the Backend's path still works; if it doesn't, the revoke is undone.

Reads PG_SUPERUSER_PASSWORD and APP_DB_PASSWORD from the repo-root .env.
Generates SQL_AGENT_DB_PASSWORD into .env if it is missing.

Run:  uv run python scripts/setup_sql_agent_role.py
"""

import os
import secrets
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg import sql

from sql_agent.tables import STAFF_TABLES as NORTHWIND_TABLES

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / ".env"
PG_HOST = "localhost"
PG_PORT = 5432
DB_NAME = "ops_assistant"
APP_ROLE = "ops_app"
AGENT_ROLE = "ops_sql_agent"
PASSWORD_VAR = "SQL_AGENT_DB_PASSWORD"

ROLE_SETTINGS = {
    "default_transaction_read_only": "on",
    "statement_timeout": "15s",
    "lock_timeout": "2s",
    "idle_in_transaction_session_timeout": "30s",
    "temp_file_limit": "256MB",
    "search_path": "public",
}

SET_CONFIG = sql.SQL("FUNCTION pg_catalog.set_config(text, text, boolean)")

# table -> (table description, {column: description}). Self-explanatory columns have none.
COMMENTS: dict[str, tuple[str, dict[str, str]]] = {
    "customers": ("Companies that buy from us", {
        "customer_id": "short text code, e.g. ALFKI",
        "region": "area of the world, e.g. Western Europe",
    }),
    "orders": ("Order headers: who ordered, when, shipping. Amounts are in order_details", {
        "customer_id": "who placed the order",
        "employee_id": "employee who handled the order",
        "order_date": "when it was placed",
        "required_date": "delivery deadline; late if shipped_date is after it",
        "shipped_date": "NULL = not shipped yet",
        "ship_via": "the shipper",
        "freight": "shipping cost of the order",
        "ship_name": "recipient name",
        "ship_country": "destination country",
    }),
    "order_details": (
        "Order lines: one row per product in an order. "
        "Line amount (sales, revenue, order total) = unit_price * quantity * (1 - discount)", {
            "unit_price": "price charged on this order",
            "quantity": "units ordered",
            "discount": "fraction from 0 to 1, e.g. 0.15 = 15%",
        }),
    "products": ("Product catalog: current prices and stock", {
        "quantity_per_unit": "packaging, e.g. 24 - 12 oz bottles",
        "unit_price": "current list price",
        "units_in_stock": "stock now",
        "units_on_order": "already ordered from the supplier",
        "reorder_level": "reorder when stock falls to this",
        "discontinued": "1 = no longer sold, 0 = active",
    }),
    "categories": ("Product categories", {"picture": "binary image"}),
    "shippers": ("Shipping companies", {}),
    "suppliers": ("Companies that supply our products", {
        "region": "area of the world, e.g. Western Europe",
    }),
    "employees": ("Our employees", {
        "title": "job title",
        "reports_to": "manager's employee_id",
        "photo": "binary image",
        "notes": "short biography",
    }),
    "employee_territories": ("Which sales territories each employee covers", {}),
    "territories": ("Sales territories", {"territory_description": "territory name"}),
    "regions": ("Sales regions that group territories", {"region_description": "region name"}),
    "customer_demographics": ("Customer types", {"customer_desc": "type description"}),
    "customer_customer_demo": ("Which types each customer has", {}),
}


def ensure_agent_password() -> str:
    pw = os.getenv(PASSWORD_VAR)
    if pw:
        return pw
    pw = secrets.token_urlsafe(24)
    text = ENV_FILE.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        text += "\n"
    ENV_FILE.write_text(text + f"{PASSWORD_VAR}={pw}\n", encoding="utf-8")
    print(f"Generated {PASSWORD_VAR} in .env")
    return pw


def connect(user: str, password: str) -> psycopg.Connection:
    return psycopg.connect(host=PG_HOST, port=PG_PORT, user=user, password=password, dbname=DB_NAME)


def setup_role(conn: psycopg.Connection, password: str) -> None:
    role = sql.Identifier(AGENT_ROLE)
    exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (AGENT_ROLE,)).fetchone()
    conn.execute(
        sql.SQL(
            "{} ROLE {} LOGIN NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE NOREPLICATION "
            "NOINHERIT CONNECTION LIMIT 10 PASSWORD {}"
        ).format(sql.SQL("ALTER" if exists else "CREATE"), role, sql.Literal(password))
    )
    for name, value in ROLE_SETTINGS.items():
        conn.execute(sql.SQL("ALTER ROLE {} SET {} = {}").format(
            role, sql.Identifier(name), sql.Literal(value)))

    # Start from nothing, then grant exactly what is needed.
    conn.execute(sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {}").format(role))
    conn.execute(sql.SQL("REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM {}").format(role))
    conn.execute(sql.SQL("REVOKE ALL ON SCHEMA public FROM {}").format(role))
    conn.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(DB_NAME), role))
    conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(role))
    for table in NORTHWIND_TABLES:
        conn.execute(sql.SQL("GRANT SELECT ON {} TO {}").format(sql.Identifier(table), role))
    print(f"Role {AGENT_ROLE}: SELECT on {len(NORTHWIND_TABLES)} Northwind tables, nothing else")


def lock_identity(conn: psycopg.Connection) -> None:
    conn.execute(sql.SQL("REVOKE EXECUTE ON {} FROM PUBLIC").format(SET_CONFIG))
    conn.execute(sql.SQL("REVOKE EXECUTE ON {} FROM {}").format(SET_CONFIG, sql.Identifier(AGENT_ROLE)))
    conn.execute(sql.SQL("GRANT EXECUTE ON {} TO {}").format(SET_CONFIG, sql.Identifier(APP_ROLE)))
    print(f"set_config(): revoked from PUBLIC, granted to {APP_ROLE}")


def add_comments(conn: psycopg.Connection) -> None:
    for table, (description, columns) in COMMENTS.items():
        conn.execute(sql.SQL("COMMENT ON TABLE {} IS {}").format(
            sql.Identifier(table), sql.Literal(description)))
        for column, text in columns.items():
            conn.execute(sql.SQL("COMMENT ON COLUMN {}.{} IS {}").format(
                sql.Identifier(table), sql.Identifier(column), sql.Literal(text)))
    print(f"Descriptions set on {len(COMMENTS)} tables")


def visible_orders(conn: psycopg.Connection, role: str, customer_id: str) -> int:
    """Orders seen through the Backend's way of setting the identity (ops_assistant/db.py)."""
    with conn.transaction():
        conn.execute(
            "SELECT set_config('app.role', %s, true), set_config('app.customer_id', %s, true)",
            (role, customer_id),
        )
        return conn.execute("SELECT count(*) FROM orders").fetchone()[0]


def check_backend_path(admin: psycopg.Connection, app_password: str) -> None:
    """ops_app must see exactly the rows it should. Raises if not."""
    total, alfki = admin.execute(
        "SELECT count(*), count(*) FILTER (WHERE customer_id = 'ALFKI') FROM orders").fetchone()
    with connect(APP_ROLE, app_password) as conn:
        seen = (visible_orders(conn, "admin", ""), visible_orders(conn, "customer", "ALFKI"))
    if seen != (total, alfki):
        raise RuntimeError(f"ops_app sees {seen} orders, expected {(total, alfki)}")
    print(f"Backend path as {APP_ROLE} works: staff {seen[0]} orders, ALFKI {seen[1]}")


def main() -> None:
    load_dotenv(ENV_FILE)
    super_pw = os.environ["PG_SUPERUSER_PASSWORD"]
    app_pw = os.environ["APP_DB_PASSWORD"]
    agent_pw = ensure_agent_password()

    with connect("postgres", super_pw) as conn:
        setup_role(conn, agent_pw)
        add_comments(conn)
        lock_identity(conn)
        conn.commit()
        try:
            check_backend_path(conn, app_pw)
        except Exception as e:
            conn.rollback()
            conn.execute(sql.SQL("GRANT EXECUTE ON {} TO PUBLIC").format(SET_CONFIG))
            conn.commit()
            sys.exit(f"Backend check failed, so the set_config() revoke was undone: {e}")
    print("Done.")


if __name__ == "__main__":
    main()
