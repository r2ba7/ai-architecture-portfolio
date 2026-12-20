"""Create the ops_assistant PostgreSQL database.

Steps:
1. Create database `ops_assistant` and the limited app role `ops_app`.
2. Migrate Northwind from SQLite (snake_case names, Northwind views are skipped).
3. Create the `users` table and seed admin, employee and one user per customer.
4. Enable Row-Level Security so a customer session only sees its own data.

Reads PG_SUPERUSER_PASSWORD from the repo-root .env.
Generates APP_DB_PASSWORD (for ops_app) into .env if it is missing.

Run:  uv run python scripts/setup_db.py
"""

import asyncio
import os
import re
import secrets
import sqlite3
from pathlib import Path

import psycopg
from argon2 import PasswordHasher
from dotenv import load_dotenv
from psycopg import sql

from prompt_tracking.client import DATABASE, data_changed

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / ".env"
SQLITE_PATH = ROOT / "poc" / "src" / "data" / "orders" / "northwind.db"

PG_HOST = "localhost"
PG_PORT = 5432
DB_NAME = "ops_assistant"
APP_ROLE = "ops_app"
DEFAULT_PASSWORD = "password"

# Tables every logged-in user may read (product catalog).
PUBLIC_TABLES = ["categories", "products", "shippers"]
# Tables only staff (admin, employee) may read.
STAFF_TABLES = [
    "employees",
    "employee_territories",
    "territories",
    "regions",
    "suppliers",
    "customer_demographics",
    "customer_customer_demo",
]

SCHEMA = """
CREATE TABLE regions (
    region_id INTEGER PRIMARY KEY,
    region_description TEXT NOT NULL
);
CREATE TABLE territories (
    territory_id TEXT PRIMARY KEY,
    territory_description TEXT NOT NULL,
    region_id INTEGER NOT NULL REFERENCES regions(region_id)
);
CREATE TABLE categories (
    category_id INTEGER PRIMARY KEY,
    category_name TEXT,
    description TEXT,
    picture BYTEA
);
CREATE TABLE suppliers (
    supplier_id INTEGER PRIMARY KEY,
    company_name TEXT NOT NULL,
    contact_name TEXT,
    contact_title TEXT,
    address TEXT,
    city TEXT,
    region TEXT,
    postal_code TEXT,
    country TEXT,
    phone TEXT,
    fax TEXT,
    home_page TEXT
);
CREATE TABLE shippers (
    shipper_id INTEGER PRIMARY KEY,
    company_name TEXT NOT NULL,
    phone TEXT
);
CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY,
    company_name TEXT,
    contact_name TEXT,
    contact_title TEXT,
    address TEXT,
    city TEXT,
    region TEXT,
    postal_code TEXT,
    country TEXT,
    phone TEXT,
    fax TEXT
);
CREATE TABLE customer_demographics (
    customer_type_id TEXT PRIMARY KEY,
    customer_desc TEXT
);
CREATE TABLE customer_customer_demo (
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    customer_type_id TEXT NOT NULL REFERENCES customer_demographics(customer_type_id),
    PRIMARY KEY (customer_id, customer_type_id)
);
CREATE TABLE employees (
    employee_id INTEGER PRIMARY KEY,
    last_name TEXT,
    first_name TEXT,
    title TEXT,
    title_of_courtesy TEXT,
    birth_date DATE,
    hire_date DATE,
    address TEXT,
    city TEXT,
    region TEXT,
    postal_code TEXT,
    country TEXT,
    home_phone TEXT,
    extension TEXT,
    photo BYTEA,
    notes TEXT,
    reports_to INTEGER REFERENCES employees(employee_id) DEFERRABLE INITIALLY DEFERRED,
    photo_path TEXT
);
CREATE TABLE employee_territories (
    employee_id INTEGER NOT NULL REFERENCES employees(employee_id),
    territory_id TEXT NOT NULL REFERENCES territories(territory_id),
    PRIMARY KEY (employee_id, territory_id)
);
CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    product_name TEXT NOT NULL,
    supplier_id INTEGER REFERENCES suppliers(supplier_id),
    category_id INTEGER REFERENCES categories(category_id),
    quantity_per_unit TEXT,
    unit_price NUMERIC DEFAULT 0 CHECK (unit_price >= 0),
    units_in_stock INTEGER DEFAULT 0 CHECK (units_in_stock >= 0),
    units_on_order INTEGER DEFAULT 0 CHECK (units_on_order >= 0),
    reorder_level INTEGER DEFAULT 0 CHECK (reorder_level >= 0),
    discontinued INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id TEXT REFERENCES customers(customer_id),
    employee_id INTEGER REFERENCES employees(employee_id),
    order_date TIMESTAMP,
    required_date TIMESTAMP,
    shipped_date TIMESTAMP,
    ship_via INTEGER REFERENCES shippers(shipper_id),
    freight NUMERIC DEFAULT 0,
    ship_name TEXT,
    ship_address TEXT,
    ship_city TEXT,
    ship_region TEXT,
    ship_postal_code TEXT,
    ship_country TEXT
);
CREATE INDEX orders_customer_id_idx ON orders(customer_id);
CREATE TABLE order_details (
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    unit_price NUMERIC NOT NULL DEFAULT 0 CHECK (unit_price >= 0),
    quantity INTEGER NOT NULL DEFAULT 1 CHECK (quantity > 0),
    discount REAL NOT NULL DEFAULT 0 CHECK (discount >= 0 AND discount <= 1),
    PRIMARY KEY (order_id, product_id)
);

CREATE TABLE users (
    user_id SERIAL PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('admin', 'employee', 'customer')),
    customer_id TEXT REFERENCES customers(customer_id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK ((role = 'customer') = (customer_id IS NOT NULL))
);
"""

# SQLite table -> Postgres table, in load order (parents before children).
TABLE_MAP = [
    ("Regions", "regions"),
    ("Territories", "territories"),
    ("Categories", "categories"),
    ("Suppliers", "suppliers"),
    ("Shippers", "shippers"),
    ("Customers", "customers"),
    ("CustomerDemographics", "customer_demographics"),
    ("CustomerCustomerDemo", "customer_customer_demo"),
    ("Employees", "employees"),
    ("EmployeeTerritories", "employee_territories"),
    ("Products", "products"),
    ("Orders", "orders"),
    ("Order Details", "order_details"),
]

RLS_SQL = """
-- Identity of the current request, set by the backend per transaction:
--   SELECT set_config('app.role', 'customer', true);
--   SELECT set_config('app.customer_id', 'ALFKI', true);
CREATE OR REPLACE FUNCTION app_role() RETURNS TEXT
    LANGUAGE sql STABLE AS $$ SELECT coalesce(current_setting('app.role', true), '') $$;
CREATE OR REPLACE FUNCTION app_customer_id() RETURNS TEXT
    LANGUAGE sql STABLE AS $$ SELECT current_setting('app.customer_id', true) $$;
CREATE OR REPLACE FUNCTION app_is_staff() RETURNS BOOLEAN
    LANGUAGE sql STABLE AS $$ SELECT app_role() IN ('admin', 'employee') $$;

ALTER TABLE customers ENABLE ROW LEVEL SECURITY;
CREATE POLICY customers_scope ON customers FOR SELECT
    USING (app_is_staff() OR customer_id = app_customer_id());

ALTER TABLE orders ENABLE ROW LEVEL SECURITY;
CREATE POLICY orders_scope ON orders FOR SELECT
    USING (app_is_staff() OR customer_id = app_customer_id());

ALTER TABLE order_details ENABLE ROW LEVEL SECURITY;
CREATE POLICY order_details_scope ON order_details FOR SELECT
    USING (
        app_is_staff()
        OR EXISTS (
            SELECT 1 FROM orders o
            WHERE o.order_id = order_details.order_id
              AND o.customer_id = app_customer_id()
        )
    );
"""


def to_snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).replace(" ", "_").lower()


def ensure_app_password() -> str:
    pw = os.getenv("APP_DB_PASSWORD")
    if pw:
        return pw
    pw = secrets.token_urlsafe(24)
    text = ENV_FILE.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        text += "\n"
    ENV_FILE.write_text(text + f"APP_DB_PASSWORD={pw}\n", encoding="utf-8")
    print("Generated APP_DB_PASSWORD in .env")
    return pw


def create_database_and_role(super_pw: str, app_pw: str) -> None:
    with psycopg.connect(
        host=PG_HOST, port=PG_PORT, user="postgres", password=super_pw,
        dbname="postgres", autocommit=True,
    ) as conn:
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (DB_NAME,)).fetchone():
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(DB_NAME)))
            print(f"Created database {DB_NAME}")
        exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (APP_ROLE,)).fetchone()
        verb = "ALTER" if exists else "CREATE"
        conn.execute(
            sql.SQL(verb + " ROLE {} LOGIN NOSUPERUSER NOBYPASSRLS PASSWORD {}").format(
                sql.Identifier(APP_ROLE), sql.Literal(app_pw)
            )
        )
        print(f"{verb}D role {APP_ROLE}")


def clean(value):
    return None if value == "" else value


def migrate_northwind(conn: psycopg.Connection) -> None:
    src = sqlite3.connect(SQLITE_PATH)
    for sqlite_table, pg_table in TABLE_MAP:
        cols = [r[1] for r in src.execute(f"PRAGMA table_info([{sqlite_table}])")]
        pg_cols = [to_snake(c) for c in cols]
        rows = src.execute(
            "SELECT " + ", ".join(f"[{c}]" for c in cols) + f" FROM [{sqlite_table}]"
        )
        copy_sql = sql.SQL("COPY {} ({}) FROM STDIN").format(
            sql.Identifier(pg_table), sql.SQL(", ").join(map(sql.Identifier, pg_cols))
        )
        n = 0
        with conn.cursor().copy(copy_sql) as copy:
            for row in rows:
                copy.write_row([clean(v) for v in row])
                n += 1
        print(f"  {pg_table}: {n} rows")
    src.close()


def seed_users(conn: psycopg.Connection) -> None:
    ph = PasswordHasher()
    users = [("admin", "admin", None), ("employee", "employee", None)]
    users += [(cid, "customer", cid) for (cid,) in conn.execute(
        "SELECT customer_id FROM customers ORDER BY customer_id")]
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO users (username, password_hash, role, customer_id) VALUES (%s, %s, %s, %s)",
            [(u, ph.hash(DEFAULT_PASSWORD), r, c) for u, r, c in users],
        )
    print(f"  users: {len(users)} rows")


def apply_security(conn: psycopg.Connection) -> None:
    conn.execute(RLS_SQL)
    app = sql.Identifier(APP_ROLE)
    conn.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(DB_NAME), app))
    conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(app))
    # Read-only access to Northwind; RLS decides which rows are visible.
    read_tables = ["customers", "orders", "order_details", *PUBLIC_TABLES, *STAFF_TABLES]
    for t in read_tables:
        conn.execute(sql.SQL("GRANT SELECT ON {} TO {}").format(sql.Identifier(t), app))
    # Staff-only tables: RLS with a staff policy.
    for t in STAFF_TABLES:
        conn.execute(sql.SQL("ALTER TABLE {} ENABLE ROW LEVEL SECURITY").format(sql.Identifier(t)))
        conn.execute(sql.SQL("CREATE POLICY staff_only ON {} FOR SELECT USING (app_is_staff())").format(
            sql.Identifier(t)))
    # Catalog tables: any logged-in role.
    for t in PUBLIC_TABLES:
        conn.execute(sql.SQL("ALTER TABLE {} ENABLE ROW LEVEL SECURITY").format(sql.Identifier(t)))
        conn.execute(sql.SQL("CREATE POLICY logged_in ON {} FOR SELECT USING (app_role() <> '')").format(
            sql.Identifier(t)))
    # Login needs to look users up before the identity is known.
    conn.execute(sql.SQL("GRANT SELECT ON users TO {}").format(app))
    print("Applied grants and RLS policies")


def main() -> None:
    load_dotenv(ENV_FILE)
    super_pw = os.environ["PG_SUPERUSER_PASSWORD"]
    app_pw = ensure_app_password()
    create_database_and_role(super_pw, app_pw)

    with psycopg.connect(
        host=PG_HOST, port=PG_PORT, user="postgres", password=super_pw, dbname=DB_NAME,
    ) as conn:
        tables = [t for _, t in TABLE_MAP] + ["users"]
        conn.execute(
            sql.SQL("DROP TABLE IF EXISTS {} CASCADE").format(
                sql.SQL(", ").join(map(sql.Identifier, tables))
            )
        )
        conn.execute(SCHEMA)
        print("Migrating Northwind:")
        migrate_northwind(conn)
        conn.execute("SET CONSTRAINTS ALL IMMEDIATE")
        seed_users(conn)
        apply_security(conn)
        conn.commit()
    asyncio.run(data_changed(DATABASE))
    print("Done.")


if __name__ == "__main__":
    main()
