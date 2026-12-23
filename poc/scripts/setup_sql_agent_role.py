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

import asyncio
import os
import secrets
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg import sql

from prompt_tracking.client import DATABASE, data_changed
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

# table -> (table description, {column: description with an example}). Every column has one: it is
# all the agent knows about it. Examples have the real format, but details of a person or customer
# are made up, because a customer's agent reads them too.
COMMENTS: dict[str, tuple[str, dict[str, str]]] = {
    "customers": ("Companies that buy from us. One row per company", {
        "customer_id": "code of the customer: 5 capital letters. Not the company name",
        "company_name": "full company name, e.g. Example Foods Ltd. Not the 5-letter code",
        "contact_name": "full name of the contact person, e.g. Jane Example",
        "contact_title": "job title of the contact person, e.g. Sales Representative, Owner",
        "address": "street and number, e.g. 12 Example Street",
        "city": "city, e.g. Berlin",
        "region": "area of the world, e.g. Western Europe, South America",
        "postal_code": "postal code as text, e.g. 12209",
        "country": "country in English, e.g. Germany, UK, USA",
        "phone": "phone number as text, e.g. (030) 555-0100",
        "fax": "fax number as text, e.g. (030) 555-0101; NULL = none",
    }),
    "orders": ("One row per order: who ordered, which employee handled it, when, shipping. "
               "Products, units and amounts are in order_details", {
        "order_id": "order number, e.g. 10248",
        "customer_id": "code of the customer who placed the order: 5 capital letters",
        "employee_id": "number of the employee who handled (sold) the order, 1 to 9",
        "order_date": "when it was placed, with time, e.g. 2023-10-28 00:09:48",
        "required_date": "delivery deadline, with time; late if shipped_date is after it",
        "shipped_date": "when it was shipped, with time; NULL = not shipped yet",
        "ship_via": "shipper_id of its shipper, 1 to 3; \"shipped by X\" = every order with shipper X, shipped or not",
        "freight": "shipping cost of the order in dollars, e.g. 32.5",
        "ship_name": "recipient, usually the customer's company name, e.g. Example Foods Ltd",
        "ship_address": "street it was shipped to, e.g. 12 Example Street",
        "ship_city": "city it was shipped to, e.g. Lyon",
        "ship_region": "area of the world it was shipped to, e.g. Western Europe",
        "ship_postal_code": "postal code it was shipped to, as text, e.g. 69004",
        "ship_country": "country it was shipped to, e.g. France, UK, USA",
    }),
    "order_details": (
        "Order lines: one row per product in an order, so an order has several rows. What was sold: "
        "product, units, price, discount. No date or customer: those are in orders (join on order_id). "
        "There is no amount column: sales (revenue, order total) = unit_price * quantity * (1 - discount)", {
            "order_id": "order number, e.g. 10248",
            "product_id": "number of the product, e.g. 11",
            "unit_price": "price per unit charged on this order in dollars, e.g. 14",
            "quantity": "units of the product on this line, e.g. 12; units sold = SUM(quantity)",
            "discount": "fraction from 0 to 0.25, e.g. 0.15 = 15%",
        }),
    "products": ("Product catalog: name, supplier, category, current list price and stock. "
                 "What was sold is in order_details", {
        "product_id": "number of the product, e.g. 11",
        "product_name": "name of the product, e.g. Chai",
        "supplier_id": "number of the company that supplies it, e.g. 5",
        "category_id": "number of its category, 1 to 8",
        "quantity_per_unit": "packaging, e.g. 24 - 12 oz bottles",
        "unit_price": "current list price in dollars, e.g. 18. Sales use order_details.unit_price",
        "units_in_stock": "stock now, e.g. 39; 0 = out of stock",
        "units_on_order": "units already ordered from the supplier, e.g. 40",
        "reorder_level": "reorder when stock falls to this, e.g. 10",
        "discontinued": "1 = no longer sold, 0 = active",
    }),
    "categories": ("Product categories", {
        "category_id": "number of the category, 1 to 8",
        "category_name": "one of: Beverages, Condiments, Confections, Dairy Products, Grains/Cereals, "
                         "Meat/Poultry, Produce, Seafood",
        "description": "what the category contains, e.g. Seaweed and fish",
        "picture": "binary image, never select it",
    }),
    "shippers": ("Shipping companies. orders.ship_via is their shipper_id", {
        "shipper_id": "number of the shipper, 1 to 3",
        "company_name": "one of: Federal Shipping, Speedy Express, United Package",
        "phone": "phone number as text, e.g. (503) 555-0100",
    }),
    "suppliers": ("Companies that supply our products", {
        "supplier_id": "number of the supplier, e.g. 5",
        "company_name": "full company name, e.g. Exotic Liquids",
        "contact_name": "full name of the contact person, e.g. Jane Example",
        "contact_title": "job title of the contact person, e.g. Export Administrator",
        "address": "street and number, e.g. 12 Example Street",
        "city": "city, e.g. Osaka",
        "region": "area of the world, sometimes a state, e.g. Eastern Asia, Victoria",
        "postal_code": "postal code as text, e.g. 545",
        "country": "country in English, e.g. Japan, UK, USA",
        "phone": "phone number as text, e.g. (06) 555-0100",
        "fax": "fax number as text; NULL = none",
        "home_page": "website as text, e.g. #EXAMPLE.HTM#; NULL = none",
    }),
    "employees": ("Our employees. The orders they handled: orders.employee_id", {
        "employee_id": "number of the employee, 1 to 9",
        "last_name": "family name only, e.g. Example",
        "first_name": "first name only, e.g. Jane",
        "title": "job title, one of: Sales Representative, Inside Sales Coordinator, Sales Manager, "
                 "Vice President, Sales",
        "title_of_courtesy": "one of: Dr., Mr., Mrs., Ms.",
        "birth_date": "date of birth, e.g. 1980-01-31",
        "hire_date": "first day at the company, e.g. 2013-05-03",
        "address": "home street and number, e.g. 12 Example Street",
        "city": "home city, e.g. Seattle",
        "region": "home area of the world: British Isles or North America",
        "postal_code": "home postal code as text, e.g. 98100",
        "country": "home country: UK or USA",
        "home_phone": "private phone number as text, e.g. (206) 555-0100",
        "extension": "office phone extension as text, e.g. 1234",
        "photo": "binary image, never select it",
        "notes": "short biography: education, languages, career",
        "reports_to": "who manages this employee: the employee_id of their manager; NULL = nobody",
        "photo_path": "web address of the photo, e.g. http://example/photo.bmp",
    }),
    "employee_territories": ("Which sales territories each employee covers", {
        "employee_id": "number of the employee, 1 to 9",
        "territory_id": "code of the territory: 5 digits as text, e.g. 01581",
    }),
    "territories": ("Sales territories", {
        "territory_id": "code of the territory: 5 digits as text, e.g. 01581",
        "territory_description": "name of the territory, usually a city, e.g. Atlanta",
        "region_id": "number of its sales region, 1 to 4",
    }),
    "regions": ("Sales regions that group territories", {
        "region_id": "number of the sales region, 1 to 4",
        "region_description": "one of: Eastern, Western, Northern, Southern",
    }),
    "customer_demographics": ("Customer types. Empty: no types are recorded", {
        "customer_type_id": "code of the customer type",
        "customer_desc": "what the type means",
    }),
    "customer_customer_demo": ("Which types each customer has. Empty: no types are recorded", {
        "customer_id": "code of the customer: 5 capital letters",
        "customer_type_id": "code of the customer type",
    }),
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
    asyncio.run(data_changed(DATABASE))
    print("Done.")


if __name__ == "__main__":
    main()
