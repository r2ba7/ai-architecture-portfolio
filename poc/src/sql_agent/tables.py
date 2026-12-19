"""Which Northwind tables each role may use.

One source of truth: the tools, the SQL guardrails and scripts/setup_sql_agent_role.py read it.
PostgreSQL enforces the same limits on its own (grants + Row-Level Security).
"""

STAFF_ROLES = ("admin", "employee")
CUSTOMER_ROLE = "customer"

# Customers: their own rows (RLS) plus the product catalog.
CUSTOMER_TABLES = ("customers", "orders", "order_details", "products", "categories", "shippers")

# Staff: every Northwind table. Login and document tables are never included.
STAFF_TABLES = (
    *CUSTOMER_TABLES,
    "suppliers",
    "employees",
    "employee_territories",
    "territories",
    "regions",
    "customer_demographics",
    "customer_customer_demo",
)


def tables_for(role: str) -> tuple[str, ...]:
    if role in STAFF_ROLES:
        return STAFF_TABLES
    if role == CUSTOMER_ROLE:
        return CUSTOMER_TABLES
    raise ValueError("Unknown role")
