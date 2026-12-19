"""Turns PostgreSQL errors into short feedback the model can act on.

Only the server's message for the model's own query is used, never connection details.
"""

import difflib

from psycopg import errors as pg
from psycopg import Error

from .database import CURSOR_NAME, Table

DECLARE_PREFIX = f'DECLARE "{CURSOR_NAME}" CURSOR FOR '

HINTS: dict[str, str] = {
    "42803": "Put every non-aggregated column of SELECT in GROUP BY.",
    "42702": "Put the table alias in front of the column.",
    "42P01": "Use only the tables whose schema you have.",
    "42601": "Check the syntax around that position.",
    "22012": "Wrap the divisor in NULLIF(x, 0).",
    "22007": "Write dates as 'YYYY-MM-DD'.",
    "22008": "Write dates as 'YYYY-MM-DD'.",
    "22P02": "Compare the column with a value of its own type.",
    "42804": "Cast the values to the same type.",
}


def explain(error: Exception, query: str, catalog: dict[str, Table], tables: tuple[str, ...]) -> str:
    """Feedback for a failed query; tables are the ones the query uses."""
    if isinstance(error, TimeoutError | pg.QueryCanceled):
        return ("ERROR: the query took too long and was stopped. Aggregate or filter earlier, "
                "and check that every JOIN has its ON condition.")
    if not isinstance(error, Error) or not error.sqlstate:
        return "ERROR: the database could not run this query."
    code = error.sqlstate
    message = (error.diag.message_primary or "query failed")[:200]
    parts = [f"ERROR {code}: {message}."]
    position = error.diag.statement_position
    if position:
        # PostgreSQL counts from the start of the whole DECLARE CURSOR statement.
        start = int(position) - 1 - len(DECLARE_PREFIX)
        if 0 <= start < len(query):
            parts.append(f"Near: '{query[start:start + 40]}'.")
    if code == "42703":
        # 'column "foo" does not exist' or 'column o.foo does not exist'
        wrong = message.split()[1].strip('"').split(".")[-1]
        options = sorted({c for t in tables for c in catalog[t].column_names})
        close = difflib.get_close_matches(wrong, options, n=3, cutoff=0.5)
        if close:
            parts.append(f"Did you mean: {', '.join(close)}?")
    elif code == "42883" and "round(" in message:
        parts.append("Cast to numeric first: ROUND(x::numeric, 2).")
    elif code == "42883":
        parts.append("Check the argument types and add casts.")
    elif code in HINTS:
        parts.append(HINTS[code])
    elif error.diag.message_hint:
        parts.append(error.diag.message_hint[:160])
    return " ".join(parts)
