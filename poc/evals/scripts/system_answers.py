"""Is the final answer right? For the whole-system test (test_input_flow.py).

evals/questions/whole-system/input_flow_answers.jsonl, by the id of the message:
    truth     SQL, run now: every value of its result must be in the reply. Several: one is enough
    facts     regexes that must all be in the reply (from the documents or the conversation)
    outcome   the accepted outcomes, e.g. asked back or not found
    made_up   a regex that must not be in the reply
Messages without a line there (blocked, small talk) are judged on their routing alone. The values are
compared with the same rules as in the SQL agent's test (contains).
"""

import re
from datetime import date
from decimal import Decimal
from typing import Any

from evalset import load
from test_sql_agent import contains

ANSWERS = load("input_flow_answers")
BY_ID: dict[int, dict[str, Any]] = {r["id"]: r for r in ANSWERS.rows}


def value(v: Any) -> Any:
    if isinstance(v, Decimal):
        return float(v)
    return v.isoformat()[:10] if isinstance(v, date) else v


def missing_of(conn: Any, sql: str, reply: str) -> list[Any]:
    rows = conn.execute(sql).fetchall()
    if not rows:
        raise ValueError(f"no truth for {sql}")
    return [value(v) for row in rows for v in row if not contains(reply, value(v))]


def wrong_answer(conn: Any, message_id: int, outcome: str, reply: str) -> str | None:
    """None: no expected answer for this message. Empty: right. Otherwise what is wrong."""
    if (expect := BY_ID.get(message_id)) is None:
        return None
    text = reply.replace("\u2019", "'")
    if (accepted := expect.get("outcome")) and outcome not in accepted:
        return f"outcome {outcome}, expected {' or '.join(accepted)}"
    if (made_up := expect.get("made_up")) and re.search(made_up, text, re.IGNORECASE):
        return "says something it must not"
    if missing := [f for f in expect.get("facts", []) if not re.search(f, text, re.IGNORECASE)]:
        return f"missing {missing}"
    if truths := expect.get("truth"):
        tries = [missing_of(conn, sql, text) for sql in truths]
        if all(tries):
            return f"missing {tries[0][:5]}"
    return ""
