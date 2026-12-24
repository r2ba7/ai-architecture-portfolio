"""The demo: 9 cases through the running system, as two conversations of a customer and an employee.

evals/questions/demo/demo_cases.jsonl, one case per line, in the order they are asked:
    truth     SQL, run now: every value of its result must be in the reply
    facts     regexes that must all be in the reply
    chart     the kind of chart the answer must come with (line or bar)
    outcome   how the message must end, e.g. blocked

These are examples to show the system, not a score: the measured results are in capstone/metrics.md.

The two test users are no real logins, and everything the run saved is deleted at the end, so it
neither shows up in the app nor helps a later run.

Needs every service running (scripts/start_all.py). Run from poc/, in a second terminal:

    uv run python evals/scripts/demo_cases.py
"""

import json
import os
import re
import sys
import textwrap
import time
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # its hint would be the first line of the demo

import httpx
import psycopg
from evalset import load
from progress import Progress
from qdrant_client import QdrantClient, models
from system_answers import missing_of

from chat import settings as chat_settings
from models import settings as model_settings
from ops_assistant.auth import User, create_token
from ops_assistant.config import settings

BACKEND_URL = "http://127.0.0.1:8000"
CHAT_URL = f"http://127.0.0.1:{chat_settings.CHAT_PORT}"
GATEWAY_URL = f"http://127.0.0.1:{model_settings.GATEWAY_PORT}"
PREFIX = "test-demo-"  # no real user has such a name


def database() -> psycopg.Connection:
    return psycopg.connect(host=settings.db_host, port=settings.db_port, dbname=settings.db_name,
                           user="postgres", password=os.environ["PG_SUPERUSER_PASSWORD"])


def send(http: httpx.Client, message: str, conversation_id: str | None) -> dict[str, Any]:
    """The last event of the answer: "done" with the reply, or "error"."""
    r = http.post("/api/chat", json={"message": message, "conversation_id": conversation_id})
    r.raise_for_status()
    return json.loads(r.text.splitlines()[-1])


def outcome_of(conn: psycopg.Connection, event: dict[str, Any]) -> str | None:
    row = conn.execute("SELECT metadata->>'outcome' FROM memory.conversation_history "
                       "WHERE conversation_id = %s AND turn = %s",
                       (event.get("conversation_id"), event.get("turn"))).fetchone()
    return row[0] if row else None


def problems(conn: psycopg.Connection, case: dict[str, Any], event: dict[str, Any]) -> list[str]:
    """What is wrong with the answer. Empty if nothing."""
    if event["type"] != "done":
        return [f"error: {event.get('detail')}"]
    reply = event["reply"].replace("\u2019", "'")
    wrong = [f"missing {fact!r}" for fact in case.get("facts", []) if not re.search(fact, reply, re.IGNORECASE)]
    if (truth := case.get("truth")) and (missing := missing_of(conn, truth, reply)):
        wrong.append(f"missing {missing}")
    if chart := case.get("chart"):
        kinds = [plot["kind"] for plot in event.get("plots", [])]
        if chart not in kinds:
            wrong.append(f"no {chart} chart, got {kinds or 'none'}")
    if (expected := case.get("outcome")) and (actual := outcome_of(conn, event)) != expected:
        wrong.append(f"ended as {actual}, expected {expected}")
    return wrong


def show(case: dict[str, Any], event: dict[str, Any], seconds: float, wrong: list[str]) -> None:
    def block(label: str, text: str) -> None:
        for i, paragraph in enumerate(text.splitlines() or [""]):
            print(textwrap.fill(paragraph, 100, initial_indent=f"  {label if not i else '':<10}",
                                subsequent_indent=" " * 12))

    print(f"\nCase {case['id']}  {case['who']}  ({case['shows']})")
    block("Question", case["message"])
    block("Answer", event.get("reply") or event.get("detail") or "")
    sources = [f"{s['title']}, {s['section']}" for s in event.get("sources", [])]
    if sources:
        block("Sources", "\n".join(dict.fromkeys(sources)))
    for plot in event.get("plots", []):
        block("Chart", f"{plot['kind']}: {', '.join(plot['y'])} by {plot['x']}, {len(plot['rows'])} points")
    block("Result", f"{'FAIL: ' + '; '.join(wrong) if wrong else 'PASS'}  ({seconds:.1f} s)")
    print(flush=True)


def clean_up() -> None:
    """Delete everything the test users left: conversations, facts, and what could help a later answer."""
    with database() as conn:
        ids = [str(i) for i, in conn.execute(
            "SELECT conversation_id FROM memory.conversations WHERE username LIKE %s", (PREFIX + "%",))]
        with httpx.Client(timeout=30) as http:
            for conversation_id in ids:
                http.delete(f"{CHAT_URL}/answered/{conversation_id}").raise_for_status()
        qdrant = QdrantClient(url=chat_settings.QDRANT_URL)
        for conversation_id in ids:
            qdrant.delete(chat_settings.SUMMARIES_COLLECTION, models.FilterSelector(filter=models.Filter(must=[
                models.FieldCondition(key="conversation_id", match=models.MatchValue(value=conversation_id))])))
        conn.execute("DELETE FROM memory.conversations WHERE username LIKE %s", (PREFIX + "%",))
        conn.execute("DELETE FROM memory.user_facts WHERE username LIKE %s", (PREFIX + "%",))


def active_model() -> str:
    """Which model answers now: the local one, or the cloud backup if that is down."""
    health = httpx.get(f"{GATEWAY_URL}/health", timeout=10).json()
    active = health["active_provider"]
    model = health["providers"].get(active, {}).get("model", active)
    return f"{model} ({'local' if active == 'qwen' else 'cloud backup: the local model is not available'})"


def main() -> bool:
    sys.stdout.reconfigure(encoding="utf-8")
    cases = load("demo_cases").rows
    try:
        print(f"Model: {active_model()}")
        httpx.get(BACKEND_URL, timeout=10)
        clean_up()  # of a run that was cut off
    except httpx.HTTPError as e:
        print(f"Not everything is running ({type(e).__name__}). Start it first: uv run python scripts/start_all.py")
        return False
    failed = 0
    conversations: dict[str, str] = {}
    progress = Progress("Demo", len(cases))
    try:
        for case in cases:
            progress.step(case["message"], failed)
            user = User(PREFIX + case["chat"], case["who"], case["customer_id"])
            start = time.monotonic()
            with httpx.Client(base_url=BACKEND_URL, timeout=300,
                              cookies={settings.cookie_name: create_token(user)}) as http:
                try:
                    event = send(http, case["message"], conversations.get(case["chat"]))
                except httpx.HTTPError as e:
                    event = {"type": "error", "detail": f"{type(e).__name__}: {e}"}
            seconds = time.monotonic() - start
            if event.get("conversation_id"):
                conversations[case["chat"]] = event["conversation_id"]
            with database() as conn:
                wrong = problems(conn, case, event)
            failed += bool(wrong)
            show(case, event, seconds, wrong)
    finally:
        clean_up()
    progress.finish(failed)
    print(f"\n{len(cases) - failed} of {len(cases)} cases passed")
    return not failed


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
