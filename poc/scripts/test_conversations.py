"""Test saved conversations and ratings: owner isolation, turn order, ratings, failures.

Runs the Backend in-process against the real database, with a fake Chat Service, so no models
are needed. Its conversations are deleted at the end.

Needs PostgreSQL with scripts/setup_memory_db.py done.
Run:  uv run python scripts/test_conversations.py
"""

import asyncio
import json
import os
import sys
from uuid import UUID, uuid4

import httpx
import psycopg

from ops_assistant import conversations
from ops_assistant.auth import User, create_token
from ops_assistant.config import settings
from ops_assistant.db import pool, scoped_connection
from ops_assistant.loop import selector_loop
from ops_assistant.main import app
from ops_assistant.routes import chat

ALFKI = User("ALFKI", "customer", "ALFKI")
ANATR = User("ANATR", "customer", "ANATR")
EMPLOYEE = User("employee", "employee", None)
ADMIN = User("admin", "admin", None)

DATABASE = {
    "question": "How many?", "tables": ["orders"], "status": "answered", "answer": "1", "answered_by": "agent",
    "verdict": "approved", "feedback": None, "queries": [{
        "purpose": "count", "sql": "SELECT 1", "error": None, "columns": ["n"], "rows": [[1]], "row_count": 1,
        "truncated": False}]}
SOURCE = {"number": 1, "title": "HR", "section": "Pay", "pages": [3], "text": "Paid twice a month.",
          "document_id": "hr", "score": 0.9}
checks = failures = 0
created: set[str] = set()


def check(name: str, ok: bool) -> None:
    global checks, failures
    checks += 1
    failures += not ok
    print(f"   {'ok  ' if ok else 'FAIL'} {name}")


async def fake_ask(message: str, user: User):
    """Stands in for the Chat Service."""
    yield {"type": "progress", "stage": "understand"}
    if message == "fail":
        yield {"type": "error", "detail": "Chat Service unreachable"}
        return
    outcome = message if message in ("refused", "blocked") else "answered"
    yield {"type": "done", "reply": f"answer to {message}", "outcome": outcome, "route": "orders",
           "sources": [SOURCE], "database": [DATABASE], "guard_score": 0.01, "timings_ms": {"guard": 5},
           "llm": {"input_tokens": 10}}


def client(user: User | None) -> httpx.AsyncClient:
    cookies = {settings.cookie_name: create_token(user)} if user else {}
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test", cookies=cookies)


async def send(c: httpx.AsyncClient, message: str, conversation_id: str | None = None) -> dict:
    """The last event of the answer."""
    r = await c.post("/api/chat", json={"message": message, "conversation_id": conversation_id})
    r.raise_for_status()
    event = json.loads(r.text.splitlines()[-1])
    if event["conversation_id"]:
        created.add(event["conversation_id"])
    return event


def superuser() -> psycopg.Connection:
    return psycopg.connect(
        host=settings.db_host, port=settings.db_port, dbname=settings.db_name, user="postgres",
        password=os.environ["PG_SUPERUSER_PASSWORD"])


async def test_turns(a: httpx.AsyncClient) -> str:
    print("turns")
    first = await send(a, "one")
    cid = first["conversation_id"]
    check("a new conversation gets a random UUID", UUID(cid).version == 4)
    check("internal details are not sent to the page",
          not {"guard_score", "llm", "timings_ms", "outcome"} & first.keys()
          and "score" not in first["sources"][0])
    for message in ("refused", "blocked", "fail"):
        last = await send(a, message, cid)
        check(f"'{message}' continues the same conversation", last["conversation_id"] == cid)
    await asyncio.gather(*(send(a, f"parallel {i}", cid) for i in range(5)))
    body = (await a.get(f"/api/conversations/{cid}")).json()
    history = body["history"]
    check("turns are numbered without gaps, also when sent at the same time",
          [t["turn"] for t in history] == list(range(1, 10)) and body["turns"] == 9)
    check("messages and answers are kept in order",
          [t["message"] for t in history[:4]] == ["one", "refused", "blocked", "fail"]
          and history[0]["reply"] == "answer to one")
    check("a failed turn keeps its error", history[3]["failed"]
          and history[3]["reply"] == "Chat Service unreachable" and not history[0]["failed"])
    check("sources come back with the history", history[0]["sources"][0]["text"] == SOURCE["text"])
    check("a customer doesn't get the SQL, live or later",
          first["database"] == [] and all(t["database"] == [] for t in history))
    with superuser() as conn:
        metadata = conn.execute(
            "SELECT metadata FROM memory.conversation_history WHERE conversation_id = %s ORDER BY turn",
            (cid,)).fetchall()
    check("metadata holds outcome, route, timings and tokens", all(
        k in metadata[0][0] for k in ("outcome", "route", "timings_ms", "llm", "duration_ms", "database"))
          and [m[0]["outcome"] for m in metadata[:4]] == ["answered", "refused", "blocked", "failed"])
    return cid


async def test_isolation(a: httpx.AsyncClient, others: dict[str, httpx.AsyncClient], cid: str) -> None:
    print("isolation")
    for name, c in others.items():
        listed = [x["conversation_id"] for x in (await c.get("/api/conversations")).json()]
        check(f"{name} doesn't see it in the list", cid not in listed)
        check(f"{name} can't open it", (await c.get(f"/api/conversations/{cid}")).status_code == 404)
        check(f"{name} can't rate it", (await c.put(
            f"/api/conversations/{cid}/rating", json={"rating": "bad"})).status_code == 404)
        check(f"{name} can't write to it", (await c.post(
            "/api/chat", json={"message": "x", "conversation_id": cid})).status_code == 404)
    missing = await a.get(f"/api/conversations/{uuid4()}")
    foreign = await others["ANATR"].get(f"/api/conversations/{cid}")
    check("someone else's ID looks like one that doesn't exist",
          (missing.status_code, missing.text) == (foreign.status_code, foreign.text))
    async with client(None) as anonymous:
        codes = [(await anonymous.get("/api/conversations")).status_code,
                 (await anonymous.get(f"/api/conversations/{cid}")).status_code,
                 (await anonymous.post("/api/chat", json={"message": "x"})).status_code]
    check("without login everything is 401", codes == [401] * 3)
    try:
        await conversations.save_turn(ANATR, UUID(cid), False, "x", "x", {})
        check("the database layer refuses to write to it", False)
    except LookupError:
        check("the database layer refuses to write to it", True)


async def denied(query: str, username: str = "ANATR") -> bool:
    try:
        async with scoped_connection("customer", username, username) as conn:
            await conn.execute(query)
    except psycopg.errors.InsufficientPrivilege:
        return True
    return False


async def test_database(cid: str) -> None:
    print("database")
    async with pool.connection() as conn:
        count = await (await conn.execute("SELECT count(*) FROM memory.conversations")).fetchone()
    check("no identity, no rows", count == (0,))
    async with scoped_connection("employee", None, "ALFKI") as conn:
        count = await (await conn.execute("SELECT count(*) FROM memory.conversations")).fetchone()
    check("same name with another role sees nothing", count == (0,))
    check("can't create a conversation for someone else", await denied(
        "INSERT INTO memory.conversations (conversation_id, username, role, customer_id) "
        f"VALUES ('{uuid4()}', 'ALFKI', 'customer', 'ALFKI')"))
    check("can't add a turn to someone else's", await denied(
        "INSERT INTO memory.conversation_history (conversation_id, turn, message, answer) "
        f"VALUES ('{cid}', 99, 'x', 'x')"))
    check("the Backend can't change the owner", await denied(
        "UPDATE memory.conversations SET username = 'ANATR'", "ALFKI"))
    check("the Backend can't change a saved turn", await denied(
        "UPDATE memory.conversation_history SET answer = 'x'", "ALFKI"))
    check("the Backend can't delete", await denied("DELETE FROM memory.conversations", "ALFKI"))
    with superuser() as conn:
        agent = conn.execute(
            "SELECT has_schema_privilege('ops_sql_agent', 'memory', 'USAGE'), "
            "has_any_column_privilege('ops_sql_agent', 'memory.conversations', 'SELECT'), "
            "has_any_column_privilege('ops_sql_agent', 'memory.conversation_history', 'SELECT')"
        ).fetchone()
    check("the SQL agent's role has no access", agent == (False, False, False))


async def test_ratings(a: httpx.AsyncClient, cid: str) -> None:
    print("ratings")
    path = f"/api/conversations/{cid}"
    check("a conversation starts unrated", (await a.get(path)).json()["rating"] is None)
    for rating in ("good", "neutral", "bad"):
        saved = (await a.put(f"{path}/rating", json={"rating": rating})).status_code == 204
        check(f"rating can be set to {rating}",
              saved and (await a.get(path)).json()["rating"] == rating)
    check("other values are rejected",
          (await a.put(f"{path}/rating", json={"rating": "great"})).status_code == 422)


async def test_list(a: httpx.AsyncClient, cid: str) -> None:
    print("list")
    second = await send(a, "x" * 200)
    listed = (await a.get("/api/conversations")).json()
    check("the newest comes first", [x["conversation_id"] for x in listed][:2]
          == [second["conversation_id"], cid])
    check("the title is the start of the first message",
          listed[0]["title"] == "x" * conversations.TITLE_LENGTH and listed[1]["title"] == "one")
    await send(a, "again", cid)
    listed = (await a.get("/api/conversations")).json()
    check("continuing one moves it to the top", listed[0]["conversation_id"] == cid)


async def test_failures(a: httpx.AsyncClient, employee: httpx.AsyncClient, cid: str) -> None:
    print("other")
    staff = await send(employee, "one")
    saved = (await employee.get(f"/api/conversations/{staff['conversation_id']}")).json()
    check("staff get the SQL, live and later",
          staff["database"] == [DATABASE] and saved["history"][0]["database"] == [DATABASE])
    check("an invalid ID is rejected", (await a.post(
        "/api/chat", json={"message": "x", "conversation_id": "1"})).status_code == 422)

    async def broken(*args: object) -> int:
        raise psycopg.OperationalError("database down (expected in this test)")

    real, conversations.save_turn = conversations.save_turn, broken
    chat.log.disabled = True
    try:
        new, old = await send(a, "one"), await send(a, "one", cid)
    finally:
        conversations.save_turn, chat.log.disabled = real, False
    check("the user still gets the answer when saving fails",
          new["reply"] == old["reply"] == "answer to one")
    check("an unsaved new conversation returns no ID, an existing one keeps its ID",
          new["conversation_id"] is None and old["conversation_id"] == cid)


def clean_up() -> None:
    with superuser() as conn:
        ids = [UUID(c) for c in created]
        conn.execute("DELETE FROM memory.conversations WHERE conversation_id = ANY(%s)", (ids,))
        left = conn.execute(
            "SELECT count(*) FROM memory.conversation_history WHERE conversation_id = ANY(%s)", (ids,)
        ).fetchone()[0]
    check(f"test rows deleted ({len(ids)} conversations)", left == 0)


async def main() -> bool:
    chat.ask = fake_ask
    await pool.open()
    try:
        async with (client(ALFKI) as a, client(ANATR) as b, client(EMPLOYEE) as e, client(ADMIN) as d):
            cid = await test_turns(a)
            await test_isolation(a, {"ANATR": b, "employee": e, "admin": d}, cid)
            await test_database(cid)
            await test_ratings(a, cid)
            await test_list(a, cid)
            await test_failures(a, e, cid)
    finally:
        clean_up()
        await pool.close()
    print(f"\n{checks - failures}/{checks} passed")
    return failures == 0


if __name__ == "__main__":
    sys.exit(0 if asyncio.run(main(), loop_factory=selector_loop) else 1)
