"""Test saved conversations, their logs, ratings and thumbs: owner isolation, order, failures.

Runs the Backend in-process against the real database, with a fake Chat Service, so no models
are needed. Nothing is sent to Langfuse, only what would be sent is checked. Its conversations are deleted at the end.

Needs PostgreSQL with scripts/setup_memory_db.py done.
Run:  uv run python evals/scripts/test_conversations.py
"""

import asyncio
import dataclasses
import json
import logging
import os
import re
import sys
from uuid import UUID, uuid4

import httpx
import psycopg
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prometheus_client import REGISTRY
from psycopg_pool import PoolTimeout

from chat import stages
from chat.state import Part
from monitoring import track
from ops_assistant import background, background_calls, conversations, flow, logs, memory, similar
from ops_assistant.auth import User, create_token
from ops_assistant.config import settings
from ops_assistant.db import DATABASE_DOWN, pool, scoped_connection
from ops_assistant.langfuse import Langfuse, trace_id
from ops_assistant.loop import selector_loop
from ops_assistant.main import app
from ops_assistant.metrics import measure_computer
from ops_assistant.routes import chat
from ops_assistant.versions import behind_answer, data_versions, prompt_versions
from sql_agent.schemas import PartReport, QueryReport

# No real user has these names, so real conversations and summaries stay out of it.
ALFKI = User("test-alfki", "customer", "ALFKI")
ANATR = User("test-anatr", "customer", "ANATR")
EMPLOYEE = User("test-employee", "employee", None)
ADMIN = User("test-admin", "admin", None)

DATABASE = {
    "question": "How many?", "tables": ["orders"], "status": "answered", "answer": "1", "answered_by": "agent",
    "verdict": "approved", "feedback": None, "queries": [{
        "purpose": "count", "sql": "SELECT 1", "error": None, "columns": ["n"], "rows": [[1]], "row_count": 1,
        "truncated": False}]}
SOURCE = {"number": 1, "title": "HR", "section": "Pay", "pages": [3], "text": "Paid twice a month.",
          "document_id": "hr", "score": 0.9}
SECRET = "a private question"
PARTS = [{"question": SECRET, "heading": SECRET, "place": "orders", "probability": 0.9, "provider": "decision"}]


def passage(node_id: str, **ranks: object) -> dict:
    return {"node_id": node_id, "document_id": "hr", "version": 1, "dense_rank": None, "bm25_rank": None,
            "fused_rank": None, "rerank_score": None, "kept": False, "cited": False, **ranks}


def step(kind: str, name: str, started_ms: int, **fields: object) -> dict:
    return {"kind": kind, "name": name, "started_ms": started_ms, "duration_ms": 100, "input": {},
            "output": {}, "error": None, "llm": None, "passages": [], **fields}


def llm(provider: str, reasoning: int | None, ttft_ms: int | None, prompt: str = "chat.documents.answer",
        memory: int | None = None) -> dict:
    return {"prompt_id": prompt, "prompt_fingerprint": "abc123", "provider": provider, "model": "m",
            "input_tokens": 1000, "memory_tokens": memory, "cached_input_tokens": 400,
            "output_tokens": 200, "reasoning_tokens": reasoning, "ttft_ms": ttft_ms}


TRACE = {
    "started_at": "2026-12-19T10:00:00+00:00",
    "versions": {"commit": "abc", "fingerprints": {"models-in-use": "m1", "settings-chat": "changed"}},
    "steps": [
        step("guard", "prompt_injection", 0, output={"safe": True, "score": 0.01}),
        step("search", "question", 100, input={"query": SECRET}, passages=[
            passage("n1", dense_rank=1, bm25_rank=2, fused_rank=1, rerank_score=0.9, kept=True, cited=True),
            passage("n2", bm25_rank=1)]),
        step("llm", "write_answer", 200, llm=llm("qwen", None, 50), output={"answer": SECRET}),
        step("llm", "sql_agent", 300, llm=llm("openrouter", 150, None, "sql.agent.answer", 250),
             output={"reasoning": SECRET}),
        step("sql_query", "sql_query", 400, input={"part": 1, "sql": SECRET}, error=SECRET),
    ],
}
LEARNED = [{"question": SECRET, "place": "orders", "tables": ["orders"], "queries": [], "sections": []}]
checks = failures = 0
created: set[str] = set()


def check(name: str, ok: bool) -> None:
    global checks, failures
    checks += 1
    failures += not ok
    print(f"   {'ok  ' if ok else 'FAIL'} {name}")


async def fake_ask(message: str, remembered: dict, user: User, conversation_id):
    """Stands in for the Chat Service."""
    remembered_with[message] = remembered
    yield {"type": "progress", "stage": "understand"}
    if message == "hidden":
        yield {"type": "step", "name": "write_answer"}
    if message == "fail":
        yield {"type": "error", "detail": "Chat Service unreachable"}
        return
    if message == "fail later":
        yield {"type": "error", "detail": "Qwen is down", "trace": TRACE}
        return
    outcome = message if message in ("refused", "blocked") else "answered"
    yield {"type": "done", "reply": f"answer to {message}", "outcome": outcome, "parts": PARTS,
           "sources": [SOURCE], "database": [DATABASE], "guard_score": 0.01, "timings_ms": {"guard": 5},
           "learned": LEARNED if outcome == "answered" else [], "trace": TRACE}


async def fake_send(method: str, conversation_id: UUID, turn: int, body: dict) -> None:
    """Stands in for the Chat Service's list of answered questions."""
    shared.append((method, str(conversation_id), turn, body))


shared: list[tuple[str, str, int, dict]] = []  # what was sent to it
summaries: list[tuple[str, str, list[str]]] = []  # what the fake LLM was asked to summarize
remembered_with: dict[str, dict] = {}  # message -> memory it was sent with


async def fake_summarize(summary: str, newer: str, turns: list[dict]) -> str | None:
    """Stands in for the LLM: lists the messages it was given."""
    messages = [t["message"] for t in turns]
    summaries.append((summary, newer, messages))
    return " ".join(filter(None, (summary, newer, *messages)))


handed_over: list[tuple[User, str, str]] = []  # the finished summaries


async def fake_hand_over(user: User, conversation_id: UUID, summary: str, at: object) -> None:
    """Stands in for the Chat Service, which keeps the vector of the summary."""
    handed_over.append((user, str(conversation_id), summary))


async def fake_facts(user: User, turns: list[dict]) -> None:
    """Stands in for the LLM: finds no facts."""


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


def rows(query: str, *values: object) -> list[tuple]:
    with superuser() as conn:
        return conn.execute(query, values).fetchall()


async def test_turns(a: httpx.AsyncClient) -> str:
    print("turns")
    first = await send(a, "one")
    cid = first["conversation_id"]
    check("a new conversation gets a random UUID", UUID(cid).version == 4)
    check("the first answer is turn 1", first["turn"] == 1)
    check("internal details are not sent to the page",
          not {"guard_score", "parts", "timings_ms", "outcome", "trace"} & first.keys()
          and "score" not in first["sources"][0])
    for message in ("refused", "blocked", "fail"):
        last = await send(a, message, cid)
        check(f"'{message}' continues the same conversation", last["conversation_id"] == cid)
    await asyncio.gather(*(send(a, f"parallel {i}", cid) for i in range(5)))
    history = rows("SELECT turn, message, answer, metadata FROM memory.conversation_history "
                   "WHERE conversation_id = %s ORDER BY turn", cid)
    check("turns are numbered without gaps, also when sent at the same time",
          [h[0] for h in history] == list(range(1, 10)))
    check("messages and answers are kept in order",
          [h[1] for h in history[:4]] == ["one", "refused", "blocked", "fail"]
          and history[0][2] == "answer to one")
    check("a failed turn keeps its error",
          history[3][2] == "Chat Service unreachable" and history[3][3]["outcome"] == "failed")
    check("everyone sees the queries behind an answer", len(first["database"]) == 1)
    real, chat.settings = chat.settings, dataclasses.replace(chat.settings, is_hidden=True)
    try:
        r = await a.post("/api/chat", json={"message": "hidden", "conversation_id": None})
    finally:
        chat.settings = real
    events = [json.loads(line) for line in r.text.splitlines()]
    created.add(events[-1]["conversation_id"])
    check("with IS_HIDDEN on, nobody gets the queries, the memory or the steps",
          events[-1]["database"] == [] and not {"memory", "step"} & {e["type"] for e in events})
    metadata = [h[3] for h in history]
    check("metadata holds outcome, parts, times, totals and versions", all(
        k in metadata[0] for k in (
            "outcome", "parts", "timings_ms", "duration_ms", "totals", "versions"))
          and [m["outcome"] for m in metadata[:4]] == ["answered", "refused", "blocked", "failed"])
    check("with the versions of models, settings, documents and database; no number for an unknown one",
          metadata[0]["versions"] == {
              "commit": "abc", "models-in-use": {"version": 2, "fingerprint": "m1"},
              "settings-chat": {"version": None, "fingerprint": "changed"},
              "documents-in-use": {"version": 3, "fingerprint": "d3"},
              "northwind-database": {"version": None, "fingerprint": None}})
    check("and nothing about the use of the computer", "peak" not in metadata[0])
    check("texts that are in the logs are not stored twice",
          not {"sources", "database", "trace"} & metadata[0].keys())
    return cid


async def test_logs(a: httpx.AsyncClient, cid: str) -> None:
    print("logs")
    steps = rows("SELECT step, kind, name, input, output, error, provider, input_tokens, reasoning_tokens, "
                 "ttft_ms, cost_usd FROM logs.steps WHERE conversation_id = %s AND turn = 1 ORDER BY step", cid)
    check("every step is saved in order",
          [(s[0], s[2]) for s in steps] == [(i, s["name"]) for i, s in enumerate(TRACE["steps"], start=1)])
    check("with its input, output and error", steps[1][3] == {"query": SECRET}
          and steps[2][4] == {"answer": SECRET} and steps[4][5] == SECRET)
    check("with tokens and time to first token", steps[2][6:10] == ("qwen", 1000, None, 50)
          and steps[3][6:10] == ("openrouter", 1000, 150, None) and steps[0][6:] == (None,) * 5)
    prompts = rows("SELECT prompt_id, prompt_version, prompt_fingerprint, memory_tokens FROM logs.steps "
                   "WHERE conversation_id = %s AND turn = 1 AND step IN (3, 4) ORDER BY step", cid)
    check("with the prompt's ID and version, without a version if MLflow doesn't know it", prompts == [
        ("chat.documents.answer", 7, "abc123", None), ("sql.agent.answer", None, "abc123", 250)])
    # 600 new, 400 cached and 200 output tokens, at the prices per million in config.py
    qwen, gemini = (600 * .085 + 400 * .0765 + 200 * .125) / 1e6, (600 * .25 + 400 * .025 + 200 * 1.5) / 1e6
    check("cost is calculated per provider", abs(float(steps[2][10]) - qwen) < 1e-8
          and abs(float(steps[3][10]) - gemini) < 1e-8)
    totals = rows("SELECT metadata->'totals' FROM memory.conversation_history "
                  "WHERE conversation_id = %s AND turn = 1", cid)[0][0]
    check("the turn has the totals", {k: totals[k] for k in (
        "llm_calls", "input_tokens", "memory_tokens", "cached_input_tokens", "output_tokens",
        "reasoning_tokens", "ttft_ms_average", "context_tokens_peak")} == {
            "llm_calls": 2, "input_tokens": 2000, "memory_tokens": 250, "cached_input_tokens": 800, "output_tokens": 400,
            "reasoning_tokens": 150, "ttft_ms_average": 50, "context_tokens_peak": 1200}
        and abs(totals["cost_usd"] - qwen - gemini) < 1e-7)
    passages = rows("SELECT node_id, dense_rank, bm25_rank, fused_rank, kept, cited FROM logs.retrieved_passages "
                    "WHERE conversation_id = %s AND turn = 1 AND step = 2 ORDER BY node_id", cid)
    check("every passage found is saved, also unused ones",
          passages == [("n1", 1, 2, 1, True, True), ("n2", None, 1, None, False, False)])
    failed = await send(a, "fail later", cid)
    check("a failed turn keeps the steps it got to", rows(
        "SELECT count(*) FROM logs.steps WHERE conversation_id = %s AND turn = %s",
        cid, failed["turn"]) == [(len(TRACE["steps"]),)] and "trace" not in failed)


async def test_isolation(a: httpx.AsyncClient, others: dict[str, httpx.AsyncClient], cid: str) -> None:
    print("isolation")
    for name, c in others.items():
        check(f"{name} can't rate it", (await c.put(
            f"/api/conversations/{cid}/rating", json={"rating": "bad"})).status_code == 404)
        check(f"{name} can't give a thumbs down", (await c.put(
            f"/api/conversations/{cid}/turns/1/feedback", json={"feedback": "down"})).status_code == 404)
        check(f"{name} can't end it", (await c.post(f"/api/conversations/{cid}/end")).status_code == 404)
        check(f"{name} can't write to it", (await c.post(
            "/api/chat", json={"message": "x", "conversation_id": cid})).status_code == 404)
    missing = await a.post(f"/api/conversations/{uuid4()}/end")
    foreign = await others["ANATR"].post(f"/api/conversations/{cid}/end")
    check("someone else's ID looks like one that doesn't exist",
          (missing.status_code, missing.text) == (foreign.status_code, foreign.text))
    async with client(None) as anonymous:
        codes = [(await anonymous.post(f"/api/conversations/{cid}/end")).status_code,
                 (await anonymous.put(
                     f"/api/conversations/{cid}/turns/1/feedback", json={"feedback": "up"})).status_code,
                 (await anonymous.post("/api/chat", json={"message": "x"})).status_code]
    check("without login everything is 401", codes == [401] * 3)
    try:
        await conversations.save_turn(ANATR, UUID(cid), False, "x", "x", {}, [])
        check("the database layer refuses to write to it", False)
    except LookupError:
        check("the database layer refuses to write to it", True)


async def denied(query: str, user: User = ANATR) -> bool:
    try:
        async with scoped_connection(user.role, user.customer_id, user.username) as conn:
            await conn.execute(query)
    except psycopg.errors.InsufficientPrivilege:
        return True
    return False


async def test_database(cid: str) -> None:
    print("database")
    async with pool.connection() as conn:
        count = await (await conn.execute("SELECT count(*) FROM memory.conversations")).fetchone()
    check("no identity, no rows", count == (0,))
    async with scoped_connection("employee", None, ALFKI.username) as conn:
        count = await (await conn.execute("SELECT count(*) FROM memory.conversations")).fetchone()
    check("same name with another role sees nothing", count == (0,))
    check("can't create a conversation for someone else", await denied(
        "INSERT INTO memory.conversations (conversation_id, username, role, customer_id) "
        f"VALUES ('{uuid4()}', 'test-alfki', 'customer', 'ALFKI')"))
    check("can't add a turn to someone else's", await denied(
        "INSERT INTO memory.conversation_history (conversation_id, turn, message, answer) "
        f"VALUES ('{cid}', 99, 'x', 'x')"))
    check("the Backend can't change the owner", await denied(
        "UPDATE memory.conversations SET username = 'test-anatr'", ALFKI))
    check("the Backend can't change a saved turn", await denied(
        "UPDATE memory.conversation_history SET answer = 'x'", ALFKI))
    check("the Backend can't delete", await denied("DELETE FROM memory.conversations", ALFKI))
    for table in ("steps", "retrieved_passages", "background_calls", "judgements"):
        check(f"the Backend can't read logs.{table}", await denied(f"SELECT 1 FROM logs.{table}"))
    check("a user's facts are hidden from others", await denied(
        "INSERT INTO memory.user_facts (username, role, customer_id, subject, fact) "
        "VALUES ('test-alfki', 'customer', 'ALFKI', 'x', 'x')"))
    tables = rows(
        "SELECT schemaname || '.' || tablename, has_any_column_privilege("
        "'ops_sql_agent', schemaname || '.' || tablename, 'SELECT, INSERT, UPDATE') "
        "FROM pg_tables WHERE schemaname IN ('memory', 'logs')")
    check("the SQL agent's role has no access to the 8 tables",
          len(tables) == 8 and not any(access for _, access in tables))


async def test_history(a: httpx.AsyncClient, others: dict[str, httpx.AsyncClient], cid: str) -> None:
    print("history")
    path = f"/api/conversations/{cid}"
    long = (await send(a, "one two three four five six seven eight"))["conversation_id"]
    listed = (await a.get("/api/conversations")).json()
    titles = {c["conversation_id"]: c["title"] for c in listed}
    first = rows("SELECT message FROM memory.conversation_history WHERE conversation_id = %s AND turn = 1", cid)
    check("the newest conversation is first, its title is the start of the first message",
          listed[0] == {"conversation_id": long, "title": "one two three four five six…"})
    check("a short first message is the whole title", titles.get(cid) == first[0][0])
    saved = rows("SELECT turn, message, answer FROM memory.conversation_history "
                 "WHERE conversation_id = %s ORDER BY turn", cid)
    check("a conversation can be read, oldest turn first, and only its texts",
          (await a.get(path)).json() == [{"turn": t, "message": m, "answer": r} for t, m, r in saved])
    for name, c in others.items():
        ids = {x["conversation_id"] for x in (await c.get("/api/conversations")).json()}
        check(f"{name} doesn't see it in the list and can't read it",
              not ids & {cid, long} and (await c.get(path)).status_code == 404)
    async with client(None) as anonymous:
        codes = [(await anonymous.get(p)).status_code for p in ("/api/conversations", path)]
    check("without login the history is 401", codes == [401] * 2)
    codes = [(await a.request(method, path, json={"title": "x"})).status_code for method in ("PUT", "PATCH", "DELETE")]
    check("it can't be edited or deleted", codes == [405] * 3)


async def test_ratings(a: httpx.AsyncClient, cid: str) -> None:
    print("ratings")
    path = f"/api/conversations/{cid}"
    for rating in ("good", "bad"):
        saved = (await a.put(f"{path}/rating", json={"rating": rating})).status_code == 204
        check(f"rating can be set to {rating}", saved and rows(
            "SELECT rating FROM memory.conversations WHERE conversation_id = %s", cid) == [(rating,)])
    check("other values are rejected",
          (await a.put(f"{path}/rating", json={"rating": "neutral"})).status_code == 422)
    for feedback in ("up", "down"):
        saved = (await a.put(f"{path}/turns/2/feedback", json={"feedback": feedback})).status_code == 204
        check(f"an answer can get thumbs {feedback}", saved and rows(
            "SELECT turn, feedback FROM memory.conversation_history "
            "WHERE conversation_id = %s AND feedback IS NOT NULL", cid) == [(2, feedback)])
    check("other thumbs are rejected",
          (await a.put(f"{path}/turns/2/feedback", json={"feedback": "x"})).status_code == 422)
    check("a turn that doesn't exist is 404",
          (await a.put(f"{path}/turns/99/feedback", json={"feedback": "up"})).status_code == 404)


async def test_end(a: httpx.AsyncClient) -> None:
    print("end")
    cid = (await send(a, "one"))["conversation_id"]
    codes = [(await a.post(f"/api/conversations/{cid}/end")).status_code for _ in range(2)]
    check("a conversation can be ended, also twice", codes == [204, 204])
    r = await a.post("/api/chat", json={"message": "more", "conversation_id": cid})
    check("it can't be continued", r.status_code == 409)
    check("it stays stored", rows(
        "SELECT count(*) FROM memory.conversation_history WHERE conversation_id = %s", cid) == [(1,)])


async def test_memory(b: httpx.AsyncClient, a: httpx.AsyncClient) -> None:
    print("memory")

    def seen(message: str) -> tuple[str, list[str]]:
        m = remembered_with[message]
        return m["earlier"], [t["message"] for t in m["turns"]]

    first = await send(b, "t1")
    check("a first message has no memory", seen("t1") == ("", []))
    cid = first["conversation_id"]
    for message in ("t2", "blocked", "fail", "t5", "t6"):
        await send(b, message, cid)
    check("turns are sent word for word; a blocked message is never remembered, a failed one is",
          seen("t6") == ("", ["t1", "t2", "fail", "t5"]))

    real_limit, memory.COMPACT_AT_TOKENS = memory.COMPACT_AT_TOKENS, 1
    real, memory._summarize = memory._summarize, broken_summary
    try:
        await send(b, "t7", cid)
        check("if the compaction fails, the turns are sent as they are",
              seen("t7") == ("", ["t1", "t2", "fail", "t5", "t6"]))
        memory._summarize = real
        await send(b, "t8", cid)
        check("above the limit, all but the latest 3 turns go into the summary",
              seen("t8") == ("t1 t2 fail", ["t5", "t6", "t7"]))
    finally:
        memory.COMPACT_AT_TOKENS, memory._summarize = real_limit, real

    async def no_service(*args: object) -> None:
        raise httpx.ConnectError("no Chat Service (expected in this test)")

    handed_over.clear()
    hand_over, memory._hand_over = memory._hand_over, no_service
    await b.post(f"/api/conversations/{cid}/end")
    await asyncio.sleep(0.3)
    left = rows("SELECT remembered_at FROM memory.conversations WHERE conversation_id = %s", cid)
    memory._hand_over = hand_over
    await memory.update(ANATR)
    await memory.update(ANATR)
    check("the summary of an ended conversation is handed over once, a failed one is tried again",
          left == [(None,)] and handed_over == [(ANATR, cid, "t1 t2 fail t5 t6 t7 t8")])

    with superuser() as conn:
        conn.execute("INSERT INTO memory.user_facts (username, role, customer_id, subject, fact) "
                     "VALUES (%s, %s, %s, 'name', 'Is called Ana')", (ANATR.username, ANATR.role, ANATR.customer_id))
    await send(b, "new")
    check("a new conversation knows the user's facts, not the turns of the last one",
          seen("new") == ("", []) and remembered_with["new"]["facts"] == ["Is called Ana"])
    await send(a, "other user")
    check("nobody gets someone else's facts", remembered_with["other user"]["facts"] == [])


async def test_database_down(a: httpx.AsyncClient) -> None:
    print("database down")

    async def down(*args: object) -> None:
        raise PoolTimeout("no database (expected in this test)")

    real, memory._read = memory._read, down
    try:
        event = await send(a, "while it is down")
    finally:
        memory._read = real
    check("the user is told, and nothing is sent to the Chat Service",
          event["type"] == "error" and event["detail"] == DATABASE_DOWN and "while it is down" not in remembered_with)


async def test_similar(a: httpx.AsyncClient) -> None:
    """Saved answers and thumbs reach the list of answered questions."""
    shared.clear()
    first = await send(a, "similar 1")
    cid = first["conversation_id"]
    await send(a, "refused", cid)
    await send(a, "fail", cid)
    for thumb in ("down", "up"):
        await a.put(f"/api/conversations/{cid}/turns/1/feedback", json={"feedback": thumb})
    await asyncio.sleep(0.1)
    check("an answer is shared with the login's role", shared[0] == ("PUT", cid, 1, {
        "role": "customer", "learned": LEARNED}))
    check("a refused or failed one isn't, and thumbs are passed on", shared[1:] == [
        ("PATCH", cid, 1, {"usable": False}), ("PATCH", cid, 1, {"usable": True})])
    check("the user never sees what was shared", "learned" not in first)


async def broken_summary(*args: object) -> None:
    raise httpx.ConnectError("no LLM (expected in this test)")


def test_track() -> None:
    print("track of a message")
    lines: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    track.log.addHandler(handler)

    def last() -> dict:
        return json.loads(lines[-1])

    def answered(steps: list[dict], outcome: str = "answered", problem: str | None = None) -> dict:
        flow.answered(uuid4(), "customer", {
            "outcome": outcome, "duration_ms": 900, "totals": logs.totals(steps)}, steps, problem)
        return last()

    def call(**llm: object) -> list[dict]:
        step = next(s for s in TRACE["steps"] if s["llm"])
        return [{**step, "error": None, "llm": {**step["llm"], "provider": "qwen", **llm}}]

    def part(place: str, **answer: object) -> tuple[str, str]:
        with track.stage("x") as line:
            stages.describe(line, Part(question=SECRET, heading=SECRET, place=place), answer)
        return last()["level"], last()["text"]

    def report(status: str = "answered", verdict: str = "approved", error: str | None = None) -> PartReport:
        return PartReport(question=SECRET, tables=[], status=status, answer=SECRET, answered_by="agent",
                          verdict=verdict, queries=[QueryReport(purpose=SECRET, sql=SECRET, error=error)])

    try:
        track.follow({})
        track.track("x", "INFO", "x")
        check("nothing is written outside a message", not lines)

        message_id = track.new_message()
        flow.received("customer", SECRET, None)
        check("all lines of a message have its ID, also in the next service",
              last()["message_id"] == message_id == track.headers()[track.HEADER])

        line = answered([*TRACE["steps"], TRACE["steps"][-1]])
        check("it has the path, and repeated steps are counted",
              line["path"] == "prompt_injection > question > write_answer > sql_agent > sql_query x2")
        check("how full the context window was", line["context_tokens"] == 1200 and line["context_percent"] == 15)
        check("which steps failed", line["failed_steps"] == ["sql_query", "sql_query"])
        check("the backup model is yellow", line["fallback_model"] and line["level"] == "WARNING")
        check("a normal answer is blue", answered(call(input_tokens=1000, output_tokens=10))["level"] == "INFO")
        check("a context window over 75% is yellow",
              answered(call(input_tokens=6500, output_tokens=10))["level"] == "WARNING")
        check("a full one is red", answered(call(input_tokens=8190, output_tokens=2))["level"] == "ERROR")
        check("so is a request that was too long for Qwen",
              answered(call(provider="openrouter", context_exceeded=True))["level"] == "ERROR")
        check("a failed answer is red", answered([], "failed", "Guard Service is unavailable")["level"] == "ERROR")
        flow.not_saved(uuid4(), RuntimeError(SECRET))
        check("an answer that could not be saved is red", last()["level"] == "ERROR")

        levels = {
            "documents: found": part("documents", outcome="answered", sources=[1]),
            "documents: searched again": part("documents", outcome="answered", sources=[1], rewritten=True),
            "documents: nothing": part("documents", outcome="not_found"),
            "database: answered": part("orders", outcome="answered", database=[report()]),
            "database: corrected": part("orders", outcome="answered", database=[report(error="x")]),
            "database: not confirmed": part("orders", outcome="answered", database=[report(verdict="no_verdict")]),
            "database: partly": part("orders", outcome="answered", database=[report(), report("failed")]),
            "database: refused": part("orders", outcome="refused", database=[report("refused")]),
            "database: failed": part("orders", outcome="failed", database=[report("failed")]),
            "memory: answered": part("memory", outcome="answered"),
            "memory: not in it": part("memory", outcome="not_found"),
        }
        blue = {name for name, (level, _) in levels.items() if level == "INFO"}
        red = {name for name, (level, _) in levels.items() if level == "ERROR"}
        check("a part is blue if it worked, red if it broke, else yellow",
              blue == {"documents: found", "database: answered", "memory: answered"}
              and red == {"database: failed"})
        before = len(lines)
        part("documents", outcome="answered", sources=[1], shortcut="fell_back")
        check("a similar question that didn't help is yellow",
              json.loads(lines[before])["stage"] == "similar question"
              and json.loads(lines[before])["level"] == "WARNING")

        try:
            with track.stage("broken"):
                raise RuntimeError(SECRET)
        except RuntimeError:
            pass
        check("a stage that breaks is red", last()["stage"] == "broken" and last()["level"] == "ERROR")
        check("but no text of the user, the answer or an error", not any(SECRET in x for x in lines))
    finally:
        track.log.removeHandler(handler)
        track.follow({})


def metric(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0


async def test_metrics(a: httpx.AsyncClient, answered_before: float) -> None:
    print("metrics for Prometheus")
    measure_computer()
    check("this computer can be measured", metric("computer_ram_used_bytes") > 0 and metric("computer_ram_total_bytes") > 0)
    check("answers are counted", metric("assistant_answers_total", outcome="answered", role="customer") > answered_before)
    check("with the tokens of their LLM calls", metric("assistant_llm_tokens_total", kind="input", provider="qwen") >= 1000)
    text = (await a.get("/metrics")).text
    check("the page has requests with the route, not the address", 'route="/api/chat"' in text
          and "{conversation_id}" in text)
    check("and no text of a user, no username and no id of a conversation", not any(
        s in text for s in (SECRET, "test-alfki", "refused me")) and not re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-", text))


async def test_background_calls() -> None:
    print("background calls")
    reason = f"test {uuid4()}"
    call = step("llm", "summarize", 0, llm=llm("qwen", None, 50), output={"text": SECRET})
    await background_calls.record(reason, [call], "2026-12-19T10:00:00+00:00")
    with superuser() as conn:
        found = conn.execute(
            "DELETE FROM logs.background_calls WHERE reason = %s RETURNING prompt_id, prompt_version, "
            "input_tokens, ttft_ms, cost_usd > 0", (reason,)).fetchall()
    check("a summary or description is logged too", found == [("chat.documents.answer", 7, 1000, 50, True)])


def test_langfuse() -> None:
    print("langfuse")
    from ops_assistant.langfuse import _TurnIds

    exporter, sender = InMemorySpanExporter(), Langfuse()
    sender._provider = TracerProvider(id_generator=_TurnIds())
    sender._provider.add_span_processor(SimpleSpanProcessor(exporter))
    cid = uuid4()
    metadata = {"outcome": "answered", "parts": PARTS, "guard_score": 0.01, "duration_ms": 900,
                "totals": logs.totals(TRACE["steps"]), "versions": behind_answer(TRACE["versions"])}
    sender.send_turn(cid, 3, "customer", metadata, TRACE)
    spans = exporter.get_finished_spans()
    root = next(s for s in spans if s.parent is None)
    check("one trace with a step inside it for each step", len(spans) == len(TRACE["steps"]) + 1
          and {format(s.context.trace_id, "032x") for s in spans} == {trace_id(cid, 3)}
          and all(s.parent.span_id == root.context.span_id for s in spans if s is not root))
    check("every step carries the conversation", all(
        s.attributes["session.id"] == str(cid) for s in spans))
    answer = next(s for s in spans if s.name == "write_answer")
    agent = next(s for s in spans if s.name == "sql_agent")
    check("every LLM call carries its prompt's version, or the fingerprint without one",
          (answer.attributes["langfuse.version"], agent.attributes["langfuse.version"])
          == ("chat.documents.answer v7", "sql.agent.answer abc123"))
    details = {k.removeprefix("langfuse.observation.metadata."): v for k, v in agent.attributes.items()}
    check("and its prompt ID and tokens, also those of the memory", {
        "prompt_id": "sql.agent.answer", "input_tokens": 1000, "memory_tokens": 250,
        "cached_input_tokens": 400, "output_tokens": 200, "reasoning_tokens": 150}.items() <= details.items())
    check("with the real times", (root.end_time - root.start_time, answer.start_time - root.start_time)
          == (900_000_000, 200_000_000))
    usage = json.loads(answer.attributes["langfuse.observation.usage_details"])
    check("the kinds of tokens add up", sum(v for k, v in usage.items() if k != "total") == usage["total"])
    exporter.clear()
    sender.send_background("summarize", [TRACE["steps"][2]], TRACE["started_at"])
    alone = exporter.get_finished_spans()
    check("a background call is a trace of its own", len(alone) == 2
          and len({s.context.trace_id for s in alone}) == 1
          and alone[0].context.trace_id != root.context.trace_id)
    check("no text is sent", SECRET not in "".join(s.to_json() for s in [*spans, *alone]))


async def test_failures(a: httpx.AsyncClient, employee: httpx.AsyncClient, cid: str) -> None:
    print("other")
    staff = await send(employee, "one")
    part = staff["database"][0]
    check("staff get the SQL", {k: part[k] for k in DATABASE if k != "queries"}
          == {k: v for k, v in DATABASE.items() if k != "queries"}
          and part["queries"][0]["sql"] == "SELECT 1")
    check("an invalid ID is rejected", (await a.post(
        "/api/chat", json={"message": "x", "conversation_id": "1"})).status_code == 422)

    async def broken(*args: object) -> int:
        raise psycopg.OperationalError("database down (expected in this test)")

    real, conversations.save_turn = conversations.save_turn, broken
    track.log.disabled = True
    try:
        new, old = await send(a, "one"), await send(a, "one", cid)
    finally:
        conversations.save_turn, track.log.disabled = real, False
    check("the user still gets the answer when saving fails",
          new["reply"] == old["reply"] == "answer to one")
    check("an unsaved new conversation returns no ID, an existing one keeps its ID",
          new["conversation_id"] is None and old["conversation_id"] == cid
          and new["turn"] is old["turn"] is None)


def clean_up() -> None:
    with superuser() as conn:
        conn.execute("DELETE FROM memory.user_facts WHERE username = ANY(%s)",
                     ([u.username for u in (ALFKI, ANATR, EMPLOYEE, ADMIN)],))
        ids = [UUID(c) for c in created]
        conn.execute("DELETE FROM memory.conversations WHERE conversation_id = ANY(%s)", (ids,))
        left = conn.execute(
            "SELECT (SELECT count(*) FROM memory.conversation_history WHERE conversation_id = ANY(%(ids)s)) "
            "+ (SELECT count(*) FROM logs.steps WHERE conversation_id = ANY(%(ids)s))"
            "+ (SELECT count(*) FROM logs.retrieved_passages WHERE conversation_id = ANY(%(ids)s))",
            {"ids": ids}).fetchone()[0]
    check(f"test rows and their logs deleted ({len(ids)} conversations)", left == 0)


async def main() -> bool:
    chat.ask = fake_ask
    similar._send = fake_send
    memory._summarize = fake_summarize
    memory._hand_over = fake_hand_over
    memory._learn_facts = fake_facts
    prompt_versions._known = {("chat.documents.answer", "abc123"): 7}  # as if MLflow knew only this one
    data_versions._known = {"models-in-use": {"version": 2, "fingerprint": "m1"},
                            "settings-chat": {"version": 5, "fingerprint": "s5"},
                            "documents-in-use": {"version": 3, "fingerprint": "d3"}}
    prompt_versions._asked = data_versions._asked = float("inf")  # and is never asked
    answered_before = metric("assistant_answers_total", outcome="answered", role="customer")
    await pool.open()
    try:
        async with (client(ALFKI) as a, client(ANATR) as b, client(EMPLOYEE) as e, client(ADMIN) as d):
            cid = await test_turns(a)
            await test_logs(a, cid)
            await test_isolation(a, {"ANATR": b, "employee": e, "admin": d}, cid)
            await test_database(cid)
            await test_history(a, {"ANATR": b, "employee": e, "admin": d}, cid)
            await test_ratings(a, cid)
            await test_end(a)
            await test_failures(a, e, cid)
            await test_memory(b, a)
            await test_database_down(a)
            await test_similar(a)
            await test_metrics(a, answered_before)
            await test_background_calls()
            test_langfuse()
            test_track()
    finally:
        await background.stop()
        clean_up()
        await pool.close()
    print(f"\n{checks - failures}/{checks} passed")
    return failures == 0


if __name__ == "__main__":
    sys.exit(0 if asyncio.run(main(), loop_factory=selector_loop) else 1)
