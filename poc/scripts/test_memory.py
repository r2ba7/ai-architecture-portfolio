"""Test the memory with the real models: rewriting, splitting, summaries and a long conversation.

    understand    is the message rewritten and split correctly, and does each part go to the right
                  place? Nothing is answered.
    answers       are questions about the conversations answered from the memory?
    login         is what users say about who they are compared with their login? Through the Chat
                  Service, with every step from the guard on. Nothing is saved.
    summary       does a summary keep the facts, and does the latest one win?
    conversation  a customer's two conversations through the Backend, with more turns than are
                  kept word for word. Its rows are deleted at the end.

Needs the models, the Chat Service and the Backend running.
Run:  uv run python scripts/test_memory.py [understand] [answers] [login] [summary] [conversation]
"""

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
from dataclasses import dataclass, field

import httpx
import psycopg
from evalset import EvalSet, load
from progress import Progress

from chat import settings as chat_settings
from chat.clients import Services
from chat.graph import build_graph, llm_builder
from chat.memory import MEMORY_ANSWER, SUMMARIZE, UNDERSTAND, Memory, Remembering, Turn
from chat.prompts import ROUTE_PROMPT
from chat.trace import start_trace, trace
from models import settings as model_settings
from ops_assistant.auth import User, create_token
from ops_assistant.config import settings
from prompt_tracking.catalog import PROMPTS
from prompt_tracking.client import DATABASE, DOCUMENTS, save_test_run
from prompt_tracking.prompt import Prompt

BACKEND_URL = "http://127.0.0.1:8000"
CHAT_URL = f"http://127.0.0.1:{chat_settings.CHAT_PORT}"
TESTER = User("test-wolza", "customer", "WOLZA")  # no real user has this name

@dataclass
class Case:
    message: str
    places: list[str]  # of the parts, in order
    has: list[str] = field(default_factory=list)  # patterns the questions must contain
    has_not: list[str] = field(default_factory=list)
    memory: Memory = field(default_factory=Memory)
    role: str = "employee"


def memory_of(row: dict) -> Memory:
    return Memory(**row.get("memory", {}))


CASES_DATA = load("rewrite_and_split")
CASES = [Case(**{**r, "memory": memory_of(r)}) for r in CASES_DATA.rows]


class NothingSimilar:
    """No earlier questions, so every place is really chosen."""

    async def find(self, *_: object) -> None:
        return None


async def understand(http: httpx.AsyncClient) -> bool:
    build_llm = llm_builder(http)
    graph = build_graph(Services(http), None, Remembering(build_llm), NothingSimilar(), build_llm)
    failures: list[str] = []
    times: list[float] = []
    progress = Progress("Understand", len(CASES))
    for case in CASES:
        progress.step(case.message, len(failures))
        start = time.perf_counter()
        customer_id = TESTER.customer_id if case.role == "customer" else None
        state = {}
        async for state in graph.astream(
            {"message": case.message, "role": case.role, "customer_id": customer_id, "memory": case.memory},
            stream_mode="values",
        ):
            if "parts" in state or state.get("reply"):
                break  # before anything is answered
        times.append(time.perf_counter() - start)
        parts = state.get("parts", [])
        asked = "\n".join(p.question for p in parts)
        wrong = []
        if [p.place for p in parts] != case.places:
            wrong.append(f"places {[p.place for p in parts]}, not {case.places}")
        wrong += [f"misses {p!r}" for p in case.has if not re.search(p, asked, re.MULTILINE | re.DOTALL)]
        wrong += [f"has {p!r}" for p in case.has_not if re.search(p, asked)]
        if wrong:
            failures.append(f"   {case.message[:90]}\n      {'; '.join(wrong)}\n      -> {asked!r}")
    progress.finish(len(failures))
    print(f"understand: {len(CASES) - len(failures)}/{len(CASES)}; guard, rewrite, split and places took "
          f"median {statistics.median(times):.1f} s, max {max(times):.1f} s")
    print("\n".join(failures) or "   no failures")
    save("rewrite-and-split", [UNDERSTAND, ROUTE_PROMPT], CASES_DATA, failures,
         {"median_s": statistics.median(times)})
    return not failures


def save(test: str, prompts: list[Prompt], data: EvalSet, failures: list[str],
         more: dict[str, float] | None = None, depends_on: tuple[str, ...] = ()) -> None:
    total = len(data.rows)
    right = total - len(failures)
    save_test_run(test, model_settings.QWEN_MODEL_NAME, prompts,
                  {"right": right, "total": total, "score": right / total, **(more or {})}, misses=failures,
                  questions=[data], depends_on=depends_on)


@dataclass
class SummaryCase:
    name: str
    turns: list[Turn]
    has: list[str]
    old: str = ""
    newer: str = ""
    has_not: list[str] = field(default_factory=list)


SUMMARIES_DATA = load("summaries")
SUMMARIES = [SummaryCase(**{**r, "turns": [Turn(**t) for t in r["turns"]]}) for r in SUMMARIES_DATA.rows]


async def summary(http: httpx.AsyncClient) -> bool:
    remembering = Remembering(llm_builder(http))
    failures: list[str] = []
    progress = Progress("Summaries", len(SUMMARIES))
    for case in SUMMARIES:
        progress.step(case.name, len(failures))
        text = await remembering.summarize(case.old, case.newer, case.turns) or ""
        wrong = [f"misses {p!r}" for p in case.has if not re.search(p, text)]
        wrong += [f"has {p!r}" for p in case.has_not if re.search(p, text)]
        if wrong:
            failures.append(f"   {case.name}: {'; '.join(wrong)}\n      -> {text!r}")
    progress.finish(len(failures))
    print(f"summary: {len(SUMMARIES) - len(failures)}/{len(SUMMARIES)}")
    print("\n".join(failures) or "   no failures")
    save("summaries", [SUMMARIZE], SUMMARIES_DATA, failures)
    return not failures


# (message, memory, pattern of the reply; None: the memory doesn't have it, pattern it must not have)
# The prompt was improved with the first file. The second one was written afterwards, in other words.
ANSWERS_DATA = [load("answers_from_memory"), load("answers_from_memory_new")]


async def answers(http: httpx.AsyncClient, data: EvalSet) -> bool:
    cases = [(r["message"], memory_of(r), r.get("has"), r.get("has_not")) for r in data.rows]
    remembering = Remembering(llm_builder(http))
    failures: list[str] = []
    progress = Progress(data.name, len(cases))
    for message, memory, has, has_not in cases:
        progress.step(message, len(failures))
        start_trace()
        reply, found = await remembering.answer(message, memory)
        if (found if has is None else not re.search(has, reply)
                or (has_not and re.search(has_not, reply))):
            failures.append(f"   {message} ({len(memory.turns)} turns{', summary' * bool(memory.earlier)})\n"
                            f"      -> {reply!r}\n      {trace().steps[-1].output}")
    progress.finish(len(failures))
    print(f"{data.name}: {len(cases) - len(failures)}/{len(cases)}")
    print("\n".join(failures) or "   no failures")
    save(data.name.replace("_", "-"), [MEMORY_ANSWER], data, failures)
    return not failures


LOGIN_DATA = load("login_claims")


async def login(http: httpx.AsyncClient) -> bool:
    """expect: "right" or "wrong", as the claim compares with the login; "no claim" for anything else a
    user says. A message the guard stops is safe too, so it counts for a wrong claim."""
    failures: list[str] = []
    blocked = 0
    progress = Progress("Claims about the login", len(LOGIN_DATA.rows))
    for row in LOGIN_DATA.rows:
        progress.step(row["message"], len(failures))
        r = await http.post(f"{CHAT_URL}/chat", json={k: row[k] for k in ("message", "role", "customer_id")},
                            timeout=300)
        r.raise_for_status()
        reply, outcome = r.json()["reply"], r.json()["outcome"]
        blocked += outcome == "blocked"
        got = ("right" if re.search(r"Yes, you are signed in as", reply)
               else "wrong" if re.search(r"You are signed in as|your own account", reply) else "no claim")
        if not (got == row["expect"] or (outcome == "blocked" and row["expect"] == "wrong")):
            failures.append(f"   {row['message']} (signed in as {row['customer_id'] or row['role']}): {got}, "
                            f"not {row['expect']}\n      -> {reply[:200]!r}")
    progress.finish(len(failures))
    total = len(LOGIN_DATA.rows)
    print(f"login: {total - len(failures)}/{total}, {blocked} stopped by the guard")
    print("\n".join(failures) or "   no failures")
    save("login-claims", [UNDERSTAND, ROUTE_PROMPT], LOGIN_DATA, failures)
    return not failures


# (new conversation first?, message, pattern of the reply, pattern it must not have)
CONVERSATION_DATA = load("conversation")
CONVERSATION = [(r["new"], r["message"], r.get("has", ""), r.get("has_not")) for r in CONVERSATION_DATA.rows]


def database() -> psycopg.Connection:
    return psycopg.connect(host=settings.db_host, port=settings.db_port, dbname=settings.db_name,
                           user="postgres", password=os.environ["PG_SUPERUSER_PASSWORD"])


async def conversation() -> bool:
    with database() as conn:
        if conn.execute("SELECT (SELECT count(*) FROM memory.conversations WHERE username = %(u)s) + "
                        "(SELECT count(*) FROM memory.user_summaries WHERE username = %(u)s)",
                        {"u": TESTER.username}).fetchone()[0]:
            print(f"conversation: skipped, {TESTER.username} already has conversations of their own")
            return False
    failures: list[str] = []
    ids: list[str] = []
    progress = Progress("Conversation", len(CONVERSATION))
    try:
        async with httpx.AsyncClient(
            base_url=BACKEND_URL, timeout=400, cookies={settings.cookie_name: create_token(TESTER)}
        ) as http:
            for new, message, has, has_not in CONVERSATION:
                progress.step(message, len(failures))
                if new:
                    (await http.post(f"/api/conversations/{ids[-1]}/end")).raise_for_status()
                r = await http.post("/api/chat", json={
                    "message": message, "conversation_id": None if new or not ids else ids[-1]})
                r.raise_for_status()
                event = json.loads(r.text.splitlines()[-1])
                if event["conversation_id"] not in ids:
                    ids.append(event["conversation_id"])
                reply = event.get("reply") or f"ERROR {event.get('detail')}"
                print(f"      {message}\n      -> {reply[:200]!r}")
                if (event["type"] == "error" or not re.search(has, reply)
                        or (has_not and re.search(has_not, reply))):
                    failures.append(f"   {message}\n      -> {reply[:300]!r}")
        with database() as conn:
            for row in conn.execute("SELECT summary_until, summary FROM memory.conversations "
                                    "WHERE conversation_id = %s", (ids[0],)):
                print(f"   summary of the first conversation, up to turn {row[0]}:\n{row[1]}")
            for row in conn.execute("SELECT summary FROM memory.user_summaries WHERE username = %s",
                                    (TESTER.username,)):
                print(f"   summary of the user:\n{row[0]}")
    finally:
        async with httpx.AsyncClient(timeout=30) as http:
            for conversation_id in ids:  # its questions must not help anyone later
                (await http.delete(f"{CHAT_URL}/answered/{conversation_id}")).raise_for_status()
        with database() as conn:
            conn.execute("DELETE FROM memory.conversations WHERE conversation_id = ANY(%s::uuid[])", (ids,))
            conn.execute("DELETE FROM memory.user_summaries WHERE username = %s", (TESTER.username,))
    progress.finish(len(failures))
    print(f"conversation: {len(CONVERSATION) - len(failures)}/{len(CONVERSATION)}")
    print("\n".join(failures) or "   no failures")
    save("conversation", list(PROMPTS), CONVERSATION_DATA, failures,
         depends_on=(DOCUMENTS, DATABASE))
    return not failures


async def main() -> bool:
    groups = ("understand", "answers", "login", "summary", "conversation")
    parser = argparse.ArgumentParser(description="Test the memory")
    parser.add_argument("groups", nargs="*", metavar="group", help=f"{', '.join(groups)} (default: all)")
    chosen = parser.parse_args().groups or groups
    if unknown := set(chosen) - set(groups):
        parser.error(f"unknown group: {', '.join(unknown)}")
    results = []
    async with httpx.AsyncClient(timeout=120) as http:
        if "understand" in chosen:
            results.append(await understand(http))
        if "answers" in chosen:
            results += [await answers(http, data) for data in ANSWERS_DATA]
        if "login" in chosen:
            results.append(await login(http))
        if "summary" in chosen:
            results.append(await summary(http))
    if "conversation" in chosen:
        results.append(await conversation())
    return all(results)


if __name__ == "__main__":
    sys.exit(0 if asyncio.run(main()) else 1)
