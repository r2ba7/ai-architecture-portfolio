"""Test of the memory with the real models, on conversations put straight into the database.

evals/questions/memory/memory.jsonl: test users, each with finished conversations (dated some days ago) and
questions about them. For every user:

    1. the conversations go into memory.conversations / conversation_history, as if they had
       happened. The last one is ended through the Backend, which then writes the summary of every
       ended conversation of the user with the real summary step and hands it to the Chat Service
       (one summary, one vector, for fetch_memories). It also writes the user's facts
       (memory.user_facts) with the real fact steps.
    2. summary: each conversation is shown with the summary written for it and the one stored.
       keeps: words the summary must hold (answered questions). drops: words it must leave out
       (small talk, a discarded insult, a blocked message).
       facts: the user's facts after all conversations. has: words they must hold. drops: words
       they must not (an old name or preference after a correction, a blocked message, questions
       the user asked and answers of the assistant).
    4. compaction ("current"): a long conversation still going on, put in the same way; its next
       message must wait for a compaction, and a question about its first turns must be answered.
    3. recall: each question is asked in a new conversation through the Backend, so only the
       facts (always given to the input agent) or fetch_memories can know the answer. fetched: words what fetch_memories gave must hold (was
       the right conversation found?). has: words the reply must hold (has_any: one of them).

Everything is shown in full. The test users' conversations, summaries and facts are deleted at the end.

Needs every service and the Backend running. Run from poc/:

    uv run --no-sync python -X utf8 evals/scripts/test_memory.py
"""

import asyncio
import json
import os
import sys
import time
import uuid
from datetime import UTC, datetime, timedelta

import httpx
import psycopg
from evalset import load
from progress import Progress
from psycopg.types.json import Jsonb
from qdrant_client import QdrantClient, models

from chat import settings as chat_settings
from chat.facts import FIND_FACTS, SAME_SUBJECT
from chat.memory import SUMMARIZE
from chat.prompts import INPUT_AGENT_PROMPT
from models import settings as model_settings
from ops_assistant.auth import User, create_token
from ops_assistant.config import settings
from prompt_tracking.client import save_test_run

BACKEND_URL = "http://127.0.0.1:8000"
CHAT_URL = f"http://127.0.0.1:{chat_settings.CHAT_PORT}"
PREFIX = "test-memory-"  # no real user has such a name
SUMMARY_WAIT_S = 600  # for all summaries of one user


def database() -> psycopg.Connection:
    return psycopg.connect(host=settings.db_host, port=settings.db_port, dbname=settings.db_name,
                           user="postgres", password=os.environ["PG_SUPERUSER_PASSWORD"], autocommit=True)


def put_in(user: User, conversations: list[dict]) -> list[str]:
    """The conversations as if they had happened. Returns their ids, in order."""
    now = datetime.now(UTC)
    ids = []
    with database() as conn:
        for c in conversations:
            cid = str(uuid.uuid4())
            ended = None if c.get("end_now") else now - timedelta(days=c["days_ago"])
            started = (ended or now) - timedelta(minutes=10)
            conn.execute(
                "INSERT INTO memory.conversations (conversation_id, username, role, customer_id, "
                "started_at, last_active_at, ended_at) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (cid, user.username, user.role, user.customer_id, started, ended or now, ended))
            for turn, t in enumerate(c["turns"], start=1):
                parts = [{"question": t["message"], "place": "other", "discarded": True}] if t.get("discarded") else []
                conn.execute(
                    "INSERT INTO memory.conversation_history (conversation_id, turn, message, answer, "
                    "metadata, created_at) VALUES (%s, %s, %s, %s, %s, %s)",
                    (cid, turn, t["message"], t["answer"], Jsonb({"outcome": t["outcome"], "parts": parts}),
                     started + timedelta(minutes=turn)))
            ids.append(cid)
    return ids


def wait_for_summaries(user: User) -> bool:
    """Until every conversation of the user is remembered (handed to the Chat Service)."""
    deadline = time.monotonic() + SUMMARY_WAIT_S
    while time.monotonic() < deadline:
        with database() as conn:
            left = conn.execute("SELECT count(*) FROM memory.conversations WHERE username = %s "
                                "AND remembered_at IS NULL", (user.username,)).fetchone()[0]
        if not left:
            return True
        time.sleep(2)
    return False


def stored(qdrant: QdrantClient, cid: str) -> str:
    """What the vector DB keeps for the conversation: one point, without the summary's text."""
    points = qdrant.retrieve(chat_settings.SUMMARIES_COLLECTION, [cid], with_payload=True)
    if not points:
        return "(nothing)"
    return "one point, no text" if "summary" not in points[0].payload else "WRONG: the text is stored too"


def check_summary(summary: str, conversation: dict) -> list[str]:
    text = summary.lower()
    return ([f"misses {w!r}" for w in conversation["keeps"] if w.lower() not in text]
            + [f"should leave out {w!r}" for w in conversation["drops"] if w.lower() in text])


def user_facts(user: User) -> list[str]:
    with database() as conn:
        rows = conn.execute("SELECT subject, fact FROM memory.user_facts WHERE username = %s AND role = %s "
                            "ORDER BY updated_at, fact_id", (user.username, user.role)).fetchall()
    return [f"{subject}: {fact}" for subject, fact in rows]


def check_facts(facts: list[str], expected: dict) -> list[str]:
    text = "\n".join(facts).lower()
    return ([f"facts miss {w!r}" for w in expected.get("has", []) if w.lower() not in text]
            + [f"facts should leave out {w!r}" for w in expected.get("drops", []) if w.lower() in text])


def check_reply(reply: str, question: dict, fetched: str) -> list[str]:
    """fetched: what fetch_memories gave. Checked first: was the right conversation found?"""
    wrong = [f"fetch_memories did not bring {w!r}" for w in question.get("fetched", []) if w.lower() not in fetched.lower()]
    text = reply.lower()
    wrong += [f"the reply misses {w!r}" for w in question.get("has", []) if w.lower() not in text]
    if (any_of := question.get("has_any")) and not any(w.lower() in text for w in any_of):
        wrong.append(f"says none of {any_of}")
    return wrong


def agent_step(cid: str) -> dict:
    """What the input agent did for the first turn of a conversation."""
    with database() as conn:
        row = conn.execute("SELECT output FROM logs.steps WHERE conversation_id = %s AND turn = 1 "
                           "AND kind = 'check' AND name = 'input_agent'", (cid,)).fetchone()
    return row[0] if row else {}


def agent_calls(cid: str | None) -> list[list[str]]:
    """The tool calls of each LLM call of the input agent, for the first turn."""
    if not cid:
        return []
    with database() as conn:
        rows = conn.execute("SELECT output FROM logs.steps WHERE conversation_id = %s AND turn = 1 "
                            "AND kind = 'llm' AND name = 'input_agent' ORDER BY step", (cid,)).fetchall()
    return [r[0].get("calls", []) for r in rows]


def cleanup(qdrant: QdrantClient, ids: list[str]) -> None:
    with httpx.Client(timeout=30) as http:
        for cid in ids:
            http.delete(f"{CHAT_URL}/answered/{cid}")
            qdrant.delete(chat_settings.SUMMARIES_COLLECTION, models.FilterSelector(filter=models.Filter(must=[
                models.FieldCondition(key="conversation_id", match=models.MatchValue(value=cid))])))
    with database() as conn:
        conn.execute("DELETE FROM memory.conversations WHERE username LIKE %s", (PREFIX + "%",))
        conn.execute("DELETE FROM memory.user_facts WHERE username LIKE %s", (PREFIX + "%",))


async def ask(http: httpx.AsyncClient, message: str, conversation_id: str | None = None) -> dict:
    """The last event, with the stages shown on the way under "stages"."""
    r = await http.post("/api/chat", json={"message": message, "conversation_id": conversation_id})
    r.raise_for_status()
    events = [json.loads(line) for line in r.text.splitlines()]
    return {**events[-1], "stages": [e["stage"] for e in events if e["type"] == "progress"]}


async def run_user(row: dict, qdrant: QdrantClient, progress: Progress, failed: list[int],
                   ids: list[str], misses: list[str]) -> None:
    user = User(row["user"], row["role"], row["customer_id"])
    print(f"\n{'=' * 100}\nUSER {user.username} ({user.role}{', ' + user.customer_id if user.customer_id else ''})")
    cids = put_in(user, row["conversations"])
    ids += cids
    async with httpx.AsyncClient(base_url=BACKEND_URL, timeout=600,
                                 cookies={settings.cookie_name: create_token(user)}) as http:
        last = next(cid for cid, c in zip(cids, row["conversations"]) if c.get("end_now"))
        (await http.post(f"/api/conversations/{last}/end")).raise_for_status()
        done = await asyncio.to_thread(wait_for_summaries, user)
        if not done:
            print(f"!! not every summary was written within {SUMMARY_WAIT_S} s")
        with database() as conn:
            summaries = dict(conn.execute("SELECT conversation_id::text, coalesce(summary, '') "
                                          "FROM memory.conversations WHERE username = %s", (user.username,)).fetchall())

        print("\n--- SUMMARIES ---")
        for i, (cid, c) in enumerate(zip(cids, row["conversations"]), start=1):
            progress.step(f"summary {user.username} #{i}", failed[0])
            when = "ended now" if c.get("end_now") else f"{c['days_ago']} days ago"
            print(f"\n[conversation {i}, {when}]")
            for t in c["turns"]:
                note = " (discarded)" if t.get("discarded") else " (blocked)" if t["outcome"] == "blocked" else ""
                print(f"  User: {t['message']}{note}\n  Assistant: {t['answer']}")
            print("  SUMMARY:\n" + ("\n".join(f"    {line}" for line in summaries.get(cid, "").splitlines()) or "    (empty)"))
            print("  STORED IN QDRANT (one vector): " + stored(qdrant, cid))
            wrong = check_summary(summaries.get(cid, ""), c)
            print(f"  -> {'OK' if not wrong else 'WRONG: ' + '; '.join(wrong)}")
            if wrong:
                failed[0] += 1
                misses.append(f"summary {user.username} #{i}: {'; '.join(wrong)}")

        if "facts" in row:
            progress.step(f"facts {user.username}", failed[0])
            facts = user_facts(user)
            print("\n--- FACTS (memory.user_facts, given to the input agent with every message) ---")
            print("\n".join(f"    {f}" for f in facts) or "    (none)")
            wrong = check_facts(facts, row["facts"])
            print(f"  -> {'OK' if not wrong else 'WRONG: ' + '; '.join(wrong)}")
            if wrong:
                failed[0] += 1
                misses.append(f"facts {user.username}: {'; '.join(wrong)}")

        print("\n--- RECALL (each question in a new conversation) ---")
        for q in row["questions"]:
            progress.step(f"recall {user.username}: {q['ask']}", failed[0])
            event = await ask(http, q["ask"])
            if event.get("conversation_id"):
                ids.append(event["conversation_id"])
            reply = event.get("reply") or event.get("detail", "")
            step = agent_step(event["conversation_id"]) if event.get("conversation_id") else {}
            print(f"\n  Q: {q['ask']}\n  A: {reply}")
            print(f"  agent tools: {step.get('tools')}")
            fetched = "\n".join(r["said"] for r in step.get("results", []) if r["tool"] == "fetch_memories")
            calls = [c for s in agent_calls(event.get("conversation_id")) for c in s if c.startswith("fetch_memories")]
            print(f"  fetch_memories called as: {calls or 'not called'}")
            if fetched:
                print(f"  fetch_memories gave (~{len(fetched) // 4} tokens):\n" + "\n".join(f"    {line}" for line in fetched.splitlines()))
            wrong = check_reply(reply, q, fetched) if event.get("type") == "done" else [f"error: {reply}"]
            print(f"  -> {'OK' if not wrong else 'WRONG: ' + '; '.join(wrong)}")
            if wrong:
                failed[0] += 1
                misses.append(f"recall {user.username}: {q['ask']}: {'; '.join(wrong)}")


async def run_compaction(row: dict, progress: Progress, failed: list[int], ids: list[str],
                         misses: list[str]) -> None:
    """A long conversation still going on: its next message must wait for a compaction, and the
    answer to a question about its first turns must come from there."""
    case = row.get("current")
    if not case:
        return
    user = User(row["user"], row["role"], row["customer_id"])
    progress.step(f"compaction {user.username}", failed[0])
    cid = put_in(user, [{**case, "end_now": True}])[0]  # not ended: it is going on
    ids.append(cid)
    print(f"\n--- COMPACTION ({len(case['turns'])} earlier turns in the conversation going on) ---")
    async with httpx.AsyncClient(base_url=BACKEND_URL, timeout=600,
                                 cookies={settings.cookie_name: create_token(user)}) as http:
        event = await ask(http, case["ask"], cid)
    with database() as conn:
        summary, until = conn.execute("SELECT coalesce(summary, ''), summary_until FROM memory.conversations "
                                      "WHERE conversation_id = %s", (cid,)).fetchone()
    reply = event.get("reply") or event.get("detail", "")
    print(f"  stages shown: {event['stages']}")
    print(f"  compaction summary (turns 1 to {until}):\n" + ("\n".join(f"    {line}" for line in summary.splitlines()) or "    (none)"))
    with database() as conn:
        out = conn.execute("SELECT output FROM logs.steps WHERE conversation_id = %s AND kind = 'check' "
                           "AND name = 'input_agent' ORDER BY turn DESC LIMIT 1", (cid,)).fetchone()
    step = out[0] if out else {}
    print(f"\n  Q: {case['ask']}\n  A: {reply}\n  agent tools: {step.get('tools')}")
    for r in step.get("results", []):
        if r["tool"] == "fetch_memories":
            print("  fetch_memories gave:\n" + "\n".join(f"    {line}" for line in r["said"].splitlines()))
    wrong = [] if "compact" in event["stages"] else ["no compaction was shown"]
    wrong += [] if summary else ["no compaction summary was written"]
    wrong += check_reply(reply, case, "\n".join(r["said"] for r in step.get("results", []) if r["tool"] == "fetch_memories"))
    print(f"  -> {'OK' if not wrong else 'WRONG: ' + '; '.join(wrong)}")
    if wrong:
        failed[0] += 1
        misses.append(f"compaction {user.username}: {'; '.join(wrong)}")


async def main() -> bool:
    data = load("memory")
    with database() as conn:
        if conn.execute("SELECT (SELECT count(*) FROM memory.conversations WHERE username LIKE %s) + "
                        "(SELECT count(*) FROM memory.user_facts WHERE username LIKE %s)",
                        (PREFIX + "%", PREFIX + "%")).fetchone()[0]:
            print(f"Stopped: users named {PREFIX}... already have conversations or facts. Delete them first.")
            return False
    total = sum(len(r["conversations"]) + len(r["questions"]) + ("current" in r) + ("facts" in r) for r in data.rows)
    progress = Progress("Memory", total)
    qdrant = QdrantClient(url=chat_settings.QDRANT_URL)
    failed, ids, misses = [0], [], []
    try:
        for row in data.rows:  # one after the other: they share one GPU
            await run_user(row, qdrant, progress, failed, ids, misses)
            await run_compaction(row, progress, failed, ids, misses)
    finally:
        cleanup(qdrant, ids)
    progress.finish(failed[0])
    right = total - failed[0]
    print(f"\nMemory test: {right}/{total} right")
    for m in misses:
        print(f"  {m}")
    save_test_run("memory", model_settings.QWEN_MODEL_NAME, [SUMMARIZE, FIND_FACTS, SAME_SUBJECT, INPUT_AGENT_PROMPT],
                  {"right": right, "total": total, "score": right / total}, misses=misses, questions=[data])
    return right == total


if __name__ == "__main__":
    sys.exit(0 if asyncio.run(main()) else 1)
