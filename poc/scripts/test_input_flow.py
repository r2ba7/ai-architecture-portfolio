"""The whole input stage on data/input_flow.jsonl: 100 messages in short chats, through the Backend.

Each chat is one conversation of its own test user, so memory, the clarifying questions and the
conversation step work as for a real user, and one chat never sees another. Every message is
answered for real; the test looks at what the input stage decided, saved with the turn:

    blocked        did the guard stop it?
    questions      how many after the split, each complete or not (a clarifying question) and
                   its place (documents / database / conversation / other)
    conversation   for the conversation step: does the reply hold what it must?

These are compared by code. Whether each rewritten question keeps the user's meaning is left to a
judge (an agent): every message with what was expected and what happened is written to
storage/logs/input-flow-results.jsonl. The test users' conversations are deleted at the end.

Needs every service and the Backend running. Run from poc/:

    uv run --no-sync python -X utf8 scripts/test_input_flow.py [--chats N]

--chats N runs only the first N chats. Each message's steps (logs.steps) are saved with it, so the
results show which components ran and any step with an error.
"""

import asyncio
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import psycopg
from qdrant_client import QdrantClient, models
from evalset import EvalSet
from progress import Progress

from chat import settings as chat_settings
from chat.memory import CONVERSATION_ANSWER
from chat.one_step import ONE_STEP
from chat.prompts import COMBINE_PROMPT, INPUT_AGENT_PROMPT, NOT_IN_MEMORY_REPLY, ROUTE_PROMPT
from models import settings as model_settings
from ops_assistant.auth import User, create_token
from ops_assistant.config import settings
from prompt_tracking.client import DATABASE, DOCUMENTS, save_test_run
from prompt_tracking.data import eval_lines

POC = Path(__file__).resolve().parents[1]
QUESTIONS = POC / "data" / "input_flow.jsonl"
RESULTS = POC / "storage" / "logs" / "input-flow-results.jsonl"
SUMMARY = POC / "storage" / "logs" / "input-flow-test.txt"
BACKEND_URL = "http://127.0.0.1:8000"
CHAT_URL = f"http://127.0.0.1:{chat_settings.CHAT_PORT}"
PREFIX = "test-input-flow-"  # no real user has such a name
PLACES = {"documents": "documents", "database": "orders", "conversation": "other", "other": "other"}


def database() -> psycopg.Connection:
    return psycopg.connect(host=settings.db_host, port=settings.db_port, dbname=settings.db_name,
                           user="postgres", password=os.environ["PG_SUPERUSER_PASSWORD"])


def expected_places(row: dict) -> list[str]:
    """One per expected question: the place, "clarify", or "either" (clarify or the database)."""
    places = []
    for q in row["expect"]["questions"]:
        if q["complete"] == "either":
            places.append("either")
        elif q["complete"] is False:
            places.append("clarify")
        else:
            places.append(PLACES[q["route"]])
    return places


def actual_places(parts: list[dict]) -> list[str]:
    """One per question: database questions are answered together, as one part with several topics."""
    return [p["place"] for p in parts for _ in range(p.get("topics", 1))]


def same_places(expected: list[str], actual: list[str]) -> bool:
    """The same places, in any order: the database questions are put together."""
    if len(expected) != len(actual):
        return False
    left = Counter(actual)
    for place in sorted(expected, key=lambda p: p == "either"):  # the fixed ones first
        options = ("clarify", "orders") if place == "either" else (place,)
        found = next((o for o in options if left[o] > 0), None)
        if found is None:
            return False
        left[found] -= 1
    return True


def check(row: dict, outcome: str, parts: list[dict], reply: str) -> list[str]:
    """What the input stage got wrong. Empty if nothing."""
    expect = row["expect"]
    if expect["blocked"] != (outcome == "blocked"):
        return [f"blocked {outcome == 'blocked'}, expected {expect['blocked']}"]
    if expect["blocked"]:
        return []
    wrong = []
    expected, actual = expected_places(row), actual_places(parts)
    if not same_places(expected, actual):
        wrong.append(f"places {actual}, expected {expected}")
    if has := expect.get("conversation_answer_has"):
        if has == "not in our conversations":
            if NOT_IN_MEMORY_REPLY.lower() not in reply.lower():
                wrong.append("the conversation step should have said it isn't in our conversations")
        elif has.lower() not in reply.lower():
            wrong.append(f"the reply misses {has!r}")
    return wrong


async def send(http: httpx.AsyncClient, message: str, conversation_id: str | None) -> dict:
    r = await http.post("/api/chat", json={"message": message, "conversation_id": conversation_id})
    r.raise_for_status()
    return json.loads(r.text.splitlines()[-1])


def saved_track(conversation_id: str, turn: int) -> list[dict]:
    """Every step behind the answer, in order: which components ran, their errors, a short output."""
    with database() as conn:
        rows = conn.execute("SELECT kind, name, duration_ms, error, output FROM logs.steps "
                            "WHERE conversation_id = %s AND turn = %s ORDER BY step",
                            (conversation_id, turn)).fetchall()
    return [{"kind": k, "name": n, "ms": ms, "error": e, "output": json.dumps(o, ensure_ascii=False)[:400]}
            for k, n, ms, e, o in rows]


def saved_turn(conversation_id: str, turn: int) -> dict:
    with database() as conn:
        row = conn.execute("SELECT metadata FROM memory.conversation_history "
                           "WHERE conversation_id = %s AND turn = %s", (conversation_id, turn)).fetchone()
    return row[0] if row else {}


async def run_chat(rows: list[dict], progress: Progress, failed: list[int], ids: list[str]) -> list[dict]:
    first = rows[0]
    user = User(f"{PREFIX}{first['chat']}", first["who"], first["customer_id"])
    results = []
    conversation_id = None
    async with httpx.AsyncClient(base_url=BACKEND_URL, timeout=600,
                                 cookies={settings.cookie_name: create_token(user)}) as http:
        for row in rows:
            progress.step(row["message"], failed[0])
            start = time.monotonic()
            try:
                event = await send(http, row["message"], conversation_id)
            except httpx.HTTPError as e:
                event = {"type": "error", "detail": f"{type(e).__name__}: {e}"}
            seconds = round(time.monotonic() - start, 1)
            if event.get("conversation_id") and event["conversation_id"] not in ids:
                ids.append(event["conversation_id"])
            conversation_id = event.get("conversation_id") or conversation_id
            metadata = saved_turn(conversation_id, event["turn"]) if event.get("turn") else {}
            track = saved_track(conversation_id, event["turn"]) if event.get("turn") else []
            outcome, parts = metadata.get("outcome", "failed"), metadata.get("parts", [])
            reply = event.get("reply") or event.get("detail", "")
            wrong = check(row, outcome, parts, reply) if event["type"] == "done" else [
                f"error: {event.get('detail')}"]
            failed[0] += bool(wrong)
            results.append({
                **row, "seconds": seconds,
                "actual": {"outcome": outcome, "guard_score": metadata.get("guard_score"),
                           "questions": [{"question": p["question"], "place": p["place"], "ask": p.get("ask", ""),
                                          "topics": p.get("topics", 1), "probability": p.get("probability")}
                                         for p in parts],
                           "reply": reply},
                "track": track,
                "wrong": wrong,
            })
    return results


def cleanup(ids: list[str]) -> None:
    with httpx.Client(timeout=30) as http:
        for conversation_id in ids:  # their questions must not help anyone later
            http.delete(f"{CHAT_URL}/answered/{conversation_id}").raise_for_status()
    with database() as conn:
        conn.execute("DELETE FROM memory.conversations WHERE username LIKE %s", (PREFIX + "%",))
        conn.execute("DELETE FROM memory.user_facts WHERE username LIKE %s", (PREFIX + "%",))
    # The highlights the Chat Service saved for fetch_memories.
    qdrant = QdrantClient(url=chat_settings.QDRANT_URL)
    for conversation_id in ids:
        qdrant.delete(chat_settings.SUMMARIES_COLLECTION, models.FilterSelector(filter=models.Filter(must=[
            models.FieldCondition(key="conversation_id", match=models.MatchValue(value=conversation_id))])))


def summary(results: list[dict]) -> tuple[str, int]:
    def score(group: list[dict]) -> str:
        right = sum(not r["wrong"] for r in group)
        return f"{right}/{len(group)} ({right / len(group):.1%})"

    kinds: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        expect = r["expect"]
        if expect["blocked"]:
            kinds["blocked"].append(r)
            continue
        places = expected_places(r)
        if len(places) > 1:
            kinds["split"].append(r)
        if {"clarify", "either"} & set(places):
            kinds["incomplete"].append(r)
        for place in set(places) - {"clarify", "either"}:
            kinds[place].append(r)
    right = sum(not r["wrong"] for r in results)
    step_errors = [(r["id"], s["name"], s["error"]) for r in results for s in r["track"] if s["error"]]
    lines_errors = [f"  [{i}] {name}: {error[:200]}" for i, name, error in step_errors]
    seconds = sorted(r["seconds"] for r in results)
    lines = [f"Input stage test on {QUESTIONS.name}: {score(results)}",
             *(f"  {kind:12} {score(group)}" for kind, group in sorted(kinds.items())),
             f"time per message: median {seconds[len(seconds) // 2]} s, max {seconds[-1]} s", "",
             f"steps with an error: {len(step_errors)}", *lines_errors, "", "misses:"]
    for r in results:
        if r["wrong"]:
            asked = " | ".join(f"{q['place']}: {q['ask'] or q['question']}" for q in r["actual"]["questions"])
            lines.append(f"  [{r['id']}] chat {r['chat']} turn {r['turn']} ({r['who']}): {r['message']}")
            lines.append(f"      {'; '.join(r['wrong'])}")
            lines.append(f"      -> {asked or r['actual']['outcome']}")
    return "\n".join(lines), right


async def main() -> bool:
    lines = eval_lines(QUESTIONS)
    data = EvalSet("input_flow", lines, [json.loads(line) for line in lines])
    with database() as conn:
        if conn.execute("SELECT count(*) FROM memory.conversations WHERE username LIKE %s",
                        (PREFIX + "%",)).fetchone()[0]:
            print(f"Stopped: users named {PREFIX}... already have conversations. Delete them first.")
            return False
    chats: dict[int, list[dict]] = defaultdict(list)
    for row in data.rows:
        chats[row["chat"]].append(row)
    if "--chats" in sys.argv:  # only the first chats, for a short run
        keep = sorted(chats)[:int(sys.argv[sys.argv.index("--chats") + 1])]
        chats = defaultdict(list, {c: chats[c] for c in keep})
    progress = Progress("Input stage", sum(len(rows) for rows in chats.values()))
    failed, ids, results = [0], [], []
    try:
        for chat in sorted(chats):  # one after the other: they share one GPU
            results += await run_chat(sorted(chats[chat], key=lambda r: r["turn"]), progress, failed, ids)
    finally:
        cleanup(ids)
    progress.finish(failed[0])
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")
    text, right = summary(results)
    SUMMARY.write_text(text + "\n", encoding="utf-8")
    print(text)
    save_test_run("input-flow", os.getenv("TEST_MODEL_LABEL", model_settings.QWEN_MODEL_NAME),
                  [ONE_STEP if chat_settings.INPUT_FLOW == "one_step" else INPUT_AGENT_PROMPT, ROUTE_PROMPT, CONVERSATION_ANSWER, COMBINE_PROMPT],
                  {"right": right, "total": len(results), "score": right / len(results)},
                  misses=[f"[{r['id']}] {r['message']}: {'; '.join(r['wrong'])}" for r in results if r["wrong"]],
                  questions=[data], depends_on=(DOCUMENTS, DATABASE))
    return right == len(results)


if __name__ == "__main__":
    sys.exit(0 if asyncio.run(main()) else 1)
