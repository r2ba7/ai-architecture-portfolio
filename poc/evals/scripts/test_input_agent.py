"""Test of the input agent alone: does it give every part of a message the right action?

evals/questions/input/input_agent.jsonl (tuned on) or evals/questions/input/input_agent_holdout.jsonl (--set input_agent_holdout,
written without seeing the prompt): each line is a message with who sends it, the latest turns
before it, facts the user told us about themselves, and memories from earlier conversations (stored
for a test user, removed afterwards).
expect lists the accepted kinds of actions (database, documents, reply, ask, discard): two database
parts count as database, as they go to the SQL agent together. Some lines also say which tool must
have been used, or what a reply or a query must contain.

Needs: LLM gateway, SQL agent (names), embedding service, Qdrant.
Writes storage/logs/<set>-results.jsonl and saves the score in MLflow.

Run (from poc/):  uv run python evals/scripts/test_input_agent.py [--set input_agent_holdout] [--limit N]
--limit: only the first N messages; saved apart, it is no score.
"""

import asyncio
import json
import os
import sys
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import psycopg
from evalset import final_cases, load
from hop_metrics import Measured, hop_metrics, suite_name
from test_runs import TestRun
from progress import Progress
from qdrant_client import AsyncQdrantClient, models

from chat import settings
from chat.clients import Services
from chat.graph import llm_builder
from chat.input_agent import Asker, InputAgent
from chat.memory import Memory, Turn
from chat.names import NameList
from chat.past import PastConversations
from chat.prompts import INPUT_AGENT_PROMPT
from chat.trace import start_trace
from models import settings as model_settings
from ops_assistant.config import settings as app_settings
from prompt_tracking.client import DATABASE, DOCUMENTS, save_test_run

LOGS = Path(__file__).resolve().parents[2] / "storage" / "logs"
PREFIX = "test-input-agent-"  # no real user has such a name


def database() -> psycopg.Connection:
    return psycopg.connect(host=app_settings.db_host, port=app_settings.db_port, dbname=app_settings.db_name,
                           user="postgres", password=os.environ["PG_SUPERUSER_PASSWORD"])


def check(row: dict, actions: list[str], tools: list[str], handled: list[dict]) -> list[str]:
    wrong = []
    if set(actions) not in [set(e) for e in row["expect"]]:
        wrong.append(f"actions {sorted(set(actions))}, expected one of {row['expect']}")
    wrong += [f"{t} was not used" for t in row.get("tools", []) if t not in tools]
    replies = " ".join(h["text"] for h in handled if h["action"] == "reply").lower()
    if (has := row.get("reply_has")) and has not in replies:
        wrong.append(f"the reply doesn't say {has!r}")
    queries = " ".join(h["text"] for h in handled if h["action"] in ("database", "documents")).lower()
    if (has := row.get("query_has")) and has not in queries:
        wrong.append(f"no query says {has!r}")
    return wrong


async def run_one(agent: InputAgent, past: PastConversations, row: dict) -> dict:
    username, role = f"{PREFIX}{row['id']}", row["who"]
    now = datetime.now(UTC)
    for m in row.get("memories", []):
        conversation_id, at = uuid.uuid4(), now - timedelta(days=m["days_ago"])
        with database() as conn:  # the vector DB has only the id; the text is read from here
            conn.execute("INSERT INTO memory.conversations (conversation_id, username, role, customer_id, started_at, "
                         "last_active_at, ended_at, remembered_at, summary) VALUES (%s, %s, %s, %s, %s, %s, %s, now(), %s)",
                         (conversation_id, username, role, row.get("customer_id"), at, at, at, m["summary"]))
        await past.save(conversation_id, username, role, m["summary"], at)
    trace = start_trace()
    start = time.perf_counter()
    result = await agent(Asker(
        message=row["message"], role=role, customer_id=row.get("customer_id"), username=username,
        conversation_id=None, memory=Memory(turns=[Turn(**t) for t in row.get("turns", [])], facts=row.get("facts", []))))
    measured = Measured(time.perf_counter() - start, trace.steps)
    handled = [h.model_dump() for h in result.handled]
    wrong = check(row, [h["action"] for h in handled], result.tools, handled)
    return {**row, "handled": handled, "tools": result.tools, "calls": result.calls,
            "seconds": result.seconds,
            "turned_down": sum(not r["accepted"] for r in result.results), "finished": result.finished, "stopped": result.stopped, "wrong": wrong, "measured": measured,
            "started_at": trace.started_at}


# What the input split sets call a place, as the agent's action.
ACTIONS = {"orders": "database", "documents": "documents", "clarify": "ask"}


def final_rows() -> tuple[list, list[dict]]:
    """The 100 cases of the final run, in the form of this test."""
    sets, cases = final_cases("input_agent")
    rows = []
    for case in cases:
        row = {**case.row, "id": case.key}
        if isinstance(row["expect"], dict):
            row["expect"] = [[ACTIONS[p] for p in row["expect"]["places"]]]
        rows.append(row)
    return sets, rows


async def run_all(rows: list[dict]) -> list[dict]:
    qdrant = AsyncQdrantClient(url=settings.QDRANT_URL, timeout=30)
    test_users = models.Filter(should=[models.FieldCondition(
        key="username", match=models.MatchValue(value=f"{PREFIX}{r['id']}")) for r in rows])
    results, failed = [], 0
    async with httpx.AsyncClient(timeout=settings.HTTP_TIMEOUT_S) as http:
        services = Services(http)
        past = PastConversations(qdrant, services)
        await past.open()
        agent = InputAgent(llm_builder(http), NameList(services), past)
        progress = Progress("Input agent", len(rows))
        try:
            for row in rows:
                progress.step(row["message"], failed)
                result = await run_one(agent, past, row)
                failed += bool(result["wrong"])
                results.append(result)
        finally:
            await qdrant.delete(settings.SUMMARIES_COLLECTION,
                                points_selector=models.FilterSelector(filter=test_users), wait=True)
            await qdrant.close()
            with database() as conn:
                conn.execute("DELETE FROM memory.conversations WHERE username LIKE %s", (PREFIX + "%",))
        progress.finish(failed)
    return results


def main() -> bool:
    name = sys.argv[sys.argv.index("--set") + 1] if "--set" in sys.argv else "input_agent"
    final = "--final" in sys.argv  # the cases of evals/gates/final_samples.json
    if final:
        name = "final-input-agent"
        sets, rows = final_rows()
    else:
        sets = [load(name)]
        rows = sets[0].rows
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    results = asyncio.run(run_all(rows[:limit]))
    measured = [r.pop("measured") for r in results]
    started = [r.pop("started_at") for r in results]
    (LOGS / f"{name.replace('_', '-')}-results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")
    right = sum(not r["wrong"] for r in results)
    for r in results:
        mark = "ok  " if not r["wrong"] else "MISS"
        print(f"{mark} {r['id']:>2} {r['message'][:60]!r}  ({r['calls']} calls, {r['seconds']} s)")
        for h in r["handled"]:
            print(f"        {h['action']:9} {h['part'][:45]!r} -> {h['text'][:80]!r}")
        for w in r["wrong"]:
            print(f"        ! {w}")
    print(f"\n{right}/{len(results)} right, {sum(r['finished'] for r in results)} finished by the agent itself")
    url = save_test_run(suite_name(name, limit is not None), model_settings.QWEN_MODEL_NAME, [INPUT_AGENT_PROMPT], {
        "right": right, "total": len(results), "score": right / len(results),
        "finished": sum(r["finished"] for r in results),
        "mean_calls": sum(r["calls"] for r in results) / len(results),
        "turned_down": sum(r["turned_down"] for r in results), **hop_metrics(measured)},
        settings_used={"max_calls": settings.INPUT_AGENT_MAX_CALLS},
        misses=[str(r["id"]) for r in results if r["wrong"]], questions=sets,
        depends_on=[DATABASE, DOCUMENTS])
    if final:
        run = TestRun("input agent")
        for r, m, at in zip(results, measured, started, strict=True):
            run.case(str(r["id"]), at, m.seconds, m.steps, {"right": not r["wrong"]},
                     question=r["message"], who=r["who"], customer_id=r.get("customer_id"), turns=r.get("turns", []),
                     expected=r["expect"], answer=r["handled"], problem=r["wrong"])
        run.close(url)
    return right == len(results)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
