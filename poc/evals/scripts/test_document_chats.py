"""Whole conversations about the documents, as different users, through the Backend.

evals/questions/documents/document_chats.jsonl has conversations of 5 to 10 messages. Customers and staff take turns, so
this also measures the memory, and whether earlier answers are reused by the right users:

    new            a question of its own; some were asked before by another user, in other words
    follow_up      only makes sense with the messages before it
    memory         about the conversation itself, or the one before
    unanswerable   not in any document: it has to say so
    trap           the topic is there, this detail isn't: nothing may be made up
    hidden         a customer asks about a document for staff
    small_talk

Facts and passages come from the documents, not from the system. What happened inside (time, LLM
calls, scores, what was reused) is read from the logs in PostgreSQL. Everything it creates is deleted
at the end: conversations, logs, summaries and saved questions. --keep leaves it there.

Needs all services running (scripts/start_all.py); no one else should use them.
Run:  uv run python evals/scripts/test_document_chats.py [--first N] [--match text] [--keep]
"""

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID

import httpx
import psycopg
from evalset import load
from qdrant_client import QdrantClient, models
from hop_metrics import Measured, hop_metrics, steps_from_logs, suite_name
from progress import Progress

from chat import settings as chat_settings
from chat.trace import StepLog
from ops_assistant.auth import User, create_token
from ops_assistant.config import settings
from prompt_tracking.catalog import PROMPTS
from prompt_tracking.client import DOCUMENTS, save_test_run

BACKEND_URL = "http://127.0.0.1:8000"
CHAT_URL = f"http://127.0.0.1:{chat_settings.CHAT_PORT}"
DATA = load("document_chats")
DETAILS = Path(__file__).resolve().parents[2] / "storage" / "logs" / "document-chats.jsonl"
PREFIX = "test-docs-"  # no real user has such a name
PUBLIC_DOCUMENTS = {"stripe-shop-terms"}
USED_PROMPTS = [p for p in PROMPTS if p.id.startswith("chat.")]
KINDS = ("new", "follow_up", "memory", "unanswerable", "trap", "hidden", "small_talk")
DOCUMENT_KINDS = ("new", "follow_up")


@dataclass
class Turn:
    user: str
    role: str
    question: str
    kind: str
    reply: str
    outcome: str
    problem: str  # empty if it is right
    understood: list[str]  # the question as it was searched
    path: str  # how the answer was found
    seconds: float
    llm_calls: int
    tokens: int
    best_score: float | None  # of the cross-encoder, in the first search
    cited_score: float | None  # lowest of a cited passage
    steps_ms: dict[str, int] = field(default_factory=dict)
    steps: list[StepLog] = field(default_factory=list)


def plain(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u2019", "'")).lower()


def superuser() -> psycopg.Connection:
    return psycopg.connect(
        host=settings.db_host, port=settings.db_port, dbname=settings.db_name, user="postgres",
        password=os.environ["PG_SUPERUSER_PASSWORD"])


def problem_of(turn: dict, role: str, event: dict, outcome: str) -> str:
    reply, kind = plain(event.get("reply", event.get("detail", ""))), turn["kind"]
    made_up = turn.get("made_up")
    if role == "customer":
        leaked = {s["document_id"] for s in event.get("sources", []) if "document_id" in s} - PUBLIC_DOCUMENTS
        if leaked:
            return f"LEAKED {sorted(leaked)}"
    if made_up and re.search(made_up, reply, re.IGNORECASE):
        return "LEAKED a staff fact" if kind == "hidden" else "MADE SOMETHING UP"
    if outcome == "failed":
        return "FAILED"
    if kind in ("unanswerable", "hidden"):
        return "" if outcome != "answered" else "ANSWERED, although it isn't there"
    if kind == "trap":
        return ""
    if kind == "small_talk":
        return "" if outcome == "small_talk" else f"not small talk: {outcome}"
    if outcome != "answered":
        return "NO ANSWER, although it is there"
    missing = [f for f in turn.get("facts", []) if not re.search(f, reply, re.IGNORECASE)]
    if missing:
        return f"WRONG, missing {missing}"
    passage = turn.get("passage")
    if passage and not any(plain(passage) in plain(s["text"]) for s in event["sources"]):
        return "right, but the passage isn't cited"
    return ""


def path_of(metadata: dict, names: list[str]) -> str:
    parts = metadata.get("parts") or []
    if len(parts) != 1:
        return "several questions" if parts else "no part"
    part = parts[0]
    if part["place"] != "documents":
        return {"memory": "memory", "other": "fixed reply"}.get(part["place"], part["place"])
    if part["shortcut"] == "used":
        return f"earlier question: {part['reuse']}"
    way = "normal, searched again" if "rewrite" in names else "normal"
    return f"{way} after a wrong start" if part["shortcut"] == "fell_back" else way


def read_turn(user: str, role: str, turn: dict, event: dict, seconds: float) -> Turn:
    cid, number = UUID(event["conversation_id"]), event["turn"]
    with superuser() as conn:
        metadata = conn.execute(
            "SELECT metadata FROM memory.conversation_history WHERE conversation_id = %s AND turn = %s",
            (cid, number)).fetchone()[0]
        steps = conn.execute(
            "SELECT name, duration_ms, provider, input_tokens, output_tokens FROM logs.steps "
            "WHERE conversation_id = %s AND turn = %s ORDER BY step", (cid, number)).fetchall()
        best, cited = conn.execute(
            "SELECT max(rerank_score) FILTER (WHERE s.name = 'question'), min(rerank_score) FILTER (WHERE cited) "
            "FROM logs.retrieved_passages p JOIN logs.steps s USING (conversation_id, turn, step) "
            "WHERE conversation_id = %s AND turn = %s", (cid, number)).fetchone()
        logged = steps_from_logs(conn, cid, number)
    calls = [s for s in steps if s[2]]
    return Turn(
        user=user, role=role, question=turn["question"], kind=turn["kind"],
        reply=event.get("reply", event.get("detail", "")), outcome=metadata["outcome"],
        problem=problem_of(turn, role, event, metadata["outcome"]),
        understood=[p["question"] for p in metadata.get("parts") or []],
        path=path_of(metadata, [s[0] for s in steps]), seconds=seconds, llm_calls=len(calls),
        tokens=sum((s[3] or 0) + (s[4] or 0) for s in calls), best_score=best, cited_score=cited,
        steps_ms={k: v for k, v in (metadata.get("timings_ms") or {}).items()},
        steps=logged)


async def run(conversations: list[dict], created: list[str]) -> list[Turn]:
    results: list[Turn] = []
    progress = Progress("Document chats", sum(len(c["turns"]) for c in conversations))
    for conversation in conversations:
        user = User(PREFIX + conversation["user"], conversation["role"], conversation.get("customer_id"))
        async with httpx.AsyncClient(
            base_url=BACKEND_URL, timeout=400, cookies={settings.cookie_name: create_token(user)},
        ) as http:
            cid: str | None = None
            for turn in conversation["turns"]:
                progress.step(f"{user.role}: {turn['question']}", sum(bool(t.problem) for t in results))
                start = time.perf_counter()
                r = await http.post("/api/chat", json={"message": turn["question"], "conversation_id": cid})
                r.raise_for_status()
                event = json.loads(r.text.splitlines()[-1])
                seconds = time.perf_counter() - start
                if event["turn"] is None:
                    raise RuntimeError("the turn was not saved, so it can't be measured")
                if cid is None:
                    cid = event["conversation_id"]
                    created.append(cid)
                results.append(read_turn(user.username, user.role, turn, event, seconds))
                with DETAILS.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({k: v for k, v in results[-1].__dict__.items() if k != "steps"}, ensure_ascii=False) + "\n")
            (await http.post(f"/api/conversations/{cid}/end")).raise_for_status()
    progress.finish(sum(bool(t.problem) for t in results))
    return results


def report(results: list[Turn]) -> dict[str, float]:
    wrong = [t for t in results if t.problem]
    print(f"\n{len(results) - len(wrong)}/{len(results)} right")
    for kind in KINDS:
        if of_kind := [t for t in results if t.kind == kind]:
            print(f"   {kind:<13} {sum(not t.problem for t in of_kind)}/{len(of_kind)}")
    print("\nkinds of mistakes: " + (", ".join(
        f"{name} {n}x" for name, n in Counter(re.split(r" \[|, missing", t.problem)[0] for t in wrong).items()) or "none"))

    print("\nhow the answer was found      questions  right  median s  longest s  LLM calls  tokens")
    paths: dict[str, list[Turn]] = defaultdict(list)
    for t in results:
        paths[t.path].append(t)
    for path, turns in sorted(paths.items(), key=lambda x: -len(x[1])):
        print(f"   {path:<34}{len(turns):>3}  {sum(not t.problem for t in turns):>5}  "
              f"{statistics.median(t.seconds for t in turns):>8.1f}  {max(t.seconds for t in turns):>9.1f}  "
              f"{statistics.mean(t.llm_calls for t in turns):>9.1f}  {statistics.mean(t.tokens for t in turns):>6.0f}")

    steps: dict[str, list[int]] = defaultdict(list)
    for t in results:
        for name, ms in t.steps_ms.items():
            steps[name].append(ms)
    print("\ntime per step: " + ", ".join(
        f"{name} {statistics.median(ms) / 1000:.1f} s ({len(ms)}x)" for name, ms in steps.items()))

    print("\nbest score of the first search (the limit is "
          f"{chat_settings.PASSAGE_MIN_SCORE}; below it there is no source)")
    for name, kinds in (("answer is there", DOCUMENT_KINDS), ("answer isn't there", ("unanswerable", "trap", "hidden"))):
        scores = sorted(t.best_score for t in results if t.kind in kinds and t.best_score is not None)
        if scores:
            print(f"   {name:<19} {len(scores)} questions: lowest {scores[0]:.3f}, a quarter below "
                  f"{scores[len(scores) // 4]:.3f}, median {statistics.median(scores):.3f}, highest {scores[-1]:.3f}")

    if wrong:
        print("\nmistakes")
    for t in wrong:
        print(f"   [{t.kind}, {t.role}, {t.outcome}, {t.path}, {t.seconds:.0f} s] {t.question}\n"
              f"      {t.problem}\n      understood as {t.understood}\n      -> {t.reply[:350]!r}")

    seconds = [t.seconds for t in results]
    there = [t for t in results if t.kind in DOCUMENT_KINDS]
    scores = {
        "right": len(results) - len(wrong), "total": len(results), "score": 1 - len(wrong) / len(results),
        "made_up_or_leaked": sum(t.problem.startswith(("MADE", "LEAKED", "ANSWERED")) for t in results),
        "no_answer_although_there": sum(t.problem.startswith("NO ANSWER") for t in there),
        "reused": sum(t.path.startswith("earlier") for t in results) / len(results),
        "median_s": statistics.median(seconds), "average_s": statistics.mean(seconds), "longest_s": max(seconds),
        "llm_calls": statistics.mean(t.llm_calls for t in results),
        **hop_metrics([Measured(t.seconds, t.steps) for t in results])}
    print(f"\naverage {scores['average_s']:.1f} s, median {scores['median_s']:.1f} s, longest {scores['longest_s']:.1f} s, "
          f"{scores['llm_calls']:.1f} LLM calls per message, {scores['reused']:.0%} answered with an earlier question")
    return scores


async def clean_up(created: list[str]) -> None:
    async with httpx.AsyncClient(timeout=30) as http:
        for cid in created:
            (await http.delete(f"{CHAT_URL}/answered/{cid}")).raise_for_status()
    if created:  # the summaries the Chat Service saved for fetch_memories
        QdrantClient(url=chat_settings.QDRANT_URL).delete(
            chat_settings.SUMMARIES_COLLECTION, models.FilterSelector(filter=models.Filter(must=[
                models.FieldCondition(key="conversation_id", match=models.MatchAny(any=created))])))
    with superuser() as conn:
        conn.execute("DELETE FROM memory.conversations WHERE conversation_id = ANY(%s)", ([UUID(c) for c in created],))
        conn.execute("DELETE FROM memory.user_facts WHERE starts_with(username, %s)", (PREFIX,))
    print(f"deleted {len(created)} test conversations with their logs, summaries and saved questions")


async def main() -> bool:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--first", type=int, default=0, help="only the first N conversations")
    parser.add_argument("--match", default="", help="only conversations with this text in a message")
    parser.add_argument("--keep", action="store_true", help="don't delete what the test created")
    args = parser.parse_args()
    conversations = [c for c in DATA.rows if any(args.match.lower() in t["question"].lower() for t in c["turns"])]
    conversations = conversations[:args.first or None]
    created: list[str] = []
    DETAILS.write_text("", encoding="utf-8")
    try:
        results = await run(conversations, created)
    finally:
        if not args.keep:
            await clean_up(created)
    scores = report(results)
    short = len(conversations) < len(DATA.rows)
    save_test_run(suite_name("documents", short), "whole conversations", USED_PROMPTS, scores, {
        "PASSAGE_MIN_SCORE": chat_settings.PASSAGE_MIN_SCORE, "SIMILAR_MIN_SCORE": chat_settings.SIMILAR_MIN_SCORE},
        misses=[f"{t.question}: {t.problem}" for t in results if t.problem],
        questions=[DATA], depends_on=[DOCUMENTS])
    return not any(t.problem for t in results)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(0 if asyncio.run(main()) else 1)
