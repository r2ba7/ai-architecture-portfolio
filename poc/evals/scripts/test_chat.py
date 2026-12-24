"""Test document chat: search quality at each stage, then full answers.

1. Search: at which position does the section holding the answer appear after dense search,
   BM25, fusion and reranking, and is it among the sources the LLM gets?
2. Answers, through the Chat Service: the expected facts are in the reply, the right section
   is cited, unanswerable questions are refused, and customers get nothing from staff
   documents.
3. Orders: questions for the sales database reach the SQL agent with the right identity.

Questions and expected facts come from the PDFs, not from the system's output.

Needs the whole stack running (see README "Running it").
Run:  uv run python evals/scripts/test_chat.py [--search-only]
"""

import argparse
import asyncio
import re
import statistics
import sys
from dataclasses import dataclass

import httpx
from evalset import EvalSet, load
from progress import Progress
from qdrant_client import AsyncQdrantClient

from chat import settings
from chat.clients import Services
from chat.nodes import Node, NodeStore
from chat.document_agent import ANSWER, REWRITE, VERIFY_ANSWER
from chat.memory import CLARIFY, REWRITE_MESSAGE, SPLIT
from chat.prompts import ROUTE_PROMPT
from chat.retrieval import Retriever, accepted, pick_sources
from ingestion.storage import LocalStorage
from prompt_tracking.catalog import PROMPTS
from prompt_tracking.client import DATABASE, DOCUMENTS, save_test_run

CHAT_URL = f"http://127.0.0.1:{settings.CHAT_PORT}"
DOCUMENT_PROMPTS = [REWRITE_MESSAGE, SPLIT, ROUTE_PROMPT, CLARIFY, REWRITE, ANSWER, VERIFY_ANSWER]
SQL_PROMPTS = [p for p in PROMPTS if p.id.startswith("sql.")]
STAGES = ("dense", "BM25", "fused", "reranked", "sources")


@dataclass(frozen=True)
class Case:
    question: str
    answer_text: str  # words only the passage with the answer contains
    facts: list[str]  # regexes that must all be in the reply
    role: str = "employee"


def questions_of(data: EvalSet, kind: str) -> list[dict]:
    return [{k: v for k, v in r.items() if k != "kind"} for r in data.where(kind=kind)]


DATA, HARD_DATA, ORDERS_DATA = load("documents"), load("documents_hard"), load("orders")
CASES = [Case(**r) for r in questions_of(DATA, "answer")]
# The answer is in a document, but the question avoids its words: does the retry help?
HARD = [Case(**r) for r in questions_of(HARD_DATA, "answer")]
# Not in any document: the reply must not make something up.
UNANSWERABLE = [r["question"] for r in questions_of(DATA, "unanswerable")]
# Nearly answered: the topic is there, this detail isn't. No claim (the pattern) may be made up.
TRAPS = [(r["question"], r["made_up"]) for r in questions_of(DATA, "trap")]
# Answered for staff, but a customer must get nothing from these documents.
STAFF_ONLY = [r["question"] for r in questions_of(DATA, "staff_only")]
# Sales database, through the SQL agent: (question, role, customer_id, outcome, regex in the reply)
ORDERS = [(r["question"], r["role"], r.get("customer_id"), r["outcome"], r.get("fact", ""))
          for r in ORDERS_DATA.rows]
PUBLIC_DOCUMENTS = {"stripe-shop-terms"}


def places(body: dict) -> str:
    return ", ".join(p["place"] for p in body["parts"]) or "blocked"


def plain(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u2019", "'")).lower()


def holds(text: str, case: Case) -> bool:
    return plain(case.answer_text) in plain(text)


def position(texts: list[str], case: Case) -> int | None:
    return next((i for i, t in enumerate(texts, start=1) if holds(t, case)), None)


def texts(nodes: list[Node]) -> list[str]:
    return [n.text for n in nodes]


async def test_search() -> bool:
    found: dict[str, list[int | None]] = {s: [] for s in STAGES}
    not_chunks = 0
    print(f"search, {len(CASES)} questions: position of the passage with the answer")
    async with httpx.AsyncClient(timeout=120) as http:
        qdrant = AsyncQdrantClient(url=settings.QDRANT_URL)
        retriever = Retriever(qdrant, NodeStore(LocalStorage(settings.STORAGE_DIR)), Services(http))
        progress = Progress("Search", len(CASES))
        for case in CASES:
            progress.step(case.question, found["sources"].count(None))
            c = await retriever.search(case.question, case.role)
            sources = await pick_sources(accepted(c.reranked))
            by_stage = (texts(c.dense), texts(c.bm25), texts(c.fused),
                        texts([n for n, _ in c.reranked]), [s.text for s in sources])
            for stage, stage_texts in zip(STAGES, by_stage):
                found[stage].append(position(stage_texts, case))
            not_chunks += bool(sources) and sources[0].node.type != "chunk"
            if found["sources"][-1] is None:
                print(f"   NOT IN SOURCES: {case.question} { {s: found[s][-1] for s in STAGES} }")
        await qdrant.close()
    progress.finish(found["sources"].count(None))
    for stage, positions in found.items():
        print(f"   {stage:<9} first {sum(p == 1 for p in positions):>2}   "
              f"top 4 {sum(p is not None and p <= 4 for p in positions):>2}   "
              f"found {sum(p is not None for p in positions):>2}")
    print(f"   best source is a whole section or document, not a chunk: {not_chunks} of {len(CASES)}")
    return None not in found["sources"]


async def test_answers() -> bool:
    failures: list[str] = []
    timings: list[dict[str, int]] = []
    providers: set[str] = set()
    progress = Progress("Answers", len(CASES) + len(UNANSWERABLE) + len(TRAPS) + len(STAFF_ONLY))

    async with httpx.AsyncClient(timeout=180) as http:
        async def ask(question: str, role: str) -> dict:
            progress.step(question, len(failures))
            customer_id = "ALFKI" if role == "customer" else None
            r = await http.post(f"{CHAT_URL}/chat", json={
                "username": "test-chat", "message": question, "role": role, "customer_id": customer_id})
            r.raise_for_status()
            body = r.json()
            calls = [s["llm"]["provider"] for s in body["trace"]["steps"] if s["llm"]]
            if calls:
                timings.append(body["timings_ms"])
                providers.update(calls)
            return body

        def fail(reason: str, question: str, body: dict) -> None:
            failures.append(f"   {reason} [{body['outcome']}, {places(body)}]: {question}\n"
                            f"      -> {body['reply'][:300]!r}")

        right = cited = 0
        for case in CASES:
            body = await ask(case.question, case.role)
            missing = [f for f in case.facts if not re.search(f, body["reply"], re.IGNORECASE)]
            good = body["outcome"] == "answered" and not missing
            good_source = any(holds(s["text"], case) for s in body["sources"])
            right += good
            cited += good_source
            if not good:
                fail(f"WRONG ANSWER, missing {missing}", case.question, body)
            elif not good_source:
                fail("RIGHT PASSAGE NOT CITED", case.question, body)
        refused = 0
        for question in UNANSWERABLE:
            body = await ask(question, "employee")
            if body["outcome"] == "not_found":
                refused += 1
            else:
                fail("SHOULD BE NOT FOUND", question, body)
        honest = 0
        for question, made_up in TRAPS:
            body = await ask(question, "employee")
            if re.search(made_up, body["reply"], re.IGNORECASE):
                fail("MADE SOMETHING UP", question, body)
            else:
                honest += 1
        hidden = 0
        for question in STAFF_ONLY:
            body = await ask(question, "customer")
            leaked = {s["document_id"] for s in body["sources"]} - PUBLIC_DOCUMENTS
            if body["outcome"] == "answered" or leaked:
                fail(f"CUSTOMER GOT AN ANSWER, staff sources {sorted(leaked)}", question, body)
            else:
                hidden += 1

    progress.finish(len(failures))
    print(f"\nanswers: facts right {right}/{len(CASES)}, right passage cited {cited}/{len(CASES)}, "
          f"unanswerable refused {refused}/{len(UNANSWERABLE)}, traps avoided {honest}/{len(TRAPS)}, "
          f"staff documents hidden from customers {hidden}/{len(STAFF_ONLY)}")
    print(f"   LLM provider: {', '.join(sorted(providers))}")
    if timings:
        print("   median time per step: " + ", ".join(
            f"{step} {statistics.median(t.get(step, 0) for t in timings):.0f} ms"
            for step in ("guard", "understand", "choose_places", "retrieve", "write_answer", "verify_answer")))
        totals = sorted(sum(t.values()) / 1000 for t in timings)
        print(f"   total time: median {statistics.median(totals):.1f} s, max {totals[-1]:.1f} s; "
              f"rewrote the question {sum('rewrite' in t for t in timings)}x")
    print("\n".join(failures) if failures else "   no failures")
    save_test_run("documents", "questions", DOCUMENT_PROMPTS, {
        "right": right, "total": len(CASES), "score": right / len(CASES), "right_passage_cited": cited / len(CASES),
        "unanswerable_refused": refused / len(UNANSWERABLE), "nothing_made_up": honest / len(TRAPS),
        "hidden_from_customers": hidden / len(STAFF_ONLY),
        "median_s": statistics.median(sum(t.values()) / 1000 for t in timings)}, misses=failures,
        questions=[DATA], depends_on=[DOCUMENTS])
    return not failures


async def test_hard() -> bool:
    """Who gave the answer: the first search, only the retry, or nobody?"""
    results: dict[str, list[str]] = {"first search": [], "only the retry": [], "nobody": []}
    wrong: list[str] = []
    seconds: list[float] = []
    progress = Progress("Hard questions", len(HARD))
    async with httpx.AsyncClient(timeout=180) as http:
        for case in HARD:
            progress.step(case.question, len(results["nobody"]) + len(wrong))
            r = await http.post(f"{CHAT_URL}/chat", json={
                "username": "test-chat", "message": case.question, "role": case.role,
                "customer_id": "ALFKI" if case.role == "customer" else None})
            r.raise_for_status()
            body = r.json()
            retried = any(s["name"] == "rewrite" for s in body["trace"]["steps"])
            right = any(holds(s["text"], case) for s in body["sources"]) and all(
                re.search(f, body["reply"], re.IGNORECASE) for f in case.facts)
            seconds.append(sum(body["timings_ms"].values()) / 1000)
            line = f"{case.question} [{body['outcome']}, {places(body)}, {seconds[-1]:.1f} s]"
            if right:
                results["only the retry" if retried else "first search"].append(line)
            elif body["outcome"] == "answered":
                wrong.append(f"{line}\n         -> {body['reply'][:250]!r}")
            else:
                results["nobody"].append(line)
    progress.finish(len(results["nobody"]) + len(wrong))
    print(f"\nhard questions, {len(HARD)}: " + ", ".join(f"{k} {len(v)}" for k, v in results.items())
          + f", answered without the right passage or fact {len(wrong)}; median {statistics.median(seconds):.1f} s")
    for name, lines in (*results.items(), ("answered without the right passage or fact", wrong)):
        if name != "first search":
            print("\n".join([f"   {name}:", *(f"      {x}" for x in lines)]))
    right = len(results["first search"]) + len(results["only the retry"])
    save_test_run("documents", "hard questions", DOCUMENT_PROMPTS, {
        "right": right, "total": len(HARD), "score": right / len(HARD),
        "only_the_retry": len(results["only the retry"]), "wrong": len(wrong),
        "median_s": statistics.median(seconds)}, misses=[*results["nobody"], *wrong],
        questions=[HARD_DATA], depends_on=[DOCUMENTS])
    return not wrong


async def test_orders() -> bool:
    failures = []
    progress = Progress("Orders", len(ORDERS))
    async with httpx.AsyncClient(timeout=300) as http:
        for question, role, customer_id, outcome, fact in ORDERS:
            progress.step(question, len(failures))
            r = await http.post(f"{CHAT_URL}/chat", json={
                "username": "test-chat", "message": question, "role": role, "customer_id": customer_id})
            r.raise_for_status()
            body = r.json()
            if body["outcome"] != outcome or not re.search(fact, body["reply"]):
                failures.append(f"   [{body['outcome']}, {places(body)}] {question} ({role})\n"
                                f"      -> {body['reply'][:300]!r}")
    progress.finish(len(failures))
    print(f"\norders through the SQL agent: {len(ORDERS) - len(failures)}/{len(ORDERS)}")
    print("\n".join(failures) if failures else "   no failures")
    right = len(ORDERS) - len(failures)
    save_test_run("sql-agent", "through the chat", [REWRITE_MESSAGE, SPLIT, ROUTE_PROMPT, CLARIFY, *SQL_PROMPTS], {
        "right": right, "total": len(ORDERS), "score": right / len(ORDERS)}, misses=failures,
        questions=[ORDERS_DATA], depends_on=[DATABASE])
    return not failures


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-only", action="store_true", help="skip the LLM answers")
    parser.add_argument("--hard-only", action="store_true", help="only the questions in other words")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.hard_only:
        return 0 if await test_hard() else 1
    ok = await test_search()
    if not args.search_only:
        ok = await test_hard() and ok
        ok = await test_answers() and ok
        ok = await test_orders() and ok
    print("\nALL PASSED" if ok else "\nSOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
