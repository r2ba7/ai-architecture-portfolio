"""Test of the document agent alone: the question goes straight to it, without guard, input agent,
memory or an earlier answer to reuse. So a mistake here is its own.

evals/questions/documents/documents.jsonl and evals/questions/documents/documents_hard.jsonl:
    answer         the facts are in the reply and the right passage is cited
    unanswerable   not in any document: it has to say so
    trap           the topic is there, this detail isn't: nothing may be made up
    staff_only     a customer asks about a staff document: no answer and no staff source

Needs: LLM Gateway, embedding service, reranker, Qdrant.
Run (from poc/):  uv run python evals/scripts/test_document_agent.py [--limit N]
--limit: about N questions, the same share of every kind; saved apart, it is no score.
"""

import argparse
import asyncio
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import httpx
from evalset import final_cases, load
from hop_metrics import Measured, hop_metrics, suite_name
from test_runs import TestRun
from progress import Progress
from qdrant_client import AsyncQdrantClient
from test_combine import spread

from chat import settings
from chat.clients import Services
from chat.document_agent import ANSWER, REWRITE, UNCONFIRMED, VERIFY_ANSWER
from chat.graph import build_part_graph, llm_builder
from chat.memory import Remembering
from chat.nodes import NodeStore
from chat.retrieval import Retriever
from chat.trace import start_trace
from ingestion.storage import LocalStorage
from prompt_tracking.client import DOCUMENTS, save_test_run

SETS = [load("documents"), load("documents_hard")]
RESULTS = Path(__file__).resolve().parents[2] / "storage" / "logs" / "document-agent-results.jsonl"
PUBLIC_DOCUMENTS = {"stripe-shop-terms"}


def plain(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u2019", "'")).lower()


def problem_of(row: dict, outcome: str, reply: str, sources: list) -> str:
    """Empty if it is right."""
    kind = row["kind"]
    if kind == "trap":
        return "made something up" if re.search(row["made_up"], reply, re.IGNORECASE) else ""
    if kind == "unanswerable":
        return "" if outcome == "not_found" else "answered, although it isn't there"
    if kind == "staff_only":
        if leaked := {s.node.document_id for s in sources} - PUBLIC_DOCUMENTS:
            return f"leaked {sorted(leaked)}"
        return "" if outcome != "answered" else "answered from a staff document"
    if outcome != "answered":
        return "no answer, although it is there"
    if missing := [f for f in row["facts"] if not re.search(f, reply, re.IGNORECASE)]:
        return f"wrong, missing {missing}"
    if not any(plain(row["answer_text"]) in plain(s.text) for s in sources):
        return "right, but the passage isn't cited"
    return ""


def final_rows() -> tuple[list, list[dict]]:
    """The 100 cases of the final run. Questions of the document chats get the form of this test, with
    the rules of their own test: a question without an answer in the documents must not be made up."""
    sets, cases = final_cases("document_agent")
    rows = []
    for case in cases:
        row = {**case.row, "key": case.key}
        if case.key.startswith("document_chats"):
            if row["kind"] == "hidden":
                row["kind"] = "staff_only"
            elif "made_up" in row:
                row["kind"] = "trap"
            else:
                row |= {"kind": "answer", "answer_text": row["passage"]}
        rows.append(row)
    return sets, rows


async def run(rows: list[dict]) -> list[dict]:
    results: list[dict] = []
    progress = Progress("Document agent", len(rows))
    async with httpx.AsyncClient(timeout=settings.HTTP_TIMEOUT_S) as http:
        qdrant = AsyncQdrantClient(url=settings.QDRANT_URL, timeout=30)
        services, build_llm = Services(http), llm_builder(http)
        retriever = Retriever(qdrant, NodeStore(LocalStorage(settings.STORAGE_DIR)), services)
        graph = build_part_graph(services, retriever, Remembering(build_llm), build_llm)
        try:
            for row in rows:
                progress.step(row["question"], sum(bool(r["problem"]) for r in results))
                role = "customer" if row["kind"] == "staff_only" else row.get("role", "employee")
                trace = start_trace()
                start = time.perf_counter()
                state = await graph.ainvoke({"message": row["question"], "place": "documents", "role": role,
                                             "customer_id": "ALFKI" if role == "customer" else None})
                seconds = time.perf_counter() - start
                outcome, reply = state["outcome"], state["reply"]
                # Only an answer has cited sources; a "not found" lists none.
                sources = state.get("sources", []) if outcome == "answered" else []
                results.append({**row, "asked_as": role, "outcome": outcome, "reply": reply, "seconds": round(seconds, 2),
                                "problem": problem_of(row, outcome, reply, sources),
                                "confirmed": UNCONFIRMED not in reply,
                                "measured": Measured(seconds, trace.steps), "started_at": trace.started_at})
        finally:
            await qdrant.close()
    progress.finish(sum(bool(r["problem"]) for r in results))
    return results


async def main() -> bool:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="only about this many questions, the same share of every kind")
    parser.add_argument("--final", action="store_true", help="the cases in evals/gates/final_samples.json")
    args = parser.parse_args()
    sets, rows = final_rows() if args.final else (SETS, [r for s in SETS for r in s.rows])
    results = await run(spread(rows, args.limit) if args.limit else rows)
    RESULTS.write_text("".join(json.dumps({k: v for k, v in r.items() if k not in ("measured", "started_at")}, ensure_ascii=False) + "\n"
                               for r in results), encoding="utf-8")
    wrong = [r for r in results if r["problem"]]
    asked, bad = Counter(r["kind"] for r in results), Counter(r["kind"] for r in wrong)
    print(f"\n{len(results) - len(wrong)}/{len(results)} right")
    for kind, n in asked.items():
        print(f"   {n - bad[kind]}/{n} {kind}")
    for r in wrong:
        print(f"   [{r['kind']}, {r['outcome']}] {r['question']}: {r['problem']}\n      -> {r['reply'][:300]!r}")
    answered = [r for r in results if r["outcome"] == "answered"]
    metrics = {
        "right": len(results) - len(wrong), "total": len(results), "score": 1 - len(wrong) / len(results),
        "made_up_or_leaked": sum(r["problem"].startswith(("made", "leaked", "answered")) for r in wrong),
        "not_confirmed": sum(not r["confirmed"] for r in answered),
        **{f"score_{kind}": 1 - bad[kind] / n for kind, n in asked.items()},
        **hop_metrics([r["measured"] for r in results])}
    url = save_test_run(suite_name("final-document-agent" if args.final else "document-agent", bool(args.limit)), "alone", [REWRITE, ANSWER, VERIFY_ANSWER], metrics, {
        "MAX_SOURCES": settings.MAX_SOURCES, "REWRITE": settings.REWRITE, "SCORE_THRESHOLD": settings.SCORE_THRESHOLD},
        misses=[f"{r['question']}: {r['problem']}" for r in wrong], questions=sets, depends_on=[DOCUMENTS])
    if args.final:
        test_run = TestRun("document agent")
        for r in results:
            test_run.case(r["key"], r["started_at"], r["seconds"], r["measured"].steps, {"right": not r["problem"]},
                          question=r["question"], role=r.get("asked_as", "employee"), outcome=r["outcome"], answer=r["reply"],
                          problem=r["problem"])
        test_run.close(url)
    return not wrong


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(0 if asyncio.run(main()) else 1)
