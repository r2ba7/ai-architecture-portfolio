"""Retrieval test: how well the search finds the passage with the answer, without any LLM.

Each question of evals/questions/documents/retrieval.jsonl is searched as the Chat Service searches it (dense + BM25 ->
RRF -> cross-encoder -> the sources given to the writer) for the user's role. A chunk is right if
its text holds the question's answer passage. Questions with no passage (unanswerable, traps,
staff documents asked by a customer) only count for the last metric.

Metrics, all saved in MLflow with the versions of the questions, documents, models and settings:
    context_precision, context_recall   on the sources given to the writer, counted in chunks (a
                                        section counts as the chunks inside it, neighbours too).
                                        Defined as RAGAS's ID-based metrics: right chunks among the
                                        retrieved / all retrieved, and right chunks retrieved / all
                                        right chunks.
    recall_at_1/3/5/10, mrr_at_10       where the cross-encoder ranks the first right chunk
    roc_auc_chunks                      how well the cross-encoder's scores separate right chunks
                                        from wrong ones among the candidates
    roc_auc_questions                   how well the best score separates questions the documents
                                        answer from those they don't (for a threshold later)

The questions are those the input stage understood in a run of test_document_chats.py: follow-ups
are written out in full. About 2 minutes; needs the Embedding, Reranker and Vector DB services.

    uv run python evals/scripts/test_retrieval.py
"""

import asyncio
import os
import re
import statistics
import sys
from pathlib import Path

import httpx
import psycopg
from evalset import load
from progress import Progress
from qdrant_client import AsyncQdrantClient

from chat import settings as chat_settings
from chat.clients import Services
from chat.nodes import Node, NodeStore
from chat.retrieval import Retriever, Source, accepted, pick_sources
from ingestion.storage import LocalStorage
from ops_assistant.config import settings
from prompt_tracking.catalog import EMBEDDING_QUERY
from prompt_tracking.client import DOCUMENTS, save_test_run

DATA = load("retrieval")
REPORT = Path(__file__).resolve().parents[2] / "storage" / "logs" / "retrieval-test.txt"


def plain(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u2019", "'")).lower()


def live_versions() -> list[tuple[str, int]]:
    with psycopg.connect(host=settings.db_host, port=settings.db_port, dbname=settings.db_name,
                         user="postgres", password=os.environ["PG_SUPERUSER_PASSWORD"]) as conn:
        return conn.execute("SELECT document_id, current_version FROM documents "
                            "WHERE deleted_at IS NULL AND current_version IS NOT NULL").fetchall()


def auc(positives: list[float], negatives: list[float]) -> float:
    """Chance that a positive scores above a negative (ties count half)."""
    if not positives or not negatives:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


class Chunks:
    """Every live chunk, and the chunks inside each section."""

    def __init__(self, nodes: list[Node]) -> None:
        self.chunks = [n for n in nodes if n.type == "chunk"]
        self.inside: dict[str, list[str]] = {}
        for c in self.chunks:
            for section in c.ancestors:
                self.inside.setdefault(section, []).append(c.id)

    def of(self, node_ids: tuple[str, ...]) -> set[str]:
        return {c for i in node_ids for c in self.inside.get(i, [i])}

    def holding(self, passage: str) -> set[str]:
        return {c.id for c in self.chunks if plain(passage) in plain(c.text)}

    def is_right(self, node: Node, right: set[str]) -> bool:
        return bool(self.of((node.id,)) & right)


async def main() -> int:
    async with httpx.AsyncClient(timeout=120) as http:
        store = NodeStore(LocalStorage(chat_settings.STORAGE_DIR))
        nodes = [n for doc, v in live_versions() for n in (await store.load(doc, v)).values()]
        chunks = Chunks(nodes)
        retriever = Retriever(AsyncQdrantClient(url=chat_settings.QDRANT_URL), store, Services(http))
        scorer = retriever.neighbour_scores if chat_settings.NEIGHBOUR_SCORES else None

        precision, recall, ranks = [], [], []
        right_scores, wrong_scores, top_answerable, top_not_there = [], [], [], []
        no_reference, lines = [], []
        progress = Progress("Retrieval", len(DATA.rows))
        for row in DATA.rows:
            progress.step(row["question"], len(no_reference))
            found = await retriever.search(row["question"], row["role"], "retrieval_test")
            ranked = sorted(found.reranked, key=lambda x: x[1], reverse=True)
            top = ranked[0][1] if ranked else 0.0
            if not row["passage"]:
                top_not_there.append(top)
                lines.append(f"[{row['kind']:12}] top {top:.4f}  {row['question']}")
                continue
            right = chunks.holding(row["passage"])
            if not right:  # the passage is not in any live chunk: the test set is out of date
                no_reference.append(row["question"])
                continue
            top_answerable.append(top)
            sources: list[Source] = await pick_sources(accepted(found.reranked), scorer)
            retrieved = chunks.of(tuple(i for s in sources for i in s.node_ids))
            precision.append(len(retrieved & right) / len(retrieved) if retrieved else 0.0)
            recall.append(len(retrieved & right) / len(right))
            hits = [chunks.is_right(n, right) for n, _ in ranked]
            rank = next((i for i, h in enumerate(hits, 1) if h), None)
            ranks.append(rank)
            right_scores += [s for (_, s), h in zip(ranked, hits, strict=True) if h]
            wrong_scores += [s for (_, s), h in zip(ranked, hits, strict=True) if not h]
            lines.append(f"[{row['kind']:12}] rank {rank or '-':>2}  precision {precision[-1]:.2f}  "
                         f"recall {recall[-1]:.2f}  top {top:.4f}  {row['question']}")
        progress.finish(len(no_reference))

    n = len(ranks)
    if not n:
        print("no answerable question has its passage in the live documents")
        return 1

    def recall_at(k: int) -> float:
        return sum(1 for r in ranks if r and r <= k) / n

    metrics = {
        "context_precision": statistics.mean(precision), "context_recall": statistics.mean(recall),
        **{f"recall_at_{k}": recall_at(k) for k in (1, 3, 5, 10)},
        "mrr_at_10": sum(1 / r for r in ranks if r) / n,
        "roc_auc_chunks": auc(right_scores, wrong_scores),
        "roc_auc_questions": auc(top_answerable, top_not_there),
        "answerable": n, "not_answerable": len(top_not_there),
    }
    summary = [f"{n} answerable questions, {len(top_not_there)} without an answer in the documents",
               *(f"   {k:20} {v:.3f}" if isinstance(v, float) else f"   {k:20} {v}" for k, v in metrics.items())]
    if no_reference:
        summary.append(f"   {len(no_reference)} questions skipped: their passage is in no live chunk")
    REPORT.write_text("\n".join(summary + ["", "PER QUESTION", *lines]) + "\n", encoding="utf-8")
    print("\n".join(summary))
    print(f"   per question: {REPORT}")
    misses = [f"{row}: not in the top {chat_settings.MAX_SOURCES}" for row, r in zip(
        (r["question"] for r in DATA.rows if r["passage"] and r["question"] not in no_reference), ranks,
        strict=True) if not r or r > chat_settings.MAX_SOURCES]
    save_test_run("retrieval", "search only", [EMBEDDING_QUERY], metrics, {
        "SEARCH_LIMIT": chat_settings.SEARCH_LIMIT, "RERANK_LIMIT": chat_settings.RERANK_LIMIT,
        "MAX_SOURCES": chat_settings.MAX_SOURCES, "SCORE_THRESHOLD": chat_settings.SCORE_THRESHOLD,
        "PASSAGE_MIN_SCORE": chat_settings.PASSAGE_MIN_SCORE, "NEIGHBOURS": chat_settings.NEIGHBOURS,
        "NEIGHBOUR_SCORES": chat_settings.NEIGHBOUR_SCORES},
        misses=misses + [f"{q}: passage in no live chunk" for q in no_reference],
        questions=[DATA], depends_on=[DOCUMENTS])
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(asyncio.run(main()))
