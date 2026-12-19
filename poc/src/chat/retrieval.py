"""Document retrieval: dense + BM25 in parallel -> RRF -> rerank -> pick the sources.

Dense search finds chunks by meaning; BM25 finds chunks, sections and document titles by
words. All levels compete in the reranker, and of a section and a chunk inside it, only the
higher-scoring one is used. A winning chunk also brings its neighbours.

What a user may read is decided here, by the audience filter on every request.
"""

import asyncio
from collections.abc import Awaitable
from dataclasses import dataclass
from itertools import zip_longest

from qdrant_client import AsyncQdrantClient, models

from ingestion.sparse import encode_query

from . import settings
from .clients import ServiceError, Services
from .nodes import Node, NodeStore

# Which documents each role may read: staff everything, customers only documents for everyone.
AUDIENCES = {"admin": ["staff", "all"], "employee": ["staff", "all"], "customer": ["all"]}
MAX_LISTED_DOCUMENTS = 100


def readable_by(role: str) -> models.FieldCondition:
    """The filter every request to the vector DB must have."""
    return models.FieldCondition(key="audience", match=models.MatchAny(any=AUDIENCES[role]))


@dataclass(frozen=True)
class Source:
    """One piece of context given to the LLM, citable by its number."""

    number: int
    node: Node
    text: str  # the node's text, with its neighbours for a chunk
    pages: tuple[int, ...]
    score: float


@dataclass(frozen=True)
class Candidates:
    """Node lists after each stage, best first (kept for tests and monitoring)."""

    dense: list[Node]
    bm25: list[Node]
    fused: list[Node]
    reranked: list[tuple[Node, float]]


def fuse(rankings: list[list[str]], k: int = settings.RRF_K) -> list[str]:
    """Reciprocal rank fusion: ids ordered by the sum of 1 / (k + rank) over the rankings."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, node_id in enumerate(ranking, start=1):
            scores[node_id] = scores.get(node_id, 0.0) + 1 / (k + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)


def interleave(rankings: list[list[tuple[Node, float]]]) -> list[tuple[Node, float]]:
    """The best of each ranking first, then the second of each, and so on."""
    return [item for rank in zip_longest(*rankings) for item in rank if item is not None]


def with_neighbours(node: Node, budget: int, used: list[Node]) -> list[Node]:
    """A chunk with the chunks next to it in its section, in reading order."""
    if node.type != "chunk":
        return [node]
    at = next(i for i, s in enumerate(node.siblings) if s.id == node.id)
    parts = {at: node}
    budget -= node.token_count
    for distance in range(1, settings.NEIGHBOURS + 1):
        for i in (at - distance, at + distance):
            if not 0 <= i < len(node.siblings):
                continue
            neighbour = node.siblings[i]
            if neighbour.token_count <= budget and not any(neighbour.related(u) for u in used):
                parts[i] = neighbour
                budget -= neighbour.token_count
    return [parts[i] for i in sorted(parts)]


def pick_sources(reranked: list[tuple[Node, float]]) -> list[Source]:
    """The best matches that fit the context, without overlapping text."""
    chosen: list[Source] = []
    used: list[Node] = []  # every node whose text is already in a source
    budget = settings.CONTEXT_MAX_TOKENS
    for node, score in reranked:
        if len(chosen) == settings.MAX_SOURCES:
            break
        if node.token_count > budget or any(node.related(u) for u in used):
            continue
        parts = with_neighbours(node, budget, used)
        budget -= sum(p.token_count for p in parts)
        used += parts
        chosen.append(
            Source(
                number=len(chosen) + 1,
                node=node,
                text="\n\n".join(p.text for p in parts),
                pages=tuple(sorted({page for p in parts for page in p.pages})),
                score=score,
            )
        )
    return chosen


class Retriever:
    def __init__(self, qdrant: AsyncQdrantClient, store: NodeStore, services: Services) -> None:
        self.qdrant = qdrant
        self.store = store
        self.services = services

    async def list_documents(self, role: str) -> list[list[Node]]:
        """Every document this role may read: its document node, then its sections in order."""
        points, _ = await self._call(self.qdrant.scroll(
            settings.NODES_COLLECTION, limit=MAX_LISTED_DOCUMENTS, with_payload=True,
            scroll_filter=models.Filter(must=[readable_by(role), models.FieldCondition(
                key="node_type", match=models.MatchValue(value="document"))]),
        ))
        documents = []
        for point in points:
            nodes = await self.store.load(point.payload["document_id"], point.payload["version"])
            documents.append([n for n in nodes.values() if n.type != "chunk"])
        return sorted(documents, key=lambda nodes: nodes[0].document_title)

    @staticmethod
    async def _call[T](request: Awaitable[T]) -> T:
        try:
            return await request
        except Exception as e:  # the client raises several unrelated exception types
            raise ServiceError("Vector DB", e) from e

    async def _search(self, query, using: str | None, role: str) -> list[Node]:
        found = await self._call(self.qdrant.query_points(
            settings.NODES_COLLECTION, query=query, using=using, limit=settings.SEARCH_LIMIT,
            query_filter=models.Filter(must=[readable_by(role)]), with_payload=True,
        ))
        nodes = []
        for point in found.points:
            version = await self.store.load(point.payload["document_id"], point.payload["version"])
            nodes.append(version[str(point.id)])
        return nodes

    async def _dense(self, question: str, role: str) -> list[Node]:
        return await self._search(await self.services.embed_query(question), None, role)

    async def _bm25(self, question: str, role: str) -> list[Node]:
        q = await asyncio.to_thread(encode_query, question)
        if not q.indices:  # nothing but stop words
            return []
        vector = models.SparseVector(indices=q.indices, values=q.values)
        return await self._search(vector, settings.BM25_VECTOR, role)

    async def search(self, question: str, role: str) -> Candidates:
        dense, bm25 = await asyncio.gather(self._dense(question, role), self._bm25(question, role))
        nodes = {n.id: n for n in (*dense, *bm25) if n.token_count <= settings.SECTION_MAX_TOKENS}
        order = fuse([[n.id for n in found if n.id in nodes] for found in (dense, bm25)])
        fused = [nodes[i] for i in order][: settings.RERANK_LIMIT]
        if not fused:
            return Candidates(dense, bm25, [], [])
        scores = await self.services.rerank(question, [n.rerank_text for n in fused])
        return Candidates(dense, bm25, fused, [(fused[i], score) for i, score in scores])
