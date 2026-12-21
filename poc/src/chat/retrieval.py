"""Document retrieval: dense + BM25 in parallel -> RRF -> rerank -> the best by rank -> pick the sources.

Dense search finds chunks by meaning; BM25 finds chunks, sections and document titles by
words. All levels compete in the reranker, and of a section and a chunk inside it, only the
higher-scoring one is used.

A winning chunk also brings its neighbours. With NEIGHBOUR_SCORES on, only those the cross-encoder
scores against the winning chunk at PASSAGE_MIN_SCORE or more, the same bar a passage needs against
the question: one rerank call for each chunk that is picked.

The best MAX_SOURCES by rank are taken, without a minimum score (SCORE_THRESHOLD off): the reranker
orders well, but its scores are too small to cut at. With it on, a passage needs PASSAGE_MIN_SCORE.
If the question is searched in several versions (only when the first search found nothing), what
they found is put in one order by reciprocal rank fusion over the versions, and the best
REWRITE_SOURCES are taken.

What a user may read is decided here, by the audience filter on every request.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from qdrant_client import AsyncQdrantClient, models

from ingestion.sparse import encode_query

from . import settings
from .clients import ServiceError, Services
from .nodes import Node, NodeStore
from .trace import PassageLog, trace

# Which documents each role may read: staff everything, customers only documents for everyone.
AUDIENCES = {"admin": ["staff", "all"], "employee": ["staff", "all"], "customer": ["all"]}


def readable_by(role: str) -> models.FieldCondition:
    """The filter every request to the vector DB must have."""
    return models.FieldCondition(key="audience", match=models.MatchAny(any=AUDIENCES[role]))


@dataclass(frozen=True)
class Source:
    """One piece of context given to the LLM, citable by its number."""

    number: int
    node: Node
    text: str  # the node's text, with its neighbours for a chunk
    node_ids: tuple[str, ...]  # whose texts these are, in reading order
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


def accepted(found: list[tuple[Node, float]]) -> list[tuple[Node, float]]:
    """The passages that score high enough; with SCORE_THRESHOLD off, all of them, best first (the
    best MAX_SOURCES are taken by rank)."""
    if not settings.SCORE_THRESHOLD:
        return list(found)
    return [(node, score) for node, score in found if score >= settings.PASSAGE_MIN_SCORE]


def fused_versions(versions: list[list[tuple[Node, float]]]) -> list[tuple[Node, float]]:
    """The passages that passed in several versions of one question, in the order of reciprocal rank
    fusion over the versions, each with its best score."""
    nodes: dict[str, Node] = {}
    best: dict[str, float] = {}
    for passed in versions:
        for node, score in passed:
            nodes[node.id] = node
            best[node.id] = max(score, best.get(node.id, 0.0))
    order = fuse([[node.id for node, _ in passed] for passed in versions])
    return [(nodes[i], best[i]) for i in order]


def neighbours_of(node: Node) -> list[Node]:
    """The chunks next to a chunk in its section, up to NEIGHBOURS on each side."""
    if node.type != "chunk":
        return []
    at = next(i for i, s in enumerate(node.siblings) if s.id == node.id)
    return [node.siblings[i] for d in range(1, settings.NEIGHBOURS + 1) for i in (at - d, at + d)
            if 0 <= i < len(node.siblings)]


def with_neighbours(node: Node, budget: int, used: list[Node],
                    keep: Callable[[Node], bool] = lambda _: True) -> list[Node]:
    """A chunk with the chunks next to it in its section that keep() accepts, in reading order."""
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
            if (neighbour.token_count <= budget and not any(neighbour.related(u) for u in used)
                    and keep(neighbour)):
                parts[i] = neighbour
                budget -= neighbour.token_count
    return [parts[i] for i in sorted(parts)]


async def pick_sources(reranked: list[tuple[Node, float]],
                       score_neighbours: Callable[[Node, list[Node]], Awaitable[dict[str, float]]] | None = None,
                       most: int = settings.MAX_SOURCES) -> list[Source]:
    """The best matches that fit the context, without overlapping text. With score_neighbours (the
    cross-encoder's scores of a chunk's neighbours against the chunk, by node id), a neighbour comes
    only with PASSAGE_MIN_SCORE or more; without it, every neighbour comes."""
    chosen: list[Source] = []
    used: list[Node] = []  # every node whose text is already in a source
    budget = settings.CONTEXT_MAX_TOKENS
    for node, score in reranked:
        if len(chosen) == most:
            break
        if node.token_count > budget or any(node.related(u) for u in used):
            continue
        neighbours = neighbours_of(node)
        if score_neighbours is None or not neighbours:
            parts = with_neighbours(node, budget, used)
        else:
            scores = await score_neighbours(node, neighbours)
            parts = with_neighbours(
                node, budget, used, lambda n, s=scores: s.get(n.id, 0.0) >= settings.PASSAGE_MIN_SCORE)
        budget -= sum(p.token_count for p in parts)
        used += parts
        chosen.append(
            Source(
                number=len(chosen) + 1,
                node=node,
                text="\n\n".join(p.full_text for p in parts),
                node_ids=tuple(p.id for p in parts),
                pages=tuple(sorted({page for p in parts for page in p.pages})),
                score=score,
            )
        )
    return chosen


def cited_source(number: int, node: Node) -> Source:
    """A source of an answer given before, under the number it has in that answer."""
    parts = with_neighbours(node, settings.CONTEXT_MAX_TOKENS, [])
    return Source(
        number=number, node=node, text="\n\n".join(p.full_text for p in parts),
        node_ids=tuple(p.id for p in parts), pages=tuple(sorted({page for p in parts for page in p.pages})),
        score=1.0)


def passages_of(found: Candidates) -> list[PassageLog]:
    """Everything dense or BM25 found, with its rank at each stage."""

    def ranks(nodes: list[Node]) -> dict[str, int]:
        return {n.id: rank for rank, n in enumerate(nodes, start=1)}

    dense, bm25, fused = ranks(found.dense), ranks(found.bm25), ranks(found.fused)
    scores = {n.id: score for n, score in found.reranked}
    nodes = {n.id: n for n in (*found.fused, *found.dense, *found.bm25)}
    return [
        PassageLog(node_id=i, document_id=n.document_id, version=n.version, dense_rank=dense.get(i),
                   bm25_rank=bm25.get(i), fused_rank=fused.get(i), rerank_score=scores.get(i))
        for i, n in nodes.items()
    ]


class Retriever:
    def __init__(self, qdrant: AsyncQdrantClient, store: NodeStore, services: Services) -> None:
        self.qdrant = qdrant
        self.store = store
        self.services = services

    async def read(self, node_ids: list[str], role: str) -> list[Node]:
        """These nodes, in this order. Without those this role may not read, and without those of
        a replaced version, because only the live one is in the vector DB."""
        points, _ = await self._call(self.qdrant.scroll(
            settings.NODES_COLLECTION, limit=len(node_ids), with_payload=True,
            scroll_filter=models.Filter(must=[
                readable_by(role), models.HasIdCondition(has_id=node_ids)])))
        nodes = {}
        for point in points:
            version = await self.store.load(point.payload["document_id"], point.payload["version"])
            nodes[str(point.id)] = version[str(point.id)]
        return [nodes[i] for i in node_ids if i in nodes]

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

    async def neighbour_scores(self, chunk: Node, neighbours: list[Node]) -> dict[str, float]:
        """The cross-encoder's scores of a chunk's neighbours against the chunk itself, by node id."""
        scores = await self.services.rerank(chunk.rerank_text, [n.rerank_text for n in neighbours])
        return {neighbours[i].id: score for i, score in scores}

    async def search(self, question: str, role: str, name: str = "question") -> Candidates:
        """Every passage found is logged under this name, with its rank at each stage."""
        with trace().step("search", name, query=question) as step:
            found = await self._candidates(question, role)
            step.passages = passages_of(found)
            return found

    async def _candidates(self, question: str, role: str) -> Candidates:
        dense, bm25 = await asyncio.gather(self._dense(question, role), self._bm25(question, role))
        nodes = {n.id: n for n in (*dense, *bm25) if n.token_count <= settings.SECTION_MAX_TOKENS}
        order = fuse([[n.id for n in found if n.id in nodes] for found in (dense, bm25)])
        fused = [nodes[i] for i in order][: settings.RERANK_LIMIT]
        if not fused:
            return Candidates(dense, bm25, [], [])
        scores = await self.services.rerank(question, [n.rerank_text for n in fused])
        return Candidates(dense, bm25, fused, [(fused[i], score) for i, score in scores])
