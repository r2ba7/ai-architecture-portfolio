"""Questions answered before, from every user, to answer a similar one with less work.

What is reused is the way to the answer, never the answer itself: the queries for the SQL agent to
adjust, or the document sections that held the answer. So "top 100 orders" can use "top 5 orders",
and the result is always fresh and checked again.

find():  embeddings pick the closest questions, the cross-encoder confirms the best one.
Stored:  only checked answers (for a whole analysis, see _learn_queries), and without names, codes
         and numbers (names.py), so nobody sees who or what another user asked about. A new question
         is compared the same way, which also finds more. A thumbs down takes a turn out again.

Who can be helped by a question:
    level "all"    asked by a customer: everyone
    level "staff"  asked by an employee or admin: employees and admins
Rows and documents are still decided by the rights of the user who asks now.
"""

import asyncio
import logging
import uuid
from typing import TYPE_CHECKING, Literal
from uuid import UUID

import sqlglot
from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient, models
from sqlglot import exp

from monitoring.track import stage
from sql_agent import settings as sql_agent_settings
from sql_agent.schemas import Example, ExampleQuery, PartReport

from . import settings
from .clients import ServiceError, Services
from .names import NameList, Names
from .trace import trace

if TYPE_CHECKING:
    from .state import Part, PartState

log = logging.getLogger("chat")

INDEXES = {
    "level": models.PayloadSchemaType.KEYWORD, "usable": models.PayloadSchemaType.BOOL,
    "conversation_id": models.PayloadSchemaType.KEYWORD, "turn": models.PayloadSchemaType.INTEGER,
}
MAX_QUERIES_PER_PART = 3  # the last ones; earlier ones were often tries
MAX_QUERIES = 8  # of a whole analysis


class SectionRef(BaseModel):
    document_id: str
    version: int
    node_id: str


class Answered(BaseModel):
    """A question with the way to its answer."""

    question: str  # complete, after the rewrite
    place: Literal["orders", "documents"]
    tables: list[str] = []
    queries: list[ExampleQuery] = []
    sections: list[SectionRef] = []


class Match(BaseModel):
    place: Literal["orders", "documents"]
    score: float  # of the cross-encoder
    example: Example | None = None  # orders
    sections: list[SectionRef] = []  # documents


def learn(parts: "list[Part]", answers: "list[PartState]") -> list[Answered]:
    """What can be reused from a finished message: only parts with a checked answer."""
    learned: list[Answered] = []
    for part, answer in zip(parts, answers):
        if part.place == "documents" and answer["outcome"] == "answered":
            learned.append(Answered(
                question=part.question, place="documents",
                sections=[SectionRef(document_id=s.node.document_id, version=s.node.version,
                                     node_id=s.node.id) for s in answer["sources"]]))
        elif part.place == "orders":
            learned += _learn_queries(part, answer.get("database", []))
    return learned


def _learn_queries(part: "Part", reports: list[PartReport]) -> list[Answered]:
    answered = [(r, _queries(r)) for r in reports if r.status == "answered"]
    answered = [(r, queries) for r, queries in answered if queries]
    # The parts the SQL agent planned are questions of their own.
    learned = [Answered(question=part.question if len(reports) == 1 else r.question, place="orders",
                        tables=_tables(queries), queries=queries)
               for r, queries in answered if r.verdict == "approved"]
    if len(reports) > 1 and part.topics == 1 and len(answered) == len(reports):
        # One question that needed several, like a full analysis: remember it as a whole too. Here a
        # part without a verdict is enough (a rejected one is never "answered"): one missing check
        # would lose them all, and the new answer is checked again.
        queries = [q for _, part_queries in answered for q in part_queries]
        tables = _tables(queries)
        if len(queries) <= MAX_QUERIES and len(tables) <= sql_agent_settings.MAX_TABLES:
            learned.append(Answered(
                question=part.question, place="orders", tables=tables, queries=queries))
    return learned


def _queries(report: PartReport) -> list[ExampleQuery]:
    worked = [q for q in report.queries if q.written]
    worked = [q for q in worked if q.row_count] or worked  # an empty result was often a wrong try
    return [ExampleQuery(purpose=q.purpose, sql=q.written) for q in worked[-MAX_QUERIES_PER_PART:]]


def _tables(queries: list[ExampleQuery]) -> list[str]:
    """The tables the queries use; the agent may have been given more than it needed."""
    trees = [sqlglot.parse_one(q.sql, read="postgres") for q in queries]
    own = {c.alias_or_name for tree in trees for c in tree.find_all(exp.CTE)}
    names = [t.name.lower() for tree in trees for t in tree.find_all(exp.Table)]
    return [n for n in dict.fromkeys(names) if n not in own]


class SimilarQuestions:
    def __init__(
        self, qdrant: AsyncQdrantClient, services: Services,
        collection: str = settings.QUESTIONS_COLLECTION,
    ) -> None:
        self.qdrant, self.services, self.collection = qdrant, services, collection
        self.names = NameList(services)

    async def open(self) -> None:
        if not await self.qdrant.collection_exists(self.collection):
            await self.qdrant.create_collection(self.collection, vectors_config=models.VectorParams(
                size=settings.EMBEDDING_DIM, distance=models.Distance.COSINE))
        info = await self.qdrant.get_collection(self.collection)
        for field, schema in INDEXES.items():
            if field not in info.payload_schema:
                await self.qdrant.create_payload_index(self.collection, field, field_schema=schema)

    # --- find ---

    async def find(self, question: str, role: str) -> Match | None:
        """The most similar question this user can be helped by. Never raises: it only saves work."""
        with (stage("similar question") as line,
              trace().step("search", "similar_question", question=question) as step):
            try:
                match = await self._find(question, role)
            except Exception as e:
                log.warning("Similar questions could not be searched: %r", e)
                step.error = type(e).__name__
                line.set("ERROR", f"could not be searched: {step.error}")
                return None
            step.output = {"matched": match is not None}
            if match:
                step.output |= {"place": match.place, "similarity": match.score}
            line.set("INFO", f"found one, {match.score:.0%} alike" if match else "none found")
            return match

    async def _find(self, question: str, role: str) -> Match | None:
        wanted = (await self.names.get()).hide(question)
        allowed = [models.FieldCondition(key="usable", match=models.MatchValue(value=True))]
        if role == "customer":
            allowed.append(models.FieldCondition(key="level", match=models.MatchValue(value="all")))
        points = (await self.qdrant.query_points(
            self.collection, query=await self.services.embed_query(wanted),
            query_filter=models.Filter(must=allowed), limit=settings.SIMILAR_CANDIDATES,
            score_threshold=settings.SIMILAR_MIN_COSINE, with_payload=True)).points
        if not points:
            return None
        ranked = await self.services.rerank(wanted, [p.payload["question"] for p in points])
        best, score = ranked[0]
        return _match(points[best].payload, score) if score >= settings.SIMILAR_MIN_SCORE else None

    # --- remember ---

    async def remember(
        self, conversation_id: UUID, turn: int, role: str, answered: list[Answered]
    ) -> None:
        names = await self.names.get()  # without the names nothing is stored
        answered = [clean for a in answered if (clean := without_names(a, names))]
        vectors = await asyncio.gather(*(self.services.embed_query(a.question) for a in answered))
        points = [
            models.PointStruct(
                # Sending a turn again replaces its points instead of adding them twice.
                id=str(uuid.uuid5(conversation_id, f"{turn}:{i}")), vector=vector,
                payload={
                    "conversation_id": str(conversation_id), "turn": turn, "usable": True,
                    "level": "all" if role == "customer" else "staff",
                    "by_customer": role == "customer", **a.model_dump(mode="json")})
            for i, (a, vector) in enumerate(zip(answered, vectors))
        ]
        if points:
            await self._write(self.qdrant.upsert(self.collection, points, wait=True))

    async def set_usable(self, conversation_id: UUID, turn: int, usable: bool) -> None:
        """After a thumbs up or down."""
        await self._write(self.qdrant.set_payload(
            self.collection, {"usable": usable}, points=_points_of(conversation_id, turn), wait=True))

    async def forget(self, conversation_id: UUID) -> None:
        await self._write(self.qdrant.delete(
            self.collection, points_selector=models.FilterSelector(
                filter=_points_of(conversation_id)), wait=True))

    @staticmethod
    async def _write(request) -> None:
        try:
            await request
        except Exception as e:  # the client raises several unrelated exception types
            raise ServiceError("Vector DB", e) from e


def _points_of(conversation_id: UUID, turn: int | None = None) -> models.Filter:
    must = [models.FieldCondition(
        key="conversation_id", match=models.MatchValue(value=str(conversation_id)))]
    if turn is not None:
        must.append(models.FieldCondition(key="turn", match=models.MatchValue(value=turn)))
    return models.Filter(must=must)


def without_names(answered: Answered, names: Names) -> Answered | None:
    """As it may be stored. None if a query can't be cleaned."""
    queries, words = [], set()
    for query in answered.queries:
        hidden = names.hide_in_query(query.sql)
        if hidden is None:
            return None
        words |= hidden[1]
        queries.append((query.purpose, hidden[0]))

    def clean(text: str) -> str:
        return names.hide_words(names.hide(text), words)

    return answered.model_copy(update={
        "question": clean(answered.question),
        "queries": [ExampleQuery(purpose=clean(purpose), sql=sql) for purpose, sql in queries]})


def _match(payload: dict, score: float) -> Match:
    found = Answered.model_validate(payload)
    if found.place == "documents":
        return Match(place="documents", score=score, sections=found.sections)
    return Match(place="orders", score=score, example=Example(
        question=found.question, by_customer=payload["by_customer"], tables=found.tables,
        queries=found.queries))
