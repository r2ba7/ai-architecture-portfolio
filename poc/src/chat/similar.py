"""Questions answered before, from every user, to answer a similar one with less work.

find():  embeddings pick the closest questions, the cross-encoder the best one. The agent that gets it
         then decides how alike the two are (sql_agent/reuse.py):

             database    the queries are reused, never the result. Same: code puts in the new names,
                         numbers and years. Close: the LLM edits them.
             documents   same: the saved answer is given again, if this user may read every document
                         it cites and none of them changed. Close: a new answer from the same sections.

Stored:  only checked answers (for a whole analysis, see _learn_queries), and without names, codes
         and numbers (names.py), so nobody sees who or what another user asked about. A new question
         is compared the same way, which also finds more. A thumbs down takes a turn out again.
         Qdrant gets the vector, IDs and flags; the texts are in PostgreSQL (memory.answered_questions).

Who can be helped by a question:
    level "all"    asked by a customer: everyone
                   asked by an employee or admin, about the database: everyone too, if its queries
                   only use tables that customers may read (sql_agent/tables.py)
    level "staff"  everything else asked by an employee or admin: employees and admins
Rows and documents are still decided by the rights of the user who asks now.
"""

import asyncio
import logging
import re
import uuid
from typing import TYPE_CHECKING, Literal
from uuid import UUID

import sqlglot
from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient, models
from sqlglot import exp

from monitoring.track import stage
from sql_agent.fill import fixed_words
from sql_agent.schemas import Example, ExampleQuery, PartReport
from sql_agent.tables import CUSTOMER_TABLES

from . import settings
from .clients import ServiceError, Services
from .names import NameList, Names, fold, years_and_numbers
from .trace import trace

if TYPE_CHECKING:
    from .state import Part, PartState

log = logging.getLogger("chat")

INDEXES = {
    "level": models.PayloadSchemaType.KEYWORD, "usable": models.PayloadSchemaType.BOOL,
    "conversation_id": models.PayloadSchemaType.KEYWORD, "turn": models.PayloadSchemaType.INTEGER,
}
MAX_QUERIES = 3  # the last ones; earlier ones were often tries. More if the question was planned to need more


class SectionRef(BaseModel):
    number: int = 0  # as cited in the answer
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
    answer: str = ""  # documents; only kept if the question names nobody and has no number
    # What was taken out of the question; an ID stays hidden as "". Filled in by without_names.
    years: list[int] = []
    numbers: list[str] = []
    # This answer was one given before: a thumbs down then counts for that one too.
    copy_of: str | None = None


class Match(BaseModel):
    id: str
    place: Literal["orders", "documents"]
    score: float  # of the cross-encoder
    example: Example | None = None  # orders
    sections: list[SectionRef] = []  # documents
    question: str = ""  # documents: the earlier one
    answer: str = ""  # documents: may be given again, unless the two questions aren't the same
    identical: bool = False  # the same words as the new question
    by_customer: bool = False


def learn(parts: "list[Part]", answers: "list[PartState]") -> list[Answered]:
    """What can be reused from a finished message: only parts with a checked answer."""
    learned: list[Answered] = []
    for part, answer in zip(parts, answers):
        if part.place == "documents" and answer["outcome"] == "answered":
            again = part.match if answer.get("reuse") == "same" else None
            learned.append(Answered(
                question=part.question, place="documents", copy_of=again.id if again else None,
                # An answer that leaves something open shouldn't be given to others.
                answer="" if answer.get("missing") else answer["reply"],
                sections=[SectionRef(number=s.number, document_id=s.node.document_id, version=s.node.version,
                                     node_id=s.node.id) for s in answer["sources"]]))
        elif part.place == "orders":
            new = _learn_queries(part, answer.get("database", []))
            if part.match and answer.get("reuse") == "same" and answer.get("shortcut") == "used":
                new = [a.model_copy(update={"copy_of": part.match.id}) for a in new]
            learned += new
    return learned


def _learn_queries(part: "Part", reports: list[PartReport]) -> list[Answered]:
    """Reports of refused topics have nothing to learn, and no queries."""
    answered = [(r, _queries(r)) for r in reports if r.status == "answered" and r.verdict == "approved"]
    return [Answered(question=part.question if len(reports) == 1 else r.question, place="orders",
                     tables=_tables(queries), queries=queries)
            for r, queries in answered if queries]


def _queries(report: PartReport) -> list[ExampleQuery]:
    worked = [q for q in report.queries if q.written]
    worked = [q for q in worked if q.row_count] or worked  # an empty result was often a wrong try
    return [ExampleQuery(purpose=q.purpose, sql=q.written) for q in worked[-max(MAX_QUERIES, len(report.lookups)):]]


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
        names = await self.names.get()
        wanted = names.hide(question)
        allowed = [models.FieldCondition(key="usable", match=models.MatchValue(value=True)),
                   models.IsEmptyCondition(is_empty=models.PayloadField(key="copy_of"))]
        if role == "customer":
            allowed.append(models.FieldCondition(key="level", match=models.MatchValue(value="all")))
        points = (await self.qdrant.query_points(
            self.collection, query=await self.services.embed_query(wanted),
            query_filter=models.Filter(must=allowed), limit=settings.SIMILAR_CANDIDATES,
            score_threshold=settings.SIMILAR_MIN_COSINE, with_payload=True)).points
        if not points:
            return None
        texts = await self.services.answered(role, [str(p.id) for p in points])
        points = [p for p in points if str(p.id) in texts]
        if not points:
            return None
        ranked = await self.services.rerank(wanted, [texts[str(p.id)]["question"] for p in points])
        best, score = ranked[0]
        if score < settings.SIMILAR_MIN_SCORE:
            return None
        point = points[best]
        return _match(point.model_copy(update={"payload": point.payload | texts[str(point.id)]}),
                      score, question, names)

    # --- remember ---

    async def remember(
        self, conversation_id: UUID, turn: int, role: str, answered: list[Answered]
    ) -> None:
        names = await self.names.get()  # without the names nothing is stored
        answered = [clean for a in answered if (clean := without_names(a, names))]
        vectors = await asyncio.gather(*(self.services.embed_query(a.question) for a in answered))
        # Sending a turn again replaces its points instead of adding them twice.
        ids = [str(uuid.uuid5(conversation_id, f"{turn}:{i}")) for i in range(len(answered))]
        points = [
            models.PointStruct(id=id_, vector=vector, payload={
                "conversation_id": str(conversation_id), "turn": turn, "usable": True,
                "level": _level(role, a), "by_customer": role == "customer", "copy_of": a.copy_of})
            for id_, a, vector in zip(ids, answered, vectors)
        ]
        if points:
            await self.services.save_answered(role, [
                {"id": id_, "conversation_id": str(conversation_id), "turn": turn, "level": _level(role, a),
                 "saved": a.model_dump(mode="json")} for id_, a in zip(ids, answered)])
            await self._write(self.qdrant.upsert(self.collection, points, wait=True))

    async def set_usable(self, conversation_id: UUID, turn: int, usable: bool) -> None:
        """After a thumbs up or down. A thumbs down on an answer that was reused also takes out the
        question it came from; a thumbs up doesn't bring that back, it may have been rated by others."""
        if not usable and (reused := await self._reused(conversation_id, turn)):
            await self._write(self.qdrant.set_payload(
                self.collection, {"usable": False}, points=reused, wait=True))
        await self._write(self.qdrant.set_payload(
            self.collection, {"usable": usable}, points=_points_of(conversation_id, turn), wait=True))

    async def _reused(self, conversation_id: UUID, turn: int) -> list[str]:
        try:
            points, _ = await self.qdrant.scroll(
                self.collection, scroll_filter=_points_of(conversation_id, turn), with_payload=["copy_of"])
        except Exception as e:  # the client raises several unrelated exception types
            raise ServiceError("Vector DB", e) from e
        return [p.payload["copy_of"] for p in points if p.payload.get("copy_of")]

    async def forget(self, conversation_id: UUID) -> None:
        await self._write(self.qdrant.delete(
            self.collection, points_selector=models.FilterSelector(
                filter=_points_of(conversation_id)), wait=True))
        await self.services.forget_answered(str(conversation_id))

    @staticmethod
    async def _write(request) -> None:
        try:
            await request
        except Exception as e:  # the client raises several unrelated exception types
            raise ServiceError("Vector DB", e) from e


USER, COMPANY = re.compile(r"\b(i|me|my|mine|myself)\b", re.I), re.compile(r"\b(you|your|yours|company)\b", re.I)


def same_side(one: str, other: str) -> bool:
    """Not "my part" in one question and "your part" in the other: the LLM hardly sees that."""

    def sides(text: str) -> set[str]:
        return {name for name, words in (("user", USER), ("company", COMPANY)) if words.search(text)}

    a, b = sides(one), sides(other)
    return not a or not b or bool(a & b)


def _level(role: str, answered: Answered) -> Literal["all", "staff"]:
    """The tables are read from the queries here, not taken from the caller. No query, no table or
    one that is unknown: staff only."""
    tables = set(_tables(answered.queries))
    for_customers = answered.place == "orders" and tables and tables <= set(CUSTOMER_TABLES)
    return "all" if role == "customer" or for_customers else "staff"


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

    hidden_question = clean(answered.question)
    years, numbers = years_and_numbers(answered.question)
    return answered.model_copy(update={
        "question": hidden_question,
        "answer": answered.answer if hidden_question == answered.question else "",
        "years": years, "numbers": [n if n in _numbers_in(queries) else "" for n in numbers],
        "queries": [ExampleQuery(purpose=clean(purpose), sql=sql) for purpose, sql in queries]})


def _numbers_in(queries: list[tuple[str, str]]) -> set[str]:
    """The numbers that are still in the cleaned queries: limits and amounts, not IDs."""
    return {n.this for _, sql in queries for n in sqlglot.parse_one(sql, read="postgres").find_all(exp.Literal)
            if not n.is_string}


def _match(point: models.ScoredPoint, score: float, question: str, names: Names) -> Match:
    found, by_customer = Answered.model_validate(point.payload), point.payload["by_customer"]
    hidden = names.hide(question)
    identical = fold(hidden).strip(" ?.!") == fold(found.question).strip(" ?.!")
    if found.place == "documents":
        # A name or number in the new question is a condition the saved answer knows nothing about.
        same = (hidden == question and fixed_words(question) == fixed_words(found.question)
                and same_side(question, found.question))
        return Match(id=str(point.id), place="documents", score=score, sections=found.sections,
                     question=found.question, answer=found.answer if same else "", identical=identical,
                     by_customer=by_customer)
    years, numbers = years_and_numbers(question)
    return Match(id=str(point.id), place="orders", score=score, by_customer=by_customer, example=Example(
        question=found.question, years=found.years, numbers=found.numbers, names=names.values(question),
        new_years=years, new_numbers=numbers, identical=identical, by_customer=by_customer,
        tables=found.tables, queries=found.queries))
