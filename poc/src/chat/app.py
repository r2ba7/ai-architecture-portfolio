"""Chat Service (FastAPI), port 8005.

Internal service: only the Backend calls it, with the identity from the verified login token.
It binds to 127.0.0.1 and has no auth of its own in the PoC.

Run: uv run chat-svc
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Literal, Self
from uuid import UUID

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, model_validator
from qdrant_client import AsyncQdrantClient

from ingestion.health import check_all
from ingestion.sparse import encode_query
from ingestion.storage import LocalStorage
from ingestion.tokens import count_tokens
from sql_agent.schemas import PartReport
from monitoring.metrics import measure
from monitoring.track import follow

from . import settings
from .clients import ServiceError, Services
from .drift import QuestionDrift
from .facts import FactChange, KeptFact, UserFacts
from .graph import build_graph, llm_builder
from .memory import Memory, Remembering, Turn
from .past import PastConversations
from .nodes import NodeStore
from .retrieval import Retriever
from .similar import Answered, SimilarQuestions, learn
from .state import ChatState, Outcome, Part, listen
from .trace import Trace, TraceOut, start_trace, step_event, versions

log = logging.getLogger("chat")


@asynccontextmanager
async def lifespan(app: FastAPI):
    http = httpx.AsyncClient(timeout=settings.HTTP_TIMEOUT_S)
    qdrant = AsyncQdrantClient(url=settings.QDRANT_URL, timeout=30)
    services = Services(http)
    retriever = Retriever(qdrant, NodeStore(LocalStorage(settings.STORAGE_DIR)), services)
    app.state.services, app.state.qdrant = services, qdrant
    build_llm = llm_builder(http)
    app.state.remembering = Remembering(build_llm)
    app.state.facts = UserFacts(build_llm, services)
    app.state.similar = SimilarQuestions(qdrant, services)
    await app.state.similar.open()
    app.state.drift = QuestionDrift(qdrant, services)
    app.state.past = PastConversations(qdrant, services)
    await app.state.past.open()
    app.state.graph = build_graph(
        services, retriever, app.state.remembering, app.state.similar, app.state.past, build_llm)
    # Load the BM25 encoder and the tokenizer and read the versions now, not during the first question.
    await asyncio.gather(
        asyncio.to_thread(encode_query, "warm up"), asyncio.to_thread(count_tokens, "warm up"),
        asyncio.to_thread(versions),
    )
    yield
    await qdrant.close()
    await http.aclose()


app = FastAPI(title="Chat Service", lifespan=lifespan)
measure(app)


Role = Literal["admin", "employee", "customer"]


class Asker(BaseModel):
    """From the verified login token."""

    role: Role
    customer_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9]{1,10}$")

    @model_validator(mode="after")
    def check_identity(self) -> Self:
        if (self.role == "customer") != (self.customer_id is not None):
            raise ValueError("customer_id is required for customers and not accepted for staff")
        return self


class ChatIn(Asker):
    message: str = Field(min_length=1, max_length=4000)
    # Also from the login token: the conversation step reads this user's latest messages.
    username: str = Field(min_length=1, max_length=100)
    conversation_id: UUID | None = None  # None: a new conversation
    memory: Memory = Memory()

    def state(self) -> ChatState:
        return ChatState(message=self.message, role=self.role, customer_id=self.customer_id,
                         username=self.username,
                         conversation_id=str(self.conversation_id) if self.conversation_id else None,
                         memory=self.memory)


class SummarizeIn(BaseModel):
    summary: str = ""  # so far
    newer: str = ""  # summary of turns that came after it
    turns: list[Turn] = []  # and the turns after those


class SummarizeOut(BaseModel):
    summary: str | None  # None: no valid one, keep the old one
    trace: TraceOut  # for monitoring


class FactsIn(BaseModel):
    kept: list[KeptFact] = []  # the user's facts so far
    turns: list[Turn] = []  # new turns


class FactsOut(BaseModel):
    changes: list[FactChange] | None  # in order; None: no valid answer, change nothing
    trace: TraceOut  # for monitoring


class SummaryIn(BaseModel):
    """A conversation's summary, sent whenever it changes. Owner from the login token."""

    username: str = Field(min_length=1, max_length=100)
    role: Role
    summary: str
    at: datetime  # when the conversation ended, or now if it goes on


class LearnIn(BaseModel):
    role: Role
    learned: list[Answered]  # as returned with the answer


class UsableIn(BaseModel):
    usable: bool


class SourceOut(BaseModel):
    number: int  # as cited in the reply, e.g. [1]
    document_id: str
    title: str
    section: str  # heading path below the title; empty for the document itself
    pages: list[int]
    text: str
    score: float


class ChatOut(BaseModel):
    reply: str
    outcome: Outcome
    parts: list[Part]  # what was asked, and who answered it; empty if the guard blocked it
    sources: list[SourceOut]
    database: list[PartReport]  # every query behind an answer from the sales database
    # What can be reused for similar questions. The Backend sends it back once the turn is saved.
    learned: list[Answered]
    # For monitoring; the Backend doesn't pass these on to the browser.
    guard_score: float
    timings_ms: dict[str, int]
    trace: TraceOut


def to_response(state: ChatState, trace: Trace) -> ChatOut:
    return ChatOut(
        reply=state["reply"],
        outcome=state["outcome"],
        parts=state.get("parts", []),
        sources=[
            SourceOut(
                number=s.number,
                document_id=s.node.document_id,
                title=s.node.document_title,
                section=" > ".join(s.node.heading_path[1:]),
                pages=list(s.pages),
                text=s.text,
                score=s.score,
            )
            for s in state.get("sources", [])
        ],
        database=state.get("database", []),
        learned=learn(state.get("parts", []), state.get("answers", [])),
        guard_score=state["guard_score"],
        timings_ms=state["timings_ms"],
        trace=trace.finish(cited=state.get("sources", [])),
    )


def unavailable(e: ServiceError) -> str:
    log.error("%s: %r", e, e.__cause__)
    return f"{e.service} is unavailable, please try again later"


@app.post("/chat", response_model=ChatOut)
async def chat(request: Request, body: ChatIn) -> ChatOut:
    """The whole answer at once."""
    trace = start_trace()
    request.app.state.drift.observe(body.message)
    try:
        return to_response(await request.app.state.graph.ainvoke(body.state()), trace)
    except ServiceError as e:
        raise HTTPException(503, unavailable(e)) from e


@app.post("/chat/stream")
async def chat_stream(request: Request, body: ChatIn) -> StreamingResponse:
    """The steps as they happen, then the checked answer, as one JSON object per line:

    {"type": "progress", "stage": ..., "part": 1, "parts": 2}  whenever a step starts
    {"type": "step", "kind": ..., "name": ..., "duration_ms": ..., "output": ...}  whenever one ends
    {"type": "done", ...ChatOut}     the answer with its sources
    {"type": "error", "detail": ..., "trace": ...} instead of "done", when a service is down
    """

    graph = request.app.state.graph
    request.app.state.drift.observe(body.message)
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()  # None = the end

    async def work() -> None:
        follow(request.headers)
        trace = start_trace()
        trace.on_step = lambda entry: queue.put_nowait(step_event(entry))
        listen(queue.put_nowait)

        def failed(detail: str) -> dict[str, Any]:
            return {"type": "error", "detail": detail, "trace": trace.finish([]).model_dump(mode="json")}

        try:
            state: ChatState = await graph.ainvoke(body.state())
            queue.put_nowait({"type": "done", **to_response(state, trace).model_dump(mode="json")})
        except ServiceError as e:
            queue.put_nowait(failed(unavailable(e)))
        except Exception:
            log.exception("Chat failed")
            queue.put_nowait(failed("Something went wrong, please try again"))
        finally:
            queue.put_nowait(None)

    async def events() -> AsyncIterator[str]:
        # The graph runs in its own task. Run directly in this generator, its current step kept
        # going after the user left, and with it the SQL agent.
        task = asyncio.create_task(work())
        try:
            while (event := await queue.get()) is not None:
                yield json.dumps(event) + "\n"
        finally:
            task.cancel()

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.post("/summarize", response_model=SummarizeOut)
async def summarize(request: Request, body: SummarizeIn) -> SummarizeOut:
    """Add turns to a summary. The Backend stores it."""
    remembering: Remembering = request.app.state.remembering
    recorded = start_trace()
    try:
        summary = await remembering.summarize(body.summary, body.newer, body.turns)
        return SummarizeOut(summary=summary, trace=recorded.finish(cited=[]))
    except ServiceError as e:
        raise HTTPException(503, unavailable(e)) from e


@app.post("/facts", response_model=FactsOut)
async def facts(request: Request, body: FactsIn) -> FactsOut:
    """What to change in the user's facts for new turns. The Backend stores them."""
    user_facts: UserFacts = request.app.state.facts
    recorded = start_trace()
    try:
        changes = await user_facts.changes(body.kept, body.turns)
        return FactsOut(changes=changes, trace=recorded.finish(cited=[]))
    except ServiceError as e:
        raise HTTPException(503, unavailable(e)) from e


@app.put("/conversations/{conversation_id}", status_code=204)
async def save_conversation(request: Request, conversation_id: UUID, body: SummaryIn) -> None:
    """Keep a conversation's highlights, so the input agent can fetch them later."""
    past: PastConversations = request.app.state.past
    try:
        await past.save(conversation_id, body.username, body.role, body.summary, body.at)
    except ServiceError as e:
        raise HTTPException(503, unavailable(e)) from e


@app.put("/answered/{conversation_id}/{turn}", status_code=204)
async def remember_answered(
    request: Request, conversation_id: UUID, turn: int, body: LearnIn
) -> None:
    """Keep the questions of a saved turn, without names, to reuse the way to their answers."""
    similar: SimilarQuestions = request.app.state.similar
    try:
        await similar.remember(conversation_id, turn, body.role, body.learned)
    except ServiceError as e:
        raise HTTPException(503, unavailable(e)) from e


@app.patch("/answered/{conversation_id}/{turn}", status_code=204)
async def rate_answered(
    request: Request, conversation_id: UUID, turn: int, body: UsableIn
) -> None:
    """A thumbs down takes the questions of a turn out, a thumbs up puts them back."""
    similar: SimilarQuestions = request.app.state.similar
    try:
        await similar.set_usable(conversation_id, turn, body.usable)
    except ServiceError as e:
        raise HTTPException(503, unavailable(e)) from e


@app.delete("/answered/{conversation_id}", status_code=204)
async def forget_answered(request: Request, conversation_id: UUID) -> None:
    similar: SimilarQuestions = request.app.state.similar
    try:
        await similar.forget(conversation_id)
    except ServiceError as e:
        raise HTTPException(503, unavailable(e)) from e


@app.get("/health")
async def health(request: Request) -> dict:
    services: Services = request.app.state.services
    qdrant: AsyncQdrantClient = request.app.state.qdrant

    async def vector_db() -> str:
        if not await qdrant.collection_exists(settings.NODES_COLLECTION):
            raise RuntimeError("no documents ingested yet")
        return "ok"

    results = await check_all({
        "guard_service": lambda: services.health(settings.GUARD_URL),
        "llm_gateway": lambda: services.health(settings.GATEWAY_URL),
        "sql_agent": lambda: services.health(settings.SQL_AGENT_URL),
        "ingestion_service": lambda: services.health(settings.INGESTION_URL),  # the overview
        "embedding_service": lambda: services.health(settings.EMBEDDING_URL),
        "reranker_service": lambda: services.health(settings.RERANKER_URL),
        "vector_db": vector_db,
    })
    return {
        "status": "ok" if all(r.ok for r in results.values()) else "unhealthy",
        "dependencies": {name: {"ok": r.ok, "detail": r.detail} for name, r in results.items()},
    }


def run() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per outgoing request is noise
    uvicorn.run("chat.app:app", host="127.0.0.1", port=settings.CHAT_PORT)
