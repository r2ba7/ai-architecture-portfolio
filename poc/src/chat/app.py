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
from typing import Any, Literal, Self

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, model_validator
from qdrant_client import AsyncQdrantClient

from ingestion.health import check_all
from ingestion.sparse import encode_query
from ingestion.storage import LocalStorage
from ingestion.tokens import count_tokens
from models.routes import Route
from sql_agent.schemas import PartReport

from . import settings
from .clients import ServiceError, Services
from .graph import build_graph
from .nodes import NodeStore
from .retrieval import Retriever
from .state import ChatState, Outcome

log = logging.getLogger("chat")


@asynccontextmanager
async def lifespan(app: FastAPI):
    http = httpx.AsyncClient(timeout=settings.HTTP_TIMEOUT_S)
    qdrant = AsyncQdrantClient(url=settings.QDRANT_URL, timeout=30)
    services = Services(http)
    retriever = Retriever(qdrant, NodeStore(LocalStorage(settings.STORAGE_DIR)), services)
    app.state.services, app.state.qdrant = services, qdrant
    app.state.graph = build_graph(services, retriever, http)
    # Load the BM25 encoder and the tokenizer now, not during the first question.
    await asyncio.gather(
        asyncio.to_thread(encode_query, "warm up"), asyncio.to_thread(count_tokens, "warm up")
    )
    yield
    await qdrant.close()
    await http.aclose()


app = FastAPI(title="Chat Service", lifespan=lifespan)


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    role: Literal["admin", "employee", "customer"]
    customer_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9]{1,10}$")

    @model_validator(mode="after")
    def check_identity(self) -> Self:
        if (self.role == "customer") != (self.customer_id is not None):
            raise ValueError("customer_id is required for customers and not accepted for staff")
        return self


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
    route: Route | None  # None when the guard blocked the message
    sources: list[SourceOut]
    database: list[PartReport]  # every query behind an answer from the sales database
    # For monitoring; the Backend doesn't pass these on to the browser.
    guard_score: float
    route_probability: float | None
    route_provider: str | None
    llm: dict[str, Any] | None
    timings_ms: dict[str, int]


def to_response(state: ChatState) -> ChatOut:
    return ChatOut(
        reply=state["reply"],
        outcome=state["outcome"],
        route=state.get("route"),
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
        guard_score=state["guard_score"],
        route_probability=state.get("route_probability"),
        route_provider=state.get("route_provider"),
        llm=state.get("llm"),
        timings_ms=state["timings_ms"],
    )


def unavailable(e: ServiceError) -> str:
    log.error("%s: %r", e, e.__cause__)
    return f"{e.service} is unavailable, please try again later"


@app.post("/chat", response_model=ChatOut)
async def chat(request: Request, body: ChatIn) -> ChatOut:
    """The whole answer at once."""
    try:
        return to_response(await request.app.state.graph.ainvoke(body.model_dump()))
    except ServiceError as e:
        raise HTTPException(503, unavailable(e)) from e


@app.post("/chat/stream")
async def chat_stream(request: Request, body: ChatIn) -> StreamingResponse:
    """The steps as they happen, then the checked answer, as one JSON object per line:

    {"type": "progress", "stage": ...}  whenever a step starts
    {"type": "done", ...ChatOut}     the answer with its sources
    {"type": "error", "detail": ...} instead of "done", when a service is down
    """

    graph = request.app.state.graph
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()  # None = the end

    async def work() -> None:
        state: ChatState = {}
        try:
            async for mode, data in graph.astream(
                body.model_dump(), stream_mode=["custom", "values"]
            ):
                if mode == "custom":
                    queue.put_nowait(data)
                else:
                    state = data
            queue.put_nowait({"type": "done", **to_response(state).model_dump()})
        except ServiceError as e:
            queue.put_nowait({"type": "error", "detail": unavailable(e)})
        except Exception:
            log.exception("Chat failed")
            queue.put_nowait({"type": "error", "detail": "Something went wrong, please try again"})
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
        "decision_gateway": lambda: services.health(settings.DECISION_GATEWAY_URL),
        "sql_agent": lambda: services.health(settings.SQL_AGENT_URL),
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
