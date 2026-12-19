"""Chat Service (FastAPI), port 8005.

Internal service: only the Backend calls it, with the role from the verified login token.
It binds to 127.0.0.1 and has no auth of its own in the PoC.

Run: uv run chat-svc
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from qdrant_client import AsyncQdrantClient

from ingestion.health import check_all
from ingestion.sparse import encode_query
from ingestion.storage import LocalStorage
from ingestion.tokens import count_tokens
from models.routes import Route

from . import settings
from .clients import ServiceError, Services
from .graph import ChatState, Outcome, build_graph
from .nodes import NodeStore
from .retrieval import Retriever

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
    """The answer while it is written, as one JSON object per line:

    {"type": "text", "text": ...}    the next piece of the answer
    {"type": "done", ...ChatOut}     the final answer with its sources. It replaces the pieces,
                                     because citations are only checked at the end.
    {"type": "error", "detail": ...} instead of "done", when a service is down
    """

    async def events() -> AsyncIterator[str]:
        state: ChatState = {}
        try:
            async for mode, data in request.app.state.graph.astream(
                body.model_dump(), stream_mode=["custom", "values"]
            ):
                if mode == "custom":
                    yield json.dumps({"type": "text", "text": data}) + "\n"
                else:
                    state = data
            yield json.dumps({"type": "done", **to_response(state).model_dump()}) + "\n"
        except ServiceError as e:
            yield json.dumps({"type": "error", "detail": unavailable(e)}) + "\n"
        except Exception:
            log.exception("Chat failed")
            yield json.dumps({"type": "error", "detail": "Something went wrong, please try again"}) + "\n"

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
