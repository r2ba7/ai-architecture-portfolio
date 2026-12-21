"""SQL Agent Service (FastAPI), port 8008.

Internal service: only the Chat Service calls it, with the role and customer_id it took from the
verified login token. It binds to 127.0.0.1 and has no auth of its own in the PoC.

Run: python -m sql_agent
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

import psycopg
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from psycopg_pool import PoolTimeout

from monitoring.metrics import measure
from monitoring.track import follow

from . import settings
from .agent import SqlAgent
from .guard_client import GuardUnavailable
from .hooks import LoggingHook
from .llm import LLMUnavailable
from .schemas import AskIn, AskOut, ColumnOut, HealthOut, NamesOut, Stage, TableOut, TablesOut
from .tables import tables_for

log = logging.getLogger("sql_agent")
DEPENDENCY_ERRORS = (GuardUnavailable, LLMUnavailable, psycopg.Error, PoolTimeout)


@asynccontextmanager
async def lifespan(app: FastAPI):
    agent = SqlAgent(hooks=[LoggingHook()])
    await agent.open()
    app.state.agent = agent
    yield
    await agent.close()


app = FastAPI(title="SQL Agent Service", lifespan=lifespan)
measure(app)


@app.get("/health", response_model=HealthOut)
async def health(request: Request) -> HealthOut:
    results = await request.app.state.agent.health()
    ok = all(r["ok"] for r in results.values())
    return HealthOut(status="ok" if ok else "unhealthy", dependencies=results)


@app.get("/names", response_model=NamesOut)
async def names(request: Request) -> NamesOut:
    """Every name in the database. Only for the Chat Service, which hides them in stored questions."""
    try:
        return NamesOut(names=await request.app.state.agent.names())
    except DEPENDENCY_ERRORS as e:
        raise _unavailable(_dependency(e)) from e


@app.get("/tables", response_model=TablesOut)
async def tables(request: Request, role: Literal["admin", "employee", "customer"]) -> TablesOut:
    """The tables this role may use, with their descriptions and columns, as stored in PostgreSQL.
    Only for the Chat Service: its router and rewrite get them as an overview of the database."""
    try:
        catalog = await request.app.state.agent.database.catalog()
    except DEPENDENCY_ERRORS as e:
        raise _unavailable(_dependency(e)) from e
    return TablesOut(tables=[
        TableOut(name=t.name, description=t.description,
                 columns=[ColumnOut(name=c.name, description=c.description) for c in t.columns])
        for name in tables_for(role) if (t := catalog.get(name))])


@app.post("/ask", response_model=AskOut)
async def ask(request: Request, body: AskIn) -> AskOut:
    """Answer one question. 503 names the dependency that is down; nothing runs without it."""
    agent: SqlAgent = request.app.state.agent
    await _require_healthy(agent)
    try:
        return await agent.ask(body.question, body.role, body.customer_id, example=body.example)
    except DEPENDENCY_ERRORS as e:
        raise _unavailable(_dependency(e)) from e


@app.post("/ask/stream")
async def ask_stream(request: Request, body: AskIn) -> StreamingResponse:
    """Like /ask, but reports progress. One JSON object per line:

    {"type": "stage", "stage": ...}   whenever the agent starts something new (schemas.Stage)
    {"type": "done", "result": ...}   the answer (AskOut)
    {"type": "error", "detail": ...}  instead of "done", when the question failed
    """
    agent: SqlAgent = request.app.state.agent
    await _require_healthy(agent)

    async def events() -> AsyncIterator[str]:
        follow(request.headers)
        stages: asyncio.Queue[Stage | None] = asyncio.Queue()
        task = asyncio.create_task(
            agent.ask(body.question, body.role, body.customer_id, example=body.example,
                      on_stage=stages.put_nowait))
        task.add_done_callback(lambda _: stages.put_nowait(None))  # ends the loop below
        try:
            while (stage := await stages.get()) is not None:
                yield json.dumps({"type": "stage", "stage": stage}) + "\n"
            result = await task
            yield json.dumps({"type": "done", "result": result.model_dump(mode="json")}) + "\n"
        except DEPENDENCY_ERRORS as e:
            detail = f"SQL agent unavailable: {_dependency(e)} not healthy"
            yield json.dumps({"type": "error", "detail": detail}) + "\n"
        except Exception:
            log.exception("Question failed")
            yield json.dumps({"type": "error", "detail": "SQL agent failed"}) + "\n"
        finally:
            task.cancel()  # the caller hung up: don't keep the LLM busy

    return StreamingResponse(events(), media_type="application/x-ndjson")


async def _require_healthy(agent: SqlAgent) -> None:
    failed = [name for name, r in (await agent.health()).items() if not r["ok"]]
    if failed:
        raise _unavailable(", ".join(failed))


def _dependency(e: Exception) -> str:
    if isinstance(e, GuardUnavailable):
        return "sql_guard"
    if isinstance(e, LLMUnavailable):
        return "llm_gateway"
    log.error("Database error: %s", type(e).__name__)
    return "database"


def _unavailable(dependency: str) -> HTTPException:
    return HTTPException(
        status.HTTP_503_SERVICE_UNAVAILABLE, {"message": f"SQL agent unavailable: {dependency} not healthy"})


def run() -> None:
    """Entry point of the service."""
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for name in ("httpx", "httpx2"):  # one line per outgoing request is noise
        logging.getLogger(name).setLevel(logging.WARNING)
    uvicorn.run(
        "sql_agent.app:app", host="127.0.0.1", port=settings.SQL_AGENT_PORT,
        loop="sql_agent.loop:selector_loop",
    )
