"""Prompt Tracking Service (FastAPI), port 8010. MLflow's own page is on port 5000.

When it starts, it starts MLflow and registers every prompt and all data that has changed. The
other services ask it for version numbers, the test scripts save their scores here, and whoever
changes the documents or the database tells it, so that the new version is recorded right away.

Run: uv run prompt-tracking-svc
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import asdict

import psycopg
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from monitoring.metrics import measure

from . import data, matrix, server, settings
from .catalog import PROMPTS
from .setup import setup
from .store import DataVersion, PromptStore, Registered

log = logging.getLogger("prompt_tracking")


@asynccontextmanager
async def lifespan(app: FastAPI):
    process = await asyncio.to_thread(server.start)
    try:
        app.state.store = store = PromptStore()
        app.state.prompts = registered = await asyncio.to_thread(store.sync, PROMPTS)
        for p in registered:
            log.info("%s v%d%s", p.id, p.version, "  NEW" if p.new else "")
        recorded = await asyncio.to_thread(record_all, store)
        app.state.data = {d.name: d for d in recorded}
        for d in recorded:
            log.info("%s v%d%s", d.name, d.version, f"  NEW: {d.changes}" if d.new else "")
        await asyncio.to_thread(show_matrix)
        yield
    finally:
        await asyncio.to_thread(server.stop, process)


def show_matrix() -> None:
    """The latest score and numbers of every component, for Grafana. Never stops the service."""
    try:
        matrix.publish(matrix.read())
    except Exception as e:
        log.warning("No metrics matrix: %r", e)


def record_all(store: PromptStore) -> list[DataVersion]:
    recorded = [store.record_data(d) for d in [*data.eval_files(), *setup()]]
    for name, read in data.LIVE.items():
        try:
            recorded.append(store.record_data(read()))
        except psycopg.Error as e:  # the prompts and questions can still be used
            log.warning("%s can't be read: %s", name, type(e).__name__)
    return recorded


app = FastAPI(title="Prompt Tracking Service", lifespan=lifespan)
measure(app)


class PromptOut(BaseModel):
    id: str
    purpose: str
    version: int
    fingerprint: str
    url: str


class PromptRef(BaseModel):
    id: str
    fingerprint: str


class Questions(BaseModel):
    """The test questions as the test read them, one line each."""

    name: str = Field(pattern=r"^[a-z0-9_]{1,100}$")
    lines: list[str] = Field(min_length=1)


class SetupPart(BaseModel):
    """The models, or the settings of a service, as the test read them."""

    name: str = Field(pattern=r"^(models-in-use|settings-[a-z-]{1,50})$")
    source: str
    lines: list[str] = Field(min_length=1)


class DataOut(BaseModel):
    name: str
    version: int
    fingerprint: str
    lines: int
    changes: str
    url: str


class RunIn(BaseModel):
    """The result of a test. Without prompts if it measured a model that has none, like the guards."""

    test: str = Field(min_length=1, max_length=100)
    name: str = Field(min_length=1, max_length=200)
    prompts: list[PromptRef] = []
    questions: list[Questions] = Field(min_length=1)
    setup: list[SetupPart] = Field(min_length=1)
    depends_on: list[str] = []  # names in data.LIVE: the answers come from the documents or the database
    metrics: dict[str, float] = Field(min_length=1)
    settings: dict[str, str | int | float | bool] = {}
    misses: list[str] = []


class RunOut(BaseModel):
    url: str


@app.get("/prompts", response_model=list[PromptOut])
def prompts(request: Request) -> list[PromptOut]:
    """Every prompt with the version the code has now."""
    registered: list[Registered] = request.app.state.prompts
    return [PromptOut(**{k: v for k, v in asdict(p).items() if k != "new"},
                      url=f"{settings.MLFLOW_URL}/#/prompts/{p.id}") for p in registered]


@app.post("/runs", response_model=RunOut, status_code=201)
def save_run(request: Request, body: RunIn) -> RunOut:
    store: PromptStore = request.app.state.store
    used = [data.eval_data(q.name, q.lines) for q in body.questions]
    used += [data.Data(s.name, s.source, s.lines) for s in body.setup]
    used += [read_live(name) for name in body.depends_on]
    try:
        url = store.save_run(
            body.test, body.name, {p.id: p.fingerprint for p in body.prompts}, body.metrics,
            body.settings, body.misses, used)
    except LookupError as e:
        raise HTTPException(409, str(e)) from e
    show_matrix()
    return RunOut(url=url)


def read_live(name: str) -> data.Data:
    if name not in data.LIVE:
        raise HTTPException(404, f"Unknown data {name!r}, there are: {', '.join(data.LIVE)}")
    try:
        return data.LIVE[name]()
    except psycopg.Error as e:
        raise HTTPException(503, f"{name} can't be read: {type(e).__name__}") from e


def to_out(d: DataVersion) -> DataOut:
    return DataOut(**{k: v for k, v in asdict(d).items() if k != "new"})


@app.get("/data", response_model=list[DataOut])
def all_data(request: Request) -> list[DataOut]:
    """The current version of all data. Changes since the last time are recorded first."""
    recorded = record_all(request.app.state.store)
    request.app.state.data |= {d.name: d for d in recorded}
    return [to_out(d) for d in recorded]


@app.get("/data/in-use", response_model=list[DataOut])
def data_in_use(request: Request) -> list[DataOut]:
    """The same from memory, without looking for changes: quick enough for every answer."""
    return [to_out(d) for d in request.app.state.data.values()]


@app.post("/data/{name}", response_model=DataOut)
def record_data(request: Request, name: str) -> DataOut:
    """Called after the documents or the database have changed."""
    recorded = request.app.state.data[name] = request.app.state.store.record_data(read_live(name))
    return to_out(recorded)


@app.get("/health")
def health(request: Request) -> dict:
    ok = server.answers()
    return {"status": "ok" if ok else "unhealthy", "prompts": len(request.app.state.prompts),
            "dependencies": {"mlflow": {"ok": ok, "detail": settings.MLFLOW_URL}}}


def run() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per outgoing request is noise
    uvicorn.run("prompt_tracking.app:app", host="127.0.0.1", port=settings.PROMPT_TRACKING_PORT)
