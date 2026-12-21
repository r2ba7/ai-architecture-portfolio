"""Guard Service: security checks on text, before it reaches an LLM or the database.

- POST /input: is this user message a prompt injection? (Horizon-Labs guard small, ONNX)
- POST /sql:   is this generated SQL query malicious? (SQLQueryShield)

Both are classifiers that can be wrong. They are an extra layer: SQL safety itself is
guaranteed by query validation, a read-only database role and row-level security.

Run: uv run guard-svc   (port 8006)
"""

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from prometheus_client import Counter
from pydantic import BaseModel, Field

from monitoring.metrics import measure

from .. import settings
from .classifiers import Classifier, OnnxClassifier, load_input_guard, load_sql_guard

state: dict[str, Classifier | OnnxClassifier] = {}
VERDICTS = Counter("guard_verdicts", "What the guards decided", ["guard", "verdict"])
for _guard in ("input", "sql"):
    for _verdict in ("safe", "unsafe"):  # from 0, or Prometheus misses the first one
        VERDICTS.labels(_guard, _verdict)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["input"] = load_input_guard()
    state["sql"] = load_sql_guard()
    yield
    state.clear()


app = FastAPI(title="Guard Service", lifespan=lifespan)
measure(app)


class InputRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)


class SqlRequest(BaseModel):
    sql: str = Field(min_length=1, max_length=20_000)


class InputVerdict(BaseModel):
    safe: bool
    label: Literal["benign", "injection"]
    score: float  # probability of "injection"
    model: str


class SqlVerdict(BaseModel):
    safe: bool
    label: Literal["SAFE", "MALICIOUS"]
    score: float  # probability of "MALICIOUS"
    model: str


async def unsafe_score(guard: str, text: str) -> float:
    if guard not in state:
        raise HTTPException(503, "Model not loaded")
    return await run_in_threadpool(state[guard].unsafe_score, text)


@app.post("/input", response_model=InputVerdict)
async def check_input(body: InputRequest) -> InputVerdict:
    score = await unsafe_score("input", body.text)
    safe = score < settings.GUARD_THRESHOLD
    VERDICTS.labels("input", "safe" if safe else "unsafe").inc()
    return InputVerdict(safe=safe, label="benign" if safe else "injection", score=score,
                        model=settings.INPUT_GUARD_MODEL_ID)


@app.post("/sql", response_model=SqlVerdict)
async def check_sql(body: SqlRequest) -> SqlVerdict:
    score = await unsafe_score("sql", body.sql)
    safe = score < settings.GUARD_THRESHOLD
    VERDICTS.labels("sql", "safe" if safe else "unsafe").inc()
    return SqlVerdict(safe=safe, label="SAFE" if safe else "MALICIOUS", score=score,
                      model=settings.SQL_GUARD_MODEL_ID)


@app.get("/health")
async def health() -> dict:
    if len(state) < 2:
        raise HTTPException(503, "Models not loaded")
    return {"status": "ok", "models": [settings.INPUT_GUARD_MODEL_ID, settings.SQL_GUARD_MODEL_ID],
            "device": settings.GUARD_DEVICE}


def run() -> None:
    import uvicorn

    uvicorn.run("models.guard.app:app", host="127.0.0.1", port=settings.GUARD_PORT)
