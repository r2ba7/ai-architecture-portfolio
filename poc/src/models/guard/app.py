"""Guard Service: security checks on text, before it reaches an LLM or the database.

- POST /input: is this user message a prompt injection? (Horizon-Labs guard small, ONNX)

It is a classifier that can be wrong. Generated SQL has no model check: its safety is the SQL
agent's query validation (sqlglot), a read-only database role and row-level security.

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
from .classifiers import OnnxClassifier, load_input_guard

state: dict[str, OnnxClassifier] = {}
VERDICTS = Counter("guard_verdicts", "What the guards decided", ["guard", "verdict"])
for _verdict in ("safe", "unsafe"):  # from 0, or Prometheus misses the first one
    VERDICTS.labels("input", _verdict)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["input"] = load_input_guard()
    yield
    state.clear()


app = FastAPI(title="Guard Service", lifespan=lifespan)
measure(app)


class InputRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)


class InputVerdict(BaseModel):
    safe: bool
    label: Literal["benign", "injection"]
    score: float  # probability of "injection"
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


@app.get("/health")
async def health() -> dict:
    if "input" not in state:
        raise HTTPException(503, "Model not loaded")
    return {"status": "ok", "models": [settings.INPUT_GUARD_MODEL_ID], "device": "cpu"}


def run() -> None:
    import uvicorn

    uvicorn.run("models.guard.app:app", host="127.0.0.1", port=settings.GUARD_PORT)
