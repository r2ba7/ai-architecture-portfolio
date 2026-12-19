"""Decision Service: OpenDecider-nano, a small model that answers typed questions.

It generates no text: each question gets a probability per option in one forward pass.
The request and response have the shape of OpenRouter's Decisions API, so the Decision
Gateway can fall back to a hosted decision model without translating anything.

Run: uv run decision-svc   (port 8007)
"""

import threading
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from opendecider import OpenDecider, load
from pydantic import BaseModel, Field

from .. import settings

state: dict[str, OpenDecider] = {}
_one_at_a_time = threading.Lock()  # a single GPU model


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = load(
        settings.DECISION_MODEL_ID,
        device=settings.DECISION_DEVICE,
        revision=settings.DECISION_REVISION,
        dtype=settings.DECISION_DTYPE,
    )
    yield
    state.clear()


app = FastAPI(title="Decision Service", lifespan=lifespan)


class DecisionRequest(BaseModel):
    state: str | dict | list  # what to decide about, e.g. the user's message
    # name -> {"type": "choice" | "score" | "noul", "instructions": ..., "criteria": ...}
    questions: dict[str, dict[str, Any]] = Field(min_length=1, max_length=20)


def decide_locked(body: DecisionRequest) -> dict:
    with _one_at_a_time:
        return state["model"].system_one(body.state, body.questions)


@app.post("/decide")
async def decide(body: DecisionRequest) -> dict:
    if "model" not in state:
        raise HTTPException(503, "Model not loaded")
    try:
        result = await run_in_threadpool(decide_locked, body)
    except ValueError as e:  # malformed question
        raise HTTPException(400, str(e)) from e
    return {**result, "model": settings.DECISION_MODEL_ID}


@app.get("/health")
async def health() -> dict:
    if "model" not in state:
        raise HTTPException(503, "Model not loaded")
    return {"status": "ok", "model": settings.DECISION_MODEL_ID, "device": settings.DECISION_DEVICE}


def run() -> None:
    import uvicorn

    uvicorn.run("models.decision.app:app", host="127.0.0.1", port=settings.DECISION_PORT)
