"""Reranker Service: cross-encoder that scores (query, document) pairs.

Run: uv run reranker-svc   (port 8002)
"""

from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from sentence_transformers import CrossEncoder

from monitoring.metrics import measure

from .. import settings

state: dict = {}
# On CPU, padding every pair to the longest in a batch costs more than batching gains.
BATCH_SIZE = 8 if settings.RERANKER_DEVICE.startswith("cuda") else 1


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = CrossEncoder(
        settings.RERANKER_MODEL_ID,
        device=settings.RERANKER_DEVICE,
        model_kwargs={"dtype": settings.torch_dtype(settings.RERANKER_DEVICE)},
    )
    yield
    state.clear()


app = FastAPI(title="Reranker Service", lifespan=lifespan)
measure(app)


class RerankRequest(BaseModel):
    query: str = Field(min_length=1)
    documents: list[str] = Field(min_length=1, max_length=200)
    top_k: int | None = Field(default=None, ge=1)


class RerankItem(BaseModel):
    index: int  # position in the request's documents list
    score: float


class RerankResponse(BaseModel):
    model: str
    results: list[RerankItem]  # sorted by score, best first


@app.post("/rerank", response_model=RerankResponse)
async def rerank(body: RerankRequest) -> RerankResponse:
    model: CrossEncoder | None = state.get("model")
    if model is None:
        raise HTTPException(503, "Model not loaded")
    pairs = [(body.query, d) for d in body.documents]
    scores = await run_in_threadpool(model.predict, pairs, batch_size=BATCH_SIZE)
    ranked = sorted(
        (RerankItem(index=i, score=float(s)) for i, s in enumerate(scores)),
        key=lambda r: r.score,
        reverse=True,
    )
    return RerankResponse(model=settings.RERANKER_MODEL_ID, results=ranked[: body.top_k])


@app.get("/health")
async def health() -> dict:
    if state.get("model") is None:
        raise HTTPException(503, "Model not loaded")
    try:  # the loaded model alone doesn't show that the graphics card is still there
        await run_in_threadpool(lambda: torch.ones(1, device=settings.RERANKER_DEVICE).sum().item())
    except RuntimeError as e:
        raise HTTPException(503, f"The device {settings.RERANKER_DEVICE} doesn't work") from e
    return {"status": "ok", "model": settings.RERANKER_MODEL_ID, "device": settings.RERANKER_DEVICE}


def run() -> None:
    import uvicorn

    uvicorn.run("models.reranker.app:app", host="127.0.0.1", port=settings.RERANKER_PORT)
