"""Reranker Service: cross-encoder that scores (query, document) pairs.

Run: uv run reranker-svc   (port 8002)
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from sentence_transformers import CrossEncoder

from .. import settings

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = CrossEncoder(settings.RERANKER_MODEL_ID, device="cpu")
    yield
    state.clear()


app = FastAPI(title="Reranker Service", lifespan=lifespan)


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
    scores = await run_in_threadpool(model.predict, pairs)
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
    return {"status": "ok", "model": settings.RERANKER_MODEL_ID}


def run() -> None:
    import uvicorn

    uvicorn.run("models.reranker.app:app", host="127.0.0.1", port=settings.RERANKER_PORT)
