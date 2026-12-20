"""Embedding Service: shared by ingestion and query, so both use the same model version.

Run: uv run embedding-svc   (port 8001)
"""

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from monitoring.metrics import measure

from .. import settings

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = SentenceTransformer(
        settings.EMBEDDING_MODEL_ID,
        device=settings.EMBEDDING_DEVICE,
        model_kwargs={"dtype": settings.torch_dtype(settings.EMBEDDING_DEVICE)},
    )
    yield
    state.clear()


app = FastAPI(title="Embedding Service", lifespan=lifespan)
measure(app)


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=256)
    # Queries get the model's search prefix; documents are embedded as-is.
    kind: Literal["query", "document"] = "document"


class EmbedResponse(BaseModel):
    model: str
    dim: int
    vectors: list[list[float]]


@app.post("/embed", response_model=EmbedResponse)
async def embed(body: EmbedRequest) -> EmbedResponse:
    model: SentenceTransformer | None = state.get("model")
    if model is None:
        raise HTTPException(503, "Model not loaded")
    texts = body.texts
    if body.kind == "query":
        texts = [settings.EMBEDDING_QUERY_PREFIX + t for t in texts]
    vectors = await run_in_threadpool(model.encode, texts, normalize_embeddings=True)
    return EmbedResponse(
        model=settings.EMBEDDING_MODEL_ID, dim=vectors.shape[1], vectors=vectors.tolist()
    )


@app.get("/health")
async def health() -> dict:
    model = state.get("model")
    if model is None:
        raise HTTPException(503, "Model not loaded")
    return {
        "status": "ok",
        "model": settings.EMBEDDING_MODEL_ID,
        "device": settings.EMBEDDING_DEVICE,
        "dim": model.get_sentence_embedding_dimension(),
        "max_seq_length": model.max_seq_length,
    }


def run() -> None:
    import uvicorn

    uvicorn.run("models.embedding.app:app", host="127.0.0.1", port=settings.EMBEDDING_PORT)
