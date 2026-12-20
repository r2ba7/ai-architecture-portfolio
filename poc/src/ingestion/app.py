"""Ingestion Service (FastAPI), port 8004.

Internal service: only the Backend calls it, and the Backend admits admins only.
It binds to 127.0.0.1 and has no auth of its own in the PoC.

Run: uv run ingestion-svc
"""

import logging
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status

from monitoring.metrics import measure

from . import settings
from .clients import EmbeddingClient, GatewayClient
from .pipeline import IngestionPipeline
from .repository import Repository
from .schemas import Audience, DocumentOut, HealthOut, IngestIn, IngestOut, PreviewOut, UploadProgressOut
from .storage import LocalStorage
from .vector_store import QdrantVectorStore

log = logging.getLogger("ingestion")


@asynccontextmanager
async def lifespan(app: FastAPI):
    http = httpx.AsyncClient(timeout=settings.HTTP_TIMEOUT_S)
    repo = Repository()
    await repo.open()
    pipeline = IngestionPipeline(
        storage=LocalStorage(settings.STORAGE_DIR),
        vectors=QdrantVectorStore(),
        repo=repo,
        embedder=EmbeddingClient(http),
        gateway=GatewayClient(http),
    )
    # Startup housekeeping is best effort: the health gate guards every real request.
    try:
        if n := await repo.fail_interrupted_jobs():
            log.warning("Marked %d interrupted ingestion job(s) as failed", n)
        await pipeline.vectors.ensure_collections()
    except Exception as e:
        log.warning("Startup housekeeping skipped: %s", e)
    app.state.pipeline = pipeline
    yield
    await pipeline.wait_for_jobs()
    await http.aclose()
    await repo.close()


app = FastAPI(title="Ingestion Service", lifespan=lifespan)
measure(app)


def pipeline(request: Request) -> IngestionPipeline:
    return request.app.state.pipeline


@app.get("/health", response_model=HealthOut)
async def health(request: Request) -> HealthOut:
    results = await pipeline(request).health()
    return HealthOut(
        status="ok" if all(r.ok for r in results.values()) else "unhealthy",
        dependencies={k: {"ok": r.ok, "detail": r.detail} for k, r in results.items()},
    )


@app.post("/documents/preview", response_model=PreviewOut)
async def preview(
    request: Request,
    file: Annotated[UploadFile, File()],
    uploaded_by: Annotated[str, Form(min_length=1, max_length=100)],
    audience: Annotated[Audience, Form()] = "staff",
    upload_id: Annotated[str | None, Form(pattern=r"^[0-9a-f]{32}$")] = None,
    force: Annotated[bool, Form()] = False,
) -> PreviewOut:
    """Step 1: validate, stage, parse and describe the PDF. Nothing is ingested yet.

    Pass your own upload_id to follow the steps with GET /uploads/{upload_id}/progress.
    force=true makes a new version even if the file is identical to the live one (e.g. after
    the pipeline itself changed).
    """
    data = await file.read(settings.MAX_UPLOAD_BYTES + 1)
    if len(data) > settings.MAX_UPLOAD_BYTES:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"File is larger than {settings.MAX_UPLOAD_MB} MB"
        )
    return await pipeline(request).preview(
        data, file.filename or "", audience, uploaded_by, upload_id, force
    )


@app.get("/uploads/{upload_id}/progress", response_model=UploadProgressOut)
async def upload_progress(request: Request, upload_id: str) -> UploadProgressOut:
    progress = pipeline(request).uploads.get(upload_id)
    if progress is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No preview running for this upload_id")
    return progress


@app.post("/documents/ingest", response_model=IngestOut, status_code=status.HTTP_202_ACCEPTED)
async def ingest(request: Request, body: IngestIn) -> IngestOut:
    """Step 2 ("Next"): register a new version and start the background ingestion job."""
    return await pipeline(request).start_ingest(body.upload_id, body.description, body.uploaded_by)


@app.get("/documents", response_model=list[DocumentOut])
async def list_documents(request: Request) -> list[DocumentOut]:
    return await pipeline(request).list_documents()


@app.get("/documents/{document_id}", response_model=DocumentOut)
async def get_document(request: Request, document_id: str) -> DocumentOut:
    return await pipeline(request).get_document(document_id)


@app.delete("/documents/{document_id}", response_model=DocumentOut)
async def delete_document(request: Request, document_id: str) -> DocumentOut:
    """Remove the document's vectors and mark it deleted (stored files are kept)."""
    return await pipeline(request).delete(document_id)


def run() -> None:
    """Entry point of the `ingestion-svc` script."""
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per outgoing request is noise
    uvicorn.run(
        "ingestion.app:app",
        host="127.0.0.1",
        port=settings.INGESTION_PORT,
        # psycopg's async mode can't run on Windows' default ProactorEventLoop.
        loop="ingestion.loop:selector_loop",
    )

