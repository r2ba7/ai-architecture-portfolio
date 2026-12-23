"""Ingestion pipeline: preview (step 1) and ingest job (step 2), plus delete.

Step 1, preview: validate the PDF -> health gate -> skip if unchanged (unless forced) -> stage the
  file in object storage -> parse -> normalize -> LLM description from the document map.
  Its current step is reported by UploadTracker while the request runs.
Step 2, ingest (after the admin presses Next): health gate -> register a new
  pending version -> background job: chunk -> chunks.json to storage -> embed the
  chunks -> BM25 keyword vectors for every level -> vectors to the vector DB -> the new version goes live, the old one is superseded
  and its vectors removed. Stage and percent are stored on the version row.
"""

import asyncio
import hashlib
import logging
import re
import time
import uuid
from typing import Any

import pymupdf
from fastapi import HTTPException, status
from prometheus_client import Counter, Histogram

from prompt_tracking.client import DOCUMENTS, data_changed

from . import settings
from .chunking import chunk_document, index_nodes
from .clients import EmbeddingClient, GatewayClient
from .description import generate_description
from .health import CheckResult, check_all, require_healthy
from .normalize import normalize_document
from .parsing import ParsedDocument, parse_pdf
from .repository import DocumentRow, Repository
from .schemas import Audience, DocumentOut, IngestOut, OutlineEntry, PreviewOut, UploadProgressOut
from .sparse import encode_documents
from .storage import ObjectStorage, get_json, put_json, upload_prefix, version_prefix
from .vector_store import NodePoint, VectorPoint, VectorStore

log = logging.getLogger("ingestion.pipeline")
# Upload step 1, reading the PDF: ready, unchanged (same file as the live version) or failed.
PREVIEWS = Counter("ingestion_previews", "Uploaded PDFs read for a preview", ["result"])
# Step 2: first (a new document), new_version (supersedes the live one) or failed.
JOBS = Counter("ingestion_jobs", "Ingestion jobs that ended", ["result"])
CHUNKS = Counter("ingestion_chunks", "Chunks embedded and stored by jobs that went live")
JOB_SECONDS = Histogram("ingestion_job_seconds", "From chunking to live",
                        buckets=(5, 10, 30, 60, 120, 300, 600, 1200, 2400))
for _result in ("ready", "unchanged", "failed"):
    PREVIEWS.labels(_result)
for _result in ("first", "new_version", "failed"):
    JOBS.labels(_result)


def document_id_for(file_name: str) -> str:
    """Stable id of the logical document: the file name without extension, slugified."""
    stem = file_name.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].rsplit(".", 1)[0]
    slug = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")
    if not slug:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "File name has no usable characters")
    return slug[:100]


def validate_pdf(data: bytes, file_name: str) -> int:
    """Reject anything that isn't a readable, unencrypted PDF; return its page count."""
    if not file_name.lower().endswith(".pdf"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Only .pdf files are accepted")
    if len(data) > settings.MAX_UPLOAD_BYTES:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"File is larger than {settings.MAX_UPLOAD_MB} MB"
        )
    if not data.startswith(b"%PDF-"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "File content is not a PDF")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                raise HTTPException(status.HTTP_400_BAD_REQUEST, "Encrypted PDFs are not supported")
            if doc.page_count == 0:
                raise HTTPException(status.HTTP_400_BAD_REQUEST, "PDF has no pages")
            return doc.page_count
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"PDF could not be read: {e}") from e


PREVIEW_STEPS = [
    "Validating the file",
    "Checking services",
    "Storing the upload",
    "Parsing PDF layout",
    "Normalizing text",
    "Writing the description (LLM)",
]


class UploadTracker:
    """In-memory step of each running preview (the request itself can take ~30 s)."""

    TTL_S = 600

    def __init__(self) -> None:
        self._items: dict[str, tuple[int, bool, float]] = {}  # upload_id -> (step, finished, time)

    def step(self, upload_id: str, step: int) -> None:
        now = time.monotonic()
        self._items = {k: v for k, v in self._items.items() if now - v[2] < self.TTL_S}
        self._items[upload_id] = (step, False, now)

    def finish(self, upload_id: str) -> None:
        step = self._items.get(upload_id, (len(PREVIEW_STEPS), False, 0))[0]
        self._items[upload_id] = (step, True, time.monotonic())

    def get(self, upload_id: str) -> UploadProgressOut | None:
        if upload_id not in self._items:
            return None
        step, finished, _ = self._items[upload_id]
        return UploadProgressOut(
            upload_id=upload_id, step=step, total_steps=len(PREVIEW_STEPS),
            stage=PREVIEW_STEPS[step - 1], finished=finished,
        )


class IngestionPipeline:
    def __init__(
        self,
        storage: ObjectStorage,
        vectors: VectorStore,
        repo: Repository,
        embedder: EmbeddingClient,
        gateway: GatewayClient,
    ) -> None:
        self.storage = storage
        self.vectors = vectors
        self.repo = repo
        self.embedder = embedder
        self.gateway = gateway
        self._jobs: set[asyncio.Task] = set()  # keep references so jobs aren't garbage-collected
        self.uploads = UploadTracker()

    # --- health ------------------------------------------------------------------
    async def health(self) -> dict[str, CheckResult]:
        async def storage_check() -> str:
            await self.storage.check_writable()
            return "ok (writable)"

        return await check_all(
            {
                "postgres": self.repo.ping,
                "embedding_service": self.embedder.health,
                "llm_gateway": self.gateway.health,
                "vector_db": self.vectors.check,
                "object_storage": storage_check,
            }
        )

    async def gate(self) -> None:
        require_healthy(await self.health())
        await self.vectors.ensure_collections()

    # --- step 1: preview -----------------------------------------------------------
    async def preview(
        self, data: bytes, file_name: str, audience: Audience, uploaded_by: str,
        upload_id: str | None = None, force: bool = False,
    ) -> PreviewOut:
        """upload_id may be chosen by the client, so it can poll the progress while this runs.

        force: prepare a new version even if the file is identical to the live one.
        """
        upload_id = upload_id or uuid.uuid4().hex
        staged = f"{upload_prefix(upload_id)}/original.pdf"
        if self.uploads.get(upload_id) or await self.storage.exists(staged):
            raise HTTPException(status.HTTP_409_CONFLICT, "upload_id already used")
        try:
            return await self._preview(data, file_name, audience, uploaded_by, upload_id, force)
        finally:
            self.uploads.finish(upload_id)

    async def _preview(
        self, data: bytes, file_name: str, audience: Audience, uploaded_by: str, upload_id: str,
        force: bool,
    ) -> PreviewOut:
        self.uploads.step(upload_id, 1)
        page_count = validate_pdf(data, file_name)
        self.uploads.step(upload_id, 2)
        await self.gate()

        document_id = document_id_for(file_name)
        content_hash = hashlib.sha256(data).hexdigest()
        live = await self.repo.live_version(document_id)
        next_version = await self.repo.next_version_number(document_id)
        unchanged = live is not None and live.content_hash == content_hash
        if unchanged and not force:
            PREVIEWS.labels("unchanged").inc()
            return PreviewOut(
                status="unchanged",
                message=f"Identical to the live version v{live.version}; nothing to ingest.",
                upload_id=None, document_id=document_id, file_name=file_name, title=live.title,
                description=live.description, audience=live.audience, outline=[],
                page_count=live.page_count, heading_source=None,
                version_info=[live.version_info] if live.version_info else [],
                content_hash=content_hash, current_version=live.version,
                next_version=next_version, llm_provider=None,
            )

        self.uploads.step(upload_id, 3)
        prefix = upload_prefix(upload_id)
        await self.storage.put(f"{prefix}/original.pdf", data)
        try:
            self.uploads.step(upload_id, 4)
            parsed: ParsedDocument = await asyncio.to_thread(parse_pdf, data, file_name)
            self.uploads.step(upload_id, 5)
            parsed = normalize_document(parsed)
            self.uploads.step(upload_id, 6)
            description, call = await generate_description(self.gateway, parsed)
        except Exception:
            PREVIEWS.labels("failed").inc()
            await self.storage.delete_prefix(prefix)
            raise
        PREVIEWS.labels("ready").inc()

        preview = PreviewOut(
            status="ready",
            message="Review the description, then press Next to ingest.",
            upload_id=upload_id, document_id=document_id, file_name=file_name,
            title=parsed.title, description=description, audience=audience,
            outline=[OutlineEntry(level=h["level"], title=h["title"], page=(h["pages"] or [None])[0])
                     for h in parsed.outline()],
            page_count=page_count, heading_source=parsed.heading_source,
            version_info=parsed.version_info, content_hash=content_hash,
            current_version=live.version if live else None, next_version=next_version,
            llm_provider=call.provider, llm_call=call, forced=unchanged,
        )
        await put_json(self.storage, f"{prefix}/parsed.json", parsed.to_dict())
        await put_json(self.storage, f"{prefix}/preview.json",
                       {**preview.model_dump(exclude={"llm_call"}), "uploaded_by": uploaded_by})
        return preview

    # --- step 2: ingest --------------------------------------------------------------
    async def start_ingest(self, upload_id: str, description: str, uploaded_by: str) -> IngestOut:
        await self.gate()
        prefix = upload_prefix(upload_id)
        if not await self.storage.exists(f"{prefix}/preview.json"):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Upload not found or already ingested")
        preview: dict[str, Any] = await get_json(self.storage, f"{prefix}/preview.json")
        document_id = preview["document_id"]

        live = await self.repo.live_version(document_id)
        if live and live.content_hash == preview["content_hash"] and not preview.get("forced"):
            await self.storage.delete_prefix(prefix)
            return IngestOut(document_id=document_id, version=live.version, status="unchanged",
                             message=f"Identical to the live version v{live.version}; skipped.")
        if await self.repo.has_active_job(document_id):
            raise HTTPException(status.HTTP_409_CONFLICT, f"{document_id} is already being ingested")

        version_info = "; ".join(preview["version_info"]) or None
        version = await self.repo.create_version(
            document_id=document_id, file_name=preview["file_name"],
            content_hash=preview["content_hash"], title=preview["title"],
            description=description.strip(), audience=preview["audience"],
            page_count=preview["page_count"], version_info=version_info,
            uploaded_by=uploaded_by, storage_key_for=lambda v: version_prefix(document_id, v),
        )
        # Move the staged files to the version's permanent place (old versions' files are kept).
        dest = version_prefix(document_id, version)
        for name in ("original.pdf", "parsed.json"):
            await self.storage.put(f"{dest}/{name}", await self.storage.get(f"{prefix}/{name}"))
        await self.storage.delete_prefix(prefix)

        task = asyncio.create_task(self._run_job(document_id, version))
        self._jobs.add(task)
        task.add_done_callback(self._jobs.discard)
        return IngestOut(document_id=document_id, version=version, status="pending",
                         message=f"Ingestion of {document_id} v{version} started.")

    async def _run_job(self, document_id: str, version: int) -> None:
        log.info("Ingesting %s v%d", document_id, version)
        started = time.monotonic()
        try:
            await self.repo.set_status(document_id, version, "processing")
            row = await self.repo.get_document(document_id)
            prefix = version_prefix(document_id, version)
            parsed = ParsedDocument.from_dict(await get_json(self.storage, f"{prefix}/parsed.json"))

            async def progress(stage: str, percent: int) -> None:
                await self.repo.set_progress(document_id, version, stage, percent)

            await progress("chunking", 5)
            chunks = await asyncio.to_thread(chunk_document, parsed, document_id, version)
            if not chunks.chunks:
                raise RuntimeError("No text content found in the PDF")
            await put_json(self.storage, f"{prefix}/chunks.json", {
                "document_id": document_id, "version": version, "title": row.title,
                "file_name": row.file_name, "description": row.description,
                "audience": row.audience, "content_hash": row.content_hash,
                "page_count": parsed.page_count, "heading_source": parsed.heading_source,
                "embedding_model": settings.EMBEDDING_MODEL_ID,
                "chunking": {"max_tokens": settings.CHUNK_MAX_TOKENS,
                             "overlap_tokens": settings.CHUNK_OVERLAP_TOKENS},
                **chunks.to_dict(),
            })

            # Embedding is the long part: 15% -> 85% in proportion to chunks done.
            async def embedded(done: int, total: int) -> None:
                await progress(f"embedding {done}/{total}", 15 + 70 * done // total)

            await progress(f"embedding 0/{len(chunks.chunks)}", 15)
            vectors = await self.embedder.embed_documents([c.embed_text for c in chunks.chunks], embedded)
            await progress("keyword vectors", 86)
            nodes = index_nodes(chunks)
            keywords = await asyncio.to_thread(encode_documents, [n.text for n in nodes])
            await progress("storing vectors", 88)
            dense = {c.chunk_id: v for c, v in zip(chunks.chunks, vectors, strict=True)}
            await self.vectors.upsert_nodes([
                NodePoint(n.node_id, n.node_type, k, dense.get(n.node_id), document_id, version, row.audience)
                for n, k in zip(nodes, keywords, strict=True)
            ])
            [desc_vector] = await self.embedder.embed_documents([f"{row.title}\n\n{row.description}"])
            await self.vectors.upsert_description(VectorPoint(
                str(uuid.uuid5(uuid.NAMESPACE_URL, f"ops-assistant:{document_id}:v{version}:description")),
                desc_vector, document_id, version, row.audience,
            ))
            await progress("verifying", 95)
            stored = await self.vectors.count(document_id, version)
            if stored != len(nodes):
                raise RuntimeError(f"Vector DB holds {stored} nodes, expected {len(nodes)}")

            # Go live, then remove the previous version's vectors (its files stay in storage).
            previous = await self.repo.go_live(document_id, version, len(chunks.chunks))
            await self.vectors.delete_document(document_id, keep_version=version)
            log.info("Done %s v%d: %d chunks (superseded v%s)", document_id, version,
                     len(chunks.chunks), previous)
            await data_changed(DOCUMENTS)
            JOBS.labels("first" if previous is None else "new_version").inc()
            CHUNKS.inc(len(chunks.chunks))
            JOB_SECONDS.observe(time.monotonic() - started)
        except Exception as e:
            JOBS.labels("failed").inc()
            log.exception("Ingestion of %s v%d failed", document_id, version)
            await self.repo.set_status(document_id, version, "failed", f"{type(e).__name__}: {e}"[:500])
            try:
                await self.vectors.delete_document(document_id, only_version=version)
            except Exception:
                log.exception("Cleanup of %s v%d vectors failed", document_id, version)

    # --- documents ---------------------------------------------------------------
    async def list_documents(self) -> list[DocumentOut]:
        return [to_out(r) for r in await self.repo.list_documents()]

    async def get_document(self, document_id: str) -> DocumentOut:
        row = await self.repo.get_document(document_id)
        if not row:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown document {document_id}")
        return to_out(row)

    async def delete(self, document_id: str) -> DocumentOut:
        row = await self.repo.get_document(document_id)
        if not row or row.deleted_at:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown document {document_id}")
        if await self.repo.has_active_job(document_id):
            raise HTTPException(status.HTTP_409_CONFLICT, "Wait for the running ingestion to finish")
        require_healthy({k: v for k, v in (await self.health()).items() if k in ("postgres", "vector_db")})
        await self.vectors.delete_document(document_id)
        await self.repo.mark_deleted(document_id)
        await data_changed(DOCUMENTS)
        return await self.get_document(document_id)

    async def wait_for_jobs(self) -> None:
        if self._jobs:
            await asyncio.gather(*self._jobs, return_exceptions=True)


def to_out(r: DocumentRow) -> DocumentOut:
    return DocumentOut(
        document_id=r.document_id, file_name=r.file_name, title=r.title,
        description=r.description, audience=r.audience, version=r.version,
        live_version=r.current_version, status=r.status, error=r.error,
        stage=r.stage, progress=r.progress,
        chunk_count=r.chunk_count, page_count=r.page_count, version_info=r.version_info,
        uploaded_by=r.uploaded_by, uploaded_at=r.created_at, updated_at=r.updated_at,
        deleted=r.deleted_at is not None,
    )
