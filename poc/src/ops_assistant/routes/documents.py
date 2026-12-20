"""Admin-only document management, forwarded to the Ingestion Service.

The Backend is the only public entry point: it checks the JWT role here (403 for
anyone but admin) and passes requests through to the internal Ingestion Service,
returning its status codes and error details unchanged.
"""

from typing import Annotated, Any

import httpx
from fastapi import APIRouter, Depends, File, Form, HTTPException, Path, UploadFile, status
from pydantic import BaseModel, Field

from .. import background, background_calls
from ..auth import User, current_user
from ..config import settings

ADMIN_ROLE = "admin"
# Same shape the Ingestion Service generates; also keeps the forwarded URL path safe.
DocumentId = Annotated[str, Path(pattern=r"^[a-z0-9][a-z0-9-]{0,99}$")]
UPLOAD_ID_PATTERN = r"^[0-9a-f]{32}$"


def require_admin(user: User = Depends(current_user)) -> User:
    if user.role != ADMIN_ROLE:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Admins only")
    return user


router = APIRouter(prefix="/api/admin/documents", tags=["documents"], dependencies=[Depends(require_admin)])


class IngestRequest(BaseModel):
    upload_id: str = Field(pattern=UPLOAD_ID_PATTERN)
    description: str = Field(min_length=10, max_length=2000)


async def forward(method: str, path: str, **kwargs: Any) -> Any:
    """Call the Ingestion Service; map its errors (or its absence) to HTTP errors."""
    try:
        async with httpx.AsyncClient(
            base_url=settings.ingestion_url, timeout=settings.ingestion_timeout_s
        ) as client:
            r = await client.request(method, path, **kwargs)
    except httpx.HTTPError as e:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, f"Ingestion Service unreachable ({type(e).__name__})"
        ) from e
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else None
    if r.is_error:
        detail = body.get("detail", body) if isinstance(body, dict) else r.text[:300]
        raise HTTPException(r.status_code, detail)
    return body


@router.get("/health")
async def health() -> Any:
    return await forward("GET", "/health")


@router.get("")
async def list_documents() -> Any:
    return await forward("GET", "/documents")


@router.post("/preview")
async def preview(
    file: Annotated[UploadFile, File()],
    audience: Annotated[str, Form(pattern="^(staff|all)$")] = "staff",
    upload_id: Annotated[str | None, Form(pattern=UPLOAD_ID_PATTERN)] = None,
    force: Annotated[bool, Form()] = False,
    user: User = Depends(require_admin),
) -> Any:
    """Step 1: upload a PDF; returns the generated description and outline for review.

    force=true makes a new version even if the file is identical to the live one.
    """
    limit = settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"File is larger than {settings.max_upload_mb} MB"
        )
    result = await forward(
        "POST",
        "/documents/preview",
        files={"file": (file.filename or "upload.pdf", data, "application/pdf")},
        data={
            "audience": audience,
            "uploaded_by": user.username,
            "force": str(force).lower(),
            **({"upload_id": upload_id} if upload_id else {}),
        },
    )
    if call := result.pop("llm_call", None):
        step = {"kind": "llm", "name": "describe_document", "started_ms": 0, "output": {},
                "duration_ms": call["duration_ms"], "error": None, "llm": call}
        background.start(background_calls.record("describe_document", [step], call["started_at"]))
    return result


@router.get("/uploads/{upload_id}/progress")
async def upload_progress(upload_id: Annotated[str, Path(pattern=UPLOAD_ID_PATTERN)]) -> Any:
    """Current step of a running preview (the client picks upload_id when uploading)."""
    return await forward("GET", f"/uploads/{upload_id}/progress")


@router.post("/ingest", status_code=status.HTTP_202_ACCEPTED)
async def ingest(body: IngestRequest, user: User = Depends(require_admin)) -> Any:
    """Step 2 ("Next"): start ingestion with the reviewed description."""
    payload = {**body.model_dump(), "uploaded_by": user.username}
    return await forward("POST", "/documents/ingest", json=payload)


@router.get("/{document_id}")
async def get_document(document_id: DocumentId) -> Any:
    return await forward("GET", f"/documents/{document_id}")


@router.delete("/{document_id}")
async def delete_document(document_id: DocumentId) -> Any:
    return await forward("DELETE", f"/documents/{document_id}")
