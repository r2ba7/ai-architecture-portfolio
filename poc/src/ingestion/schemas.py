"""Request/response models of the Ingestion Service API."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Audience = Literal["staff", "all"]  # staff = admin + employee; all = customers too


class DependencyHealth(BaseModel):
    ok: bool
    detail: str


class HealthOut(BaseModel):
    status: Literal["ok", "unhealthy"]
    dependencies: dict[str, DependencyHealth]


class OutlineEntry(BaseModel):
    level: int
    title: str
    page: int | None


class LLMCallOut(BaseModel):
    """The LLM call behind a description, for monitoring. The Backend keeps it."""

    started_at: datetime
    duration_ms: int
    prompt_id: str
    prompt_fingerprint: str
    provider: str
    model: str
    input_tokens: int
    cached_input_tokens: int | None
    output_tokens: int
    reasoning_tokens: int | None
    ttft_ms: int | None


class PreviewOut(BaseModel):
    status: Literal["ready", "unchanged"]
    message: str
    upload_id: str | None  # pass to /documents/ingest; None when unchanged
    document_id: str
    file_name: str
    title: str
    description: str | None
    audience: Audience
    outline: list[OutlineEntry]
    page_count: int
    heading_source: str | None  # "bookmarks" | "fonts"
    version_info: list[str]
    content_hash: str
    current_version: int | None  # live version, if the document exists
    next_version: int
    llm_provider: str | None
    llm_call: LLMCallOut | None = None  # not passed on to the browser
    forced: bool = False  # re-ingesting a file identical to the live version, on request


class UploadProgressOut(BaseModel):
    """Where a preview request is (it runs for tens of seconds: parsing + LLM)."""

    upload_id: str
    step: int  # 1-based
    total_steps: int
    stage: str  # human-readable, e.g. "Parsing PDF layout"
    finished: bool


class IngestIn(BaseModel):
    upload_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    description: str = Field(min_length=10, max_length=2000)  # as reviewed/edited by the admin
    uploaded_by: str = Field(min_length=1, max_length=100)


class IngestOut(BaseModel):
    document_id: str
    version: int
    status: str
    message: str


class DocumentOut(BaseModel):
    document_id: str
    file_name: str
    title: str
    description: str
    audience: Audience
    version: int  # latest version (whatever its status)
    live_version: int | None  # version currently searchable
    status: str  # status of the latest version
    stage: str | None  # job stage of the latest version, e.g. "embedding 8/23"
    progress: int  # 0-100, for the latest version's job
    error: str | None
    chunk_count: int | None
    page_count: int
    version_info: str | None
    uploaded_by: str
    uploaded_at: datetime
    updated_at: datetime
    deleted: bool
