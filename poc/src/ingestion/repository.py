"""Document registry in PostgreSQL (tables from scripts/setup_documents_db.py)."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from psycopg.rows import class_row
from psycopg_pool import AsyncConnectionPool

from . import settings

ACTIVE_JOB_STATUSES = ("pending", "processing")


@dataclass
class VersionRow:
    document_id: str
    version: int
    content_hash: str
    title: str
    description: str
    audience: str
    status: str
    error: str | None
    page_count: int
    chunk_count: int | None
    version_info: str | None
    storage_key: str
    uploaded_by: str
    created_at: datetime
    updated_at: datetime
    stage: str | None  # current job stage, e.g. "embedding 8/23"
    progress: int  # 0-100


@dataclass
class DocumentRow(VersionRow):
    """A document with its latest version (any status) and its live version number."""

    file_name: str
    current_version: int | None
    deleted_at: datetime | None


_VERSION_COLS = """v.document_id, v.version, v.content_hash, v.title, v.description, v.audience,
    v.status, v.error, v.page_count, v.chunk_count, v.version_info, v.storage_key,
    v.uploaded_by, v.created_at, v.updated_at, v.stage, v.progress"""

_DOCUMENT_SELECT = f"""
SELECT {_VERSION_COLS}, d.file_name, d.current_version, d.deleted_at
FROM documents d
JOIN LATERAL (
    SELECT * FROM document_versions x WHERE x.document_id = d.document_id
    ORDER BY x.version DESC LIMIT 1
) v ON true
"""


class Repository:
    def __init__(self) -> None:
        self.pool = AsyncConnectionPool(settings.DB_CONNINFO, min_size=1, max_size=5, open=False)

    async def open(self) -> None:
        await self.pool.open()

    async def close(self) -> None:
        await self.pool.close()

    async def ping(self) -> str:
        async with self.pool.connection() as conn:
            await conn.execute("SELECT 1 FROM document_versions LIMIT 1")
        return "ok"

    # --- reads -----------------------------------------------------------------
    async def list_documents(self, include_deleted: bool = False) -> list[DocumentRow]:
        where = "" if include_deleted else "WHERE d.deleted_at IS NULL"
        async with self.pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(DocumentRow))
            await cur.execute(f"{_DOCUMENT_SELECT} {where} ORDER BY d.document_id")
            return await cur.fetchall()

    async def get_document(self, document_id: str) -> DocumentRow | None:
        async with self.pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(DocumentRow))
            await cur.execute(f"{_DOCUMENT_SELECT} WHERE d.document_id = %s", (document_id,))
            return await cur.fetchone()

    async def live_version(self, document_id: str) -> VersionRow | None:
        """The version currently searchable (status 'done'), unless the document is deleted."""
        async with self.pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(VersionRow))
            await cur.execute(
                f"""SELECT {_VERSION_COLS} FROM documents d
                JOIN document_versions v
                  ON v.document_id = d.document_id AND v.version = d.current_version
                WHERE d.document_id = %s AND d.deleted_at IS NULL AND v.status = 'done'""",
                (document_id,),
            )
            return await cur.fetchone()

    async def has_active_job(self, document_id: str) -> bool:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT 1 FROM document_versions WHERE document_id = %s AND status = ANY(%s)",
                (document_id, list(ACTIVE_JOB_STATUSES)),
            )
            return await cur.fetchone() is not None

    async def next_version_number(self, document_id: str) -> int:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT coalesce(max(version), 0) + 1 FROM document_versions WHERE document_id = %s",
                (document_id,),
            )
            return (await cur.fetchone())[0]

    # --- writes ----------------------------------------------------------------
    async def create_version(
        self,
        *,
        document_id: str,
        file_name: str,
        content_hash: str,
        title: str,
        description: str,
        audience: str,
        page_count: int,
        version_info: str | None,
        uploaded_by: str,
        storage_key_for: Callable[[int], str],
    ) -> int:
        """Register a new pending version and return its number.

        The document row is locked, so two uploads of the same document can't take
        the same version number.
        """
        async with self.pool.connection() as conn, conn.transaction():
            await conn.execute(
                "INSERT INTO documents (document_id, file_name) VALUES (%s, %s) "
                "ON CONFLICT (document_id) DO NOTHING",
                (document_id, file_name),
            )
            await conn.execute(
                "SELECT 1 FROM documents WHERE document_id = %s FOR UPDATE", (document_id,)
            )
            cur = await conn.execute(
                "SELECT coalesce(max(version), 0) + 1 FROM document_versions WHERE document_id = %s",
                (document_id,),
            )
            version = (await cur.fetchone())[0]
            await conn.execute(
                """INSERT INTO document_versions (document_id, version, content_hash, title,
                    description, audience, status, page_count, version_info, storage_key, uploaded_by)
                VALUES (%s, %s, %s, %s, %s, %s, 'pending', %s, %s, %s, %s)""",
                (document_id, version, content_hash, title, description, audience,
                 page_count, version_info, storage_key_for(version), uploaded_by),
            )
            # A re-upload revives a deleted document right away, so it's listed while processing.
            await conn.execute(
                "UPDATE documents SET file_name = %s, deleted_at = NULL WHERE document_id = %s",
                (file_name, document_id),
            )
        return version

    async def set_status(
        self, document_id: str, version: int, status: str, error: str | None = None
    ) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                "UPDATE document_versions SET status = %s, error = %s, updated_at = now() "
                "WHERE document_id = %s AND version = %s",
                (status, error, document_id, version),
            )

    async def set_progress(self, document_id: str, version: int, stage: str, progress: int) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                "UPDATE document_versions SET stage = %s, progress = %s, updated_at = now() "
                "WHERE document_id = %s AND version = %s",
                (stage, max(0, min(100, progress)), document_id, version),
            )

    async def go_live(self, document_id: str, version: int, chunk_count: int) -> int | None:
        """Make `version` the live one; supersede the previous live version. Returns it."""
        async with self.pool.connection() as conn, conn.transaction():
            cur = await conn.execute(
                "SELECT current_version FROM documents WHERE document_id = %s FOR UPDATE",
                (document_id,),
            )
            previous = (await cur.fetchone())[0]
            await conn.execute(
                "UPDATE document_versions SET status = 'superseded', updated_at = now() "
                "WHERE document_id = %s AND status = 'done'",
                (document_id,),
            )
            await conn.execute(
                "UPDATE document_versions SET status = 'done', chunk_count = %s, error = NULL, "
                "stage = 'done', progress = 100, updated_at = now() "
                "WHERE document_id = %s AND version = %s",
                (chunk_count, document_id, version),
            )
            await conn.execute(
                "UPDATE documents SET current_version = %s, deleted_at = NULL WHERE document_id = %s",
                (version, document_id),
            )
        return previous if previous != version else None

    async def mark_deleted(self, document_id: str) -> None:
        async with self.pool.connection() as conn, conn.transaction():
            await conn.execute(
                "UPDATE document_versions SET status = 'deleted', updated_at = now() "
                "WHERE document_id = %s AND status = 'done'",
                (document_id,),
            )
            await conn.execute(
                "UPDATE documents SET deleted_at = now(), current_version = NULL WHERE document_id = %s",
                (document_id,),
            )

    async def fail_interrupted_jobs(self) -> int:
        """At startup: jobs left pending/processing by a previous run can't resume."""
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "UPDATE document_versions SET status = 'failed', "
                "error = 'Interrupted by a service restart; upload again', updated_at = now() "
                "WHERE status = ANY(%s)",
                (list(ACTIVE_JOB_STATUSES),),
            )
            return cur.rowcount
