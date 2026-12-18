"""Object storage behind a small interface.

The PoC stores objects in a local folder. Keys are POSIX-style paths
(e.g. ``documents/stripe-shop-terms/v1/original.pdf``), so the same keys work
for an S3/MinIO implementation of :class:`ObjectStorage` later.

Layout:
    uploads/{upload_id}/original.pdf      staged upload, waiting for "Next"
    uploads/{upload_id}/parsed.json       parse result, reused at ingestion
    uploads/{upload_id}/preview.json      preview shown to the admin
    documents/{document_id}/v{n}/original.pdf
    documents/{document_id}/v{n}/chunks.json   section tree + chunk texts
"""

import asyncio
import json
import shutil
import uuid
from pathlib import Path, PurePosixPath
from typing import Any, Protocol


class ObjectStorage(Protocol):
    async def put(self, key: str, data: bytes) -> None: ...
    async def get(self, key: str) -> bytes: ...
    async def exists(self, key: str) -> bool: ...
    async def delete(self, key: str) -> None: ...
    async def delete_prefix(self, prefix: str) -> None: ...
    async def check_writable(self) -> None: ...


class LocalStorage:
    """ObjectStorage on the local file system. Blocking I/O runs in a thread."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def _path(self, key: str) -> Path:
        rel = PurePosixPath(key)
        if rel.is_absolute() or ".." in rel.parts or not rel.parts:
            raise ValueError(f"Invalid storage key: {key!r}")
        return self.root.joinpath(*rel.parts)

    async def put(self, key: str, data: bytes) -> None:
        def _write() -> None:
            path = self._path(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)  # atomic on the same volume

        await asyncio.to_thread(_write)

    async def get(self, key: str) -> bytes:
        return await asyncio.to_thread(self._path(key).read_bytes)

    async def exists(self, key: str) -> bool:
        return await asyncio.to_thread(self._path(key).is_file)

    async def delete(self, key: str) -> None:
        await asyncio.to_thread(self._path(key).unlink, missing_ok=True)

    async def delete_prefix(self, prefix: str) -> None:
        path = self._path(prefix.rstrip("/"))
        await asyncio.to_thread(shutil.rmtree, path, ignore_errors=True)

    async def check_writable(self) -> None:
        """Raise if a probe object can't be written, read back and removed."""
        key = f"_health/{uuid.uuid4().hex}"
        await self.put(key, b"ok")
        if await self.get(key) != b"ok":
            raise OSError("probe object read back differently")
        await self.delete(key)


# JSON helpers shared by the pipeline.
async def put_json(storage: ObjectStorage, key: str, value: Any) -> None:
    await storage.put(key, json.dumps(value, ensure_ascii=False, indent=1).encode("utf-8"))


async def get_json(storage: ObjectStorage, key: str) -> Any:
    return json.loads(await storage.get(key))


def version_prefix(document_id: str, version: int) -> str:
    return f"documents/{document_id}/v{version}"


def upload_prefix(upload_id: str) -> str:
    return f"uploads/{upload_id}"
