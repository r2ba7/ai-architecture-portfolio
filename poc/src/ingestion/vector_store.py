"""Vector DB behind a small interface.

The vector DB holds only embeddings, IDs and the minimal metadata needed to
filter (document_id, version, audience). Chunk text and the section tree live in
object storage (chunks.json); a match is resolved there by chunk_id.

Two collections:
    doc_chunks        one point per child chunk     (point id = chunk_id)
    doc_descriptions  one point per document version (its description, for routing)
"""

from dataclasses import dataclass
from typing import Protocol

from qdrant_client import AsyncQdrantClient, models

from . import settings


@dataclass(frozen=True)
class VectorPoint:
    id: str  # UUID string (chunk_id, or the description id)
    vector: list[float]
    document_id: str
    version: int
    audience: str  # "staff" | "all"


class VectorStore(Protocol):
    async def ensure_collections(self) -> None: ...
    async def upsert_chunks(self, points: list[VectorPoint]) -> None: ...
    async def upsert_description(self, point: VectorPoint) -> None: ...
    async def delete_document(
        self, document_id: str, *, only_version: int | None = None, keep_version: int | None = None
    ) -> None: ...
    async def count(self, document_id: str, version: int) -> int: ...
    async def check(self) -> str: ...


class QdrantVectorStore:
    """VectorStore backed by a Qdrant server (cosine distance)."""

    PAYLOAD_INDEXES = {
        "document_id": models.PayloadSchemaType.KEYWORD,
        "version": models.PayloadSchemaType.INTEGER,
        "audience": models.PayloadSchemaType.KEYWORD,
    }

    def __init__(self, url: str = settings.QDRANT_URL, dim: int = settings.EMBEDDING_DIM) -> None:
        self.client = AsyncQdrantClient(url=url, timeout=30)
        self.dim = dim
        self.collections = (settings.CHUNKS_COLLECTION, settings.DESCRIPTIONS_COLLECTION)

    async def ensure_collections(self) -> None:
        for name in self.collections:
            if await self.client.collection_exists(name):
                continue
            await self.client.create_collection(
                name,
                vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
            )
            for field, schema in self.PAYLOAD_INDEXES.items():
                await self.client.create_payload_index(name, field, field_schema=schema)

    @staticmethod
    def _to_qdrant(p: VectorPoint) -> models.PointStruct:
        payload = {"document_id": p.document_id, "version": p.version, "audience": p.audience}
        return models.PointStruct(id=p.id, vector=p.vector, payload=payload)

    async def upsert_chunks(self, points: list[VectorPoint]) -> None:
        if points:
            await self.client.upsert(
                settings.CHUNKS_COLLECTION, [self._to_qdrant(p) for p in points], wait=True
            )

    async def upsert_description(self, point: VectorPoint) -> None:
        await self.client.upsert(
            settings.DESCRIPTIONS_COLLECTION, [self._to_qdrant(point)], wait=True
        )

    async def delete_document(
        self, document_id: str, *, only_version: int | None = None, keep_version: int | None = None
    ) -> None:
        """Remove a document's vectors from both collections.

        only_version: remove just that version (e.g. a failed job's partial upsert).
        keep_version: remove every version except that one (old versions after an update).
        """
        must = [models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))]
        must_not = []
        if only_version is not None:
            must.append(models.FieldCondition(key="version", match=models.MatchValue(value=only_version)))
        if keep_version is not None:
            must_not.append(
                models.FieldCondition(key="version", match=models.MatchValue(value=keep_version))
            )
        selector = models.FilterSelector(filter=models.Filter(must=must, must_not=must_not))
        for name in self.collections:
            await self.client.delete(name, points_selector=selector, wait=True)

    async def count(self, document_id: str, version: int) -> int:
        flt = models.Filter(
            must=[
                models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
                models.FieldCondition(key="version", match=models.MatchValue(value=version)),
            ]
        )
        res = await self.client.count(settings.CHUNKS_COLLECTION, count_filter=flt, exact=True)
        return res.count

    async def check(self) -> str:
        """Raise if the server is unreachable; return a short status string."""
        names = {c.name for c in (await self.client.get_collections()).collections}
        missing = [n for n in self.collections if n not in names]
        return "ok" if not missing else f"ok (collections not created yet: {', '.join(missing)})"
