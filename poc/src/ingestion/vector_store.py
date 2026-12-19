"""Vector DB behind a small interface.

The vector DB holds only vectors, IDs and the minimal metadata needed to filter
(document_id, version, audience, node_type). Chunk text and the section tree live in
object storage (chunks.json); a match is resolved there by its id.

Two collections:
    doc_chunks        one point per searchable node (point id = chunk_id or section node_id)
                        chunk:              dense embedding + BM25 keyword vector
                        section, document:  BM25 keyword vector only
    doc_descriptions  one point per document version (its description, for routing)
"""

from dataclasses import dataclass
from typing import Protocol

from qdrant_client import AsyncQdrantClient, models

from . import settings
from .chunking import NodeType
from .sparse import SparseVector


@dataclass(frozen=True)
class VectorPoint:
    id: str  # UUID string (chunk_id, or the description id)
    vector: list[float]
    document_id: str
    version: int
    audience: str  # "staff" | "all"


@dataclass(frozen=True)
class NodePoint:
    id: str  # chunk_id, or the node_id of a section / the document root
    node_type: NodeType
    bm25: SparseVector
    dense: list[float] | None  # chunks only
    document_id: str
    version: int
    audience: str


class VectorStore(Protocol):
    async def ensure_collections(self) -> None: ...
    async def upsert_nodes(self, points: list[NodePoint]) -> None: ...
    async def upsert_description(self, point: VectorPoint) -> None: ...
    async def delete_document(
        self, document_id: str, *, only_version: int | None = None, keep_version: int | None = None
    ) -> None: ...
    async def count(
        self, document_id: str, version: int, node_type: NodeType | None = None
    ) -> int: ...
    async def check(self) -> str: ...


class QdrantVectorStore:
    """VectorStore backed by a Qdrant server (cosine distance + BM25 with server-side IDF)."""

    PAYLOAD_INDEXES = {
        "document_id": models.PayloadSchemaType.KEYWORD,
        "version": models.PayloadSchemaType.INTEGER,
        "audience": models.PayloadSchemaType.KEYWORD,
        "node_type": models.PayloadSchemaType.KEYWORD,
    }

    def __init__(self, url: str = settings.QDRANT_URL, dim: int = settings.EMBEDDING_DIM) -> None:
        self.client = AsyncQdrantClient(url=url, timeout=30)
        self.dim = dim
        self.collections = (settings.CHUNKS_COLLECTION, settings.DESCRIPTIONS_COLLECTION)

    async def ensure_collections(self) -> None:
        for name in self.collections:
            if not await self.client.collection_exists(name):
                await self.client.create_collection(
                    name,
                    vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
                )
            info = await self.client.get_collection(name)
            # Added separately, so a collection made before keyword search is upgraded in place.
            if name == settings.CHUNKS_COLLECTION and settings.BM25_VECTOR not in (
                info.config.params.sparse_vectors or {}
            ):
                await self.client.create_vector_name(
                    name,
                    settings.BM25_VECTOR,
                    models.SparseVectorNameConfig(
                        sparse=models.SparseVectorConfig(modifier=models.Modifier.IDF)
                    ),
                )
            for field, schema in self.PAYLOAD_INDEXES.items():
                if field not in info.payload_schema:
                    await self.client.create_payload_index(name, field, field_schema=schema)

    @staticmethod
    def _to_qdrant(p: VectorPoint) -> models.PointStruct:
        payload = {"document_id": p.document_id, "version": p.version, "audience": p.audience}
        return models.PointStruct(id=p.id, vector=p.vector, payload=payload)

    @staticmethod
    def _node_to_qdrant(p: NodePoint) -> models.PointStruct:
        vector: dict = {
            settings.BM25_VECTOR: models.SparseVector(indices=p.bm25.indices, values=p.bm25.values)
        }
        if p.dense is not None:
            vector[""] = p.dense  # the collection's default (unnamed) vector
        payload = {"document_id": p.document_id, "version": p.version, "audience": p.audience,
                   "node_type": p.node_type}
        return models.PointStruct(id=p.id, vector=vector, payload=payload)

    async def upsert_nodes(self, points: list[NodePoint]) -> None:
        if points:
            await self.client.upsert(
                settings.CHUNKS_COLLECTION, [self._node_to_qdrant(p) for p in points], wait=True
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

    async def count(self, document_id: str, version: int, node_type: NodeType | None = None) -> int:
        """Stored nodes of one document version, optionally of one type."""
        must = [
            models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
            models.FieldCondition(key="version", match=models.MatchValue(value=version)),
        ]
        if node_type is not None:
            must.append(models.FieldCondition(key="node_type", match=models.MatchValue(value=node_type)))
        res = await self.client.count(
            settings.CHUNKS_COLLECTION, count_filter=models.Filter(must=must), exact=True
        )
        return res.count

    async def check(self) -> str:
        """Raise if the server is unreachable; return a short status string."""
        names = {c.name for c in (await self.client.get_collections()).collections}
        missing = [n for n in self.collections if n not in names]
        return "ok" if not missing else f"ok (collections not created yet: {', '.join(missing)})"
