"""BM25 keyword (sparse) vectors, computed locally with fastembed.

BM25 is word counting plus stemming, not a neural model: it needs no GPU and has no
input length limit, so a whole section can be indexed. fastembed computes the term
weights; Qdrant applies the IDF part at query time (Modifier.IDF on the collection).

Documents and queries must be encoded by this same module, or the terms won't match.
"""

from dataclasses import dataclass
from functools import lru_cache

from fastembed import SparseTextEmbedding

from . import settings


@dataclass(frozen=True)
class SparseVector:
    indices: list[int]
    values: list[float]


@lru_cache(maxsize=1)
def _encoder() -> SparseTextEmbedding:
    return SparseTextEmbedding(settings.BM25_MODEL_ID, cache_dir=str(settings.FASTEMBED_CACHE_DIR))


def encode_documents(texts: list[str]) -> list[SparseVector]:
    return [SparseVector(e.indices.tolist(), e.values.tolist()) for e in _encoder().embed(texts)]


def encode_query(text: str) -> SparseVector:
    e = next(iter(_encoder().query_embed(text)))
    return SparseVector(e.indices.tolist(), e.values.tolist())
