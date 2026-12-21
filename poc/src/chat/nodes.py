"""The searchable nodes (chunks, sections, documents), read from object storage.

The vector DB only knows ids; the text and the section tree are in each version's
chunks.json. A version never changes once it is live, so parsed files are kept in memory.
"""

import asyncio
from collections import OrderedDict
from dataclasses import dataclass
from typing import Literal

from ingestion.chunking import ChunkSet
from ingestion.storage import LocalStorage, get_json, version_prefix
from ingestion.tokens import count_tokens

MAX_CACHED_VERSIONS = 50


@dataclass(frozen=True, eq=False)
class Node:
    id: str
    type: Literal["chunk", "section", "document"]
    document_id: str
    version: int
    document_title: str
    heading_path: tuple[str, ...]  # document title first
    pages: tuple[int, ...]
    text: str
    token_count: int
    ancestors: tuple[str, ...]  # ids of the enclosing sections, nearest first
    siblings: list["Node"]  # chunks: all chunks of the same section in order, itself included
    parts: tuple[str, ...] = ()  # last chunk of a section: the headings of the sections inside it

    @property
    def full_text(self) -> str:
        """With the names of its parts: "What levels are there?" is often only answered by headings."""
        return f"{self.text}\n\nParts of this section: {', '.join(self.parts)}" if self.parts else self.text

    @property
    def rerank_text(self) -> str:
        return f"{' > '.join(self.heading_path)}\n{self.full_text}"

    def related(self, other: "Node") -> bool:
        """Same node, or one contains the other."""
        return self.id == other.id or self.id in other.ancestors or other.id in self.ancestors


def build_nodes(data: dict) -> dict[str, Node]:
    tree = ChunkSet.from_dict(data)
    parents = {p.node_id: p for p in tree.parents}
    document = {"document_id": data["document_id"], "version": data["version"],
                "document_title": data["title"]}

    def with_ancestors(parent_id: str | None) -> tuple[str, ...]:
        out = []
        while parent_id:
            out.append(parent_id)
            parent_id = parents[parent_id].parent_id
        return tuple(out)

    nodes: dict[str, Node] = {}
    for p in tree.parents:
        is_document = p.parent_id is None
        # The document node stands for "what is this document?": its description answers that.
        text = data["description"] if is_document else p.text
        nodes[p.node_id] = Node(
            id=p.node_id,
            type="document" if is_document else "section",
            **document,
            heading_path=tuple(p.heading_path),
            pages=tuple(p.pages),
            text=text,
            token_count=count_tokens(text),
            ancestors=with_ancestors(p.parent_id),
            siblings=[],
        )
    chunks_of: dict[str, list[Node]] = {p.node_id: [] for p in tree.parents}
    parts_of: dict[str, list[str]] = {}
    for p in tree.parents:
        if p.parent_id and parents[p.parent_id].parent_id:  # not of the whole document
            parts_of.setdefault(p.parent_id, []).append(p.heading_path[-1])
    last_chunk = {c.parent_id: c.chunk_id for c in tree.chunks}
    for c in tree.chunks:  # in reading order
        node = Node(
            id=c.chunk_id,
            type="chunk",
            **document,
            heading_path=tuple(c.heading_path),
            pages=tuple(c.pages),
            text=c.text,
            token_count=c.token_count,
            ancestors=with_ancestors(c.parent_id),
            siblings=chunks_of[c.parent_id],
            parts=tuple(parts_of.get(c.parent_id, ())) if last_chunk[c.parent_id] == c.chunk_id else (),
        )
        chunks_of[c.parent_id].append(node)
        nodes[node.id] = node
    return nodes


class NodeStore:
    def __init__(self, storage: LocalStorage) -> None:
        self.storage = storage
        self._cache: OrderedDict[tuple[str, int], dict[str, Node]] = OrderedDict()

    async def load(self, document_id: str, version: int) -> dict[str, Node]:
        """All nodes of one document version, by id."""
        key = (document_id, version)
        nodes = self._cache.get(key)
        if nodes is None:
            data = await get_json(self.storage, f"{version_prefix(document_id, version)}/chunks.json")
            nodes = await asyncio.to_thread(build_nodes, data)
            self._cache[key] = nodes
            while len(self._cache) > MAX_CACHED_VERSIONS:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(key)
        return nodes
