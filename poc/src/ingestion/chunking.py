"""Chunking: section tree -> parent nodes + child chunks.

Rules (agreed design):
- The tree is Document -> L1 -> ... -> Ln -> content. A child holds text from ONE
  section only (the content directly under that heading).
- If a section's content fits in the size limit it stays ONE child, untouched.
- If larger, it is split with recursive separators (paragraph -> line -> sentence
  -> clause -> word), measured in BGE tokens, with ~1 sentence of overlap.
  Lists stay together with their lead-in sentence; tables stay whole, or are split
  by rows with the header repeated.
- The embedded text is "Title > L1 > ... > Ln" + the child text and must fit the
  embedding model's 512-token window, so the per-child budget shrinks when the
  heading path is long.
- Parent (section) nodes are stored with their child ids and full text, but not embedded.
- Keyword search (BM25) covers every level: see `index_nodes`.
"""

import hashlib
import re
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import settings
from .parsing import Block, ParsedDocument, Section
from .tokens import SPECIAL_TOKENS, count_tokens, tokenizer

SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]
PATH_SEPARATOR = " > "
MIN_BUDGET = 100  # a heading path leaving less room than this is an error
NodeType = Literal["chunk", "section", "document"]
TABLE_DIVIDER_RE = re.compile(r"^\|?\s*:?-{3,}")


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    version: int
    parent_id: str  # nearest enclosing section node
    heading_path: list[str]  # document title first
    level: int  # level of the enclosing section (0 = document root)
    position: int  # order within the parent section
    pages: list[int]
    kind: str  # paragraph | list | table | mixed
    text: str
    token_count: int
    embed_token_count: int  # heading path + text, without [CLS]/[SEP]
    content_hash: str

    @property
    def embed_text(self) -> str:
        return embed_text(self.heading_path, self.text)


@dataclass
class ParentNode:
    node_id: str
    parent_id: str | None
    title: str
    heading_path: list[str]
    level: int
    position: int  # order among its sibling sections
    pages: list[int]
    # Everything under the heading, subsections included. The document root holds only the
    # title: a whole document is never returned as one match.
    text: str
    token_count: int
    section_ids: list[str] = field(default_factory=list)  # child sections
    chunk_ids: list[str] = field(default_factory=list)  # child chunks, in order


@dataclass
class ChunkSet:
    parents: list[ParentNode]
    chunks: list[Chunk]

    def to_dict(self) -> dict[str, Any]:
        return {"parents": [asdict(p) for p in self.parents], "chunks": [asdict(c) for c in self.chunks]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChunkSet":
        return cls(parents=[ParentNode(**p) for p in data["parents"]],
                   chunks=[Chunk(**c) for c in data["chunks"]])


@dataclass(frozen=True)
class IndexNode:
    """One searchable node. Every node gets a keyword vector; only chunks are also embedded."""

    node_id: str
    node_type: NodeType
    text: str  # for the keyword vector: heading path + the node's text, own heading weighted


@dataclass
class _Piece:
    text: str
    pages: list[int]
    kind: str
    # Pieces of one split unit overlap each other, so they must never be packed together.
    # Only the unit's first piece may join content before it, and its last piece content after it.
    joins_before: bool = True
    joins_after: bool = True


def embed_text(heading_path: list[str], text: str) -> str:
    return f"{PATH_SEPARATOR.join(heading_path)}\n\n{text}"


def section_text(section: Section) -> str:
    """A section's own content followed by its subsections, each under its heading."""
    parts = [b.text for b in section.blocks]
    for sub in section.sections:
        parts += [sub.title, section_text(sub)]
    return "\n\n".join(p for p in parts if p)


def _keyword_text(heading_path: list[str], text: str) -> str:
    """Repeat the node's own heading, so a match there counts more than one in the body."""
    extra = [heading_path[-1]] * (settings.BM25_HEADING_WEIGHT - 1)
    return "\n".join([text, *extra])


def index_nodes(chunks: ChunkSet) -> list[IndexNode]:
    """Every level of the tree as searchable nodes: chunks, sections, and the document title.

    A section that is one unsplit chunk has exactly that chunk's text, so it is not added twice.
    """
    nodes = [IndexNode(c.chunk_id, "chunk", _keyword_text(c.heading_path, c.embed_text)) for c in chunks.chunks]
    for p in chunks.parents:
        if p.level == 0:
            nodes.append(IndexNode(p.node_id, "document", _keyword_text(p.heading_path, p.title)))
        elif p.section_ids or len(p.chunk_ids) > 1:
            text = embed_text(p.heading_path, p.text)
            nodes.append(IndexNode(p.node_id, "section", _keyword_text(p.heading_path, text)))
    return nodes


def chunk_document(parsed: ParsedDocument, document_id: str, version: int) -> ChunkSet:
    out = ChunkSet(parents=[], chunks=[])
    counter = {"section": 0, "chunk": 0}

    def new_id(kind: str) -> str:
        counter[kind] += 1
        name = f"ops-assistant:{document_id}:v{version}:{kind}:{counter[kind]}"
        return str(uuid.uuid5(uuid.NAMESPACE_URL, name))  # deterministic per version

    def visit(section: Section, path: list[str], parent: ParentNode | None, position: int) -> ParentNode:
        text = section_text(section) if parent else section.title
        node = ParentNode(
            node_id=new_id("section"),
            parent_id=parent.node_id if parent else None,
            title=section.title,
            heading_path=path,
            level=section.level,
            position=position,
            pages=section.pages,
            text=text,
            token_count=count_tokens(text),
        )
        out.parents.append(node)
        budget = _budget(path)
        for i, piece in enumerate(split_section(section.blocks, budget)):
            chunk = Chunk(
                chunk_id=new_id("chunk"),
                document_id=document_id,
                version=version,
                parent_id=node.node_id,
                heading_path=path,
                level=section.level,
                position=i,
                pages=piece.pages,
                kind=piece.kind,
                text=piece.text,
                token_count=count_tokens(piece.text),
                embed_token_count=count_tokens(embed_text(path, piece.text)),
                content_hash=hashlib.sha256(piece.text.encode("utf-8")).hexdigest(),
            )
            out.chunks.append(chunk)
            node.chunk_ids.append(chunk.chunk_id)
        for j, sub in enumerate(section.sections):
            node.section_ids.append(visit(sub, [*path, sub.title], node, j).node_id)
        return node

    visit(parsed.root, [parsed.title], None, 0)
    return out


def _budget(path: list[str]) -> int:
    """Max child tokens so that heading path + child fit the embedding window."""
    window = settings.EMBEDDING_MAX_TOKENS - SPECIAL_TOKENS
    prefix = count_tokens(embed_text(path, "")) + 1  # +1: tokenizer boundary slack
    budget = min(settings.CHUNK_MAX_TOKENS, window - prefix)
    if budget < MIN_BUDGET:
        raise ValueError(f"Heading path too long to embed: {PATH_SEPARATOR.join(path)[:200]}")
    return budget


# --- splitting -------------------------------------------------------------------
def _splitter(budget: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer(),
        chunk_size=budget,
        chunk_overlap=min(settings.CHUNK_OVERLAP_TOKENS, budget // 4),
        separators=SEPARATORS,
        keep_separator="end",  # a sentence keeps its full stop
        add_start_index=True,
    )


def split_section(blocks: list[Block], budget: int) -> list[_Piece]:
    if not blocks:
        return []
    whole = "\n\n".join(b.text for b in blocks)
    if count_tokens(whole) <= budget:
        kinds = {b.kind for b in blocks}
        return [_Piece(whole, _pages(blocks), kinds.pop() if len(kinds) == 1 else "mixed")]

    # Split block by block into units; consecutive paragraphs form one text run.
    units: list[list[_Piece]] = []
    i = 0
    while i < len(blocks):
        if blocks[i].kind == "paragraph":
            j = i
            while j < len(blocks) and blocks[j].kind == "paragraph":
                j += 1
            units.append(_split_run(blocks[i:j], budget))
            i = j
        elif blocks[i].kind == "list":
            units.append(_split_list(blocks[i], budget))
            i += 1
        else:
            units.append(_split_table(blocks[i], budget))
            i += 1

    # Pack neighbouring pieces together while they fit.
    pieces: list[_Piece] = []
    for unit in units:
        _mark_unit(unit)
        for piece in unit:
            prev = pieces[-1] if pieces else None
            if prev and prev.joins_after and piece.joins_before:
                merged = f"{prev.text}\n\n{piece.text}"
                if count_tokens(merged) <= budget:
                    prev.text = merged
                    prev.pages = sorted(set(prev.pages + piece.pages))
                    prev.kind = prev.kind if prev.kind == piece.kind else "mixed"
                    prev.joins_after = piece.joins_after
                    continue
            pieces.append(piece)
    return pieces


def _mark_unit(unit: list[_Piece]) -> None:
    """Inside a split unit, block packing between its own (overlapping) pieces."""
    if len(unit) > 1:
        for i, piece in enumerate(unit):
            piece.joins_before = i == 0
            piece.joins_after = i == len(unit) - 1


def _split_text(text: str, budget: int, kind: str) -> list[_Piece]:
    if count_tokens(text) <= budget:
        return [_Piece(text, [], kind)]
    docs = _splitter(budget).create_documents([text])
    return [_Piece(d.page_content, [], kind) for d in docs]


def _split_run(blocks: list[Block], budget: int) -> list[_Piece]:
    """Consecutive paragraphs; page numbers follow each piece's character offsets."""
    text, spans, pos = "", [], 0
    for b in blocks:
        if text:
            text += "\n\n"
            pos += 2
        spans.append((pos, pos + len(b.text), b.pages))
        text += b.text
        pos += len(b.text)
    if count_tokens(text) <= budget:
        return [_Piece(text, _pages(blocks), "paragraph")]
    pieces = []
    for d in _splitter(budget).create_documents([text]):
        start = d.metadata.get("start_index", 0)
        end = start + len(d.page_content)
        pages = sorted({p for s, e, pg in spans if s < end and e > start for p in pg})
        pieces.append(_Piece(d.page_content, pages, "paragraph"))
    return pieces


def _split_list(block: Block, budget: int) -> list[_Piece]:
    if count_tokens(block.text) <= budget:
        return [_Piece(block.text, block.pages, "list")]
    head = f"{block.lead_in}\n" if block.lead_in else ""
    return _pack_lines(head, block.items, budget, block.pages, "list")


def _split_table(block: Block, budget: int) -> list[_Piece]:
    if count_tokens(block.text) <= budget:
        return [_Piece(block.text, block.pages, "table")]
    rows = block.items
    n_header = 2 if len(rows) > 1 and TABLE_DIVIDER_RE.match(rows[1]) else 1
    head = "\n".join(rows[:n_header]) + "\n"
    return _pack_lines(head, rows[n_header:], budget, block.pages, "table")


def _pack_lines(head: str, lines: list[str], budget: int, pages: list[int], kind: str) -> list[_Piece]:
    """Group lines (list items / table rows) under a repeated head, each group within budget."""
    room = budget - count_tokens(head)
    pieces, group = [], []
    for line in lines:
        if count_tokens(line) > room:  # one oversized item/row: split it on its own
            if group:
                pieces.append(head + "\n".join(group))
                group = []
            pieces += [head + p.text for p in _split_text(line, room, kind)]
            continue
        if group and count_tokens("\n".join([*group, line])) > room:
            pieces.append(head + "\n".join(group))
            group = []
        group.append(line)
    if group:
        pieces.append(head + "\n".join(group))
    return [_Piece(p, pages, kind) for p in pieces]


def _pages(blocks: list[Block]) -> list[int]:
    return sorted({p for b in blocks for p in b.pages})
