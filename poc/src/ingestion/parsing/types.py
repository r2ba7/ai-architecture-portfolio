"""Data types produced by the parser and consumed by the chunker."""

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

BlockKind = Literal["paragraph", "list", "table"]


@dataclass
class Block:
    """A piece of body content, in reading order."""

    kind: BlockKind
    text: str  # paragraph text, list as "- item" lines (lead-in first), table as markdown
    pages: list[int]
    # list: the individual items (lead-in excluded); table: header + rows (markdown lines)
    lead_in: str | None = None
    items: list[str] = field(default_factory=list)


@dataclass
class Section:
    """A node of the heading tree. The root (level 0) is the document itself."""

    title: str
    level: int
    pages: list[int] = field(default_factory=list)
    blocks: list[Block] = field(default_factory=list)  # content directly under this heading
    sections: list["Section"] = field(default_factory=list)

    def walk(self):
        """Yield (section, heading_path) depth-first, root included (path excludes the root)."""
        stack: list[tuple[Section, list[str]]] = [(self, [])]
        while stack:
            node, path = stack.pop()
            yield node, path
            for child in reversed(node.sections):
                stack.append((child, [*path, child.title]))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Section":
        return cls(
            title=d["title"],
            level=d["level"],
            pages=d["pages"],
            blocks=[Block(**b) for b in d["blocks"]],
            sections=[cls.from_dict(s) for s in d["sections"]],
        )


@dataclass
class ParsedDocument:
    title: str
    file_name: str
    page_count: int
    heading_source: str  # "bookmarks" | "fonts"
    version_info: list[str]
    root: Section
    stats: dict[str, Any]  # parse diagnostics (body size, heading sizes, removed noise, ...)

    def outline(self) -> list[dict[str, Any]]:
        """Headings only, all levels, in order."""
        return [
            {"level": s.level, "title": s.title, "pages": s.pages[:1]}
            for s, _ in self.root.walk()
            if s is not self.root
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "file_name": self.file_name,
            "page_count": self.page_count,
            "heading_source": self.heading_source,
            "version_info": self.version_info,
            "root": self.root.to_dict(),
            "stats": self.stats,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ParsedDocument":
        return cls(**{**d, "root": Section.from_dict(d["root"])})
