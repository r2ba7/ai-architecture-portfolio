"""Low-level PDF signals read with PyMuPDF.

Docling gives the layout (blocks, reading order, tables, lists). PyMuPDF adds what
Docling doesn't expose directly: exact font sizes and weights, hyperlinks and the
text they cover, bookmarks (outline), and the raw text layer (to repair characters
Docling couldn't decode and to find version stamps).
"""

import re
from collections import Counter
from dataclasses import dataclass

import pymupdf

from .. import settings
from .links import PageLink, clean_url, merge_adjacent

# Characters in the Unicode Private Use Area are icon-font glyphs (web UI chrome).
PUA_RE = re.compile("[\ue000-\uf8ff]")
# "Last updated: March 2, 2020", "Effective date: ...", "Version 2.1", "Rev. 3"
VERSION_RE = re.compile(
    r"\b(?:(?:last\s+(?:updated|modified|revised)|effective\s+(?:date|from|as\s+of))\s*:?\s*[^\n]{3,100}"
    r"|(?:version|revision|rev\.)\s*:?\s*v?\d[\w.\-]*)",
    re.IGNORECASE,
)
@dataclass(frozen=True)
class Span:
    page: int  # 1-based
    bbox: tuple[float, float, float, float]  # top-left origin
    text: str
    size: float
    bold: bool
    chars: int
    linked: bool  # mostly covered by a hyperlink
    line: int  # index into PdfSignals.lines


@dataclass(frozen=True)
class Line:
    page: int
    bbox: tuple[float, float, float, float]
    text: str


@dataclass(frozen=True)
class Bookmark:
    level: int
    title: str
    page: int


def normalize(text: str) -> str:
    """Comparable form of a line: lowercase, digits collapsed, single spaces."""
    text = PUA_RE.sub("", text).lower()
    text = re.sub(r"\d+", "#", text)
    return re.sub(r"\s+", " ", text).strip()


class PdfSignals:
    def __init__(self, data: bytes) -> None:
        self.doc = pymupdf.open(stream=data, filetype="pdf")
        self.page_count = self.doc.page_count
        self.metadata = self.doc.metadata or {}
        self.spans: dict[int, list[Span]] = {}
        self.lines: list[Line] = []
        self.links: dict[int, list[PageLink]] = {}
        self._read_pages()

    def _read_pages(self) -> None:
        for page in self.doc:
            pno = page.number + 1
            raw_links = sorted(
                (lk for lk in page.get_links() if lk.get("from") is not None),
                key=lambda lk: (round(lk["from"].y0), lk["from"].x0),
            )
            link_rects = [pymupdf.Rect(lk["from"]) for lk in raw_links]
            self.links[pno] = merge_adjacent([
                PageLink(
                    rect=tuple(lk["from"]),
                    # Only URI links point somewhere; internal jumps keep just their text.
                    url=clean_url(lk.get("uri") or "") if lk["kind"] == pymupdf.LINK_URI else None,
                    anchor=" ".join(PUA_RE.sub("", page.get_textbox(lk["from"])).split()),
                )
                for lk in raw_links
            ])
            spans: list[Span] = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    line_text = "".join(s["text"] for s in line["spans"]).strip()
                    if not line_text:
                        continue
                    self.lines.append(Line(pno, tuple(line["bbox"]), line_text))
                    for s in line["spans"]:
                        n = len(s["text"].strip())
                        if not n:
                            continue
                        rect = pymupdf.Rect(s["bbox"])
                        area = rect.get_area() or 1.0
                        covered = sum((rect & lr).get_area() for lr in link_rects if rect.intersects(lr))
                        bold = bool(s["flags"] & 16) or "bold" in s["font"].lower()
                        spans.append(Span(
                            pno, tuple(s["bbox"]), s["text"], round(s["size"], 1), bold, n,
                            covered / area > 0.5, len(self.lines) - 1,
                        ))
            self.spans[pno] = spans

    # --- fonts -----------------------------------------------------------------
    def body_size(self) -> float:
        """The font size covering the most characters in this document."""
        sizes: Counter[float] = Counter()
        for spans in self.spans.values():
            for s in spans:
                sizes[s.size] += s.chars
        return cluster_center(sizes.most_common(1)[0][0], sizes) if sizes else 0.0

    def region_spans(self, page: int, bbox: tuple[float, float, float, float]) -> list[Span]:
        """Spans whose centre lies inside bbox (top-left origin), with a 2pt margin."""
        return [s for s in self.spans.get(page, []) if _inside(s.bbox, bbox)]

    def region_links(self, page: int, bbox: tuple[float, float, float, float]) -> list[PageLink]:
        return [lk for lk in self.links.get(page, []) if _inside(lk.rect, bbox)]

    # --- bookmarks, title, version ---------------------------------------------
    def bookmarks(self) -> list[Bookmark]:
        return [Bookmark(lvl, title.strip(), page) for lvl, title, page in self.doc.get_toc()]

    def metadata_title(self) -> str | None:
        title = (self.metadata.get("title") or "").strip()
        # Web pages printed to PDF carry "Page title | Site name"; keep the page title.
        return title.split(" | ")[0].strip() or None

    def version_info(self) -> list[str]:
        found: list[str] = []
        for ln in self.lines:
            m = VERSION_RE.search(PUA_RE.sub("", ln.text))
            if m and m.group(0).strip() not in found:
                found.append(m.group(0).strip())
        for key, label in (("modDate", "PDF modified"), ("creationDate", "PDF created")):
            raw = self.metadata.get(key) or ""
            if re.match(r"D:\d{8}", raw):
                found.append(f"{label}: {raw[2:6]}-{raw[6:8]}-{raw[8:10]}")
                break
        return found[:4]


def _inside(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]) -> bool:
    cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return outer[0] - 2 <= cx <= outer[2] + 2 and outer[1] - 2 <= cy <= outer[3] + 2


def cluster_center(size: float, sizes: Counter[float]) -> float:
    """Representative size of the cluster `size` belongs to (sizes within tolerance merge)."""
    near = {s: n for s, n in sizes.items() if abs(s - size) <= settings.FONT_SIZE_TOLERANCE}
    return max(near, key=near.get)


def dominant_style(spans: list[Span]) -> tuple[float, bool, float]:
    """(char-weighted most common size, mostly bold, share of chars inside hyperlinks)."""
    if not spans:
        return 0.0, False, 0.0
    sizes: Counter[float] = Counter()
    total = bold = linked = 0
    for s in spans:
        sizes[s.size] += s.chars
        total += s.chars
        bold += s.chars if s.bold else 0
        linked += s.chars if s.linked else 0
    return sizes.most_common(1)[0][0], bold / total >= 0.8, linked / total
