"""Docling layout pass: blocks in reading order, with tables and lists recognised.

Each Docling item becomes a RawItem enriched with PyMuPDF font and link signals,
which the structure pass uses to decide headings, levels and noise.
"""

import io
import logging
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import DoclingDocument, ListItem, TableItem

from .. import settings
from .links import insert_links
from .pdf_signals import PUA_RE, PdfSignals, Span, dominant_style

log = logging.getLogger("ingestion.parsing")

# Content-first: an item is kept for what it IS (its Docling layout label), never for
# where it sits on the page. Only the document's structure survives: title, section
# headers, paragraphs, list items, tables, and captions attached to a table. Everything
# else (page_header, page_footer - page numbers, running heads, print stamps - pictures,
# document_index, footnotes, ...) is dropped and counted by label.
KEEP_LABELS = {"title", "section_header", "text", "paragraph", "list_item", "table", "caption"}
HEADING_LABELS = {"title", "section_header"}


@dataclass
class RawItem:
    label: str  # Docling label
    text: str
    pages: list[int]
    size: float  # dominant font size
    bold: bool
    link_share: float  # share of characters inside hyperlinks
    list_key: str | None = None  # parent list group, for list items
    marker: str = ""  # list marker ("-", "1.")
    table_rows: list[str] = field(default_factory=list)  # markdown lines, for tables
    has_icons: bool = False  # contained icon-font glyphs (web UI chrome)
    fffd_repaired: int = 0  # U+FFFD runs recovered from the PDF text layer
    fffd_unrepaired: int = 0  # U+FFFD runs that couldn't be recovered (normalization drops them)


docling_lock = threading.Lock()  # Docling's converter (and pdfium) isn't documented as thread-safe


@lru_cache(maxsize=1)
def _converter() -> DocumentConverter:
    # Text PDFs only: OCR off. Table structure on, so tables come out as rows/columns.
    opts = PdfPipelineOptions(
        do_ocr=False,
        do_table_structure=True,
        accelerator_options=AcceleratorOptions(device=settings.DOCLING_DEVICE),
    )
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def convert(data: bytes, file_name: str) -> DoclingDocument:
    with docling_lock:
        result = _converter().convert(DocumentStream(name=file_name, stream=io.BytesIO(data)))
    return result.document


def read_items(doc: DoclingDocument, signals: PdfSignals) -> tuple[list[RawItem], dict[str, int]]:
    """Items to keep, in reading order, and the count of dropped items per label."""
    items: list[RawItem] = []
    dropped: Counter[str] = Counter()
    table_captions = {ref.cref for t in doc.tables for ref in t.captions}
    for item, _ in doc.iterate_items():
        label = str(getattr(item, "label", "")).split(".")[-1].lower()
        if label == "caption" and item.self_ref not in table_captions:
            label = "caption_unattached"
        if label not in KEEP_LABELS:
            dropped[f"label_{label}"] += 1
            continue
        if not getattr(item, "prov", None):
            continue
        spans, links, pages = [], [], []
        for prov in item.prov:
            height = doc.pages[prov.page_no].size.height
            bb = prov.bbox.to_top_left_origin(height)
            box = (bb.l, bb.t, bb.r, bb.b)
            spans += signals.region_spans(prov.page_no, box)
            links += signals.region_links(prov.page_no, box)
            if prov.page_no not in pages:
                pages.append(prov.page_no)
        size, bold, link_share = dominant_style(spans)
        raw_text = item.export_to_markdown(doc=doc) if isinstance(item, TableItem) else (item.text or "")
        repaired, unrepaired = 0, 0
        if "\ufffd" in raw_text:
            raw_text, repaired, unrepaired = repair_replacement_chars(raw_text, spans)
        text = clean_text(raw_text)
        if links and label not in HEADING_LABELS:
            text = insert_links(text, links)
        raw = RawItem(
            label=label,
            text=text,
            pages=pages,
            size=size,
            bold=bold,
            link_share=link_share,
            has_icons=bool(PUA_RE.search(raw_text)),
            fffd_repaired=repaired,
            fffd_unrepaired=unrepaired,
        )
        if isinstance(item, ListItem):
            raw.list_key = item.parent.cref if item.parent else None
            raw.marker = (item.marker or "-").strip() if item.enumerated else "-"
        if isinstance(item, TableItem):
            raw.table_rows = [ln for ln in raw.text.splitlines() if ln.strip()]
        if raw.text or raw.table_rows:
            items.append(raw)
    return items, dict(dropped)


def clean_text(text: str | None) -> str:
    text = PUA_RE.sub("", text or "")
    # Docling keeps the space before punctuation in some quoted runs ('"Stripe" ,').
    text = text.replace(" ,", ",").replace("\u00ad", "")
    return " ".join(text.split()) if "\n" not in text else text.strip()


def repair_replacement_chars(text: str, spans: list[Span]) -> tuple[str, int, int]:
    """Recover characters Docling emitted as U+FFFD from PyMuPDF's text layer.

    Each run of U+FFFD is located in the PDF text of the same region by its
    surrounding context (a few characters either side); the characters found there
    replace the run. Returns (text, runs repaired, runs left for normalization to drop).
    """
    layer = " ".join(" ".join(s.text for s in spans).split())
    repaired = unrepaired = 0

    def fix(m: re.Match) -> str:
        nonlocal repaired, unrepaired
        left = " ".join(text[max(0, m.start() - 15) : m.start()].split()[-3:])
        right = " ".join(text[m.end() : m.end() + 15].split()[:3])
        pattern = (re.escape(left).replace(r"\ ", r"\s*") + rf"\s*(.{{1,{2 * len(m.group(0))}}}?)\s*"
                   + re.escape(right).replace(r"\ ", r"\s*"))
        found = re.search(pattern, layer) if (left or right) else None
        if found and "\ufffd" not in found.group(1):
            repaired += 1
            return found.group(1)
        unrepaired += 1
        return m.group(0)

    return re.sub("\ufffd+", fix, text), repaired, unrepaired
