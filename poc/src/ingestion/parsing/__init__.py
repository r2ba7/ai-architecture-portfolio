"""PDF parsing: Docling layout + PyMuPDF signals -> heading tree with content blocks."""

from .. import settings
from .docling_reader import convert, docling_lock, read_items
from .pdf_signals import PdfSignals
from .structure import build_document
from .types import Block, ParsedDocument, Section

__all__ = ["Block", "ParsedDocument", "Section", "parse_pdf"]


def parse_pdf(data: bytes, file_name: str) -> ParsedDocument:
    """Parse a PDF (blocking; run it in a worker thread from async code)."""
    signals = PdfSignals(data)
    items, dropped_by_label = read_items(convert(data, file_name), signals)
    tags = None
    if settings.USE_STRUCT_TAGS:  # off by default; see settings
        # Imported here so pypdfium2 is loaded only when tags are enabled.
        from .struct_tags import read_heading_tags

        with docling_lock:  # pdfium (used by Docling too) isn't thread-safe
            tags = read_heading_tags(data)
    return build_document(items, signals, file_name, dropped_by_label, tags)
