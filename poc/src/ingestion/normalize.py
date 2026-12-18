"""Text normalization: one dedicated step between parsing and chunking.

Applied to every heading and content block, so what gets embedded and stored is
consistent regardless of how a PDF encoded its text:

- Unicode NFKC (ligatures "ﬁ" -> "fi", full-width forms, ...)
- smart quotes -> straight quotes; dash variants -> "-" (em dash -> " - ")
- non-breaking spaces -> space; zero-width chars, BOM and soft hyphens removed
- words hyphenated across a line break are re-joined ("informa-\\ntion")
- leftover U+FFFD replacement characters removed (parsing first tries to recover
  them from the PDF text layer, see parsing.docling_reader)
- whitespace collapsed; markdown table cells compacted ("| a     |" -> "| a |")
"""

import re
import unicodedata
from dataclasses import replace

from .parsing.types import Block, ParsedDocument, Section

_TRANSLATE = str.maketrans({
    # quotes
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"', "\u2033": '"',
    "\u00ab": '"', "\u00bb": '"',
    # dashes and minus
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2212": "-",
    "\u2014": " - ", "\u2015": " - ",
    # spaces
    "\u00a0": " ", "\u2007": " ", "\u202f": " ", "\t": " ",
    # invisible characters
    "\u200b": None, "\u200c": None, "\u200d": None, "\u2060": None, "\ufeff": None,
    "\u00ad": None,  # soft hyphen
})
_HYPHEN_BREAK = re.compile(r"(\w)-\n(?=[a-z])")  # "informa-\ntion" -> "information"
_REPLACEMENT = re.compile(r" *\ufffd+ *")
_SPACES = re.compile(r" {2,}")
_BLANK_LINES = re.compile(r"\n{3,}")
_TABLE_DIVIDER = re.compile(r"^:?-{3,}:?$")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_TRANSLATE)
    text = _HYPHEN_BREAK.sub(r"\1", text)
    text = _REPLACEMENT.sub(" ", text)
    lines = [
        _compact_table_row(ln) if ln.lstrip().startswith("|") else _SPACES.sub(" ", ln).strip()
        for ln in text.split("\n")
    ]
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def _compact_table_row(line: str) -> str:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    cells = ["---" if _TABLE_DIVIDER.match(c) else _SPACES.sub(" ", c) for c in cells]
    return "| " + " | ".join(cells) + " |"


def normalize_block(block: Block) -> Block:
    return replace(
        block,
        text=normalize_text(block.text),
        lead_in=normalize_text(block.lead_in) if block.lead_in else block.lead_in,
        items=[normalize_text(i) for i in block.items],
    )


def normalize_section(section: Section) -> Section:
    return Section(
        title=normalize_text(section.title),
        level=section.level,
        pages=section.pages,
        blocks=[b for b in (normalize_block(b) for b in section.blocks) if b.text],
        sections=[normalize_section(s) for s in section.sections],
    )


def normalize_document(parsed: ParsedDocument) -> ParsedDocument:
    """Return a normalized copy (idempotent: normalizing twice changes nothing)."""
    return replace(
        parsed,
        title=normalize_text(parsed.title),
        version_info=[normalize_text(v) for v in parsed.version_info],
        root=normalize_section(parsed.root),
    )
