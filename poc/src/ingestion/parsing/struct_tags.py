"""Heading tags (H1-H6) from a tagged PDF's structure tree.

A tagged PDF says, for every piece of text, what it is: H1..H6, P, L, Table, ...
That is the author's own structure, so it is the first signal for heading levels.

The tree is walked with PyMuPDF (exact page of every marked-content reference),
and the text of each (page, MCID) comes from pdfium, which exposes the marked-content
ID of every text object. Returns nothing for untagged PDFs.
"""

import ctypes
import re
from dataclasses import dataclass

import pymupdf
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

HEADING_TAG_RE = re.compile(r"^H([1-6])$")
REF_RE = re.compile(r"(\d+) 0 R")
MAX_NODES = 50_000  # guard against malformed (cyclic) trees


@dataclass(frozen=True)
class HeadingTag:
    level: int  # 1..6 as tagged (H1..H6)
    text: str
    page: int  # 1-based, first page of the heading


def read_heading_tags(data: bytes) -> list[HeadingTag]:
    doc = pymupdf.open(stream=data, filetype="pdf")
    try:
        refs = _heading_refs(doc)
        if not refs:
            return []
        texts = _mcid_texts(data, {p for _, marks in refs for p, _ in marks})
    finally:
        doc.close()
    out = []
    for level, marks in refs:
        text = " ".join("".join(texts.get(m, "") for m in marks).split())
        if text:
            out.append(HeadingTag(level, text, marks[0][0] + 1))
    return out


# --- structure tree (PyMuPDF) ---------------------------------------------------
def _heading_refs(doc: pymupdf.Document) -> list[tuple[int, list[tuple[int, int]]]]:
    """(level, [(page index, mcid), ...]) for every H1..H6 element, in document order."""
    root_ref = doc.xref_get_key(doc.pdf_catalog(), "StructTreeRoot")
    if root_ref[0] != "xref":
        return []
    root = int(root_ref[1].split()[0])
    page_of = {page.xref: page.number for page in doc}
    role_map = _role_map(doc, root)
    out: list[tuple[int, list[tuple[int, int]]]] = []
    seen: set[int] = set()

    def element_type(xref: int) -> str:
        kind, value = doc.xref_get_key(xref, "S")
        name = value.lstrip("/") if kind == "name" else ""
        for _ in range(5):  # custom tags map to standard ones, possibly in a chain
            if name in role_map:
                name = role_map[name]
        return name

    def page_index(xref: int, inherited: int | None) -> int | None:
        kind, value = doc.xref_get_key(xref, "Pg")
        return page_of.get(int(value.split()[0]), inherited) if kind == "xref" else inherited

    def collect(xref: int, page: int | None, marks: list[tuple[int, int]] | None) -> None:
        if xref in seen or len(seen) > MAX_NODES:
            return
        seen.add(xref)
        page = page_index(xref, page)
        if marks is None:
            m = HEADING_TAG_RE.match(element_type(xref))
            if m:
                own: list[tuple[int, int]] = []
                kids(xref, page, own)
                if own:
                    out.append((int(m.group(1)), own))
                return
        kids(xref, page, marks)

    def kids(xref: int, page: int | None, marks: list[tuple[int, int]] | None) -> None:
        kind, value = doc.xref_get_key(xref, "K")
        if kind == "int":
            if marks is not None and page is not None:
                marks.append((page, int(value)))
        elif kind == "xref":
            kid(int(value.split()[0]), page, marks)
        elif kind == "array":
            # Items: MCIDs (ints), references (n 0 R) and inline MCR dicts << ... >>.
            for token in re.finditer(r"<<.*?>>|\d+ 0 R|\d+", value[1:-1], re.DOTALL):
                t = token.group(0)
                if t.startswith("<<"):
                    mcid = re.search(r"/MCID\s+(\d+)", t)
                    pg = re.search(r"/Pg\s+(\d+) 0 R", t)
                    p = page_of.get(int(pg.group(1)), page) if pg else page
                    if mcid and marks is not None and p is not None:
                        marks.append((p, int(mcid.group(1))))
                elif t.endswith("R"):
                    kid(int(t.split()[0]), page, marks)
                elif marks is not None and page is not None:
                    marks.append((page, int(t)))
        elif kind == "dict":
            mcid = re.search(r"/MCID\s+(\d+)", value)
            if mcid and marks is not None and page is not None:
                marks.append((page, int(mcid.group(1))))

    def kid(xref: int, page: int | None, marks: list[tuple[int, int]] | None) -> None:
        kind, value = doc.xref_get_key(xref, "Type")
        if value == "/MCR":
            p = page_index(xref, page)
            kind, mcid = doc.xref_get_key(xref, "MCID")
            if kind == "int" and marks is not None and p is not None:
                marks.append((p, int(mcid)))
        elif value != "/OBJR":  # object references (links, annotations) carry no text
            collect(xref, page, marks)

    collect(root, None, None)
    return out


def _role_map(doc: pymupdf.Document, root: int) -> dict[str, str]:
    kind, value = doc.xref_get_key(root, "RoleMap")
    if kind == "xref":
        value = doc.xref_object(int(value.split()[0]))
    elif kind != "dict":
        return {}
    return dict(re.findall(r"/([^\s/<>\[\]()]+)\s*/([^\s/<>\[\]()]+)", value))


# --- text per marked-content ID (pdfium) -----------------------------------------
def _mcid_texts(data: bytes, pages: set[int]) -> dict[tuple[int, int], str]:
    out: dict[tuple[int, int], str] = {}
    pdf = pdfium.PdfDocument(data)
    try:
        for index in sorted(pages):
            if not 0 <= index < len(pdf):
                continue
            page = pdf[index]
            textpage = page.get_textpage()
            for k in range(pdfium_c.FPDFPage_CountObjects(page.raw)):
                obj = pdfium_c.FPDFPage_GetObject(page.raw, k)
                if pdfium_c.FPDFPageObj_GetType(obj) != pdfium_c.FPDF_PAGEOBJ_TEXT:
                    continue
                mcid = pdfium_c.FPDFPageObj_GetMarkedContentID(obj)
                if mcid < 0:
                    continue
                key = (index, mcid)
                out[key] = out.get(key, "") + _object_text(obj, textpage)
            textpage.close()
            page.close()
    finally:
        pdf.close()
    return out


def _object_text(obj, textpage) -> str:
    size = pdfium_c.FPDFTextObj_GetText(obj, textpage.raw, None, 0)  # bytes, incl. terminator
    if size <= 2:
        return ""
    buf = ctypes.create_string_buffer(size)
    pdfium_c.FPDFTextObj_GetText(obj, textpage.raw, ctypes.cast(buf, ctypes.POINTER(ctypes.c_ushort)), size)
    return buf.raw[: size - 2].decode("utf-16-le", errors="ignore")
