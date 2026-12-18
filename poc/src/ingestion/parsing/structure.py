"""Structure pass: noise removal, heading levels and the section tree.

Content-first: only the document's structure is kept - title, sections, subsections,
paragraphs, lists, tables. What an element is decides (Docling's layout labels, see
docling_reader.KEEP_LABELS), never where it sits on the page: nothing is cropped by
page geometry. Link-only items (navigation) are removed only OUTSIDE the content area:
before the document title and in the trailing site footer. Inside a section a link
list (e.g. References) is content and keeps its plain-text links.

Nothing is hard-coded per document. Heading levels are inferred for each PDF, using
the first signal that works:
  1. PDF bookmarks (outline): their levels are used directly.
  2. Font statistics: body size = the size covering the most characters; heading
     candidates are short standalone lines larger than body, or bold at body size;
     distinct heading sizes ranked largest -> smallest become L1, L2, ...
  3. Numbering (7., 7.2, 7.2.1) adds depth within a font size.
A single top-level heading on the first page (the only top-level bookmark, or the
largest font used once) is the document title (the tree root).

Optional, OFF by default (settings.USE_STRUCT_TAGS): tagged-PDF heading tags (H1-H6)
as the first signal (levels_from_tags). Disabled because the authors' tags gave worse
parents on the sample documents (e.g. a "Note" H2 swallowing 12 sections).
"""

import re
import unicodedata
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from .. import settings
from .docling_reader import HEADING_LABELS, RawItem
from .pdf_signals import Bookmark, PdfSignals, normalize
from .types import Block, ParsedDocument, Section

if TYPE_CHECKING:  # struct_tags imports pypdfium2; load it only when tags are enabled
    from .struct_tags import HeadingTag

NUMBERING_RE = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s+\S")
TERMINAL_PUNCT = tuple('.!?:;)"\u201d\u2019')
LINK_LIST_SHARE = 0.9  # an item this much inside hyperlinks is link-only
FOOTER_MIN_ITEMS = 5  # a trailing run of this many link-only items can be a site footer
# A standalone "Last updated: ..." / "Last modified ...: <commit message>" line is version
# metadata, not content: it moves to version_info.
VERSION_STAMP_RE = re.compile(
    r"^(last\s+(updated|modified|revised|reviewed)|effective\s+(date|from|as\s+of))\b", re.IGNORECASE
)
INLINE_URL_RE = re.compile(r"\s*\(https?://[^)\s]*\)")
# A taxonomy label ("Tags:", "Categories:") whose values are only links is page metadata.
TAXONOMY_LABEL_RE = re.compile(r"^(tags?|categories|category|labels?|keywords|topics)\s*:$", re.IGNORECASE)
TAG_MIN_MATCHED = 0.6  # share of heading tags that must map to items for tags to be used
NON_ALNUM_RE = re.compile(r"[\W_]+")


def build_document(
    items: list[RawItem],
    signals: PdfSignals,
    file_name: str,
    dropped_by_label: dict[str, int] | None = None,
    heading_tags: "list[HeadingTag] | None" = None,
) -> ParsedDocument:
    body = signals.body_size()
    repair = {
        "replacement_chars_repaired": sum(it.fffd_repaired for it in items),
        "replacement_chars_unrepaired": sum(it.fffd_unrepaired for it in items),
    }
    items, removed, stamps = remove_noise(items)
    removed = {**(dropped_by_label or {}), **removed}
    items = merge_fragments(items)

    tagged = levels_from_tags(items, heading_tags or [])
    bookmarks = signals.bookmarks()
    if tagged is not None:
        items, levels, title_idx, level_stats = tagged
        source = "tags"
    elif bookmarks:
        levels, title_idx, level_stats = levels_from_bookmarks(items, bookmarks, body)
        source = "bookmarks"
    else:
        levels, title_idx, level_stats = levels_from_fonts(items, body)
        source = "fonts"
    if heading_tags and tagged is None:
        level_stats["heading_tags_rejected"] = len(heading_tags)

    if title_idx is not None:
        title = items[title_idx].text
        removed["navigation_before_title"] = _drop_links_before_title(items, title_idx, levels)
    else:
        title = signals.metadata_title() or Path(file_name).stem.replace("-", " ").replace("_", " ").title()

    root = build_tree(items, levels, title_idx, title)
    prune_empty(root)
    return ParsedDocument(
        title=title,
        file_name=file_name,
        page_count=signals.page_count,
        heading_source=source,
        version_info=_merge_version_info(stamps, signals.version_info()),
        root=root,
        stats={"body_font_size": body, "removed_items": removed, **repair, **level_stats},
    )


# --- noise ---------------------------------------------------------------------
def remove_noise(items: list[RawItem]) -> tuple[list[RawItem], dict[str, int], list[str]]:
    """Drop non-content items. Returns (kept items, counts per reason, version stamps).

    Items with non-structural labels (page headers/footers, pictures, ...) never get
    here: docling_reader drops them by label. What's left is checked for:
      - icon chrome: web UI controls drawn with icon fonts ("View page source - Edit this page");
      - taxonomy links: a "Tags:" / "Categories:" label followed only by link items;
      - version stamps: "Last updated: ..." / "Last modified ...: <commit>" -> version_info;
      - the trailing site footer (see trailing_footer).
    """
    kept, removed, stamps = [], Counter(), []
    taxonomy = taxonomy_mask(items)
    for it, is_taxonomy in zip(items, taxonomy):
        if is_taxonomy:
            removed["taxonomy_links"] += 1
        elif it.has_icons and it.label not in HEADING_LABELS:
            removed["icon_chrome"] += 1
        elif _is_version_stamp(it):
            removed["version_stamp"] += 1  # kept as metadata, not as content
            stamps.append(INLINE_URL_RE.sub("", it.text).strip())
        else:
            kept.append(it)
    start = trailing_footer(kept)
    if start is not None:
        removed["site_footer"] = len(kept) - start
        kept = kept[:start]
    return kept, dict(removed), stamps


def _is_version_stamp(it: RawItem) -> bool:
    return (
        it.label not in HEADING_LABELS | {"table"}
        and len(it.text.split()) <= 30
        and VERSION_STAMP_RE.match(it.text) is not None
    )


def _merge_version_info(stamps: list[str], found: list[str]) -> list[str]:
    """Stamps removed from the text first, then other version hints from the text layer."""
    out = list(stamps)
    for v in found:
        if not any(normalize(v)[:20] in normalize(o) or normalize(o)[:20] in normalize(v) for o in out):
            out.append(v)
    return out


def taxonomy_mask(items: list[RawItem]) -> list[bool]:
    """Flag a "Tags:"-style label and the link-only items right after it. A label
    followed by anything else (real text) is kept, and so is that text."""
    mask = [False] * len(items)
    for i, it in enumerate(items):
        if not TAXONOMY_LABEL_RE.match(it.text.strip()):
            continue
        j = i + 1
        while j < len(items) and _link_only(items[j]) and items[j].label not in {"table"}:
            j += 1
        if j > i + 1:
            for k in range(i, j):
                mask[k] = True
    return mask


def _link_only(it: RawItem) -> bool:
    return it.link_share >= LINK_LIST_SHARE


def navigation_mask(items: list[RawItem]) -> list[bool]:
    """Flag link-only items and the short items between them (a menu's own current entry,
    which isn't a link). Used only to find the site footer, never inside the content."""
    nav = [_link_only(it) for it in items]
    changed = True
    while changed:
        changed = False
        for i, it in enumerate(items):
            if nav[i]:
                continue
            before = i > 0 and nav[i - 1]
            after = i + 1 < len(items) and nav[i + 1]
            short = len(it.text.split()) <= 8 and it.label != "table"
            if (before and after and (short or it.link_share >= 0.5)) or (
                (before or after) and it.link_share >= 0.5
            ):
                nav[i] = changed = True
    return nav


def trailing_footer(items: list[RawItem]) -> int | None:
    """Index where the site footer starts (web pages printed to PDF), or None.

    The footer is the end of the document after the last section's content: a run of
    FOOTER_MIN_ITEMS+ navigation items, with no real (non-link) heading after it,
    running to the end. A link list that belongs to a section is not a footer: it is
    kept when a real heading or a lead-in ending with ":" introduces it, or when it
    is a single list (only list items), e.g. a References section.
    """
    nav = navigation_mask(items)
    start, run = None, 0
    for i, flag in enumerate(nav):
        run = run + 1 if flag else 0
        if run == FOOTER_MIN_ITEMS:
            start = i - FOOTER_MIN_ITEMS + 1
    if start is None:
        return None
    tail = items[start:]
    if any(it.label in HEADING_LABELS and not nav[start + k] for k, it in enumerate(tail)):
        return None
    prev = items[start - 1] if start else None
    introduced = prev is not None and (prev.label in HEADING_LABELS or prev.text.endswith(":"))
    if introduced or all(it.label == "list_item" for it in tail):
        return None
    return start


def merge_fragments(items: list[RawItem]) -> list[RawItem]:
    """Join a paragraph/list item split across a page or column break.

    The fragment is recognised by the previous item lacking terminal punctuation
    and the next one starting in lower case (or with an opening parenthesis).
    """
    out: list[RawItem] = []
    for it in items:
        prev = out[-1] if out else None
        if prev is not None and _continues(prev, it):
            prev.text = f"{prev.text} {it.text}"
            prev.pages += [p for p in it.pages if p not in prev.pages]
            continue
        out.append(it)
    return out


def _continues(prev: RawItem, it: RawItem) -> bool:
    if prev.label != it.label or it.label not in {"text", "paragraph", "list_item"}:
        return False
    starts_lower = it.text[:1].islower() or it.text[:1] == "("
    return starts_lower and not prev.text.endswith(TERMINAL_PUNCT)


# --- headings ------------------------------------------------------------------
def is_heading_candidate(it: RawItem, body: float) -> bool:
    words = len(it.text.split())
    if not words or it.text.endswith(":") or it.label in {"list_item", "table"}:
        return False  # "Examples include:" is a lead-in, not a heading
    if it.label in HEADING_LABELS:
        return words <= 2 * settings.HEADING_MAX_WORDS
    tol = settings.FONT_SIZE_TOLERANCE
    styled = it.size > body + tol or (it.bold and abs(it.size - body) <= tol)
    return styled and words <= settings.HEADING_MAX_WORDS and not it.text.endswith((".", ",", ";"))


def numbering_depth(text: str) -> int:
    m = NUMBERING_RE.match(text)
    return len(m.group(1).split(".")) if m else 1


def levels_from_fonts(items: list[RawItem], body: float) -> tuple[dict[int, int], int | None, dict]:
    tol = settings.FONT_SIZE_TOLERANCE
    cands = [i for i, it in enumerate(items) if is_heading_candidate(it, body)]

    # Distinct heading sizes above body, largest first; sizes within tolerance merge.
    clusters: list[float] = []
    for size in sorted({items[i].size for i in cands if items[i].size > body + tol}, reverse=True):
        if not clusters or clusters[-1] - size > tol:
            clusters.append(size)

    def size_rank(it: RawItem) -> int:
        for r, c in enumerate(clusters):
            if abs(it.size - c) <= tol or it.size > c:
                return r
        return len(clusters)  # bold (or Docling-labelled) heading at body size: lowest rank

    ranks = {i: size_rank(items[i]) for i in cands}

    # Document title: the largest heading size used exactly once, on page 1.
    title_idx = None
    top = [i for i in cands if ranks[i] == 0]
    if clusters and len(top) == 1 and items[top[0]].pages[0] == 1:
        title_idx = top[0]
        del ranks[title_idx]

    # (font rank, numbering depth) -> dense levels 1..n
    keys = {i: (r, numbering_depth(items[i].text)) for i, r in ranks.items()}
    dense = {k: n + 1 for n, k in enumerate(sorted(set(keys.values())))}
    levels = {i: dense[k] for i, k in keys.items()}
    stats = {
        "heading_font_sizes": clusters,
        "level_keys": {f"L{v}": f"size_rank={k[0]}, numbering_depth={k[1]}" for k, v in dense.items()},
    }
    return levels, title_idx, stats


def comparable(text: str) -> str:
    """NFKC, lowercase, letters and digits only (tag text has no reliable spaces)."""
    return NON_ALNUM_RE.sub("", unicodedata.normalize("NFKC", text).lower())


def levels_from_tags(
    items: list[RawItem], tags: "list[HeadingTag]"
) -> tuple[list[RawItem], dict[int, int], int | None, dict] | None:
    """Heading levels from the PDF's own H1-H6 tags; None if they can't be used.

    Each tag is matched to an item by its text (same page +-1). An item that Docling
    merged from several consecutive heading tags ("Standard" H2 + "Data Classification
    Definitions" H3) is split back into one item per tag. Items Docling calls headings
    that the tags don't list stay text (the author didn't tag them as headings).
    """
    if not tags:
        return None
    keys = [comparable(t.text) for t in tags]
    used = [False] * len(tags)
    out: list[RawItem] = []
    tag_level: dict[int, int] = {}
    for it in items:
        match = None
        if it.label not in {"list_item", "table"}:
            match = _match_tags(it, tags, keys, used)
        if not match:
            out.append(it)
            continue
        parts = _split_text(it.text, [len(keys[j]) for j in match]) if len(match) > 1 else [it.text]
        for j, part in zip(match, parts):
            used[j] = True
            tag_level[len(out)] = tags[j].level
            pages = list(it.pages) if len(match) == 1 else [tags[j].page]
            out.append(replace(it, text=part, label="section_header", pages=pages))

    matched = sum(used)
    if matched < TAG_MIN_MATCHED * len(tags) or len(set(tag_level.values())) < 2:
        return None

    # Title: the single heading at the top tag level, if it comes first.
    title_idx = None
    top = min(tag_level.values())
    top_items = [i for i, lv in tag_level.items() if lv == top]
    if len(top_items) == 1 and top_items[0] == min(tag_level):
        title_idx = top_items[0]
        del tag_level[title_idx]

    # (tag level, numbering depth) -> dense levels 1..n, so H1, H2, H4 -> 1, 2, 3
    ranks = {i: (lv, numbering_depth(out[i].text)) for i, lv in tag_level.items()}
    dense = {k: n + 1 for n, k in enumerate(sorted(set(ranks.values())))}
    levels = {i: dense[k] for i, k in ranks.items()}
    demoted = sum(1 for i, it in enumerate(out) if it.label in HEADING_LABELS and i not in levels
                  and i != title_idx)
    stats = {
        "heading_tags": len(tags),
        "heading_tags_matched": matched,
        "level_keys": {f"L{v}": f"H{k[0]}, numbering_depth={k[1]}" for k, v in dense.items()},
        "docling_headings_not_tagged": demoted,
    }
    return out, levels, title_idx, stats


def _match_tags(it: RawItem, tags: "list[HeadingTag]", keys: list[str], used: list[bool]) -> list[int] | None:
    text = comparable(it.text)
    if not text or len(text) > 400:
        return None
    near = [j for j in range(len(tags)) if not used[j] and keys[j]
            and any(abs(tags[j].page - p) <= 1 for p in it.pages)]
    for j in near:
        if keys[j] == text:
            return [j]
    # One item made of consecutive tags, in tag order.
    for j in near:
        if len(keys[j]) >= 3 and text.startswith(keys[j]):
            seq, rest, k = [j], text[len(keys[j]):], j + 1
            while rest and k < len(tags) and not used[k] and keys[k] and rest.startswith(keys[k]):
                seq.append(k)
                rest = rest[len(keys[k]):]
                k += 1
            if not rest:
                return seq
    return None


def _split_text(text: str, sizes: list[int]) -> list[str]:
    """Split text into parts holding `sizes` comparable characters each."""
    parts, pos = [], 0
    for n in sizes[:-1]:
        seen, k = 0, pos
        while k < len(text) and seen < n:
            seen += len(comparable(text[k]))
            k += 1
        parts.append(text[pos:k].strip())
        pos = k
    parts.append(text[pos:].strip())
    return parts


def levels_from_bookmarks(
    items: list[RawItem], bookmarks: list[Bookmark], body: float
) -> tuple[dict[int, int], int | None, dict]:
    # A single top-level bookmark is the document itself: its children become L1.
    top_level = [b for b in bookmarks if b.level == 1]
    title_bm = top_level[0] if len(top_level) == 1 else None
    shift = 1 if title_bm else 0

    levels: dict[int, int] = {}
    title_idx = None
    next_bm, current_level, unmatched_headings = 0, 0, 0
    for i, it in enumerate(items):
        if it.label in {"list_item", "table"}:
            continue
        # Bookmarks are in reading order: look a few entries ahead for this item.
        match = None
        for j in range(next_bm, min(next_bm + 4, len(bookmarks))):
            bm = bookmarks[j]
            if abs(bm.page - it.pages[0]) <= 1 and _same_heading(bm.title, it.text):
                match = j
                break
        if match is not None:
            bm = bookmarks[match]
            next_bm = match + 1
            if bm is title_bm:
                title_idx = i
                continue
            current_level = max(1, bm.level - shift)
            levels[i] = current_level
        elif is_heading_candidate(it, body) and it.label in HEADING_LABELS:
            # A heading the outline doesn't list: nest it under the current bookmark.
            levels[i] = current_level + 1
            unmatched_headings += 1
    stats = {
        "bookmarks": len(bookmarks),
        "bookmarks_matched": len(levels) - unmatched_headings + (1 if title_idx is not None else 0),
        "headings_not_in_bookmarks": unmatched_headings,
    }
    return levels, title_idx, stats


def _same_heading(a: str, b: str) -> bool:
    na, nb = normalize(a), normalize(b)
    if na == nb:
        return True
    shorter = min(na, nb, key=len)
    return len(shorter) >= 5 and (na.startswith(nb) or nb.startswith(na))


def _drop_links_before_title(items: list[RawItem], title_idx: int, levels: dict[int, int]) -> int:
    """Remove link-only items before the title in reading order (site banner,
    breadcrumbs, page labels); return how many. Other items there are kept."""
    drop = [i for i in range(title_idx) if _link_only(items[i])]
    for i in drop:
        items[i].label = "dropped"
        levels.pop(i, None)
    return len(drop)


# --- tree ----------------------------------------------------------------------
def build_tree(items: list[RawItem], levels: dict[int, int], title_idx: int | None, title: str) -> Section:
    root = Section(title=title, level=0, pages=[items[title_idx].pages[0]] if title_idx is not None else [])
    stack = [root]
    open_list: Block | None = None  # list being collected
    open_list_key: str | None = None

    for i, it in enumerate(items):
        if i == title_idx or it.label == "dropped":
            continue
        section = stack[-1]
        if i in levels:
            open_list = None
            while stack[-1].level >= levels[i]:
                stack.pop()
            node = Section(title=it.text, level=levels[i], pages=list(it.pages))
            stack[-1].sections.append(node)
            stack.append(node)
            continue

        if it.label == "list_item":
            if open_list is None or (it.list_key != open_list_key and section.blocks[-1] is not open_list):
                lead_in = None
                # A paragraph ending with ":" right before the list introduces it.
                last = section.blocks[-1] if section.blocks else None
                if last and last.kind == "paragraph" and last.text.endswith(":"):
                    lead_in = section.blocks.pop().text
                open_list = Block(kind="list", text="", pages=[], lead_in=lead_in)
                section.blocks.append(open_list)
            open_list_key = it.list_key
            open_list.items.append(f"{it.marker} {it.text}")
            _add_pages(open_list, it.pages)
            open_list.text = "\n".join(([open_list.lead_in] if open_list.lead_in else []) + open_list.items)
        else:
            open_list = None
            if it.label == "table":
                block = Block(
                    kind="table", text="\n".join(it.table_rows), pages=list(it.pages), items=it.table_rows
                )
            else:
                block = Block(kind="paragraph", text=it.text, pages=list(it.pages))
            section.blocks.append(block)
        _add_pages(section, it.pages)
    return root


def _dangling_label(block: Block) -> bool:
    return block.kind == "paragraph" and block.text.endswith(":") and len(block.text.split()) <= 4


def _add_pages(node: Section | Block, pages: list[int]) -> None:
    node.pages += [p for p in pages if p not in node.pages]


def prune_empty(node: Section) -> bool:
    """Drop sections with no content anywhere below them. Returns True if node is empty.

    A short label ending in ":" with nothing after it (e.g. "Tags:" whose values were
    navigation links) is dropped first.
    """
    while node.blocks and _dangling_label(node.blocks[-1]):
        node.blocks.pop()
    node.sections = [s for s in node.sections if not prune_empty(s)]
    return not node.blocks and not node.sections
