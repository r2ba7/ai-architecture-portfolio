"""Hyperlinks -> clean plain-text links.

A PDF link annotation covers some visible text (its anchor). In the parsed text the
anchor is kept and the cleaned URL is appended in parentheses:
    "see our Privacy Policy." -> "see our Privacy Policy (https://stripe.com/privacy)."
- tracking parameters (utm_*, fbclid, gclid, ...) are removed from the URL;
- same-page anchors (internal jumps, "#section") keep just the text;
- when the anchor already is the URL ("www.stripe.com"), it's written once.
"""

import re
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

TRACKING_PARAMS = re.compile(
    r"^(utm_\w+|ref|ref_src|fbclid|gclid|dclid|msclkid|yclid|mc_cid|mc_eid|_hsenc|_hsmi|mkt_tok|igshid|si)$",
    re.IGNORECASE,
)
_TRAILING_PUNCT = ".,;:!?)"


@dataclass(frozen=True)
class PageLink:
    rect: tuple[float, float, float, float]  # top-left origin
    url: str | None  # cleaned; None for same-page anchors (text only)
    anchor: str  # visible text under the link


def clean_url(uri: str) -> str | None:
    """Strip tracking parameters; None for same-page anchors."""
    uri = uri.strip()
    if not uri or uri.startswith("#"):
        return None
    if uri.lower().startswith("mailto:"):
        return uri[7:].split("?")[0]
    parts = urlsplit(uri)
    params = parse_qsl(parts.query, keep_blank_values=True)
    query = [(k, v) for k, v in params if not TRACKING_PARAMS.match(k)]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


def _bare(url: str) -> str:
    """Comparable form: no scheme, no www., no trailing slash, lower case."""
    url = re.sub(r"^(https?://|mailto:)", "", url.strip().lower())
    return url.removeprefix("www.").rstrip("/")


def merge_adjacent(links: list[PageLink]) -> list[PageLink]:
    """A link wrapping onto the next line is several annotations with the same URL: join them."""
    merged: list[PageLink] = []
    for link in links:
        prev = merged[-1] if merged else None
        if prev and _next_line(prev, link) and prev.url == link.url and link.anchor:
            r = prev.rect
            q = link.rect
            rect = (min(r[0], q[0]), min(r[1], q[1]), max(r[2], q[2]), max(r[3], q[3]))
            merged[-1] = PageLink(rect, prev.url, f"{prev.anchor} {link.anchor}".strip())
        else:
            merged.append(link)
    return merged


def _next_line(prev: PageLink, link: PageLink) -> bool:
    """True if link starts on the line right below prev."""
    height = prev.rect[3] - prev.rect[1]
    dy = link.rect[1] - prev.rect[1]
    return height / 2 < dy <= 2 * height


def insert_links(text: str, links: list[PageLink]) -> str:
    """Append " (url)" after each link's anchor text, in reading order."""
    out, cursor = text, 0
    for link in links:
        anchor = link.anchor.strip().rstrip(_TRAILING_PUNCT).strip()
        if not link.url or not anchor or _bare(anchor) == _bare(link.url):
            continue
        pos = out.find(anchor, cursor)
        if pos < 0:
            pos = out.lower().find(anchor.lower(), cursor)
        if pos < 0:
            continue  # anchor text not found in this block (e.g. split differently): leave as is
        end = pos + len(anchor)
        addition = f" ({link.url})"
        if out[end : end + len(addition)] == addition:
            cursor = end + len(addition)
            continue
        out = out[:end] + addition + out[end:]
        cursor = end + len(addition)
    return out
