"""Check what ingestion stored, per live document.

- registry: version, status, chunk count
- storage: section tree summary and sample chunks from chunks.json
- limits: every embedded text (heading path + chunk) fits the 512-token window
- vector DB: chunk vectors == chunk count, one description vector, and vectors carry
  no text; a vector's chunk_id resolves to its chunk in storage
- text quality re-scan of every chunk: U+FFFD, invisible/odd characters, double spaces,
  padded table cells, version stamps ("Last modified ..."), icon glyphs, navigation-like
  runs (must all be zero); URLs and remaining non-ASCII characters are listed for review
- coverage: every text line of the original PDF (PyMuPDF) is looked up in what was
  stored (chunk texts + heading paths + title + version_info). Both sides are
  normalized (NFKC, lowercase, letters/digits only; the added "(https://...)" links
  are ignored). Every line not found is printed with its page, so a person can judge
  each one: noise (page labels, site menu/footer, ...) or lost content.

Run:  uv run python scripts/verify_ingestion.py [--samples 3] [--no-coverage]
"""

import argparse
import asyncio
import re
import sys
import unicodedata
from collections import Counter

import pymupdf
from qdrant_client import models

from ingestion import settings
from ingestion.chunking import embed_text
from ingestion.repository import Repository
from ingestion.storage import LocalStorage, get_json, version_prefix
from ingestion.tokens import SPECIAL_TOKENS, count_tokens
from ingestion.vector_store import QdrantVectorStore

# Must not occur in any chunk.
DEFECTS = {
    "U+FFFD": re.compile("\ufffd"),
    "invisible chars (nbsp, zero-width, BOM, soft hyphen)": re.compile(
        "[\u00a0\u200b-\u200d\u2060\ufeff\u00ad]"
    ),
    "ligatures": re.compile("[\ufb00-\ufb06]"),
    "smart quotes / dash variants": re.compile("[\u2018\u2019\u201c\u201d\u2010-\u2015\u2212]"),
    "icon glyphs (private use area)": re.compile("[\ue000-\uf8ff]"),
    "double spaces": re.compile(r"(?m)^(?!\|).*\S  +\S"),
    "padded table cells": re.compile(r"(?m)^\|.*   "),
    # a stamp line; a sentence mentioning the "Last updated" date is content
    "version stamp line (Last modified/updated ...)": re.compile(r"(?im)^last (modified|updated|revised)\b"),
    "hyphenated line break": re.compile("[a-z]-\n[a-z]"),
}
URL_RE = re.compile(r"https?://[^\s)]+")
ADDED_LINK_RE = re.compile(r"\s*\(https?://[^)\s]*\)")
NON_ALNUM_RE = re.compile(r"[\W_]+")


def comparable(text: str) -> str:
    """NFKC, lowercase, letters and digits only."""
    return NON_ALNUM_RE.sub("", unicodedata.normalize("NFKC", text).lower())


def pdf_lines(data: bytes) -> list[tuple[int, str]]:
    """(page, text) for every non-empty text line of the PDF."""
    out = []
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        for page in pdf:
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    text = " ".join("".join(s["text"] for s in line["spans"]).split())
                    if text:
                        out.append((page.number + 1, text))
    return out


def coverage(data: bytes, parsed: dict, chunks: list[dict]) -> tuple[int, list[tuple[int, str]]]:
    """(number of PDF lines checked, PDF lines not found in what was stored)."""
    stored = [ADDED_LINK_RE.sub("", c["text"]) for c in chunks]
    stored += [" ".join(c["heading_path"]) for c in chunks]
    stored += [parsed.get("title") or "", *parsed.get("version_info", [])]
    haystack = comparable(" ".join(stored))
    lines = [(p, t) for p, t in pdf_lines(data) if comparable(t)]
    return len(lines), [(p, t) for p, t in lines if comparable(t) not in haystack]


def nav_like_runs(text: str) -> int:
    """Runs of 3+ consecutive short lines without punctuation (menus), lists/tables excluded."""
    runs = streak = 0
    for line in text.splitlines():
        short = (
            bool(line) and len(line.split()) <= 4
            and not line.startswith(("-", "|")) and line[-1] not in ".:;,!?)"
        )
        streak = streak + 1 if short else 0
        runs += streak == 3
    return runs


def scan_text(chunks: list[dict]) -> tuple[bool, list[str]]:
    lines, ok = [], True
    for name, rx in DEFECTS.items():
        hits = [c for c in chunks if rx.search(c["text"])]
        if hits:
            ok = False
            m = rx.search(hits[0]["text"])
            example = hits[0]["text"][max(0, m.start() - 40) : m.end() + 40]
            lines.append(f"   FAIL {name}: {len(hits)} chunks, e.g. {example!r}")
    nav = sum(nav_like_runs(c["text"]) for c in chunks)
    if nav:
        ok = False
        lines.append(f"   FAIL navigation-like runs: {nav}")
    urls = [u for c in chunks for u in URL_RE.findall(c["text"])]
    non_ascii = Counter(ch for c in chunks for ch in c["text"] if ord(ch) > 127)
    lines.append(f"   info: {len(urls)} inline URLs ({len(set(urls))} distinct); "
                 f"non-ASCII chars: {dict(non_ascii) or 'none'}")
    return ok, lines


def doc_filter(document_id: str, version: int) -> models.Filter:
    return models.Filter(must=[
        models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
        models.FieldCondition(key="version", match=models.MatchValue(value=version)),
    ])


async def verify(samples: int, check_coverage: bool) -> bool:
    repo, storage, store = Repository(), LocalStorage(settings.STORAGE_DIR), QdrantVectorStore()
    await repo.open()
    all_ok = True
    try:
        for doc in await repo.list_documents():
            v = doc.current_version
            print(f"\n=== {doc.document_id}  v{doc.version} ({doc.status}), live v{v}, "
                  f"audience={doc.audience}, chunks={doc.chunk_count}")
            if v is None:
                continue
            data = await get_json(storage, f"{version_prefix(doc.document_id, v)}/chunks.json")
            chunks = {c["chunk_id"]: c for c in data["chunks"]}
            parents = data["parents"]

            print("tree:")
            for p in parents:
                label = "[root]" if p["level"] == 0 else f"L{p['level']}"
                print(f"   {'  ' * p['level']}{label} {p['title']}  ({len(p['chunk_ids'])} chunks)")

            sizes = [count_tokens(embed_text(c["heading_path"], c["text"])) + SPECIAL_TOKENS
                     for c in chunks.values()]
            fits = max(sizes) <= settings.EMBEDDING_MAX_TOKENS
            print(f"tokens with heading path + [CLS]/[SEP]: max {max(sizes)}, "
                  f"min {min(sizes)}, limit {settings.EMBEDDING_MAX_TOKENS} -> {'OK' if fits else 'FAIL'}")

            n_vec = await store.count(doc.document_id, v)
            n_desc = (await store.client.count(
                settings.DESCRIPTIONS_COLLECTION, count_filter=doc_filter(doc.document_id, v), exact=True
            )).count
            counts_ok = n_vec == len(chunks) == doc.chunk_count and n_desc == 1
            print(f"vectors: {n_vec} chunk vectors / {len(chunks)} chunks in storage, "
                  f"{n_desc} description vector -> {'OK' if counts_ok else 'FAIL'}")

            # Take vectors from the DB and resolve their chunk_ids in storage.
            points, _ = await store.client.scroll(
                settings.CHUNKS_COLLECTION, scroll_filter=doc_filter(doc.document_id, v),
                limit=samples, with_payload=True,
            )
            resolved_ok = True
            for pt in points:
                chunk = chunks.get(str(pt.id))
                text_in_payload = any(k in pt.payload for k in ("text", "heading_path"))
                resolved_ok &= chunk is not None and not text_in_payload
                print(f"   vector {pt.id} payload={pt.payload}")
                if chunk:
                    print(f"     -> {' > '.join(chunk['heading_path'])}  p{chunk['pages']}  "
                          f"{chunk['token_count']} tokens  [{chunk['kind']}]")
                    print(f"        {chunk['text'][:160].replace(chr(10), ' / ')}...")
                else:
                    print("     -> NOT FOUND in storage")
            print(f"chunk_id resolution -> {'OK' if resolved_ok else 'FAIL'}")

            text_ok, report = scan_text(list(chunks.values()))
            print(f"text re-scan -> {'OK' if text_ok else 'FAIL'}")
            print("\n".join(report))

            if check_coverage:
                prefix = version_prefix(doc.document_id, v)
                parsed = await get_json(storage, f"{prefix}/parsed.json")
                total, missing = coverage(
                    await storage.get(f"{prefix}/original.pdf"), parsed, list(chunks.values())
                )
                print(f"coverage: {total - len(missing)}/{total} PDF lines found in stored content; "
                      f"{len(missing)} not found (judge each: noise or lost content):")
                for page, text in missing:
                    print(f"   p{page}: {text}")
            all_ok &= fits and counts_ok and resolved_ok and text_ok
    finally:
        await repo.close()
    print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--no-coverage", action="store_true", help="skip the PDF line coverage check")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.platform == "win32":  # psycopg async needs the selector loop on Windows
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    ok = asyncio.run(verify(args.samples, not args.no_coverage))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
