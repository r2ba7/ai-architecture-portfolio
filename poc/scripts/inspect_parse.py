"""Print the parsed heading tree of PDFs, to check the parser's output by eye.

Run:  uv run python scripts/inspect_parse.py                 (all PDFs in src/data/docs)
      uv run python scripts/inspect_parse.py path/to/file.pdf --blocks
"""

import argparse
import json
import sys
from pathlib import Path

from ingestion.parsing import ParsedDocument, parse_pdf

DOCS_DIR = Path(__file__).resolve().parents[1] / "src" / "data" / "docs"


def print_tree(doc: ParsedDocument, show_blocks: bool) -> None:
    print(f"\n=== {doc.file_name}: {doc.title!r}")
    print(f"pages={doc.page_count}  headings from: {doc.heading_source}  version info: {doc.version_info}")
    print("stats:", json.dumps(doc.stats))
    for section, _ in doc.root.walk():
        indent = "  " * section.level
        words = sum(len(b.text.split()) for b in section.blocks)
        label = "[root]" if section.level == 0 else f"L{section.level}"
        print(f"{indent}{label} {section.title}  "
              f"(p{section.pages[:1]}, {len(section.blocks)} blocks, {words} words)")
        if show_blocks:
            for b in section.blocks:
                preview = b.text.replace("\n", " | ")[:110]
                print(f"{indent}    - {b.kind} p{b.pages}: {preview}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pdfs", nargs="*", type=Path)
    parser.add_argument("--blocks", action="store_true", help="also print the content blocks")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    for path in args.pdfs or sorted(DOCS_DIR.glob("*.pdf")):
        print_tree(parse_pdf(path.read_bytes(), path.name), args.blocks)


if __name__ == "__main__":
    main()
