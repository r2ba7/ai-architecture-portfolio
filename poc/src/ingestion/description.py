"""Document description, written by the LLM from a compact document map.

The LLM never sees the whole PDF. It gets:
  - the title and file name,
  - the full heading tree (headings only, all levels),
  - the first ~500 tokens of body text (the introduction).
"""

import re

from . import settings
from .clients import GatewayClient
from .parsing import ParsedDocument
from .tokens import truncate

SYSTEM_PROMPT = (
    "You write short catalogue descriptions of company documents. The descriptions are "
    "used to decide which document can answer an employee's or customer's question."
)

USER_PROMPT = """Write a description of this document in 2 to 4 sentences: what it is, who it \
applies to, and the main topics it covers. Use only the information in the document map. \
Plain prose: no lists, no headings, no preamble.

<document_map>
{document_map}
</document_map>"""


def document_map(parsed: ParsedDocument) -> str:
    outline = "\n".join(
        f"{'  ' * (h['level'] - 1)}- {h['title']}" for h in parsed.outline()
    )
    body = "\n\n".join(
        block.text for section, _ in parsed.root.walk() for block in section.blocks
    )
    intro = truncate(body, settings.DESCRIPTION_INTRO_TOKENS)
    return (
        f"Title: {parsed.title}\n"
        f"File name: {parsed.file_name}\n"
        f"Pages: {parsed.page_count}\n\n"
        f"Headings:\n{outline or '(none)'}\n\n"
        f"Beginning of the text:\n{intro}"
    )


async def generate_description(gateway: GatewayClient, parsed: ParsedDocument) -> tuple[str, str]:
    """Return (description, LLM provider that wrote it)."""
    prompt = USER_PROMPT.format(document_map=document_map(parsed))
    text, provider = await gateway.complete(
        SYSTEM_PROMPT, prompt, max_tokens=settings.DESCRIPTION_MAX_OUTPUT_TOKENS
    )
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        raise RuntimeError("The LLM returned an empty description")
    return text, provider
