"""Document description, written by the LLM from a compact document map.

The LLM never sees the whole PDF. It gets:
  - the title and file name,
  - the full heading tree (headings only, all levels),
  - the first ~500 tokens of body text (the introduction).
"""

import re
import time
from datetime import UTC, datetime

from prompt_tracking.prompt import Prompt

from . import settings
from .clients import GatewayClient
from .parsing import ParsedDocument
from .schemas import LLMCallOut
from .tokens import truncate

DOCUMENT_MAP = (
    "Title: {title}\nFile name: {file_name}\nPages: {pages}\n\nHeadings:\n{headings}\n\n"
    "Beginning of the text:\n{intro}")

DESCRIBE = Prompt(
    id="ingestion.document.describe", purpose="Describe an uploaded document, for the admin to review",
    system="You write short catalogue descriptions of company documents. The descriptions are "
           "used to decide which document can answer an employee's or customer's question.",
    user="""Write a description of this document in 2 to 4 sentences: what it is, who it \
applies to, and the main topics it covers. Use only the information in the document map. \
Plain prose: no lists, no headings, no preamble.

<document_map>
{document_map}
</document_map>""",
    texts={"document_map": DOCUMENT_MAP})


def document_map(parsed: ParsedDocument) -> str:
    outline = "\n".join(
        f"{'  ' * (h['level'] - 1)}- {h['title']}" for h in parsed.outline()
    )
    body = "\n\n".join(
        block.text for section, _ in parsed.root.walk() for block in section.blocks
    )
    intro = truncate(body, settings.DESCRIPTION_INTRO_TOKENS)
    return DOCUMENT_MAP.format(
        title=parsed.title, file_name=parsed.file_name, pages=parsed.page_count,
        headings=outline or "(none)", intro=intro)


async def generate_description(gateway: GatewayClient, parsed: ParsedDocument) -> tuple[str, LLMCallOut]:
    """Return (description, the LLM call that wrote it)."""
    user = DESCRIBE.user.format(document_map=document_map(parsed))
    started_at, start = datetime.now(UTC), time.perf_counter()
    text, usage = await gateway.complete(
        DESCRIBE.system, user, max_tokens=settings.DESCRIPTION_MAX_OUTPUT_TOKENS
    )
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        raise RuntimeError("The LLM returned an empty description")
    return text, LLMCallOut(
        started_at=started_at, duration_ms=round((time.perf_counter() - start) * 1000),
        prompt_id=DESCRIBE.id, prompt_fingerprint=DESCRIBE.fingerprint, **usage)
