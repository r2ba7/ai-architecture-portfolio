"""Records the LLM calls that are not part of an answer: summaries and document descriptions."""

import logging
from typing import Any

from . import logs
from .db import pool
from .langfuse import langfuse
from .metrics import count_llm_calls
from .versions import add_versions

log = logging.getLogger("uvicorn.error")


async def record(reason: str, steps: list[dict[str, Any]], started_at: str) -> None:
    """In the database and in Langfuse. Never raises: the work itself is already done.

    steps: as in the trace of an answer, see chat/trace.py."""
    calls = [s for s in steps if s["llm"]]
    if not calls:
        return
    add_versions([s["llm"] for s in calls])
    count_llm_calls(calls)
    try:
        async with pool.connection() as conn:
            await logs.save_background(conn, reason, calls)
    except Exception:
        log.exception("The LLM calls of %s could not be saved", reason)
    langfuse.send_background(reason, calls, started_at)
