"""What the assistant remembers about a user, sent to the Chat Service with every message.

    previous  summary of the conversations that have ended       memory.user_summaries
    earlier   summary of this conversation before those turns    memory.conversations.summary
    turns     the latest RECENT_TURNS turns, word for word       memory.conversation_history

Summaries are written by the LLM in the background: after each answer, and when a conversation
ends. If one isn't ready when the next message arrives, recall() finishes it first, so nothing
said is ever missing. The same happens after a restart.

Everything is read with the user's own identity, so row-level security applies.

What comes back of a message is what it was understood as, not always the message itself: the parts
of it that went to other (small talk, and claims about who the user is, like "Hi, I'm Maria
Anders") are stored but never come back. See remembered().
"""

import asyncio
import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import httpx

from . import background, background_calls
from .auth import User
from .config import settings
from .db import scoped_connection

log = logging.getLogger("uvicorn.error")

RECENT_TURNS = 5
MAX_TURNS = 10  # sent if a summary could not be written


@dataclass
class _Turns:
    """Turns that are not in a summary yet."""

    last: int  # number of the last one
    turns: list[dict[str, Any]]  # as remembered(): blocked and small talk left out


def remembered(message: str, metadata: dict[str, Any] | None) -> str | None:
    """What the memory keeps of a message: None to leave it out. A blocked message may be an attack;
    a part that went to other is small talk or a claim about the user. If a message had such a part,
    only its other queries, as the input stage wrote them, are kept."""
    metadata = metadata or {}
    outcome, parts = metadata.get("outcome"), metadata.get("parts") or []
    if outcome == "blocked" or (outcome == "small_talk" and not parts):
        return None
    if not any(part.get("place") == "other" for part in parts):
        return message
    kept = [part["question"] for part in parts if part.get("place") != "other" and part.get("question")]
    return "\n".join(kept) or None


def asked(metadata: dict[str, Any] | None) -> list[dict[str, str]]:
    """What the answer asked the user back, if it did: each unfinished request with its question."""
    return [{"query": part.get("question", ""), "ask": part["ask"], "asks_for": part.get("asks_for", "")}
            for part in (metadata or {}).get("parts") or []
            if part.get("place") == "clarify" and part.get("ask")]


_locks: defaultdict[User, asyncio.Lock] = defaultdict(asyncio.Lock)  # one summary at a time


async def recall(user: User, conversation_id: UUID | None) -> dict[str, Any]:
    """The memory for the next message. Never raises: without it the user still gets an answer."""
    try:
        await update(user, conversation_id)
        return await _read(user, conversation_id)
    except Exception:
        log.exception("The memory could not be read")
        return {}


def update_later(user: User, conversation_id: UUID | None) -> None:
    """Update the summaries in the background."""

    async def run() -> None:
        try:
            await update(user, conversation_id)
        except Exception:
            log.exception("The summaries could not be updated")

    background.start(run())


async def update(user: User, conversation_id: UUID | None) -> None:
    """Bring the summaries up to date. A failed one is tried again next time."""
    async with _locks[user]:
        try:
            if conversation_id:
                await _summarize_earlier(user, conversation_id)
            else:
                await _summarize_ended(user)
        except httpx.HTTPError as e:
            log.warning("No summary now: %s", type(e).__name__)


def _as(user: User):
    return scoped_connection(user.role, user.customer_id, user.username)


async def _read(user: User, conversation_id: UUID | None) -> dict[str, Any]:
    async with _as(user) as conn:
        previous = await (await conn.execute("SELECT summary FROM memory.user_summaries")).fetchone()
        memory = {"previous": previous[0] if previous else "", "earlier": "", "turns": []}
        if conversation_id:
            summary, until = await (await conn.execute(
                "SELECT coalesce(summary, ''), coalesce(summary_until, 0) FROM memory.conversations "
                "WHERE conversation_id = %s", (conversation_id,))).fetchone()
            new = await _turns_after(conn, conversation_id, until)
            memory |= {"earlier": summary, "turns": new.turns[-MAX_TURNS:]}
    return memory


async def _turns_after(conn, conversation_id: UUID, after: int, keep_latest: int = 0) -> _Turns:
    """Turns after a number, without the latest few."""
    rows = await (await conn.execute(
        "SELECT turn, message, answer, metadata FROM memory.conversation_history "
        "WHERE conversation_id = %(id)s AND turn > %(after)s AND turn <= "
        "(SELECT max(turn) FROM memory.conversation_history WHERE conversation_id = %(id)s) - %(keep)s "
        "ORDER BY turn", {"id": conversation_id, "after": after, "keep": keep_latest})).fetchall()
    return _Turns(
        last=rows[-1][0] if rows else after,
        turns=[{"number": number, "message": kept, "asked": asked(metadata),
                "answer": "(an error, no answer)" if (metadata or {}).get("outcome") == "failed" else answer}
               for number, message, answer, metadata in rows
               if (kept := remembered(message, metadata)) is not None])


async def _summarize(summary: str, newer: str, turns: list[dict[str, Any]]) -> str | None:
    """The new summary, or None if the LLM gave no valid one."""
    if not newer and not turns:
        return summary
    async with httpx.AsyncClient(base_url=settings.chat_url, timeout=settings.summary_timeout_s) as http:
        r = await http.post("/summarize", json={"summary": summary, "newer": newer, "turns": turns})
        r.raise_for_status()
        result = r.json()
    await background_calls.record(
        "summarize", result["trace"]["steps"], result["trace"]["started_at"])
    return result["summary"]


async def _summarize_earlier(user: User, conversation_id: UUID) -> None:
    """Add the turns that are no longer among the latest to the conversation's summary."""
    async with _as(user) as conn:
        row = await (await conn.execute(
            "SELECT coalesce(summary, ''), coalesce(summary_until, 0) FROM memory.conversations "
            "WHERE conversation_id = %s", (conversation_id,))).fetchone()
        if row is None:
            return
        new = await _turns_after(conn, conversation_id, row[1], keep_latest=RECENT_TURNS)
    if new.last == row[1]:
        return
    summary = await _summarize(row[0], "", new.turns)
    if summary is None:
        return
    async with _as(user) as conn:
        await conn.execute(
            "UPDATE memory.conversations SET summary = %s, summary_until = %s WHERE conversation_id = %s",
            (summary, new.last, conversation_id))


async def _summarize_ended(user: User) -> None:
    """Add the conversations that have ended to the user's summary, oldest first."""
    while True:
        async with _as(user) as conn:
            row = await (await conn.execute(
                "SELECT conversation_id, coalesce(summary, ''), coalesce(summary_until, 0) "
                "FROM memory.conversations WHERE ended_at IS NOT NULL AND remembered_at IS NULL "
                "ORDER BY ended_at LIMIT 1")).fetchone()
            if row is None:
                return
            new = await _turns_after(conn, row[0], row[2])
            old = await (await conn.execute("SELECT summary FROM memory.user_summaries")).fetchone()
        summary = await _summarize(old[0] if old else "", row[1], new.turns)
        if summary is None:
            return
        async with _as(user) as conn:
            await conn.execute(
                "INSERT INTO memory.user_summaries (username, role, customer_id, summary) "
                "VALUES (%s, %s, %s, %s) ON CONFLICT (username, role) "
                "DO UPDATE SET summary = excluded.summary, updated_at = now()",
                (user.username, user.role, user.customer_id, summary))
            await conn.execute(
                "UPDATE memory.conversations SET remembered_at = now() WHERE conversation_id = %s",
                (row[0],))
