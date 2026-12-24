"""What the assistant remembers about a user, sent to the Chat Service with every message.

    facts     what the user said about themselves, in any conversation   memory.user_facts
    earlier   this conversation's compaction summary, if it was compacted   memory.conversations.summary
    turns     every turn after it, word for word, oldest first               memory.conversation_history

The input agent always sees the latest RECENT_TURNS of them; the older ones and the summary only
through fetch_memories, which also finds the user's earlier conversations (chat/past.py).

Compaction: when the turns before the latest RECENT_TURNS come to more than COMPACT_AT_TOKENS, the
message waits (the user sees "Compacting the conversation") and the LLM adds them to the summary.

When a conversation ends, one LLM call adds its remaining turns to its summary (or writes it, if it
was never compacted), in the background, and the summary is handed to the Chat Service.

Facts: the same turns (at compaction and at the end) also go to the Chat Service's /facts first,
which says which facts are new and which replace a kept one (chat/facts.py). A user keeps at most
MAX_FACTS; the one changed longest ago goes first. If it isn't
ready when the next message arrives, recall() finishes it first. The same happens after a restart.

Everything is read with the user's own identity, so row-level security applies.

What comes back of a message is the message itself, unless the input agent discarded a part of it:
then only the other parts come back. Blocked messages never do. See remembered().
"""

import asyncio
import logging
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import httpx

from . import background, background_calls
from .metrics import COMPACTED_TOKENS, COMPACTION_SECONDS, COMPACTIONS, USER_FACTS
from .auth import User
from .config import settings
from .db import DATABASE_DOWN_ERRORS, scoped_connection

log = logging.getLogger("uvicorn.error")

RECENT_TURNS = 3
COMPACT_AT_TOKENS = 1000  # of the turns before the latest ones, counted as 4 characters a token
MAX_TURNS = 20  # sent at most, if a compaction failed
MAX_FACTS = 20


@dataclass
class _Turns:
    """Turns that are not in a summary yet."""

    last: int  # number of the last one
    turns: list[dict[str, Any]]  # as remembered(): blocked and small talk left out


def remembered(message: str, metadata: dict[str, Any] | None) -> str | None:
    """What the memory keeps of a message: None to leave it out. A blocked message may be an attack,
    and a part the input agent discarded (an insult, a request to change data, off-topic) is not
    kept. Everything else is, small talk too ("my name is X"). If parts were discarded, only the
    other parts are kept, as the input agent wrote them."""
    metadata = metadata or {}
    if metadata.get("outcome") == "blocked":
        return None
    parts = metadata.get("parts") or []
    if not any(part.get("discarded") for part in parts):
        return message
    kept = [part["question"] for part in parts if not part.get("discarded") and part.get("question")]
    return "\n".join(kept) or None


def asked(metadata: dict[str, Any] | None) -> list[dict[str, str]]:
    """What the answer asked the user back, if it did: each unfinished request with its question."""
    return [{"query": part.get("question", ""), "ask": part["ask"], "asks_for": part.get("asks_for", "")}
            for part in (metadata or {}).get("parts") or []
            if part.get("place") == "clarify" and part.get("ask")]


_locks: defaultdict[User, asyncio.Lock] = defaultdict(asyncio.Lock)  # one summary at a time


async def recall(user: User, conversation_id: UUID | None) -> dict[str, Any] | None:
    """The memory for the next message. None: the database is down, so nothing can be answered.
    Never raises: after any other error the user still gets an answer, without the memory."""
    try:
        await update(user, conversation_id)
        return await _read(user, conversation_id)
    except DATABASE_DOWN_ERRORS as e:
        log.error("The database can't be reached: %s", type(e).__name__)
        return None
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


async def update(user: User, conversation_id: UUID | None = None) -> None:
    """Finish the summaries of the ended conversations. A failed one is tried again next time."""
    async with _locks[user]:
        try:
            await _summarize_ended(user)
        except httpx.HTTPError as e:
            log.warning("No summary now: %s", type(e).__name__)


async def _older(conn, conversation_id: UUID) -> tuple[str, int, _Turns]:
    """The summary, up to which turn it goes, and the turns after it that are not among the latest."""
    summary, until = await (await conn.execute(
        "SELECT coalesce(summary, ''), coalesce(summary_until, 0) FROM memory.conversations "
        "WHERE conversation_id = %s", (conversation_id,))).fetchone()
    return summary, until, await _turns_after(conn, conversation_id, until, keep_latest=RECENT_TURNS)


def _tokens(turns: list[dict[str, Any]]) -> int:
    return sum(len(t["message"]) + len(t["answer"]) for t in turns) // 4


async def needs_compaction(user: User, conversation_id: UUID | None) -> bool:
    """Never raises: without a compaction the user still gets an answer."""
    if not conversation_id:
        return False
    try:
        async with _as(user) as conn:
            _, _, older = await _older(conn, conversation_id)
        return _tokens(older.turns) > COMPACT_AT_TOKENS
    except Exception:
        log.exception("Could not check whether to compact")
        return False


async def compact(user: User, conversation_id: UUID) -> None:
    """Add the older turns to the conversation's summary. Never raises."""
    started = time.monotonic()
    result = "failed"
    try:
        async with _locks[user]:
            async with _as(user) as conn:
                summary, _, older = await _older(conn, conversation_id)
            await _learn_facts(user, older.turns)
            new = await _summarize(summary, "", older.turns)
            if new is None:
                log.warning("Compaction gave no summary: the turns are sent as they are")
                result = "no_summary"
                return
            async with _as(user) as conn:
                await conn.execute(
                    "UPDATE memory.conversations SET summary = %s, summary_until = %s "
                    "WHERE conversation_id = %s", (new, older.last, conversation_id))
            result = "done"
            COMPACTED_TOKENS.inc(_tokens(older.turns))
    except Exception:
        log.exception("The conversation could not be compacted")
    finally:
        COMPACTIONS.labels(result).inc()
        COMPACTION_SECONDS.observe(time.monotonic() - started)


def _as(user: User):
    return scoped_connection(user.role, user.customer_id, user.username)


async def _read(user: User, conversation_id: UUID | None) -> dict[str, Any]:
    async with _as(user) as conn:
        facts = await (await conn.execute(
            "SELECT fact FROM memory.user_facts ORDER BY updated_at, fact_id")).fetchall()
        memory = {"earlier": "", "turns": [], "facts": [fact for (fact,) in facts]}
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


async def _learn_facts(user: User, turns: list[dict[str, Any]]) -> None:
    """Add what the user said about themselves in these turns to their facts. Raises
    httpx.HTTPError if the Chat Service can't be reached, so the turns are tried again; an invalid
    answer of the LLM changes nothing."""
    if not turns:
        return
    async with _as(user) as conn:
        kept = await (await conn.execute(
            "SELECT fact_id, subject, fact FROM memory.user_facts ORDER BY updated_at, fact_id")).fetchall()
    async with httpx.AsyncClient(base_url=settings.chat_url, timeout=settings.summary_timeout_s) as http:
        r = await http.post("/facts", json={
            "kept": [{"fact_id": i, "subject": subject, "fact": fact} for i, subject, fact in kept],
            "turns": turns})
        r.raise_for_status()
        result = r.json()
    await background_calls.record("facts", result["trace"]["steps"], result["trace"]["started_at"])
    if result["changes"] is None:
        log.warning("The facts of %d turns could not be found: nothing changed", len(turns))
        USER_FACTS.labels("failed").inc()
        return
    async with _as(user) as conn:
        for change in result["changes"]:
            if change["replaces"] is not None:
                await conn.execute(
                    "UPDATE memory.user_facts SET subject = %s, fact = %s, updated_at = now() "
                    "WHERE fact_id = %s", (change["subject"], change["fact"], change["replaces"]))
            else:
                await conn.execute(
                    "INSERT INTO memory.user_facts (username, role, customer_id, subject, fact) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    (user.username, user.role, user.customer_id, change["subject"], change["fact"]))
        await conn.execute(
            "DELETE FROM memory.user_facts WHERE fact_id NOT IN (SELECT fact_id FROM memory.user_facts "
            "ORDER BY updated_at DESC, fact_id DESC LIMIT %s)", (MAX_FACTS,))
    changed = sum(c["replaces"] is not None for c in result["changes"])
    USER_FACTS.labels("new").inc(len(result["changes"]) - changed)
    USER_FACTS.labels("replaced").inc(changed)
    log.info("Facts: %d new, %d replaced", len(result["changes"]) - changed, changed)


async def _hand_over(user: User, conversation_id: UUID, summary: str, at: datetime) -> None:
    """Give a summary to the Chat Service, which keeps its highlights for the input agent."""
    async with httpx.AsyncClient(base_url=settings.chat_url, timeout=settings.summary_timeout_s) as http:
        r = await http.put(f"/conversations/{conversation_id}", json={
            "username": user.username, "role": user.role, "summary": summary, "at": at.isoformat()})
        r.raise_for_status()


async def _summarize_ended(user: User) -> None:
    """Finish the summary of each conversation that has ended, oldest first, and hand it to the
    Chat Service. Not marked as remembered until it has it, so a failure is tried again."""
    while True:
        async with _as(user) as conn:
            row = await (await conn.execute(
                "SELECT conversation_id, coalesce(summary, ''), coalesce(summary_until, 0), ended_at "
                "FROM memory.conversations WHERE ended_at IS NOT NULL AND remembered_at IS NULL "
                "ORDER BY ended_at LIMIT 1")).fetchone()
            if row is None:
                return
            conversation_id, summary, until, ended_at = row
            new = await _turns_after(conn, conversation_id, until)
        if new.last != until:
            await _learn_facts(user, new.turns)
            summary = await _summarize(summary, "", new.turns)
            if summary is None:
                return
            async with _as(user) as conn:
                await conn.execute(
                    "UPDATE memory.conversations SET summary = %s, summary_until = %s "
                    "WHERE conversation_id = %s", (summary, new.last, conversation_id))
        await _hand_over(user, conversation_id, summary, ended_at)
        async with _as(user) as conn:
            await conn.execute(
                "UPDATE memory.conversations SET remembered_at = now() WHERE conversation_id = %s",
                (conversation_id,))
