"""Conversations in PostgreSQL: one row per conversation, one per turn.

Every query runs with the signed-in user's identity, and row-level security hides everyone
else's rows. So another user's conversation simply doesn't exist here.

A conversation ends when the user starts a new one or logs out. It can't be continued then, but
stays stored.
"""

from contextlib import AbstractAsyncContextManager
from typing import Any, Literal
from uuid import UUID

from psycopg import AsyncConnection
from psycopg.types.json import Jsonb

from . import logs
from .auth import User
from .db import scoped_connection

Rating = Literal["good", "bad"]
Feedback = Literal["up", "down"]

HISTORY_LIMIT = 50  # conversations in the history
TITLE_WORDS, TITLE_CHARS = 6, 60


def _as(user: User) -> AbstractAsyncContextManager[AsyncConnection]:
    return scoped_connection(user.role, user.customer_id, user.username)


async def status(user: User, conversation_id: UUID) -> Literal["open", "ended"] | None:
    """None if the user has no such conversation."""
    async with _as(user) as conn:
        row = await (await conn.execute(
            "SELECT ended_at IS NOT NULL FROM memory.conversations WHERE conversation_id = %s",
            (conversation_id,),
        )).fetchone()
    if row is None:
        return None
    return "ended" if row[0] else "open"


async def recent(user: User) -> list[dict[str, Any]]:
    """The user's newest conversations. The title is the start of the first message."""
    async with _as(user) as conn:
        found = await (await conn.execute(
            "SELECT c.conversation_id, h.message FROM memory.conversations c "
            "JOIN memory.conversation_history h ON h.conversation_id = c.conversation_id AND h.turn = 1 "
            "ORDER BY c.last_active_at DESC LIMIT %s", (HISTORY_LIMIT,),
        )).fetchall()
    return [{"conversation_id": cid, "title": _title(message)} for cid, message in found]


def _title(message: str) -> str:
    words = message.split()
    title = " ".join(words[:TITLE_WORDS])
    if len(title) > TITLE_CHARS:
        return title[:TITLE_CHARS].rstrip() + "…"
    return title + "…" if len(words) > TITLE_WORDS else title


async def read(user: User, conversation_id: UUID) -> list[dict[str, Any]]:
    """Its messages and answers, oldest first. Empty if the user has no such conversation."""
    async with _as(user) as conn:
        found = await (await conn.execute(
            "SELECT turn, message, answer FROM memory.conversation_history "
            "WHERE conversation_id = %s ORDER BY turn", (conversation_id,),
        )).fetchall()
    return [{"turn": turn, "message": message, "answer": answer} for turn, message, answer in found]


async def save_turn(
    user: User, conversation_id: UUID, is_new: bool, message: str, answer: str,
    metadata: dict[str, Any], steps: list[dict[str, Any]],
) -> int:
    """Add a finished turn with its logs, and the conversation itself with its first one.
    Returns the turn."""
    async with _as(user) as conn:
        if is_new:
            await conn.execute(
                "INSERT INTO memory.conversations (conversation_id, username, role, customer_id) "
                "VALUES (%s, %s, %s, %s)",
                (conversation_id, user.username, user.role, user.customer_id),
            )
        else:
            # Also locks the row, so two turns at the same time get different numbers.
            found = await conn.execute(
                "UPDATE memory.conversations SET last_active_at = now() WHERE conversation_id = %s",
                (conversation_id,),
            )
            if found.rowcount != 1:
                raise LookupError("The conversation no longer exists")
        row = await (await conn.execute(
            "INSERT INTO memory.conversation_history "
            "(conversation_id, turn, message, answer, metadata) "
            "SELECT %(id)s, coalesce(max(turn), 0) + 1, %(message)s, %(answer)s, %(metadata)s "
            "FROM memory.conversation_history WHERE conversation_id = %(id)s RETURNING turn",
            {"id": conversation_id, "message": message, "answer": answer, "metadata": Jsonb(metadata)},
        )).fetchone()
        await logs.save(conn, conversation_id, row[0], steps)
        return row[0]


async def _update(user: User, query: str, values: tuple[Any, ...]) -> bool:
    """False if the user has no such row."""
    async with _as(user) as conn:
        return (await conn.execute(query, values)).rowcount == 1


async def end(user: User, conversation_id: UUID) -> bool:
    return await _update(
        user, "UPDATE memory.conversations SET ended_at = coalesce(ended_at, now()) "
        "WHERE conversation_id = %s", (conversation_id,))


async def rate(user: User, conversation_id: UUID, rating: Rating) -> bool:
    return await _update(
        user, "UPDATE memory.conversations SET rating = %s, rated_at = now() "
        "WHERE conversation_id = %s", (rating, conversation_id))


async def give_feedback(user: User, conversation_id: UUID, turn: int, feedback: Feedback) -> bool:
    return await _update(
        user, "UPDATE memory.conversation_history SET feedback = %s, feedback_at = now() "
        "WHERE conversation_id = %s AND turn = %s", (feedback, conversation_id, turn))
