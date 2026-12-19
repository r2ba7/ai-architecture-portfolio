"""Conversations in PostgreSQL: one row per conversation, one per turn.

Every query runs with the signed-in user's identity, and row-level security hides everyone
else's rows. So another user's conversation simply doesn't exist here.
"""

from contextlib import AbstractAsyncContextManager
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from psycopg import AsyncConnection
from psycopg.rows import class_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel

from .auth import User
from .db import scoped_connection

TITLE_LENGTH = 80
LIST_LIMIT = 50

Rating = Literal["good", "neutral", "bad"]


class ConversationInfo(BaseModel):
    conversation_id: UUID
    title: str  # start of the first message
    turns: int
    rating: Rating | None
    started_at: datetime
    last_active_at: datetime


class Turn(BaseModel):
    turn: int
    message: str
    answer: str
    metadata: dict[str, Any]
    created_at: datetime


INFO_SQL = f"""
SELECT c.conversation_id, left(first.message, {TITLE_LENGTH}) AS title,
       (SELECT max(h.turn) FROM memory.conversation_history h
        WHERE h.conversation_id = c.conversation_id) AS turns,
       c.rating, c.started_at, c.last_active_at
FROM memory.conversations c
JOIN memory.conversation_history first ON first.conversation_id = c.conversation_id AND first.turn = 1
"""


def _as(user: User) -> AbstractAsyncContextManager[AsyncConnection]:
    return scoped_connection(user.role, user.customer_id, user.username)


async def exists(user: User, conversation_id: UUID) -> bool:
    async with _as(user) as conn:
        found = await conn.execute(
            "SELECT 1 FROM memory.conversations WHERE conversation_id = %s", (conversation_id,)
        )
        return await found.fetchone() is not None


async def list_recent(user: User) -> list[ConversationInfo]:
    async with _as(user) as conn, conn.cursor(row_factory=class_row(ConversationInfo)) as cur:
        await cur.execute(f"{INFO_SQL} ORDER BY c.last_active_at DESC LIMIT {LIST_LIMIT}")
        return await cur.fetchall()


async def load(user: User, conversation_id: UUID) -> tuple[ConversationInfo, list[Turn]] | None:
    async with _as(user) as conn:
        async with conn.cursor(row_factory=class_row(ConversationInfo)) as cur:
            await cur.execute(f"{INFO_SQL} WHERE c.conversation_id = %s", (conversation_id,))
            info = await cur.fetchone()
        if info is None:
            return None
        async with conn.cursor(row_factory=class_row(Turn)) as cur:
            await cur.execute(
                "SELECT turn, message, answer, metadata, created_at FROM memory.conversation_history "
                "WHERE conversation_id = %s ORDER BY turn",
                (conversation_id,),
            )
            return info, await cur.fetchall()


async def save_turn(
    user: User, conversation_id: UUID, is_new: bool, message: str, answer: str,
    metadata: dict[str, Any],
) -> int:
    """Add a finished turn, and the conversation itself with its first one. Returns the turn."""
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
        return row[0]


async def rate(user: User, conversation_id: UUID, rating: Rating) -> bool:
    """False if the user has no such conversation."""
    async with _as(user) as conn:
        found = await conn.execute(
            "UPDATE memory.conversations SET rating = %s, rated_at = now() WHERE conversation_id = %s",
            (rating, conversation_id),
        )
        return found.rowcount == 1
