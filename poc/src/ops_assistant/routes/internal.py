"""Endpoints for the internal services, not for the browser.

The frontend only forwards /api, and the Backend binds to 127.0.0.1, so only services on this
machine reach these. The identity in a request is the one the Backend itself sent to the Chat
Service, taken from the verified login token, never from what the user wrote.
"""

from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Query, status
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from ..auth import User
from ..db import scoped_connection
from ..memory import remembered

RECENT_MESSAGES = 30
Role = Literal["admin", "employee", "customer"]

router = APIRouter(prefix="/internal", tags=["internal"])


class RecentMessage(BaseModel):
    conversation: int  # 1 = the oldest conversation among these messages
    current: bool  # of the conversation the question comes from
    turn: int  # in its conversation, from 1
    sent_at: str  # date and time, minutes
    message: str
    answer: str


@router.get("/recent-messages", response_model=list[RecentMessage])
async def recent_messages(
    username: str = Query(min_length=1, max_length=100),
    role: Literal["admin", "employee", "customer"] = Query(),
    customer_id: str | None = Query(default=None, pattern=r"^[A-Za-z0-9]{1,10}$"),
    conversation_id: str | None = None,
) -> list[RecentMessage]:
    """The user's latest messages with their answers, across all their conversations, oldest first.
    Row-level security keeps it to their own. Messages come as remembered() keeps them: blocked ones
    and small talk are left out."""
    user = User(username=username, role=role, customer_id=customer_id)
    async with scoped_connection(user.role, user.customer_id, user.username) as conn:
        rows = await (await conn.execute(
            "SELECT conversation_id::text, turn, to_char(created_at, 'YYYY-MM-DD HH24:MI'), message, "
            "CASE WHEN metadata->>'outcome' = 'failed' THEN '(an error, no answer)' ELSE answer END, metadata "
            "FROM memory.conversation_history "
            "WHERE coalesce(metadata->>'outcome', '') NOT IN ('blocked', 'small_talk') "
            "ORDER BY created_at DESC, turn DESC LIMIT %s", (RECENT_MESSAGES,))).fetchall()
    rows = [(c, turn, at, kept, answer) for c, turn, at, message, answer, metadata in reversed(rows)
            if (kept := remembered(message, metadata)) is not None]
    numbers: dict[str, int] = {}
    for row in rows:
        numbers.setdefault(row[0], len(numbers) + 1)
    return [RecentMessage(conversation=numbers[c], current=c == conversation_id, turn=turn, sent_at=at,
                          message=message, answer=answer)
            for c, turn, at, message, answer in rows]


# --- texts behind the vectors: the vector DB holds only their ids (chat/past.py, chat/similar.py)


class SummariesIn(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    role: Role
    customer_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9]{1,10}$")
    ids: list[UUID] = Field(max_length=100)


@router.post("/summaries", response_model=dict[UUID, str])
async def summaries(body: SummariesIn) -> dict[UUID, str]:
    """The summaries of the user's own conversations. Row-level security leaves out anyone else's."""
    async with scoped_connection(body.role, body.customer_id, body.username) as conn:
        rows = await (await conn.execute(
            "SELECT conversation_id, summary FROM memory.conversations "
            "WHERE conversation_id = ANY(%s) AND coalesce(summary, '') <> ''", (body.ids,))).fetchall()
    return dict(rows)


class AnsweredQuestion(BaseModel):
    id: UUID  # of its point in the vector DB
    conversation_id: UUID
    turn: int
    level: Literal["all", "staff"]  # who it may help
    saved: dict[str, Any]  # the question without names, and its queries or answer


class SaveAnsweredIn(BaseModel):
    role: Role
    questions: list[AnsweredQuestion]


class ReadAnsweredIn(BaseModel):
    role: Role
    ids: list[UUID] = Field(max_length=100)


@router.put("/answered", status_code=status.HTTP_204_NO_CONTENT)
async def save_answered(body: SaveAnsweredIn) -> None:
    async with scoped_connection(body.role, None, "") as conn:
        for q in body.questions:
            await conn.execute(
                "INSERT INTO memory.answered_questions (id, conversation_id, turn, level, saved) "
                "VALUES (%s, %s, %s, %s, %s) "
                "ON CONFLICT (id) DO UPDATE SET level = excluded.level, saved = excluded.saved",
                (q.id, q.conversation_id, q.turn, q.level, Jsonb(q.saved)))


@router.post("/answered/read", response_model=dict[UUID, dict[str, Any]])
async def read_answered(body: ReadAnsweredIn) -> dict[UUID, dict[str, Any]]:
    """Row-level security leaves out what may not help this role."""
    async with scoped_connection(body.role, None, "") as conn:
        rows = await (await conn.execute(
            "SELECT id, saved FROM memory.answered_questions WHERE id = ANY(%s)", (body.ids,))).fetchall()
    return dict(rows)


@router.delete("/answered/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def forget_answered(conversation_id: UUID) -> None:
    async with scoped_connection("admin", None, "") as conn:
        await conn.execute("DELETE FROM memory.answered_questions WHERE conversation_id = %s", (conversation_id,))
