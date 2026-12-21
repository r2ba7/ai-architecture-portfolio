"""Endpoints for the internal services, not for the browser.

The frontend only forwards /api, and the Backend binds to 127.0.0.1, so only services on this
machine reach these. The identity in a request is the one the Backend itself sent to the Chat
Service, taken from the verified login token, never from what the user wrote.
"""

from typing import Literal

from fastapi import APIRouter, Query
from pydantic import BaseModel

from ..auth import User
from ..db import scoped_connection
from ..memory import remembered

RECENT_MESSAGES = 30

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
