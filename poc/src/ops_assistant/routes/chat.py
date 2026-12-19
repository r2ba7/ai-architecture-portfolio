"""Chat for signed-in users, forwarded to the internal Chat Service.

The role and customer_id come from the verified login token, never from the request, because
they decide which documents may be searched and which rows of the sales database are visible.

The answer is streamed as one JSON object per line: {"type": "progress"} for each step,
{"type": "text"} pieces while it is written, then {"type": "done"} with the final reply and its
sources, or {"type": "error"}.

Every finished turn is saved, also refused, blocked and failed ones. The last event carries the
conversation_id to continue with; it is null if a new conversation could not be saved.
"""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID, uuid4

import httpx
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from sql_agent.schemas import PartReport

from .. import conversations
from ..auth import User, current_user
from ..config import settings

log = logging.getLogger("uvicorn.error")
SAVE_TIMEOUT_S = 5  # the user waits for this, so a broken database must not hold the answer back

router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: UUID | None = None  # None starts a new conversation

    @field_validator("message")
    @classmethod
    def storable(cls, message: str) -> str:
        if "\x00" in message:  # PostgreSQL can't store it
            raise ValueError("The message contains an invalid character")
        return message


class ChatSource(BaseModel):
    number: int  # as cited in the reply, e.g. [1]
    title: str
    section: str
    pages: list[int]
    text: str  # the passage itself; only from documents this user may read


class ChatResponse(BaseModel):
    """Only what the user needs; scores, timings and token counts stay internal."""

    reply: str
    sources: list[ChatSource] = []
    database: list[PartReport] = []  # staff only: the queries and checks behind an orders answer


def visible_reply(result: dict[str, Any], user: User) -> ChatResponse:
    """What this user may see of a result, live or from the history."""
    reply = ChatResponse.model_validate(result)
    if user.role == "customer":
        reply.database = []  # customers don't need to see table and column names
    return reply


def line(event: dict) -> str:
    return json.dumps(event) + "\n"


async def ask(message: str, user: User) -> AsyncIterator[dict[str, Any]]:
    """Events of the Chat Service. The last one is always "done" or "error"."""
    body = {"message": message, "role": user.role, "customer_id": user.customer_id}
    try:
        async with (
            httpx.AsyncClient(base_url=settings.chat_url, timeout=settings.chat_timeout_s) as client,
            client.stream("POST", "/chat/stream", json=body) as r,
        ):
            r.raise_for_status()
            async for text in r.aiter_lines():
                event = json.loads(text)
                yield event
                if event["type"] in ("done", "error"):
                    return
        yield {"type": "error", "detail": "The answer was cut off, please try again"}
    except httpx.HTTPStatusError:
        yield {"type": "error", "detail": "The Chat Service failed to answer"}
    except httpx.HTTPError as e:
        yield {"type": "error", "detail": f"Chat Service unreachable ({type(e).__name__})"}


async def save(
    user: User, conversation_id: UUID | None, message: str, event: dict[str, Any], duration_ms: int
) -> str | None:
    """Save the turn. Returns the conversation to continue with. Never raises: the user gets the
    answer even if it can't be saved."""
    if event["type"] == "done":
        answer = event["reply"]
        metadata = {k: v for k, v in event.items() if k not in ("type", "reply")}
    else:
        answer, metadata = event["detail"], {"outcome": "failed"}
    metadata["duration_ms"] = duration_ms
    new_id = conversation_id or uuid4()
    try:
        async with asyncio.timeout(SAVE_TIMEOUT_S):
            await conversations.save_turn(
                user, new_id, conversation_id is None, message, answer, metadata)
    except Exception:
        log.exception("A turn of conversation %s could not be saved", new_id)
        return str(conversation_id) if conversation_id else None
    return str(new_id)


async def answer_and_save(
    message: str, conversation_id: UUID | None, user: User
) -> AsyncIterator[str]:
    start = time.monotonic()
    async for event in ask(message, user):
        if event["type"] not in ("done", "error"):
            yield line(event)
            continue
        duration_ms = round((time.monotonic() - start) * 1000)
        saved_id = await save(user, conversation_id, message, event, duration_ms)
        if event["type"] == "done":
            event = {"type": "done", **visible_reply(event, user).model_dump()}
        yield line({**event, "conversation_id": saved_id})


@router.post("/chat")
async def chat(body: ChatRequest, user: User = Depends(current_user)) -> StreamingResponse:
    if body.conversation_id and not await conversations.exists(user, body.conversation_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    return StreamingResponse(
        answer_and_save(body.message, body.conversation_id, user),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},  # no proxy buffering
    )
