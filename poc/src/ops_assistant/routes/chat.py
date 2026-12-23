"""Chat for signed-in users, forwarded to the internal Chat Service.

The role and customer_id come from the verified login token, never from the request, because
they decide which documents may be searched and which rows of the sales database are visible.

The answer is streamed as one JSON object per line: {"type": "progress"} for each step,
{"type": "memory"} with what was recalled for the message and {"type": "step"} when a step has
ended, with what it did and the full prompt of an LLM call (both for the debug panel, roles in
DEBUG_PANEL_ROLES), {"type": "text"} pieces while it is written, then {"type": "done"} with the
final reply and its sources, or {"type": "error"}. The full prompts are only passed on, never saved.

Every finished turn is saved with its logs, also refused, blocked and failed ones. The last event
carries the conversation_id to continue with (null if a new conversation could not be saved) and
the number of the turn (null if it was not saved).
"""

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID, uuid4

import httpx
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from monitoring.track import headers, new_message
from sql_agent.schemas import PartReport, PlotData

from .. import background, conversations, flow, logs, memory, similar
from ..auth import User, current_user
from ..config import settings
from ..langfuse import langfuse
from ..metrics import count_answer
from ..versions import add_versions, behind_answer

# What the turn itself keeps of the answer; everything else is in its logs.
METADATA = ("outcome", "parts", "guard_score", "timings_ms")
# Who gets the debug panel: the recalled memory, and every step with its prompts. Everyone while
# debugging; later employees and admins only.
DEBUG_PANEL_ROLES = frozenset({"admin", "employee", "customer"})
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
    # Charts of the results an orders answer is based on (sql_agent/plot.py), for every role: only
    # numbers of rows this user may see. Shown with the fresh answer only, never saved.
    plots: list[PlotData] = []


def visible_reply(result: dict[str, Any], user: User) -> ChatResponse:
    """What this user may see of a result."""
    reply = ChatResponse.model_validate(result)
    reply.plots = [plot for part in reply.database for plot in part.plots]
    if user.role == "customer":
        reply.database = []  # customers don't need to see table and column names
    return reply


def line(event: dict) -> str:
    return json.dumps(event) + "\n"


async def ask(
    message: str, remembered: dict[str, Any], user: User, conversation_id: UUID | None
) -> AsyncIterator[dict[str, Any]]:
    """Events of the Chat Service. The last one is always "done" or "error". The username and the
    conversation are for the conversation step, which asks for the latest messages (internal.py)."""
    body = {"message": message, "role": user.role, "customer_id": user.customer_id,
            "username": user.username,
            "conversation_id": str(conversation_id) if conversation_id else None, "memory": remembered}
    try:
        async with (
            httpx.AsyncClient(base_url=settings.chat_url, timeout=settings.chat_timeout_s) as client,
            client.stream("POST", "/chat/stream", json=body, headers=headers()) as r,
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
    user: User, conversation_id: UUID | None, message: str, event: dict[str, Any], duration_ms: int,
) -> tuple[str | None, int | None]:
    """Save the turn and its logs. Returns the conversation to continue with, and the turn. Never
    raises: the user gets the answer even if it can't be saved."""
    trace = event.get("trace")  # missing if the Chat Service could not be reached
    steps = trace["steps"] if trace else []
    add_versions([s["llm"] for s in steps])
    if event["type"] == "done":
        answer = event["reply"]
        metadata = {k: event[k] for k in METADATA}
    else:
        answer, metadata = event["detail"], {"outcome": "failed"}
    metadata |= {
        "duration_ms": duration_ms, "totals": logs.totals(steps),
        "versions": behind_answer(trace["versions"]) if trace else None,
    }
    count_answer(user.role, metadata, steps)
    new_id = conversation_id or uuid4()
    flow.answered(new_id, user.role, metadata, steps, event.get("detail"))
    try:
        async with asyncio.timeout(SAVE_TIMEOUT_S):
            turn = await conversations.save_turn(
                user, new_id, conversation_id is None, message, answer, metadata, steps)
    except Exception as e:
        flow.not_saved(new_id, e)
        return (str(conversation_id) if conversation_id else None), None
    flow.saved(new_id, turn)
    if trace:
        langfuse.send_turn(new_id, turn, user.role, metadata, trace)
    return str(new_id), turn


async def answer_and_save(
    message: str, conversation_id: UUID | None, user: User
) -> AsyncIterator[str]:
    start = time.monotonic()
    new_message()
    flow.received(user.role, message, conversation_id)
    try:
        yield line({"type": "progress", "stage": "recall", "part": 1, "parts": 1})
        if await memory.needs_compaction(user, conversation_id):  # the message waits for it
            yield line({"type": "progress", "stage": "compact", "part": 1, "parts": 1})
            await memory.compact(user, conversation_id)
        remembered = await memory.recall(user, conversation_id)
        debug = user.role in DEBUG_PANEL_ROLES
        if debug:
            yield line({"type": "memory", "facts": remembered.get("facts", []),
                        "earlier": remembered.get("earlier", ""), "turns": remembered.get("turns", [])})
        async for event in ask(message, remembered, user, conversation_id):
            if event["type"] == "step":
                if not debug:
                    continue  # what happens inside is for the debug panel
                add_versions([event.get("llm")])
            if event["type"] not in ("done", "error"):
                yield line(event)
    except (asyncio.CancelledError, GeneratorExit):
        flow.left()
        raise
    duration_ms = round((time.monotonic() - start) * 1000)
    saved_id, turn = await save(user, conversation_id, message, event, duration_ms)
    if event["type"] == "done":
        visible = visible_reply(event, user).model_dump()
    else:
        visible = {"detail": event["detail"]}
    if turn:
        background.start(similar.remember(user, UUID(saved_id), turn, event.get("learned", [])))
    yield line({"type": event["type"], **visible, "conversation_id": saved_id, "turn": turn})


@router.post("/chat")
async def chat(body: ChatRequest, user: User = Depends(current_user)) -> StreamingResponse:
    if body.conversation_id:
        state = await conversations.status(user, body.conversation_id)
        if state is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
        if state == "ended":
            raise HTTPException(
                status.HTTP_409_CONFLICT, "This conversation has ended. Please start a new one.")
    return StreamingResponse(
        answer_and_save(body.message, body.conversation_id, user),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},  # no proxy buffering
    )
