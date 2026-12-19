"""Chat for signed-in users, forwarded to the internal Chat Service.

The role comes from the verified login token, never from the request, because it decides
which documents may be searched.

The answer is streamed as one JSON object per line: {"type": "text"} pieces while it is
written, then {"type": "done"} with the final reply and its sources, or {"type": "error"}.
"""

import json
from collections.abc import AsyncIterator

import httpx
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..auth import User, current_user
from ..config import settings

router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class ChatSource(BaseModel):
    number: int  # as cited in the reply, e.g. [1]
    title: str
    section: str
    pages: list[int]
    text: str  # the passage itself; only from documents this user may read


class ChatResponse(BaseModel):
    """Only what the user needs; scores, timings and token counts stay internal."""

    reply: str
    sources: list[ChatSource]


def line(event: dict) -> str:
    return json.dumps(event) + "\n"


async def forward(message: str, role: str) -> AsyncIterator[str]:
    try:
        async with (
            httpx.AsyncClient(base_url=settings.chat_url, timeout=settings.chat_timeout_s) as client,
            client.stream("POST", "/chat/stream", json={"message": message, "role": role}) as r,
        ):
            r.raise_for_status()
            async for text in r.aiter_lines():
                event = json.loads(text)
                if event["type"] == "done":
                    event = {"type": "done", **ChatResponse.model_validate(event).model_dump()}
                yield line(event)
    except httpx.HTTPStatusError:
        yield line({"type": "error", "detail": "The Chat Service failed to answer"})
    except httpx.HTTPError as e:
        yield line({"type": "error", "detail": f"Chat Service unreachable ({type(e).__name__})"})


@router.post("/chat")
async def chat(body: ChatRequest, user: User = Depends(current_user)) -> StreamingResponse:
    return StreamingResponse(
        forward(body.message, user.role),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},  # no proxy buffering
    )
