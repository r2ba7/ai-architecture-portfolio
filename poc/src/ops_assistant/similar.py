"""Tells the Chat Service which saved answers it may build on for similar questions.

It only saves work, so a failure is logged and nothing else happens.
"""

import logging
from typing import Any
from uuid import UUID

import httpx

from .auth import User
from .config import settings

log = logging.getLogger("uvicorn.error")
TIMEOUT_S = 30


async def remember(user: User, conversation_id: UUID, turn: int, learned: list[dict[str, Any]]) -> None:
    """The questions of a turn that was just saved."""
    if learned:
        await _send("PUT", conversation_id, turn, {
            "role": user.role, "learned": learned})


async def give_feedback(conversation_id: UUID, turn: int, good: bool) -> None:
    """After a thumbs down, a turn isn't used for other questions anymore."""
    await _send("PATCH", conversation_id, turn, {"usable": good})


async def _send(method: str, conversation_id: UUID, turn: int, body: dict[str, Any]) -> None:
    try:
        async with httpx.AsyncClient(base_url=settings.chat_url, timeout=TIMEOUT_S) as client:
            r = await client.request(method, f"/answered/{conversation_id}/{turn}", json=body)
            r.raise_for_status()
    except httpx.HTTPError as e:
        log.warning("Turn %s of %s is not updated for similar questions: %s",
                    turn, conversation_id, type(e).__name__)
