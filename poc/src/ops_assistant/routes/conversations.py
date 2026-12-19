"""The signed-in user's own conversations: list, reopen, rate.

Someone else's conversation gives the same 404 as one that doesn't exist. A conversation starts
with its first message (POST /api/chat without a conversation_id).
"""

from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from .. import conversations
from ..auth import User, current_user
from ..conversations import ConversationInfo, Rating
from .chat import ChatResponse, visible_reply

router = APIRouter(prefix="/api/conversations", tags=["conversations"])

NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")


class TurnOut(ChatResponse):
    turn: int
    message: str
    failed: bool  # the reply is an error message
    created_at: datetime


class ConversationOut(ConversationInfo):
    history: list[TurnOut]


class RatingIn(BaseModel):
    rating: Rating


@router.get("")
async def list_conversations(user: User = Depends(current_user)) -> list[ConversationInfo]:
    """The most recent ones first."""
    return await conversations.list_recent(user)


@router.get("/{conversation_id}")
async def get_conversation(conversation_id: UUID, user: User = Depends(current_user)) -> ConversationOut:
    found = await conversations.load(user, conversation_id)
    if found is None:
        raise NOT_FOUND
    info, turns = found
    return ConversationOut(**info.model_dump(), history=[
        TurnOut(
            turn=t.turn, message=t.message, created_at=t.created_at,
            failed=t.metadata.get("outcome") == "failed",
            **visible_reply({**t.metadata, "reply": t.answer}, user).model_dump(),
        )
        for t in turns
    ])


@router.put("/{conversation_id}/rating", status_code=status.HTTP_204_NO_CONTENT)
async def rate_conversation(
    conversation_id: UUID, body: RatingIn, user: User = Depends(current_user)
) -> None:
    """Set or change the rating."""
    if not await conversations.rate(user, conversation_id, body.rating):
        raise NOT_FOUND
