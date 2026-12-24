"""The signed-in user's own conversations: list and read them, end one, rate it, thumbs up or down
for an answer.

Someone else's conversation gives the same 404 as one that doesn't exist. A conversation starts
with its first message (POST /api/chat without a conversation_id).
"""

from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from pydantic import BaseModel

from .. import conversations, memory, similar
from ..auth import User, current_user
from ..conversations import Feedback, Rating
from ..langfuse import langfuse

router = APIRouter(prefix="/api/conversations", tags=["conversations"])

NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")


class RatingIn(BaseModel):
    rating: Rating


class FeedbackIn(BaseModel):
    feedback: Feedback


class PastConversation(BaseModel):
    conversation_id: UUID
    title: str


class PastTurn(BaseModel):
    turn: int
    message: str
    answer: str


@router.get("", response_model=list[PastConversation])
async def list_conversations(user: User = Depends(current_user)) -> list[dict]:
    """The newest ones first."""
    return await conversations.recent(user)


@router.get("/{conversation_id}", response_model=list[PastTurn])
async def read_conversation(conversation_id: UUID, user: User = Depends(current_user)) -> list[dict]:
    """Only to read it: nothing changes, and an ended one stays ended."""
    turns = await conversations.read(user, conversation_id)
    if not turns:
        raise NOT_FOUND
    return turns


@router.post("/{conversation_id}/end", status_code=status.HTTP_204_NO_CONTENT)
async def end_conversation(conversation_id: UUID, user: User = Depends(current_user)) -> None:
    """The user starts a new one or logs out. It can't be continued afterwards."""
    if not await conversations.end(user, conversation_id):
        raise NOT_FOUND
    memory.update_later(user, None)


@router.put("/{conversation_id}/rating", status_code=status.HTTP_204_NO_CONTENT)
async def rate_conversation(
    conversation_id: UUID, body: RatingIn, user: User = Depends(current_user)
) -> None:
    """Set or change the rating."""
    if not await conversations.rate(user, conversation_id, body.rating):
        raise NOT_FOUND


@router.put("/{conversation_id}/turns/{turn}/feedback", status_code=status.HTTP_204_NO_CONTENT)
async def give_feedback(
    conversation_id: UUID, turn: int, body: FeedbackIn, background: BackgroundTasks,
    user: User = Depends(current_user),
) -> None:
    """Set or change the thumbs up or down of one answer."""
    if not await conversations.give_feedback(user, conversation_id, turn, body.feedback):
        raise NOT_FOUND
    good = body.feedback == "up"
    background.add_task(langfuse.send_feedback, conversation_id, turn, good)
    background.add_task(similar.give_feedback, conversation_id, turn, good)
