from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from ..auth import User, current_user

router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    reply: str


@router.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, user: User = Depends(current_user)) -> ChatResponse:
    # Placeholder until the C3 pipeline (safeguards, intent, retrieval, tools, LLM Gateway) exists.
    return ChatResponse(reply=f"[placeholder] {user.username} ({user.role}) said: {body.message}")
