"""What the steps of the chat graph share."""

from typing import Any, Literal, TypedDict

from langgraph.config import get_stream_writer

from models.routes import Route
from sql_agent.schemas import PartReport

from .retrieval import Source

Outcome = Literal["answered", "not_found", "blocked", "small_talk", "refused", "failed"]


class ChatState(TypedDict, total=False):
    # input
    message: str
    role: str  # from the verified login token
    customer_id: str | None  # same; customers only
    # routing
    guard_score: float
    route: Route
    route_probability: float  # of the decision model's own choice
    route_provider: str  # who made the final choice
    # document agent
    verdict: Literal["full", "part", "none"]  # do the sources answer the question?
    missing: str  # what they don't answer
    rewrites: int
    seen: list[str]  # ids of every source checked so far
    stuck: bool  # the last rewrite found nothing new
    asked: list[str]  # rewritten questions already searched with
    draft: str
    cited: list[Source]  # the sources the draft cites
    problem: str  # what is wrong with the draft; empty if nothing
    corrections: int
    # results
    sources: list[Source]
    database: list[PartReport]  # every query behind an orders answer, and the validator's verdict
    reply: str
    outcome: Outcome
    llm: dict[str, Any]  # provider, number of calls and their tokens
    timings_ms: dict[str, int]


def show(stage: str) -> None:
    """Tell the user what is happening. Only has an effect when the graph is streamed."""
    get_stream_writer()({"type": "progress", "stage": stage})
