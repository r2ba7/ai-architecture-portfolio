"""What the steps of the chat graphs share."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

from monitoring.track import track
from sql_agent.schemas import PartReport, Reusable

from .memory import Memory, Question
from .nodes import Node
from .retrieval import Source
from .router import Route
from .similar import Match

# clarify: the question missed what its answer depends on, and the user was asked for it
Outcome = Literal["answered", "clarify", "not_found", "blocked", "small_talk", "refused", "failed"]
# Who answers a part. "memory": the conversation step. "clarify": nobody yet, the user is asked back.
Place = Route | Literal["clarify"]
# Did a similar question from the past lead to the answer, or was the normal way needed after all?
Shortcut = Literal["used", "fell_back"]


class Part(BaseModel):
    """One question for one place. Everything for the sales database is together in one part."""

    question: str
    heading: str
    place: Place
    # The user's whole question, if this is one half of a question that needs both the sales database
    # and the documents (one_step.py). Empty otherwise.
    goal: str = ""
    probability: float | None = None  # of the router's own choice
    provider: str | None = None  # the LLM that made it
    topics: int = 1  # how many of the message's topics it holds
    # A similar question from the past. Not returned: it may come from another user.
    match: Match | None = Field(default=None, exclude=True)
    ask: str = ""  # the question back to the user, for "clarify"
    reply: str = ""  # the input agent's own reply, for "other": small talk, memory, or why it is discarded
    discarded: bool = False  # the input agent discarded it: never remembered
    asks_for: str = ""  # what it asks for: product, order, customer, supplier, shipper, employee or date
    shortcut: Shortcut | None = None
    reuse: Reusable | None = None  # how much that question is like this one


class PartState(TypedDict, total=False):
    """Of the graph that answers one part."""

    # input
    message: str  # the part's question
    place: Place
    role: str  # from the verified login token
    customer_id: str | None  # same; customers only
    username: str  # same; the conversation step reads this user's latest messages
    conversation_id: str | None  # the one the question comes from; None for a new one
    memory: Memory
    match: Match | None
    ask: str  # for "clarify"
    given: str  # for "other": the input agent's reply, if it wrote one
    # document agent
    verdict: Literal["full", "part", "none"]  # do the sources answer the question?
    missing: str  # what they don't answer
    found: list[tuple[Node, float]]  # by the first search, best first
    seen: list[str]  # ids of the sources checked so far
    rewritten: bool  # the one retry was used
    stuck: bool  # and found nothing new
    maybe: list[Source]  # rejected, but with a sentence that comes close
    unsure: bool  # the sources are only such ones
    wrong: list[str]  # statements of the draft that the sources don't say
    repeated: bool  # the correction changed nothing
    draft: str
    cited: list[Source]  # the sources the draft cites
    problem: str  # what is wrong with the draft; empty if nothing
    corrections: int
    # results
    shortcut: Shortcut | None
    reuse: Reusable | None
    sources: list[Source]
    database: list[PartReport]  # every query behind an orders answer, and the validator's verdict
    reply: str
    outcome: Outcome
    timings_ms: dict[str, int]


class ChatState(TypedDict, total=False):
    """Of the graph for a whole message."""

    # input
    message: str
    role: str
    customer_id: str | None
    username: str
    conversation_id: str | None
    memory: Memory
    # steps
    guard_score: float
    topics: list[Question]
    parts: list[Part]
    answers: list[PartState]  # one per part
    # results
    sources: list[Source]
    database: list[PartReport]
    reply: str
    outcome: Outcome
    timings_ms: dict[str, int]


_listener: ContextVar[Callable[[dict[str, Any]], None] | None] = ContextVar("listener", default=None)
_position: ContextVar[tuple[int, int]] = ContextVar("position", default=(1, 1))


def listen(listener: Callable[[dict[str, Any]], None]) -> None:
    """Gets every step of the current question, from any graph started from here."""
    _listener.set(listener)


@contextmanager
def working_on(part: int, parts: int) -> Iterator[None]:
    """Steps shown inside the block belong to this part of the question."""
    token = _position.set((part, parts))
    try:
        yield
    finally:
        _position.reset(token)


def position() -> dict[str, int]:
    """Which part of the question is being answered, for a log line."""
    part, parts = _position.get()
    return {"part": part, "parts": parts}


def show(stage: str) -> None:
    """Tell the user what is happening, if anyone listens."""
    track("working on", "DEBUG", stage.replace("_", " "), **position())
    if listener := _listener.get():
        part, parts = _position.get()
        listener({"type": "progress", "stage": stage, "part": part, "parts": parts})
