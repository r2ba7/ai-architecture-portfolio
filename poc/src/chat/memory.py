"""What the assistant remembers, and how a message is understood with it.

The Backend stores the memory and sends it with every message:

    previous  summary of the user's previous conversations
    earlier   summary of this conversation's turns before the latest ones
    turns     the latest turns, word for word

- rewrite: makes the message understandable without the memory, in the words our documents and
  data use. Only this step sees the memory; the agents get finished questions.
- split: one related request or several separate ones? Its own LLM call, without the memory.
  Neither step decides anything: the router chooses the place, and only then is a documents or
  database question checked for what is missing (clarify, in graph.py).
- answer: the conversation step. A question about what was said ("what did I ask first?") is
  answered only from the user's latest messages, which the Backend reads for it.
- summarize: adds turns to a summary. The Backend calls it in the background.

Who the user is and what they may see never comes from here, only from the login token.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Self

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from monitoring.track import stage

from . import prompts
from .llm_step import LLMStep
from .prompts import MEMORY_TEXTS, NOT_IN_MEMORY_REPLY, RECENT_TEXTS, REPEATS, TURN_TEXTS

MAX_TURN_CHARS = 1500  # of a message or an answer; a long list would push out everything else
MAX_LINES = 40  # of one conversation's summary: the oldest go first


class Asked(BaseModel):
    query: str  # the request that missed something
    ask: str  # what the assistant asked the user for
    asks_for: str = ""  # product, order, customer, supplier, shipper, employee or date


class Turn(BaseModel):
    number: int | None = None  # in its conversation, from 1
    message: str
    answer: str
    asked: list[Asked] = []  # what the answer asked the user back, if it did


class Memory(BaseModel):
    previous: str = ""
    earlier: str = ""
    turns: list[Turn] = []
    facts: list[str] = []  # what the user said about themselves (memory.user_facts), oldest first

    @property
    def empty(self) -> bool:
        return not (self.previous or self.earlier or self.turns)

    def turns_text(self) -> str:
        """The latest turns alone, numbered."""
        numbers = [t.number or i for i, t in enumerate(self.turns, start=1)]
        return _numbered(numbers, self.turns) or MEMORY_TEXTS["no_turns"]

    def as_text(self) -> str:
        numbers = [t.number or i for i, t in enumerate(self.turns, start=1)]
        earlier = self.earlier or MEMORY_TEXTS["no_earlier"]
        if self.earlier and numbers and numbers[0] > 1:
            earlier = MEMORY_TEXTS["earlier"].format(until=numbers[0] - 1, earlier=earlier)
        return MEMORY_TEXTS["memory"].format(
            previous=self.previous or MEMORY_TEXTS["no_previous"], earlier=earlier,
            turns=_numbered(numbers, self.turns) or MEMORY_TEXTS["no_turns"])


def _short(text: str) -> str:
    return text if len(text) <= MAX_TURN_CHARS else f"{text[:MAX_TURN_CHARS]} [...]"


def _numbered(numbers: list[int], turns: list[Turn]) -> str:
    def position(number: int) -> str:
        first, latest = number == 1, number == numbers[-1]
        name = "only" if first and latest else "first" if first else "latest" if latest else None
        return MEMORY_TEXTS[name] if name else ""

    return "\n\n".join(MEMORY_TEXTS["turn"].format(
        number=n, position=position(n), message=_short(t.message), answer=_short(t.answer))
        for n, t in zip(numbers, turns))


def format_turns(turns: list[Turn]) -> str:
    return "\n\n".join(TURN_TEXTS["turn"].format(
        message=_short(t.message), answer=_short(t.answer)) for t in turns)


# What the LLM fills in. The limits only stop a runaway output.


class Rewritten(BaseModel):
    refers_to: str  # it works out "it" and "they" before it rewrites
    message: str


class Question(BaseModel):
    question: str
    heading: str


class Split(BaseModel):
    questions: list[Question] = Field(min_length=1, max_length=12)


class Clarity(BaseModel):
    """Binary: does the question name everything its answer depends on? If not, `ask` is what to
    ask the user back, and the question goes to no place."""

    complete: bool
    ask: str


class ConversationAnswer(BaseModel):
    """It looks before it answers, and judges the answer last: the other way round, it often found the
    right message and still said that there was none."""

    asks_about: Literal["the first message", "the latest message", "other messages", "something else"]
    evidence: str
    answer: str
    found: bool


class Said(BaseModel):
    """One of the user's latest messages, from the Backend (ops_assistant/routes/internal.py)."""

    conversation: int  # 1 = the oldest conversation among them
    current: bool
    turn: int
    sent_at: str
    message: str
    answer: str


def said_text(messages: list[Said]) -> str:
    """Grouped by conversation, oldest first, each message numbered as in its conversation."""
    if not messages:
        return RECENT_TEXTS["none"]
    groups: list[str] = []
    for i, m in enumerate(messages):
        if i == 0 or m.conversation != messages[i - 1].conversation:
            groups.append(RECENT_TEXTS["current" if m.current else "earlier"].format(
                number=m.conversation, date=m.sent_at[:10]))
        groups.append(RECENT_TEXTS["message"].format(
            turn=m.turn, sent_at=m.sent_at, message=_short(m.message), answer=_short(m.answer)))
    return "\n\n".join(groups)


class NewHighlights(BaseModel):
    """Free short lines, no fixed fields: a small model leaves out less when it only writes lines."""

    lines: list[str] = Field(max_length=15)
    replaces: list[int] = Field(default_factory=list, max_length=10)  # numbers of kept lines


# Each prompt with the form the LLM fills in.
REWRITE_MESSAGE = prompts.REWRITE_MESSAGE_PROMPT.with_output(Rewritten)
SPLIT = prompts.SPLIT_PROMPT.with_output(Split)
CLARIFY = prompts.CLARIFY_PROMPT.with_output(Clarity)
CONVERSATION_ANSWER = prompts.CONVERSATION_PROMPT.with_output(ConversationAnswer)
SUMMARIZE = prompts.SUMMARY_PROMPT.with_output(NewHighlights)


def highlight_lines(summary: str) -> list[str]:
    """The lines of a summary. Titles of the older form ("About the user:") are skipped."""
    return [line.removeprefix("- ").strip() for line in summary.splitlines()
            if line.strip() and not line.rstrip().endswith(":")]


def as_summary(lines: list[str]) -> str:
    return "\n".join(f"- {line}" for line in lines)


def _join(old: list[str], new: list[str], limit: int) -> list[str]:
    one_line = (" ".join(n.split()) for n in new)
    return list(dict.fromkeys([*old, *(n for n in one_line if n)]))[-limit:]


def repeats(rewritten: str, message: str, memory: Memory) -> str | None:
    """The earlier message that the rewritten one is a copy of, although the user wrote something
    else. The answer would only be the earlier one again."""

    def words(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    asked = words(rewritten)
    if asked == words(message):
        return None
    return next((t.message.strip() for t in reversed(memory.turns) if words(t.message) == asked), None)


class Remembering:
    def __init__(self, build_llm: Callable[..., ChatOpenAI]) -> None:
        self._rewrite = LLMStep("rewrite", REWRITE_MESSAGE, build_llm, 600)
        self._split = LLMStep("split", SPLIT, build_llm, 700)
        self._answer = LLMStep("answer_from_conversations", CONVERSATION_ANSWER, build_llm, 400)
        self._summarize = LLMStep("summarize", SUMMARIZE, build_llm, 1200)

    async def understand(self, message: str, memory: Memory) -> list[Question]:
        """The message rewritten with the memory, then split into separate requests: two steps, each
        with its own LLM call. If a step fails, the message as it was before that step."""
        rewritten = await self.rewrite(message, memory)
        return await self.split(rewritten)

    async def rewrite(self, message: str, memory: Memory) -> str:
        with stage("rewrite", earlier_turns=len(memory.turns)) as line:
            text = await self._rewritten(message, memory)
            if text and (repeated := repeats(text, message, memory)):
                text = await self._rewritten(message, memory, REPEATS.format(question=repeated))
                if text and repeats(text, message, memory):  # then both together say what is meant
                    text = f"{repeated} {message.strip()}"
            if not text:
                line.set("ERROR", "gave no result, so the message is used as it is")
            else:
                line.set("INFO", "unchanged" if text.strip() == message.strip() else "rewritten")
        return text or message

    async def _rewritten(self, message: str, memory: Memory, note: str = "") -> str:
        result = await self._rewrite(
            {"previous": memory.previous, "earlier": memory.earlier, "turns": len(memory.turns)},
            memory=memory.as_text(), message=message, note=note)
        return result.message.strip() if result else ""

    async def split(self, message: str) -> list[Question]:
        with stage("split") as line:
            result = await self._split({}, message=message)
            questions = [q for q in result.questions if q.question.strip()] if result else []
            if not questions:
                line.set("ERROR", "gave no result, so the message is one question")
            else:
                line.set("INFO", "one request" if len(questions) == 1 else f"{len(questions)} requests")
        return questions or [Question(question=message, heading="")]

    async def answer(self, question: str, messages: list[Said]) -> tuple[str, bool]:
        """(reply, whether the messages had the answer). Only from these messages, nothing else."""
        if not messages:
            return NOT_IN_MEMORY_REPLY, False
        result = await self._answer(
            {"question": question, "messages": len(messages)},
            messages=said_text(messages), question=question)
        no_evidence = result is not None and result.evidence.strip(' ."').lower() in ("", "none")
        if result is None or not result.found or no_evidence or not result.answer.strip():
            return NOT_IN_MEMORY_REPLY, False
        return result.answer.strip(), True

    async def summarize(self, summary: str, newer: str, turns: list[Turn]) -> str | None:
        """The summary with what came after it: a summary of newer turns, and the turns
        themselves. None if the LLM gave no valid one; the old one should be kept then."""
        kept = _join(highlight_lines(summary), highlight_lines(newer), MAX_LINES)
        if not turns:
            return as_summary(kept)
        numbered = "\n".join(f"{i}. {line}" for i, line in enumerate(kept, start=1))
        block = f"<kept_highlights>\n{numbered}\n</kept_highlights>\n\n" if numbered else ""
        new = await self._summarize({}, kept=block, turns=format_turns(turns))
        if new is None:
            return None
        untrue = set(new.replaces)
        kept = [line for i, line in enumerate(kept, start=1) if i not in untrue]
        return as_summary(_join(kept, new.lines, MAX_LINES))
