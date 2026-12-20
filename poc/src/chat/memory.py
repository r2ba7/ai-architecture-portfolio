"""What the assistant remembers, and how a message is understood with it.

The Backend stores the memory and sends it with every message:

    previous  summary of the user's previous conversations
    earlier   summary of this conversation's turns before the latest ones
    turns     the latest turns, word for word

- understand: rewrites the message so that it makes sense without the memory, and splits it into
  its topics. Only this step and `answer` see the memory; the agents get finished questions.
- answer: questions about the conversations themselves ("what's my name?").
- summarize: adds turns to a summary. The Backend calls it in the background.

Who the user is and what they may see never comes from here, only from the login token.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Self

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from monitoring.track import stage

from . import prompts
from .llm_step import LLMStep
from .prompts import MEMORY_TEXTS, NOT_IN_MEMORY_REPLY, TURN_TEXTS

MAX_TURN_CHARS = 1500  # of a message or an answer; a long list would push out everything else
MAX_USER_NOTES = 20
MAX_DISCUSSED_NOTES = 30
USER_TITLE, DISCUSSED_TITLE = "About the user:", "Discussed:"


class Turn(BaseModel):
    number: int | None = None  # in its conversation, from 1
    message: str
    answer: str


class Memory(BaseModel):
    previous: str = ""
    earlier: str = ""
    turns: list[Turn] = []

    @property
    def empty(self) -> bool:
        return not (self.previous or self.earlier or self.turns)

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


class Topic(BaseModel):
    # One source per topic makes it split a message that needs two. The router has the last word,
    # except for what was said.
    source: Literal["sales records", "company rules", "what was said", "their login", "the user",
                    "small talk"]
    question: str
    heading: str


class Understood(BaseModel):
    refers_to: str  # it works out "it" and "they" before it rewrites
    topics: list[Topic] = Field(min_length=1, max_length=12)


class MemoryAnswer(BaseModel):
    """It looks before it answers, and judges the answer last: the other way round, it often found the
    right message and still said that there was none."""

    asks_about: Literal["the first message", "the latest message", "other messages", "something else"]
    evidence: str
    answer: str
    kind: Literal["from the memory", "not in the memory", "confirmation", "about access"]


class AskedQuestion(BaseModel):
    question: str
    result: str
    kind: Literal["company", "our conversation", "not answered", "other"]


class UserFact(BaseModel):
    fact: str
    kind: Literal["personal", "access"]
    replaces: int


class NewTurns(BaseModel):
    """The LLM labels everything and code leaves out what shouldn't be remembered: a small model
    is better at the first than at the second."""

    questions: list[AskedQuestion] = Field(max_length=15)
    facts: list[UserFact] = Field(max_length=10)


# Each prompt with the form the LLM fills in.
UNDERSTAND = prompts.UNDERSTAND_PROMPT.with_output(Understood)
MEMORY_ANSWER = prompts.MEMORY_ANSWER_PROMPT.with_output(MemoryAnswer)
SUMMARIZE = prompts.SUMMARY_PROMPT.with_output(NewTurns)


@dataclass
class Notes:
    """A summary as a list of short notes. The LLM only writes new ones and code does the rest, so an
    old note can't get lost by being rewritten. If there are too many, the oldest are dropped."""

    about_the_user: list[str]
    discussed: list[str]

    @classmethod
    def parse(cls, text: str) -> Self:
        notes: dict[str, list[str]] = {USER_TITLE: [], DISCUSSED_TITLE: []}
        current = notes[DISCUSSED_TITLE]
        for line in text.splitlines():
            if line in notes:
                current = notes[line]
            elif line.strip():
                current.append(line.removeprefix("- ").strip())
        return cls(*notes.values())

    def as_text(self) -> str:
        sections = ((USER_TITLE, self.about_the_user), (DISCUSSED_TITLE, self.discussed))
        return "\n".join(
            "\n".join([title, *(f"- {note}" for note in notes)]) for title, notes in sections if notes)

    def add(self, new: NewTurns) -> None:
        facts = [f for f in new.facts if f.kind == "personal" and f.fact.strip()]
        outdated = {f.replaces for f in facts}
        kept = [n for i, n in enumerate(self.about_the_user, start=1) if i not in outdated]
        self.about_the_user = _join(kept, [f.fact for f in facts], MAX_USER_NOTES)
        self.discuss([f"{q.question.strip(' .')}: {q.result}" for q in new.questions
                      if q.kind == "company" and q.result.strip()])

    def discuss(self, notes: list[str]) -> None:
        self.discussed = _join(self.discussed, notes, MAX_DISCUSSED_NOTES)


def _join(old: list[str], new: list[str], limit: int) -> list[str]:
    one_line = (" ".join(n.split()) for n in new)
    return list(dict.fromkeys([*old, *one_line]))[-limit:]


class Remembering:
    def __init__(self, build_llm: Callable[..., ChatOpenAI]) -> None:
        self._understand = LLMStep("understand", UNDERSTAND, build_llm, 900)
        self._answer = LLMStep("answer_from_memory", MEMORY_ANSWER, build_llm, 400)
        self._summarize = LLMStep("summarize", SUMMARIZE, build_llm, 1200)

    async def understand(self, message: str, memory: Memory) -> list[Topic]:
        """The message as complete questions, one per topic. If that fails, the message itself."""
        with stage("rewrite and split", earlier_turns=len(memory.turns)) as line:
            understood = await self._understand(
                {"previous": memory.previous, "earlier": memory.earlier, "turns": len(memory.turns)},
                memory=memory.as_text(), message=message)
            topics = [t for t in understood.topics if t.question.strip()] if understood else []
            if not topics:
                line.set("ERROR", "gave no result, so the message is used as it is")
            elif len(topics) == 1:
                line.set("INFO", f"not split, about {topics[0].source}")
            else:
                line.set("INFO", f"split into {len(topics)}: " + ", ".join(t.source for t in topics))
        return topics or [Topic(source="sales records", question=message, heading="")]

    async def answer(self, question: str, memory: Memory) -> tuple[str, bool]:
        """(reply, whether the memory had the answer)."""
        result = await self._answer(
            {"question": question},
            memory=memory.as_text(), question=question)
        # The model sometimes promises to remember a question that the memory has no answer to.
        confused = (result and result.kind == "confirmation" and question.strip().endswith("?")
                    and result.evidence.strip(' ."').lower() in ("", "none"))
        if result is None or result.kind == "not in the memory" or confused or not result.answer.strip():
            return NOT_IN_MEMORY_REPLY, False
        return result.answer.strip(), True

    async def summarize(self, summary: str, newer: str, turns: list[Turn]) -> str | None:
        """The summary with what came after it: a summary of newer turns, and the turns
        themselves. None if the LLM gave no valid one; the old one should be kept then."""
        notes, later = Notes.parse(summary), Notes.parse(newer)
        notes.discuss(later.discussed)
        # The later facts go through the LLM: they may replace older ones.
        told = [Turn(message=TURN_TEXTS["fact_as_turn"].format(fact=fact),
                     answer=TURN_TEXTS["fact_answer"]) for fact in later.about_the_user]
        if not told and not turns:
            return notes.as_text()
        known = "\n".join(f"{i}. {n}" for i, n in enumerate(notes.about_the_user, start=1))
        new = await self._summarize({}, facts=known or TURN_TEXTS["no_facts"],
                                    turns=format_turns([*told, *turns]))
        if new is None:
            return None
        notes.add(new)
        return notes.as_text()
