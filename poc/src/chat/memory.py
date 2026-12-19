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

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Self

import openai
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from .clients import ServiceError
from .prompts import (
    MEMORY_ANSWER_PROMPT,
    NOT_IN_MEMORY_REPLY,
    SUMMARY_PROMPT,
    UNDERSTAND_PROMPT,
)
from .trace import llm_use, trace

log = logging.getLogger("chat")

MAX_TURN_CHARS = 1500  # of a message or an answer; a long list would push out everything else
MAX_USER_NOTES = 20
MAX_DISCUSSED_NOTES = 30
USER_TITLE, DISCUSSED_TITLE = "About the user:", "Discussed:"


class Turn(BaseModel):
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
        return (
            f"<previous_conversations>\n{self.previous or 'none'}\n</previous_conversations>\n"
            f"<earlier_in_this_conversation>\n{self.earlier or 'nothing'}\n</earlier_in_this_conversation>\n"
            f"<latest_turns>\n{format_turns(self.turns) or 'none, this is the first message'}\n</latest_turns>"
        )


def _short(text: str) -> str:
    return text if len(text) <= MAX_TURN_CHARS else f"{text[:MAX_TURN_CHARS]} [...]"


def format_turns(turns: list[Turn]) -> str:
    return "\n\n".join(f"User: {_short(t.message)}\nAssistant: {_short(t.answer)}" for t in turns)


# What the LLM fills in. The limits only stop a runaway output.


class Topic(BaseModel):
    # One source per topic makes it split a message that needs two. The router has the last word,
    # except for what was said.
    source: Literal["sales records", "company rules", "what was said", "the user", "small talk"]
    question: str
    heading: str


class Understood(BaseModel):
    refers_to: str  # it works out "it" and "they" before it rewrites
    topics: list[Topic] = Field(min_length=1, max_length=12)


class MemoryAnswer(BaseModel):
    kind: Literal["the user tells something", "in the memory", "not in the memory"]
    answer: str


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
        def step(prompt: ChatPromptTemplate, schema: type[BaseModel], max_tokens: int) -> Runnable:
            return prompt | build_llm(max_tokens, temperature=0).with_structured_output(
                schema, method="json_schema", include_raw=True)

        self._understand = step(UNDERSTAND_PROMPT, Understood, 900)
        self._answer = step(MEMORY_ANSWER_PROMPT, MemoryAnswer, 400)
        self._summarize = step(SUMMARY_PROMPT, NewTurns, 1200)

    @staticmethod
    async def _ask(name: str, chain: Runnable, logged: dict[str, Any], **inputs: str) -> Any | None:
        """What the LLM filled in. None if its output was cut off."""
        with trace().step("llm", name, **logged) as step:
            try:
                result = await chain.ainvoke(inputs)
            except openai.OpenAIError as e:
                raise ServiceError("LLM Gateway", e) from e
            step.llm = llm_use(result["raw"])
            if result["parsed"] is None:
                log.warning("%s gave no valid result: %r", name, result["parsing_error"])
                step.error = "no valid result"
                step.output = {"text": result["raw"].text}
            else:
                step.output = result["parsed"].model_dump(mode="json")
        return result["parsed"]

    async def understand(self, message: str, memory: Memory) -> list[Topic]:
        """The message as complete questions, one per topic. If that fails, the message itself."""
        understood = await self._ask(
            "understand", self._understand,
            {"previous": memory.previous, "earlier": memory.earlier, "turns": len(memory.turns)},
            memory=memory.as_text(), message=message)
        topics = [t for t in understood.topics if t.question.strip()] if understood else []
        return topics or [Topic(source="sales records", question=message, heading="")]

    async def answer(self, question: str, memory: Memory) -> tuple[str, bool]:
        """(reply, whether the memory had the answer)."""
        result = await self._ask(
            "answer_from_memory", self._answer, {"question": question},
            memory=memory.as_text(), question=question)
        if result is None or result.kind == "not in the memory" or not result.answer.strip():
            return NOT_IN_MEMORY_REPLY, False
        return result.answer.strip(), True

    async def summarize(self, summary: str, newer: str, turns: list[Turn]) -> str | None:
        """The summary with what came after it: a summary of newer turns, and the turns
        themselves. None if the LLM gave no valid one; the old one should be kept then."""
        notes, later = Notes.parse(summary), Notes.parse(newer)
        notes.discuss(later.discussed)
        # The later facts go through the LLM: they may replace older ones.
        told = [Turn(message=f"About me: {fact}", answer="Noted.") for fact in later.about_the_user]
        if not told and not turns:
            return notes.as_text()
        known = "\n".join(f"{i}. {n}" for i, n in enumerate(notes.about_the_user, start=1))
        new = await self._ask("summarize", self._summarize, {}, facts=known or "none yet",
                              turns=format_turns([*told, *turns]))
        if new is None:
            return None
        notes.add(new)
        return notes.as_text()
