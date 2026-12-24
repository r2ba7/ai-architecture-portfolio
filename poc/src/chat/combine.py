"""One reply from the answers to several questions.

    put_together    code numbers the sources throughout and puts each answer under its heading
    Combiner        Qwen (settings.COMBINE_PROVIDER) writes these answers as one text. Code compares it with them: every number
                    and source must still be there and none may be new. If anything is different, or
                    the LLM doesn't answer, the user gets the version with headings.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

from pydantic import BaseModel

from monitoring.track import stage
from sql_agent.llm import GatewayChat

from . import settings
from .checks import CITATION_RE, LIST_NUMBER_RE, NUMBER_RE, cited_numbers, numbers, renumber_citations, unknown_numbers
from .clients import ServiceError
from .llm_step import LLMStep
from .prompts import COMBINE_PROMPT, COMBINE_TEXTS
from .retrieval import Source
from .state import Part, PartState

log = logging.getLogger("chat")


class Combined(BaseModel):
    reply: str


COMBINE = COMBINE_PROMPT.with_output(Combined)


@dataclass(frozen=True)
class Section:
    heading: str
    question: str
    answer: str


def put_together(parts: list[Part], answers: list[PartState]) -> tuple[list[Section], list[Source]]:
    sections: list[Section] = []
    sources: list[Source] = []
    for part, answer in zip(parts, answers):
        own = answer.get("sources", [])
        new = {s.number: len(sources) + i for i, s in enumerate(own, start=1)}
        sources += [replace(s, number=new[s.number]) for s in own]
        sections.append(Section(part.heading.strip() or part.question, part.question,
                                renumber_citations(answer["reply"], new)))
    return sections, sources


def with_headings(sections: list[Section]) -> str:
    return "\n\n".join(f"{s.heading}\n{s.answer}" for s in sections)


def as_input(sections: list[Section]) -> str:
    return "\n\n".join(
        COMBINE_TEXTS["answer"].format(question=s.question, answer=s.answer) for s in sections)


def difference(reply: str, sections: list[Section]) -> str:
    """What the combined reply lost or added. Empty if nothing."""
    given = "\n".join(s.answer for s in sections)
    digits = {n for n in NUMBER_RE.findall(LIST_NUMBER_RE.sub("", CITATION_RE.sub("", given)))}
    kept = numbers(CITATION_RE.sub("", reply))
    if lost := sorted(n for n in digits if not numbers(n) <= kept):
        return f"lost numbers: {len(lost)}"
    if new := unknown_numbers(reply, CITATION_RE.sub("", given), *(s.question for s in sections)):
        return f"new numbers: {len(new)}"
    if cited_numbers(reply) != cited_numbers(given):
        return "other sources"
    return "" if reply.strip() else "empty"


class Combiner:
    def __init__(self, build_llm: Callable[..., GatewayChat]) -> None:
        self._combine = LLMStep("combine", COMBINE, partial(build_llm, provider=settings.COMBINE_PROVIDER or None),
                                settings.COMBINE_MAX_TOKENS)

    async def __call__(self, message: str, sections: list[Section]) -> tuple[str, str]:
        """The reply, and how it was made: combined, or under headings because the answers are long, the
        LLM is unavailable, or code rejected its text."""
        plain = with_headings(sections)
        with stage("one reply from several answers") as line:
            if len(plain) > settings.COMBINE_MAX_CHARS:
                line.set("INFO", "long answers stay under their headings")
                return plain, "long"
            try:
                result = await self._combine(
                    {"answers": len(sections)}, message=message, answers=as_input(sections))
            except ServiceError as e:
                log.error("%s: %r", e, e.__cause__)
                line.set("ERROR", "the LLM is unavailable, so each answer is under its heading")
                return plain, "unavailable"
            problem = difference(result.reply, sections) if result else "no valid result"
            if problem:
                line.set("WARNING", f"rejected ({problem}), so each answer is under its heading")
                return plain, "rejected"
            line.set("INFO", f"{len(sections)} answers in one text, all numbers and sources kept")
            return result.reply.strip(), "combined"
