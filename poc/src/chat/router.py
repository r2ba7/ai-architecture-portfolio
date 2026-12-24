"""The router: which part of the system should answer a question? Documents, the order database, the
conversation (what was said before) or none.

Qwen answers with one letter instead of a sentence. That is a single step for the model, about
0.13 s, and the probability of each letter says how sure it is. The prompt describes each place
itself (an overview of the sources, overview.py, was measured worse: 856/1064 against 1030). It can't know our customers and products, so code looks
up the names in the question and tells it what they are, as information. Measured with
evals/scripts/test_guard_and_router.py.
"""

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import openai
from langchain_core.messages import AIMessage

from monitoring.track import stage
from sql_agent.llm import GatewayChat
from sql_agent.reuse import letter_probabilities

from . import settings
from .clients import ServiceError
from .llm_step import template
from .names import FOR_CUSTOMERS, FOR_STAFF, NameList
from .overview import Overview
from .prompts import ROUTE_PROMPT, ROUTE_TEXTS
from .trace import llm_use, prompt_log, trace

log = logging.getLogger("chat")

Route = Literal["documents", "orders", "memory", "other"]
# As in ROUTE_PROMPT. "memory": the conversation, what was said before.
LETTERS: dict[str, Route] = {"A": "documents", "B": "orders", "C": "memory", "D": "other"}
PLACES: dict[Route, str] = {"documents": "documents", "orders": "database", "memory": "the conversation",
                            "other": "nothing to look up"}


@dataclass(frozen=True)
class Choice:
    place: Route
    probability: float | None  # None: the provider doesn't report probabilities
    provider: str
    names: dict[str, str] = field(default_factory=dict)  # found in the question, with what each is

    @property
    def sure(self) -> bool:
        return self.probability is None or self.probability >= settings.ROUTE_MIN_PROBABILITY


class Router:
    def __init__(self, build_llm: Callable[..., GatewayChat], names: NameList, overview: Overview) -> None:
        self._names, self._overview = names, overview
        self._template, self._llm = template(ROUTE_PROMPT), build_llm(max_tokens=1, temperature=0)
        self._chain = self._template | self._llm.bind(logprobs=True, top_logprobs=20)

    async def route(self, question: str, role: str) -> Choice:
        with stage("router") as line, trace().step("route", "router", question=question) as step:
            names, overview = await asyncio.gather(self._find_names(question, role), self._overview_for(role))
            inputs = {"message": question, "names": name_lines(names)} | overview
            step.prompt = prompt_log(self._template.format_messages(**inputs), self._llm, logprobs=True)
            try:
                message = await self._chain.ainvoke(inputs)
            except openai.OpenAIError as e:
                raise ServiceError("LLM Gateway", e) from e
            use = step.llm = llm_use(message, ROUTE_PROMPT)
            letter, probability = read_letter(message)
            step.output = {"route": LETTERS[letter], "probability": probability, "provider": use.provider,
                           "names": names}
            choice = Choice(LETTERS[letter], probability, use.provider, names)
            sure = "" if probability is None else f" ({probability:.0%} sure)"
            line.set("INFO" if choice.sure else "WARNING",
                     f"{PLACES[choice.place]}{sure}", names_found=len(names))
        return choice


    async def _overview_for(self, role: str) -> dict[str, str]:
        """Only if the prompt has a place for it: the measured prompt describes the places itself."""
        return {"overview": await self._overview.text(role)} if "{overview}" in ROUTE_PROMPT.system else {}

    async def _find_names(self, question: str, role: str) -> dict[str, str]:
        try:
            known = await self._names.get()
        except ServiceError as e:
            log.warning("Routing without the list of names: %s", e)
            return {}
        return known.find(question, FOR_CUSTOMERS if role == "customer" else FOR_STAFF)


def name_lines(names: dict[str, str]) -> str:
    if not names:
        return ""
    lines = "\n".join(ROUTE_TEXTS["name"].format(name=n, kind=k) for n, k in names.items())
    return ROUTE_TEXTS["names"].format(lines=lines)


def read_letter(message: AIMessage) -> tuple[str, float | None]:
    """The most likely of the letters, and its probability among them."""
    if found := letter_probabilities(message, LETTERS):
        best = max(found, key=found.__getitem__)
        return best, found[best]
    written = message.text.strip()[:1].upper()  # no probabilities, only the answer
    if written not in LETTERS:
        raise ServiceError("LLM Gateway", ValueError(f"no route in {message.text[:20]!r}"))
    return written, None
