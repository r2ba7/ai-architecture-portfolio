"""The router: which part of the system should answer a question?

Qwen answers with one letter instead of a sentence. That is a single step for the model, about
0.13 s, and the probability of each letter says how sure it is. It can't know our customers and
products, so code looks up the names in the question and tells it what they are. Measured with
scripts/test_guard_and_router.py.
"""

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import openai
from langchain_core.messages import AIMessage

from monitoring.track import stage
from sql_agent.llm import GatewayChat

from . import settings
from .clients import ServiceError
from .llm_step import template
from .names import FOR_CUSTOMERS, FOR_STAFF, NameList
from .prompts import ROUTE_PROMPT, ROUTE_TEXTS
from .trace import llm_use, trace

log = logging.getLogger("chat")

Route = Literal["documents", "orders", "other"]
LETTERS: dict[str, Route] = {"A": "documents", "B": "orders", "C": "other"}  # as in ROUTE_PROMPT
PLACES: dict[Route, str] = {"documents": "documents", "orders": "database", "other": "nothing to look up"}


@dataclass(frozen=True)
class Choice:
    place: Route
    probability: float | None  # None: the provider doesn't report probabilities
    provider: str

    @property
    def sure(self) -> bool:
        return self.probability is None or self.probability >= settings.ROUTE_MIN_PROBABILITY


class Router:
    def __init__(self, build_llm: Callable[..., GatewayChat], names: NameList) -> None:
        self._names = names
        self._chain = template(ROUTE_PROMPT) | build_llm(max_tokens=1, temperature=0).bind(
            logprobs=True, top_logprobs=20)

    async def route(self, question: str, role: str) -> Choice:
        with stage("router") as line, trace().step("route", "router", question=question) as step:
            names = await self._find_names(question, role)
            try:
                message = await self._chain.ainvoke({"message": question, "names": name_lines(names)})
            except openai.OpenAIError as e:
                raise ServiceError("LLM Gateway", e) from e
            use = step.llm = llm_use(message, ROUTE_PROMPT)
            letter, probability = read_letter(message)
            step.output = {"route": LETTERS[letter], "probability": probability, "provider": use.provider,
                           "names": names}
            choice = Choice(LETTERS[letter], probability, use.provider)
            sure = "" if probability is None else f" ({probability:.0%} sure)"
            line.set("INFO" if choice.sure else "WARNING",
                     f"{PLACES[choice.place]}{sure}", names_found=len(names))
        return choice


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
    weights = dict.fromkeys(LETTERS, 0.0)
    for token in _first_tokens(message):
        letter = token["token"].strip()
        if letter in weights:
            weights[letter] += math.exp(token["logprob"])
    if total := sum(weights.values()):
        best = max(weights, key=weights.__getitem__)
        return best, weights[best] / total
    written = message.text.strip()[:1].upper()  # no probabilities, only the answer
    if written not in LETTERS:
        raise ServiceError("LLM Gateway", ValueError(f"no route in {message.text[:20]!r}"))
    return written, None


def _first_tokens(message: AIMessage) -> list[dict[str, Any]]:
    """The candidates for the first token, with their log probabilities."""
    content = (message.response_metadata.get("logprobs") or {}).get("content") or []
    return content[0].get("top_logprobs") or [] if content else []
