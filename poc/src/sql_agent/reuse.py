"""Can an earlier question be reused for this one? Qwen answers with one letter.

    same       only names, numbers or dates differ (documents: nothing differs)
    close      about the same thing, but the answer needs an edit (only the SQL agent)
    different  of no use

The document agent asks only same or different (TWO_LETTERS).

The probability of the letters is the confidence. Unsure means one step down: "same" becomes
"close", and "close" becomes "different", because a wrong "same" is a wrong answer and a wrong
"different" only costs time. Used by the SQL agent and the document agent, each with a prompt of its
own. Measured with scripts/test_same_question.py.
"""

import math
from dataclasses import dataclass
from typing import Any

import openai
from langchain_core.messages import AIMessage, BaseMessage

from . import settings
from .llm import GatewayChat, LLMUnavailable
from .schemas import Reusable

LETTERS: dict[str, Reusable] = {"A": "same", "B": "close", "C": "different"}  # as in SAME_QUERY
TWO_LETTERS: dict[str, Reusable] = {"A": "same", "B": "different"}  # as in SAME_ANSWER_PROMPT


@dataclass(frozen=True)
class Reuse:
    verdict: Reusable
    probabilities: dict[str, float]  # of the three verdicts; empty if the provider reports none


async def judge_reuse(
    llm: GatewayChat, messages: list[BaseMessage], min_same: float = settings.REUSE_MIN_SAME,
    letters: dict[str, Reusable] = LETTERS,
) -> tuple[Reuse, AIMessage]:
    """Raises LLMUnavailable."""
    try:
        message = await llm.bind(
            logprobs=True, top_logprobs=20, max_tokens=1, temperature=0,
            extra_body={"cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}},
        ).ainvoke(messages)
    except openai.APIError as e:
        raise LLMUnavailable(f"LLM Gateway call failed ({type(e).__name__})") from e
    return read_reuse(message, min_same, letters), message


def read_reuse(
    message: AIMessage, min_same: float = settings.REUSE_MIN_SAME, letters: dict[str, Reusable] = LETTERS,
) -> Reuse:
    found = letter_probabilities(message, letters)
    if found:
        by_verdict = {letters[letter]: p for letter, p in found.items()}
        if "close" not in by_verdict:
            return Reuse("same" if by_verdict["same"] >= min_same else "different", by_verdict)
        return Reuse(decide(by_verdict, min_same), by_verdict)
    # Without probabilities it can't be sure, so one step down.
    written = letters.get(message.text.strip()[:1].upper(), "different")
    if written != "same":
        return Reuse("different", {})
    return Reuse("close" if "close" in letters.values() else "different", {})


def decide(
    probabilities: dict[str, float], min_same: float = settings.REUSE_MIN_SAME,
    min_close: float = settings.REUSE_MIN_CLOSE,
) -> Reusable:
    if probabilities["same"] >= min_same:
        return "same"
    if probabilities["same"] + probabilities["close"] >= min_close:
        return "close"
    return "different"


def letter_probabilities(message: AIMessage, letters: Any) -> dict[str, float]:
    """How likely each letter was as the answer. Empty if the provider doesn't say it."""
    content = (message.response_metadata.get("logprobs") or {}).get("content") or []
    weights = dict.fromkeys(letters, 0.0)
    for token in (content[0].get("top_logprobs") or []) if content else []:
        letter = token["token"].strip()
        if letter in weights:
            weights[letter] += math.exp(token["logprob"])
    total = sum(weights.values())
    return {letter: w / total for letter, w in weights.items()} if total else {}
