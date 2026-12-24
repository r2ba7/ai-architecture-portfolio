"""Can an earlier question be reused for this one? Qwen answers with one letter.

    same       only names, numbers or dates differ (documents: nothing differs)
    different  anything else

The probability of "same" is the confidence. Below the limit it is "different", because a wrong
"same" is a wrong answer and a wrong "different" only costs time. Used by the SQL agent and the
document agent, each with a prompt of its own. Measured with evals/scripts/test_same_question.py.
"""

import math
from dataclasses import dataclass
from typing import Any

import openai
from langchain_core.messages import AIMessage, BaseMessage

from . import settings
from .llm import GatewayChat, LLMUnavailable
from .schemas import Reusable

TWO_LETTERS: dict[str, Reusable] = {"A": "same", "B": "different"}  # as in SAME_QUERY and SAME_ANSWER_PROMPT


@dataclass(frozen=True)
class Reuse:
    verdict: Reusable
    probabilities: dict[str, float]  # of the two verdicts; empty if the provider reports none


async def judge_reuse(
    llm: GatewayChat, messages: list[BaseMessage], min_same: float = settings.REUSE_MIN_SAME,
    letters: dict[str, Reusable] = TWO_LETTERS,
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
    message: AIMessage, min_same: float = settings.REUSE_MIN_SAME, letters: dict[str, Reusable] = TWO_LETTERS,
) -> Reuse:
    found = letter_probabilities(message, letters)
    if found:
        by_verdict = {letters[letter]: p for letter, p in found.items()}
        return Reuse("same" if by_verdict["same"] >= min_same else "different", by_verdict)
    # Without probabilities it can't be sure, so different.
    return Reuse("different", {})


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
