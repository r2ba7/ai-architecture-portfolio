"""Judges 1 and 2: the SQL agent and the document agent, offline. They run after a test run has ended,
on what it saved, so none of their time or tokens is part of the agents' own numbers.

    faithful   RAGAS: the share of the answer's statements that the context supports. Passed at 100%
    relevant   RAGAS: how close the question the answer fits is to the one that was asked, 0 to 1
    complete   ours: is every part of the question answered? Yes or no

The two judges differ only in the context: passages of documents, or tables, queries and their results.
An answer that says it wasn't found, or that refuses, states nothing about the context: only `complete`
applies to it (was it really not there?).

RAGAS and this module use our own Qwen, directly: no text leaves the computer. RAGAS returns only a number,
so each of its calls is recorded as a step of the trace: every statement with its verdict and reason, the
question the answer fits, times and tokens.
"""

import hashlib
import os
from dataclasses import dataclass
from importlib.metadata import version

os.environ["RAGAS_DO_NOT_TRACK"] = "true"  # before the import: it would send usage data

import httpx
from openai import AsyncOpenAI
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, Faithfulness

from chat.settings import EMBEDDING_URL
from chat.trace import LLMUse, trace

from . import settings
from .llm import Asker, shorten
from .prompts import COMPLETE

RAGAS_VERSION = version("ragas")

# RAGAS's calls by the form they fill in: the names of their steps.
STATEMENTS, FAITHFUL, RELEVANT = "judge_statements", "judge_faithful", "judge_relevant"
STEPS = {"StatementGeneratorOutput": STATEMENTS, "NLIStatementOutput": FAITHFUL, "AnswerRelevanceOutput": RELEVANT}


@dataclass(frozen=True)
class AgentScore:
    faithful: float | None  # None: nothing was stated
    relevant: float | None
    complete: bool
    rationale: str

    @property
    def is_faithful(self) -> bool:
        return self.faithful is None or self.faithful > 0.999

    @property
    def passed(self) -> bool:
        return self.is_faithful and self.complete


def record(llm, prompts: dict[str, str]) -> None:
    """From now on every call of this LLM is a step of the current trace. prompts: RAGAS's instructions, by step."""
    generate = llm.agenerate

    async def agenerate(prompt: str, response_model):
        name = STEPS[response_model.__name__]
        with trace().step("llm", name) as step:
            result = await generate(prompt, response_model)
            step.output = result.model_dump(mode="json")
            usage = result._raw_response.usage  # instructor keeps the reply it read the form from
            step.llm = LLMUse(
                prompt_id=f"ragas.{name}", prompt_fingerprint=hashlib.sha256(prompts[name].encode()).hexdigest()[:12],
                provider="qwen", model=settings.MODEL, input_tokens=usage.prompt_tokens,
                cached_input_tokens=usage.prompt_tokens_details and usage.prompt_tokens_details.cached_tokens,
                output_tokens=usage.completion_tokens)
        return result

    llm.agenerate = agenerate


class OurEmbeddings(BaseRagasEmbedding):
    """The Embedding Service that the search uses too."""

    def __init__(self, http: httpx.AsyncClient) -> None:
        super().__init__()
        self._http = http

    def embed_text(self, text: str, **_) -> list[float]:
        return self._read(httpx.post(f"{EMBEDDING_URL}/embed", json={"texts": [text]}, timeout=60))

    async def aembed_text(self, text: str, **_) -> list[float]:
        return self._read(await self._http.post(f"{EMBEDDING_URL}/embed", json={"texts": [text]}))

    @staticmethod
    def _read(r: httpx.Response) -> list[float]:
        return r.raise_for_status().json()["vectors"][0]


class AgentJudge:
    def __init__(self, http: httpx.AsyncClient) -> None:
        self._ask = Asker(http)
        llm = llm_factory(
            settings.MODEL, client=AsyncOpenAI(base_url=f"{settings.QWEN_URL}/v1", api_key="not-needed",
                                               timeout=settings.TIMEOUT_S, max_retries=1),
            temperature=0, max_tokens=settings.MAX_OUTPUT_TOKENS,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        self._faithful = Faithfulness(llm=llm)
        # One question instead of three: at temperature 0 all three would be the same.
        self._relevant = AnswerRelevancy(llm=llm, embeddings=OurEmbeddings(http), strictness=1)
        record(llm, {STATEMENTS: self._faithful.statement_generator_prompt.instruction,
                     FAITHFUL: self._faithful.nli_statement_prompt.instruction,
                     RELEVANT: self._relevant.prompt.instruction})

    async def score(self, question: str, answer: str, context: list[str], *, answered: bool, role: str,
                    relevance: bool = True) -> AgentScore:
        context = fit(context)
        answer = shorten(answer, settings.MAX_ANSWER_CHARS)
        faithful = relevant = None
        if answered:
            faithful = (await self._faithful.ascore(
                user_input=question, response=answer,
                retrieved_contexts=context or [COMPLETE.texts["nothing"]])).value
            if relevance:
                relevant = (await self._relevant.ascore(user_input=question, response=answer)).value
        result = await self._ask("judge_complete", COMPLETE, role=role, question=question,
                                 context="\n\n".join(context) or COMPLETE.texts["nothing"], answer=answer)
        return AgentScore(faithful, relevant, result.complete, result.rationale)


def fit(pieces: list[str]) -> list[str]:
    """If they don't all fit, each gets the same share, so that a long one can't push out the others."""
    share, room = {}, settings.MAX_EVIDENCE_CHARS
    for left, i in zip(range(len(pieces), 0, -1), sorted(range(len(pieces)), key=lambda i: len(pieces[i]))):
        share[i] = min(len(pieces[i]), room // left)
        room -= share[i]
    return [shorten(p, share[i]) for i, p in enumerate(pieces)]
