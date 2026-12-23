"""The document part: a workflow of 2 LLM calls.

    retrieve --> write_answer --(answer)--> verify_answer --> reply
                      |
                      +--(not found)--> "not in the documents"

With REWRITE on (off by default, to keep the load down), the writer's first "not found" goes to a
rewrite instead, and the writer tries again: 4 LLM calls then.

    write_answer --(not found, first time)--> rewrite --(sources)--> write_answer

- retrieve: the best MAX_SOURCES by rank (no minimum score, SCORE_THRESHOLD off), with the
  neighbours the cross-encoder scores high enough against the winning chunk (retrieval.py).
- rewrite (REWRITE on only): once, when the writer says its sources don't answer (or the search
  found nothing). The LLM writes the question in REWRITES other ways with the same meaning, in one call, and each is
  searched the same way. What they found is put in one order by reciprocal rank fusion over the
  versions; the best REWRITE_SOURCES are taken, with their neighbours as above, and the writer
  tries again.
- compare: for a question like an earlier one, the first step. One letter of the LLM says whether
  the two are the same (sql_agent/reuse.py). Same: the saved answer is given again, with its sources.
- write_answer: one call (reasoning off), given all the sources. It checks them itself (found: do they answer the
  question, or a part of it?) and writes the answer (quotes, calculations, answer), part of one if
  the sources hold only part. Not found: "not in the documents", without the verify call (with
  REWRITE on, a rewrite first). Code checks that quotes and numbers are real.
- verify_answer: one call (reasoning off), true or false: does the answer fit the user's question
  and the sources? If not, or if code found numbers the sources don't have, the answer still goes
  out, with the note that an automatic check could not confirm it. There is no correction round.

Sources and answers are always checked against the user's own question, not a rewritten one.
The order of steps and the limits are fixed in code; the LLM only fills in each step.
"""

import logging
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Literal

from langchain_openai import ChatOpenAI
from langgraph.graph import END
from pydantic import BaseModel, Field

from monitoring.track import stage
from sql_agent.llm import LLMUnavailable
from sql_agent.reuse import TWO_LETTERS, judge_reuse
from sql_agent.schemas import Reusable

from . import prompts, settings
from .checks import cited_numbers, is_quote, keep_citations, results_of, unknown_numbers
from .clients import ServiceError
from .llm_step import LLMStep, template
from .prompts import ANSWER_TEXTS, NOT_FOUND_REPLY, format_sources
import asyncio

from .retrieval import Retriever, Source, accepted, cited_source, fused_versions, pick_sources

# The same note as the SQL agent's, when its check fails.
UNCONFIRMED = "\n\nNote: an automatic check could not confirm this answer."
from .similar import Match
from .state import PartState, show
from .trace import llm_use, prompt_log, source_refs, trace

log = logging.getLogger("chat")

NOT_FOUND = {"sources": [], "reply": NOT_FOUND_REPLY, "outcome": "not_found"}


# What the LLM fills in at each step. Fields are written in this order, so it compares and
# reasons before it decides.


class Rewrite(BaseModel):
    versions: list[str] = Field(min_length=settings.REWRITES, max_length=settings.REWRITES)


class Evidence(BaseModel):
    source_number: int
    quote: str


class SubmittedAnswer(BaseModel):
    evidence: list[Evidence] = Field(max_length=6)
    reasoning: str
    found: bool
    calculations: list[str] = Field(max_length=5)
    answer: str


class Statement(BaseModel):
    statement: str
    source_sentence: str
    supported: bool


class AnswerCheck(BaseModel):
    statements: list[Statement] = Field(max_length=8)
    verdict: Literal["ok", "wrong"]


# Each prompt with the form the LLM fills in.
REWRITE = prompts.REWRITE_PROMPT.with_output(Rewrite)
ANSWER = prompts.ANSWER_PROMPT.with_output(SubmittedAnswer)
VERIFY_ANSWER = prompts.VERIFY_ANSWER_PROMPT.with_output(AnswerCheck)


class DocumentAgent:
    def __init__(self, retriever: Retriever, build_llm: Callable[..., ChatOpenAI]) -> None:
        self.retriever = retriever

        self._one_letter = build_llm(max_tokens=1, temperature=0)
        tokens = settings.ANSWER_MAX_TOKENS
        self._rewrite = LLMStep("rewrite", REWRITE, build_llm, 250)
        thinking = settings.ANSWER_THINKING
        self._answer = LLMStep("write_answer", ANSWER, build_llm,
                               settings.ANSWER_THINKING_TOKENS if thinking else tokens, thinking=thinking)
        self._check_answer = LLMStep("verify_answer", VERIFY_ANSWER, build_llm, tokens)

    # --- an earlier question ---

    async def compare(self, state: PartState) -> dict[str, Any]:
        match = state["match"]
        with stage("compare questions") as line:
            if match.identical:
                verdict, sure = "same", ""
            else:
                verdict, sure = await self._judge(match.question, state["message"])
            # Staff and customers have different documents.
            if verdict == "same" and match.by_customer != (state["role"] == "customer"):
                verdict = "different"
            sources = await self._saved_sources(match, state["role"]) if verdict == "same" else []
            if verdict == "same" and not sources:
                verdict = "different"
            line.set("INFO", f"{verdict}{sure}")
        if verdict != "same":
            return {"reuse": verdict}
        trace().keep(sources)
        return {"reuse": "same", "shortcut": "used", "sources": sources, "missing": "",
                "reply": match.answer, "outcome": "answered"}

    async def _judge(self, earlier: str, question: str) -> tuple[Reusable, str]:
        prompt = prompts.SAME_ANSWER_PROMPT
        messages = template(prompt).format_messages(earlier=earlier, question=question)
        with trace().step("llm", "compare", earlier=earlier, question=question) as step:
            step.prompt = prompt_log(messages, self._one_letter, logprobs=True)
            try:
                found, message = await judge_reuse(
                    self._one_letter, messages, settings.ANSWER_MIN_SAME, TWO_LETTERS)
            except LLMUnavailable as e:
                raise ServiceError("LLM Gateway", e) from e
            step.llm = llm_use(message, prompt)
            step.output = {"verdict": found.verdict, "probabilities": found.probabilities}
        sure = f" ({found.probabilities[found.verdict]:.0%} sure)" if found.probabilities else ""
        return found.verdict, sure

    async def _saved_sources(self, match: Match, role: str) -> list[Source]:
        """What the saved answer cites. Empty if there is no answer to give again: this user may not
        read every document, or one has a new version."""
        if not match.answer or not match.sections:
            return []
        nodes = {n.id: n for n in await self.retriever.read([s.node_id for s in match.sections], role)}
        if any(s.node_id not in nodes for s in match.sections):
            return []
        return [cited_source(s.number, nodes[s.node_id]) for s in match.sections]

    # --- find the sources ---

    async def retrieve(self, state: PartState) -> dict[str, Any]:
        show("search_documents")
        found = await self.retriever.search(state["message"], state["role"])
        passed = accepted(found.reranked)
        sources = await pick_sources(passed, self._neighbour_scores())
        trace().keep(sources)
        return {"sources": sources, "found": found.reranked, "reply": "", "draft": "", "cited": [],
                "problem": "", "rewritten": False}

    def _neighbour_scores(self):
        return self.retriever.neighbour_scores if settings.NEIGHBOUR_SCORES else None

    async def rewrite(self, state: PartState) -> dict[str, Any]:
        """The search found nothing, or the writer said its sources don't answer (once): ask the same in other words and search with every version, the
        same way. What passed in them is put in one order by reciprocal rank fusion, and the best
        REWRITE_SOURCES are taken."""
        show("rewrite_question")
        question = state["message"]
        plan = await self._rewrite({"question": question}, question=question)
        new = {q.strip(" ?.").lower(): q.strip() for q in plan.versions} if plan else {}
        for useless in ("", question.strip(" ?.").lower()):
            new.pop(useless, None)
        if not new:
            return {"sources": [], "rewritten": True}
        show("search_documents")
        results = await asyncio.gather(*(
            self.retriever.search(q, state["role"], "rewritten") for q in new.values()))
        fused = fused_versions([accepted(r.reranked) for r in results])
        sources = await pick_sources(fused, self._neighbour_scores(), settings.REWRITE_SOURCES)
        trace().keep(sources)
        # the writer's "not found" of the first try is taken back: it writes again from these
        return {"sources": sources, "rewritten": True, "reply": ""}

    # --- answer ---

    async def write_answer(self, state: PartState) -> dict[str, Any]:
        show("write_answer")
        sources = [replace(s, number=i) for i, s in enumerate(state["sources"], start=1)]
        text = format_sources(sources)
        submitted = await self._answer(
            {"sources": source_refs(sources)},
            sources=text, question=state["message"], correction="", missing="")
        if submitted is None:
            return {"sources": sources, **NOT_FOUND}
        # Only sources with a quote that is really in them may be cited.
        quoted = {e.source_number for e in submitted.evidence}
        proven = {s.number for s in sources if s.number in quoted and any(
            e.source_number == s.number and is_quote(e.quote, s.text) for e in submitted.evidence)}
        answer = keep_citations(submitted.answer, proven)
        if proven and not cited_numbers(answer):  # proven, but not cited in the text
            answer += " " + "".join(f"[{n}]" for n in sorted(proven))
        cited = [s for s in sources if s.number in cited_numbers(answer)]
        # The source check is the writer's own: if it says the sources don't answer, nothing is said,
        # whatever it wrote and cited anyway ("The documents do not say it [1]").
        if not answer.strip() or not submitted.found:
            return {"sources": sources, **NOT_FOUND}
        unknown = unknown_numbers(
            answer, text, state["message"], calculated=results_of(submitted.calculations))
        problem = ANSWER_TEXTS["problem_numbers"].format(numbers=", ".join(unknown[:5])) if unknown else ""
        with trace().step("check", "quotes_and_numbers", answer=answer) as step:
            step.output = {"cited": [s.number for s in cited], "problem": problem}
        return {"sources": sources, "draft": answer, "cited": cited or sources, "problem": problem}

    async def verify_answer(self, state: PartState) -> dict[str, Any]:
        """True or false: does the answer fit the question and the sources? Either way it is given;
        if not, with the note that it could not be confirmed."""
        confirmed = False
        if not state["problem"]:  # numbers the sources don't have: not confirmed, without asking
            show("check_answer")
            check = await self._check_answer(
                {"sources": source_refs(state["sources"]), "answer": state["draft"]},
                sources=format_sources(state["sources"]),
                question=state["message"], answer=state["draft"],
            )
            confirmed = bool(check and check.verdict == "ok" and all(s.supported for s in check.statements))
        if not confirmed:
            log.info("Document answer not confirmed")
        return {"sources": state["cited"], "outcome": "answered",
                "reply": state["draft"] if confirmed else state["draft"] + UNCONFIRMED}

    async def give_up(self, state: PartState) -> dict[str, Any]:
        return NOT_FOUND

    # --- routing ---

    @staticmethod
    def after_compare(state: PartState) -> str:
        return END if state["reuse"] == "same" else "retrieve"

    @staticmethod
    def after_retrieve(state: PartState) -> str:
        if state["sources"]:
            return "write_answer"
        return "rewrite" if settings.REWRITE else "give_up"

    @staticmethod
    def after_rewrite(state: PartState) -> str:
        return "write_answer" if state["sources"] else "give_up"

    @staticmethod
    def after_write(state: PartState) -> str:
        """The writer said the sources don't answer: search once more in other words, then give up."""
        if not state.get("reply"):
            return "verify_answer"
        return "rewrite" if settings.REWRITE and not state.get("rewritten") else END
