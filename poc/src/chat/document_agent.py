"""The document agent: answers from documents, checking itself at every step.

    retrieve -> verify_sources --(they answer the question)--> write_answer -> verify_answer
        |            |    ^                                          ^                |
        | (nothing   v    |                                          +--(wrong, once)-+
        +--fits)--> rewrite (once)

- retrieve: passages above a minimum score, at most MAX_SOURCES. Nothing above it: no need to ask
  the LLM about them.
- rewrite: the LLM writes the question in REWRITES other ways, in one call, and all are searched. A
  passage needs the minimum score, or the votes of MIN_VOTES versions.
- reuse_sources: for a question like an earlier one. It starts with the sections that answered that
  one and goes straight to write_answer. If that gives no confirmed answer, it starts at retrieve.
- write_answer: quotes, calculations and an answer (submit_answer). Code does the calculations
  again and checks that every quote and number is real.
- verify_answer: a separate LLM call checks each statement against the sources.

Sources and answers are always checked against the user's own question, not a rewritten one, so a
version that drifted can only find a passage that is then rejected.
The order of steps and the limits are fixed in code; the LLM only fills in each step.
"""

import asyncio
import logging
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Literal

from langchain_openai import ChatOpenAI
from langgraph.graph import END
from pydantic import BaseModel, Field

from . import prompts, settings
from .checks import cited_numbers, is_quote, keep_citations, results_of, unknown_numbers
from .llm_step import LLMStep
from .prompts import ANSWER_TEXTS, NOT_FOUND_REPLY, format_sources
from .retrieval import Retriever, accepted, accepted_by_versions, pick_sources
from .state import PartState, show
from .trace import PassageLog, source_refs, trace

log = logging.getLogger("chat")

NOT_FOUND = {"sources": [], "reply": NOT_FOUND_REPLY, "outcome": "not_found"}


# What the LLM fills in at each step. Fields are written in this order, so it compares and
# reasons before it decides.


class Wanted(BaseModel):
    wanted: str
    best_sentence: str
    answered: bool
    source_numbers: list[int] = Field(max_length=settings.MAX_SOURCES)


class SourceCheck(BaseModel):
    things: list[Wanted] = Field(min_length=1, max_length=4)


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
VERIFY_SOURCES = prompts.VERIFY_SOURCES_PROMPT.with_output(SourceCheck)
REWRITE = prompts.REWRITE_PROMPT.with_output(Rewrite)
ANSWER = prompts.ANSWER_PROMPT.with_output(SubmittedAnswer)
VERIFY_ANSWER = prompts.VERIFY_ANSWER_PROMPT.with_output(AnswerCheck)


class DocumentAgent:
    def __init__(self, retriever: Retriever, build_llm: Callable[..., ChatOpenAI]) -> None:
        self.retriever = retriever

        tokens = settings.ANSWER_MAX_TOKENS
        self._check_sources = LLMStep("verify_sources", VERIFY_SOURCES, build_llm, 500)
        self._rewrite = LLMStep("rewrite", REWRITE, build_llm, 250)
        self._answer = LLMStep("write_answer", ANSWER, build_llm, tokens)
        self._check_answer = LLMStep("verify_answer", VERIFY_ANSWER, build_llm, tokens)

    # --- find the sources ---

    async def reuse_sources(self, state: PartState) -> dict[str, Any]:
        """Open the sections that answered a similar question."""
        show("reuse_sources")
        with trace().step("search", "reused_sections") as step:
            nodes = await self.retriever.read([s.node_id for s in state["match"].sections], state["role"])
            step.passages = [PassageLog(
                node_id=n.id, document_id=n.document_id, version=n.version) for n in nodes]
        sources = pick_sources([(n, 0.0) for n in nodes])
        trace().keep(sources)
        return {"sources": sources, "missing": "", "reusing": True}

    async def retrieve(self, state: PartState) -> dict[str, Any]:
        show("search_documents")
        found = await self.retriever.search(state["message"], state["role"])
        sources = pick_sources(accepted(found.reranked))
        trace().keep(sources)
        return {
            "sources": sources, "found": found.reranked, "seen": [s.node.id for s in sources],
            "rewritten": False, "stuck": False,
            # A fresh start, if the sources of a similar question didn't help.
            "shortcut": "fell_back" if state.get("reusing") else None, "reusing": False,
            "reply": "", "problem": "", "corrections": -1,
        }

    async def verify_sources(self, state: PartState) -> dict[str, Any]:
        """Do the sources answer the user's question? Keeps only the useful ones."""
        if not state["sources"]:
            return {"verdict": "none", "missing": "everything"}
        show("verify_sources")
        check = await self._check_sources(
            {"sources": source_refs(state["sources"])},
            sources=format_sources(state["sources"]), question=state["message"],
        )
        if check is None:  # no verdict: let the answer step judge the sources
            return {"verdict": "full", "missing": ""}
        answered = [t for t in check.things if t.answered and t.source_numbers]
        numbers = {n for t in answered for n in t.source_numbers}
        useful = [s for s in state["sources"] if s.number in numbers]
        missing = [t.wanted for t in check.things if t not in answered]
        verdict = "none" if not useful else "part" if missing else "full"
        return {
            "verdict": verdict, "missing": "; ".join(missing),
            "sources": useful,
        }

    async def rewrite(self, state: PartState) -> dict[str, Any]:
        """Ask the same in other words, and search with every version."""
        show("rewrite_question")
        question = state["message"]
        plan = await self._rewrite({"question": question}, question=question)
        new = {q.strip(" ?.").lower(): q.strip() for q in plan.versions} if plan else {}
        for useless in ("", question.strip(" ?.").lower()):
            new.pop(useless, None)
        if not new:
            return {"rewritten": True, "stuck": True}
        show("search_documents")
        results = await asyncio.gather(*(
            self.retriever.search(q, state["role"], "rewritten") for q in new.values()))
        passed = accepted_by_versions([state["found"], *(r.reranked for r in results)])
        kept = [(s.node, s.score) for s in state["sources"]] if state["verdict"] == "part" else []
        # What was checked before would only be rejected again.
        sources = pick_sources([*kept, *((n, s) for n, s in passed if n.id not in state["seen"])])
        trace().keep(sources)
        if {s.node.id for s in sources} <= set(state["seen"]):
            return {"rewritten": True, "stuck": True}
        return {"rewritten": True, "stuck": False, "sources": sources}

    # --- answer ---

    async def write_answer(self, state: PartState) -> dict[str, Any]:
        show("fix_answer" if state.get("problem") else "write_answer")
        sources = [replace(s, number=i) for i, s in enumerate(state["sources"], start=1)]
        text = format_sources(sources)
        correction = ""
        if state.get("problem"):
            correction = ANSWER_TEXTS["correction"].format(
                draft=state["draft"], problem=state["problem"])
        submitted = await self._answer(
            {"sources": source_refs(sources), "missing": state["missing"],
             "problem": state.get("problem", "")},
            sources=text, question=state["message"],
            correction=correction,
            missing=ANSWER_TEXTS["missing"].format(missing=state["missing"]) if state["missing"]
            else ANSWER_TEXTS["nothing_missing"],
        )
        update = {"sources": sources, "problem": "",
                  "corrections": state.get("corrections", -1) + 1}
        if submitted is None:
            return {**update, "draft": "", "cited": [], "problem": ANSWER_TEXTS["problem_too_long"]}
        if not submitted.found:
            return {**update, **NOT_FOUND}
        # Only sources with a quote that is really in them may be cited.
        quoted = {e.source_number for e in submitted.evidence}
        proven = {s.number for s in sources if s.number in quoted and any(
            e.source_number == s.number and is_quote(e.quote, s.text) for e in submitted.evidence)}
        answer = keep_citations(submitted.answer, proven)
        if proven and not cited_numbers(answer):  # proven, but not cited in the text
            answer += " " + "".join(f"[{n}]" for n in sorted(proven))
        cited = [s for s in sources if s.number in cited_numbers(answer)]
        unknown = unknown_numbers(
            answer, text, state["message"], calculated=results_of(submitted.calculations))
        if not submitted.answer.strip() or not cited:
            update["problem"] = ANSWER_TEXTS["problem_no_quote"]
        elif unknown:
            update["problem"] = ANSWER_TEXTS["problem_numbers"].format(
                numbers=", ".join(unknown[:5]))
        with trace().step("check", "quotes_and_numbers", answer=answer) as step:
            step.output = {"cited": [s.number for s in cited], "problem": update["problem"]}
        return {**update, "draft": answer, "cited": cited}

    async def verify_answer(self, state: PartState) -> dict[str, Any]:
        """Accept the answer, or say what is wrong with it."""
        problem = state["problem"]
        if not problem:
            show("check_answer")
            check = await self._check_answer(
                {"sources": source_refs(state["sources"]), "answer": state["draft"]},
                sources=format_sources(state["sources"]),
                question=state["message"], answer=state["draft"],
            )
            wrong = [s.statement for s in check.statements if not s.supported] if check else []
            if check is None:
                problem = ANSWER_TEXTS["problem_not_checked"]
            elif wrong:
                problem = ANSWER_TEXTS["problem_not_supported"].format(
                    statements=" / ".join(wrong)[:500])
            elif check.verdict == "wrong":
                problem = ANSWER_TEXTS["problem_no_match"]
        if not problem:
            return {"sources": state["cited"], "reply": state["draft"], "outcome": "answered",
                    "shortcut": "used" if state.get("reusing") else state.get("shortcut")}
        log.info("Answer rejected (correction %d): %s", state["corrections"], problem[:200])
        if state["corrections"] < settings.MAX_CORRECTIONS and not state.get("reusing"):
            return {"problem": problem}
        # Better no answer than one that could not be confirmed.
        return NOT_FOUND

    async def give_up(self, state: PartState) -> dict[str, Any]:
        return NOT_FOUND

    # --- routing ---

    @staticmethod
    def after_reuse(state: PartState) -> str:
        return "write_answer" if state["sources"] else "retrieve"

    @staticmethod
    def after_answer(next_step: str) -> Callable[[PartState], str]:
        def choose(state: PartState) -> str:
            if not state.get("reply"):
                return next_step
            if state.get("reusing") and state["outcome"] == "not_found":
                return "retrieve"
            return END

        return choose

    @classmethod
    def after_rewrite(cls, state: PartState) -> str:
        return cls.after_sources(state) if state["stuck"] else "verify_sources"

    @staticmethod
    def after_sources(state: PartState) -> str:
        if state["verdict"] == "full":
            return "write_answer"
        if not state["rewritten"]:
            return "rewrite"
        return "write_answer" if state["verdict"] == "part" else "give_up"

