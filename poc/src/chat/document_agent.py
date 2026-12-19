"""The document agent: answers from documents, checking itself at every step.

    retrieve -> verify_sources --(they answer the question)--> write_answer -> verify_answer
                 ^         |                                     ^                |
                 |         v (weak)                              +--(wrong, once)-+
                 +---- rewrite (at most MAX_REWRITES times)

- rewrite: the LLM sees the documents and sections this user may read (list_documents) and what
  is missing, opens sections (read_section) and searches with better questions
  (search_documents). A rewritten question is only used if it still means the same.
- write_answer: quotes, calculations and an answer (submit_answer). Code does the calculations
  again and checks that every quote and number is real.
- verify_answer: a separate LLM call checks each statement against the sources.

Sources and answers are always checked against the user's own question, not a rewritten one.
The order of steps and the limits are fixed in code; the LLM only fills in each step.
"""

import asyncio
import logging
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Literal

import openai
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from . import settings
from .checks import cited_numbers, is_quote, keep_citations, results_of, unknown_numbers
from .clients import ServiceError
from .prompts import (
    ANSWER_PROMPT,
    NOT_FOUND_REPLY,
    REWRITE_PROMPT,
    SAME_MEANING_PROMPT,
    VERIFY_ANSWER_PROMPT,
    VERIFY_SOURCES_PROMPT,
    format_outline,
    format_sources,
)
from .retrieval import Retriever, interleave, pick_sources
from .state import ChatState, show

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
    read_sections: list[int] = Field(max_length=settings.MAX_SECTIONS_READ)
    questions: list[str] = Field(max_length=settings.MAX_QUESTIONS)


class Comparison(BaseModel):
    question: str
    relation: Literal["same", "one_part", "different"]


class SameMeaning(BaseModel):
    comparisons: list[Comparison] = Field(max_length=settings.MAX_QUESTIONS)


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


def add_usage(total: dict[str, Any] | None, message: AIMessage) -> dict[str, Any]:
    """Add one LLM call to the question's totals."""
    usage = message.usage_metadata or {}
    metadata = message.response_metadata
    total = total or {"calls": 0, "input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
    return {
        "provider": metadata.get("headers", {}).get("x-llm-provider", "unknown"),
        "model": metadata.get("model_name"),
        "calls": total["calls"] + 1,
        "input_tokens": total["input_tokens"] + usage.get("input_tokens", 0),
        "cached_input_tokens": total["cached_input_tokens"]
        + ((usage.get("input_token_details") or {}).get("cache_read") or 0),
        "output_tokens": total["output_tokens"] + usage.get("output_tokens", 0),
    }


class DocumentAgent:
    def __init__(self, retriever: Retriever, build_llm: Callable[..., ChatOpenAI]) -> None:
        self.retriever = retriever

        def step(prompt: ChatPromptTemplate, schema: type[BaseModel], max_tokens: int) -> Runnable:
            return prompt | build_llm(max_tokens, temperature=0).with_structured_output(
                schema, method="json_schema", include_raw=True
            )

        self._check_sources = step(VERIFY_SOURCES_PROMPT, SourceCheck, 500)
        self._rewrite = step(REWRITE_PROMPT, Rewrite, 250)
        self._same_meaning = step(SAME_MEANING_PROMPT, SameMeaning, 150)
        self._answer = step(ANSWER_PROMPT, SubmittedAnswer, settings.ANSWER_MAX_TOKENS)
        self._check_answer = step(VERIFY_ANSWER_PROMPT, AnswerCheck, settings.ANSWER_MAX_TOKENS)

    @staticmethod
    async def _ask(
        chain: Runnable, usage: dict[str, Any] | None, **inputs: str
    ) -> tuple[Any | None, dict[str, Any]]:
        """(what the LLM filled in, updated totals). None if its output was cut off."""
        try:
            result = await chain.ainvoke(inputs)
        except openai.OpenAIError as e:
            raise ServiceError("LLM Gateway", e) from e
        if result["parsed"] is None:
            log.warning("An LLM step gave no valid result: %r", result["parsing_error"])
        return result["parsed"], add_usage(usage, result["raw"])

    # --- find the sources ---

    async def retrieve(self, state: ChatState) -> dict[str, Any]:
        show("search_documents")
        found = await self.retriever.search(state["message"], state["role"])
        sources = pick_sources(found.reranked)
        return {"sources": sources, "seen": [s.node.id for s in sources], "rewrites": 0, "asked": []}

    async def verify_sources(self, state: ChatState) -> dict[str, Any]:
        """Do the sources answer the user's question? Keeps only the useful ones."""
        if not state["sources"]:
            return {"verdict": "none", "missing": "everything"}
        show("verify_sources")
        check, usage = await self._ask(
            self._check_sources, state.get("llm"),
            sources=format_sources(state["sources"]), question=state["message"],
        )
        if check is None:  # no verdict: let the answer step judge the sources
            return {"verdict": "full", "missing": "", "llm": usage}
        answered = [t for t in check.things if t.answered and t.source_numbers]
        numbers = {n for t in answered for n in t.source_numbers}
        useful = [s for s in state["sources"] if s.number in numbers]
        missing = [t.wanted for t in check.things if t not in answered]
        verdict = "none" if not useful else "part" if missing else "full"
        return {
            "verdict": verdict, "missing": "; ".join(missing),
            # Without any useful source they are kept, only to tell the rewrite step what it saw.
            "sources": useful or state["sources"], "llm": usage,
        }

    async def rewrite(self, state: ChatState) -> dict[str, Any]:
        """Find better sources: open sections, or search with a question that fits the documents."""
        show("rewrite_question")
        question, role = state["message"], state["role"]
        documents = await self.retriever.list_documents(role)
        outline, sections = format_outline(documents)
        found = "\n".join(f"- {' > '.join(s.node.heading_path)}" for s in state["sources"])
        plan, usage = await self._ask(
            self._rewrite, state.get("llm"), outline=outline, question=question,
            found=found or "nothing", missing=state["missing"] or "unclear",
            asked="\n".join(f"- {q}" for q in state["asked"]) or "none",
        )
        update = {"rewrites": state["rewrites"] + 1, "llm": usage}
        if plan is None:
            return update
        new = {q.strip(" ?.").lower(): q.strip() for q in plan.questions}
        for old in ("", *(q.strip(" ?.").lower() for q in (question, *state["asked"]))):
            new.pop(old, None)
        questions = list(new.values())
        if questions:
            same, usage = await self._ask(
                self._same_meaning, usage, question=question,
                rewritten="\n".join(f"{i}. {q}" for i, q in enumerate(questions, start=1)),
            )
            accepted = {c.question.strip(" ?.").lower() for c in same.comparisons
                        if c.relation != "different"} if same else set()
            questions = [q for q in questions if q.strip(" ?.").lower() in accepted]
        if questions:
            show("search_documents")
        results = await asyncio.gather(*(self.retriever.search(q, role) for q in questions))
        kept = [(s.node, s.score) for s in state["sources"]] if state["verdict"] == "part" else []
        opened = [(sections[n], 0.0) for n in plan.read_sections if n in sections]
        sources = pick_sources([*kept, *opened, *interleave([r.reranked for r in results])])
        ids = {s.node.id for s in sources}
        if ids <= set(state["seen"]):
            # Nothing new: checking again or another try won't help.
            return {**update, "llm": usage, "rewrites": settings.MAX_REWRITES, "stuck": True}
        return {
            **update, "llm": usage, "asked": [*state["asked"], *questions],
            "sources": sources or state["sources"], "seen": [*state["seen"], *ids],
        }

    # --- answer ---

    async def write_answer(self, state: ChatState) -> dict[str, Any]:
        show("fix_answer" if state.get("problem") else "write_answer")
        sources = [replace(s, number=i) for i, s in enumerate(state["sources"], start=1)]
        text = format_sources(sources)
        correction = ""
        if state.get("problem"):
            correction = (f"\n\nYour first answer was wrong.\n<first_answer>\n{state['draft']}\n"
                          f"</first_answer>\nProblem: {state['problem']}\nWrite a correct one.")
        submitted, usage = await self._ask(
            self._answer, state.get("llm"), sources=text, question=state["message"],
            correction=correction,
            missing=f"Not answered by the sources: {state['missing']}" if state["missing"]
            else "The sources answer the whole question.",
        )
        update = {"sources": sources, "llm": usage, "problem": "",
                  "corrections": state.get("corrections", -1) + 1}
        if submitted is None:
            return {**update, "draft": "", "cited": [], "problem": "It was too long. Be shorter."}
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
            update["problem"] = "It has no quote that is really in the sources."
        elif unknown:
            update["problem"] = (f"These numbers are not in the sources or calculations: "
                                 f"{', '.join(unknown[:5])}.")
        return {**update, "draft": answer, "cited": cited}

    async def verify_answer(self, state: ChatState) -> dict[str, Any]:
        """Accept the answer, or say what is wrong with it."""
        problem, usage = state["problem"], state["llm"]
        if not problem:
            show("check_answer")
            check, usage = await self._ask(
                self._check_answer, usage, sources=format_sources(state["sources"]),
                question=state["message"], answer=state["draft"],
            )
            wrong = [s.statement for s in check.statements if not s.supported] if check else []
            if check is None:
                problem = "It could not be checked. Write a shorter answer."
            elif wrong:
                problem = "The sources don't say this: " + " / ".join(wrong)[:500]
            elif check.verdict == "wrong":
                problem = "It does not match the sources."
        if not problem:
            return {"sources": state["cited"], "reply": state["draft"], "outcome": "answered",
                    "llm": usage}
        log.info("Answer rejected (correction %d): %s", state["corrections"], problem[:200])
        if state["corrections"] < settings.MAX_CORRECTIONS:
            return {"problem": problem, "llm": usage}
        # Better no answer than one that could not be confirmed.
        return {**NOT_FOUND, "llm": usage}

    async def give_up(self, state: ChatState) -> dict[str, Any]:
        return NOT_FOUND

    # --- routing ---

    @classmethod
    def after_rewrite(cls, state: ChatState) -> str:
        return cls.after_sources(state) if state.get("stuck") else "verify_sources"

    @staticmethod
    def after_sources(state: ChatState) -> str:
        if state["verdict"] == "full":
            return "write_answer"
        if state["rewrites"] < settings.MAX_REWRITES:
            return "rewrite"
        return "write_answer" if state["verdict"] == "part" else "give_up"

