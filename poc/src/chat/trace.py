"""What happened while a question was answered: every search, LLM call, query and check.

The steps of the graph add to the trace of their question. It is returned with the answer, and
the Backend saves it (schema `logs`). Prompts are not recorded in full: each LLM call has the ID
and fingerprint of its prompt, and the text of every version is in MLflow (prompt_tracking).
"""

import hashlib
import json
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.messages import AIMessage
from pydantic import BaseModel

from models import settings as model_settings
from prompt_tracking.prompt import Prompt
from sql_agent.schemas import AskOut, LLMCallMetrics

from . import settings

if TYPE_CHECKING:
    from .retrieval import Source

SRC = Path(__file__).resolve().parents[1]

Kind = Literal["guard", "route", "search", "llm", "check", "sql_part", "sql_query", "combine"]


class LLMUse(BaseModel):
    """None: the provider doesn't report it."""

    prompt_id: str
    prompt_fingerprint: str  # changes with any of its text
    provider: str
    model: str
    input_tokens: int
    # Of the input: summaries and earlier turns, counted by Qwen's tokenizer. None: no memory in
    # this call, or another provider answered.
    memory_tokens: int | None = None
    cached_input_tokens: int | None = None  # read from the KV cache
    output_tokens: int  # reasoning included
    reasoning_tokens: int | None = None
    ttft_ms: int | None = None  # time to first token, without waiting for a free slot


class PassageLog(BaseModel):
    """One passage a search found. Ranks start at 1; None: not found or not scored there."""

    node_id: str
    document_id: str
    version: int
    dense_rank: int | None = None
    bm25_rank: int | None = None
    fused_rank: int | None = None
    rerank_score: float | None = None
    kept: bool = False  # became a source for the LLM
    cited: bool = False  # cited in the answer the user got


class StepLog(BaseModel):
    kind: Kind
    name: str
    started_ms: int  # after the question arrived
    duration_ms: int = 0
    input: dict[str, Any] = {}
    output: dict[str, Any] = {}
    error: str | None = None
    llm: LLMUse | None = None
    passages: list[PassageLog] = []


class TraceOut(BaseModel):
    started_at: datetime
    versions: dict[str, Any]
    steps: list[StepLog]  # in the order they started


class Trace:
    def __init__(self) -> None:
        self.started_at = datetime.now(UTC)
        self._start = time.perf_counter()
        self.steps: list[StepLog] = []

    def now_ms(self) -> int:
        return round((time.perf_counter() - self._start) * 1000)

    @contextmanager
    def step(self, kind: Kind, name: str, **inputs: Any) -> Iterator[StepLog]:
        """Record the block as one step; the caller fills in its output."""
        entry = StepLog(kind=kind, name=name, started_ms=self.now_ms(), input=inputs)
        self.steps.append(entry)
        try:
            yield entry
        except Exception as e:
            entry.error = type(e).__name__
            raise
        finally:
            entry.duration_ms = self.now_ms() - entry.started_ms

    def keep(self, sources: "list[Source]") -> None:
        """These passages were chosen as sources, whichever search found them."""
        self._mark("kept", sources)

    def _mark(self, flag: Literal["kept", "cited"], sources: "list[Source]") -> None:
        ids = {s.node.id for s in sources}
        for step in self.steps:
            for passage in step.passages:
                if passage.node_id in ids:
                    setattr(passage, flag, True)

    def add_sql(self, result: AskOut) -> None:
        """The SQL agent runs in its own service and reports its steps with the answer."""

        def offset(epoch: float) -> int:
            return max(0, round((epoch - self.started_at.timestamp()) * 1000))

        for call in result.metrics.calls:
            self.steps.append(StepLog(
                kind="llm", name=f"sql_{call.node}", started_ms=offset(call.started_at),
                duration_ms=round(call.latency_s * 1000), llm=sql_llm_use(call),
                output={"text": call.output, "reasoning": call.reasoning}))
        for i, part in enumerate(result.parts, start=1):
            self.steps.append(StepLog(
                kind="sql_part", name="sql_part", started_ms=offset(part.started_at),
                duration_ms=part.duration_ms,
                input={"part": i, "question": part.question},
                output=part.model_dump(
                    mode="json", include={"tables", "status", "answer", "answered_by", "verdict", "feedback"})))
            for query in part.queries:
                self.steps.append(StepLog(
                    kind="sql_query", name="sql_query", started_ms=offset(query.started_at),
                    duration_ms=query.duration_ms, error=query.error,
                    input={"part": i, "purpose": query.purpose, "sql": query.sql},
                    output=query.model_dump(
                        mode="json", include={"columns", "rows", "row_count", "truncated"})))

    def finish(self, cited: "list[Source]") -> TraceOut:
        self._mark("cited", cited)
        return TraceOut(
            started_at=self.started_at, versions=VERSIONS,
            steps=sorted(self.steps, key=lambda s: s.started_ms))


_trace: ContextVar[Trace | None] = ContextVar("trace", default=None)


def start_trace() -> Trace:
    """For the current question. Tasks started from here on share it."""
    trace = Trace()
    _trace.set(trace)
    return trace


def trace() -> Trace:
    """The current question's trace; a throwaway one outside a question (tests)."""
    return _trace.get() or Trace()


def llm_use(message: AIMessage, prompt: Prompt) -> LLMUse:
    return LLMUse.model_validate({
        **message.additional_kwargs["gateway"],
        "prompt_id": prompt.id, "prompt_fingerprint": prompt.fingerprint})


def sql_llm_use(call: LLMCallMetrics) -> LLMUse:
    return LLMUse.model_validate(call.model_dump())


def source_refs(sources: "list[Source]") -> list[dict[str, Any]]:
    """What the LLM was shown, without the text: the passages can be looked up by their ids."""
    return [{"number": s.number, "document_id": s.node.document_id, "version": s.node.version,
             "node_ids": list(s.node_ids)} for s in sources]


def _versions() -> dict[str, Any]:
    """The setup behind the answers, read once when the service starts."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=SRC, capture_output=True, text=True,
            timeout=5, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = None  # not a git checkout
    limits = {name: getattr(settings, name) for name in (
        "ROUTE_MIN_PROBABILITY", "SEARCH_LIMIT", "RRF_K", "RERANK_LIMIT", "MAX_SOURCES",
        "PASSAGE_MIN_SCORE",
        "NEIGHBOURS", "SECTION_MAX_TOKENS", "CONTEXT_MAX_TOKENS", "REWRITES", "MIN_VOTES",
        "VOTE_TOP", "MAX_CORRECTIONS",
        "SIMILAR_CANDIDATES", "SIMILAR_MIN_COSINE", "SIMILAR_MIN_SCORE")}
    return {
        "commit": commit,
        "settings": hashlib.sha256(json.dumps(limits, sort_keys=True).encode()).hexdigest()[:12],
        "models": {
            "llm": model_settings.QWEN_MODEL_NAME,
            "embedding": model_settings.EMBEDDING_MODEL_ID,
            "reranker": model_settings.RERANKER_MODEL_ID,
            "guard": model_settings.PIGUARD_MODEL_ID,
            "decision": model_settings.DECISION_MODEL_ID,
        },
    }


VERSIONS = _versions()
