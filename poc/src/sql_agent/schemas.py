"""Request and response models of the SQL agent."""

from datetime import date
from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator

from .tables import CUSTOMER_ROLE

Role = Literal["admin", "employee", "customer"]

# answered: based on an executed query   refused: write request or someone else's data
# unanswerable: not in the data          failed: the agent could not get to an answer
Status = Literal["answered", "refused", "unanswerable", "failed"]


# "validator" only in records saved before the reviewer was removed (2026-12-23); kept so they still load.
Node = Literal["planner", "agent", "validator"]
# Can an earlier question be reused for this one? (reuse.py)
Reusable = Literal["same", "different"]
# approved: the code checks confirmed the answer. "rejected" only in records saved before the reviewer was removed.
Verdict = Literal["approved", "rejected", "no_verdict"]

# What the agent is doing right now, reported while it works.
Stage = Literal[
    "waiting", "explore", "write_query", "run_query", "fix_query", "write_answer", "check_answer",
    "fix_answer",
]


class ExampleQuery(BaseModel):
    purpose: str = ""
    sql: str = Field(max_length=8000)


class FoundName(BaseModel):
    kind: str  # customer, product, ...
    value: str  # as the database spells it


class Example(BaseModel):
    """A similar question from the past and the queries that answered it. Whatever comes from it
    passes the same checks as any other query."""

    question: str  # names, codes and numbers replaced, like [customer]; the same in the queries
    # The years and numbers that were taken out of it, in order. An ID stays hidden: "".
    years: list[int] = []
    numbers: list[str] = []
    # What the new question has in their place. Its names come from the question itself.
    names: list[FoundName] = []
    new_years: list[int] = []
    new_numbers: list[str] = []
    identical: bool = False  # the same words as the new question, apart from those
    by_customer: bool  # the tables showed only that customer's rows
    tables: list[str]
    queries: list[ExampleQuery] = Field(min_length=1, max_length=10)


class AskIn(BaseModel):
    """role and customer_id must come from the verified login token, never from user text."""

    question: str = Field(min_length=1, max_length=4000)
    role: Role
    customer_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9]{1,10}$")
    example: Example | None = None

    @model_validator(mode="after")
    def check_identity(self) -> Self:
        if (self.role == CUSTOMER_ROLE) != (self.customer_id is not None):
            raise ValueError("customer_id is required for customers and not accepted for staff")
        if not self.question.strip():
            raise ValueError("question is empty")
        return self


class LLMCallMetrics(BaseModel):
    """One LLM call. Fields the provider doesn't report are None."""

    node: Node
    # customer_check, reuse_judge, plan, more_tables, write_query, repair or write_answer
    step: str = ""
    prompt_id: str
    prompt_fingerprint: str  # changes with any of its text
    provider: str
    model: str
    input_tokens: int
    cached_input_tokens: int | None = None
    output_tokens: int
    reasoning_tokens: int | None = None
    latency_s: float
    tokens_per_second: float | None = None
    finish_reason: str | None = None
    ttft_ms: int | None = None  # time to first token, without waiting for a free slot
    context_exceeded: bool = False  # too long for Qwen, so another provider answered
    started_at: float = 0  # Unix time
    output: str = ""  # text and tool calls
    reasoning: str = ""


class Metrics(BaseModel):
    """Totals for one question, plus every call."""

    llm_calls: int
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    reasoning_tokens: int | None
    llm_latency_s: float
    tokens_per_second: float | None
    total_latency_s: float
    calls: list[LLMCallMetrics]
    # Code steps, in ms for the whole question: finding the names, the database
    timings: dict[str, float] = {}


class Step(BaseModel):
    """One tool call made by the agent."""

    node: Node
    tool: str
    args: dict[str, Any]
    ok: bool
    output: str


class QueryReport(BaseModel):
    """One query that was tried, with its result or the reason it failed."""

    purpose: str
    sql: str  # as it ran, with the enforced LIMIT
    written: str = ""  # without it; empty if the query was rejected
    error: str | None = None
    columns: list[str] = []
    rows: list[list[Any]] = []  # at most settings.REPORT_ROWS
    row_count: int = 0
    truncated: bool = False  # there were more rows than row_count
    total: int | None = None  # all rows, if there were more (from a COUNT query)
    started_at: float = 0  # Unix time
    duration_ms: int = 0  # in the database, with the COUNT query if there was one


class PlotData(BaseModel):
    """A chart of one query result, decided by code (plot.py). rows: [x, y1, y2, ...] per point."""

    kind: Literal["line", "bar"]
    title: str  # what the query finds out
    x: str  # column name
    y: list[str]  # column names, one series each
    rows: list[list[str | float | None]]


class PartReport(BaseModel):
    """How the question was answered. A topic that a customer may not ask about has a report of its own."""

    question: str
    lookups: list[str] = []  # what a broad question was planned to look up, one query each
    tables: list[str]  # whose schema was used
    status: Status
    answer: str
    queries: list[QueryReport]
    answered_by: Literal["agent", "validator"]  # always "agent" now; "validator" only in older saved records
    verdict: Verdict
    feedback: str | None = None
    started_at: float = 0  # Unix time
    duration_ms: int = 0
    plots: list[PlotData] = []  # charts of the results the answer is based on; empty if none fits


class AskOut(BaseModel):
    status: Status
    answer: str
    validated: bool = False  # every part that was answered was approved
    parts: list[PartReport] = []
    shortcut: Literal["used", "fell_back"] | None = None  # what became of the example
    reuse: Reusable | None = None  # how much the example is like the question
    steps: list[Step] = []
    providers: list[str] = []
    metrics: Metrics


class NamesOut(BaseModel):
    names: dict[str, list[str]]  # what they are, e.g. "customer" -> every name of that kind
    today: date  # the SQL agent's "today", so both agents mean the same day


class ColumnOut(BaseModel):
    name: str
    description: str | None


class TableOut(BaseModel):
    name: str
    description: str
    columns: list[ColumnOut]


class TablesOut(BaseModel):
    """What the database holds for one role: the Chat Service's overview for the router."""

    tables: list[TableOut]


class HealthOut(BaseModel):
    status: Literal["ok", "unhealthy"]
    dependencies: dict[str, dict[str, Any]]
