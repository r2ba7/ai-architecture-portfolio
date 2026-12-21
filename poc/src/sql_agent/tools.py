"""The agent's tools and the path every model-written query takes.

run_query: schema known? -> code guardrails -> mistakes -> SQL guard model -> read-only
execution -> compact result.
Errors come back as short feedback, so the model can fix its query and try again.

The caller's identity is fixed in the Workspace. It is not a tool argument, so the model can
neither see nor change it.
"""

import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

import psycopg
import sqlglot
from langchain_core.tools import BaseTool, tool
from psycopg import sql
from pydantic import Field
from sqlglot import exp
from sqlglot.errors import SqlglotError

from . import settings
from .database import Database, Identity, QueryResult, Table
from .errors import explain
from .guard_client import SqlGuard
from .guardrails import DIALECT, SqlRejected, ValidatedQuery, validate
from .mistakes import (
    check_dates,
    check_discount,
    check_filters,
    check_ids,
    check_period,
    check_placeholders,
    check_totals,
    name_hint,
    only_numbers,
)
from .schemas import Example, ExampleQuery
from .tables import CUSTOMER_ROLE, tables_for

ERROR = "ERROR"  # every failed tool output starts with it
NO_QUERIES_LEFT = f"{ERROR}: no queries left"
SHORT_TYPES = {"timestamp without time zone": "timestamp"}

EXAMPLE_TEXTS = {  # what similar_query returns around the earlier queries
    "example": "Earlier question: {question}\n"
               "Names, codes and numbers of it are replaced by words in brackets, like [customer].",
    "example_by_customer": "A customer asked it and saw only their own rows. You see every customer's "
                           "rows, so filter by customer if the question is about one.",
    "example_queries": "Queries that answered it:\n{queries}\n"
                       "Adjust them to the current question: put its own names and codes where the "
                       "brackets are, and change dates, limits, columns, whatever is different. If it "
                       "asks for something else, write your own. Then run them, because the results may "
                       "have changed.",
    "example_several": "Call run_query once for each one the question needs, all in the same reply. In "
                       "your answer, give every result the user asked for.",
}

Reason = Literal["write_request", "other_customer_data", "not_in_database"]
Decision = Literal["approve", "fix"]
Kind = Literal["exact", "several", "comparison", "open"]


@dataclass(frozen=True)
class Attempt:
    """One query the model tried."""

    purpose: str
    sql: str
    error: str | None = None
    query: ValidatedQuery | None = None
    result: QueryResult | None = None
    started_at: float = field(default_factory=time.time)
    duration_ms: int = 0


@dataclass
class Workspace:
    """Everything one question may touch: identity, database, guard, the schema fetched so far, and
    what was tried."""

    identity: Identity
    database: Database
    guard: SqlGuard
    catalog: dict[str, Table]
    find_tables: Callable[[str], Awaitable[list[str]]] | None = None  # for need_table, once
    queries_left: int = settings.MAX_QUERIES
    asked_about_period: bool = False  # only once: the question may name one in words we don't know
    question: str = ""  # to compare names with
    lookups: list[str] = field(default_factory=list)  # from the plan; empty for a simple question
    attempts: list[Attempt] = field(default_factory=list)
    described: dict[str, str] = field(default_factory=dict)
    example: Example | None = None  # for similar_query
    ready: list[ExampleQuery] = field(default_factory=list)  # of an earlier question that asked the same
    codes: dict[str, str] = field(default_factory=dict)  # customer codes in the question -> company

    @property
    def tables(self) -> dict[str, Table]:
        return {t: self.catalog[t] for t in tables_for(self.identity.role) if t in self.catalog}

    @property
    def several(self) -> int:
        """How many queries the answer needs, as far as known before it starts."""
        return max(len(self.lookups), len(self.example.queries) if self.example else 0, len(self.ready), 1)

    @property
    def successes(self) -> list[Attempt]:
        return [a for a in self.attempts if a.result is not None]

    def known(self, names: list[str]) -> list[str]:
        """The names that are real tables of this user, without repeats."""
        names = [n.strip().lower() for n in names]
        return [n for n in dict.fromkeys(names) if n in self.tables][:settings.MAX_TABLES]

    def list_tables(self, names: list[str] | None = None) -> str:
        """Names and purpose, no columns."""
        return "\n".join(f"{n}: {self.tables[n].description}" for n in names or self.tables)

    def get_schema(self, names: list[str]) -> str:
        """Purpose and columns of these tables. From now on queries may use them."""
        return "\n\n".join(self._describe(self.tables[n]) for n in self.known(names))

    def _describe(self, table: Table) -> str:
        lines = [f"{table.name}: {table.description}"]
        for c in table.columns:
            line = f"- {c.name} {SHORT_TYPES.get(c.type, c.type)}"
            if c.primary_key:
                line += " PK"
            # A foreign key to a table this role can't use would only mislead the model.
            if c.references and c.references.split(".")[0] in self.tables:
                line += f" -> {c.references}"
            if c.description:
                line += f" ({c.description})"
            lines.append(line)
        self.described[table.name] = text = "\n".join(lines)
        return text

    async def sample_rows(self, name: str) -> str:
        table = self.tables.get(name.strip().lower())
        if table is None or table.name not in self.described:
            return f"{ERROR}: no table '{name[:40]}'. Your tables: {', '.join(self.described)}."
        columns = [c.name for c in table.columns if c.type != "bytea"]
        # Fixed SQL of ours: the only variable part is a name from the catalog.
        query = sql.SQL("SELECT {} FROM {} LIMIT {}").format(
            sql.SQL(", ").join(map(sql.Identifier, columns)), sql.Identifier(table.name),
            sql.Literal(settings.SAMPLE_ROWS),
        ).as_string()
        result = await self.database.run_select(self.identity, query, settings.SAMPLE_ROWS)
        return render(result, max_cell=30)

    def similar_query(self) -> str:
        if self.example is None:
            return f"{ERROR}: no similar question was found."
        queries = "\n\n".join(
            f"-- {q.purpose or 'query'}\n{q.sql}" for q in self.example.queries)
        asked = " ".join(self.example.question.replace("<", "(").replace(">", ")").split())
        lines = [EXAMPLE_TEXTS["example"].format(question=asked)]
        if self.example.by_customer and self.identity.role != CUSTOMER_ROLE:
            lines.append(EXAMPLE_TEXTS["example_by_customer"])
        lines.append(EXAMPLE_TEXTS["example_queries"].format(queries=queries))
        if len(self.example.queries) > 1:
            lines.append(EXAMPLE_TEXTS["example_several"])
        return "\n".join(lines)

    async def need_table(self, missing: str) -> str:
        if self.find_tables is None:
            return f"{ERROR}: you can ask for more tables only once."
        find, self.find_tables = self.find_tables, None
        names = await find(missing)
        if not names:
            return ("No other table holds this. Use the tables you have, or call cannot_answer with "
                    "not_in_database.")
        return self.get_schema(names)

    def _without_schema(self, query: str) -> list[str]:
        """Tables in the query whose columns the model has not seen."""
        try:
            tree = sqlglot.parse_one(query, read=DIALECT)
        except (SqlglotError, RecursionError):
            return []  # validate() explains what is wrong
        names = {t.name.lower() for t in tree.find_all(exp.Table)}
        return [t for t in self.tables if t in names and t not in self.described]

    async def find_codes(self) -> None:
        """Which words of the question are customer codes? Without this, the agent and the validator
        take a code like BONAP for a company name, find nothing and report 0 orders. A customer only
        ever finds their own."""
        words = sorted({w.upper() for w in re.findall(r"\b[A-Za-z]{5}\b", self.question)})
        if not words or "customers" not in self.tables:
            return
        query = sql.SQL("SELECT customer_id, company_name FROM customers WHERE customer_id IN ({})").format(
            sql.SQL(", ").join(map(sql.Literal, words))).as_string()
        result = await self.database.run_select(self.identity, query, len(words))
        self.codes = {row[0]: " ".join(row[1].split()) for row in result.rows}

    async def find_customer(self, name: str) -> tuple[str, str] | None:
        """(customer_id, company name) by either one. A customer only ever finds their own."""
        query = sql.SQL("SELECT customer_id, company_name FROM customers WHERE customer_id = {0} OR "
                        "lower(company_name) = lower({0})").format(sql.Literal(name)).as_string()
        result = await self.database.run_select(self.identity, query, 2)
        return tuple(result.rows[0]) if len(result.rows) == 1 else None

    @property
    def ready_worked(self) -> bool:
        """Every query taken over from the earlier question found something."""
        return len(self.successes) == len(self.attempts) == len(self.ready) and not any(
            _is_nothing(a.result) for a in self.successes)

    async def run_query(self, query: str, purpose: str = "") -> str:
        unseen = self._without_schema(query)
        if unseen:  # not an attempt: it could only guess the columns
            return (f"{ERROR}: not run, because you had not seen the columns of {', '.join(unseen)}. "
                    f"Here they are. Check your query against them.\n{self.get_schema(unseen)}")
        if self.queries_left <= 0:
            return f"{NO_QUERIES_LEFT}. Answer from the results you already have."
        self.queries_left -= 1
        try:
            valid = validate(query, self.identity.role, self.catalog, settings.MAX_ROWS)
            check_totals(valid.written, self.catalog)
            check_dates(valid.written, self.catalog)
            check_ids(valid.written)
            check_discount(valid.written)
            check_filters(valid.written, self.question)
            check_placeholders(valid.written)
            if not self.asked_about_period:
                try:
                    check_period(valid.written, self.question, self.catalog)
                except SqlRejected:
                    self.asked_about_period = True
                    raise
        except SqlRejected as e:
            return self._failed(purpose, query, f"{ERROR}: {e}")
        if self._names_other_customer(valid.sql):
            return self._failed(purpose, valid.sql, f"{ERROR}: this user only has access to their own data. If the "
                                "question is about another customer, call cannot_answer with "
                                "other_customer_data. Otherwise remove the customer_id filter.")
        verdict = await self.guard.check(valid.sql)  # GuardUnavailable stops the whole question
        if not verdict.safe:
            return self._failed(purpose, valid.sql, f"{ERROR}: the SQL safety model flagged this query, so it "
                                "was not run. Write it in a simpler, more direct way.")
        started_at, start = time.time(), time.perf_counter()
        try:
            result = await self.database.run_select(self.identity, valid.sql, settings.MAX_ROWS)
        except psycopg.OperationalError as e:
            if e.sqlstate is None:  # the connection failed, not the query
                raise
            return self._failed(purpose, valid.sql, explain(e, valid.sql, self.catalog, valid.tables))
        except (psycopg.Error, TimeoutError) as e:
            return self._failed(purpose, valid.sql, explain(e, valid.sql, self.catalog, valid.tables))
        misspelled = name_hint(valid.written, self.question)
        if misspelled and _is_nothing(result):
            # Not a result: "0 orders" for a name nobody asked about would confuse the reviewer.
            self.queries_left += 1
            return self._failed(purpose, valid.sql, f"{ERROR}: nothing found.{misspelled}")
        self.attempts.append(Attempt(
            purpose, valid.sql, query=valid, result=result, started_at=started_at,
            duration_ms=round((time.perf_counter() - start) * 1000)))
        if not result.rows and self.identity.role == CUSTOMER_ROLE:
            return ("0 rows. Only this user's own rows are visible: if the question names another "
                    "company or person, call cannot_answer with other_customer_data.")
        if self.identity.role == CUSTOMER_ROLE and "customers" in valid.tables:
            return (f"{render(result)}{self._missing_names(valid.written)}\nThis is only the user's own data. It says nothing about other "
                    "companies: if the question is about them, call cannot_answer with other_customer_data.")
        return (render(result) + repeated_hint(valid.written, result) + misspelled
                + self._missing_names(valid.written))

    def _missing_names(self, query: str) -> str:
        """A result that says "shipper 1" instead of the name: say where the name is."""
        note = ""
        for column, table in only_numbers(query, self.tables).items():
            note += (f"\nNote: {column} is only a number, which says nothing to the user. The name is in "
                     f"{table}: join it, if the answer says which one it is.")
            if table not in self.described:
                note += f"\n{self.get_schema([table])}"
        return note

    def _names_other_customer(self, query: str) -> bool:
        """A customer's query compares customer_id with someone else's code. RLS would return no
        rows anyway; this keeps the model from reporting that as "0 orders"."""
        if self.identity.role != CUSTOMER_ROLE:
            return False
        for node in sqlglot.parse_one(query, read=DIALECT).find_all(exp.EQ, exp.In, exp.Like, exp.ILike):
            operands = [node.this, node.args.get("expression"), *node.expressions]
            if any(isinstance(o, exp.Column) and o.name == "customer_id" for o in operands):
                codes = [o.this for o in operands if isinstance(o, exp.Literal) and o.is_string]
                if any(c.strip("%").upper() != self.identity.customer_id.upper() for c in codes):
                    return True
        return False

    def _failed(self, purpose: str, query: str, error: str) -> str:
        self.attempts.append(Attempt(purpose, query, error=error))
        return f"{error} ({self.queries_left} queries left)"


def _is_nothing(result: QueryResult) -> bool:
    """No rows, or one row of zeros and NULLs, as COUNT and SUM return it."""
    return not result.rows or (len(result.rows) == 1 and not any(result.rows[0]))


def repeated_hint(query: str, result: QueryResult) -> str:
    """A "top 5 products" query without GROUP BY returns the 5 biggest order lines instead. The
    same name in several rows gives it away."""
    tree = sqlglot.parse_one(query, read=DIALECT)
    if not tree.args.get("limit") or not tree.args.get("order") or tree.args.get("group"):
        return ""
    for i, column in enumerate(result.columns):
        names = [row[i] for row in result.rows]
        if column.endswith("_name") and all(isinstance(n, str) for n in names) and len(set(names)) < len(names):
            return (f"\nNote: {column} repeats, so these rows are not one per name. If the question ranks "
                    "by name, GROUP BY it and rank by the total.")
    return ""


def render(result: QueryResult, max_rows: int = settings.MAX_LLM_ROWS,
           max_cell: int = settings.MAX_LLM_CELL) -> str:
    """Compact text table for the model. Of a long result only the first rows."""
    if not result.rows:
        return "0 rows"
    shown = result.rows
    if len(shown) > max_rows:
        shown = shown[:min(max_rows, settings.LONG_RESULT_ROWS)]
    count = f"{len(result.rows)} row{'s' if len(result.rows) != 1 else ''}"
    if result.truncated:
        count = f"More than {len(result.rows)} rows (cut off; use COUNT or SUM for totals)"
    if len(shown) < len(result.rows):
        count += f", first {len(shown)} shown"
    lines = [count, " | ".join(result.columns)]
    lines += [" | ".join(_cell(v, max_cell) for v in row) for row in shown]
    return "\n".join(lines)


def _cell(value: Any, max_cell: int) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    text = " ".join(str(value).split())
    return text if len(text) <= max_cell else text[:max_cell] + "..."


@tool
def make_plan(
    kind: Annotated[Kind, Field(description=(
        "exact: asks for one certain fact, list or action. several: names two or more things to see, or is a "
        "numbered list. comparison: compares things. open: an overview, analysis, report, summary, "
        "profile or 'how is X doing', without saying what to show"))],
    lookups: Annotated[list[str], Field(max_length=settings.MAX_LOOKUPS, description=(
        "What to look up: each one fact or list that a single query gives, with every name, date and filter"))],
    tables: Annotated[list[str], Field(
        description="Every table the queries need, also the ones that only connect others")],
) -> str:
    """Give the plan."""
    return "Noted."


@tool
def judge_scope(
    asks_for: Annotated[str, Field(max_length=150, description="Whose information the question asks for")],
    about_others: Annotated[bool, Field(description="true if it is not only about this customer")],
) -> str:
    """Say whether the question is about other customers."""
    return "Noted."


@tool
def choose_tables(
    tables: Annotated[list[str], Field(description="Names of the tables, or empty")],
) -> str:
    """Choose the tables that hold the missing information."""
    return "Noted."


@tool
def submit_answer(
    answer: Annotated[str, Field(description="Answer for the user, based only on query results")],
) -> str:
    """Give the final answer."""
    return "Noted."


def build_tools(work: Workspace | None) -> dict[str, BaseTool]:
    """Every tool, bound to one question's workspace (None: only to describe them). Their schemas never change between
    questions, so the prompt prefix stays cacheable."""

    @tool
    async def need_table(
        missing: Annotated[str, Field(description="The information your tables don't have")],
    ) -> str:
        """Get the schema of another table, if none of yours holds the information. Works once."""
        return await work.need_table(missing)

    @tool
    def similar_query() -> str:
        """A similar question from the past, with the queries that answered it."""
        return work.similar_query()

    @tool
    async def sample_rows(table: Annotated[str, Field(description="Table name")]) -> str:
        """A few example rows, to see how values are written. Never use them as the answer."""
        return await work.sample_rows(table)

    @tool
    async def run_query(
        purpose: Annotated[str, Field(description="What this query finds out, in a few words")],
        sql: Annotated[str, Field(description="One PostgreSQL SELECT statement")],
    ) -> str:
        """Run one read-only PostgreSQL SELECT. Returns rows, or an error to fix."""
        return await work.run_query(sql, purpose)

    @tool
    def cannot_answer(
        reason: Annotated[Reason, Field(description=(
            "write_request: asks to change, delete, create or cancel something. "
            "other_customer_data: a customer asks about someone else's data. "
            "not_in_database: no table or column holds this information."))],
        explanation: Annotated[str, Field(description="One short sentence for the user")],
    ) -> str:
        """End without an answer, when the question can't be answered by reading this database."""
        return "Noted."

    @tool
    def verdict(
        decision: Annotated[Decision, Field(description="approve: the draft is right. fix: it has a real mistake")],
        feedback: Annotated[str, Field(description="For fix: what is wrong and how to fix it. For approve: ok")],
    ) -> str:
        """Give your verdict on the draft."""
        return "Noted."

    tools = [similar_query, need_table, sample_rows, run_query, cannot_answer, verdict, submit_answer]
    return {t.name: t for t in tools}


# similar_query is not offered to the model: code calls it first if there is a similar question.
AGENT_TOOLS = ("run_query", "sample_rows", "need_table", "cannot_answer")
REVIEW_TOOLS = ("verdict",)
TAKEOVER_TOOLS = ("run_query", "need_table", "submit_answer", "cannot_answer")


def is_customer(work: Workspace) -> bool:
    return work.identity.role == CUSTOMER_ROLE
