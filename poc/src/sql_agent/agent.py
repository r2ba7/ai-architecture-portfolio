"""SqlAgent: the public entry point. Wires database, guard, LLM, planner and graph together.

    customer check -> plan -> for each part: schema of its tables -> the graph, with a fresh
    context -> join

The customer check (planner.about_others) is the first step for every customer's question, an LLM
call of its own: what is about other customers or the whole company is refused before anything is
planned. The Chat Service sends several topics as a numbered list; each is checked by itself, so the
ones that are allowed still get their answer. Staff may see everything, so they skip it.

With an example (a similar question from the past) there is no plan: the agent starts from its
tables and queries. If that gives no checked answer, the question is answered the normal way.
"""

import asyncio
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import replace

import httpx
from langchain_core.callbacks import BaseCallbackHandler

from monitoring.track import stage

from . import planner, settings
from .database import Database, Identity
from .graph import RECURSION_LIMIT, REFUSALS, RunContext, build_graph
from .guard_client import HttpSqlGuard, SqlGuard
from .hooks import AgentHook, emit, total
from .llm import GatewayChat, build_llm
from .schemas import AskIn, AskOut, Example, PartReport, QueryReport, Stage, Status
from .tables import CUSTOMER_ROLE
from .tools import Attempt, Part, Workspace, build_tools

CHECK_TIMEOUT_S = 8.0
MAX_NAMES = 100_000  # of one kind
NAMES = {
    "customer": ["SELECT customer_id FROM customers", "SELECT company_name FROM customers"],
    "person": [
        "SELECT contact_name FROM customers", "SELECT contact_name FROM suppliers",
        "SELECT first_name || ' ' || last_name FROM employees", "SELECT first_name FROM employees",
        "SELECT last_name FROM employees"],
    "supplier": ["SELECT company_name FROM suppliers"],
    "shipper": ["SELECT company_name FROM shippers"],
    "product": ["SELECT product_name FROM products"],
    "category": ["SELECT category_name FROM categories"],
    "country": ["SELECT DISTINCT country FROM customers", "SELECT DISTINCT country FROM suppliers",
                "SELECT DISTINCT country FROM employees"],
    "city": ["SELECT DISTINCT city FROM customers", "SELECT DISTINCT city FROM suppliers",
             "SELECT DISTINCT city FROM employees"],
}
NUMBERED = re.compile(r"\d+\.\s+")
UNCONFIRMED = "\n\nNote: an automatic check could not confirm this answer."


class SqlAgent:
    """guard and llm can be replaced, e.g. in tests."""

    def __init__(
        self, *, guard: SqlGuard | None = None, llm: GatewayChat | None = None,
        database: Database | None = None, hooks: list[AgentHook] | None = None,
    ) -> None:
        self._http = httpx.AsyncClient(timeout=10)
        self.database = database or Database()
        self.guard = guard or HttpSqlGuard(self._http)
        self.llm = llm or build_llm()
        self.hooks = hooks or []
        self._graph = build_graph()
        self._slots = asyncio.Semaphore(settings.MAX_CONCURRENT)

    async def open(self) -> None:
        await self.database.open()

    async def close(self) -> None:
        await self.database.close()
        await self._http.aclose()

    async def ask(
        self, question: str, role: str, customer_id: str | None = None, *,
        example: Example | None = None,
        callbacks: list[BaseCallbackHandler] | None = None,
        on_stage: Callable[[Stage], None] = lambda stage: None,
    ) -> AskOut:
        """Answer one question.

        role and customer_id must come from the verified login token. Raises GuardUnavailable,
        LLMUnavailable or a psycopg error when a dependency is down. on_stage is called whenever
        the agent starts something new, e.g. to show progress.
        """
        request = AskIn(question=question, role=role, customer_id=customer_id, example=example)
        if self._slots.locked():
            on_stage("waiting")
        async with self._slots:
            return await self._run(request, callbacks or [], on_stage)

    async def _run(
        self, request: AskIn, callbacks: list[BaseCallbackHandler], on_stage: Callable[[Stage], None]
    ) -> AskOut:
        run_id = uuid.uuid4().hex
        start = time.monotonic()
        emit(self.hooks, "on_start", run_id, request)
        try:
            run = await self.new_run(
                request.question, Identity(request.role, request.customer_id), run_id, on_stage)
            config = {"recursion_limit": RECURSION_LIMIT, "callbacks": callbacks,
                      "run_name": "sql_agent"}
            parts, reports, shortcut = [], [], None
            allowed = topics_of(request.question)
            if request.role == CUSTOMER_ROLE:
                allowed, unclear = [], 0
                with stage("customer check") as line:
                    for topic in topics_of(request.question):
                        others = await planner.about_others(replace(run, question=topic), config)
                        unclear += others is None
                        if others:
                            parts.append(Part(topic="", question=topic, tables=[]))
                            reports.append(refuse_other_customers(topic))
                        else:
                            allowed.append(topic)
                    if unclear:
                        line.set("ERROR", "gave no result; the SQL agent decides, and the database "
                                 "still shows only the customer's own rows")
                    elif parts:
                        line.set("WARNING", f"refused {len(parts)} of {len(parts) + len(allowed)}: "
                                 "about other customers")
                    else:
                        line.set("INFO", "only about the customer's own data")
            if not allowed:
                pass  # everything was refused
            elif request.example:
                part = Part(topic="", question=request.question, tables=request.example.tables)
                # Half of the time at most, so the normal way still has enough.
                report = await self._answer(run, part, 2, config, request.example)
                shortcut = "used" if is_final(report) else "fell_back"
                if shortcut == "used":
                    parts, reports = [part], [report]
            if allowed and shortcut != "used":
                # Nothing was refused: the question as it came.
                question = "\n".join(allowed) if parts else request.question
                planned = await planner.plan(replace(run, question=question), config)
                answers = [await self._answer(run, part, len(planned) - i, config)
                           for i, part in enumerate(planned)]
                parts, reports = [*planned, *parts], [*answers, *reports]
            answer, status = join(parts, reports)
        except Exception as e:
            emit(self.hooks, "on_error", run_id, e)
            raise
        answered = [r for r in reports if r.status == "answered"]
        validated = bool(answered) and all(r.verdict == "approved" for r in answered)
        if answered and not validated:
            answer += UNCONFIRMED
        result = AskOut(
            status=status, answer=answer, validated=validated, parts=reports,
            shortcut=shortcut, steps=run.steps,
            providers=list(dict.fromkeys(c.provider for c in run.calls)),
            metrics=total(run.calls, time.monotonic() - start),
        )
        emit(self.hooks, "on_finish", run_id, result)
        return result

    async def new_run(
        self, question: str, identity: Identity, run_id: str = "",
        on_stage: Callable[[Stage], None] = lambda stage: None,
    ) -> RunContext:
        """Everything a whole question needs; _answer makes one per part from it."""
        work = Workspace(identity=identity, database=self.database, guard=self.guard,
                         catalog=await self.database.catalog())
        return RunContext(
            run_id=run_id, question=question, today=(await self.database.today()).isoformat(),
            llm=self.llm, http=self._http, work=work, tools={}, hooks=self.hooks,
            deadline=time.monotonic() + settings.DEADLINE_S, on_stage=on_stage)

    async def _answer(
        self, run: RunContext, part: Part, parts_left: int, config: dict,
        example: Example | None = None,
    ) -> PartReport:
        """Run the graph for one part, in a workspace and context of its own."""
        started_at, start = time.time(), time.monotonic()

        work = replace(run.work, attempts=[], described={}, question=part.question, example=example)
        if example:
            work.queries_left = max(
                work.queries_left, len(example.queries) + settings.EXAMPLE_EXTRA_QUERIES)
        # Every part gets its share of the time, so an early one can't use it all.
        mine = replace(run, question=part.question, work=work, tools=build_tools(work),
                       deadline=time.monotonic() + run.time_left / parts_left)
        work.find_tables = lambda missing: planner.more_tables(mine, config, missing)
        await work.find_codes()
        work.get_schema(part.tables)
        state = await self._graph.ainvoke({}, context=mine, config=config)
        return PartReport(
            question=part.question, tables=list(work.described), status=state["status"],
            answer=state["answer"], queries=[_report(a) for a in work.attempts],
            answered_by="validator" if state.get("took_over") else "agent",
            verdict=state.get("verdict", "no_verdict"), feedback=state.get("feedback") or None,
            started_at=started_at, duration_ms=round((time.monotonic() - start) * 1000))

    async def names(self) -> dict[str, list[str]]:
        """Every name in the database, by what it is, to take them out of stored questions."""
        staff = Identity("admin")
        found: dict[str, list[str]] = {}
        for kind, queries in NAMES.items():
            names: set[str] = set()
            for query in queries:
                result = await self.database.run_select(staff, query, MAX_NAMES)
                if result.truncated:
                    raise RuntimeError(f"more than {MAX_NAMES} names: {kind}")
                names |= {" ".join(row[0].split()) for row in result.rows if row[0] and row[0].strip()}
            found[kind] = sorted(names)
        return found

    async def health(self) -> dict[str, dict]:
        checks = {
            "database": self.database.health, "llm_gateway": self._gateway_health,
            "sql_guard": self.guard.health,
        }
        results = await asyncio.gather(*(_run_check(c) for c in checks.values()))
        return dict(zip(checks, results))

    async def _gateway_health(self) -> str:
        r = await self._http.get(f"{settings.GATEWAY_URL}/health")
        r.raise_for_status()
        body = r.json()
        if body["status"] != "ok":
            raise RuntimeError("no LLM provider is healthy")
        return f"active provider: {body['active_provider']}"


def topics_of(question: str) -> list[str]:
    """The topics of a numbered list, or the question itself."""
    lines = [line.strip() for line in question.strip().splitlines() if line.strip()]
    if len(lines) > 1 and all(NUMBERED.match(line) for line in lines):
        return [NUMBERED.sub("", line) for line in lines]
    return [question]


def refuse_other_customers(question: str) -> PartReport:
    return PartReport(
        question=question, tables=[], status="refused", answer=REFUSALS["other_customer_data"],
        queries=[], answered_by="agent", verdict="no_verdict", started_at=time.time())


def is_final(report: PartReport) -> bool:
    """Is the answer from an example good enough? "Not in the database" isn't: the example's tables
    may have been the wrong ones."""
    return report.status == "refused" or (
        report.status == "answered" and report.verdict == "approved")


def join(parts: list[Part], reports: list[PartReport]) -> tuple[str, Status]:
    """One answer from the checked answers of the parts. Code does it: an LLM call would take long
    and could change a number."""
    if len(reports) == 1:
        return reports[0].answer, reports[0].status
    if not any(r.status == "answered" for r in reports):
        # One reason is enough; a refusal says more than a failure.
        order: list[Status] = ["refused", "unanswerable", "failed"]
        first = min(reports, key=lambda r: order.index(r.status))
        return first.answer, first.status
    sections = [f"{p.topic.strip() or p.question}\n{r.answer}" for p, r in zip(parts, reports)]
    return "\n\n".join(sections), "answered"


def _report(attempt: Attempt) -> QueryReport:
    result = attempt.result
    base = {"purpose": attempt.purpose, "sql": attempt.sql, "started_at": attempt.started_at,
            "duration_ms": attempt.duration_ms}
    if result is None:
        return QueryReport(**base, error=attempt.error)
    return QueryReport(
        **base, written=attempt.query.written, columns=result.columns,
        rows=result.rows[:settings.REPORT_ROWS], row_count=len(result.rows),
        truncated=result.truncated)


async def _run_check(check: Callable[[], Awaitable[str]]) -> dict:
    try:
        return {"ok": True, "detail": await asyncio.wait_for(check(), CHECK_TIMEOUT_S)}
    except Exception as e:  # any failure means "unhealthy"; the type is enough, no internals
        return {"ok": False, "detail": type(e).__name__}
