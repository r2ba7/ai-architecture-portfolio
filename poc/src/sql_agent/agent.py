"""SqlAgent: the public entry point. Wires database, LLM, planner and graph together.

    customer check -> names in the question -> plan -> schema of the planned tables -> the graph,
    with a fresh context

The customer check (planner.about_others) is the first step for every customer's question, an LLM
call of its own: what is about other customers or the whole company is refused before anything is
planned. The Chat Service sends several topics as a numbered list; each is checked by itself, so the
ones that are allowed still get their answer. Staff may see everything, so they skip it.

With an example (a similar question from the past) the first step is to compare the two (reuse.py):

    same       code fills in the new names, numbers and years (fill.py) and runs the queries; the
               model only writes the answer, and no reviewer is needed
    different  the normal way

If code can't fill in the values, a query finds nothing, or the answer isn't approved, the question
is answered the normal way.

Hard stops: a simple question has SIMPLE_DEADLINE_S and SIMPLE_MAX_LLM_CALLS, a broad one (several
lookups in the plan, or several queries in the earlier question) the BROAD ones. Then the user gets
what was found so far.
"""

import asyncio
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import replace

import httpx
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, SystemMessage

from monitoring.track import stage

from . import planner, prompts, settings
from .database import Database, Identity
from .fill import fill_in
from .graph import RECURSION_LIMIT, REFUSALS, RunContext, build_graph, latest_results, run_ready
from .plot import plot_of
from .hooks import AgentHook, emit, total
from .llm import GatewayChat, build_llm, metrics_of
from .reuse import judge_reuse
from .schemas import (
    AskIn,
    AskOut,
    Example,
    ExampleQuery,
    PartReport,
    QueryReport,
    Reusable,
    Stage,
    Status,
)
from .tables import CUSTOMER_ROLE
from .tools import Attempt, Workspace, build_tools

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
    """llm and database can be replaced, e.g. in tests."""

    def __init__(
        self, *, llm: GatewayChat | None = None,
        database: Database | None = None, hooks: list[AgentHook] | None = None,
    ) -> None:
        self._http = httpx.AsyncClient(timeout=10)
        self.database = database or Database()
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

        role and customer_id must come from the verified login token. Raises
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
            reports, shortcut, reuse = [], None, None
            allowed = topics_of(request.question)
            if request.role == CUSTOMER_ROLE:
                allowed, unclear = [], 0
                with stage("customer check") as line:
                    for topic in topics_of(request.question):
                        others = await planner.about_others(replace(run, question=topic), config)
                        unclear += others is None
                        if others:
                            reports.append(refuse_other_customers(topic))
                        else:
                            allowed.append(topic)
                    if unclear:
                        line.set("ERROR", "gave no result; the SQL agent decides, and the database "
                                 "still shows only the customer's own rows")
                    elif reports:
                        line.set("WARNING", f"refused {len(reports)} of {len(reports) + len(allowed)}: "
                                 "about other customers")
                    else:
                        line.set("INFO", "only about the customer's own data")
            if not allowed:
                pass  # everything was refused
            elif request.example:
                example = request.example
                if len(example.queries) > 1:
                    run = broad(run)
                # Half of the time at most, so the normal way still has enough.
                first = replace(run, deadline=time.monotonic() + run.time_left / 2)
                reuse, report = await self._compare(first, example), None
                if reuse == "same":
                    ready = await self._fill_in(first, example)
                    tables = planner.Plan(tables=example.tables)
                    report = await self._answer(first, tables, config, ready=ready) if ready else None
                    shortcut = "fell_back"
                    if report and is_final(report):
                        shortcut, reports = "used", [report]
            if allowed and shortcut != "used":
                # Nothing was refused: the question as it came.
                mine = replace(run, question="\n".join(allowed) if reports else request.question)
                plan = await planner.plan(mine, config)
                if len(plan.lookups) > 1:
                    mine = broad(mine)
                # The plan can tell that reading the database won't answer it: then code does.
                part = refuse(mine.question, plan.refusal) if plan.refusal else await self._answer(mine, plan, config)
                reports = [part, *reports]
            answer, status = join(reports)
        except Exception as e:
            emit(self.hooks, "on_error", run_id, e)
            raise
        answered = [r for r in reports if r.status == "answered"]
        validated = bool(answered) and all(r.verdict == "approved" for r in answered)
        if answered and not validated:
            answer += UNCONFIRMED
        result = AskOut(
            status=status, answer=answer, validated=validated, parts=reports,
            shortcut=shortcut, reuse=reuse, steps=run.steps,
            providers=list(dict.fromkeys(c.provider for c in run.calls)),
            metrics=total(run.calls, time.monotonic() - start, run.work.timings),
        )
        emit(self.hooks, "on_finish", run_id, result)
        return result

    async def new_run(
        self, question: str, identity: Identity, run_id: str = "",
        on_stage: Callable[[Stage], None] = lambda stage: None,
    ) -> RunContext:
        """Everything a question needs."""
        work = Workspace(identity=identity, database=self.database,
                         catalog=await self.database.catalog())
        return RunContext(
            run_id=run_id, question=question, today=(await self.database.today()).isoformat(),
            llm=self.llm, http=self._http, work=work, tools={}, hooks=self.hooks,
            started=(now := time.monotonic()), deadline=now + settings.SIMPLE_DEADLINE_S, on_stage=on_stage,
            max_calls=settings.SIMPLE_MAX_LLM_CALLS)

    async def _compare(self, run: RunContext, example: Example) -> Reusable:
        """How much is the earlier question like this one? No verdict counts as different."""
        with stage("compare questions") as line:
            if example.identical:
                verdict, sure = "same", ""
            else:
                run.on_stage("explore")
                started_at, start = time.time(), time.perf_counter()
                try:
                    async with asyncio.timeout(max(run.time_left, 0)):
                        found, message = await judge_reuse(run.llm, [
                            SystemMessage(prompts.SAME_QUERY.system),
                            HumanMessage(prompts.same_query(run.question, example))])
                except TimeoutError:
                    line.set("WARNING", "no time left for it")
                    return "different"
                metrics = metrics_of(
                    message, "planner", prompts.SAME_QUERY, started_at, time.perf_counter() - start)
                metrics.step = "reuse_judge"
                run.calls.append(metrics)
                emit(self.hooks, "on_llm_call", run.run_id, metrics)
                verdict = found.verdict
                sure = f" ({found.probabilities[verdict]:.0%} sure)" if found.probabilities else ""
            # A customer's queries rely on seeing only their own rows, those of staff on seeing all.
            if verdict == "same" and example.by_customer != (run.work.identity.role == CUSTOMER_ROLE):
                verdict = "different"
            line.set("INFO", f"{verdict}{sure}")
        return verdict

    async def _fill_in(self, run: RunContext, example: Example) -> list[ExampleQuery] | None:
        name = next((n.value for n in example.names if n.kind == "customer"), None)
        customer = await run.work.find_customer(name) if name else None
        return fill_in(example, run.question, customer)

    async def _answer(
        self, run: RunContext, plan: planner.Plan, config: dict, ready: list[ExampleQuery] | None = None,
    ) -> PartReport | None:
        """Run the graph, in a workspace and context of its own. None if the ready queries didn't work."""
        started_at, start = time.time(), time.monotonic()

        work = replace(run.work, attempts=[], described={}, question=run.question,
                       lookups=plan.lookups, lookup_how=plan.how, ready=ready or [])
        work.queries_left = max(work.queries_left, work.several + settings.EXTRA_QUERIES)
        mine = replace(run, work=work, tools=build_tools(work))
        work.find_tables = lambda missing: planner.more_tables(mine, config, missing)
        await work.find_codes()
        work.get_schema(plan.tables)
        begin = await run_ready(mine) if ready else {}
        if begin is None:
            return None
        state = await self._graph.ainvoke(begin, context=mine, config=config)
        plots = [p for a in latest_results(work) if (p := plot_of(a.result, a.purpose.strip()))] \
            if state["status"] == "answered" else []
        return PartReport(
            question=run.question, lookups=plan.lookups, tables=list(work.described), status=state["status"],
            answer=state["answer"], queries=[_report(a) for a in work.attempts],
            answered_by="agent", verdict=state.get("verdict", "no_verdict"), plots=plots,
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


def broad(run: RunContext) -> RunContext:
    """The limits of a broad question, counted from when the question came in."""
    return replace(run, deadline=max(run.deadline, run.started + settings.BROAD_DEADLINE_S),
                   max_calls=max(run.max_calls, settings.BROAD_MAX_LLM_CALLS))


def topics_of(question: str) -> list[str]:
    """The topics of a numbered list, or the question itself."""
    lines = [line.strip() for line in question.strip().splitlines() if line.strip()]
    if len(lines) > 1 and all(NUMBERED.match(line) for line in lines):
        return [NUMBERED.sub("", line) for line in lines]
    return [question]


def refuse_other_customers(question: str) -> PartReport:
    return refuse(question, "other_customer_data")


def refuse(question: str, reason: str) -> PartReport:
    """A question that is not passed on to the agent: refused, or not in the database."""
    return PartReport(
        question=question, tables=[], status="unanswerable" if reason == "not_in_database" else "refused",
        answer=REFUSALS[reason], queries=[], answered_by="agent", verdict="no_verdict", started_at=time.time())


def is_final(report: PartReport) -> bool:
    """Is the answer from an example good enough? "Not in the database" isn't: the example's tables
    may have been the wrong ones."""
    return report.status == "refused" or (
        report.status == "answered" and report.verdict == "approved")


def join(reports: list[PartReport]) -> tuple[str, Status]:
    """The answer, and which topics of a customer's message were refused."""
    if len(reports) == 1:
        return reports[0].answer, reports[0].status
    if not any(r.status == "answered" for r in reports):
        # One reason is enough; a refusal says more than a failure.
        order: list[Status] = ["refused", "unanswerable", "failed"]
        first = min(reports, key=lambda r: order.index(r.status))
        return first.answer, first.status
    return "\n\n".join(r.answer if r.status == "answered" else f"{r.question}\n{r.answer}"
                       for r in reports), "answered"


def _report(attempt: Attempt) -> QueryReport:
    result = attempt.result
    base = {"purpose": attempt.purpose, "sql": attempt.sql, "started_at": attempt.started_at,
            "duration_ms": attempt.duration_ms}
    if result is None:
        return QueryReport(**base, error=attempt.error)
    return QueryReport(
        **base, written=attempt.query.written, columns=result.columns,
        rows=result.rows[:settings.REPORT_ROWS], row_count=len(result.rows),
        truncated=result.truncated, total=result.total)


async def _run_check(check: Callable[[], Awaitable[str]]) -> dict:
    try:
        return {"ok": True, "detail": await asyncio.wait_for(check(), CHECK_TIMEOUT_S)}
    except Exception as e:  # any failure means "unhealthy"; the type is enough, no internals
        return {"ok": False, "detail": type(e).__name__}
