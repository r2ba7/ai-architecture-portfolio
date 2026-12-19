"""SqlAgent: the public entry point. Wires database, guard, LLM, planner and graph together.

    plan -> for each part: schema of its tables -> the graph, with a fresh context -> join
"""

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import replace

import httpx
from langchain_core.callbacks import BaseCallbackHandler

from . import planner, settings
from .database import Database, Identity
from .graph import RECURSION_LIMIT, REFUSALS, RunContext, build_graph
from .guard_client import HttpSqlGuard, SqlGuard
from .hooks import AgentHook, emit, total
from .llm import GatewayChat, build_llm
from .schemas import AskIn, AskOut, PartReport, QueryReport, Stage, Status
from .tables import CUSTOMER_ROLE
from .tools import Attempt, Part, Workspace, build_tools

CHECK_TIMEOUT_S = 8.0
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
        callbacks: list[BaseCallbackHandler] | None = None,
        on_stage: Callable[[Stage], None] = lambda stage: None,
    ) -> AskOut:
        """Answer one question.

        role and customer_id must come from the verified login token. Raises GuardUnavailable,
        LLMUnavailable or a psycopg error when a dependency is down. on_stage is called whenever
        the agent starts something new, e.g. to show progress.
        """
        request = AskIn(question=question, role=role, customer_id=customer_id)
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
            parts = await planner.plan(run, config)
            reports = []
            for i, part in enumerate(parts):
                reports.append(await self._answer(run, part, len(parts) - i, config))
            answer, status = join(parts, reports)
        except Exception as e:
            emit(self.hooks, "on_error", run_id, e)
            raise
        answered = [r for r in reports if r.status == "answered"]
        validated = bool(answered) and all(r.verdict == "approved" for r in answered)
        if answered and not validated:
            answer += UNCONFIRMED
        result = AskOut(
            status=status, answer=answer, validated=validated, parts=reports, steps=run.steps,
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
        self, run: RunContext, part: Part, parts_left: int, config: dict
    ) -> PartReport:
        """Run the graph for one part, in a workspace and context of its own."""
        work = replace(run.work, attempts=[], described={}, question=part.question)
        # Every part gets its share of the time, so an early one can't use it all.
        mine = replace(run, question=part.question, work=work, tools=build_tools(work),
                       deadline=time.monotonic() + run.time_left / parts_left)
        if work.identity.role == CUSTOMER_ROLE and await planner.about_others(mine, config):
            return PartReport(
                question=part.question, tables=[], status="refused",
                answer=REFUSALS["other_customer_data"], queries=[], answered_by="agent",
                verdict="no_verdict")
        work.find_tables = lambda missing: planner.more_tables(mine, config, missing)
        work.get_schema(part.tables)
        state = await self._graph.ainvoke({}, context=mine, config=config)
        return PartReport(
            question=part.question, tables=list(work.described), status=state["status"],
            answer=state["answer"], queries=[_report(a) for a in work.attempts],
            answered_by="validator" if state.get("took_over") else "agent",
            verdict=state.get("verdict", "no_verdict"), feedback=state.get("feedback") or None)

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
    if result is None:
        return QueryReport(purpose=attempt.purpose, sql=attempt.sql, error=attempt.error)
    return QueryReport(
        purpose=attempt.purpose, sql=attempt.sql, columns=result.columns,
        rows=result.rows[:settings.REPORT_ROWS], row_count=len(result.rows),
        truncated=result.truncated)


async def _run_check(check: Callable[[], Awaitable[str]]) -> dict:
    try:
        return {"ok": True, "detail": await asyncio.wait_for(check(), CHECK_TIMEOUT_S)}
    except Exception as e:  # any failure means "unhealthy"; the type is enough, no internals
        return {"ok": False, "detail": type(e).__name__}
