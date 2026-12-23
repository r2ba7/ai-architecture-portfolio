"""What happens to a question before the agent starts.

    about_others for customers only, before the plan: does it ask about other customers?
    plan         question + names and purpose of every table and their links -> can it be
                 answered by reading them (no: code refuses), what to look up (always at least
                 one thing, at most MAX_LOOKUPS), and the candidate tables
    more_tables  the same choice again, for a table the agent turned out to miss

Each LLM call has a context of its own, so the agent never sees the tables that were not
chosen.
"""

import logging
import re

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ValidationError

from models.scope import read_scope, scope_request
from prompt_tracking.prompt import Prompt

from . import prompts, settings
from .graph import RunContext, invoke
from .tools import LookupPlan, Workspace, choose_tables, judge_scope, make_plan

log = logging.getLogger("sql_agent")
STEPS = {"sql.scope.check": "customer_check", "sql.plan.lookups": "plan", "sql.plan.more_tables": "more_tables"}
PLACEHOLDER = re.compile(r"\bX\b")  # as in the plan prompt's examples: "Revenue per year of customer X"


class Plan(BaseModel):
    lookups: list[str] = []  # what each query finds; always at least one when it comes from plan()
    how: list[str] = []  # per lookup: its tables and measure, for the agent
    tables: list[str] = []
    refusal: str = ""  # write_request or not_in_database: code answers, the agent doesn't run


class Planned(BaseModel):
    """What the LLM gave make_plan. A lookup given as plain text has no tables or measure."""

    answerable: bool = True
    reason: str = "none"
    lookups: list[LookupPlan | str] = []


class Choice(BaseModel):
    tables: list[str]


async def plan(run: RunContext, config: RunnableConfig) -> Plan:
    """What to look up, and where. If that fails, the agent gets the question without tables and has
    to ask for them."""
    run.on_stage("explore")
    await run.work.find_names(run.question)
    args = await _fill_in(run, config, prompts.PLAN, make_plan, tables=run.work.list_tables(),
                          links=run.work.list_links(), names=prompts.names(run.work),
                          question=prompts.wrap_question(run.question))
    try:
        planned = Planned.model_validate(args)
    except ValidationError:
        return Plan(lookups=[run.question])
    if not planned.answerable and planned.reason in ("write_request", "not_in_database"):
        return Plan(lookups=[run.question], refusal=planned.reason)
    items = [LookupPlan(find=x) if isinstance(x, str) else x for x in planned.lookups]
    items = [x for x in items if x.find.strip()][:settings.MAX_LOOKUPS]
    if not items or any(PLACEHOLDER.search(x.find) for x in items):
        return Plan(lookups=[run.question])  # no plan, or the prompt's example copied: the question is the one lookup
    tables = run.work.known([t for x in items for t in x.tables])
    return Plan(lookups=[" ".join(x.find.split()) for x in items], how=[_how(x, run.work) for x in items],
                tables=tables)


def _how(item: LookupPlan, work: Workspace) -> str:
    """"tables: orders -> order_details; measure: count of orders", with only real tables."""
    parts = []
    tables = work.known(item.tables)
    if tables:
        parts.append("tables: " + " -> ".join(tables))
    if item.measure.strip():
        parts.append("measure: " + " ".join(item.measure.split()).replace("<", "(").replace(">", ")"))
    return "; ".join(parts)


async def about_others(run: RunContext, config: RunnableConfig) -> bool | None:
    """The database hides other customers' rows, so "the best customer" would always be the one
    asking. Such a question must be refused instead. A call of its own, because as one more field of
    the plan it was right less often (scripts/test_scope.py). None: the LLM can't say
    it, so the agent decides."""
    run.on_stage("explore")
    if not settings.SCOPE_BY_DECISION_MODEL:
        return await scope_by_llm(run, config)
    choice, probability = await scope_by_decision_model(run) or (None, 0.0)
    if probability < settings.SCOPE_MIN_PROBABILITY:
        by_llm = await scope_by_llm(run, config)
        choice = choice if by_llm is None else by_llm
    return choice


async def scope_by_decision_model(run: RunContext) -> tuple[bool, float] | None:
    """(about others, probability), or None if no decision model answered."""
    try:
        r = await run.http.post(
            f"{settings.DECISION_GATEWAY_URL}/v1/decisions",
            json=scope_request(run.question), timeout=settings.DECISION_TIMEOUT_S)
        r.raise_for_status()
        return read_scope(r.json())
    except (httpx.HTTPError, KeyError, ValueError) as e:
        log.warning("The decision model gave no scope: %s", type(e).__name__)
        return None


async def scope_by_llm(run: RunContext, config: RunnableConfig) -> bool | None:
    args = await _fill_in(run, config, prompts.SCOPE, judge_scope,
                          customer=await _customer(run),
                          question=prompts.wrap_question(run.question))
    answer = (args or {}).get("about_others")
    return answer if isinstance(answer, bool) else None


async def _customer(run: RunContext) -> str:
    """The customer who asks: code, company and contact."""
    own = await run.work.database.run_select(
        run.work.identity, "SELECT customer_id, company_name, contact_name FROM customers", 1)
    return ", ".join(str(v) for row in own.rows for v in row)


async def more_tables(run: RunContext, config: RunnableConfig, missing: str) -> list[str]:
    unseen = [t for t in run.work.tables if t not in run.work.described]
    if not unseen:
        return []
    args = await _fill_in(
        run, config, prompts.MORE_TABLES, choose_tables,
        used=", ".join(run.work.described) or "none", tables=run.work.list_tables(unseen),
        question=prompts.wrap_question(run.question), missing=missing[:300])
    try:
        return [t for t in run.work.known(Choice.model_validate(args).tables) if t in unseen]
    except ValidationError:
        return []


async def _fill_in(
    run: RunContext, config: RunnableConfig, prompt: Prompt, tool: BaseTool, **values: str
) -> dict | None:
    """The arguments the LLM gave this one tool, or None. values: what the user message needs."""
    messages = [SystemMessage(prompts.system_prompt(prompt, run.work, run.today)),
                HumanMessage(prompt.user.format(**values))]
    message = await invoke(run, "planner", prompt, messages, [tool], settings.MAX_OUTPUT_TOKENS, config,
                           step=STEPS.get(prompt.id, prompt.id),
                           must_call_tool=True, thinking=False)
    calls = message.tool_calls if message else []
    return next((c["args"] for c in calls if c["name"] == tool.name), None)
