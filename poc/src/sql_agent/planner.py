"""What happens to a question before the agent starts.

    about_others for customers only, before the plan: does it ask about other customers?
    plan         question + names and purpose of every table -> 1 to MAX_PARTS small questions,
                 each with its candidate tables
    more_tables  the same choice again, for a table the agent turned out to miss

Each LLM call has a context of its own, so the agent never sees the tables that were not
chosen.
"""

import logging

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ValidationError

from models.scope import read_scope, scope_request
from prompt_tracking.prompt import Prompt

from . import prompts, settings
from .graph import RunContext, invoke
from .tools import Part, choose_tables, judge_scope, make_plan

log = logging.getLogger("sql_agent")


class Plan(BaseModel):
    parts: list[Part]


class Choice(BaseModel):
    tables: list[str]


async def plan(run: RunContext, config: RunnableConfig) -> list[Part]:
    """Split the question and choose tables. If that fails, the agent gets the whole question
    without tables and has to ask for them."""
    run.on_stage("explore")
    args = await _fill_in(run, config, prompts.PLAN, make_plan, tables=run.work.list_tables(),
                          question=prompts.wrap_question(run.question))
    try:
        parts = Plan.model_validate(args).parts[:settings.MAX_PARTS]
    except ValidationError:
        parts = []
    parts = [p.model_copy(update={"tables": run.work.known(p.tables)})
             for p in parts if p.question.strip()]
    if len(parts) > 1:
        return parts
    # One part: the user's own words, not a rewritten version.
    if parts:
        return [parts[0].model_copy(update={"topic": "", "question": run.question})]
    return [Part(topic="", question=run.question, tables=[])]


async def about_others(run: RunContext, config: RunnableConfig) -> bool:
    """The database hides other customers' rows, so "the best customer" would always be the one
    asking. Such a question must be refused instead. A call of its own, because as one more field of
    the plan it was right less often (scripts/test_scope.py). If the LLM can't say it, the agent
    decides."""
    run.on_stage("explore")
    if not settings.SCOPE_BY_DECISION_MODEL:
        return await scope_by_llm(run, config) is True
    choice, probability = await scope_by_decision_model(run) or (None, 0.0)
    if probability < settings.SCOPE_MIN_PROBABILITY:
        by_llm = await scope_by_llm(run, config)
        choice = choice if by_llm is None else by_llm
    return choice is True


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
                           must_call_tool=True, thinking=False)
    calls = message.tool_calls if message else []
    return next((c["args"] for c in calls if c["name"] == tool.name), None)
