"""The input stage after the guard: an agent turns every message into queries with routes.

Qwen gets the message with the memory already in it: the summary of the user's previous
conversations, the summary of this one, the latest turns, and, if the assistant's latest answer
asked the user something, the unfinished request with that question. Most messages need nothing
more, so most runs are one call: submit, with queries, each paired with a route (documents,
database, conversation, other, or clarify with the question to ask the user).

Names of the sales database in the message are looked up by code and come with it too, with what
each one is (a customer only hears of products and shippers).

Tools are only for what isn't given: the user's recent messages from all their conversations, the
documents and tables, and which words are names in the sales database.

Asking the user is the last resort: a submit with a clarify is turned down until the agent has read
the recent messages too. After it, the measured router chooses the place of every documents,
database or other query (graph.py); conversation and clarify stay as the agent chose.

Limits: INPUT_AGENT_MAX_CALLS calls and INPUT_AGENT_MAX_S seconds. If it doesn't submit within
them, the router takes the message as it is, and the log says so.
"""

import asyncio
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import openai
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from monitoring.track import stage
from sql_agent.llm import GatewayChat

from . import settings
from .clients import ServiceError, Services
from .memory import Memory, Said, said_text
from .names import FOR_CUSTOMERS, FOR_STAFF, NameList
from .overview import Overview
from .prompts import INPUT_AGENT_PROMPT
from .router import name_lines
from .trace import llm_use, trace

log = logging.getLogger("chat")

AgentRoute = Literal["documents", "database", "conversation", "other", "clarify"]
CHECK_BEFORE_ASKING = ("get_recent_messages",)
TO_PLACE = {"documents": "documents", "database": "orders", "conversation": "memory", "other": "other",
            "clarify": "clarify"}


class Query(BaseModel):
    query: str = Field(description="One request, understandable on its own")
    route: AgentRoute
    ask: str = Field(default="", description="For clarify: the question to the user. Empty otherwise")


class Submitted(BaseModel):
    queries: list[Query] = Field(min_length=1, max_length=12)


@dataclass
class AgentResult:
    queries: list[Query]  # empty if it didn't submit
    calls: int  # LLM calls
    seconds: float
    tools: list[str] = field(default_factory=list)  # in the order they were used
    stopped: str = ""  # why it ended without submitting


@dataclass(frozen=True)
class Asker:
    message: str
    role: str
    customer_id: str | None
    username: str
    conversation_id: str | None
    memory: Memory


class InputAgent:
    def __init__(self, build_llm: Callable[..., GatewayChat], services: Services, names: NameList,
                 overview: Overview) -> None:
        thinking = settings.INPUT_AGENT_THINKING
        self._llm = build_llm(
            settings.INPUT_AGENT_THINKING_TOKENS if thinking else settings.INPUT_AGENT_MAX_TOKENS, temperature=0)
        self._extra = {"chat_template_kwargs": {"enable_thinking": thinking}}
        self._services, self._names, self._overview = services, names, overview

    async def __call__(self, asker: Asker) -> AgentResult:
        start = time.monotonic()
        result = AgentResult(queries=[], calls=0, seconds=0.0)
        with stage("input agent") as line, trace().step("check", "input_agent", message=asker.message) as step:
            try:
                async with asyncio.timeout(settings.INPUT_AGENT_MAX_S):
                    await self._run(asker, result)
            except TimeoutError:
                result.stopped = f"no submit within {settings.INPUT_AGENT_MAX_S:.0f} s"
            result.seconds = round(time.monotonic() - start, 2)
            step.output = {"submitted": bool(result.queries), "calls": result.calls, "seconds": result.seconds,
                           "tools": result.tools, "stopped": result.stopped,
                           "thinking": settings.INPUT_AGENT_THINKING,
                           "queries": [q.model_dump() for q in result.queries]}
            if result.queries:
                line.set("INFO", f"submitted {len(result.queries)} queries after {result.calls} calls",
                         calls=result.calls)
            else:
                line.set("WARNING", f"no submit ({result.stopped}): the router takes the message",
                         calls=result.calls)
        return result

    async def _run(self, asker: Asker, result: AgentResult) -> None:
        tools = self._tools(asker)
        by_name = {t.name: t for t in tools}
        bound = self._llm.bind_tools(tools, tool_choice="required", parallel_tool_calls=True)
        known = await self._names.get()
        names = known.find(asker.message, FOR_CUSTOMERS if asker.role == "customer" else FOR_STAFF)
        messages: list[BaseMessage] = [SystemMessage(INPUT_AGENT_PROMPT.system.format(who=_who(asker))),
                                       HumanMessage(_first_message(asker) + name_lines(names))]
        while result.calls < settings.INPUT_AGENT_MAX_CALLS:
            with trace().step("llm", "input_agent") as step:
                try:
                    message = await bound.ainvoke(messages, extra_body=self._extra)
                except openai.OpenAIError as e:
                    raise ServiceError("LLM Gateway", e) from e
                step.llm = llm_use(message, INPUT_AGENT_PROMPT)
                step.output = {"calls": [f"{c['name']}({json.dumps(c['args'], ensure_ascii=False)[:300]})"
                                         for c in message.tool_calls]}
            result.calls += 1
            messages.append(message)
            if not message.tool_calls:
                messages.append(HumanMessage(INPUT_AGENT_PROMPT.texts["nudge"]))
                continue
            for call in message.tool_calls:
                result.tools.append(call["name"])
                if call["name"] == "submit":
                    try:
                        submitted = Submitted.model_validate(call["args"])
                    except ValueError as e:
                        output = f"ERROR: not a valid list of queries: {str(e)[:300]}"
                    else:
                        output = _accept(submitted, result)
                        if output is None:
                            return
                elif call["name"] not in by_name:
                    output = f"ERROR: no such tool. Tools: {', '.join(by_name)}."
                else:
                    try:
                        output = str(await by_name[call["name"]].ainvoke(call["args"]))
                    except ServiceError as e:
                        output = f"ERROR: {e}"
                    except ValueError as e:
                        output = f"ERROR: wrong arguments: {str(e)[:200]}"
                messages.append(ToolMessage(output[:4000], tool_call_id=call["id"], name=call["name"]))
            for bad in message.invalid_tool_calls:
                messages.append(ToolMessage("ERROR: the arguments were not valid JSON.",
                                            tool_call_id=bad["id"] or "invalid", name=bad["name"] or "unknown"))
        result.stopped = f"no submit after {result.calls} calls"

    def _tools(self, asker: Asker) -> list[StructuredTool]:
        async def get_recent_messages(limit: int = 30) -> str:
            """The user's latest messages with the answers, from all their conversations, oldest first."""
            found = await self._services.recent_messages(
                asker.username, asker.role, asker.customer_id, asker.conversation_id)
            return said_text([Said(**m) for m in found][-max(1, min(limit, 30)):])

        async def list_documents() -> str:
            """Our documents this user may read: title, description and sections."""
            return await self._overview.documents(asker.role) or "none"

        async def list_tables() -> str:
            """The tables of our sales database this user may use, with what each holds."""
            return await self._overview.tables(asker.role)

        async def find_names(text: str) -> str:
            """Which words in the text are names in our sales database, and what each one is."""
            known = await self._names.get()
            found = known.find(text, FOR_CUSTOMERS if asker.role == "customer" else FOR_STAFF)
            return "\n".join(f"{n}: {k}" for n, k in found.items()) or "no known names"

        def submit(queries: list[Query]) -> str:
            """Finish: the queries, each with its route. clarify needs ask, the question to the user."""
            return "submitted"

        functions: list[Callable[..., Any]] = [get_recent_messages, list_documents, list_tables, find_names, submit]
        return [StructuredTool.from_function(
            func=None if asyncio.iscoroutinefunction(f) else f,
            coroutine=f if asyncio.iscoroutinefunction(f) else None) for f in functions]


def _who(asker: Asker) -> str:
    if asker.role == "customer":
        return INPUT_AGENT_PROMPT.texts["customer"].format(customer_id=asker.customer_id)
    return INPUT_AGENT_PROMPT.texts["staff"]


def _first_message(asker: Asker) -> str:
    """The message with everything most messages need: the memory and the open question, if any."""
    asked = asker.memory.turns[-1].asked if asker.memory.turns else []
    open_question = INPUT_AGENT_PROMPT.texts["asked"].format(items="".join(
        INPUT_AGENT_PROMPT.texts["asked_item"].format(query=a.query, ask=a.ask) for a in asked)) if asked else ""
    return INPUT_AGENT_PROMPT.user.format(
        memory=asker.memory.as_text(), open_question=open_question, message=asker.message)


def _accept(submitted: Submitted, result: AgentResult) -> str | None:
    """None if the queries are taken (in result.queries), otherwise why not, for the agent."""
    queries = [q for q in submitted.queries if q.query.strip()]
    unchecked = [name for name in CHECK_BEFORE_ASKING if name not in result.tools]
    if any(q.route == "clarify" for q in queries) and unchecked:
        return INPUT_AGENT_PROMPT.texts["check_first"].format(tools=", ".join(unchecked))
    result.queries = queries
    return None


def to_place(route: AgentRoute) -> str:
    return TO_PLACE[route]
