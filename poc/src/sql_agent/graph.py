"""The agent as a LangGraph graph. It starts with the plan (see planner.py): what to look up, the
schema of the candidate tables and the names in the question. A broad question gets all its queries
in one reply, then one answer, because every LLM call takes time on the shared GPU.

    agent <-> tools            write queries, run them; a failed query is repaired, at most
                               MAX_REPAIRS times, with reasoning
    tools  -> write            code decides that querying is done, without an LLM call: every
                               query of the last batch succeeded (an empty result is a result too),
                               none has a note for the agent, and there is a result for every
                               planned lookup
    agent  -> finished         the agent stopped by itself: did a query succeed? If not, back to
                               the agent once
    write  -> check            the answer is written in a fresh context: the question and the
                               latest result of each query, nothing else. Code checks its numbers;
                               a problem goes back to the writer once
    ... -> finalize            builds the answer; without an executed query there is none. If the
                               time or the LLM calls ran out before an answer, the user gets the
                               results so far and what is missing

The queries of an earlier question that asked the same (run_ready) go straight to the writer.

It always ends: LLM calls, steps, queries, tokens, repairs, nudges and time are all limited.
"""

import asyncio
import re
import time
from datetime import datetime, time as dt_time
from decimal import Decimal
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TypedDict

import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import ValidationError

from prompt_tracking.prompt import Prompt

from . import prompts, settings
from .grounding import ungrounded_numbers, without_ungrounded
from .hooks import AgentHook, emit
from .llm import GatewayChat, call_llm
from .prompts import RETRY_TEXTS, WRITE_RETRY
from .schemas import LLMCallMetrics, Node, Stage, Status, Step, Verdict
from .tables import CUSTOMER_ROLE
from .tools import AGENT_TOOLS, ERROR, NO_QUERIES_LEFT, NOTE, Workspace, render

MIN_OUTPUT_TOKENS = 400  # less room than this is not worth a call
RECURSION_LIMIT = 80  # backstop; the budgets end the run long before

REFUSALS = {
    "write_request": "I can only read data, so I can't change, cancel, create or delete anything.",
    "other_customer_data": "I can only show you information about your own account and orders.",
    "not_in_database": "The order database doesn't hold the information needed to answer this.",
}
WRITTEN_REFUSAL = re.compile(r"cannot_answer\W+(?:with\W+)?(?:reason\W+)?(\w+)")
FAILED = "I couldn't find a reliable answer to this question in the order database."
STOPPED = "I ran out of time before I could finish the answer. Here is what the database returned:"
NOT_FOUND_IN_TIME = "Not looked up in time:"
NOT_FOUND_COUNT = "{left} of the {all} parts of the question."


@dataclass
class RunContext:
    """What the nodes share. Not part of the model-visible state. If a similar question's queries
    didn't help, the second try has the same calls and steps lists, so one budget holds for both."""

    run_id: str
    question: str
    today: str
    llm: GatewayChat
    http: httpx.AsyncClient  # for the decision model
    work: Workspace
    tools: dict[str, BaseTool]
    hooks: list[AgentHook]
    deadline: float
    on_stage: Callable[[Stage], None]
    max_calls: int = settings.SIMPLE_MAX_LLM_CALLS  # all LLM calls of the question
    started: float = 0.0  # time.monotonic() when the question came in
    calls: list[LLMCallMetrics] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)

    def pick(self, names: tuple[str, ...]) -> list[BaseTool]:
        return [self.tools[n] for n in names]

    @property
    def given(self) -> str:
        """What the model was told: its numbers and dates are not invented."""
        return f"{self.question}\n{self.today}"

    @property
    def time_left(self) -> float:
        return self.deadline - time.monotonic()

    @property
    def used_up(self) -> bool:
        """No time or no LLM calls left for this question."""
        return self.time_left <= 1 or len(self.calls) >= self.max_calls


class State(TypedDict, total=False):
    messages: list[BaseMessage]  # the agent's conversation, only ever appended to
    writing: list[BaseMessage]  # the writer's conversation: the question and the results
    write_now: bool  # the results are there: go to the writer
    reply: str  # the agent's last text reply ("done", or a refusal written as text)
    steps_left: int
    tokens_used: int  # agent input + output, all calls
    context: int  # estimated size of the agent's next prompt
    repairs: int  # agent calls that repaired a failed query
    draft: str  # the writer's answer
    refusal: str  # cannot_answer reason
    explanation: str
    problem: str  # why the agent had to stop
    nudged: list[str]
    told_no_queries: bool
    verdict: Verdict  # approved: the draft passed the code checks
    done: bool
    status: Status
    answer: str


Run = Runtime[RunContext]


def stage_of(work: Workspace) -> Stage:
    """What the next LLM call is most likely about, judged by what was tried so far."""
    if work.successes:
        return "write_answer"
    if work.attempts:
        return "fix_query"
    return "write_query"


def query_failed(messages: list[BaseMessage]) -> bool:
    """Did a query of the last tool calls fail? Then the next call repairs it."""
    for message in reversed(messages):
        if not isinstance(message, ToolMessage):
            return False
        if message.name == "run_query" and message.text.startswith(ERROR):
            return True
    return False


def thinking_for(messages: list[BaseMessage]) -> bool:
    """Reasoning only for the repair of a failed query (unless it is switched on for every call)."""
    return settings.ENABLE_THINKING or (settings.REPAIR_THINKING and query_failed(messages))


def output_tokens(base: int, thinking: bool) -> int:
    return base + settings.REASONING_TOKENS if thinking else base


def estimate_tokens(text: str) -> int:
    return len(text) // 3 + 8  # on the safe side for table-like text


async def invoke(
    run: RunContext, node: Node, prompt: Prompt, messages: list[BaseMessage], tools: list[BaseTool],
    max_tokens: int, config: RunnableConfig, step: str = "", **options: bool,
) -> AIMessage | None:
    """One LLM call with metrics. None means the question's time or its LLM calls are used up."""
    if run.used_up:
        return None
    try:
        async with asyncio.timeout(run.time_left):
            message, metrics = await call_llm(
                run.llm, messages, tools, node=node, prompt=prompt,
                max_tokens=max_tokens, config=config, **options)
    except TimeoutError:
        return None
    metrics.step = step
    run.calls.append(metrics)
    emit(run.hooks, "on_llm_call", run.run_id, metrics)
    return message


async def run_tools(
    run: RunContext, node: Node, message: AIMessage, names: tuple[str, ...],
) -> list[ToolMessage]:
    """Run the requested tools one after the other. Bad calls become feedback, not failures."""
    results = []
    for call in message.tool_calls:
        if call["name"] not in names:
            output = f"{ERROR}: no such tool. Tools: {', '.join(names)}."
        elif call["name"] == "submit_answer" and not run.work.successes:
            output = f"{ERROR}: no query has succeeded, so there is nothing to base an answer on."
        else:
            if call["name"] == "run_query":
                run.on_stage("run_query")
            try:
                output = str(await run.tools[call["name"]].ainvoke(call["args"]))
            except ValidationError as e:
                fields = ", ".join(str(x["loc"][0]) for x in e.errors() if x["loc"])
                output = f"{ERROR}: wrong or missing arguments: {fields}."
        step = Step(node=node, tool=call["name"], args=call["args"], ok=not output.startswith(ERROR),
                    output=output[:1500])
        run.steps.append(step)
        emit(run.hooks, "on_tool_call", run.run_id, step)
        results.append(ToolMessage(output, tool_call_id=call["id"], name=call["name"]))
    for bad in message.invalid_tool_calls:
        results.append(ToolMessage(f"{ERROR}: the arguments were not valid JSON.",
                                   tool_call_id=bad["id"] or "invalid", name=bad["name"] or "unknown"))
    return results


# --- agent loop ---------------------------------------------------------------------------------


async def first_messages(run: RunContext) -> list[BaseMessage]:
    return [
        SystemMessage(prompts.system_prompt(prompts.AGENT, run.work, run.today)),
        HumanMessage(prompts.task(run.question, run.work)),
    ]


async def run_ready(run: RunContext) -> State | None:
    """Run the queries of an earlier question that asked the same, so that the model only writes the
    answer. None if one of them failed or found nothing."""
    call = AIMessage("", tool_calls=[
        {"name": "run_query", "args": {"purpose": q.purpose, "sql": q.sql}, "id": f"ready_{i}"}
        for i, q in enumerate(run.work.ready)])
    messages = await first_messages(run)
    results = await run_tools(run, "agent", call, ("run_query",))
    if not run.work.ready_worked:
        return None
    messages += [call, *results]
    return {"messages": messages, "context": sum(estimate_tokens(m.text) for m in messages), "write_now": True}


def max_output_tokens(work: Workspace) -> int:
    return settings.SEVERAL_OUTPUT_TOKENS if work.several > 1 else settings.MAX_OUTPUT_TOKENS


async def agent(state: State, runtime: Run, config: RunnableConfig) -> State:
    run = runtime.context
    messages = state.get("messages") or await first_messages(run)
    used = state.get("tokens_used", 0)
    room = settings.CONTEXT_TOKENS - state.get("context", settings.CONTEXT_TOKENS // 4)
    steps_left = state.get("steps_left", settings.MAX_STEPS)
    if steps_left <= 0:
        return {"messages": messages, "problem": "no steps left"}
    if room < MIN_OUTPUT_TOKENS or used >= settings.MAX_TOTAL_TOKENS:
        return {"messages": messages, "problem": "no tokens left"}

    repairs = state.get("repairs", 0) + query_failed(messages)
    if repairs > settings.MAX_REPAIRS:
        return {"messages": messages, "problem": "a query failed after every repair"}
    run.on_stage(stage_of(run.work))
    thinking = thinking_for(messages)
    message = await invoke(run, "agent", prompts.AGENT, messages, run.pick(AGENT_TOOLS),
                           min(output_tokens(max_output_tokens(run.work), thinking), room), config,
                           step=agent_step(messages, run.work), thinking=thinking)
    if message is None:
        return {"messages": messages, "problem": "no time or LLM calls left"}
    call = run.calls[-1]
    update: State = {
        "messages": [*messages, message],
        "steps_left": steps_left - 1,
        "repairs": repairs,
        "tokens_used": used + call.input_tokens + call.output_tokens,
        "context": call.input_tokens + call.output_tokens,
        "reply": "",
        "problem": "",
    }
    if not message.tool_calls and not message.invalid_tool_calls:
        update["reply"] = message.text.strip()  # "done", or anything else: the writer takes over
    return update


def agent_step(messages: list[BaseMessage], work: Workspace) -> str:
    """The metrics name of an agent call."""
    if query_failed(messages):
        return "repair"
    return "check_results" if work.successes else "write_query"


async def tools(state: State, runtime: Run) -> State:
    run = runtime.context
    message = state["messages"][-1]
    results = await run_tools(run, "agent", message, AGENT_TOOLS)
    update: State = {
        "messages": [*state["messages"], *results],
        "context": state["context"] + sum(estimate_tokens(r.text) for r in results),
    }
    refusal = _accepted_call(message, results, "cannot_answer")
    if refusal:
        update |= {"refusal": refusal["reason"], "explanation": refusal["explanation"]}
    elif any(r.text.startswith(NO_QUERIES_LEFT) for r in results):
        if state.get("told_no_queries"):
            update["problem"] = "no queries left"  # it was told, and still asks for more
        update["told_no_queries"] = True
    elif queries_done(results, run.work):
        update["write_now"] = True
    return update


def queries_done(results: list[ToolMessage], work: Workspace) -> bool:
    """Querying is done when the last batch was only queries, all of them ran (an empty result is a
    result too, unless the tool asks to consider cannot_answer), none has a note for the agent (such
    as "join the name"), and every planned lookup has a result."""
    return (bool(results) and all(r.name == "run_query" for r in results)
            and not any(r.text.startswith(ERROR) or "cannot_answer" in r.text or NOTE in r.text
                        for r in results)
            and len(latest_results(work)) >= max(len(work.lookups), 1))


def finished(state: State, runtime: Run) -> State:
    """The agent stopped querying. Without a successful query it is sent back once."""
    run = runtime.context
    written = _written_refusal(state.get("reply", ""))
    if written:
        return {"refusal": written, "problem": ""}
    if run.work.successes:
        return {"problem": ""}
    nudged = state.get("nudged", [])
    if "no_query" not in nudged:
        text = RETRY_TEXTS["retry_no_query"]
        return {"nudged": [*nudged, "no_query"], "problem": "nudge",
                "messages": [*state["messages"], HumanMessage(text)],
                "context": state["context"] + estimate_tokens(text)}
    return {"problem": "it gave no answer based on a query"}


def latest_results(work: Workspace) -> list:
    """The last result of every purpose (a query run again counts once), in order."""
    latest = {a.purpose.strip().lower() or a.sql: a for a in work.successes}
    return list(latest.values())


async def write(state: State, runtime: Run, config: RunnableConfig) -> State:
    """The answer, from the question and the results only."""
    run = runtime.context
    writing = state.get("writing") or [
        SystemMessage(prompts.write_system(run.work, run.today)),
        HumanMessage(prompts.write_task(run.question, [(a.purpose, render(a.result, count=False))
                                                       for a in latest_results(run.work)])),
    ]
    room = settings.CONTEXT_TOKENS - sum(estimate_tokens(m.text) for m in writing)
    if room < MIN_OUTPUT_TOKENS:
        return {"writing": writing, "draft": "", "problem": "no tokens left"}
    run.on_stage("write_answer")
    message = await invoke(run, "agent", prompts.WRITE, writing, [],
                           min(max_output_tokens(run.work), room), config, step="write_answer")
    if message is None:
        return {"writing": writing, "draft": "", "problem": "no time or LLM calls left"}
    if run.calls[-1].finish_reason == "length":
        return {"writing": writing, "draft": "", "problem": "its output was cut off"}
    draft = message.text.strip()
    lists = result_lists(run.work)
    if draft and lists:
        draft = f"{draft}\n\n{lists}"
    return {"writing": [*writing, message], "draft": draft, "problem": ""}


def result_lists(work: Workspace) -> str:
    """Every result of several rows as a "- " list of the rows the writer saw. Code writes it, so no row
    is left out; the writer only writes the sentences."""
    blocks = []
    for a in latest_results(work):
        rows = a.result.rows
        if len(rows) < 2:
            continue
        shown = rows if len(rows) <= settings.MAX_LLM_ROWS else rows[:settings.LONG_RESULT_ROWS]
        total = a.result.total or len(rows)
        title = a.purpose.strip() or "Rows"
        title += f" (the first {len(shown)} of {total})" if len(shown) < total else f" ({total})"
        lines = [f"{title}:"] + ["- " + ", ".join(f"{c.replace('_', ' ')}: {_plain(v)}" for c, v in zip(a.result.columns, row))
                                 for row in shown]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _plain(value: object) -> str:
    """A value as the user reads it: money to 2 decimals, a date without a midnight time."""
    if isinstance(value, bool) or value is None:
        return "none" if value is None else str(value)
    if isinstance(value, float | Decimal):
        return f"{float(value):.2f}".removesuffix(".00")
    if isinstance(value, datetime):
        return value.date().isoformat() if value.time() == dt_time() else value.isoformat(sep=" ", timespec="seconds")
    return " ".join(str(value).split())


def check(state: State, runtime: Run) -> State:
    """Deterministic checks of the written answer. Each kind of problem goes back to the writer once."""
    run = runtime.context
    nudged = state.get("nudged", [])
    missing = ungrounded_numbers(state["draft"], run.work.successes, run.given)
    if not state["draft"]:
        kind, text = "empty", WRITE_RETRY["write_empty"]
    elif missing:
        kind, text = "numbers", WRITE_RETRY["write_numbers"].format(numbers=", ".join(missing[:8]))
    else:
        return {"problem": "", "verdict": "approved", "done": True}
    if kind not in nudged:
        return {"nudged": [*nudged, kind], "problem": "nudge", "writing": [*state["writing"], HumanMessage(text)]}
    # Numbers: finalize leaves out what isn't confirmed. Empty: the results so far are shown.
    return {"problem": "", "done": True} if kind == "numbers" else {"problem": "it wrote no answer"}


# --- result -------------------------------------------------------------------------------------


def finalize(state: State, runtime: Run) -> State:
    work, given = runtime.context.work, runtime.context.given
    refusal = state.get("refusal") or _written_refusal(state.get("draft", ""))
    if refusal == "other_customer_data" and work.identity.role != CUSTOMER_ROLE:
        refusal = "not_in_database"  # staff may see every customer, so this reason can't be right
    if refusal:
        answer = REFUSALS[refusal]
        explanation = state.get("explanation", "").strip()
        if refusal == "not_in_database" and explanation and not ungrounded_numbers(explanation, [], given):
            answer = explanation
        return {"status": "unanswerable" if refusal == "not_in_database" else "refused", "answer": answer}

    draft = state.get("draft", "")
    if work.nothing_holds and (not draft or not work.successes):
        # It asked for a table, none holds it, and it stopped or wrote text without a query. What it
        # ran after that (sample rows, say) is no answer to the question.
        return {"status": "unanswerable", "answer": REFUSALS["not_in_database"]}
    if not draft and work.successes:
        # Stopped before an answer was written: what was found, and what is missing.
        return {"status": "answered", "answer": found_so_far(work)}
    if not draft or not work.successes:
        return {"status": "failed", "answer": FAILED}
    if ungrounded_numbers(draft, work.successes, given):
        # Never pass on a number no query returned: leave out what has one, or show the results.
        kept = without_ungrounded(draft, work.successes, given)
        if kept:
            return {"status": "answered", "answer": kept.replace("**", "")}
        wanted = work.successes[-work.several:]
        draft = "Here is what the database returned:\n" + "\n\n".join(
            f"{a.purpose}\n{render(a.result)}" if len(wanted) > 1 else render(a.result) for a in wanted)
    return {"status": "answered", "answer": draft.replace("**", "")}  # the page shows plain text


def found_so_far(work: Workspace) -> str:
    wanted = latest_results(work)[-work.several:]
    parts = [f"{a.purpose}\n{render(a.result)}" if len(wanted) > 1 else render(a.result) for a in wanted]
    text = STOPPED + "\n" + "\n\n".join(parts)
    left = len(work.lookups) - len(wanted)
    if left > 0:
        # By name if the purposes of the queries tell which ones; otherwise only how many.
        done = {a.purpose.strip().lower() for a in work.successes}
        missing = [x for x in work.lookups if x.strip().lower() not in done]
        text += f"\n\n{NOT_FOUND_IN_TIME}\n" + ("\n".join(f"- {x}" for x in missing) if len(missing) == left
                                                else NOT_FOUND_COUNT.format(left=left, all=len(work.lookups)))
    return text


def _written_refusal(draft: str) -> str | None:
    """The reason, if the model wrote "cannot_answer with ..." as text instead of calling it."""
    if "cannot_answer" not in draft:
        return None
    match = WRITTEN_REFUSAL.search(draft)
    return match[1] if match and match[1] in REFUSALS else "not_in_database"


def _accepted_call(message: AIMessage, results: list[ToolMessage], name: str) -> dict | None:
    """Arguments of a call to this tool, if the tool accepted them."""
    ok = {r.tool_call_id for r in results if not r.text.startswith(ERROR)}
    return next((c["args"] for c in message.tool_calls if c["name"] == name and c["id"] in ok), None)


# --- routing ------------------------------------------------------------------------------------


def start(state: State) -> str:
    return "write" if state.get("write_now") else "agent"


def after_agent(state: State) -> str:
    if state.get("problem"):
        return "finalize"
    last = state["messages"][-1]
    return "tools" if last.tool_calls or last.invalid_tool_calls else "finished"


def after_tools(state: State) -> str:
    if state.get("refusal") or state.get("problem"):
        return "finalize"
    return "write" if state.get("write_now") else "agent"


def after_finished(state: State) -> str:
    if state.get("problem") == "nudge":
        return "agent"
    return "finalize" if state.get("refusal") or state.get("problem") else "write"


def after_write(state: State) -> str:
    return "finalize" if state.get("problem") else "check"


def after_check(state: State) -> str:
    return "write" if state.get("problem") == "nudge" else "finalize"


def build_graph():
    graph = StateGraph(State, context_schema=RunContext)
    for node in (agent, tools, finished, write, check, finalize):
        graph.add_node(node.__name__, node)
    graph.add_conditional_edges(START, start, ["agent", "write"])
    graph.add_conditional_edges("agent", after_agent, ["tools", "finished", "finalize"])
    graph.add_conditional_edges("tools", after_tools, ["agent", "write", "finalize"])
    graph.add_conditional_edges("finished", after_finished, ["agent", "write", "finalize"])
    graph.add_conditional_edges("write", after_write, ["check", "finalize"])
    graph.add_conditional_edges("check", after_check, ["write", "finalize"])
    graph.add_edge("finalize", END)
    return graph.compile()
