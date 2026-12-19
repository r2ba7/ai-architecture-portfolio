"""The agent as a LangGraph graph. It answers one part of a question (see planner.py) and starts
with the schema of the candidate tables.

    agent <-> tools            reasoning loop: query, read errors, ask for a table
    agent  -> check            code check of a draft: was a query run, are its numbers real?
    check  -> review           a second LLM call with a fresh context judges the draft
    review -> agent            its feedback starts one more bounded round
    any budget used up -> takeover <-> takeover_tools
                               the validator finishes the task from a compact hand-off;
                               its answer is reviewed as well
    ... -> finalize            builds the answer; without an executed query there is none

It always ends: steps, queries, tokens, revisions, nudges and time are all limited.
"""

import asyncio
import json
import re
import time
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

from . import prompts, settings
from .grounding import ungrounded_numbers
from .hooks import AgentHook, emit
from .llm import GatewayChat, call_llm
from .schemas import LLMCallMetrics, Node, Stage, Status, Step, Verdict
from .tables import CUSTOMER_ROLE
from .tools import AGENT_TOOLS, ERROR, REVIEW_TOOLS, TAKEOVER_TOOLS, Workspace, render

MIN_OUTPUT_TOKENS = 400  # less room than this is not worth a call
RECURSION_LIMIT = 80  # backstop; the budgets end the run long before

REFUSALS = {
    "write_request": "I can only read data, so I can't change, cancel, create or delete anything.",
    "other_customer_data": "I can only show you information about your own account and orders.",
    "not_in_database": "The order database doesn't hold the information needed to answer this.",
}
WRITTEN_REFUSAL = re.compile(r"cannot_answer\W+(?:with\W+)?(?:reason\W+)?(\w+)")
FAILED = "I couldn't find a reliable answer to this question in the order database."


@dataclass
class RunContext:
    """What the nodes share for one part. Not part of the model-visible state. calls and steps
    are the same lists for every part of a question."""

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


class State(TypedDict, total=False):
    messages: list[BaseMessage]  # the agent's conversation, only ever appended to
    steps_left: int
    tokens_used: int  # agent input + output, all calls
    context: int  # estimated size of the agent's next prompt
    draft: str
    refusal: str  # cannot_answer reason
    explanation: str
    problem: str  # why the agent had to stop
    nudged: list[str]
    revised: bool
    took_over: bool
    verdict: Verdict
    feedback: str
    takeover_messages: list[BaseMessage]
    takeover_steps_left: int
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


def estimate_tokens(text: str) -> int:
    return len(text) // 3 + 8  # on the safe side for table-like text


async def invoke(
    run: RunContext, node: Node, messages: list[BaseMessage], tools: list[BaseTool],
    max_tokens: int, config: RunnableConfig, **options: bool,
) -> AIMessage | None:
    """One LLM call with metrics. None means the question's time is up."""
    if run.time_left <= 1:
        return None
    try:
        async with asyncio.timeout(run.time_left):
            message, metrics = await call_llm(
                run.llm, messages, tools, node=node,
                max_tokens=max_tokens, config=config, **options)
    except TimeoutError:
        return None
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
    messages: list[BaseMessage] = [
        SystemMessage(prompts.system_prompt(prompts.AGENT, run.work, run.today)),
        HumanMessage(prompts.task(run.question, run.work)),
    ]
    if run.work.example:
        # The call is always needed, so it doesn't cost the model a step of its own.
        call = AIMessage("", tool_calls=[{"name": "similar_query", "args": {}, "id": "similar_query"}])
        messages += [call, *await run_tools(run, "agent", call, ("similar_query",))]
    return messages


def max_output_tokens(work: Workspace) -> int:
    several = work.example and len(work.example.queries) > 1
    return settings.EXAMPLE_OUTPUT_TOKENS if several else settings.MAX_OUTPUT_TOKENS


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

    run.on_stage("fix_answer" if state.get("revised") else stage_of(run.work))
    message = await invoke(run, "agent", messages, run.pick(AGENT_TOOLS),
                           min(max_output_tokens(run.work), room), config)
    if message is None:
        return {"messages": messages, "problem": "no time left"}
    call = run.calls[-1]
    update: State = {
        "messages": [*messages, message],
        "steps_left": steps_left - 1,
        "tokens_used": used + call.input_tokens + call.output_tokens,
        "context": call.input_tokens + call.output_tokens,
        "draft": "",
        "problem": "",
    }
    if not message.tool_calls and not message.invalid_tool_calls:
        if call.finish_reason == "length":
            update["problem"] = "its output was cut off"
        else:
            update["draft"] = message.text.strip()
    return update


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
    return update


def check(state: State, runtime: Run) -> State:
    """Deterministic checks of a draft. Each kind of problem is sent back to the agent once."""
    run = runtime.context
    written = _written_refusal(state["draft"])
    if written:
        return {"refusal": written, "draft": "", "problem": ""}
    nudged = state.get("nudged", [])
    missing = ungrounded_numbers(state["draft"], run.work.successes, run.given)
    if not run.work.successes:
        kind, text = "no_query", (
            "You have not run a successful query, so there is nothing to base an answer on. "
            "Call run_query, or cannot_answer if the question can't be answered.")
    elif not state["draft"]:
        kind, text = "empty", "Your reply was empty. Write the answer for the user."
    elif missing:
        kind, text = "numbers", (
            f"These numbers are not in any query result: {', '.join(missing[:8])}. Copy numbers "
            "exactly from the results, or compute them with run_query. Then write only the answer for "
            "the user, who can't see this check.")
    else:
        return {"problem": ""}
    if kind not in nudged:
        return {"nudged": [*nudged, kind], "problem": "nudge",
                "messages": [*state["messages"], HumanMessage(text)],
                "context": state["context"] + estimate_tokens(text)}
    return {"problem": "" if kind == "numbers" else "it gave no answer based on a query"}


# --- validator ----------------------------------------------------------------------------------


async def review(state: State, runtime: Run, config: RunnableConfig) -> State:
    """A separate LLM call, with a fresh context, approves the draft or asks for a fix."""
    run = runtime.context
    run.on_stage("check_answer")
    if state.get("refusal"):
        prompt = prompts.REVIEW_REFUSAL
        text = prompts.refusal_handoff(
            run.question, run.work, state["refusal"], state.get("explanation", ""))
    else:
        prompt, text = prompts.REVIEW, prompts.handoff(run.question, run.work, state["draft"])
    messages = [SystemMessage(prompts.system_prompt(prompt, run.work, run.today)), HumanMessage(text)]
    # If reasoning uses up the output tokens, ask again for the bare verdict.
    for thinking in (settings.ENABLE_THINKING, False):
        message = await invoke(run, "validator", messages, run.pick(REVIEW_TOOLS),
                               settings.MAX_OUTPUT_TOKENS,
                               config, must_call_tool=True, thinking=thinking)
        if message is None:
            break
        results = await run_tools(run, "validator", message, REVIEW_TOOLS)
        verdict = _accepted_call(message, results, "verdict")
        if verdict and verdict["decision"] == "fix":
            return _rejected(state, run, verdict["feedback"])
        if verdict:
            return {"verdict": "approved", "feedback": "", "done": True}
    return {"verdict": "no_verdict", "done": True}


def _rejected(state: State, run: RunContext, feedback: str) -> State:
    if state.get("revised") or state.get("took_over"):
        return {"verdict": "rejected", "feedback": feedback, "done": True}
    text = (f"A reviewer checked your work and found a problem: {feedback[:500]}\n"
            "Fix it: run a corrected query if needed. Then write only the final answer for the "
            "user, who can't see this check, so don't mention it.")
    run.work.queries_left = settings.REVISION_QUERIES
    return {
        "verdict": "rejected", "feedback": feedback, "revised": True, "done": False,
        "steps_left": settings.REVISION_STEPS, "refusal": "", "explanation": "", "draft": "",
        "messages": [*state["messages"], HumanMessage(text)],
        "context": state["context"] + estimate_tokens(text),
    }


async def takeover(state: State, runtime: Run, config: RunnableConfig) -> State:
    """The validator finishes the task itself, starting from the hand-off."""
    run = runtime.context
    messages = state.get("takeover_messages")
    left = state.get("takeover_steps_left", settings.VALIDATOR_STEPS)
    if not messages:
        run.work.queries_left = settings.VALIDATOR_QUERIES
        problem = state.get("problem", "")
        if state.get("feedback"):
            problem += f". A reviewer had said: {state['feedback'][:300]}"
        messages = [
            SystemMessage(prompts.system_prompt(prompts.TAKEOVER, run.work, run.today)),
            HumanMessage(prompts.handoff(run.question, run.work, state.get("draft", ""), problem)),
        ]
    run.on_stage(stage_of(run.work))
    # The last step must produce the answer, without spending tokens on reasoning.
    last = left <= 1
    names = ("submit_answer", "cannot_answer") if last else TAKEOVER_TOOLS
    message = await invoke(run, "validator", messages, run.pick(names), settings.MAX_OUTPUT_TOKENS, config,
                           must_call_tool=True, thinking=settings.ENABLE_THINKING and not last)
    update: State = {"took_over": True, "draft": "", "refusal": "", "takeover_messages": messages}
    if message is None:
        return update | {"done": True}
    if not message.tool_calls and not message.invalid_tool_calls:
        if message.text.strip() and run.work.successes and run.calls[-1].finish_reason == "stop":
            return update | {"draft": message.text.strip(), "done": True}
        # Nothing usable (e.g. cut off while reasoning): spend the last step on the bare answer.
        return update | {"takeover_steps_left": 1, "done": last}
    return update | {"takeover_messages": [*messages, message], "takeover_steps_left": left - 1,
                     "done": False}


async def takeover_tools(state: State, runtime: Run) -> State:
    run = runtime.context
    messages = state["takeover_messages"]
    message = messages[-1]
    results = await run_tools(run, "validator", message, TAKEOVER_TOOLS)
    update: State = {"takeover_messages": [*messages, *results]}
    answer = _accepted_call(message, results, "submit_answer")
    refusal = _accepted_call(message, results, "cannot_answer")
    if answer:
        return update | {"draft": answer["answer"].strip(), "done": True}
    if refusal:
        return update | {"refusal": refusal["reason"], "explanation": refusal["explanation"], "done": True}
    size = sum(estimate_tokens(m.text + json.dumps(m.additional_kwargs)) for m in messages + results)
    if state["takeover_steps_left"] <= 0:
        update["done"] = True
    elif size > settings.CONTEXT_TOKENS - settings.MAX_OUTPUT_TOKENS:
        update["takeover_steps_left"] = 1  # only room for the answer
    return update


# --- result -------------------------------------------------------------------------------------


def finalize(state: State, runtime: Run) -> State:
    work, given = runtime.context.work, runtime.context.given
    if state.get("verdict") == "rejected":  # twice, or the validator's own answer
        return {"status": "failed", "answer": FAILED}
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
    if not draft or not work.successes:
        return {"status": "failed", "answer": FAILED}
    if ungrounded_numbers(draft, work.successes, given):
        # Never pass on a number no query returned: show the result itself instead.
        draft = "Here is what the database returned:\n" + render(work.successes[-1].result)
    return {"status": "answered", "answer": draft.replace("**", "")}  # the page shows plain text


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


def after_agent(state: State, runtime: Run) -> str:
    if state.get("problem"):
        return "finalize" if runtime.context.time_left <= 1 else "takeover"
    last = state["messages"][-1]
    return "tools" if last.tool_calls or last.invalid_tool_calls else "check"


def after_tools(state: State) -> str:
    return "review" if state.get("refusal") else "agent"


def after_check(state: State) -> str:
    problem = state.get("problem")
    if problem == "nudge":
        return "agent"
    return "takeover" if problem else "review"


def after_review(state: State) -> str:
    return "finalize" if state.get("done") else "agent"


def after_takeover(state: State) -> str:
    if state.get("done"):
        return after_takeover_tools(state)
    last = state["takeover_messages"][-1]
    return "takeover_tools" if isinstance(last, AIMessage) else "takeover"


def after_takeover_tools(state: State) -> str:
    if not state.get("done"):
        return "takeover"
    return "review" if state.get("draft") or state.get("refusal") else "finalize"


def build_graph():
    graph = StateGraph(State, context_schema=RunContext)
    for node in (agent, tools, check, review, takeover, takeover_tools, finalize):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", after_agent, ["tools", "check", "takeover", "finalize"])
    graph.add_conditional_edges("tools", after_tools, ["agent", "review"])
    graph.add_conditional_edges("check", after_check, ["agent", "review", "takeover"])
    graph.add_conditional_edges("review", after_review, ["agent", "finalize"])
    graph.add_conditional_edges("takeover", after_takeover, ["takeover", "takeover_tools", "review", "finalize"])
    graph.add_conditional_edges("takeover_tools", after_takeover_tools, ["takeover", "review", "finalize"])
    graph.add_edge("finalize", END)
    return graph.compile()
