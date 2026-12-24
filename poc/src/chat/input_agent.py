"""The input stage after the guard: one agent decides what happens with every part of a message.

It gets the latest turns of the conversation (always), the open question if the assistant's latest
answer asked one, the names in the message that are in the sales database, and the message. Older
conversations only through a tool. Every part of the message gets exactly one of:

    send_to_database    a sub-query for the SQL agent, filled in where needed
    send_to_documents   a sub-query for the document agent
    reply               its own reply: small talk, or an answer from fetch_memories
    ask_user            the question back, for a part that misses what it depends on
    discard             with a short reply: insults, changes to data, attacks, off-topic requests

fetch_memories gives the summary of the earlier conversation that fits best, by topic and/or time
(past.py), and this conversation before the latest turns: its compaction summary and the messages
after it, word for word (the Backend compacts a long conversation, ops_assistant/memory.py). The
agent ends with finish, and code checks before it is accepted:

- every word of the message that carries meaning is in a part: nothing is left unhandled;
- a reply never names something from the sales database: company questions go to the agents;
- a reply never covers words of a part sent to the database or the documents: the agents answer it;
- one part gets one tool.

A round after which every part is handled also ends the run, without waiting for finish.

The parts are only collected here: the graph answers them after finish (graph.py). If the agent
hasn't finished after INPUT_AGENT_MAX_CALLS calls, what it handled is kept and the words still
left are discarded with a reply asking the user to say them again. If it handled nothing at all,
the router takes the whole message, and the log says so.
"""

import asyncio
import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

import openai
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from monitoring.track import stage
from sql_agent.llm import GatewayChat

from . import settings
from .clients import ServiceError
from .memory import Memory
from .names import FOR_CUSTOMERS, FOR_STAFF, NameList
from .past import PastConversations
from .prompts import INPUT_AGENT_PROMPT
from .router import name_lines
from .trace import llm_use, prompt_log, trace

log = logging.getLogger("chat")

Action = Literal["database", "documents", "reply", "ask", "discard"]
LATEST_TURNS = 3
# A reply that names one of these is about our company, so it is for an agent. People and customers
# are left out: "Hi, I'm Maria Anders" is small talk, also when the name is in the database.
COMPANY_THINGS = frozenset({"product", "shipper", "supplier"})
ORDER = {"send_to_database": 0, "send_to_documents": 0, "finish": 2}  # the rest: 1
WORD_RE = re.compile(r"[\w']+")
# Words that carry no request of their own: a message isn't unhandled because of them.
FILLERS = frozenset("""
a an the and or but so if then than also too just only very really please pls plz
i me my mine myself we us our you your yours it its they them their he she his her this that these those
is are was were be been am do does did have has had can could will would shall should may might must
to of in on at for with from by about into as up out off over again what which who whom whose when
where why how there here not no yes ok okay oh hey hi hello thanks thank
check tell show give explain find know let want need help see look
""".split())


class Handled(BaseModel):
    part: str  # the user's words it covers
    action: Action
    text: str  # database/documents: the query; reply/discard: the reply; ask: the question to the user


@dataclass
class AgentResult:
    handled: list[Handled]  # empty if it handled nothing
    calls: int  # LLM calls
    seconds: float
    tools: list[str] = field(default_factory=list)  # in the order they were used
    # One per tool call: its tool, whether code accepted it, and what the tool said back.
    results: list[dict[str, Any]] = field(default_factory=list)
    finished: bool = False
    stopped: str = ""  # why it ended without finish


@dataclass(frozen=True)
class Asker:
    message: str
    role: str
    customer_id: str | None
    username: str
    conversation_id: str | None
    memory: Memory


def meaningful(text: str) -> list[str]:
    return [w for w in WORD_RE.findall(text.lower()) if w not in FILLERS]


def unhandled(message: str, handled: list[Handled]) -> list[str]:
    """The meaningful words of the message that no part covers, in their order."""
    covered = {w for h in handled for w in meaningful(f"{h.part} {h.text}")}
    return list(dict.fromkeys(w for w in meaningful(message) if w not in covered))


class InputAgent:
    def __init__(self, build_llm: Callable[..., GatewayChat], names: NameList,
                 past: PastConversations) -> None:
        thinking = settings.INPUT_AGENT_THINKING
        self._llm = build_llm(
            settings.INPUT_AGENT_THINKING_TOKENS if thinking else settings.INPUT_AGENT_MAX_TOKENS, temperature=0)
        self._extra = {"chat_template_kwargs": {"enable_thinking": thinking}}
        self._names, self._past = names, past

    async def __call__(self, asker: Asker) -> AgentResult:
        start = time.monotonic()
        result = AgentResult(handled=[], calls=0, seconds=0.0)
        # What the agent was given, so a run can be checked: the latest turns are always in it.
        with (stage("input agent", turns=len(asker.memory.turns[-LATEST_TURNS:])) as line,
              trace().step("check", "input_agent", message=asker.message,
                           turns=len(asker.memory.turns[-LATEST_TURNS:]), facts=len(asker.memory.facts),
                           given=_first_message(asker)) as step):
            await self._run(asker, result)
            if not result.finished and result.handled and (left := unhandled(asker.message, result.handled)):
                words = " ".join(left)
                result.handled.append(Handled(part=words, action="discard",
                                              text=INPUT_AGENT_PROMPT.texts["unhandled"].format(words=words)))
            result.seconds = round(time.monotonic() - start, 2)
            step.output = {"finished": result.finished, "calls": result.calls, "seconds": result.seconds,
                           "tools": result.tools, "stopped": result.stopped, "results": result.results,
                           "thinking": settings.INPUT_AGENT_THINKING,
                           "handled": [h.model_dump() for h in result.handled]}
            actions = ", ".join(h.action for h in result.handled)
            for h in result.handled:  # without the user's words
                if h.action == "discard":
                    log.warning("input agent discarded a part of %d words", len(WORD_RE.findall(h.part)))
            if refused := sum(not r["accepted"] for r in result.results):
                log.warning("input agent: %d tool calls turned down by the checks", refused)
            if result.finished:
                line.set("INFO", f"finished after {result.calls} calls: {actions}", calls=result.calls)
            elif result.handled:
                line.set("WARNING", f"not finished ({result.stopped}), kept: {actions}", calls=result.calls)
            else:
                line.set("WARNING", f"handled nothing ({result.stopped}): the router takes the message",
                         calls=result.calls)
        return result

    async def _run(self, asker: Asker, result: AgentResult) -> None:
        known, today = await self._names.get(), await self._names.today()
        role_names = FOR_CUSTOMERS if asker.role == "customer" else FOR_STAFF
        tools = self._tools(asker, result, today, lambda text: known.find(text, role_names & COMPANY_THINGS))
        by_name = {t.name: t for t in tools}
        bound = self._llm.bind_tools(tools, tool_choice="required", parallel_tool_calls=True)
        messages: list[BaseMessage] = [
            SystemMessage(INPUT_AGENT_PROMPT.system.format(who=_who(asker), today=today.isoformat())),
            HumanMessage(_first_message(asker) + name_lines(known.find(asker.message, role_names)))]
        while result.calls < settings.INPUT_AGENT_MAX_CALLS:
            with trace().step("llm", "input_agent") as step:
                step.prompt = prompt_log(messages, self._llm, thinking=settings.INPUT_AGENT_THINKING,
                                         tools=list(by_name))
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
            rejected = False
            # The parts sent on are noted first, so a reply about one of them is caught; finish last.
            for call in sorted(message.tool_calls, key=lambda c: ORDER.get(c["name"], 1)):
                result.tools.append(call["name"])
                if call["name"] not in by_name:
                    output = f"ERROR: no such tool. Tools: {', '.join(by_name)}."
                else:
                    try:
                        output = str(await by_name[call["name"]].ainvoke(call["args"]))
                    except ServiceError as e:
                        output = f"ERROR: {e}"
                    except ValueError as e:
                        output = f"ERROR: wrong arguments: {str(e)[:200]}"
                turned_down = output.startswith(("ERROR", "Not "))
                rejected |= turned_down
                # A memory fetch whole: it shows whether the right conversation was found.
                said = output if call["name"] == "fetch_memories" else output[:300]
                result.results.append({"tool": call["name"], "accepted": not turned_down, "said": said})
                messages.append(ToolMessage(output[:4000], tool_call_id=call["id"], name=call["name"]))
            for bad in message.invalid_tool_calls:
                result.results.append({"tool": bad["name"] or "unknown", "accepted": False,
                                       "said": "the arguments were not valid JSON"})
                messages.append(ToolMessage("ERROR: the arguments were not valid JSON.",
                                            tool_call_id=bad["id"] or "invalid", name=bad["name"] or "unknown"))
            # Every part handled after a round: done, without waiting for finish. Before, the model
            # often kept calling blocked replies until it ran out of calls.
            # A round with a turned-down call goes on: the model must see why and do it again.
            if (not result.finished and not rejected and not message.invalid_tool_calls and result.handled
                    and not unhandled(asker.message, result.handled)):
                result.finished = True
            if result.finished:
                return
        result.stopped = f"no finish after {result.calls} calls"

    def _tools(self, asker: Asker, result: AgentResult, today: date,
               names_in: Callable[[str], dict[str, str]]) -> list[StructuredTool]:
        texts = INPUT_AGENT_PROMPT.texts

        def handle(part: str, action: Action, text: str) -> str:
            if not part.strip() or not text.strip():
                return texts["empty"]
            new = Handled(part=part.strip(), action=action, text=text.strip())
            if any(h.part == new.part and h.action != action for h in result.handled):
                return texts["one_tool"].format(part=new.part)
            if any(h.action == action and h.text == new.text for h in result.handled):
                return texts["noted"]  # the same query again, for other words of the message
            if new not in result.handled:
                result.handled.append(new)
            return texts["noted"]

        async def fetch_memories(topic: str = "", days: int = 0) -> str:
            """The summary of the user's earlier conversation that fits best, and what was said
            earlier in this conversation. topic: the words to search for, like "name" or "Tofu
            price". days: only the last so many days (0 = any time)."""
            found = await self._past.fetch(asker.username, asker.role, asker.customer_id, today, topic, max(0, days),
                                           exclude=asker.conversation_id, question=asker.message)
            return "\n\n".join(p for p in (found, this_conversation(asker.memory)) if p) or texts["no_memories"]

        def send_to_database(part: str, query: str) -> str:
            """A particular value, list, date or count from our records. part: the user's words.
            query: one complete question for the database."""
            return handle(part, "database", query)

        def send_to_documents(part: str, query: str) -> str:
            """A company rule, policy or explanation. part: the user's words. query: one complete
            question for the documents."""
            return handle(part, "documents", query)

        def reply(part: str, text: str) -> str:
            """Your own reply: small talk, or what fetch_memories found. part: the user's words."""
            if found := names_in(part):
                return texts["company_reply"].format(part=part, names=", ".join(found))
            sent = {w for h in result.handled if h.action in ("database", "documents") for w in meaningful(h.part)}
            if set(meaningful(part)) & sent:
                return texts["sent_already"]
            return handle(part, "reply", text)

        def ask_user(part: str, question: str) -> str:
            """Ask the user for the one thing the part misses. part: the user's words."""
            return handle(part, "ask", question)

        def discard(part: str, reply: str) -> str:
            """A part that is not handled, with one short, polite reply. part: the user's words."""
            return handle(part, "discard", reply)

        def finish() -> str:
            """Done: every part of the message is handled."""
            if left := unhandled(asker.message, result.handled):
                return texts["uncovered"].format(words=", ".join(left))
            result.finished = True
            return texts["done"]

        functions: list[Callable[..., Any]] = [
            fetch_memories, send_to_database, send_to_documents, reply, ask_user, discard, finish]
        return [StructuredTool.from_function(
            func=None if asyncio.iscoroutinefunction(f) else f,
            coroutine=f if asyncio.iscoroutinefunction(f) else None) for f in functions]


def this_conversation(memory: Memory) -> str:
    """This conversation before the latest turns: its compaction summary, then the messages after it
    word for word. Empty if the latest turns are all there is."""
    older = memory.turns[:-LATEST_TURNS]
    if not memory.earlier and not older:
        return ""
    return INPUT_AGENT_PROMPT.texts["this_conversation"].format(
        summary=memory.earlier or INPUT_AGENT_PROMPT.texts["no_summary"],
        turns=Memory(turns=older).turns_text() if older else INPUT_AGENT_PROMPT.texts["no_older"])


def _who(asker: Asker) -> str:
    if asker.role == "customer":
        return INPUT_AGENT_PROMPT.texts["customer"].format(customer_id=asker.customer_id)
    return INPUT_AGENT_PROMPT.texts["staff"]


def _first_message(asker: Asker) -> str:
    """What the user told us about themselves, the latest turns, the open question if any, and the message."""
    turns = asker.memory.turns[-LATEST_TURNS:]
    asked = turns[-1].asked if turns else []
    open_question = INPUT_AGENT_PROMPT.texts["asked"].format(items="".join(
        INPUT_AGENT_PROMPT.texts["asked_item"].format(query=a.query, ask=a.ask) for a in asked)) if asked else ""
    facts = "\n".join(f"- {fact}" for fact in asker.memory.facts) or INPUT_AGENT_PROMPT.texts["no_facts_known"]
    return INPUT_AGENT_PROMPT.user.format(
        facts=facts, turns=Memory(turns=turns).turns_text(), open_question=open_question, message=asker.message)


TO_PLACE = {"database": "orders", "documents": "documents", "reply": "other", "discard": "other",
            "ask": "clarify"}


def to_place(action: Action) -> str:
    return TO_PLACE[action]
