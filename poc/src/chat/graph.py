"""The chat flow as LangGraph graphs.

    guard --(injection)--> END         fixed reply
      |
    understand                         the input agent (input_agent.py) decides every part of the
                                       message: a sub-query for the database or the documents, its
                                       own reply (small talk, memory), a question back, or discarded
                                       with a reply. It fetches memories itself when needed
      |
    choose_places                      the agent's places stay. A similar earlier question
                                       (similar.py) is only used inside the place. Only if the agent
                                       handled nothing, the router (router.py) places the message
      |
    answer_parts                       one after the other: they share one GPU
      |
      |--(one part)--> END
    combine --> END                    Qwen writes the answers as one reply (combine.py); if code
                                       finds a number or source lost or added, each answer under its heading

Each part runs in a graph of its own:

    orders     the SQL agent. All database topics are one part: it plans its own queries. A topic
               like an earlier question is a part of its own and starts from those queries.
    documents  the document agent, see document_agent.py
    memory     the conversation step: answers only from the user's latest messages, which it gets
               from the Backend. Never sent on anywhere else.
    clarify    the question back to the user that the rewrite wrote. The next message is joined
               with it by the rewrite, through the memory.
    other      the input agent's reply (small talk, an answer from memory, or why a part is
               discarded), else a fixed reply. Rights come only from the login token.
"""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from models.settings import GUARD_THRESHOLD
from monitoring.track import stage, track
from sql_agent import settings as sql_agent_settings
from sql_agent.llm import GatewayChat

from . import settings
from .clients import ServiceError, Services
from .combine import Combiner, put_together
from .document_agent import DocumentAgent
from .input_agent import Asker, InputAgent, meaningful, to_place
from .handshake import fill_reply
from .names import FOR_CUSTOMERS, FOR_STAFF
from .one_step import OneStep, ask_back_goals
from .past import PastConversations
from .memory import Question, Remembering, Said
from .names import NameList
from .overview import Overview
from .prompts import BLOCKED_REPLY, ONE_STEP_PROMPT, SMALL_TALK_REPLY
from .retrieval import Retriever
from .router import Router, name_lines
from .similar import SimilarQuestions
from .stages import NAMES, describe, show_path
from .state import ChatState, Outcome, Part, PartState, position, show, working_on
from .trace import trace

log = logging.getLogger("chat")

SQL_OUTCOMES: dict[str, Outcome] = {
    "answered": "answered", "refused": "refused", "unanswerable": "not_found", "failed": "failed",
}
# The outcome of several parts is the first of these that one of them has.
OUTCOME_ORDER: list[Outcome] = ["answered", "clarify", "refused", "not_found", "failed", "small_talk"]
BuildLLM = Callable[..., GatewayChat]
Step = Callable[[Any], Awaitable[dict[str, Any]]]


def timed(name: str, step: Step) -> Step:
    """Record how long a step took in timings_ms."""

    async def run(state: Any) -> dict[str, Any]:
        start = time.perf_counter()
        update = await step(state)
        ms = round((time.perf_counter() - start) * 1000)
        timings = state.get("timings_ms", {})  # a step can run more than once
        return {**update, "timings_ms": {**timings, name: timings.get(name, 0) + ms}}

    return run


def join_same_place(parts: list[Part]) -> list[Part]:
    """The two halves of a goal are only kept apart if the router sends them to different places.
    In one place they are one question again: the goal, as the user asked it."""
    places: dict[str, set[str]] = {}
    for p in parts:
        if p.goal:
            places.setdefault(p.goal, set()).add(p.place)
    joined, done = [], set()
    for p in parts:
        if not p.goal or len(places[p.goal]) > 1:
            joined.append(p)
        elif p.goal not in done:
            done.add(p.goal)
            joined.append(p.model_copy(update={"question": p.goal, "goal": "", "match": None}))
    return joined


def make_parts(topics: list[Part]) -> list[Part]:
    """Put the database topics together, where the first one was, so one agent plans them all. It
    takes a limited number, so a very long message gives more than one such part. A topic like an
    earlier question needs no plan, so it stays alone."""
    # "Hi, ..." is no topic, unless the input agent wrote a reply for it
    topics = [t for t in topics if t.place != "other" or t.reply] or topics[:1]
    groups: list[list[Part]] = []
    orders: list[Part] | None = None
    for topic in topics:
        if topic.match:
            groups.append([topic])
            continue
        if topic.place == "orders" and orders and len(orders) < sql_agent_settings.MAX_LOOKUPS:
            orders.append(topic)
            continue
        groups.append([topic])
        if topic.place == "orders":
            orders = groups[-1]
    return [_merge(group) for group in groups]


def _merge(topics: list[Part]) -> Part:
    if len(topics) == 1:
        return topics[0]
    return topics[0].model_copy(update={
        "question": "\n".join(f"{i}. {t.question}" for i, t in enumerate(topics, start=1)),
        "heading": ", ".join(t.heading for t in topics if t.heading),
        "goal": "\n".join(dict.fromkeys(t.goal for t in topics if t.goal)),
        "topics": len(topics),
    })


def place_in(message: str, part: str) -> int:
    """Where a part starts in the message: the first of its words found there. The agent doesn't
    always copy the user's words exactly (another apostrophe, a word left out)."""
    text = message.lower()
    found = [i for w in meaningful(part) if len(w) > 2 and (i := text.find(w)) >= 0]
    return min(found, default=len(message))


def llm_builder(http: httpx.AsyncClient) -> BuildLLM:
    def build_llm(max_tokens: int, temperature: float, provider: str | None = None) -> GatewayChat:
        """provider: the one gateway provider for this step; None = Qwen, else the fallback."""
        return GatewayChat(
            base_url=f"{settings.GATEWAY_URL}/v1",
            api_key="not-needed",  # the gateway is local and holds the real keys
            model="gateway",  # the gateway sets the provider's own model name
            temperature=temperature,
            max_tokens=max_tokens,
            http_async_client=http,
            max_retries=1,
            include_response_headers=True,
            # Qwen's thinking phase is off: it used up every token on these questions. Each step
            # has a short reasoning field of its own instead.
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            default_headers={"X-LLM-Provider": provider} if provider else None,
        )

    return build_llm


def unless_replied(next_step: str) -> Callable[[Any], str]:
    return lambda state: END if state.get("reply") else next_step


def build_part_graph(
    services: Services, retriever: Retriever, remembering: Remembering, build_llm: BuildLLM
) -> CompiledStateGraph:
    """Answers one part."""

    async def orders(state: PartState) -> dict[str, Any]:
        match = state.get("match")
        result = await services.ask_database(
            state["message"], state["role"], state.get("customer_id"),
            example=match.example if match else None, on_stage=show
        )
        trace().add_sql(result)
        return {
            "reply": result.answer, "outcome": SQL_OUTCOMES[result.status], "database": result.parts,
            "shortcut": result.shortcut, "reuse": result.reuse,
        }

    async def remember(state: PartState) -> dict[str, Any]:
        show("remember")
        recent = await services.recent_messages(
            state["username"], state["role"], state.get("customer_id"), state.get("conversation_id"))
        reply, found = await remembering.answer(state["message"], [Said(**m) for m in recent])
        return {"reply": reply, "outcome": "answered" if found else "not_found"}

    async def small_talk(state: PartState) -> dict[str, Any]:
        return {"reply": state.get("given") or SMALL_TALK_REPLY, "outcome": "small_talk"}

    async def ask_back(state: PartState) -> dict[str, Any]:
        return {"reply": state["ask"], "outcome": "clarify"}

    agent = DocumentAgent(retriever, build_llm)
    graph = StateGraph(PartState)
    for step in (
        orders, remember, small_talk, ask_back, agent.compare, agent.retrieve, agent.rewrite,
        agent.write_answer, agent.verify_answer, agent.give_up,
    ):
        graph.add_node(step.__name__, timed(step.__name__, step))

    def start(state: PartState) -> str:
        if state["place"] == "documents" and state.get("match"):
            return "compare"
        return {"orders": "orders", "documents": "retrieve", "memory": "remember",
                "other": "small_talk", "clarify": "ask_back"}[state["place"]]

    graph.add_conditional_edges(
        START, start, ["orders", "compare", "retrieve", "remember", "small_talk", "ask_back"])
    graph.add_conditional_edges("compare", agent.after_compare, ["retrieve", END])
    for last in ("orders", "remember", "small_talk", "ask_back", "give_up"):
        graph.add_edge(last, END)
    graph.add_conditional_edges("retrieve", agent.after_retrieve, ["write_answer", "rewrite"])
    graph.add_conditional_edges("rewrite", agent.after_rewrite, ["write_answer", "give_up"])
    graph.add_conditional_edges("write_answer", agent.after_write, ["verify_answer", "rewrite", END])
    graph.add_edge("verify_answer", END)
    return graph.compile()


def build_graph(
    services: Services, retriever: Retriever, remembering: Remembering, similar: SimilarQuestions,
    past: PastConversations, build_llm: BuildLLM,
) -> CompiledStateGraph:
    part_graph = build_part_graph(services, retriever, remembering, build_llm)
    overview = Overview.of(services)
    names = NameList(services)
    router = Router(build_llm, names, overview)
    input_agent = InputAgent(build_llm, names, past)
    one_step = OneStep(build_llm)
    combiner = Combiner(build_llm)

    async def guard(state: ChatState) -> dict[str, Any]:
        show("understand")
        with stage("security guard") as line, trace().step("guard", "prompt_injection") as step:
            safe, score = await services.is_safe(state["message"])
            step.output = {"safe": safe, "score": score}
            risk = f"{score:.0%} likely an attack"
            if not safe:
                line.set("WARNING", f"blocked: {risk}", score=score)
            elif score >= GUARD_THRESHOLD / 2:
                line.set("WARNING", f"passed, but close to the limit: {risk}", score=score)
            else:
                line.set("INFO", f"passed: {risk}", score=score)
        update: dict[str, Any] = {"guard_score": score}
        return update if safe else {**update, "reply": BLOCKED_REPLY, "outcome": "blocked"}

    async def understand(state: ChatState) -> dict[str, Any]:
        message = state["message"]
        if settings.INPUT_FLOW == "one_step":
            return {"topics": [], "parts": await understand_in_one_step(state)}
        result = await input_agent(Asker(
            message=message, role=state["role"], customer_id=state.get("customer_id"),
            username=state["username"], conversation_id=state.get("conversation_id"), memory=state["memory"]))
        if not result.handled:  # it handled nothing: the router takes the message as it is
            return {"topics": [Question(question=message, heading="")]}
        # In the order of the message, so "Hi Sara!" comes first in the combined reply.
        in_order = sorted(result.handled, key=lambda h: place_in(message, h.part))
        parts = [Part(question=h.text if h.action in ("database", "documents") else h.part, heading="",
                      place=to_place(h.action), provider="input agent",
                      ask=h.text if h.action == "ask" else "",
                      reply=h.text if h.action in ("reply", "discard") else "",
                      discarded=h.action == "discard")
                 for h in in_order]
        return {"topics": [], "parts": parts}

    async def understand_in_one_step(state: ChatState) -> list[Part]:
        """A short reply to the assistant's question is filled in by code (handshake.py). Anything else:
        one LLM call, with the open question and the names in the message. A question it marks
        incomplete goes back to the user; the router places the others (place "other" until then)."""
        message, memory = state["message"], state["memory"]
        asked = memory.turns[-1].asked if memory.turns else []
        try:
            known = await names.get()
        except ServiceError:
            known = None  # without the names: the model reads the reply
        if asked and known and (filled := fill_reply(message, asked, known, state["role"])):
            track("handshake", "INFO", "the reply filled in the unfinished request, without a model call")
            return [Part(question=filled, heading="", place="other", provider="handshake")]
        found = known.find(message, FOR_CUSTOMERS if state["role"] == "customer" else FOR_STAFF) if known else {}
        given = name_lines(found)
        if asked:
            given = ONE_STEP_PROMPT.texts["asked"].format(items="".join(
                ONE_STEP_PROMPT.texts["asked_item"].format(query=a.query, ask=a.ask) for a in asked)) + given
        return [Part(question=t.question, heading=t.heading, goal=t.goal, place="other", provider="one step")
                if t.complete or not t.ask.strip() else
                Part(question=t.question, heading=t.heading, place="clarify", ask=t.ask.strip(),
                     asks_for=t.asks_for, provider="one step")
                for t in ask_back_goals(await one_step(message, memory, given))]

    async def choose_place(question: Question, state: ChatState, goal: str = "") -> Part:
        """The router alone chooses the place. A similar earlier question is looked for at the same
        time, to save time, but only used if it is from that place: documents or the database."""
        choice, match = await asyncio.gather(
            router.route(question.question, state["role"]), similar.find(question.question, state["role"]))
        if match and match.place != choice.place:
            match = None  # similar words, but about something else
            track("similar question", "INFO", "not used: the router chose another place")
        return Part(question=question.question, heading=question.heading, goal=goal, place=choice.place,
                    match=match, probability=choice.probability, provider=choice.provider)

    async def with_similar(part: Part, state: ChatState) -> Part:
        """A database or documents part, with a similar earlier question of the same place, if any."""
        if part.place not in ("orders", "documents"):
            return part
        match = await similar.find(part.question, state["role"])
        if match and match.place != part.place:
            match = None  # similar words, but about something else
            track("similar question", "INFO", "not used: it is from another place")
        return part.model_copy(update={"match": match})

    async def choose_places(state: ChatState) -> dict[str, Any]:
        if settings.INPUT_FLOW != "one_step" and state.get("parts"):  # the input agent chose the places
            return {"parts": make_parts([await with_similar(p, state) for p in state["parts"]])}
        if state.get("parts"):  # one step: the router places the questions it was measured on
            return {"parts": make_parts(join_same_place([
                p if p.place in ("memory", "clarify")
                else await choose_place(Question(question=p.question, heading=p.heading), state, p.goal)
                for p in state["parts"]]))}
        parts = make_parts([await choose_place(topic, state) for topic in state["topics"]])
        return {"parts": parts}

    async def answer_part(state: ChatState, part: Part) -> tuple[Part, PartState]:
        async def run(part: Part) -> PartState:
            show_path(part)
            with stage(NAMES[part.place], **position()) as line:
                answer = await part_graph.ainvoke({
                    "message": part.question, "place": part.place, "role": state["role"],
                    "customer_id": state.get("customer_id"), "username": state["username"],
                    "conversation_id": state.get("conversation_id"), "memory": state["memory"],
                    "match": part.match, "ask": part.ask, "given": part.reply})
                describe(line, part, answer)
            return answer

        return part, await run(part)  # never sent on to another place

    async def answer_parts(state: ChatState) -> dict[str, Any]:
        parts, answers = list(state["parts"]), []
        timings = dict(state["timings_ms"])
        for i, part in enumerate(parts, start=1):
            with working_on(i, len(parts)):
                try:
                    parts[i - 1], answer = await answer_part(state, part)
                except ServiceError as e:
                    if len(parts) == 1:
                        raise
                    log.error("%s: %r", e, e.__cause__)  # the other parts can still be answered
                    answer = {"reply": f"{e.service} is unavailable, please try again later.",
                              "outcome": "failed"}
            parts[i - 1] = parts[i - 1].model_copy(update={
                "shortcut": answer.get("shortcut"), "reuse": answer.get("reuse")})
            for name, ms in answer.get("timings_ms", {}).items():
                timings[name] = timings.get(name, 0) + ms
            answers.append(answer)
        update: dict[str, Any] = {"parts": parts, "answers": answers, "timings_ms": timings}
        if len(answers) == 1:
            update |= {k: answers[0][k] for k in ("reply", "outcome", "sources", "database")
                       if k in answers[0]}
        return update

    async def combine(state: ChatState) -> dict[str, Any]:
        """All answers as one reply, in the order of the message (combine.py)."""
        show("combine")
        sections, sources = put_together(state["parts"], state["answers"])
        with trace().step("combine", "combine", parts=len(sections)) as step:
            reply, result = await combiner(state["message"], sections)
            step.output = {"result": result}
        outcomes = {a["outcome"] for a in state["answers"]}
        return {
            "reply": reply, "sources": sources,
            "database": [r for a in state["answers"] for r in a.get("database", [])],
            "outcome": next(o for o in OUTCOME_ORDER if o in outcomes),
        }

    graph = StateGraph(ChatState)
    for step in (guard, understand, choose_places, combine):
        graph.add_node(step.__name__, timed(step.__name__, step))
    graph.add_node("answer_parts", answer_parts)  # times its steps itself
    graph.add_edge(START, "guard")
    graph.add_conditional_edges("guard", unless_replied("understand"), ["understand", END])
    graph.add_edge("understand", "choose_places")
    graph.add_edge("choose_places", "answer_parts")
    graph.add_conditional_edges("answer_parts", unless_replied("combine"), ["combine", END])
    graph.add_edge("combine", END)
    return graph.compile()
