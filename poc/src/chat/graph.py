"""The chat flow as LangGraph graphs.

    guard --(injection)--> END         fixed reply
      |
    understand                         rewrite with the memory, split into topics
      |
    choose_places                      per topic: was a similar question answered before (similar.py)?
                                       and the decision model; the LLM decides if that is unsure
      |
    answer_parts                       one after the other: they share one GPU
      |
      |--(one part)--> END
    combine --> END                    one reply from several, with headings

Each part runs in a graph of its own:

    orders     the SQL agent. All database topics are one part: it plans its own queries. A topic
               like an earlier question is a part of its own and starts from those queries.
    documents  the document agent, see document_agent.py
    memory     answers from the conversations
    other      fixed reply
"""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any

import httpx
import openai
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from models.routes import Route
from sql_agent import settings as sql_agent_settings
from sql_agent.llm import GatewayChat

from . import settings
from .checks import renumber_citations
from .clients import ServiceError, Services
from .document_agent import DocumentAgent
from .memory import Remembering, Topic
from .prompts import BLOCKED_REPLY, ROUTE_PROMPT, SMALL_TALK_REPLY
from .retrieval import Retriever, Source
from .similar import SimilarQuestions
from .state import ChatState, Outcome, Part, PartState, show, working_on
from .trace import llm_use, trace

log = logging.getLogger("chat")

SQL_OUTCOMES: dict[str, Outcome] = {
    "answered": "answered", "refused": "refused", "unanswerable": "not_found", "failed": "failed",
}
# The outcome of several parts is the first of these that one of them has.
OUTCOME_ORDER: list[Outcome] = ["answered", "refused", "not_found", "failed", "small_talk"]
BuildLLM = Callable[..., GatewayChat]
Step = Callable[[Any], Awaitable[dict[str, Any]]]


class RouteChoice(BaseModel):
    route: Route


def timed(name: str, step: Step) -> Step:
    """Record how long a step took in timings_ms."""

    async def run(state: Any) -> dict[str, Any]:
        start = time.perf_counter()
        update = await step(state)
        ms = round((time.perf_counter() - start) * 1000)
        timings = state.get("timings_ms", {})  # a step can run more than once
        return {**update, "timings_ms": {**timings, name: timings.get(name, 0) + ms}}

    return run


def make_parts(topics: list[Part]) -> list[Part]:
    """Put the database topics together, where the first one was, so one agent plans them all. It
    takes a limited number, so a very long message gives more than one such part. A topic like an
    earlier question needs no plan, so it stays alone."""
    topics = [t for t in topics if t.place != "other"] or topics[:1]  # "Hi, ..." is no topic
    groups: list[list[Part]] = []
    orders: list[Part] | None = None
    for topic in topics:
        if topic.match:
            groups.append([topic])
            continue
        if topic.place == "orders" and orders and len(orders) < sql_agent_settings.MAX_PARTS:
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
        "topics": len(topics),
    })


def combine_answers(parts: list[Part], answers: list[PartState]) -> dict[str, Any]:
    """One reply from several, each under its heading, with sources numbered throughout. Code does
    it: the answers are already checked, and an LLM could change them."""
    sections: list[str] = []
    sources: list[Source] = []
    database = []
    for part, answer in zip(parts, answers):
        own = answer.get("sources", [])
        numbers = {s.number: len(sources) + i for i, s in enumerate(own, start=1)}
        reply = renumber_citations(answer["reply"], numbers)
        sources += [replace(s, number=numbers[s.number]) for s in own]
        database += answer.get("database", [])
        sections.append(f"{part.heading.strip() or part.question}\n{reply}")
    outcomes = {a["outcome"] for a in answers}
    return {
        "reply": "\n\n".join(sections), "sources": sources, "database": database,
        "outcome": next(o for o in OUTCOME_ORDER if o in outcomes),
    }


def llm_builder(http: httpx.AsyncClient) -> BuildLLM:
    def build_llm(max_tokens: int, temperature: float) -> GatewayChat:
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
            "shortcut": result.shortcut,
        }

    async def remember(state: PartState) -> dict[str, Any]:
        show("remember")
        reply, found = await remembering.answer(state["message"], state["memory"])
        return {"reply": reply, "outcome": "answered" if found else "not_found"}

    async def small_talk(state: PartState) -> dict[str, Any]:
        return {"reply": SMALL_TALK_REPLY, "outcome": "small_talk"}

    agent = DocumentAgent(retriever, build_llm)
    graph = StateGraph(PartState)
    for step in (
        orders, remember, small_talk, agent.reuse_sources, agent.retrieve, agent.verify_sources, agent.rewrite,
        agent.write_answer, agent.verify_answer, agent.give_up,
    ):
        graph.add_node(step.__name__, timed(step.__name__, step))

    def start(state: PartState) -> str:
        if state["place"] == "documents" and state.get("match"):
            return "reuse_sources"
        return {"orders": "orders", "documents": "retrieve", "memory": "remember",
                "other": "small_talk"}[state["place"]]

    graph.add_conditional_edges(
        START, start, ["orders", "reuse_sources", "retrieve", "remember", "small_talk"])
    graph.add_conditional_edges("reuse_sources", agent.after_reuse, ["write_answer", "retrieve"])
    for last in ("orders", "remember", "small_talk", "give_up"):
        graph.add_edge(last, END)
    graph.add_edge("retrieve", "verify_sources")
    graph.add_conditional_edges(
        "verify_sources", agent.after_sources,
        ["write_answer", "rewrite", "give_up"]
    )
    graph.add_conditional_edges(
        "rewrite", agent.after_rewrite, ["verify_sources", "write_answer", "give_up"]
    )
    graph.add_conditional_edges(
        "write_answer", agent.after_answer("verify_answer"), ["verify_answer", "retrieve", END]
    )
    graph.add_conditional_edges(
        "verify_answer", agent.after_answer("write_answer"), ["write_answer", "retrieve", END]
    )
    return graph.compile()


def build_graph(
    services: Services, retriever: Retriever, remembering: Remembering, similar: SimilarQuestions,
    build_llm: BuildLLM,
) -> CompiledStateGraph:
    part_graph = build_part_graph(services, retriever, remembering, build_llm)
    # The JSON schema lets the LLM answer with one of the three routes and nothing else.
    route_chain = ROUTE_PROMPT | build_llm(max_tokens=30, temperature=0).with_structured_output(
        RouteChoice, method="json_schema", include_raw=True
    )

    async def guard(state: ChatState) -> dict[str, Any]:
        show("understand")
        with trace().step("guard", "prompt_injection") as step:
            safe, score = await services.is_safe(state["message"])
            step.output = {"safe": safe, "score": score}
        update: dict[str, Any] = {"guard_score": score}
        return update if safe else {**update, "reply": BLOCKED_REPLY, "outcome": "blocked"}

    async def understand(state: ChatState) -> dict[str, Any]:
        return {"topics": await remembering.understand(state["message"], state["memory"])}

    async def ask_llm_for_route(question: str) -> tuple[Route, str] | None:
        """(route, provider), or None if the LLM is down or gave no valid route."""
        with trace().step("llm", "route", question=question) as step:
            try:
                result = await route_chain.ainvoke({"message": question})
            except openai.OpenAIError as e:
                log.warning("The LLM could not check the route: %r", e)
                step.error = type(e).__name__
                return None
            use = step.llm = llm_use(result["raw"])
            step.output = {"text": result["raw"].text}
        if result["parsed"] is None:
            log.warning("The LLM gave no valid route: %r", result["parsing_error"])
            return None
        return result["parsed"].route, use.provider

    async def choose_place(topic: Topic, state: ChatState) -> Part:
        if topic.source == "what was said":
            return Part(question=topic.question, heading=topic.heading, place="memory")
        part = await route(topic.question, topic.heading, state)
        sure = part.place != "other" and part.probability >= settings.ROUTE_MIN_PROBABILITY
        if topic.source == "the user" and not sure:
            # Company data never comes from the memory: "my orders" must be looked up again, an
            # earlier answer may be old.
            return part.model_copy(update={"place": "memory", "match": None})
        return part

    async def ask_decision_model(question: str) -> tuple[Route, float, str]:
        with trace().step("route", "decision_model", question=question) as step:
            chosen, probability, provider = await services.route(question)
            step.output = {"route": chosen, "probability": probability, "provider": provider}
        return chosen, probability, provider

    async def route(question: str, heading: str, state: ChatState) -> Part:
        (chosen, probability, provider), match = await asyncio.gather(
            ask_decision_model(question),
            similar.find(question, state["role"]))
        sure = probability >= settings.ROUTE_MIN_PROBABILITY
        if match and sure and match.place != chosen:
            match = None  # similar words, but about something else
        elif match:
            chosen = match.place
        elif not sure:
            # Without a second opinion, the decision model's choice stands.
            chosen, provider = await ask_llm_for_route(question) or (chosen, provider)
        return Part(question=question, heading=heading, place=chosen, match=match,
                    probability=probability, provider=provider)

    async def choose_places(state: ChatState) -> dict[str, Any]:
        parts = make_parts([await choose_place(topic, state) for topic in state["topics"]])
        if len(parts) == 1 and state["memory"].empty:
            # Nothing to fill in and nothing to split: the user's own words are best.
            parts = [parts[0].model_copy(update={"question": state["message"]})]
        return {"parts": parts}

    async def answer_part(state: ChatState, part: Part) -> tuple[Part, PartState]:
        async def run(part: Part) -> PartState:
            return await part_graph.ainvoke({
                "message": part.question, "place": part.place, "role": state["role"],
                "customer_id": state.get("customer_id"), "memory": state["memory"],
                "match": part.match})

        answer = await run(part)
        if part.place == "memory" and answer["outcome"] == "not_found":
            # It may have been a question for the documents or the database after all.
            other = await route(part.question, part.heading, state)
            if other.place != "other":
                return other, await run(other)
        return part, answer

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
            parts[i - 1] = parts[i - 1].model_copy(update={"shortcut": answer.get("shortcut")})
            for name, ms in answer.get("timings_ms", {}).items():
                timings[name] = timings.get(name, 0) + ms
            answers.append(answer)
        update: dict[str, Any] = {"parts": parts, "answers": answers, "timings_ms": timings}
        if len(answers) == 1:
            update |= {k: answers[0][k] for k in ("reply", "outcome", "sources", "database")
                       if k in answers[0]}
        return update

    async def combine(state: ChatState) -> dict[str, Any]:
        with trace().step("combine", "combine", parts=len(state["parts"])):
            return combine_answers(state["parts"], state["answers"])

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
