"""The chat flow as a LangGraph graph.

    guard --(injection)--> END            fixed reply
      |
    route --(other)--> END                fixed reply
      |                                   decision model; the LLM decides if that is unsure
      |--(orders)--> orders --> END       the SQL agent
      |
    (documents)--> the document agent     see document_agent.py
"""

import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import openai
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from models.routes import Route

from . import settings
from .clients import Services
from .document_agent import DocumentAgent
from .prompts import BLOCKED_REPLY, ROUTE_PROMPT, SMALL_TALK_REPLY
from .retrieval import Retriever
from .state import ChatState, Outcome, show

log = logging.getLogger("chat")

SQL_OUTCOMES: dict[str, Outcome] = {
    "answered": "answered", "refused": "refused", "unanswerable": "not_found", "failed": "failed",
}
# where each route goes
NEXT_STEP: dict[Route, str] = {"documents": "retrieve", "orders": "orders", "other": END}


class RouteChoice(BaseModel):
    route: Route



Step = Callable[[ChatState], Awaitable[dict[str, Any]]]


def timed(name: str, step: Step) -> Step:
    """Record how long a step took in timings_ms."""

    async def run(state: ChatState) -> dict[str, Any]:
        start = time.perf_counter()
        update = await step(state)
        ms = round((time.perf_counter() - start) * 1000)
        timings = state.get("timings_ms", {})  # a step can run more than once
        return {**update, "timings_ms": {**timings, name: timings.get(name, 0) + ms}}

    return run


def build_graph(
    services: Services, retriever: Retriever, http: httpx.AsyncClient
) -> CompiledStateGraph:
    def build_llm(max_tokens: int, temperature: float) -> ChatOpenAI:
        return ChatOpenAI(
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

    # The JSON schema lets the LLM answer with one of the three routes and nothing else.
    route_chain = ROUTE_PROMPT | build_llm(max_tokens=30, temperature=0).with_structured_output(
        RouteChoice, method="json_schema", include_raw=True
    )

    async def guard(state: ChatState) -> dict[str, Any]:
        show("understand")
        safe, score = await services.is_safe(state["message"])
        update: dict[str, Any] = {"guard_score": score}
        return update if safe else {**update, "reply": BLOCKED_REPLY, "outcome": "blocked"}

    async def ask_llm_for_route(message: str) -> tuple[Route, str] | None:
        """(route, provider), or None if the LLM is down or gave no valid route."""
        try:
            result = await route_chain.ainvoke({"message": message})
        except openai.OpenAIError as e:
            log.warning("The LLM could not check the route: %r", e)
            return None
        if result["parsed"] is None:
            log.warning("The LLM gave no valid route: %r", result["parsing_error"])
            return None
        headers = result["raw"].response_metadata.get("headers", {})
        return result["parsed"].route, headers.get("x-llm-provider", "unknown")

    async def route(state: ChatState) -> dict[str, Any]:
        chosen, probability, provider = await services.route(state["message"])
        if probability < settings.ROUTE_MIN_PROBABILITY:
            # Without a second opinion, the decision model's choice stands.
            chosen, provider = await ask_llm_for_route(state["message"]) or (chosen, provider)
        update: dict[str, Any] = {
            "route": chosen, "route_probability": probability, "route_provider": provider,
        }
        if chosen == "other":
            update |= {"reply": SMALL_TALK_REPLY, "outcome": "small_talk"}
        return update

    async def orders(state: ChatState) -> dict[str, Any]:
        result = await services.ask_database(
            state["message"], state["role"], state.get("customer_id"), on_stage=show
        )
        metrics = result.metrics
        return {
            "reply": result.answer,
            "outcome": SQL_OUTCOMES[result.status],
            "database": result.parts,
            "llm": {
                "provider": ", ".join(result.providers),
                "llm_calls": metrics.llm_calls,
                "validated": result.validated,
                "input_tokens": metrics.input_tokens,
                "cached_input_tokens": metrics.cached_input_tokens,
                "output_tokens": metrics.output_tokens,
                "reasoning_tokens": metrics.reasoning_tokens,
            },
        }

    def unless_replied(next_step: str) -> Callable[[ChatState], str]:
        return lambda state: END if state.get("reply") else next_step

    agent = DocumentAgent(retriever, build_llm)
    graph = StateGraph(ChatState)
    for step in (
        guard, route, orders, agent.retrieve, agent.verify_sources, agent.rewrite,
        agent.write_answer, agent.verify_answer, agent.give_up,
    ):
        graph.add_node(step.__name__, timed(step.__name__, step))
    graph.add_edge(START, "guard")
    graph.add_conditional_edges("guard", unless_replied("route"), ["route", END])
    graph.add_conditional_edges(
        "route", lambda state: NEXT_STEP[state["route"]], list(NEXT_STEP.values())
    )
    graph.add_edge("orders", END)
    graph.add_edge("retrieve", "verify_sources")
    graph.add_conditional_edges(
        "verify_sources", agent.after_sources, ["write_answer", "rewrite", "give_up"]
    )
    graph.add_conditional_edges(
        "rewrite", agent.after_rewrite, ["verify_sources", "write_answer", "give_up"]
    )
    graph.add_conditional_edges(
        "write_answer", unless_replied("verify_answer"), ["verify_answer", END]
    )
    graph.add_conditional_edges(
        "verify_answer", unless_replied("write_answer"), ["write_answer", END]
    )
    graph.add_edge("give_up", END)
    return graph.compile()
