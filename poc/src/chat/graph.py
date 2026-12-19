"""The chat flow as a LangGraph graph.

    guard --(injection)--> END                          fixed reply
      |
    route --(orders / other)--> END                     fixed reply
      |       decision model; the LLM decides if that is unsure
      |
    retrieve --(nothing found)--> END                   fixed reply
      |
    answer --> END                                      the LLM, with citations
"""

import logging
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal, TypedDict

import httpx
import openai
from langchain_openai import ChatOpenAI
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from models.routes import Route

from . import settings
from .clients import ServiceError, Services
from .prompts import (
    ANSWER_PROMPT,
    BLOCKED_REPLY,
    NOT_FOUND,
    NOT_FOUND_REPLY,
    ORDERS_REPLY,
    ROUTE_PROMPT,
    SMALL_TALK_REPLY,
    format_sources,
)
from .retrieval import Retriever, Source, pick_sources

log = logging.getLogger("chat")

Outcome = Literal["answered", "not_found", "blocked", "small_talk", "orders_unavailable"]
CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")  # [1] or [1, 2]


class RouteChoice(BaseModel):
    route: Route


class ChatState(TypedDict, total=False):
    # input
    message: str
    role: str  # from the verified login token
    # results
    guard_score: float
    route: Route
    route_probability: float  # of the decision model's own choice
    route_provider: str  # who made the final choice
    sources: list[Source]
    reply: str
    outcome: Outcome
    llm: dict[str, Any]  # provider, model and token counts of the answer
    timings_ms: dict[str, int]


Step = Callable[[ChatState], Awaitable[dict[str, Any]]]


def timed(name: str, step: Step) -> Step:
    """Record how long a step took in timings_ms."""

    async def run(state: ChatState) -> dict[str, Any]:
        start = time.perf_counter()
        update = await step(state)
        ms = round((time.perf_counter() - start) * 1000)
        return {**update, "timings_ms": {**state.get("timings_ms", {}), name: ms}}

    return run


def check_citations(text: str, sources: list[Source]) -> tuple[str, list[Source]]:
    """Drop citations of sources that don't exist; return the sources really cited."""
    known = {s.number for s in sources}
    cited: set[int] = set()

    def keep_known(match: re.Match[str]) -> str:
        numbers = [n for n in map(int, match.group(1).split(",")) if n in known]
        cited.update(numbers)
        return "".join(f"[{n}]" for n in numbers)

    text = CITATION_RE.sub(keep_known, text).strip()
    return text, [s for s in sources if s.number in cited]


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
            stream_usage=True,
            max_retries=1,
            include_response_headers=True,
            # Neither routing nor answering from given text needs Qwen's thinking phase.
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

    answer_llm = build_llm(settings.ANSWER_MAX_TOKENS, settings.ANSWER_TEMPERATURE)
    answer_chain = ANSWER_PROMPT | answer_llm
    # The JSON schema lets the LLM answer with one of the three routes and nothing else.
    route_chain = ROUTE_PROMPT | build_llm(max_tokens=30, temperature=0).with_structured_output(
        RouteChoice, method="json_schema", include_raw=True
    )

    async def guard(state: ChatState) -> dict[str, Any]:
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
        if chosen == "orders":
            update |= {"reply": ORDERS_REPLY, "outcome": "orders_unavailable"}
        elif chosen == "other":
            update |= {"reply": SMALL_TALK_REPLY, "outcome": "small_talk"}
        return update

    async def retrieve(state: ChatState) -> dict[str, Any]:
        found = await retriever.search(state["message"], state["role"])
        sources = pick_sources(found.reranked)
        if not sources:
            return {"sources": [], "reply": NOT_FOUND_REPLY, "outcome": "not_found"}
        return {"sources": sources}

    async def answer(state: ChatState) -> dict[str, Any]:
        write = get_stream_writer()  # only has an effect when the graph is streamed
        start = time.perf_counter()
        ttft_ms = None
        result = None
        held = ""  # text not shown yet, because it could still become NOT_FOUND
        showing = False
        try:
            async for chunk in answer_chain.astream(
                {"sources": format_sources(state["sources"]), "question": state["message"]}
            ):
                result = chunk if result is None else result + chunk
                if not chunk.content:
                    continue
                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - start) * 1000)
                held += str(chunk.content)
                if showing or not NOT_FOUND.startswith(held.strip()[: len(NOT_FOUND)]):
                    showing = True
                    write(held)
                    held = ""
        except (openai.OpenAIError, httpx.HTTPError) as e:
            raise ServiceError("LLM Gateway", e) from e
        if result is None:
            raise ServiceError("LLM Gateway", RuntimeError("empty answer"))
        usage = result.usage_metadata or {}
        metadata = result.response_metadata
        llm_info = {
            "provider": metadata.get("headers", {}).get("x-llm-provider", "unknown"),
            "model": metadata.get("model_name"),
            "finish_reason": metadata.get("finish_reason"),
            "ttft_ms": ttft_ms,  # time to the first token, prompt reading included
            "input_tokens": usage.get("input_tokens", 0),
            "cached_input_tokens": (usage.get("input_token_details") or {}).get("cache_read") or 0,
            "output_tokens": usage.get("output_tokens", 0),
        }
        text, cited = check_citations(str(result.content), state["sources"])
        if not text or NOT_FOUND in text:
            return {"sources": [], "reply": NOT_FOUND_REPLY, "outcome": "not_found", "llm": llm_info}
        return {"sources": cited, "reply": text, "outcome": "answered", "llm": llm_info}

    def unless_replied(next_step: str) -> Callable[[ChatState], str]:
        return lambda state: END if state.get("reply") else next_step

    graph = StateGraph(ChatState)
    for step in (guard, route, retrieve, answer):
        graph.add_node(step.__name__, timed(step.__name__, step))
    graph.add_edge(START, "guard")
    graph.add_conditional_edges("guard", unless_replied("route"), ["route", END])
    graph.add_conditional_edges("route", unless_replied("retrieve"), ["retrieve", END])
    graph.add_conditional_edges("retrieve", unless_replied("answer"), ["answer", END])
    graph.add_edge("answer", END)
    return graph.compile()
