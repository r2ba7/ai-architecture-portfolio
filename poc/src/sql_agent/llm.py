"""LLM access through the LLM Gateway (OpenAI-compatible)."""

import json
import time
from typing import Any

import openai
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from . import settings
from .schemas import LLMCallMetrics


class LLMUnavailable(Exception):
    """No LLM provider could answer."""


class GatewayChat(ChatOpenAI):
    """ChatOpenAI plus what the gateway adds: provider header, llama.cpp timings and reasoning.

    Reasoning is sent back with the history while the agent works. Qwen's template then renders
    the same text it generated, so the conversation only grows and its KV cache is reused.
    """

    def _create_chat_result(
        self, response: dict | openai.BaseModel, generation_info: dict | None = None
    ) -> ChatResult:
        headers = (generation_info or {}).get("headers", {})
        result = super()._create_chat_result(response, generation_info)
        raw = response if isinstance(response, dict) else response.model_dump(warnings=False)
        message = result.generations[0].message
        first = raw["choices"][0]
        reasoning = first["message"].get("reasoning_content")
        if reasoning:
            message.additional_kwargs["reasoning_content"] = reasoning
        usage = raw.get("usage") or {}
        timings = raw.get("timings") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        message.additional_kwargs["gateway"] = {
            "provider": headers.get("x-llm-provider", "unknown"),
            "model": raw.get("model") or "unknown",
            "input_tokens": usage.get("prompt_tokens") or 0,
            "cached_input_tokens": cached if cached is not None else timings.get("cache_n"),
            "output_tokens": usage.get("completion_tokens") or 0,
            "reasoning_tokens": _reasoning_tokens(first["message"], usage),
            "ttft_ms": _ttft_ms(timings),
            "tokens_per_second": timings.get("predicted_per_second"),
            "finish_reason": first.get("finish_reason"),
        }
        return result

    def _get_request_payload(self, input_: Any, *, stop: list[str] | None = None, **kwargs: Any) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        for message, sent in zip(self._convert_input(input_).to_messages(), payload["messages"]):
            reasoning = message.additional_kwargs.get("reasoning_content")
            if isinstance(message, AIMessage) and reasoning:
                sent["reasoning_content"] = reasoning
        return payload


def _reasoning_tokens(message: dict, usage: dict) -> int | None:
    """As reported by the provider. llama.cpp doesn't, so there it is estimated from the share of
    the text that is reasoning."""
    reported = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    reasoning = len(message.get("reasoning_content") or "")
    if reported is not None or not reasoning:
        return reported
    calls = [c.get("function") for c in message.get("tool_calls") or []]
    rest = len(message.get("content") or "") + (len(json.dumps(calls)) if calls else 0)
    return round((usage.get("completion_tokens") or 0) * reasoning / (reasoning + rest))


def _ttft_ms(timings: dict) -> int | None:
    """Time to first token from llama.cpp's timings: reading the prompt, then one token."""
    if timings.get("prompt_ms") is None:
        return None
    return round(timings["prompt_ms"] + (timings.get("predicted_per_token_ms") or 0))


def build_llm() -> GatewayChat:
    return GatewayChat(
        base_url=f"{settings.GATEWAY_URL}/v1",
        api_key="not-needed",  # the gateway holds the real keys
        model=settings.MODEL_NAME,
        temperature=settings.TEMPERATURE,
        top_p=settings.TOP_P,
        timeout=settings.LLM_TIMEOUT_S,
        max_retries=1,
        include_response_headers=True,
    )


async def call_llm(
    llm: GatewayChat, messages: list[BaseMessage], tools: list[BaseTool], *, node: str,
    max_tokens: int, config: RunnableConfig, must_call_tool: bool = False,
    thinking: bool = settings.ENABLE_THINKING,
) -> tuple[AIMessage, LLMCallMetrics]:
    bound = llm.bind_tools(
        tools, tool_choice="required" if must_call_tool else "auto", parallel_tool_calls=True)
    started_at, start = time.time(), time.perf_counter()
    try:
        message = await bound.ainvoke(
            messages, config,
            max_tokens=max_tokens,
            extra_body={"cache_prompt": True, "chat_template_kwargs": {"enable_thinking": thinking}},
        )
    except openai.APIError as e:
        raise LLMUnavailable(f"LLM Gateway call failed ({type(e).__name__})") from e
    latency = time.perf_counter() - start
    info = message.additional_kwargs.pop("gateway")
    if info["tokens_per_second"] is None and latency:
        info["tokens_per_second"] = info["output_tokens"] / latency
    info["tokens_per_second"] = round(info["tokens_per_second"], 1)
    output = [message.text] if message.text else []
    output += [f"{c['name']}({json.dumps(c['args'], ensure_ascii=False)})" for c in message.tool_calls]
    return message, LLMCallMetrics(
        node=node, latency_s=round(latency, 3), started_at=started_at, output="\n".join(output),
        reasoning=message.additional_kwargs.get("reasoning_content", ""), **info)
