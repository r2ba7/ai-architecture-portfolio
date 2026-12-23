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

from models.usage import read_usage
from prompt_tracking.prompt import Prompt

from . import settings
from .schemas import LLMCallMetrics, Node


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
        reasoning = raw["choices"][0]["message"].get("reasoning_content")
        if reasoning:
            message.additional_kwargs["reasoning_content"] = reasoning
        message.additional_kwargs["gateway"] = {
            **read_usage(raw, headers.get("x-llm-provider", "unknown")),
            "context_exceeded": "x-llm-context-exceeded" in headers}
        return result

    def _get_request_payload(self, input_: Any, *, stop: list[str] | None = None, **kwargs: Any) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        for message, sent in zip(self._convert_input(input_).to_messages(), payload["messages"]):
            reasoning = message.additional_kwargs.get("reasoning_content")
            if isinstance(message, AIMessage) and reasoning:
                sent["reasoning_content"] = reasoning
        return payload


    async def count_part(self, messages: list[BaseMessage], part: str) -> int | None:
        """How many of Qwen's tokens belong to this part of the messages. None: it can't count now."""
        try:
            counted = await self.root_async_client.with_options(max_retries=0, timeout=15).post(
                "/tokens/part", cast_to=dict[str, int],
                body={"messages": self._get_request_payload(messages)["messages"], "part": part})
        except openai.OpenAIError:
            return None
        return counted["tokens"]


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
    prompt: Prompt, max_tokens: int, config: RunnableConfig, must_call_tool: bool = False,
    thinking: bool = settings.ENABLE_THINKING,
) -> tuple[AIMessage, LLMCallMetrics]:
    bound = llm.bind_tools(  # no tools (the writer): a plain call
        tools, tool_choice="required" if must_call_tool else "auto", parallel_tool_calls=True) if tools else llm
    started_at, start = time.time(), time.perf_counter()
    try:
        message = await bound.ainvoke(
            messages, config,
            max_tokens=max_tokens,
            extra_body={"cache_prompt": True, "chat_template_kwargs": {"enable_thinking": thinking}},
        )
    except openai.APIError as e:
        raise LLMUnavailable(f"LLM Gateway call failed ({type(e).__name__})") from e
    return message, metrics_of(message, node, prompt, started_at, time.perf_counter() - start)


def metrics_of(
    message: AIMessage, node: Node, prompt: Prompt, started_at: float, latency: float
) -> LLMCallMetrics:
    info = message.additional_kwargs.pop("gateway")
    if info["tokens_per_second"] is None and latency:
        info["tokens_per_second"] = info["output_tokens"] / latency
    info["tokens_per_second"] = round(info["tokens_per_second"], 1)
    output = [message.text] if message.text else []
    output += [f"{c['name']}({json.dumps(c['args'], ensure_ascii=False)})" for c in message.tool_calls]
    return LLMCallMetrics(
        node=node, prompt_id=prompt.id, prompt_fingerprint=prompt.fingerprint,
        latency_s=round(latency, 3), started_at=started_at, output="\n".join(output),
        reasoning=message.additional_kwargs.get("reasoning_content", ""), **info)
