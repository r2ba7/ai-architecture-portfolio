"""What an answer of the LLM Gateway says about its own cost: tokens, cache and speed."""

import json
from typing import Any


def read_usage(response: dict[str, Any], provider: str) -> dict[str, Any]:
    """From the body of POST /v1/chat/completions. None: the provider doesn't report it."""
    first = response["choices"][0]
    usage = response.get("usage") or {}
    timings = response.get("timings") or {}  # only llama.cpp has them
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return {
        "provider": provider,
        "model": response.get("model") or "unknown",
        "input_tokens": usage.get("prompt_tokens") or 0,
        "cached_input_tokens": cached if cached is not None else timings.get("cache_n"),
        "output_tokens": usage.get("completion_tokens") or 0,
        "reasoning_tokens": _reasoning_tokens(first["message"], usage),
        "ttft_ms": _ttft_ms(timings),
        "tokens_per_second": timings.get("predicted_per_second"),
        "finish_reason": first.get("finish_reason"),
    }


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
