"""What an answer of the LLM Gateway says about its own cost: tokens, cache and speed."""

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
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "ttft_ms": _ttft_ms(timings),
        "tokens_per_second": timings.get("predicted_per_second"),
        "finish_reason": first.get("finish_reason"),
    }


def _ttft_ms(timings: dict) -> int | None:
    """Time to first token from llama.cpp's timings: reading the prompt, then one token."""
    if timings.get("prompt_ms") is None:
        return None
    return round(timings["prompt_ms"] + (timings.get("predicted_per_token_ms") or 0))
