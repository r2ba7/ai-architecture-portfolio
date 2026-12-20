"""Exact token counts from Qwen's own tokenizer, for what llama-server doesn't report itself.

Both calls take a few milliseconds and don't use the GPU.
"""

from typing import Any

import httpx

from .. import settings


async def _post(client: httpx.AsyncClient, path: str, body: dict[str, Any]) -> dict[str, Any]:
    r = await client.post(f"{settings.QWEN_URL}/{path}", json=body, timeout=10)
    r.raise_for_status()
    return r.json()


async def of_text(client: httpx.AsyncClient, text: str) -> int:
    return len((await _post(client, "tokenize", {"content": text}))["tokens"])


async def of_part(client: httpx.AsyncClient, messages: list[dict[str, Any]], part: str) -> int:
    """How many tokens of the prompt belong to this part of it. The whole prompt is tokenized, with
    Qwen's chat template, just as the model gets it. A token on the border counts as the part's."""
    prompt = (await _post(client, "apply-template", {"messages": messages}))["prompt"].encode()
    start = prompt.find(part.encode())
    if start < 0:
        raise ValueError("The part is not in the prompt")
    end = start + len(part.encode())
    tokens = (await _post(client, "tokenize", {
        "content": prompt.decode(), "with_pieces": True, "parse_special": True}))["tokens"]
    count = at = 0
    for token in tokens:
        piece = token["piece"]  # bytes if it is only a part of a character
        size = len(piece) if isinstance(piece, list) else len(piece.encode())
        count += at < end and at + size > start
        at += size
    if at != len(prompt):
        raise ValueError("The tokens don't add up to the prompt")
    return count


async def add_reasoning(client: httpx.AsyncClient, answer: dict[str, Any]) -> None:
    """Put the number of reasoning tokens into the answer, where OpenAI's format has it."""
    reasoning = answer["choices"][0]["message"].get("reasoning_content")
    usage = answer.get("usage")
    if reasoning and usage is not None:
        details = usage.get("completion_tokens_details") or {}
        usage["completion_tokens_details"] = {
            **details, "reasoning_tokens": await of_text(client, reasoning)}
