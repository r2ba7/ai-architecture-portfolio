"""HTTP clients for the model services the ingestion pipeline depends on."""

import re
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from models.usage import read_usage

from . import settings


class EmbeddingClient:
    """Embedding Service: POST /embed, GET /health."""

    def __init__(self, http: httpx.AsyncClient, base_url: str = settings.EMBEDDING_URL) -> None:
        self.http = http
        self.base_url = base_url

    async def health(self) -> str:
        r = await self.http.get(f"{self.base_url}/health", timeout=5)
        r.raise_for_status()
        info = r.json()
        if info.get("dim") != settings.EMBEDDING_DIM:
            raise RuntimeError(
                f"dimension {info.get('dim')} != configured {settings.EMBEDDING_DIM}"
            )
        return f"ok ({info.get('model')})"

    async def embed_documents(
        self,
        texts: list[str],
        on_batch: Callable[[int, int], Awaitable[None]] | None = None,
    ) -> list[list[float]]:
        """Embed in batches; on_batch(done, total) is awaited after each batch."""
        vectors: list[list[float]] = []
        for i in range(0, len(texts), settings.EMBEDDING_BATCH_SIZE):
            batch = texts[i : i + settings.EMBEDDING_BATCH_SIZE]
            r = await self.http.post(
                f"{self.base_url}/embed", json={"texts": batch, "kind": "document"}
            )
            r.raise_for_status()
            vectors.extend(r.json()["vectors"])
            if on_batch:
                await on_batch(len(vectors), len(texts))
        return vectors


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class GatewayClient:
    """LLM Gateway: OpenAI-compatible POST /v1/chat/completions, GET /health."""

    def __init__(self, http: httpx.AsyncClient, base_url: str = settings.GATEWAY_URL) -> None:
        self.http = http
        self.base_url = base_url

    async def health(self) -> str:
        r = await self.http.get(f"{self.base_url}/health", timeout=5)
        r.raise_for_status()
        info = r.json()
        if not info.get("active_provider"):
            raise RuntimeError("no LLM provider available")
        return f"ok (active provider: {info['active_provider']})"

    async def complete(self, system: str, user: str, max_tokens: int) -> tuple[str, dict[str, Any]]:
        """Return (text, what the call used). Reasoning is turned off; stray <think> blocks are stripped."""
        body = {
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0.2,
            "max_tokens": max_tokens,
            # llama-server (Qwen): skip the thinking phase; other providers ignore it.
            "chat_template_kwargs": {"enable_thinking": False},
            # One-off prompts: nothing to reuse, so keep them out of Qwen's KV cache.
            "cache_prompt": False,
        }
        r = await self.http.post(f"{self.base_url}/v1/chat/completions", json=body)
        r.raise_for_status()
        body = r.json()
        text = body["choices"][0]["message"].get("content") or ""
        return _THINK_RE.sub("", text).strip(), read_usage(
            body, r.headers.get("X-LLM-Provider", "unknown"))
