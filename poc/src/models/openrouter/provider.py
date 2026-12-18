"""OpenRouter: the fallback LLM provider (cloud API, OpenAI-compatible).

Not a service we run: the LLM Gateway calls it when Qwen is unhealthy.
This module holds its connection details and its health check.
"""

import httpx

from .. import settings

NAME = "openrouter"
MODEL = settings.OPENROUTER_MODEL_ID
CHAT_URL = f"{settings.OPENROUTER_URL}/chat/completions"
HEADERS = {"Authorization": f"Bearer {settings.OPENROUTER_API_KEY}"}


async def check_health(client: httpx.AsyncClient) -> tuple[bool, str]:
    """Verify the API key works by calling OpenRouter's key endpoint (no tokens used)."""
    if not settings.OPENROUTER_API_KEY:
        return False, "OPENROUTER_API_KEY missing"
    try:
        r = await client.get(f"{settings.OPENROUTER_URL}/key", headers=HEADERS, timeout=5)
    except httpx.HTTPError as e:
        return False, type(e).__name__
    if r.status_code == 200:
        return True, "ok"
    return False, f"HTTP {r.status_code}"
