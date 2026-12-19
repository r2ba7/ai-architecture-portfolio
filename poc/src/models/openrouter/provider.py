"""OpenRouter: the fallback provider (cloud API) for both the LLM and the decision model.

Not a service we run: the LLM Gateway calls it when a local model is unhealthy.
This module holds its connection details and its health check.
"""

import httpx

from .. import settings

NAME = "openrouter"
MODEL = settings.OPENROUTER_MODEL_ID
CHAT_URL = f"{settings.OPENROUTER_URL}/chat/completions"
DECISION_MODEL = settings.OPENROUTER_DECISION_MODEL_ID
DECISION_URL = f"{settings.OPENROUTER_URL}/decisions"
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
