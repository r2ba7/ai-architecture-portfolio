"""LLM Gateway: the single entry point to all LLMs.

- Exposes an OpenAI-compatible POST /v1/chat/completions, so LangChain / LangGraph
  can use it as a normal ChatOpenAI endpoint (base_url = this gateway).
- Primary: self-hosted Qwen (llama-server). Fallback: OpenRouter.
- A background task checks Qwen's /health and OpenRouter's key endpoint every few seconds; a failed call to Qwen
  also falls through to OpenRouter.
- The provider that answered is returned in the X-LLM-Provider header.

Run: uv run gateway-svc   (port 8003)
"""

import asyncio
import logging
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from .. import settings
from ..openrouter import provider as openrouter

log = logging.getLogger("llm_gateway")

PROVIDERS = {
    "qwen": {
        "url": f"{settings.QWEN_URL}/v1/chat/completions",
        "model": settings.QWEN_MODEL_NAME,
        "headers": {},
    },
    openrouter.NAME: {
        "url": openrouter.CHAT_URL,
        "model": openrouter.MODEL,
        "headers": openrouter.HEADERS,
    },
}

health_state = {
    "qwen": {"healthy": False, "checked_at": None, "detail": "not checked yet"},
    "openrouter": {"healthy": False, "checked_at": None, "detail": "not checked yet"},
}


async def check_qwen(client: httpx.AsyncClient) -> None:
    try:
        r = await client.get(f"{settings.QWEN_URL}/health", timeout=3)
        ok = r.status_code == 200
        detail = r.json().get("status", r.text) if ok else f"HTTP {r.status_code}"
    except httpx.HTTPError as e:
        ok, detail = False, type(e).__name__
    health_state["qwen"].update(healthy=ok, checked_at=time.time(), detail=detail)


async def check_openrouter(client: httpx.AsyncClient) -> None:
    ok, detail = await openrouter.check_health(client)
    health_state["openrouter"].update(healthy=ok, checked_at=time.time(), detail=detail)


async def health_loop(client: httpx.AsyncClient) -> None:
    while True:
        await asyncio.gather(check_qwen(client), check_openrouter(client))
        await asyncio.sleep(settings.GATEWAY_HEALTH_INTERVAL_S)


@asynccontextmanager
async def lifespan(app: FastAPI):
    client = httpx.AsyncClient(timeout=settings.GATEWAY_TIMEOUT_S)
    app.state.client = client
    task = asyncio.create_task(health_loop(client))
    yield
    task.cancel()
    await client.aclose()


app = FastAPI(title="LLM Gateway", lifespan=lifespan)


def provider_order() -> list[str]:
    order = ["qwen", "openrouter"]
    return [p for p in order if health_state[p]["healthy"]]


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> JSONResponse:
    payload = await request.json()
    if payload.get("stream"):
        raise HTTPException(400, "Streaming is not supported yet")
    client: httpx.AsyncClient = app.state.client
    errors = {}
    for name in provider_order():
        p = PROVIDERS[name]
        body = {**payload, "model": p["model"]}
        try:
            r = await client.post(p["url"], json=body, headers=p["headers"])
            r.raise_for_status()
            return JSONResponse(r.json(), headers={"X-LLM-Provider": name})
        except httpx.HTTPError as e:
            detail = e.response.text[:200] if isinstance(e, httpx.HTTPStatusError) else str(e)
            errors[name] = f"{type(e).__name__}: {detail}"
            log.warning("Provider %s failed: %s", name, errors[name])
            if name == "qwen":
                health_state["qwen"].update(healthy=False, checked_at=time.time(), detail="call failed")
    raise HTTPException(503, {"message": "All LLM providers unavailable", "errors": errors})


@app.get("/health")
async def health() -> dict:
    available = provider_order()
    return {
        "status": "ok" if available else "degraded",
        "active_provider": available[0] if available else None,
        "providers": {
            name: {**health_state[name], "model": PROVIDERS[name]["model"]} for name in PROVIDERS
        },
    }


def run() -> None:
    import uvicorn

    uvicorn.run("models.llm_gateway.app:app", host="127.0.0.1", port=settings.GATEWAY_PORT)
