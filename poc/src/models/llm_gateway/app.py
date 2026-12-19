"""LLM Gateway: the single entry point to all LLMs and decision models.

Two branches, each local first with OpenRouter as the fallback:
- POST /v1/chat/completions (OpenAI-compatible, so LangChain / LangGraph can use it as a
  normal ChatOpenAI endpoint):  Qwen (llama-server) -> OpenRouter
- POST /v1/decisions (typed questions, e.g. "which route does this message take?"):
  Decision Service (OpenDecider-nano) -> Jev on OpenRouter

A background task checks every provider's health every few seconds; a failed call to a
local model also falls through to OpenRouter. The provider that answered is returned in
the X-LLM-Provider header.

Run: uv run gateway-svc   (port 8003)
"""

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .. import settings
from ..openrouter import provider as openrouter

log = logging.getLogger("llm_gateway")


@dataclass
class Provider:
    name: str
    url: str
    model: str
    headers: dict[str, str] = field(default_factory=dict)
    health_url: str | None = None  # None: OpenRouter, checked through its key endpoint
    healthy: bool = False
    checked_at: float | None = None
    detail: str = "not checked yet"

    def set_health(self, healthy: bool, detail: str) -> None:
        self.healthy, self.detail, self.checked_at = healthy, detail, time.time()

    def report(self) -> dict:
        return {"healthy": self.healthy, "checked_at": self.checked_at, "detail": self.detail,
                "model": self.model}


# Order = priority.
CHAT = [
    Provider("qwen", f"{settings.QWEN_URL}/v1/chat/completions", settings.QWEN_MODEL_NAME,
             health_url=f"{settings.QWEN_URL}/health"),
    Provider(openrouter.NAME, openrouter.CHAT_URL, openrouter.MODEL, openrouter.HEADERS),
]
DECISIONS = [
    Provider("decision", f"{settings.DECISION_URL}/decide", settings.DECISION_MODEL_ID,
             health_url=f"{settings.DECISION_URL}/health"),
    Provider(openrouter.NAME, openrouter.DECISION_URL, openrouter.DECISION_MODEL, openrouter.HEADERS),
]


async def check_local(client: httpx.AsyncClient, p: Provider) -> None:
    try:
        r = await client.get(p.health_url, timeout=3)
        ok = r.status_code == 200
        detail = r.json().get("status", "ok") if ok else f"HTTP {r.status_code}"
    except (httpx.HTTPError, ValueError) as e:
        ok, detail = False, type(e).__name__
    p.set_health(ok, detail)


async def check_openrouter(client: httpx.AsyncClient) -> None:
    ok, detail = await openrouter.check_health(client)
    for p in (*CHAT, *DECISIONS):
        if p.name == openrouter.NAME:
            p.set_health(ok, detail)


async def health_loop(client: httpx.AsyncClient) -> None:
    local = [p for p in (*CHAT, *DECISIONS) if p.health_url]
    while True:
        try:
            await asyncio.gather(check_openrouter(client), *(check_local(client, p) for p in local))
        except Exception:
            log.exception("Health check round failed")  # never let the loop die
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


async def call_first_healthy(providers: list[Provider], payload: dict[str, Any]) -> JSONResponse:
    """Send the request to the first healthy provider; on failure, try the next one."""
    client: httpx.AsyncClient = app.state.client
    errors: dict[str, str] = {}
    for p in providers:
        if not p.healthy:
            continue
        try:
            r = await client.post(p.url, json={**payload, "model": p.model}, headers=p.headers)
            r.raise_for_status()
            return JSONResponse(r.json(), headers={"X-LLM-Provider": p.name})
        except (httpx.HTTPError, ValueError) as e:
            rejected = isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 400
            detail = e.response.text[:200] if isinstance(e, httpx.HTTPStatusError) else str(e)
            errors[p.name] = f"{type(e).__name__}: {detail}"
            log.warning("Provider %s failed: %s", p.name, errors[p.name])
            # A 400 means this request was bad, not that the local model is down.
            if p.health_url and not rejected:
                p.set_health(False, "call failed")
    raise HTTPException(503, {"message": "No provider could answer", "errors": errors})


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> JSONResponse:
    payload = await request.json()
    if payload.get("stream"):
        raise HTTPException(400, "Streaming is not supported yet")
    return await call_first_healthy(CHAT, payload)


class DecisionsRequest(BaseModel):
    state: str | dict | list  # what to decide about, e.g. the user's message
    # name -> {"type": "choice" | "score" | "noul", "instructions": ..., "criteria": ...}
    questions: dict[str, dict[str, Any]] = Field(min_length=1, max_length=20)


@app.post("/v1/decisions")
async def decisions(body: DecisionsRequest) -> JSONResponse:
    return await call_first_healthy(DECISIONS, body.model_dump())


def branch_health(providers: list[Provider]) -> dict:
    active = next((p.name for p in providers if p.healthy), None)
    return {"active_provider": active, "providers": {p.name: p.report() for p in providers}}


@app.get("/health")
async def health() -> dict:
    """The chat branch is at the top level, the decision branch under "decisions"."""
    chat, decision = branch_health(CHAT), branch_health(DECISIONS)
    ok = chat["active_provider"] and decision["active_provider"]
    return {"status": "ok" if ok else "degraded", **chat, "decisions": decision}


def run() -> None:
    import uvicorn

    uvicorn.run("models.llm_gateway.app:app", host="127.0.0.1", port=settings.GATEWAY_PORT)
