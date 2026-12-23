"""What the LLM Gateway and the Decision Gateway share: local first, OpenRouter as fallback.

Each gateway is its own service with its own ordered provider list. A background task checks
every provider's health every few seconds; a failed call to a local model also falls
through to the next provider. The provider that answered is returned in the X-LLM-Provider
header; X-LLM-Context-Exceeded says that the request was too long for the local model.
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import Counter, Gauge

from . import settings
from .openrouter import provider as openrouter

log = logging.getLogger("gateway")
# Model health over time: Prometheus asks every few seconds, Grafana keeps the history.
HEALTHY = Gauge("llm_provider_healthy", "1 if the provider passed its latest health check", ["provider"])
CALLS = Counter("llm_provider_calls", "Calls to a provider: ok, failed (provider broken) or rejected "
                "(the request was bad, e.g. too long)", ["provider", "result"])
UNANSWERED = Counter("llm_gateway_unanswered", "Requests no provider could answer")


def _for_provider(p: "Provider", body: dict[str, Any]) -> dict[str, Any]:
    """OpenRouter models ignore Qwen's thinking switch. Thinking off becomes minimal reasoning
    there (some models, like Gemini 3.8 Flash, can't turn it off fully); thinking on is left
    to the model."""
    if p.name != "openrouter":
        return body
    thinking = (body.get("chat_template_kwargs") or {}).get("enable_thinking", False)
    return body if thinking or "reasoning" in body else {**body, "reasoning": {"effort": "minimal"}}


@dataclass
class Provider:
    name: str
    url: str
    model: str
    headers: dict[str, str] = field(default_factory=dict)
    health_url: str | None = None  # None: OpenRouter, checked through its key endpoint
    # Adds what the provider doesn't report to its answer. Not for streams.
    complete: Callable[[httpx.AsyncClient, dict[str, Any]], Awaitable[None]] | None = None
    # Finds what the provider's own health page doesn't show. Gets whether that page was ok.
    problem: Callable[[bool], str | None] | None = None
    healthy: bool = False
    checked_at: float | None = None
    detail: str = "not checked yet"

    def set_health(self, healthy: bool, detail: str) -> None:
        self.healthy, self.detail, self.checked_at = healthy, detail, time.time()
        HEALTHY.labels(self.name).set(int(healthy))

    def report(self) -> dict:
        return {"healthy": self.healthy, "checked_at": self.checked_at, "detail": self.detail,
                "model": self.model}


class Gateway:
    def __init__(self, providers: list[Provider]) -> None:
        self.providers = providers  # order = priority
        self.client: httpx.AsyncClient | None = None  # open while the service runs

    @asynccontextmanager
    async def lifespan(self, app: FastAPI):
        self.client = httpx.AsyncClient(timeout=settings.GATEWAY_TIMEOUT_S)
        task = asyncio.create_task(self._health_loop())
        yield
        task.cancel()
        await self.client.aclose()

    async def _check(self, p: Provider) -> None:
        if p.health_url is None:
            p.set_health(*await openrouter.check_health(self.client))
            return
        try:
            r = await self.client.get(p.health_url, timeout=3)
            ok = r.status_code == 200
            detail = r.json().get("status", "ok") if ok else f"HTTP {r.status_code}"
        except (httpx.HTTPError, ValueError) as e:
            ok, detail = False, type(e).__name__
        if p.problem and (problem := await asyncio.to_thread(p.problem, ok)):
            ok, detail = False, problem
        p.set_health(ok, detail)

    async def _health_loop(self) -> None:
        while True:
            try:
                await asyncio.gather(*(self._check(p) for p in self.providers))
            except Exception:
                log.exception("Health check round failed")  # never let the loop die
            await asyncio.sleep(settings.GATEWAY_HEALTH_INTERVAL_S)

    async def call(self, payload: dict[str, Any], only: str | None = None) -> Response:
        """Send the request to the first healthy provider; on failure, try the next one.
        only: the name of the one provider to try, for a step that has its own model.

        With "stream": true the provider's events are passed on as they arrive. Once the first
        one is out there is no way back, so a provider can only be replaced before that.
        """
        if only and only not in {p.name for p in self.providers}:
            raise HTTPException(400, f"No provider called {only}")
        errors: dict[str, str] = {}
        too_long = False  # for the local model's context window
        for p in self.providers:
            if only and p.name != only:
                continue
            if not p.healthy:
                continue
            body = _for_provider(p, {**payload, "model": p.model})
            try:
                if payload.get("stream"):
                    stream = await self._open_stream(p, body)
                    CALLS.labels(p.name, "ok").inc()
                    return stream
                r = await self.client.post(p.url, json=body, headers=p.headers)
                r.raise_for_status()
                answer = r.json()
                if p.complete:
                    try:
                        await p.complete(self.client, answer)
                    except (httpx.HTTPError, KeyError, ValueError) as e:
                        log.warning("The answer of %s is incomplete: %s", p.name, type(e).__name__)
                CALLS.labels(p.name, "ok").inc()
                return JSONResponse(answer, headers={
                    "X-LLM-Provider": p.name, **({"X-LLM-Context-Exceeded": "1"} if too_long else {})})
            except (httpx.HTTPError, ValueError) as e:
                # A tool call that was cut off at max_tokens is a 500 in llama.cpp.
                rejected = isinstance(e, httpx.HTTPStatusError) and (
                    e.response.status_code == 400 or "Failed to parse tool call" in e.response.text)
                detail = e.response.text[:200] if isinstance(e, httpx.HTTPStatusError) else str(e)
                errors[p.name] = f"{type(e).__name__}: {detail}"
                too_long = too_long or "exceed_context_size" in detail
                # Without the detail: it can quote what the model wrote.
                code = f" {e.response.status_code}" if isinstance(e, httpx.HTTPStatusError) else ""
                log.warning("Provider %s failed: %s%s", p.name, type(e).__name__, code)
                CALLS.labels(p.name, "rejected" if rejected else "failed").inc()
                # This request was bad, not that the local model is down.
                if p.health_url and not rejected:
                    p.set_health(False, "call failed")
        UNANSWERED.inc()
        raise HTTPException(503, {"message": "No provider could answer", "errors": errors})

    async def _open_stream(self, p: Provider, body: dict[str, Any]) -> StreamingResponse:
        request = self.client.build_request("POST", p.url, json=body, headers=p.headers)
        r = await self.client.send(request, stream=True)
        try:
            if r.is_error:
                await r.aread()  # the error text is needed for the log
                r.raise_for_status()
            chunks = r.aiter_bytes()
            first = await anext(chunks, b"")  # wait for it here, while failing over is possible
        except BaseException:
            await r.aclose()
            raise

        async def relay() -> AsyncIterator[bytes]:
            try:
                yield first
                async for chunk in chunks:
                    yield chunk
            finally:  # also when the caller hangs up: the provider stops generating
                await r.aclose()

        return StreamingResponse(
            relay(), media_type="text/event-stream", headers={"X-LLM-Provider": p.name}
        )

    def health(self) -> dict:
        active = next((p.name for p in self.providers if p.healthy), None)
        return {
            "status": "ok" if active else "degraded",
            "active_provider": active,
            "providers": {p.name: p.report() for p in self.providers},
        }
