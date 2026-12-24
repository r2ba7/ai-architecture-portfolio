"""Sends one trace per answer to Langfuse (cloud), over OpenTelemetry.

Only numbers, names and random IDs leave this computer: no questions, answers, passages, SQL or
usernames. The texts are in PostgreSQL, under the same conversation_id and turn.

Sending happens in the background and never delays or breaks an answer. Without LANGFUSE_* keys
nothing is sent.
"""

import base64
import hashlib
import json
import logging
from contextvars import ContextVar
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import httpx
from opentelemetry import trace as otel
from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.id_generator import RandomIdGenerator

from .config import settings
from .logs import cost_usd

log = logging.getLogger("uvicorn.error")

OBSERVATION_TYPES = {
    "guard": "guardrail", "route": "generation", "search": "retriever", "llm": "generation",
    "check": "evaluator", "sql_part": "agent", "sql_query": "tool", "combine": "chain",
}
_next_trace_id: ContextVar[int] = ContextVar("next_trace_id")


def trace_id(conversation_id: UUID, turn: int) -> str:
    """Always the same for a turn, so a later thumbs up finds its trace."""
    return hashlib.sha256(f"{conversation_id}:{turn}".encode()).hexdigest()[:32]


class _TurnIds(RandomIdGenerator):
    def generate_trace_id(self) -> int:
        return _next_trace_id.get()


def _ns(moment: datetime) -> int:
    return int(moment.timestamp() * 1_000_000) * 1000


def _usage(llm: dict[str, Any]) -> dict[str, int]:
    """Langfuse adds the kinds up, so cached and reasoning tokens are taken out of the rest."""
    cached, reasoning = llm["cached_input_tokens"] or 0, llm["reasoning_tokens"] or 0
    return {
        "input": llm["input_tokens"] - cached, "input_cached_tokens": cached,
        "output": llm["output_tokens"] - reasoning, "output_reasoning_tokens": reasoning,
        "total": llm["input_tokens"] + llm["output_tokens"],
    }


def _numbers(step: dict[str, Any]) -> dict[str, Any]:
    """The few details of a step that say nothing about its content."""
    output = step["output"]
    if step["kind"] == "llm":
        return {}
    if step["name"] == "similar_question":
        return {k: output[k] for k in ("matched", "similarity") if k in output}
    if step["kind"] == "search":
        passages = step["passages"]
        return {"found": len(passages), "kept": sum(p["kept"] for p in passages),
                "cited": sum(p["cited"] for p in passages)}
    names = {"guard": ("safe", "score"), "route": ("route", "probability", "provider"),
             "sql_part": ("status", "answered_by", "verdict"), "sql_query": ("row_count",)}
    return {k: output[k] for k in names.get(step["kind"], ()) if k in output}


def _prompt(llm: dict[str, Any]) -> dict[str, Any]:
    """Which prompt it was, and where its input went. The text of the version is in MLflow."""
    return {
        "prompt_id": llm["prompt_id"], "prompt_version": llm.get("prompt_version"),
        "prompt_fingerprint": llm["prompt_fingerprint"],
        **{k: llm.get(k) for k in (
            "input_tokens", "memory_tokens", "cached_input_tokens", "output_tokens",
            "reasoning_tokens", "ttft_ms")},
    }


def _versions(used: dict[str, Any]) -> dict[str, Any]:
    """Version numbers as in MLflow, or the fingerprint of one it doesn't know."""
    numbers = {name: f"v{v['version']}" if v["version"] else v["fingerprint"]
               for name, v in used.items() if isinstance(v, dict)}
    return {"commit": used["commit"], **numbers}


class Langfuse:
    def __init__(self) -> None:
        self._provider: TracerProvider | None = None
        self._http: httpx.AsyncClient | None = None

    def start(self) -> None:
        if not settings.langfuse_enabled:
            log.warning("No LANGFUSE_* keys: traces are only saved in PostgreSQL")
            return
        keys = f"{settings.langfuse_public_key}:{settings.langfuse_secret_key}"
        self._provider = TracerProvider(id_generator=_TurnIds())
        self._provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(
            endpoint=f"{settings.langfuse_base_url}/api/public/otel/v1/traces",
            headers={"Authorization": f"Basic {base64.b64encode(keys.encode()).decode()}"})))
        self._http = httpx.AsyncClient(
            base_url=settings.langfuse_base_url, timeout=10,
            auth=(settings.langfuse_public_key, settings.langfuse_secret_key))

    async def stop(self) -> None:
        if self._provider:
            self._provider.shutdown()  # sends what is left
            self._provider = None
        if self._http:
            await self._http.aclose()
            self._http = None

    def send_turn(
        self, conversation_id: UUID, turn: int, role: str, metadata: dict[str, Any],
        trace: dict[str, Any],
    ) -> None:
        """Never raises."""
        if not self._provider:
            return
        try:
            self._send(conversation_id, turn, role, metadata, trace)
        except Exception:
            log.exception("A turn could not be sent to Langfuse")

    def _send(
        self, conversation_id: UUID, turn: int, role: str, metadata: dict[str, Any],
        trace: dict[str, Any],
    ) -> None:
        details = {
            "role": role, "turn": turn, "guard_score": metadata.get("guard_score"),
            **metadata["totals"], **_versions(metadata["versions"]),
        }
        _next_trace_id.set(int(trace_id(conversation_id, turn), 16))
        # Langfuse looks these up on every step, not only on the first.
        shared = {
            "langfuse.trace.name": "chat",
            "session.id": str(conversation_id),
            "langfuse.trace.tags": [metadata["outcome"], *dict.fromkeys(
                part["place"] for part in metadata.get("parts", []))],
        }
        self._send_steps("chat", trace["started_at"], trace["steps"], metadata["duration_ms"],
                         shared, details)

    def send_background(self, reason: str, steps: list[dict[str, Any]], started_at: str) -> None:
        """LLM calls that are not part of an answer, as a trace of their own. Never raises."""
        if not self._provider:
            return
        try:
            _next_trace_id.set(uuid4().int)
            shared = {"langfuse.trace.name": reason, "langfuse.trace.tags": ["background"]}
            duration_ms = max(s["started_ms"] + s["duration_ms"] for s in steps)
            self._send_steps(reason, started_at, steps, duration_ms, shared, {})
        except Exception:
            log.exception("A background call could not be sent to Langfuse")

    def _send_steps(
        self, name: str, started_at: str, steps: list[dict[str, Any]], duration_ms: int,
        shared: dict[str, Any], details: dict[str, Any],
    ) -> None:
        """One span, and inside it one for each step."""
        tracer = self._provider.get_tracer("ops_assistant")
        start = datetime.fromisoformat(started_at)

        def at(ms: int) -> int:
            return _ns(start + timedelta(milliseconds=ms))

        root = tracer.start_span(name, context=Context(), start_time=at(0), attributes={
            **shared, "langfuse.observation.type": "chain",
            **{f"langfuse.observation.metadata.{k}": v for k, v in details.items() if v is not None},
        })
        inside = otel.set_span_in_context(root, Context())
        for step in steps:
            attributes: dict[str, Any] = {
                **shared, "langfuse.observation.type": OBSERVATION_TYPES[step["kind"]],
                **{f"langfuse.observation.metadata.{k}": v
                   for k, v in {**_numbers(step), **(_prompt(step["llm"]) if step["llm"] else {})}.items()
                   if v is not None},
            }
            if step["error"]:  # the message may quote data, so only that there was one
                attributes["langfuse.observation.level"] = "ERROR"
            if llm := step["llm"]:
                version = llm.get("prompt_version")
                attributes["langfuse.version"] = (
                    f"{llm['prompt_id']} v{version}" if version
                    else f"{llm['prompt_id']} {llm['prompt_fingerprint']}")
                attributes |= {
                    "langfuse.observation.model.name": llm["model"],
                    "langfuse.observation.usage_details": json.dumps(_usage(llm)),
                    "langfuse.observation.cost_details": json.dumps({"total": cost_usd(llm)}),
                }
                if llm["ttft_ms"] is not None:
                    first = start + timedelta(milliseconds=step["started_ms"] + llm["ttft_ms"])
                    attributes["langfuse.observation.completion_start_time"] = json.dumps(
                        first.isoformat())
            span = tracer.start_span(
                step["name"], context=inside, start_time=at(step["started_ms"]), attributes=attributes)
            span.end(at(step["started_ms"] + step["duration_ms"]))
        root.end(at(duration_ms))

    async def send_feedback(self, conversation_id: UUID, turn: int, up: bool) -> None:
        await self.send_score("thumbs", conversation_id, turn, up)

    async def send_score(self, name: str, conversation_id: UUID, turn: int, value: bool) -> None:
        """thumbs, or the judge's verdict. Never raises. Sending it again replaces the earlier one."""
        if not self._http:
            return
        trace = trace_id(conversation_id, turn)
        try:
            r = await self._http.post("/api/public/scores", json={
                "id": f"{name}-{trace}", "traceId": trace, "name": name,
                "value": int(value), "dataType": "BOOLEAN"})
            r.raise_for_status()
        except httpx.HTTPError as e:
            log.warning("The score %s could not be sent to Langfuse: %s", name, type(e).__name__)


langfuse = Langfuse()
