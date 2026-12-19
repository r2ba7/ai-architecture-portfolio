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
from uuid import UUID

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
    "guard": "guardrail", "route": "span", "search": "retriever", "llm": "generation",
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
    if step["name"] == "similar_question":
        return {k: output[k] for k in ("matched", "similarity") if k in output}
    if step["kind"] == "search":
        passages = step["passages"]
        return {"found": len(passages), "kept": sum(p["kept"] for p in passages),
                "cited": sum(p["cited"] for p in passages)}
    names = {"guard": ("safe", "score"), "route": ("route", "probability", "provider"),
             "sql_part": ("status", "answered_by", "verdict"), "sql_query": ("row_count",)}
    return {k: output[k] for k in names.get(step["kind"], ()) if k in output}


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
        tracer = self._provider.get_tracer("ops_assistant")
        start = datetime.fromisoformat(trace["started_at"])

        def at(ms: int) -> int:
            return _ns(start + timedelta(milliseconds=ms))

        details = {
            "role": role, "turn": turn, "guard_score": metadata.get("guard_score"),
            **metadata["totals"], **{f"peak_{k}": v for k, v in metadata["peak"].items()},
            "commit": trace["versions"]["commit"], "settings": trace["versions"]["settings"],
        }
        _next_trace_id.set(int(trace_id(conversation_id, turn), 16))
        # Langfuse looks these up on every step, not only on the first.
        shared = {
            "langfuse.trace.name": "chat",
            "session.id": str(conversation_id),
            "langfuse.version": trace["versions"]["prompts"],
            "langfuse.trace.tags": [metadata["outcome"], *dict.fromkeys(
                part["place"] for part in metadata.get("parts", []))],
        }
        root = tracer.start_span("chat", context=Context(), start_time=at(0), attributes={
            **shared, "langfuse.observation.type": "chain",
            **{f"langfuse.observation.metadata.{k}": v for k, v in details.items() if v is not None},
        })
        inside = otel.set_span_in_context(root, Context())
        for step in trace["steps"]:
            attributes: dict[str, Any] = {
                **shared, "langfuse.observation.type": OBSERVATION_TYPES[step["kind"]],
                **{f"langfuse.observation.metadata.{k}": v
                   for k, v in _numbers(step).items() if v is not None},
            }
            if step["error"]:  # the message may quote data, so only that there was one
                attributes["langfuse.observation.level"] = "ERROR"
            if llm := step["llm"]:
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
        root.end(at(metadata["duration_ms"]))

    async def send_feedback(self, conversation_id: UUID, turn: int, up: bool) -> None:
        """Never raises. Sending it again replaces the earlier one."""
        if not self._http:
            return
        trace = trace_id(conversation_id, turn)
        try:
            r = await self._http.post("/api/public/scores", json={
                "id": f"thumbs-{trace}", "traceId": trace, "name": "thumbs",
                "value": int(up), "dataType": "BOOLEAN"})
            r.raise_for_status()
        except httpx.HTTPError as e:
            log.warning("Feedback could not be sent to Langfuse: %s", type(e).__name__)


langfuse = Langfuse()
