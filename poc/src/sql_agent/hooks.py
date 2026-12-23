"""Hook interface for observability (Langfuse, LangSmith, Prometheus, ...).

Subclass AgentHook, override what you need and pass it to SqlAgent(hooks=[...]).
LangChain callback handlers also work: pass them to SqlAgent.ask(callbacks=[...]).
"""

import logging
from typing import Any

from .schemas import AskIn, AskOut, LLMCallMetrics, Metrics, Step

log = logging.getLogger("sql_agent")


class AgentHook:
    """Base class: every method is optional. run_id identifies one question."""

    def on_start(self, run_id: str, request: AskIn) -> None: ...

    def on_llm_call(self, run_id: str, call: LLMCallMetrics) -> None: ...

    def on_tool_call(self, run_id: str, step: Step) -> None: ...

    def on_finish(self, run_id: str, result: AskOut) -> None: ...

    def on_error(self, run_id: str, error: Exception) -> None: ...


class LoggingHook(AgentHook):
    """Logs numbers only: no questions, SQL or data."""

    def on_llm_call(self, run_id: str, call: LLMCallMetrics) -> None:
        log.info(
            "%s %s via %s: in=%d (cached %s) out=%d %.1fs", run_id[:8], call.node, call.provider,
            call.input_tokens, call.cached_input_tokens, call.output_tokens, call.latency_s,
        )

    def on_finish(self, run_id: str, result: AskOut) -> None:
        m = result.metrics
        log.info(
            "%s %s validated=%s: %d LLM calls, %d in / %d out tokens, %.1fs", run_id[:8],
            result.status, result.validated, m.llm_calls, m.input_tokens, m.output_tokens,
            m.total_latency_s,
        )


def emit(hooks: list[AgentHook], event: str, *args: Any) -> None:
    """Call a hook method on every hook. A broken hook never breaks a question."""
    for hook in hooks:
        try:
            getattr(hook, event)(*args)
        except Exception:
            log.exception("Hook %s.%s failed", type(hook).__name__, event)


def total(calls: list[LLMCallMetrics], total_latency_s: float, timings: dict[str, float] | None = None) -> Metrics:
    latency = sum(c.latency_s for c in calls)
    output = sum(c.output_tokens for c in calls)
    reasoning = [c.reasoning_tokens for c in calls if c.reasoning_tokens is not None]
    return Metrics(
        llm_calls=len(calls),
        input_tokens=sum(c.input_tokens for c in calls),
        cached_input_tokens=sum(c.cached_input_tokens or 0 for c in calls),
        output_tokens=output,
        reasoning_tokens=sum(reasoning) if reasoning else None,
        llm_latency_s=round(latency, 3),
        tokens_per_second=round(output / latency, 1) if latency else None,
        total_latency_s=round(total_latency_s, 3),
        calls=calls,
        timings={k: round(v, 1) for k, v in (timings or {}).items()},
    )
