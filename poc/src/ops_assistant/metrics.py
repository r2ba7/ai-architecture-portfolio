"""What the Backend tells Prometheus besides its requests (monitoring/metrics.py): the answers with
their LLM calls, and the use of this computer, measured each time Prometheus asks.

The numbers of one message are in PostgreSQL. These are totals over time, without texts or ids.
"""

import logging
from collections.abc import Iterator
from typing import Any

import psutil
import pynvml
from prometheus_client import REGISTRY, Counter, Gauge, Histogram
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector

from monitoring.metrics import SECONDS

from .config import settings
from .logs import cost_usd

log = logging.getLogger("uvicorn.error")
TOKEN_KINDS = ("input", "cached_input", "memory", "output", "reasoning")

ANSWERS = Counter("assistant_answers", "Answers given", ["outcome", "role"])
ANSWER_SECONDS = Histogram("assistant_answer_seconds", "From the question to the checked answer",
                           ["places"], buckets=SECONDS)
# Hop by hop: the steps of one hop in one message, added up (a hop can run once per part).
HOP_SECONDS = Histogram("assistant_hop_seconds", "Time of one hop in one message", ["hop"], buckets=SECONDS)
HOP_BUDGET = Gauge("assistant_hop_budget_seconds", "What the slowest 5% may take (config.HOP_BUDGETS_S)", ["hop"])
ANSWER_BUDGET = Gauge("assistant_answer_budget_seconds", "What the slowest 5% of answers may take")
DOCUMENT_SEARCHES = {"question", "rewritten"}
LLM_CALLS = Counter("assistant_llm_calls", "LLM calls", ["prompt", "provider"])
LLM_SECONDS = Histogram("assistant_llm_seconds", "Of one LLM call", ["prompt"], buckets=SECONDS)
FIRST_TOKEN = Histogram("assistant_llm_first_token_seconds", "Time to first token of one LLM call",
                        ["provider"], buckets=SECONDS)
TOKENS = Counter("assistant_llm_tokens", "Cached is part of input, reasoning is part of output",
                 ["kind", "provider"])
MIB = 2 ** 20
KV_CACHE = Histogram("assistant_llm_kv_cache_bytes", "Qwen's KV cache used by one LLM call (its tokens x bytes per token)",
                     buckets=tuple(m * MIB for m in (8, 16, 32, 64, 96, 128, 192, 256)))
CONTEXT = Histogram("assistant_llm_context_ratio", "How full one LLM call made Qwen's context window",
                    buckets=(0.25, 0.5, 0.75, 0.9, 0.95, 1))
FAILED_STEPS = Counter("assistant_failed_steps", "Steps with an error, also if the answer was still found",
                       ["step"])
COST = Counter("assistant_llm_cost_usd", "As if hosted", ["provider"])
# The input agent (chat/input_agent.py), from its "check" step.
INPUT_RUNS = Counter("assistant_input_agent_runs", "How a run of the input agent ended", ["end"])
INPUT_PARTS = Counter("assistant_input_agent_parts", "Parts of messages, by what the agent did with them",
                      ["action"])
INPUT_CALLS = Histogram("assistant_input_agent_calls", "LLM calls of one run of the input agent",
                        buckets=(1, 2, 3, 4, 5, 6))
INPUT_TURNED_DOWN = Counter("assistant_input_agent_turned_down", "Tool calls turned down by the checks",
                            ["tool"])
MEMORY_FETCHES = Counter("assistant_memory_fetches", "fetch_memories calls", ["found"])
USER_FACTS = Counter("assistant_user_facts", "Changes to users' facts: new, replaced, or failed (no valid answer)",
                     ["change"])
# Safeguards on the way out (chat/document_agent.py): numbers the sources don't have, and the
# verify call. "skipped": not verified, because the numbers were already wrong.
OUTPUT_CHECKS = Counter("assistant_output_checks", "Checks of document answers before they are given",
                        ["check", "result"])
# Compaction (memory.py): while the user waits, the older turns go into the conversation's summary.
COMPACTIONS = Counter("assistant_compactions", "done, no_summary (the turns were sent as they are) or failed",
                      ["result"])
COMPACTION_SECONDS = Histogram("assistant_compaction_seconds", "Of one compaction, facts included",
                               buckets=SECONDS)
COMPACTED_TOKENS = Counter("assistant_compacted_tokens", "Estimated tokens of the turns put into summaries")
# Similar questions (chat/similar.py), per part: none found, different (found but not alike enough),
# used (its answer or query was built on) or fell_back (tried, then answered the normal way).
SIMILAR = Counter("assistant_similar_questions", "What a part got from earlier answered questions",
                  ["place", "result"])
# The SQL agent (sql_agent/), from the parts and queries it reports. "approved": the code checks
# confirmed the answer.
SQL_PARTS = Counter("assistant_sql_parts", "Parts answered by the SQL agent", ["status", "verdict"])
SQL_QUERIES = Counter("assistant_sql_queries", "Queries it tried", ["result"])
# Several answers as one reply (chat/combine.py). All but "combined" are given under headings.
COMBINED = Counter("assistant_combined_replies", "How several answers became one reply", ["result"])
INPUT_ENDS = ("finished", "not_finished", "router")
INPUT_ACTIONS = ("database", "documents", "reply", "ask", "discard")
NO_MEMORIES = "Nothing found in the user's conversations."

# These start at 0, or Prometheus misses the first one: alerts look at them.
for _role in ("admin", "employee", "customer"):
    for _outcome in ("answered", "clarify", "not_found", "blocked", "small_talk", "refused", "failed"):
        ANSWERS.labels(_outcome, _role)
for _end in INPUT_ENDS:
    INPUT_RUNS.labels(_end)
for _action in INPUT_ACTIONS:
    INPUT_PARTS.labels(_action)
for _hop, _budget in settings.hop_budgets_s.items():
    HOP_BUDGET.labels(_hop).set(_budget)
    HOP_SECONDS.labels(_hop)
ANSWER_BUDGET.set(settings.answer_budget_s)
for _check, _results in (("numbers", ("ok", "problem")),
                         ("verify", ("confirmed", "not_confirmed", "skipped", "failed"))):
    for _result in _results:
        OUTPUT_CHECKS.labels(_check, _result)
for _result in ("done", "no_summary", "failed"):
    COMPACTIONS.labels(_result)
for _place in ("documents", "database"):
    for _result in ("none", "different", "used", "fell_back"):
        SIMILAR.labels(_place, _result)
for _status in ("answered", "refused", "unanswerable", "failed"):
    for _verdict in ("approved", "no_verdict"):
        SQL_PARTS.labels(_status, _verdict)
for _result in ("ok", "error"):
    SQL_QUERIES.labels(_result)
for _result in ("combined", "long", "unavailable", "rejected"):
    COMBINED.labels(_result)
for _provider in ("qwen", "openrouter"):
    for _kind in TOKEN_KINDS:
        TOKENS.labels(_kind, _provider)


def count_answer(role: str, metadata: dict[str, Any], steps: list[dict[str, Any]]) -> None:
    ANSWERS.labels(metadata["outcome"], role).inc()
    places = sorted({p["place"] for p in metadata.get("parts", [])})
    ANSWER_SECONDS.labels(" + ".join(places) or "none").observe(metadata["duration_ms"] / 1000)
    count_llm_calls(steps)
    count_hops(steps)
    count_input_agent(steps)
    count_output_checks(steps)
    count_similar(metadata.get("parts", []))
    count_sql(steps)
    count_combined(steps)


def hop_of(step: dict[str, Any]) -> str | None:
    """None: not a hop of its own (checks, and the SQL agent's calls and queries, which are in its parts)."""
    kind, name = step["kind"], step["name"]
    if kind == "sql_part":
        return "sql_agent"
    if kind == "search" and name in DOCUMENT_SEARCHES:
        return "document_search"
    if kind in ("guard", "route", "search") or (kind == "llm" and not name.startswith("sql_")):
        return name
    return None


def count_hops(steps: list[dict[str, Any]]) -> None:
    hops: dict[str, int] = {}
    for step in steps:
        if hop := hop_of(step):
            hops[hop] = hops.get(hop, 0) + step["duration_ms"]
    for hop, ms in hops.items():
        HOP_SECONDS.labels(hop).observe(ms / 1000)


def count_similar(parts: list[dict[str, Any]]) -> None:
    for part in parts:
        if part.get("place") not in ("documents", "database"):
            continue
        if part.get("shortcut"):
            result = part["shortcut"]
        else:
            result = "different" if part.get("reuse") == "different" else "none"
        SIMILAR.labels(part["place"], result).inc()


def count_sql(steps: list[dict[str, Any]]) -> None:
    for step in steps:
        if step["kind"] == "sql_part":
            SQL_PARTS.labels(step["output"].get("status", "failed"), step["output"].get("verdict", "no_verdict")).inc()
        elif step["kind"] == "sql_query":
            SQL_QUERIES.labels("error" if step["error"] else "ok").inc()


def count_combined(steps: list[dict[str, Any]]) -> None:
    for step in steps:
        if step["kind"] == "combine" and (result := step["output"].get("result")):
            COMBINED.labels(result).inc()


def count_output_checks(steps: list[dict[str, Any]]) -> None:
    """Per document part: the numbers check, then the verify call, which is skipped when the numbers
    were wrong (the answer is then given as not confirmed without asking)."""
    for step in steps:
        if step["name"] == "quotes_and_numbers":
            problem = bool(step["output"].get("problem"))
            OUTPUT_CHECKS.labels("numbers", "problem" if problem else "ok").inc()
            if problem:
                OUTPUT_CHECKS.labels("verify", "skipped").inc()
        elif step["name"] == "verify_answer" and step["kind"] == "llm":
            out = step["output"]
            if step["error"] or "verdict" not in out:
                result = "failed"
            else:
                ok = out["verdict"] == "ok" and all(s.get("supported") for s in out.get("statements", []))
                result = "confirmed" if ok else "not_confirmed"
            OUTPUT_CHECKS.labels("verify", result).inc()


def count_input_agent(steps: list[dict[str, Any]]) -> None:
    for step in steps:
        if step["kind"] != "check" or step["name"] != "input_agent" or not (out := step["output"]):
            continue
        handled = out.get("handled", [])
        INPUT_RUNS.labels("finished" if out.get("finished") else "not_finished" if handled else "router").inc()
        INPUT_CALLS.observe(out.get("calls", 0))
        for h in handled:
            INPUT_PARTS.labels(h["action"]).inc()
        for r in out.get("results", []):
            if not r["accepted"]:
                INPUT_TURNED_DOWN.labels(r["tool"]).inc()
            if r["tool"] == "fetch_memories":
                MEMORY_FETCHES.labels("no" if r["said"] == NO_MEMORIES else "yes").inc()


def count_llm_calls(steps: list[dict[str, Any]]) -> None:
    for step in steps:
        if step["error"]:
            FAILED_STEPS.labels(step["name"]).inc()
        if not (llm := step["llm"]):
            continue
        provider = llm["provider"]
        LLM_CALLS.labels(llm["prompt_id"], provider).inc()
        LLM_SECONDS.labels(llm["prompt_id"]).observe(step["duration_ms"] / 1000)
        if llm["ttft_ms"] is not None:
            FIRST_TOKEN.labels(provider).observe(llm["ttft_ms"] / 1000)
        if provider == "qwen":
            tokens = llm["input_tokens"] + llm["output_tokens"]
            CONTEXT.observe(tokens / settings.context_window)
            if per_token := settings.kv_bytes_per_token:
                KV_CACHE.observe(tokens * per_token)
        for kind in TOKEN_KINDS:
            TOKENS.labels(kind, provider).inc(llm.get(f"{kind}_tokens") or 0)
        COST.labels(provider).inc(cost_usd(llm))


class Computer(Collector):
    """GPU, RAM and CPU of the whole computer. The PoC runs on one."""

    def __init__(self) -> None:
        psutil.cpu_percent()  # the first call only starts the measurement
        self._gpu_works = True  # warn once when it stops, not at every measurement

    def collect(self) -> Iterator[GaugeMetricFamily]:
        memory = psutil.virtual_memory()
        yield _gauge("computer_cpu_ratio", "CPU use since the last measurement", psutil.cpu_percent() / 100)
        yield _gauge("computer_ram_used_bytes", "RAM in use", memory.used)
        yield _gauge("computer_ram_total_bytes", "RAM", memory.total)
        try:
            # Opened every time: a laptop can switch its graphics card off and on again.
            pynvml.nvmlInit()
            try:
                gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
                gpu_memory = pynvml.nvmlDeviceGetMemoryInfo(gpu)
                use = pynvml.nvmlDeviceGetUtilizationRates(gpu).gpu
            finally:
                pynvml.nvmlShutdown()
        except pynvml.NVMLError as e:
            if self._gpu_works:
                log.warning("No GPU measurements: %s", e)
            self._gpu_works = False
            return
        self._gpu_works = True
        yield _gauge("computer_gpu_ratio", "GPU use", use / 100)
        yield _gauge("computer_gpu_memory_used_bytes", "GPU memory in use", gpu_memory.used)
        yield _gauge("computer_gpu_memory_total_bytes", "GPU memory", gpu_memory.total)


def _gauge(name: str, description: str, value: float) -> GaugeMetricFamily:
    return GaugeMetricFamily(name, description, value=value)


_computer: Computer | None = None


def measure_computer() -> None:
    """Once per process."""
    global _computer
    if _computer is None:
        _computer = Computer()
        REGISTRY.register(_computer)
