"""What the Backend tells Prometheus besides its requests (monitoring/metrics.py): the answers with
their LLM calls, and the use of this computer, measured each time Prometheus asks.

The numbers of one message are in PostgreSQL. These are totals over time, without texts or ids.
"""

import logging
from collections.abc import Iterator
from typing import Any

import psutil
import pynvml
from prometheus_client import REGISTRY, Counter, Histogram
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
LLM_CALLS = Counter("assistant_llm_calls", "LLM calls", ["prompt", "provider"])
LLM_SECONDS = Histogram("assistant_llm_seconds", "Of one LLM call", ["prompt"], buckets=SECONDS)
FIRST_TOKEN = Histogram("assistant_llm_first_token_seconds", "Time to first token of one LLM call",
                        ["provider"], buckets=SECONDS)
TOKENS = Counter("assistant_llm_tokens", "Cached is part of input, reasoning is part of output",
                 ["kind", "provider"])
CONTEXT = Histogram("assistant_llm_context_ratio", "How full one LLM call made Qwen's context window",
                    buckets=(0.25, 0.5, 0.75, 0.9, 0.95, 1))
FAILED_STEPS = Counter("assistant_failed_steps", "Steps with an error, also if the answer was still found",
                       ["step"])
COST = Counter("assistant_llm_cost_usd", "As if hosted", ["provider"])

# These start at 0, or Prometheus misses the first one: alerts look at them.
for _role in ("admin", "employee", "customer"):
    for _outcome in ("answered", "clarify", "not_found", "blocked", "small_talk", "refused", "failed"):
        ANSWERS.labels(_outcome, _role)
for _provider in ("qwen", "openrouter"):
    for _kind in TOKEN_KINDS:
        TOKENS.labels(_kind, _provider)


def count_answer(role: str, metadata: dict[str, Any], steps: list[dict[str, Any]]) -> None:
    ANSWERS.labels(metadata["outcome"], role).inc()
    places = sorted({p["place"] for p in metadata.get("parts", [])})
    ANSWER_SECONDS.labels(" + ".join(places) or "none").observe(metadata["duration_ms"] / 1000)
    count_llm_calls(steps)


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
            CONTEXT.observe((llm["input_tokens"] + llm["output_tokens"]) / settings.context_window)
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
