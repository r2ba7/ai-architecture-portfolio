"""Qwen's cache for Prometheus, measured each time Prometheus asks the LLM Gateway.

The layout comes from the GGUF header (layout.py); the context size and the number of slots
(sequences llama-server works on at the same time) from llama-server's GET /props, so they are
right whatever it was started with. How full the KV cache is per LLM call is measured by the
Backend (assistant_llm_kv_cache_bytes).
"""

import logging
import time
from collections.abc import Iterator

import httpx
from prometheus_client import REGISTRY
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector

from .. import settings
from .layout import cache_layout

log = logging.getLogger("gateway")
PROPS_EVERY_S = 60  # they only change when llama-server is started again


class QwenCache(Collector):
    def __init__(self) -> None:
        self._props: tuple[int, int] | None = None  # context size, slots
        self._asked_at = float("-inf")
        self._said = False  # say once that something is missing, not every 5 seconds

    def _context_and_slots(self) -> tuple[int, int] | None:
        if time.monotonic() - self._asked_at > PROPS_EVERY_S:
            self._asked_at = time.monotonic()
            try:
                props = httpx.get(f"{settings.QWEN_URL}/props", timeout=2).raise_for_status().json()
                self._props = (int(props["default_generation_settings"]["n_ctx"]), int(props["total_slots"]))
            except (httpx.HTTPError, KeyError, TypeError, ValueError):
                self._props = None  # Qwen is down: no numbers rather than old ones
        return self._props

    def collect(self) -> Iterator[GaugeMetricFamily]:
        try:
            layout = cache_layout(settings.QWEN_GGUF_PATH)
        except (OSError, ValueError) as e:
            if not self._said:
                log.warning("No numbers on Qwen's cache: %s", e)
                self._said = True
            return
        yield GaugeMetricFamily("qwen_kv_cache_bytes_per_token", "K and V of one token in all attention layers",
                                value=layout.kv_bytes_per_token)
        if (props := self._context_and_slots()) is None:
            return
        context, slots = props
        yield GaugeMetricFamily("qwen_context_tokens", "Context window of llama-server, all slots together",
                                value=context)
        yield GaugeMetricFamily("qwen_slots", "Sequences llama-server works on at the same time", value=slots)
        yield GaugeMetricFamily("qwen_kv_cache_bytes", "GPU memory kept for the KV cache (full context)",
                                value=context * layout.kv_bytes_per_token)
        yield GaugeMetricFamily("qwen_recurrent_state_bytes", "GPU memory of the linear-attention states, all slots",
                                value=slots * layout.state_bytes_per_sequence)


_registered = False


def measure_qwen_cache() -> None:
    """Once per process."""
    global _registered
    if not _registered:
        REGISTRY.register(QwenCache())
        _registered = True
