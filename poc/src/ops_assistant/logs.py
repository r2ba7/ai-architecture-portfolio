"""Saves what happened behind an answer (schema `logs`) and adds up its totals.

The Chat Service sends the trace with the answer; see chat/trace.py for its fields. The Backend
may only add log rows, never read them, so they can't reach a user.
"""

from typing import Any
from uuid import UUID

from psycopg import AsyncConnection
from psycopg.types.json import Jsonb

from .config import settings

LLM_FIELDS = (
    "prompt_id", "prompt_version", "prompt_fingerprint", "provider", "model", "input_tokens",
    "memory_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens",
    "ttft_ms",
)
STEP_COLUMNS = (
    "conversation_id", "turn", "step", "kind", "name", "started_ms", "duration_ms", "input",
    "output", "error", *LLM_FIELDS, "cost_usd",
)
BACKGROUND_COLUMNS = ("reason", "duration_ms", "error", "output", *LLM_FIELDS, "cost_usd")
PASSAGE_COLUMNS = (
    "conversation_id", "turn", "step", "node_id", "document_id", "version", "dense_rank",
    "bm25_rank", "fused_rank", "rerank_score", "kept", "cited",
)


def _insert(table: str, columns: tuple[str, ...]) -> str:
    return (f"INSERT INTO logs.{table} ({', '.join(columns)}) "
            f"VALUES ({', '.join(f'%({c})s' for c in columns)})")


def cost_usd(llm: dict[str, Any]) -> float:
    """What the call would cost if hosted. Qwen runs here, so this is an estimate."""
    price = settings.llm_prices.get(llm["provider"])
    if price is None:
        return 0.0
    cached = llm["cached_input_tokens"] or 0
    return (
        (llm["input_tokens"] - cached) * price.input + cached * price.cached_input
        + llm["output_tokens"] * price.output
    ) / 1_000_000


def totals(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """Of all LLM calls behind one answer."""
    calls = [s["llm"] for s in steps if s["llm"]]
    first_tokens = [c["ttft_ms"] for c in calls if c["ttft_ms"] is not None]
    local = [c["input_tokens"] + c["output_tokens"] for c in calls if c["provider"] == "qwen"]
    per_token = settings.kv_bytes_per_token
    return {
        "llm_calls": len(calls),
        **{name: sum(c.get(name) or 0 for c in calls) for name in (
            "input_tokens", "memory_tokens", "cached_input_tokens", "output_tokens",
            "reasoning_tokens")},
        "cost_usd": round(sum(cost_usd(c) for c in calls), 8),
        # Of one LLM call. The user sees the answer only once it is checked, after duration_ms.
        "ttft_ms_average": round(sum(first_tokens) / len(first_tokens)) if first_tokens else None,
        # The fullest the context window got. The KV cache holds exactly these tokens.
        "context_tokens_peak": max(local, default=0),
        # GPU memory of those tokens in the KV cache. None: Qwen's layout is not known here.
        "kv_cache_bytes_peak": max(local, default=0) * per_token if per_token else None,
        "context_window": settings.context_window,
    }


async def save(
    conn: AsyncConnection, conversation_id: UUID, turn: int, steps: list[dict[str, Any]]
) -> None:
    """In the transaction that saved the turn."""
    step_rows, passage_rows = [], []
    for number, step in enumerate(steps, start=1):
        key = {"conversation_id": conversation_id, "turn": turn, "step": number}
        llm = step["llm"] or {}
        step_rows.append({
            **key, **{k: step[k] for k in ("kind", "name", "started_ms", "duration_ms", "error")},
            "input": Jsonb(step["input"]), "output": Jsonb(step["output"]),
            **{k: llm.get(k) for k in LLM_FIELDS}, "cost_usd": cost_usd(llm) if llm else None,
        })
        passage_rows += [{**key, **p} for p in step["passages"]]
    async with conn.cursor() as cur:
        if step_rows:
            await cur.executemany(_insert("steps", STEP_COLUMNS), step_rows)
        if passage_rows:
            await cur.executemany(_insert("retrieved_passages", PASSAGE_COLUMNS), passage_rows)


async def save_background(conn: AsyncConnection, reason: str, calls: list[dict[str, Any]]) -> None:
    """LLM calls outside of a turn, with what the LLM gave back (e.g. a summary's new lines), so an
    empty or wrong summary can be looked into. The input texts are not kept."""
    async with conn.cursor() as cur:
        await cur.executemany(_insert("background_calls", BACKGROUND_COLUMNS), [
            {"reason": reason, "duration_ms": c["duration_ms"], "error": c["error"], "output": Jsonb(c["output"]),
             **{k: c["llm"].get(k) for k in LLM_FIELDS}, "cost_usd": cost_usd(c["llm"])}
            for c in calls])
