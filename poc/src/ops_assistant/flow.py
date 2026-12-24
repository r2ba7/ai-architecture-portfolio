"""The lines the Backend adds to the track of a message (monitoring/track.py): received, answered and
saved. The stages in between are written by the Chat Service and the SQL agent."""

from typing import Any
from uuid import UUID

from monitoring.track import track

CONTEXT_ALMOST_FULL = 75  # percent


def received(role: str, message: str, conversation_id: UUID | None) -> None:
    where = "in a conversation" if conversation_id else "starts a conversation"
    track("message received", "INFO", f"{role}, {len(message)} characters, {where}",
          role=role, characters=len(message))


def left() -> None:
    track("answer", "WARNING", "the user left before it was ready")


def answered(conversation_id: UUID, role: str, metadata: dict[str, Any],
             steps: list[dict[str, Any]], problem: str | None) -> None:
    """problem: what the user was told instead of an answer. One of our own texts."""
    totals, outcome = metadata["totals"], metadata["outcome"]
    seconds = round(metadata["duration_ms"] / 1000, 1)
    percent = round(100 * totals["context_tokens_peak"] / totals["context_window"])
    calls = [s["llm"] for s in steps if s["llm"]]
    fallback = any(c["provider"] != "qwen" for c in calls)
    exceeded = percent >= 100 or any(c.get("context_exceeded") for c in calls)
    tokens = totals["input_tokens"] + totals["output_tokens"]
    text = f"{outcome} in {seconds} s, {tokens:,} tokens, context window {percent}% full"
    if (kv := totals.get("kv_cache_bytes_peak")) is not None:
        text += f", KV cache {kv / 2 ** 20:.0f} MiB"
    if problem:
        text += f": {problem}"
    if exceeded:
        text += "; the context window was exceeded"
    if fallback:
        text += "; the backup model was used"
    if exceeded or outcome == "failed":
        level = "ERROR"
    else:
        level = "WARNING" if fallback or percent > CONTEXT_ALMOST_FULL else "INFO"
    track(
        "answer", level, text, conversation_id=str(conversation_id), role=role, outcome=outcome,
        seconds=seconds, path=path(steps), llm_calls=totals["llm_calls"],
        input_tokens=totals["input_tokens"], output_tokens=totals["output_tokens"],
        context_tokens=totals["context_tokens_peak"], context_percent=percent,
        kv_cache_bytes=totals.get("kv_cache_bytes_peak"),
        fallback_model=fallback, failed_steps=[s["name"] for s in steps if s["error"]])


def saved(conversation_id: UUID, turn: int) -> None:
    track("saved", "INFO", f"turn {turn} of conversation {conversation_id}",
          conversation_id=str(conversation_id), turn=turn)


def database_down() -> None:
    track("saved", "ERROR", "the database is down: nothing was answered")


def not_saved(conversation_id: UUID, error: Exception) -> None:
    track("saved", "ERROR", f"could not be saved: {type(error).__name__}",
          conversation_id=str(conversation_id))


def path(steps: list[dict[str, Any]]) -> str:
    """The steps in order; the same one several times in a row is counted: sql_query x2."""
    names: list[list[Any]] = []
    for step in steps:
        if names and names[-1][0] == step["name"]:
            names[-1][1] += 1
        else:
            names.append([step["name"], 1])
    return " > ".join(name if times == 1 else f"{name} x{times}" for name, times in names)
