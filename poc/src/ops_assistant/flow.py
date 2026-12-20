"""One log line per message: the way it took through the system, and how full the context window got.

    {"event": "answer", "outcome": "answered", "parts": [{"place": "orders", "similar_question": "used",
     ...}], "path": "guard > understand > route > ...", "context_percent": 23, ...}

It goes to the Backend's log, and from there to Loki. Without the texts: conversation_id and turn say
where they are in PostgreSQL.
"""

import json
import logging
import sys
from typing import Any
from uuid import UUID

log = logging.getLogger("flow")
log.setLevel(logging.INFO)
log.propagate = False
if not log.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))  # only the JSON, so that Loki can read it
    log.addHandler(_handler)


def write(conversation_id: UUID, turn: int | None, role: str, metadata: dict[str, Any],
          steps: list[dict[str, Any]]) -> None:
    totals = metadata["totals"]
    log.info(json.dumps({
        "event": "answer", "conversation_id": str(conversation_id), "turn": turn, "role": role,
        "outcome": metadata["outcome"], "seconds": round(metadata["duration_ms"] / 1000, 1),
        "guard_score": round(metadata.get("guard_score") or 0, 3),
        "parts": [{
            "place": p["place"], "sure": round(p["probability"], 2) if p.get("probability") else None,
            # used: a similar earlier question led to the answer. fell_back: it was tried, but the
            # normal way was needed. none: there was no similar one.
            "similar_question": p.get("shortcut") or "none",
        } for p in metadata.get("parts", [])],
        "path": path(steps),
        "llm_calls": totals["llm_calls"], "input_tokens": totals["input_tokens"],
        "output_tokens": totals["output_tokens"], "context_tokens": totals["context_tokens_peak"],
        "context_percent": round(100 * totals["context_tokens_peak"] / totals["context_window"]),
        "fallback_model": any(s["llm"] and s["llm"]["provider"] != "qwen" for s in steps),
        "failed_steps": [s["name"] for s in steps if s["error"]],
    }))


def path(steps: list[dict[str, Any]]) -> str:
    """The steps in order; the same one several times in a row is counted: sql_query x2."""
    names: list[list[Any]] = []
    for step in steps:
        if names and names[-1][0] == step["name"]:
            names[-1][1] += 1
        else:
            names.append([step["name"], 1])
    return " > ".join(name if times == 1 else f"{name} x{times}" for name, times in names)
