"""The handbook's numbers of one component, from the steps its test recorded (chat/trace.py).

Per question: P50, P95 and max of the whole hop and of each of its steps, LLM calls, tokens, what one
call holds in Qwen's KV cache, and the cost as if hosted. The names are the same as those the SQL
agent's test saves, so prompt_tracking/matrix.py can put all components in one table.
"""

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from chat.trace import StepLog
from ops_assistant.logs import LLM_FIELDS, cost_usd


@dataclass(frozen=True)
class Measured:
    """One question: how long it took in all, and its steps."""

    seconds: float
    steps: list[StepLog]


def suite_name(test: str, short: bool) -> str:
    """A few chosen questions are no score: they are saved apart, so they never count as the latest one."""
    return f"{test}-short" if short else test


def percentile(values: list[float], share: float) -> float:
    """Nearest rank: the smallest value that at least this share of the values is not above."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def steps_from_logs(conn: Any, conversation_id: Any, turn: int) -> list[StepLog]:
    """The steps the Backend saved for one answer (logs.steps)."""
    rows = conn.execute(
        f"SELECT kind, name, started_ms, duration_ms, error, {', '.join(LLM_FIELDS)} FROM logs.steps "
        "WHERE conversation_id = %s AND turn = %s ORDER BY step", (conversation_id, turn)).fetchall()
    steps = []
    for kind, name, started, duration, error, *llm in rows:
        use = {k: v for k, v in zip(LLM_FIELDS, llm) if k != "prompt_version"}
        steps.append(StepLog(kind=kind, name=name, started_ms=started, duration_ms=duration, error=error,
                             llm=use if use["provider"] else None))
    return steps


def step_seconds(questions: list[Measured]) -> dict[str, list[float]]:
    """Per step, one value for every question that had it: all its runs in that question added up.
    A step that only wraps LLM calls of the same name is "<name>_whole"."""
    llm_names = {s.name for q in questions for s in q.steps if s.llm}
    found: dict[str, list[float]] = defaultdict(list)
    for q in questions:
        own: dict[str, float] = defaultdict(float)
        for s in q.steps:
            own[s.name if s.kind == "llm" or s.name not in llm_names else f"{s.name}_whole"] += s.duration_ms / 1000
        for name, seconds in own.items():
            found[name].append(seconds)
    return found


def hop_metrics(questions: list[Measured]) -> dict[str, float]:
    """Printed as a table; returned to be saved with the score."""
    if not questions:
        return {}
    out: dict[str, float] = {}
    rows = {"hop": [q.seconds for q in questions], **step_seconds(questions)}
    print(f"\n  {'step':<24}{'questions':>10}{'P50 s':>9}{'P95 s':>9}{'max s':>9}")
    for name, values in rows.items():
        p50, p95, top = percentile(values, 0.5), percentile(values, 0.95), max(values)
        print(f"  {'whole hop' if name == 'hop' else name:<24}{len(values):>10}{p50:>9.2f}{p95:>9.2f}{top:>9.2f}")
        out |= {f"{name}_questions": len(values), f"{name}_p50_s": round(p50, 3),
                f"{name}_p95_s": round(p95, 3), f"{name}_max_s": round(top, 3)}
    n = len(questions)
    calls = [[s.llm for s in q.steps if s.llm] for q in questions]
    every = [c for of_one in calls for c in of_one]
    local = [c.input_tokens + c.output_tokens for c in every if c.provider == "qwen"]
    cost = [sum(cost_usd(c.model_dump()) for c in of_one) for of_one in calls]
    out |= {
        "hop_mean_s": round(sum(rows["hop"]) / n, 3),
        "llm_calls_per_question": round(len(every) / n, 2),
        "input_tokens_per_question": round(sum(c.input_tokens for c in every) / n),
        "cached_input_tokens_per_question": round(sum(c.cached_input_tokens or 0 for c in every) / n),
        "output_tokens_per_question": round(sum(c.output_tokens for c in every) / n),
        # Of one call on Qwen; other providers don't use its KV cache.
        "context_tokens_p95": percentile(local, 0.95) if local else 0,
        "context_tokens_max": max(local, default=0),
        "cost_usd_per_question": round(sum(cost) / n, 6),
        "cost_usd_per_question_p95": round(percentile(cost, 0.95), 6),
        "failed_steps": sum(bool(s.error) for q in questions for s in q.steps),
        "calls_not_on_qwen": sum(c.provider != "qwen" for c in every),
    }
    print(f"  LLM calls per question {out['llm_calls_per_question']}, tokens per question: "
          f"{out['input_tokens_per_question']} in ({out['cached_input_tokens_per_question']} cached), "
          f"{out['output_tokens_per_question']} out; tokens of one Qwen call P95 {out['context_tokens_p95']}, "
          f"max {out['context_tokens_max']}; cost per question (as if hosted) ${out['cost_usd_per_question']:.5f}, "
          f"P95 ${out['cost_usd_per_question_p95']:.5f}; steps with an error {out['failed_steps']}, "
          f"calls not on Qwen {out['calls_not_on_qwen']}")
    return out
