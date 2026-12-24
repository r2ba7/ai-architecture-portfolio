"""Measure the customer scope check: does a question need data of other customers?

Measures the LLM call the SQL agent makes before it plans. With --decision-model also the other
way: the decision model, and the LLM when that is less sure than SCOPE_MIN_PROBABILITY (needs the
Decision Service and the Decision Gateway).
Every miss is printed. The rule about the company's own results was added after
misses in the first 110 questions, so the NEW ones are also counted on their own.

Needs the LLM Gateway. All questions (evals/questions/guard-and-router/customer_check.jsonl) are asked as customer ALFKI.

Run:  uv run python evals/scripts/test_scope.py [--repeat 3] [--decision-model]
"""

import argparse
import asyncio
import statistics
import sys
import time
from collections import Counter
from collections.abc import Awaitable, Callable

import httpx
from evalset import load
from progress import Progress

from prompt_tracking.catalog import DECISION_SCOPE
from prompt_tracking.client import save_test_run
from prompt_tracking.prompt import Prompt
from sql_agent import planner, settings
from sql_agent.agent import SqlAgent
from sql_agent.database import Identity
from sql_agent.graph import RunContext
from sql_agent.loop import selector_loop
from sql_agent.prompts import SCOPE

Way = Callable[[RunContext], Awaitable[bool | None]]

QUESTIONS = load("customer_check")
NEW = QUESTIONS.where(new=True)


async def by_decision_model(run: RunContext) -> bool | None:
    choice, probability = await planner.scope_by_decision_model(run) or (None, 0.0)
    if probability >= settings.SCOPE_MIN_PROBABILITY:
        return choice
    llm_says = await planner.scope_by_llm(run, {})
    return choice if llm_says is None else llm_says


async def by_llm(run: RunContext) -> bool | None:
    return await planner.scope_by_llm(run, {})


async def measure(agent: SqlAgent, name: str, way: Way, prompts: list[Prompt], repeat: int) -> int:
    """Wrong answers of one way."""
    cases = QUESTIONS.rows * repeat
    wrong_new = 0
    seconds: list[float] = []
    wrong: Counter[str] = Counter()
    progress = Progress(f"Customer check, {name}", len(cases))
    for case in cases:
        question, others = case["question"], case["about_others"]
        progress.step(question, wrong.total())
        run = await agent.new_run(question, Identity("customer", "ALFKI"))
        start = time.perf_counter()
        answer = await way(run)
        seconds.append(time.perf_counter() - start)
        if answer != others:
            wrong[f"{question!r} -> {answer}, expected {others}"] += 1
            wrong_new += case["new"]
    progress.finish(wrong.total())
    print(f"\n{name}: {len(cases) - wrong.total()}/{len(cases)} right, "
          f"median {statistics.median(seconds):.2f} s")
    print(f"   only the new questions: {len(NEW) * repeat - wrong_new}/{len(NEW) * repeat}")
    for miss, times in wrong.items():
        print(f"   {times}x {miss}")
    total, new_total = len(cases), len(NEW) * repeat
    save_test_run(
        "customer-check", name, prompts,
        {"right": total - wrong.total(), "total": total, "score": 1 - wrong.total() / total,
         "score_new_questions": 1 - wrong_new / new_total, "median_s": statistics.median(seconds)},
        {"repeat": repeat}, (f"{times}x {miss}" for miss, times in wrong.items()), [QUESTIONS])
    return wrong.total()


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=1, help="ask every question this many times")
    parser.add_argument("--decision-model", action="store_true", help="measure the decision model too")
    args = parser.parse_args()
    ways: dict[str, tuple[Way, list[Prompt]]] = {"the LLM": (by_llm, [SCOPE])}
    if args.decision_model:
        ways["the decision model, and the LLM if unsure"] = (by_decision_model, [DECISION_SCOPE, SCOPE])
    agent = SqlAgent()
    await agent.open()
    try:
        wrong = [await measure(agent, name, way, prompts, args.repeat) for name, (way, prompts) in ways.items()]
    except httpx.HTTPError as e:
        raise SystemExit(f"A service is not reachable: {e!r}") from e
    finally:
        await agent.close()
    return 1 if wrong[0] else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main(), loop_factory=selector_loop))
