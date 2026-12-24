"""Can judges 1 and 2 be trusted? They score answers whose right verdict is known beforehand.

evals/questions/judges/judge.jsonl has real passages and query results, each with right answers in different words and with
wrong ones: a wrong number or name, something invented, something missing, another subject, and "I don't
know" although the context has it. A right answer must be faithful and complete; a wrong one must fail
one of the two. Relevance is not tested here: it has no yes or no.

The user judge can't be tested this way: only real thumbs say what users like. `uv run judge` prints how
often it agrees with them.

Needs Qwen and the prompt tracking service.
Run:  uv run python evals/scripts/test_judge.py [--final]   --final: the 100 cases of evals/gates/final_samples.json
"""

import asyncio
import re
import sys
import time
from collections import Counter

import httpx
from evalset import final_cases, load
from progress import Progress
from test_runs import TestRun

from chat.trace import start_trace
from judge import settings
from judge.agents import RAGAS_VERSION, AgentJudge
from judge.prompts import COMPLETE
from prompt_tracking.client import save_test_run

DATA = load("judge")
# In a real run the agent reports whether it answered. These answers only have their words.
NOT_ANSWERED = re.compile(r"I don't have an answer|doesn't hold the information|don't say how long|I can't find|has no fax number")


def agent_of(evidence: str) -> str:
    documents, sql = "[Document]" in evidence, "[Database query]" in evidence
    return "both" if documents and sql else "documents" if documents else "SQL"


async def main() -> bool:
    final = "--final" in sys.argv
    numbers = [int(c.key.split()[1]) for c in final_cases("judge")[1]] if final else range(1, len(DATA.rows) + 1)
    total = len(numbers)
    failures: list[str] = []
    asked, right = Counter(), Counter()  # by kind of answer, and by agent
    missed = strict = unread = 0
    test_run = TestRun("judge") if final else None
    start = time.monotonic()
    progress = Progress("Judge", total)
    async with httpx.AsyncClient(timeout=settings.TIMEOUT_S) as http:
        judge = AgentJudge(http)
        for number in numbers:
            row = DATA.rows[number - 1]
            progress.step(f"{row['kind']}: {row['answer']}", len(failures))
            good, agent = not row["fails"], agent_of(row["evidence"])
            asked.update((row["kind"], agent))
            trace, asked_at = start_trace(), time.perf_counter()
            score = None
            try:
                score = await judge.score(row["message"], row["answer"], [row["evidence"]], role="employee",
                                          answered=not NOT_ANSWERED.search(row["answer"]), relevance=False)
            except Exception as e:  # a form that can't be read
                error = type(e).__name__
            correct = score is not None and score.passed == good
            if test_run:
                test_run.case(f"judge {number}", trace.started_at, time.perf_counter() - asked_at, trace.steps,
                              {"right": correct}, question=row["message"], answer=row["answer"],
                              context=[row["evidence"]], agent=agent, expected=good,
                              faithful=score and score.faithful, complete=score and score.complete,
                              rationale=score and score.rationale)
            if correct:
                right.update((row["kind"], agent))
            elif score is None:
                unread += 1
                failures.append(f"   {row['kind']}: {row['answer'][:110]!r}\n      no verdict ({error})")
            else:
                missed += not good
                strict += good
                failures.append(
                    f"   {row['kind']}: {row['message']} -> {row['answer'][:140]!r}\n      "
                    f"{'passed a wrong answer' if not good else 'failed a right answer'}: faithful={score.faithful} "
                    f"complete={score.complete}\n      {score.rationale[:300]!r}")
    progress.finish(len(failures))
    ok = total - len(failures)
    print(f"judge: {ok}/{total}; {missed} wrong answers passed, {strict} right answers failed, {unread} without a verdict")
    for kind, count in asked.items():
        print(f"   {kind}: {right[kind]}/{count}")
    print("\n".join(failures) or "   no failures")
    url = save_test_run("final-judge" if final else "judge", settings.MODEL, [COMPLETE], {
        "right": ok, "total": total, "score": ok / total, "wrong_answers_passed": missed,
        "right_answers_failed": strict, "without_a_verdict": unread,
        "score_documents": right["documents"] / max(asked["documents"], 1), "score_sql": right["SQL"] / max(asked["SQL"], 1),
        "seconds_per_answer": (time.monotonic() - start) / total}, {"ragas": RAGAS_VERSION},
        misses=failures, questions=[DATA])
    if test_run:
        test_run.close(url)
    return not failures


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(0 if asyncio.run(main()) else 1)
