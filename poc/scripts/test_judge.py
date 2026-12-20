"""Can the judge be trusted? It scores answers whose right verdict is known beforehand.

evals/judge.jsonl has real passages and query results, each with right answers in different words and
with wrong ones: a wrong number or name, something invented, something missing, another subject, and
"I don't know" although the evidence has it. Nothing is saved except the score in MLflow.

Needs Qwen and the prompt tracking service.
Run:  uv run python scripts/test_judge.py
"""

import asyncio
import sys
import time
from collections import Counter
from uuid import uuid4

import httpx
from evalset import load
from progress import Progress

from judge import settings
from judge.prompts import CAUSE, SCORE
from judge.run import Judge, NoVerdict, passed
from judge.turns import Turn
from prompt_tracking.client import save_test_run

DATA = load("judge")


async def main() -> bool:
    total = len(DATA.rows)
    failures: list[str] = []
    asked, right = Counter(), Counter()  # by kind of answer
    missed = strict = unread = 0
    start = time.monotonic()
    progress = Progress("Judge", total)
    async with httpx.AsyncClient(timeout=settings.TIMEOUT_S) as http:
        judge = Judge(http)
        for row in DATA.rows:
            progress.step(f"{row['kind']}: {row['answer']}", len(failures))
            good = not row["fails"]
            asked[row["kind"]] += 1
            turn = Turn(uuid4(), 1, row["message"], row["answer"], None, [row["message"]])
            try:
                score, cause = await judge.judge(turn, "", row["evidence"])
            except NoVerdict:
                unread += 1
                failures.append(f"   {row['kind']}: {row['answer'][:110]!r}\n      no score")
                continue
            if passed(score) == good:
                right[row["kind"]] += 1
                continue
            missed += not good
            strict += good
            failures.append(
                f"   {row['kind']}: {row['message']} -> {row['answer'][:140]!r}\n      "
                f"{'passed a wrong answer' if not good else 'failed a right answer'}: faithful={score.faithful} "
                f"relevant={score.relevant} complete={score.complete} cause={cause}\n      {score.rationale[:300]!r}")
    progress.finish(len(failures))
    ok = total - len(failures)
    print(f"judge: {ok}/{total}; {missed} wrong answers passed, {strict} right answers failed, {unread} without a score")
    for kind, count in asked.items():
        print(f"   {kind}: {right[kind]}/{count}")
    print("\n".join(failures) or "   no failures")
    save_test_run("judge", settings.MODEL, [SCORE, CAUSE], {
        "right": ok, "total": total, "score": ok / total, "wrong_answers_passed": missed,
        "right_answers_failed": strict, "seconds_per_answer": (time.monotonic() - start) / total},
        misses=failures, questions=[DATA])
    return not failures


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(0 if asyncio.run(main()) else 1)
