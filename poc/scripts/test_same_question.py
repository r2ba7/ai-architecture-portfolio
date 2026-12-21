"""Is an earlier question the same as a new one, close to it, or different? (sql_agent/reuse.py)

evals/same_question.jsonl has pairs with traps: opened and unopened, most and least, orders and
revenue. One half of the pairs ("tune") is for choosing the two limits, the other half ("check")
only shows how good they are. What matters most is a wrong "same": the user would get the answer
to another question.

--tune prints how every limit does on the tune half; the limits are then set in
sql_agent/settings.py. Needs Qwen and the prompt tracking service.
Run:  uv run python scripts/test_same_question.py [--tune]
"""

import argparse
import asyncio
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass

from evalset import load
from langchain_core.messages import HumanMessage, SystemMessage
from progress import Progress

from chat import settings as chat_settings
from chat.prompts import SAME_ANSWER_PROMPT
from prompt_tracking.client import save_test_run
from sql_agent import settings
from sql_agent.llm import build_llm
from sql_agent.prompts import SAME_QUERY, SAME_QUERY_TEXTS
from sql_agent.reuse import LETTERS, TWO_LETTERS, decide, judge_reuse
from sql_agent.schemas import Reusable

DATA = load("same_question")
LIMITS_SAME = (0.34, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
LIMITS_CLOSE = (0.2, 0.35, 0.5, 0.65, 0.8)


@dataclass
class Result:
    row: dict
    probabilities: dict[str, float]
    ms: float

    @property
    def expected(self) -> Reusable:
        """Documents only know same or different: a "close" pair is different there."""
        wanted = self.row["expected"]
        return "different" if self.row["agent"] == "documents" and wanted == "close" else wanted

    def verdict(self, *limits: float) -> Reusable:
        if self.row["agent"] == "documents":
            return "same" if self.probabilities["same"] >= (limits or (chat_settings.ANSWER_MIN_SAME,))[0] \
                else "different"
        return decide(self.probabilities, *limits)


def messages(row: dict) -> list:
    if row["agent"] == "documents":
        prompt, text = SAME_ANSWER_PROMPT, SAME_ANSWER_PROMPT.user.format(
            earlier=row["earlier"], question=row["new"])
    else:
        prompt, text = SAME_QUERY, SAME_QUERY.user.format(
            earlier=row["earlier"], sql=row["sql"], question=row["new"],
            by_customer=SAME_QUERY_TEXTS["by_customer"] if row["by_customer"] else "")
    return [SystemMessage(prompt.system), HumanMessage(text)]


def score(results: list[Result], *limits: float) -> dict[str, float]:
    pairs = Counter((r.expected, r.verdict(*limits)) for r in results)
    same = sum(n for (expected, _), n in pairs.items() if expected == "same")
    return {
        "right": sum(n for (a, b), n in pairs.items() if a == b), "total": len(results),
        "wrong_same": sum(n for (a, b), n in pairs.items() if b == "same" != a),
        "same_found": pairs["same", "same"], "same_total": same,
        "lost": sum(n for (a, b), n in pairs.items() if b == "different" != a),
    }


async def main(tune: bool) -> bool:
    llm, results, wrong = build_llm(), [], 0
    progress = Progress("Same question", len(DATA.rows))
    for row in DATA.rows:
        progress.step(row["new"], wrong)
        start = time.perf_counter()
        letters = TWO_LETTERS if row["agent"] == "documents" else LETTERS
        reuse, message = await judge_reuse(llm, messages(row), letters=letters)
        if not reuse.probabilities:
            print("Stopped: the model gave no probabilities. Is Qwen running?")
            return False
        results.append(Result(row, reuse.probabilities, (time.perf_counter() - start) * 1000))
        wrong += results[-1].verdict() != results[-1].expected
    progress.finish(wrong)

    for agent, prompt in (("documents", SAME_ANSWER_PROMPT), ("orders", SAME_QUERY)):
        mine = [r for r in results if r.row["agent"] == agent]
        if tune:
            show_limits(agent, [r for r in mine if r.row["half"] == "tune"])
            continue
        for half in ("tune", "check"):
            part = [r for r in mine if r.row["half"] == half]
            s, ms = score(part), statistics.median(r.ms for r in part)
            print(f"{agent}, {half} half: {s['right']}/{s['total']} right, {s['wrong_same']} wrongly same, "
                  f"{s['same_found']}/{s['same_total']} same found, {s['lost']} useful ones lost, "
                  f"median {ms:.0f} ms")
            misses = [f"   {r.expected} -> {r.verdict()}  {r.row['earlier']} | {r.row['new']}  "
                      + " ".join(f"{v} {p:.0%}" for v, p in r.probabilities.items())
                      for r in part if r.verdict() != r.expected]
            print("\n".join(misses))
            save_test_run("same-question", f"{agent}, {half} half", [prompt], {
                **s, "score": s["right"] / s["total"], "median_s": ms / 1000},
                {"ANSWER_MIN_SAME": chat_settings.ANSWER_MIN_SAME} if agent == "documents" else
                {"REUSE_MIN_SAME": settings.REUSE_MIN_SAME, "REUSE_MIN_CLOSE": settings.REUSE_MIN_CLOSE},
                misses=misses, questions=[DATA])
    return not any(r.verdict() == "same" != r.expected for r in results)


def show_limits(agent: str, results: list[Result]) -> None:
    print(f"{agent}, {len(results)} pairs of the tune half")
    if agent == "documents":
        for high in LIMITS_SAME:
            s = score(results, high)
            print(f"   same {high:.2f}: {s['right']} right, {s['wrong_same']} wrongly same, "
                  f"{s['same_found']}/{s['same_total']} same found, {s['lost']} lost")
        return
    for low in LIMITS_CLOSE:
        for high in LIMITS_SAME:
            s = score(results, high, low)
            print(f"   same {high:.2f} close {low:.2f}: {s['right']} right, {s['wrong_same']} wrongly same, "
                  f"{s['same_found']}/{s['same_total']} same found, {s['lost']} lost")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tune", action="store_true", help="how each limit does on the tune half")
    sys.exit(0 if asyncio.run(main(parser.parse_args().tune)) else 1)
