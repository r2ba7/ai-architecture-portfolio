"""Does the combine model put several answers into one reply without losing or adding anything?

evals/questions/combiner/combine.jsonl has checked answers to several questions each, from the documents, the database,
the memory, also ones that say something isn't known or allowed. A case is right if
the code accepted Qwen's text (combine.difference) and every name is still in it. A text that the
code rejects does no harm: the user then gets the answers under their headings.

Needs the LLM Gateway and the prompt tracking service.
Run:  uv run python evals/scripts/test_combine.py [--show] [--limit N] [--model qwen|gemini]
"""

import argparse
import asyncio
import sys
import time
from collections import Counter

import httpx
from evalset import final_cases, load
from hop_metrics import Measured, hop_metrics, suite_name
from test_runs import TestRun
from progress import Progress

from chat import combine, settings
from chat.combine import COMBINE, Section, difference, with_headings
from chat.graph import llm_builder
from chat.llm_step import LLMStep
from chat.trace import start_trace
from functools import partial
from prompt_tracking.client import save_test_run

DATA = load("combine")
PROVIDERS = {"gemini": "openrouter", "qwen": "qwen"}  # --model: the gateway provider


def spread(rows: list[dict], limit: int) -> list[dict]:
    """About the same share of every kind, in file order, `limit` cases in all."""
    kinds = Counter(r["kind"] for r in rows)
    share = {k: round(limit * n / len(rows)) for k, n in kinds.items()}
    taken: Counter = Counter()
    picked = []
    for r in rows:
        if taken[r["kind"]] < share[r["kind"]]:
            taken[r["kind"]] += 1
            picked.append(r)
    return picked


def check_the_check() -> list[str]:
    """The code check itself, on texts whose result is known."""
    given = [Section("", "When is payday?", "On the 15th and the last day [1]."),
             Section("", "How many orders in 2022?", "We received 1,352 orders in 2022, worth $18.50 each [2].")]
    cases = [
        ("same", "Payday is on the 15th and the last day [1]. In 2022 we received 1,352 orders, worth $18.50 each [2].", True),
        ("number lost", "Payday is on the 15th and the last day [1]. In 2022 we received orders worth $18.50 each [2].", False),
        ("number changed", "Payday is on the 15th and the last day [1]. In 2022 we received 1,325 orders, worth $18.50 each [2].", False),
        ("number added", "Payday is on the 15th and the last day [1]. In 2022 we received 1,352 orders, worth $18.50 each, 7% more [2].", False),
        ("source lost", "Payday is on the 15th and the last day. In 2022 we received 1,352 orders, worth $18.50 each [2].", False),
        ("source added", "Payday is on the 15th and the last day [1][3]. In 2022 we received 1,352 orders, worth $18.50 each [2].", False),
        ("empty", "", False),
    ]
    return [name for name, reply, ok in cases if (difference(reply, given) == "") != ok]


async def main() -> bool:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--show", action="store_true", help="print every reply, to read them")
    parser.add_argument("--model", choices=list(PROVIDERS), default="qwen",
                        help="the gateway provider to use; the chat uses qwen (settings.COMBINE_PROVIDER)")
    parser.add_argument("--limit", type=int, help="only about this many cases, the same share of every kind")
    parser.add_argument("--final", action="store_true", help="the cases in evals/gates/final_samples.json")
    args = parser.parse_args()

    if wrong := check_the_check():
        print("The code check is wrong for:", ", ".join(wrong))
        return False
    print("The code check: all known cases right")

    keys = [c.key for c in final_cases("combiner")[1]] if args.final else [f"combine {i}" for i in range(1, len(DATA.rows) + 1)]
    rows = [DATA.rows[int(k.split()[1]) - 1] | {"key": k} for k in keys]
    if args.limit:
        rows = spread(rows, args.limit)
    test_run = TestRun("combiner") if args.final else None
    total, failures, seconds, measured = len(rows), [], [], []
    asked, right = Counter(), Counter()
    rejected = names_lost = 0
    progress = Progress("Combining answers", total)
    async with httpx.AsyncClient(timeout=120) as http:
        step = LLMStep("combine", COMBINE, partial(llm_builder(http), provider=PROVIDERS[args.model]),
                       settings.COMBINE_MAX_TOKENS)
        for row in rows:
            progress.step(row["message"], len(failures))
            asked[row["kind"]] += 1
            sections = [Section(a["question"], a["question"], a["answer"]) for a in row["answers"]]
            trace = start_trace()
            start = time.perf_counter()
            result = await step({}, message=row["message"], answers=combine.as_input(sections))
            seconds.append(time.perf_counter() - start)
            measured.append(Measured(seconds[-1], trace.steps))
            reply = result.reply if result else ""
            problem = difference(reply, sections) if result else "no valid result"
            lost = [k for k in row["keep"] if k.lower() not in reply.lower().replace("\u2019", "'")]
            rejected += bool(problem)
            names_lost += bool(lost and not problem)
            if args.show:
                print(f"--- {row['kind']}\n{with_headings(sections)}\n>>> {problem or 'accepted'}\n{reply}\n")
            if problem or lost:
                failures.append(f"   {row['kind']}: {row['message'][:100]}\n      "
                                f"{problem or 'lost names: ' + ', '.join(lost)}\n      {reply[:400]!r}")
            else:
                right[row["kind"]] += 1
            if test_run:
                test_run.case(row["key"], trace.started_at, seconds[-1], trace.steps, {"right": not (problem or lost)},
                              question=row["message"], answers=row["answers"], answer=reply, problem=problem or lost)
    progress.finish(len(failures))
    ok, median = total - len(failures), sorted(seconds)[total // 2]
    print(f"\n{ok}/{total} right, {rejected} rejected by the code (headings instead), "
          f"{names_lost} accepted but a name is missing; median {median:.1f} s, longest {max(seconds):.1f} s")
    for kind, n in asked.items():
        print(f"   {right[kind]}/{n} {kind}")
    print("\n".join(failures))
    url = save_test_run(suite_name("final-combiner" if args.final else "combine", bool(args.limit)), args.model, [COMBINE], {
        "right": ok, "total": total, "score": ok / total, "rejected": rejected,
        "names_lost": names_lost, "median_s": median, "max_s": max(seconds),
        **hop_metrics(measured)},
        misses=[f.strip() for f in failures], questions=[DATA])
    if test_run:
        test_run.close(url)
    return not names_lost


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(0 if asyncio.run(main()) else 1)
