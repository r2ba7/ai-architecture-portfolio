"""Split by source: the input stage up to the agents, on evals/questions/input/input_split.jsonl (30 messages).

A question that needs facts from the sales database and a company rule must become two questions
with the same goal, one for each place; a rule alone, facts alone and separate questions must not
get a goal; and if the facts half is incomplete, the whole goal is asked back once. Each message is
the first of a conversation, and runs as in the Chat Service: the names in it are looked up, the
understanding call (one_step.py) splits it, ask_back_goals() keeps the ask-backs, the router
places every complete question, and join_same_place() makes two halves in one place one question
again. Nothing is answered.

Every message is right or wrong:
    both       two questions, both with the same, non-empty goal, one placed in orders and one in
               documents
    single     one question, no goal, in the expected place
    separate   the expected places, in any order, and no goal
    ask_back   one question back to the user, and nothing else

Saved in MLflow with the versions of the prompts and the questions. Results per message:
storage/logs/input-split-test.txt. Needs Qwen, the LLM Gateway, the SQL Agent Service (names) and
prompt tracking. About 3 minutes. Run from poc/:

    uv run --no-sync python -X utf8 evals/scripts/test_input_split.py [--set input_split_holdout]

input_split_holdout (50 messages) was written by another model that never saw the prompt; the
prompt is not tuned on it, so its score is the honest one.
"""

import argparse
import asyncio
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import httpx
from evalset import load
from progress import Progress

from chat.clients import Services
from chat.graph import join_same_place, llm_builder
from chat.memory import Memory
from chat.names import FOR_CUSTOMERS, FOR_STAFF, NameList
from chat.one_step import ONE_STEP, OneStep, ask_back_goals
from chat.overview import Overview
from chat.prompts import ROUTE_PROMPT
from chat.router import Router, name_lines
from chat.state import Part
from models import settings as model_settings
from prompt_tracking.client import DATABASE, DOCUMENTS, save_test_run

LOGS = Path(__file__).resolve().parents[2] / "storage" / "logs"


def check(kind: str, places: list[str], got: list[tuple[str, str, str]]) -> str:
    """What is wrong, or "" if right. got: (question, place, goal) per question."""
    goals = [g for _, _, g in got]
    actual = [p for _, p, _ in got]
    if kind == "both":
        if len(got) != 2 or not goals[0] or goals[0] != goals[1]:
            return "not split into two halves with one goal"
        if Counter(actual) != Counter(places):
            return f"places {actual}, expected {places}"
        return ""
    if kind == "ask_back":
        return "" if actual == ["clarify"] else f"places {actual}, expected one ask-back"
    if any(goals):
        return "got a goal, but it is not one question that needs both"
    if Counter(actual) != Counter(places):
        return f"places {actual}, expected {places}"
    return ""


async def main(name: str) -> bool:
    DATA = load(name)
    REPORT = LOGS / f"{name.replace('_', '-')}-test.txt"
    lines, wrong, seconds = [], 0, []
    by_kind: dict[str, list[bool]] = {}
    async with httpx.AsyncClient(timeout=120) as http:
        services = Services(http)
        build_llm = llm_builder(http)
        names = NameList(services)
        known = await names.get()
        router = Router(build_llm, names, Overview.of(services))
        one_step = OneStep(build_llm)
        progress = Progress("Split by source", len(DATA.rows))
        for row in DATA.rows:
            progress.step(row["message"], wrong)
            role = "staff" if row["who"] != "customer" else "customer"
            given = name_lines(known.find(row["message"], FOR_CUSTOMERS if role == "customer" else FOR_STAFF))
            start = time.monotonic()
            questions = ask_back_goals(await one_step(row["message"], Memory(), given))
            parts = []
            for q in questions:
                if not q.complete and q.ask.strip():
                    parts.append(Part(question=q.question, heading=q.heading, goal=q.goal, place="clarify"))
                else:
                    choice = await router.route(q.question, row["who"])
                    parts.append(Part(question=q.question, heading=q.heading, goal=q.goal, place=choice.place))
            got = [(p.question, p.place, p.goal) for p in join_same_place(parts)]
            seconds.append(time.monotonic() - start)
            kind, places = row["expect"]["kind"], row["expect"]["places"]
            problem = check(kind, places, got)
            wrong += bool(problem)
            by_kind.setdefault(kind, []).append(not problem)
            lines.append(f"[{row['id']:2}] {'WRONG' if problem else 'ok   '} {kind:9} ({row['who']}) {row['message']}")
            for question, place, goal in got:
                lines.append(f"         {place:9} {question}" + (f"   [goal: {goal}]" if goal else ""))
            if problem:
                lines.append(f"         -> {problem}")
        progress.finish(wrong)

    total = len(DATA.rows)
    summary = [f"Split by source: {total - wrong}/{total} right",
               *(f"   {k:9} {sum(v)}/{len(v)}" for k, v in by_kind.items()),
               f"   time to the agents: median {statistics.median(seconds):.1f} s, longest {max(seconds):.1f} s"]
    REPORT.write_text("\n".join(summary + ["", *lines]) + "\n", encoding="utf-8")
    print("\n".join(summary))
    print(f"   per message: {REPORT}")
    metrics = {"right": total - wrong, "total": total, "score": (total - wrong) / total,
               **{f"{k}_right": sum(v) / len(v) for k, v in by_kind.items()},
               "median_s": statistics.median(seconds)}
    save_test_run("input-split", model_settings.QWEN_MODEL_NAME, [ONE_STEP, ROUTE_PROMPT], metrics,
                  misses=[line for line in lines if " WRONG " in line], questions=[DATA],
                  depends_on=(DOCUMENTS, DATABASE))
    return wrong == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default="input_split",
                        help="evals/<set>.jsonl: input_split (tuned on), input_split_holdout (never seen)")
    sys.exit(0 if asyncio.run(main(parser.parse_args().set)) else 1)
