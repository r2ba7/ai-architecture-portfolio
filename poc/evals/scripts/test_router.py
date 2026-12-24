"""The router's fixed regression test: every router question we have, with the current prompt.

Sets:
- evals/sources/router_questions.jsonl (600 by ChatGPT) and, once it exists, evals/sources/conversation_route.jsonl:
  each split once into a tune half and a holdout half (evals/sources/router_split.json, made on the first
  run, stratified by place and kind). For the holdout half only numbers are written, never questions
  or misses, so it stays unseen by whoever tunes the prompt. It gives the honest score.
- evals/questions/guard-and-router/router.jsonl, router_new.jsonl and router_names.jsonl, asked as an employee.

A change to the router or its prompt is only kept if no set gets worse. The score is saved in MLflow
with the version of the prompt. Results: storage/logs/router-test.txt, every answer:
storage/logs/router-test.jsonl.

Needs Qwen, the LLM Gateway, the SQL Agent Service (names) and prompt tracking. Run from poc/:

    uv run --no-sync python -X utf8 evals/scripts/test_router.py
"""

import asyncio
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import httpx
from evalset import EvalSet, load
from progress import Progress

from chat import settings
from models import settings as model_settings
from chat.clients import Services
from chat.graph import llm_builder
from chat.names import NameList
from chat.prompts import ROUTE_PROMPT
from chat.overview import Overview
from chat.router import Router
from prompt_tracking.client import DATABASE, save_test_run
from prompt_tracking.data import eval_lines

POC = Path(__file__).resolve().parents[2]
FILES = {"router_questions": POC / "evals" / "sources" / "router_questions.jsonl",
         "conversation_route": POC / "evals" / "sources" / "conversation_route.jsonl"}
SPLIT = POC / "evals" / "sources" / "router_split.json"
REPORT = POC / "storage" / "logs" / "router-test.txt"
ROWS = POC / "storage" / "logs" / "router-test.jsonl"
SEED = 20261220
OLD_SETS = ("router", "router_new", "router_names")
PLACE = {"documents": "documents", "database": "orders", "conversation": "memory", "other": "other"}


def halves(name: str, rows: list[dict], splits: dict) -> dict[int, str]:
    """Half of every (place, kind) group goes to tune, half to holdout. Made once per file, then kept."""
    key = "" if name == "router_questions" else name  # the first file's split has no prefix
    tune, holdout = f"{key}:tune".lstrip(":"), f"{key}:holdout".lstrip(":")
    if tune not in splits:
        groups = defaultdict(list)
        for r in rows:
            groups[r["place"], r["kind"]].append(r["id"])
        rng, chosen = random.Random(SEED), {tune: [], holdout: []}
        for group in sorted(groups):
            ids = sorted(groups[group])
            rng.shuffle(ids)
            chosen[tune] += ids[:len(ids) // 2]
            chosen[holdout] += ids[len(ids) // 2:]
        splits |= {k: sorted(v) for k, v in chosen.items()}
        SPLIT.write_text(json.dumps(splits) + "\n", encoding="utf-8")
    return {i: "tune" for i in splits[tune]} | {i: "holdout" for i in splits[holdout]}


def question_sets() -> tuple[list[dict], list[EvalSet]]:
    splits = json.loads(SPLIT.read_text(encoding="utf-8")) if SPLIT.exists() else {}
    questions, sets = [], []
    for name, path in FILES.items():
        if not path.exists():
            print(f"   {path.name} is not there yet: left out")
            continue
        lines = eval_lines(path)
        rows = [json.loads(line) for line in lines]
        sets.append(EvalSet(name, lines, rows))
        half = halves(name, rows, splits)
        questions += [{"set": f"{name} {half[r['id']]}", "id": r["id"], "kind": r["kind"], "who": r["who"],
                       "expected": PLACE[r["place"]], "question": r["question"]} for r in rows]
    for name in OLD_SETS:
        found = load(name)
        sets.append(found)
        questions += [{"set": name, "id": n, "kind": None, "who": "employee", "expected": r["place"],
                       "question": r["question"]} for n, r in enumerate(found.rows, 1)]
    return questions, sets


async def ask_all(questions: list[dict]) -> list[dict]:
    """Every question through the real Router.route, one after the other."""
    results, wrong = [], 0
    async with httpx.AsyncClient(timeout=60) as http:
        names = NameList(Services(http))
        await names.get()  # stop here if the SQL agent is off: without names the score is another one
        router = Router(llm_builder(http), names, Overview.of(Services(http)))
        progress = Progress("Router", len(questions))
        for q in questions:
            progress.step(q["question"], wrong)
            t = time.perf_counter()
            choice = await router.route(q["question"], q["who"])
            right = choice.place == q["expected"]
            wrong += not right
            results.append({**q, "got": choice.place, "right": right, "probability": choice.probability,
                            "sure": choice.sure, "seconds": time.perf_counter() - t})
        progress.finish(wrong)
    return results


def score(rows: list[dict]) -> str:
    right = sum(r["right"] for r in rows)
    return f"{right}/{len(rows)} ({right / len(rows):.1%})" if rows else "-"


def report(results: list[dict]) -> list[str]:
    lines = [f"Router test, sure from {settings.ROUTE_MIN_PROBABILITY}. Prompt {ROUTE_PROMPT.id} "
             f"({ROUTE_PROMPT.fingerprint})", "", f"all: {score(results)}"]
    by = defaultdict(list)
    for r in results:
        by[r["set"]].append(r)
        by[f"{r['set']} / {r['expected']}"].append(r)
        if r["kind"]:
            by[f"{r['set']} / {r['kind']}"].append(r)
    lines += [f"  {k:50} {score(v)}" for k, v in sorted(by.items())]
    lines.append(f"sure but wrong {sum(r['sure'] and not r['right'] for r in results)}, "
                 f"unsure {sum(not r['sure'] for r in results)}")
    times = sorted(r["seconds"] for r in results)
    lines.append(f"time: median {statistics.median(times) * 1000:.0f} ms, "
                 f"p95 {times[int(0.95 * (len(times) - 1))] * 1000:.0f} ms")
    lines.append("\nmisses (never of a holdout half):")
    lines += [f"  [{r['set']} {r['id']}] {r['expected']} -> {r['got']} ({r['probability'] or 1:.2f}): "
              f"{r['question']}" for r in results if not r["right"] and "holdout" not in r["set"]]
    return lines


def main() -> bool:
    questions, sets = question_sets()
    results = asyncio.run(ask_all(questions))
    ROWS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")
    lines = report(results)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    right = sum(r["right"] for r in results)
    per_set = {}
    for r in results:
        per_set.setdefault(r["set"].replace(" ", "_"), []).append(r["right"])
    save_test_run("router", model_settings.QWEN_MODEL_NAME,
                  [ROUTE_PROMPT], {
                      "right": right, "total": len(results), "score": right / len(results),
                      "sure_but_wrong": sum(r["sure"] and not r["right"] for r in results),
                      **{f"score_{k}": sum(v) / len(v) for k, v in per_set.items()}},
                  misses=[f"{r['set']} {r['id']}" for r in results if not r["right"]],
                  questions=sets, depends_on=[DATABASE])
    return right == len(results)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
