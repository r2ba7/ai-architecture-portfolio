"""Judges 1 and 2 on a test run that has ended: how faithful, relevant and complete are the answers of the
document agent or the SQL agent? (src/judge/agents.py)

It reads the run's file in evals/results, so no agent is asked again, and the judge's own time is not
part of the agent's. The three metrics go to MLflow (judge-document-agent, judge-sql-agent), to the metrics
matrix and, as scores, to the traces of the answers in Langfuse. Every verdict with its rationale is saved
next to the run.

Needs Qwen, the Embedding Service and the prompt tracking service.
Run (from poc/):  uv run python evals/scripts/judge_agents.py documents|sql [--limit N]
"""

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime

import httpx
from evalset import load
from progress import Progress
from test_runs import RUNS, Scores, attach, latest, slug

from chat.nodes import NodeStore
from chat.settings import STORAGE_DIR
from chat.trace import start_trace
from ingestion.storage import LocalStorage
from judge import settings
from judge.agents import FAITHFUL, RAGAS_VERSION, RELEVANT, AgentJudge
from judge.context import passages, tables_and_queries
from judge.prompts import COMPLETE
from ops_assistant.config import settings as app_settings
from ops_assistant.loop import selector_loop
from prompt_tracking.client import DATABASE, DOCUMENTS, save_test_run
from sql_agent.database import Database

COMPONENTS = {"documents": "document agent", "sql": "SQL agent"}


async def main() -> bool:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("agent", choices=list(COMPONENTS))
    parser.add_argument("--limit", type=int, help="only the first N cases, to try it; nothing is saved")
    args = parser.parse_args()
    component = COMPONENTS[args.agent]
    source = latest(component)
    cases = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()][:args.limit]
    print(f"{component}: {len(cases)} answers of {source.name}")

    catalog = {}
    if args.agent == "sql":
        db = Database()
        await db.open()
        catalog = await db.catalog()
        await db.close()
    store = NodeStore(LocalStorage(STORAGE_DIR))
    results: list[dict] = []
    failed = 0
    start = time.monotonic()
    progress = Progress(f"Judge, {component}", len(cases))
    async with httpx.AsyncClient(timeout=settings.TIMEOUT_S) as http:
        judge = AgentJudge(http)
        for case in cases:
            progress.step(case["question"], failed)
            context = (tables_and_queries(catalog, case["steps"]) if args.agent == "sql"
                       else await passages(store, case["steps"]))
            result = {"key": case["key"], "trace": case["trace"], "right": all(case["scores"].values()),
                      "question": case["question"], "answer": case["answer"], "outcome": case["outcome"],
                      "role": case["role"], "context": context}
            trace, asked_at = start_trace(), time.perf_counter()
            try:
                s = await judge.score(case["question"], case["answer"], context,
                                      answered=case["outcome"] == "answered", role=case["role"])
                result |= {"faithful": s.faithful, "relevant": s.relevant, "complete": s.complete,
                           "passed": s.passed, "rationale": s.rationale}
                failed += not s.passed
            except Exception as e:  # one unreadable form must not end the batch
                result["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                failed += 1
            outputs = {s.name: s.output for s in trace.steps}
            result |= {"statements": outputs.get(FAITHFUL, {}).get("statements", []),  # each with verdict and reason
                       "fits_question": outputs.get(RELEVANT, {}).get("question"),
                       "judge_model": settings.MODEL, "judge_seconds": round(time.perf_counter() - asked_at, 3),
                       "judge_steps": [s.model_dump(mode="json") for s in trace.steps]}
            results.append(result)
    progress.finish(failed)

    judged = [r for r in results if "error" not in r]
    stated = [r for r in judged if r["faithful"] is not None]
    for r in results:
        if "error" in r or not r["passed"]:
            print(f"   {r['key']} (test: {'right' if r['right'] else 'wrong'}) {r['question'][:80]}\n      "
                  + (r.get("error") or f"faithful {r['faithful'] if r['faithful'] is None else round(r['faithful'], 2)}, "
                     f"complete {r['complete']}: {r['rationale'][:200]!r}") + f"\n      -> {r['answer'][:200]!r}")
    if not judged:
        return False
    metrics = {
        "total": len(cases), "judged": len(judged), "without_a_verdict": len(cases) - len(judged),
        "score": sum(r["passed"] for r in judged) / len(judged),
        "answers_with_facts": len(stated),
        "faithful": sum(r["faithful"] > 0.999 for r in stated) / max(len(stated), 1),
        "faithful_mean": sum(r["faithful"] for r in stated) / max(len(stated), 1),
        "relevant": sum(r["relevant"] for r in stated) / max(len(stated), 1),
        "complete": sum(r["complete"] for r in judged) / len(judged),
        "statements": sum(len(r["statements"]) for r in judged),
        "statements_supported": sum(bool(s["verdict"]) for r in judged for s in r["statements"]),
        "agrees_with_test": sum(r["passed"] == r["right"] for r in judged) / len(judged)}
    print(f"\n{component}, {len(judged)} of {len(cases)} judged in {time.monotonic() - start:.0f} s")
    print(f"   faithful  {metrics['faithful']:.1%} of {len(stated)} answers that state facts "
          f"(statements supported: {metrics['faithful_mean']:.1%})")
    print(f"   relevant  {metrics['relevant']:.2f} on average (0 to 1)")
    print(f"   complete  {metrics['complete']:.1%} of {len(judged)}")
    print(f"   passed (faithful and complete) {metrics['score']:.1%}; same verdict as the test: {metrics['agrees_with_test']:.1%}")
    if args.limit:
        return True
    out = RUNS / f"judge-{slug(component)} {datetime.now():%Y-%m-%d %H.%M.%S}.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in results), encoding="utf-8")
    url = save_test_run(f"judge-{slug(component)}", settings.MODEL, [COMPLETE], metrics,
                        {"ragas": RAGAS_VERSION, "answers": source.name},
                        misses=[f"{r['key']} {r['question']}" for r in results if not r.get("passed")],
                        questions=[load(n) for n in dict.fromkeys(c["key"].rsplit(" ", 1)[0] for c in cases)],
                        depends_on=[DOCUMENTS if args.agent == "documents" else DATABASE])
    print(f"   every verdict saved in {out.name}")
    attach(url, out)
    if app_settings.langfuse_enabled:
        scores = Scores()
        for r in judged:
            scores.add(r["trace"], {"complete": r["complete"], **({} if r["faithful"] is None else {
                "faithful": r["faithful"] > 0.999, "relevant": round(r["relevant"], 4)})})
        print(f"   Langfuse: {scores.send()}")
    return True


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(0 if asyncio.run(main(), loop_factory=selector_loop) else 1)
