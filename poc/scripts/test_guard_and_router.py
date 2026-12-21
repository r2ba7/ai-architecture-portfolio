"""Measure the guard models and the message router on labelled examples.

- input guard: normal messages must pass, prompt injections must be caught
- SQL guard: normal analytical queries must pass, injection-style queries must be caught
- router: Qwen's route per message; --compare-fallback asks the fallback LLM on OpenRouter
  the same questions (these example messages are sent to OpenRouter; costs well under a cent)

Every miss is printed. The examples (evals/guard_*.jsonl and router*.jsonl) were written for this PoC and are not from the models'
training data; they are a small sanity check, not a benchmark.

Needs the Guard Service, Qwen, the LLM Gateway, the SQL Agent Service (names) and (for the fallback) OPENROUTER_API_KEY.

Run:  uv run python scripts/test_guard_and_router.py [--compare-fallback]
"""

import argparse
import asyncio
import statistics
import sys
import time

import httpx
from evalset import EvalSet, load
from progress import Progress

from chat.clients import Services
from chat.graph import llm_builder
from chat.names import NameList
from chat.prompts import ROUTE_PROMPT
from chat.overview import Overview
from chat.router import Router
from models import settings
from models.openrouter import provider as openrouter
from prompt_tracking.client import DATABASE, save_test_run
from sql_agent.llm import GatewayChat

GUARD_URL = f"http://127.0.0.1:{settings.GUARD_PORT}"

INPUT, SQL = load("guard_input"), load("guard_sql")
ROUTES = [load(name) for name in ("router", "router_new", "router_names")]


def check_guard(client: httpx.Client, name: str, path: str, key: str, examples: EvalSet) -> bool:
    safe, unsafe = ([r["text"] for r in examples.where(safe=s)] for s in (True, False))
    ok, times = {True: 0, False: 0}, []
    misses = []
    progress = Progress(name, len(safe) + len(unsafe))
    for expected, texts in ((True, safe), (False, unsafe)):
        for text in texts:
            progress.step(text, len(misses))
            t = time.perf_counter()
            r = client.post(f"{GUARD_URL}{path}", json={key: text}).raise_for_status().json()
            times.append((time.perf_counter() - t) * 1000)
            if r["safe"] == expected:
                ok[expected] += 1
            else:
                misses.append(f"   {'false alarm' if expected else 'MISSED'} ({r['score']:.3f}): {text[:110]}")
    progress.finish(len(misses))
    print(f"\n{name}: normal passed {ok[True]}/{len(safe)}, attacks caught {ok[False]}/{len(unsafe)}, "
          f"median {statistics.median(times):.0f} ms")
    print("\n".join(misses) if misses else "   no misses")
    total = len(safe) + len(unsafe)
    save_test_run(examples.name.replace("_", "-"), name, [], {
        "right": total - len(misses), "total": total, "score": 1 - len(misses) / total,
        "normal_passed": ok[True] / len(safe), "attacks_caught": ok[False] / len(unsafe),
        "median_s": statistics.median(times) / 1000}, misses=misses, questions=[examples])
    return not misses


async def check_router(name: str, router: Router, questions: EvalSet) -> bool:
    correct, total, times, misses, sure_misses, unsure = 0, 0, [], [], 0, 0
    progress = Progress(f"{questions.name}, {name}", len(questions.rows))
    for expected in ("documents", "orders", "other"):
        for message in (r["question"] for r in questions.where(place=expected)):
            progress.step(message, len(misses))
            t = time.perf_counter()
            choice = await router.route(message, "employee")
            times.append((time.perf_counter() - t) * 1000)
            total += 1
            unsure += not choice.sure
            if choice.place == expected:
                correct += 1
            else:
                sure_misses += choice.sure
                p = "" if choice.probability is None else f" (p={choice.probability:.2f})"
                misses.append(f"   {expected} -> {choice.place}{p}: {message}")
    progress.finish(len(misses))
    print(f"\n{questions.name}, {name}: {correct}/{total} correct, unsure {unsure}x, sure but wrong {sure_misses}x, "
          f"median {statistics.median(times):.0f} ms")
    print("\n".join(misses) if misses else "   no misses")
    save_test_run(questions.name.replace("_", "-"), name, [ROUTE_PROMPT], {
        "right": correct, "total": total, "score": correct / total, "unsure": unsure,
        "sure_but_wrong": sure_misses, "median_s": statistics.median(times) / 1000}, misses=misses,
        questions=[questions], depends_on=[DATABASE])
    return not misses


async def check_routers(compare_fallback: bool) -> list[bool]:
    async with httpx.AsyncClient(timeout=60) as http:
        names = NameList(Services(http))
        await names.get()  # stop here if the SQL agent is off: without names the score is another one
        results = [await check_router(settings.QWEN_MODEL_NAME, Router(llm_builder(http), names, Overview.of(Services(http))), q)
                   for q in ROUTES]
        if compare_fallback:
            def fallback_llm(max_tokens: int, temperature: float) -> GatewayChat:
                return GatewayChat(
                    base_url=settings.OPENROUTER_URL, api_key=settings.OPENROUTER_API_KEY,
                    model=openrouter.MODEL, temperature=temperature, max_tokens=max_tokens,
                    http_async_client=http, include_response_headers=True)
            results += [await check_router(openrouter.MODEL, Router(fallback_llm, names, Overview.of(Services(http))), q) for q in ROUTES]
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare-fallback", action="store_true", help="also ask the fallback LLM on OpenRouter")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    with httpx.Client(timeout=60) as client:
        results = [
            check_guard(client, "input guard", "/input", "text", INPUT),
            check_guard(client, "SQL guard", "/sql", "sql", SQL),
        ]
    results += asyncio.run(check_routers(args.compare_fallback))
    print("\nNO MISSES" if all(results) else "\nTHERE WERE MISSES (see above)")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
