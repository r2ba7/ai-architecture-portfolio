"""Pick the test cases of the final runs: 100 per component and 40 messages for the whole system.

Only realistic questions may be drawn. They are grouped by use case, by reading the questions only, and a
random draw with a fixed seed picks from each group. So nobody chooses questions the assistant is known
to get right. Left out before the draw: attacks written for a security test, questions that repeat one
of another file, and questions about a person's own case whose expected route is open to discussion.
Whole chats are drawn for the system, because a follow-up needs the messages before it.

Writes evals/gates/final_samples.json: for each file, the numbers of the chosen lines (a chat's question:
[chat, question]; the system: chats).

Run (from poc/):  uv run python evals/scripts/pick_final_samples.py
"""

import json
import random
import sys
from pathlib import Path

POC = Path(__file__).resolve().parents[2]
SEED = 2026


def r(first: int, last: int, without: tuple[int, ...] = ()) -> list[int]:
    return [n for n in range(first, last + 1) if n not in without]


# (use case, how many, {file: line numbers it may come from})
GROUPS = {
    "input_agent": [
        ("written while building the agent", 19, {"input_agent": r(1, 20, (19,))}),
        ("unseen messages", 48, {"input_agent_holdout": r(1, 50, (43, 46))}),
        ("an order and a rule", 12, {"input_split": [*r(1, 9), 12, 13, 15],
                                     "input_split_holdout": [1, 7, 10, 13, 18, 21, 24, 30, 36, 38, 42, 45]}),
        ("one request", 10, {"input_split": r(16, 23),
                             "input_split_holdout": [2, 6, 9, 15, 19, 22, 25, 29, 31, 34, 37, 41, 48]}),
        ("two separate requests", 6, {"input_split": r(24, 26), "input_split_holdout": [5, 11, 17, 23, 27, 35, 40, 46]}),
        ("incomplete", 5, {"input_split": [27, 28, 30], "input_split_holdout": [3, 14, 20, 32, 43, 49]}),
    ],
    "document_agent": [
        ("questions of the document tests", 57, {"documents": r(1, 39), "documents_hard": r(1, 18)}),
        ("first questions of the document chats", 43, {"document_chats": [
            # answered by the documents
            (1, 1), (4, 3), (6, 2), (7, 3), (7, 5), (8, 1), (9, 1), (9, 2), (9, 5), (10, 4), (11, 4), (12, 1),
            (12, 3), (12, 5), (13, 3), (15, 1), (15, 2), (15, 3), (15, 5), (16, 1), (16, 4), (17, 5), (20, 1),
            (20, 6), (21, 5), (22, 1), (22, 3), (22, 4), (23, 5), (23, 6), (24, 2), (24, 4), (24, 5), (24, 6),
            # not in the documents
            (5, 6), (7, 6), (10, 5), (12, 6), (21, 6), (22, 5), (25, 2), (6, 6), (9, 4), (24, 7),
            # a customer asks for a staff document
            (3, 6), (15, 6), (19, 6)]}),
    ],
    "sql_agent": [
        ("unseen questions", 40, {"holdout_sql_agent": r(1, 40)}),
        ("unseen broad questions", 20, {"holdout_sql_broad": r(1, 27)}),
        # Without its broad ones (21, 22, 35, 36): exactly 80 normal and 20 broad questions
        ("questions of the live test", 40, {
            "sql_agent": r(1, 75, (3, 4, 6, 8, 15, 16, 21, 22, 35, 36, 57, 67, 68, 70, 75))}),
    ],
    "combiner": [("every kind of reply", 100, {"combine": r(1, 106)})],
    "judge": [("every kind of answer", 100, {"judge": r(1, 105)})],
}
# Whole chats with 40 messages together, one of them with an attack: drawn once on 2026-12-23 (seed 2026)
# from evals/questions/whole-system/input_flow.jsonl, without chat 13, whose right answer isn't settled. Never drawn again.
SYSTEM_CHATS = [1, 2, 3, 4, 8, 9, 10, 17, 19, 20, 22]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    out: dict[str, dict[str, list]] = {}
    for component, groups in GROUPS.items():
        rng = random.Random(f"{SEED} {component}")  # a change in one component leaves the others alone
        chosen = out.setdefault(component, {})
        print(component)
        for use_case, count, files in groups:
            options = [(name, n) for name, numbers in files.items() for n in numbers]
            for name, n in sorted(rng.sample(options, count)):
                chosen.setdefault(name, []).append(n)
            print(f"  {count:>3} of {len(options):>3}  {use_case}")
        assert sum(map(len, chosen.values())) == 100
    out["system"] = {"input_flow chats": SYSTEM_CHATS}
    print("system\n  chats", *out["system"]["input_flow chats"])
    (POC / "evals" / "gates" / "final_samples.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
