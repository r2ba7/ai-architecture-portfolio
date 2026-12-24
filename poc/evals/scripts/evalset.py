"""Test questions with their expected results: evals/questions/<area>/<name>.jsonl, one per line.

Every edit gives the file a new version in MLflow (prompt_tracking), and every score says which
version it was measured on. Git keeps the history of the files themselves.
"""

import json
from dataclasses import dataclass
from typing import Any

from prompt_tracking.data import eval_lines, eval_path
from prompt_tracking.settings import EVALS_DIR


@dataclass(frozen=True)
class EvalSet:
    name: str
    lines: list[str]  # what is recorded with the score: exactly what was asked
    rows: list[dict[str, Any]]

    def where(self, **values: Any) -> list[dict[str, Any]]:
        """The rows that have these values."""
        return [r for r in self.rows if all(r.get(k) == v for k, v in values.items())]


@dataclass(frozen=True)
class Case:
    key: str  # file and line, e.g. "sql_agent 12"; of a chat: file, chat and question
    row: dict[str, Any]


def final_cases(component: str) -> tuple[list[EvalSet], list[Case]]:
    """The test cases of a component's final run (evals/scripts/pick_final_samples.py), and the files they are from."""
    chosen = json.loads((EVALS_DIR / "gates" / "final_samples.json").read_text(encoding="utf-8"))[component]
    sets, cases = [], []
    for name, numbers in chosen.items():
        data = load(name)
        sets.append(data)
        for n in numbers:
            if isinstance(n, list):
                chat = data.rows[n[0] - 1]
                cases.append(Case(f"{name} {n[0]}.{n[1]}", {"role": chat["role"], **chat["turns"][n[1] - 1]}))
            else:
                cases.append(Case(f"{name} {n}", data.rows[n - 1]))
    return sets, cases


def load(name: str) -> EvalSet:
    lines = eval_lines(eval_path(name))
    return EvalSet(name, lines, [json.loads(line) for line in lines])
