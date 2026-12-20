"""Test questions with their expected results: evals/<name>.jsonl, one per line.

Every edit gives the file a new version in MLflow (prompt_tracking), and every score says which
version it was measured on. Git keeps the history of the files themselves.
"""

import json
from dataclasses import dataclass
from typing import Any

from prompt_tracking.data import eval_lines
from prompt_tracking.settings import EVALS_DIR


@dataclass(frozen=True)
class EvalSet:
    name: str
    lines: list[str]  # what is recorded with the score: exactly what was asked
    rows: list[dict[str, Any]]

    def where(self, **values: Any) -> list[dict[str, Any]]:
        """The rows that have these values."""
        return [r for r in self.rows if all(r.get(k) == v for k, v in values.items())]


def load(name: str) -> EvalSet:
    lines = eval_lines(EVALS_DIR / f"{name}.jsonl")
    return EvalSet(name, lines, [json.loads(line) for line in lines])
