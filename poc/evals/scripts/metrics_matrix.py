"""Writes capstone/metrics.md: the latest score and numbers of every component and the whole system.

Needs MLflow (uv run prompt-tracking-svc). It only reads: run the tests first for new numbers.
Run (from poc/):  uv run python evals/scripts/metrics_matrix.py
"""

import sys
from pathlib import Path

from prompt_tracking.matrix import markdown, read

OUT = Path(__file__).resolve().parents[3] / "capstone" / "metrics.md"


def main() -> None:
    rows = read()
    OUT.write_text(markdown(rows), encoding="utf-8")
    for r in rows:
        score = r.values.get("Score")
        print(f"{r.row.component:<36}{'not run yet' if score is None else f'{score:.1%}'}"
              f"{'' if 'P95 (s)' in r.values or score is None else '   (no time, tokens or cost yet: run its test again)'}")
    print(f"written to {OUT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
