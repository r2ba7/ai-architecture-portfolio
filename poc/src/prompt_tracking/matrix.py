"""The metrics matrix: one row per component's test and one for the whole system, from the latest
run of each in MLflow.

    publish()   for Grafana (the gauge assistant_matrix), called by this service whenever a score is saved
    markdown()  for the architecture document, written by evals/scripts/metrics_matrix.py
"""

import json
from dataclasses import dataclass, field
from datetime import datetime

from mlflow import MlflowClient
from prometheus_client import Gauge

from models import settings as model_settings
from models.qwen.layout import cache_layout
from ops_assistant.config import ANSWER_BUDGET_S, DOCUMENT_AGENT_BUDGET_S, HOP_BUDGETS_S

from . import settings

GATES = settings.EVALS_DIR / "gates" / "release_gates.json"
MATRIX = Gauge("assistant_matrix", "Latest test run of each component", ["component", "metric"])


@dataclass(frozen=True)
class Row:
    component: str
    suite: str  # the MLflow experiment
    run: str | None = None  # only runs with this name
    score: str = "score"
    total: str = "total"
    gated: bool = True  # the gate of this suite is about this score
    budget: float | None = None  # seconds, for P95
    judged: str | None = None  # the suite of the judge that scored this component's answers, offline


# The final runs: 100 cases per component, 40 messages for the whole system (evals/gates/final_samples.json).
ROWS = (
    Row("Input agent", "final-input-agent", budget=HOP_BUDGETS_S["input_agent"]),
    Row("Document agent", "final-document-agent", budget=DOCUMENT_AGENT_BUDGET_S, judged="judge-document-agent"),
    Row("SQL agent", "final-sql-agent", budget=HOP_BUDGETS_S["sql_agent"], judged="judge-sql-agent"),
    Row("Combiner", "final-combiner", run="qwen", budget=HOP_BUDGETS_S["combine"]),
    Row("Judges of the two agents", "final-judge"),  # offline, so without a time
    Row("Whole system, routing", "final-whole-system", budget=ANSWER_BUDGET_S),
    Row("Whole system, answers", "final-whole-system", score="answer_score", total="answers_total", gated=False,
        budget=ANSWER_BUDGET_S),
    Row("Whole system, routing and answers", "final-whole-system", score="system_score", gated=False,
        budget=ANSWER_BUDGET_S),
)

# Column -> metric of the run. The names are those of evals/scripts/hop_metrics.py and test_sql_agent.py.
COLUMNS = {
    "P50 (s)": "hop_p50_s", "P95 (s)": "hop_p95_s", "LLM calls": "llm_calls_per_question",
    "Tokens in": "input_tokens_per_question", "Tokens cached": "cached_input_tokens_per_question",
    "Tokens out": "output_tokens_per_question", "Context P95": "context_tokens_p95",
    "Cost ($)": "cost_usd_per_question", "Failed steps": "failed_steps",
}
# Metric of the judge's run, for the component whose answers it scored.
JUDGED = {"Faithful": "faithful", "Relevant": "relevant", "Complete": "complete"}
ORDER = ("Score", "Gate", "Tests", *JUDGED, "P50 (s)", "P95 (s)", "Budget (s)", "LLM calls", "Tokens in", "Tokens cached",
         "Tokens out", "Context P95", "KV P95 (MiB)", "Cost ($)", "Failed steps")


@dataclass
class Measured:
    row: Row
    values: dict[str, float] = field(default_factory=dict)  # by column; missing: not measured
    steps: dict[str, tuple[float, float]] = field(default_factory=dict)  # P50 and P95 per step
    measured_at: datetime | None = None
    url: str = ""


def _kv_mib_per_token() -> float | None:
    try:
        return cache_layout(model_settings.QWEN_GGUF_PATH).kv_bytes_per_token / 2 ** 20
    except (OSError, ValueError):
        return None


def read() -> list[Measured]:
    client = MlflowClient(settings.MLFLOW_URL)
    gates = json.loads(GATES.read_text(encoding="utf-8")) if GATES.is_file() else {}
    per_token = _kv_mib_per_token()
    return [_measured(client, row, gates, per_token) for row in ROWS]


def _measured(client: MlflowClient, row: Row, gates: dict, per_token: float | None) -> Measured:
    out = Measured(row)
    if row.gated and row.suite in gates:
        out.values["Gate"] = gates[row.suite]["minimum"]
    if row.budget is not None:
        out.values["Budget (s)"] = row.budget
    if row.judged and (judge := client.get_experiment_by_name(row.judged)) and (found := client.search_runs(
            [judge.experiment_id], "attributes.status = 'FINISHED'", order_by=["attributes.start_time DESC"], max_results=1)):
        scores = found[0].data.metrics
        out.values |= {column: scores[name] for column, name in JUDGED.items() if name in scores}
    experiment = client.get_experiment_by_name(row.suite)
    if experiment is None:
        return out
    query = "attributes.status = 'FINISHED'" + (f" AND attributes.run_name = '{row.run}'" if row.run else "")
    runs = client.search_runs([experiment.experiment_id], query, order_by=["attributes.start_time DESC"], max_results=1)
    if not runs or row.score not in runs[0].data.metrics:
        return out
    run, m = runs[0], runs[0].data.metrics
    out.measured_at = datetime.fromtimestamp(run.info.start_time / 1000)
    out.url = f"{settings.MLFLOW_URL}/#/experiments/{experiment.experiment_id}/runs/{run.info.run_id}"
    out.values |= {"Score": m[row.score], **({"Tests": m[row.total]} if row.total in m else {}),
                   **{column: m[name] for column, name in COLUMNS.items() if name in m}}
    if per_token and m.get("context_tokens_p95"):
        out.values["KV P95 (MiB)"] = m["context_tokens_p95"] * per_token
    out.steps = {name: (m[key], m[f"{name}_p95_s"]) for key in m if key.endswith("_p50_s")
                 and (name := key.removesuffix("_p50_s")) != "hop" and f"{name}_p95_s" in m}
    return out


def publish(rows: list[Measured]) -> None:
    MATRIX.clear()  # a number the latest run doesn't have must not stay from an earlier one
    for r in rows:
        # A test without a run still has its row, with 0 tests.
        for column, value in ({"Tests": 0} | r.values).items():
            MATRIX.labels(r.row.component, column).set(value)


def _text(column: str, value: float | None) -> str:
    if value is None:
        return "–"
    if column in ("Score", "Gate", "Faithful", "Complete"):
        return f"{value:.1%}"
    if column == "Cost ($)":
        return f"{value:.5f}"
    if column in ("P50 (s)", "P95 (s)", "Budget (s)", "LLM calls", "Relevant"):
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:,.0f}"


def markdown(rows: list[Measured]) -> str:
    lines = ["# Metrics matrix", "",
             "Written by `poc/evals/scripts/metrics_matrix.py` from the latest run of each test in MLflow. "
             "Don't edit it by hand.", "",
             "| Component | " + " | ".join(ORDER) + " | Measured |",
             "|---|" + "---:|" * len(ORDER) + "---|"]
    for r in rows:
        when = f"{r.measured_at:%Y-%m-%d %H:%M}" if r.measured_at else "not run yet"
        lines.append(f"| {r.row.component} | " + " | ".join(_text(c, r.values.get(c)) for c in ORDER) + f" | {when} |")
    lines += ["", "- **Score**: share of test cases that are right. **Gate**: the minimum for a release "
              "(`poc/evals/gates/release_gates.json`).",
              "- **Faithful, Relevant, Complete**: from the judges, offline, on the answers of the component's run: share of "
              "answers whose every statement is in the context, how well they fit the question (0 to 1), and share "
              "with every part answered. The judges' time is in none of the other columns.",
              "- **P50, P95**: time per question of the whole component. **Budget**: proposed limit for P95.",
              "- **Tokens, LLM calls, cost**: average per question; cost is estimated as if the model were hosted.",
              "- **Context (tokens), KV**: what one call on Qwen holds in the GPU cache, P95.",
              "- **–**: not measured in the latest run.", "", "## Time per step", "",
              "| Component | Step | P50 (s) | P95 (s) |", "|---|---|---:|---:|"]
    seen: set[str] = set()
    for r in rows:
        if not r.steps or r.url in seen:  # the system's rows share one run
            continue
        seen.add(r.url)
        for name, (p50, p95) in sorted(r.steps.items(), key=lambda x: -x[1][1]):
            lines.append(f"| {r.row.component} | {name} | {p50:.2f} | {p95:.2f} |")
    return "\n".join(lines) + "\n"
