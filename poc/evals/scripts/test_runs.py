"""Keeps everything about a test run, so that it never has to be repeated to look something up:

    evals/results/<component> <time>.jsonl   one line per case: the question, the answer, what the agent
                    was shown (passages, or tables, queries and results), every step with its input, output,
                    time and tokens, and whether it was right. Also attached to the run in MLflow.
    Langfuse        one trace per case with its steps, times, tokens, cost, prompt versions and scores. As in
                    the chat only numbers, names and random IDs: no questions, answers or SQL. Which case it
                    was is in its metadata ("sql_agent 12" = line 12 of evals/questions/sql/sql_agent.jsonl).

All traces of a run share one session. Nothing here can fail a test: what couldn't be saved is printed.
"""

import hashlib
import json
import re
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from mlflow import MlflowClient

from chat.trace import StepLog
from ops_assistant.config import settings
from ops_assistant.langfuse import Langfuse, _next_trace_id
from prompt_tracking.settings import MLFLOW_URL, PROMPT_TRACKING_URL

RUNS = Path(__file__).resolve().parents[1] / "results"


def slug(component: str) -> str:
    return component.lower().replace(" ", "-")


def attach(url: str | None, path: Path) -> None:
    """A file to the MLflow run that save_test_run returned."""
    found = re.search(r"/runs/(\w+)", url or "")
    if not found:
        print("   not attached in MLflow: the run was not saved there")
        return
    try:
        MlflowClient(MLFLOW_URL).log_artifact(found[1], str(path))
        print(f"   {path.name}: attached in MLflow")
    except Exception as e:
        print(f"   {path.name}: NOT attached in MLflow ({type(e).__name__}: {str(e)[:150]})")


def latest(component: str) -> Path:
    """The file of the component's latest run."""
    files = sorted(RUNS.glob(f"{slug(component)} *.jsonl"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit(f"No saved run of the {component} in {RUNS}")
    return files[-1]


class Scores:
    """Scores for traces that are already in Langfuse, sent together at the end."""

    def __init__(self) -> None:
        self._scores: list[tuple[str, str, float, str]] = []  # trace, name, value, type

    def add(self, trace: str, scores: dict[str, bool | float]) -> None:
        self._scores += [(trace, name, float(v), "BOOLEAN" if isinstance(v, bool) else "NUMERIC")
                         for name, v in scores.items()]

    def send(self) -> str:
        failed = 0
        with httpx.Client(base_url=settings.langfuse_base_url, timeout=30,
                          auth=(settings.langfuse_public_key, settings.langfuse_secret_key)) as http:
            for trace, name, value, kind in self._scores:
                try:
                    http.post("/api/public/scores", json={
                        "id": f"{name}-{trace}", "traceId": trace, "name": name,
                        "value": int(value) if kind == "BOOLEAN" else value, "dataType": kind}).raise_for_status()
                except httpx.HTTPError as e:
                    failed += 1
                    if failed == 1:
                        print(f"   Langfuse: score not saved: {type(e).__name__} "
                              f"{e.response.text[:200] if isinstance(e, httpx.HTTPStatusError) else ''}")
        return f"{len(self._scores) - failed}/{len(self._scores)} scores"


class TestRun:
    __test__ = False  # not a pytest class

    def __init__(self, component: str) -> None:
        self.component = component
        now = datetime.now()
        self.session = f"test {component} {now:%Y-%m-%d %H:%M}"
        RUNS.mkdir(parents=True, exist_ok=True)
        self.path = RUNS / f"{slug(component)} {now:%Y-%m-%d %H.%M.%S}.jsonl"
        self._sender = Langfuse()
        self._sender.start()
        self._scores = Scores()
        self.sent = 0
        try:
            known = httpx.get(f"{PROMPT_TRACKING_URL}/prompts", timeout=20).raise_for_status().json()
            self._versions = {(p["id"], p["fingerprint"]): p["version"] for p in known}
        except (httpx.HTTPError, KeyError, ValueError) as e:
            print(f"   no prompt versions ({type(e).__name__}), the fingerprints are saved")
            self._versions = {}

    def case(self, key: str, started_at: datetime, seconds: float, steps: Iterable[StepLog],
             scores: dict[str, bool], **saved: Any) -> None:
        """One test case, written at once. saved: its question, answer and whatever else belongs to it; only
        in the file, never in Langfuse. started_at: with its time zone, as Trace.started_at."""
        trace = hashlib.sha256(f"{self.session}:{key}".encode()).hexdigest()[:32]
        rows: list[dict[str, Any]] = []
        for step in sorted(steps, key=lambda s: s.started_ms):
            row = step.model_dump(mode="json")
            if row["llm"]:
                row["llm"]["prompt_version"] = self._versions.get(
                    (row["llm"]["prompt_id"], row["llm"]["prompt_fingerprint"]))
            rows.append(row)
        self.save({"key": key, "trace": trace, "started_at": started_at.isoformat(), "seconds": round(seconds, 3),
                   "scores": scores, **saved, "steps": rows})
        if not settings.langfuse_enabled:
            return
        _next_trace_id.set(int(trace, 16))
        self._sender._send_steps(
            f"test: {self.component}", started_at.isoformat(), rows, round(seconds * 1000),
            {"langfuse.trace.name": f"test: {self.component}", "session.id": self.session,
             "langfuse.trace.tags": ["test", self.component, "right" if all(scores.values()) else "wrong"]},
            {"case": key, "component": self.component})
        self.sent += 1
        self._scores.add(trace, scores)

    def save(self, line: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")

    def score(self, trace: str, scores: dict[str, bool]) -> None:
        """For a trace the Backend sent: ops_assistant.langfuse.trace_id."""
        self._scores.add(trace, scores)

    def close(self, url: str | None) -> None:
        """Sends what is left, then the scores. url: of the run in MLflow."""
        print(f"   every step saved in {self.path.name}")
        attach(url, self.path)
        if not settings.langfuse_enabled:
            print("   Langfuse: no keys, nothing sent")
            return
        if self._sender._provider:
            if not self._sender._provider.force_flush(60_000):
                print("   Langfuse: some traces could NOT be sent in time")
            self._sender._provider.shutdown()
        print(f"   Langfuse: {self.sent} traces, {self._scores.send()} (session: {self.session})")
