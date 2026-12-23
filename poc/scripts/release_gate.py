"""Release gate: may this version go live? Yes only if every test suite in evals/release_gates.json
passes on exactly what is in the code now.

    uv run python scripts/release_gate.py                    check; exit code 1 if anything fails
    uv run python scripts/release_gate.py --set-from-latest  make the latest scores the new minimums

A suite passes when its latest run in MLflow
  1. has a score of at least its minimum,
  2. measured the prompt versions the code has now (prompt.<id> of the run), and
  3. used the data the code has now (data.<name> of the run: its questions, settings, models,
     documents and database, compared by fingerprint).
Otherwise the suite fails and says why: a lower score, or "run it again" when a prompt or data
changed since. "run" in the gates file picks the latest run with that name (e.g. the model),
when a suite was also run on another model.

Needs MLflow and prompt tracking (the prompt versions must be registered: restart prompt
tracking after changing a prompt) and PostgreSQL (documents and database fingerprints).
"""

import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from mlflow.tracking import MlflowClient
from progress import Progress

from prompt_tracking import settings
from prompt_tracking.catalog import PROMPTS
from prompt_tracking.data import LIVE, eval_data, eval_lines
from prompt_tracking.setup import setup
from prompt_tracking.store import DATA_VERSIONS

POC = Path(__file__).resolve().parents[1]
GATES = POC / "evals" / "release_gates.json"


def latest_run(client: MlflowClient, suite: str, run_name: str | None):
    experiment = client.get_experiment_by_name(suite)
    if experiment is None:
        return None
    query = "attributes.status = 'FINISHED'"
    if run_name:
        query += f" AND attributes.run_name = '{run_name}'"
    runs = client.search_runs([experiment.experiment_id], query,
                              order_by=["attributes.start_time DESC"], max_results=1)
    return runs[0] if runs else None


class Current:
    """The versions in the code now, looked up only when a run needs them."""

    def __init__(self, client: MlflowClient) -> None:
        self.client = client
        self._data: dict[str, str | None] = {}
        self._setup: dict[str, str] | None = None
        self._recorded: dict[tuple[str, str], str] | None = None
        self.prompts = {p.id: p.fingerprint for p in PROMPTS}
        self._prompt_versions: dict[str, dict[str, str]] = {}

    def prompt_version(self, prompt_id: str) -> str | None:
        """v<n> of the prompt's text in the code. None: not registered (restart prompt tracking)."""
        if prompt_id not in self.prompts:
            return None
        if prompt_id not in self._prompt_versions:
            self._prompt_versions[prompt_id] = {
                v.tags["fingerprint"]: f"v{v.version}"
                for v in self.client.search_prompt_versions(prompt_id) if "fingerprint" in v.tags}
        return self._prompt_versions[prompt_id].get(self.prompts[prompt_id])

    def data_fingerprint(self, name: str) -> str | None:
        if name not in self._data:
            self._data[name] = self._read(name)
        return self._data[name]

    def _read(self, name: str) -> str | None:
        if name in LIVE:
            return LIVE[name]().fingerprint
        for path in (settings.EVALS_DIR / f"{name}.jsonl", POC / "data" / f"{name}.jsonl"):
            if path.is_file():
                return eval_data(name, eval_lines(path)).fingerprint
        if self._setup is None:
            self._setup = {d.name: d.fingerprint for d in setup()}
        return self._setup.get(name)

    def recorded_fingerprint(self, name: str, version: str) -> str | None:
        if self._recorded is None:
            experiment = self.client.get_experiment_by_name(DATA_VERSIONS)
            runs = self.client.search_runs([experiment.experiment_id], "attributes.status = 'FINISHED'",
                                           max_results=5000) if experiment else []
            self._recorded = {(r.data.params["name"], f"v{r.data.params['version']}"): r.data.params["fingerprint"]
                              for r in runs}
        return self._recorded.get((name, version))


def check(gate: dict, run, current: Current) -> list[str]:
    """Why the suite fails; empty if it passes."""
    if run is None:
        return ["no run in MLflow"]
    problems = []
    score = run.data.metrics.get(gate.get("metric", "score"))
    if score is None:
        problems.append(f"the run has no {gate.get('metric', 'score')}")
    elif score < gate["minimum"]:
        problems.append(f"score {score:.3f} is below {gate['minimum']:.3f}")
    for key, version in run.data.params.items():
        if key.startswith("prompt."):
            prompt_id = key.removeprefix("prompt.")
            now = current.prompt_version(prompt_id)
            if now != version:
                problems.append(f"{prompt_id} is {now or 'not registered'} now, the run measured {version}: run it again")
        elif key.startswith("data."):
            name = key.removeprefix("data.")
            if current.recorded_fingerprint(name, version) != current.data_fingerprint(name):
                problems.append(f"{name} changed since the run ({version}): run it again")
    return problems


def set_from_latest(client: MlflowClient, gates: dict[str, dict]) -> None:
    for suite, gate in gates.items():
        run = latest_run(client, suite, gate.get("run"))
        if run is None or (score := run.data.metrics.get(gate.get("metric", "score"))) is None:
            print(f"{suite}: no score, minimum stays {gate['minimum']}")
            continue
        gate["minimum"] = math.floor(score * 10_000) / 10_000  # down: the run itself must pass
        print(f"{suite}: minimum {gate['minimum']}")
    GATES.write_text(json.dumps(gates, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    client = MlflowClient(settings.MLFLOW_URL)
    gates: dict[str, dict] = json.loads(GATES.read_text(encoding="utf-8"))
    if "--set-from-latest" in sys.argv:
        set_from_latest(client, gates)
        return
    current = Current(client)
    progress = Progress("release gate", len(gates))
    failed: dict[str, list[str]] = {}
    for suite, gate in gates.items():
        progress.step(suite, failed=len(failed))
        if problems := check(gate, latest_run(client, suite, gate.get("run")), current):
            failed[suite] = problems
    progress.finish(failed=len(failed))
    for suite in gates:
        print(f"{'FAIL' if suite in failed else 'pass'}  {suite}")
        for problem in failed.get(suite, []):
            print(f"      - {problem}")
    print(f"\n{len(gates) - len(failed)}/{len(gates)} suites pass: "
          f"{'may go live' if not failed else 'may NOT go live'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
