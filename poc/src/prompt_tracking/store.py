"""The only file that talks to MLflow. Everything here blocks, so call it from a thread."""

import difflib
import json
import os
import subprocess
import threading
from collections.abc import Iterable
from dataclasses import dataclass

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # read when mlflow is imported
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
# Its line has an emoji, which fails when the output of a Windows program goes to a file.
os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

import mlflow  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from mlflow.entities import Dataset, DatasetInput, Run  # noqa: E402

from . import settings  # noqa: E402
from .data import Data  # noqa: E402
from .prompt import Prompt  # noqa: E402

IN_USE = "in_use"  # alias of the version the code has now
DATA_VERSIONS = "data-versions"  # the experiment with one run per version of the data


@dataclass(frozen=True)
class Registered:
    id: str
    purpose: str
    version: int
    fingerprint: str
    new: bool  # registered just now


@dataclass(frozen=True)
class DataVersion:
    name: str
    version: int
    fingerprint: str
    lines: int
    changes: str  # since the version before
    url: str
    new: bool  # recorded just now


class PromptStore:
    def __init__(self) -> None:
        # Linking a prompt to a run uses this address, not the client's.
        mlflow.set_tracking_uri(settings.MLFLOW_URL)
        mlflow.set_registry_uri(settings.MLFLOW_URL)
        self._mlflow = MlflowClient(settings.MLFLOW_URL, settings.MLFLOW_URL)
        self._data_lock = threading.Lock()  # two requests must not give out the same number

    def sync(self, prompts: Iterable[Prompt]) -> list[Registered]:
        """A new version for every prompt whose text is new. One that went back to an earlier text
        gets that version again."""
        commit = _commit()
        registered = [self._register(p, commit) for p in prompts]
        ids = {r.id for r in registered}
        for known in self._mlflow.search_prompts():
            # Only a version knows its aliases, the prompt itself doesn't.
            if known.name not in ids and any(
                    IN_USE in (v.aliases or []) for v in self._mlflow.search_prompt_versions(known.name)):
                self._mlflow.delete_prompt_alias(known.name, IN_USE)  # removed from the code
        return registered

    def _register(self, prompt: Prompt, commit: str) -> Registered:
        known = self._versions(prompt.id)
        version, new = known.get(prompt.fingerprint), False
        if version is None:
            service, stage, _ = prompt.id.split(".")
            created = self._mlflow.register_prompt(
                prompt.id, prompt.full_text,
                commit_message=f"{'Changed' if known else 'First version'}, code at {commit}",
                tags={"fingerprint": prompt.fingerprint, "commit": commit})
            version, new = int(created.version), True
            for key, value in (("service", service), ("stage", stage), ("purpose", prompt.purpose)):
                self._mlflow.set_prompt_tag(prompt.id, key, value)
        self._mlflow.set_prompt_alias(prompt.id, IN_USE, version)
        return Registered(prompt.id, prompt.purpose, version, prompt.fingerprint, new)

    def _versions(self, prompt_id: str) -> dict[str, int]:
        """Version numbers by fingerprint."""
        if self._mlflow.get_prompt(prompt_id) is None:
            return {}
        return {v.tags["fingerprint"]: int(v.version)
                for v in self._mlflow.search_prompt_versions(prompt_id) if "fingerprint" in v.tags}

    def record_data(self, data: Data) -> DataVersion:
        """The version of this content: a new one, or the earlier one that had the same content."""
        with self._data_lock:
            experiment = self._experiment(DATA_VERSIONS)
            known = {int(r.data.params["version"]): r for r in self._mlflow.search_runs(
                [experiment], f"params.name = '{data.name}' AND attributes.status = 'FINISHED'", max_results=1000)}
            found = next((r for r in known.values() if r.data.params["fingerprint"] == data.fingerprint), None)
            before = next((r for r in known.values() if r.data.tags.get(IN_USE) == "yes"), None)
            if found is None:
                run = self._new_data_version(experiment, data, max(known, default=0) + 1, before)
            else:
                run = found
            if before is None or before.info.run_id != run.info.run_id:
                if before is not None:
                    self._mlflow.set_tag(before.info.run_id, IN_USE, "no")
                self._mlflow.set_tag(run.info.run_id, IN_USE, "yes")
        return DataVersion(
            data.name, int(run.data.params["version"]), data.fingerprint, len(data.lines),
            run.data.params["changes"], self._page(experiment, run.info.run_id), found is None)

    def _new_data_version(self, experiment: str, data: Data, version: int, before: Run | None) -> Run:
        changes, diff = "first version", ""
        if before is not None:
            old_version = before.data.params["version"]
            old = self._mlflow_text(before.info.run_id, "content.txt").split("\n")
            diff = "\n".join(difflib.unified_diff(
                old, data.lines, f"v{old_version}", f"v{version}", lineterm="", n=0))
            body = diff.splitlines()[2:]
            changes = (f"{sum(x.startswith('+') for x in body)} lines added, "
                       f"{sum(x.startswith('-') for x in body)} removed since v{old_version}")
        run_id = self._mlflow.create_run(
            experiment, run_name=f"{data.name} v{version}", tags={"commit": _commit()}).info.run_id
        for key, value in (("name", data.name), ("version", version), ("fingerprint", data.fingerprint),
                           ("lines", len(data.lines)), ("changes", changes), ("source", data.source)):
            self._mlflow.log_param(run_id, key, value)
        self._mlflow.log_text(run_id, "\n".join(data.lines), "content.txt")
        self._mlflow.log_text(run_id, diff or changes, "changes.txt")
        self._mlflow.log_inputs(run_id, datasets=[self._dataset(data, version)])
        self._mlflow.set_terminated(run_id)
        return self._mlflow.get_run(run_id)

    def _mlflow_text(self, run_id: str, path: str) -> str:
        return mlflow.artifacts.load_text(f"runs:/{run_id}/{path}")

    def _dataset(self, data: Data, version: int) -> DatasetInput:
        return DatasetInput(Dataset(
            name=data.name, digest=data.fingerprint, source_type="code",
            source=json.dumps({"from": data.source, "commit": _commit()}),
            profile=json.dumps({"version": version, "lines": len(data.lines)})))

    def _experiment(self, name: str) -> str:
        found = self._mlflow.get_experiment_by_name(name)
        return found.experiment_id if found else self._mlflow.create_experiment(name)

    def _page(self, experiment: str, run_id: str) -> str:
        return f"{settings.MLFLOW_URL}/#/experiments/{experiment}/runs/{run_id}"

    def save_run(
        self, test: str, name: str, prompts: dict[str, str], metrics: dict[str, float],
        used: dict[str, str | int | float | bool], misses: list[str],
        data: list[Data],
    ) -> str:
        """Save a test's score with the prompt versions it measured and the versions of the
        data it depends on. prompts: fingerprint by ID. Returns the address of its page."""
        versions = {}
        for prompt_id, fingerprint in prompts.items():
            version = self._versions(prompt_id).get(fingerprint)
            if version is None:
                raise LookupError(f"{prompt_id} {fingerprint} has no version: restart this service")
            versions[prompt_id] = version
        recorded = {d.name: self.record_data(d).version for d in data}
        experiment = self._experiment(test)
        run_id = self._mlflow.create_run(
            experiment, run_name=name, tags={"commit": _commit()}).info.run_id
        for key, value in {**used, **{f"prompt.{i}": f"v{v}" for i, v in versions.items()},
                           **{f"data.{n}": f"v{v}" for n, v in recorded.items()}}.items():
            self._mlflow.log_param(run_id, key, value)
        for prompt_id, version in versions.items():
            self._mlflow.link_prompt_version_to_run(
                run_id, self._mlflow.get_prompt_version(prompt_id, version))
        self._mlflow.log_inputs(run_id, datasets=[self._dataset(d, recorded[d.name]) for d in data])
        for key, value in metrics.items():
            self._mlflow.log_metric(run_id, key, value)
        self._mlflow.log_text(run_id, "\n".join(misses) or "none", "misses.txt")
        self._mlflow.set_terminated(run_id)
        return self._page(experiment, run_id)


def _commit() -> str:
    """Short hash, with + if files were changed since."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=settings.ROOT, capture_output=True, text=True,
                              timeout=10, check=True).stdout.strip()
    try:
        return git("rev-parse", "--short", "HEAD") + ("+" if git("status", "--porcelain", "-uno") else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"  # not a git checkout
