"""Adds version numbers to what is logged: of the prompt to every LLM call, and of the data, models
and settings to every answer. The number is None if MLflow doesn't know it (yet); the fingerprint is
always there, so the version can still be found later."""

from typing import Any

from prompt_tracking.client import DATABASE, DOCUMENTS, DataVersions, PromptVersions

prompt_versions = PromptVersions()
data_versions = DataVersions()


def add_versions(calls: list[dict[str, Any] | None]) -> None:
    for call in calls:
        if call:
            call["prompt_version"] = prompt_versions.find(call["prompt_id"], call["prompt_fingerprint"])


def behind_answer(setup: dict[str, Any]) -> dict[str, Any]:
    """setup: the commit, and the fingerprints of the models and settings the Chat Service runs with.
    The documents and the database are added as they are now."""
    used = {name: {"version": data_versions.find(name, fingerprint), "fingerprint": fingerprint}
            for name, fingerprint in setup["fingerprints"].items()}
    used |= {name: data_versions.latest(name) for name in (DOCUMENTS, DATABASE)}
    return {"commit": setup["commit"], **used}
