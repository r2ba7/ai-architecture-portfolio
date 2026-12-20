"""Adds the version number of its prompt to every LLM call, before it is logged."""

from typing import Any

from prompt_tracking.client import PromptVersions

versions = PromptVersions()


def add_versions(calls: list[dict[str, Any] | None]) -> None:
    """None stays in prompt_version if MLflow doesn't know it; the fingerprint is always there."""
    for call in calls:
        if call:
            call["prompt_version"] = versions.find(call["prompt_id"], call["prompt_fingerprint"])
