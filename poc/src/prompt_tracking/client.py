"""How the other services and the test scripts use prompt tracking. Plain HTTP, never raises."""

import asyncio
import logging
import time
from collections.abc import Iterable
from typing import Protocol

import httpx

from . import settings
from .prompt import Prompt

# Data other than test questions that has versions (data.py).
DOCUMENTS = "documents-in-use"
DATABASE = "northwind-database"

log = logging.getLogger("uvicorn.error")


class PromptVersions:
    """Version numbers by prompt ID and fingerprint, kept in memory so that nobody waits for them."""

    def __init__(self) -> None:
        self._known: dict[tuple[str, str], int] = {}
        self._asked = float("-inf")
        self._refreshing: asyncio.Task[None] | None = None

    def find(self, prompt_id: str, fingerprint: str) -> int | None:
        """None if it isn't known (yet): then it is looked up for the next time."""
        version = self._known.get((prompt_id, fingerprint))
        if version is None and time.monotonic() - self._asked >= settings.LOOKUP_EVERY_S:
            self._refreshing = asyncio.create_task(self.refresh())
        return version

    async def refresh(self) -> None:
        self._asked = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=settings.LOOKUP_TIMEOUT_S) as http:
                r = await http.get(f"{settings.PROMPT_TRACKING_URL}/prompts")
                r.raise_for_status()
                self._known = {(p["id"], p["fingerprint"]): p["version"] for p in r.json()}
        except (httpx.HTTPError, KeyError, ValueError) as e:
            log.warning("No prompt versions: %s", type(e).__name__)


class DataVersions:
    """The current version of the documents, the database, the models and the settings, kept in memory.
    Asked again in the background, so that nobody waits for it."""

    def __init__(self) -> None:
        self._known: dict[str, dict[str, int | str]] = {}
        self._asked = float("-inf")
        self._refreshing: asyncio.Task[None] | None = None

    def latest(self, name: str) -> dict[str, int | str | None]:
        """Version number and fingerprint."""
        if time.monotonic() - self._asked >= settings.LOOKUP_EVERY_S:
            self._refreshing = asyncio.create_task(self.refresh())
        return self._known.get(name) or {"version": None, "fingerprint": None}

    def find(self, name: str, fingerprint: str) -> int | None:
        """None if the current version is another one, or none is known."""
        known = self.latest(name)
        return known["version"] if known["fingerprint"] == fingerprint else None

    async def refresh(self) -> None:
        self._asked = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=settings.LOOKUP_TIMEOUT_S) as http:
                r = await http.get(f"{settings.PROMPT_TRACKING_URL}/data/in-use")
                r.raise_for_status()
                self._known = {d["name"]: {"version": d["version"], "fingerprint": d["fingerprint"]}
                               for d in r.json()}
        except (httpx.HTTPError, KeyError, ValueError) as e:
            log.warning("No data versions: %s", type(e).__name__)


class Questions(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def lines(self) -> list[str]: ...


async def data_changed(name: str) -> None:
    """Record a new version of the documents or the database after a change. If the service is off,
    it finds the change when it starts again."""
    try:
        async with httpx.AsyncClient(timeout=settings.DATA_TIMEOUT_S) as http:
            (await http.post(f"{settings.PROMPT_TRACKING_URL}/data/{name}")).raise_for_status()
    except httpx.HTTPError as e:
        log.warning("New version of %s not recorded yet: %s", name, type(e).__name__)


def _setup() -> list[dict]:
    from .setup import setup  # only tests need it; the services import this file too

    return [{"name": d.name, "source": d.source, "lines": d.lines} for d in setup()]


def save_test_run(
    test: str, name: str, prompts: Iterable[Prompt], metrics: dict[str, float],
    settings_used: dict[str, str | int | float | bool] | None = None, misses: Iterable[str] = (),
    questions: Iterable[Questions] = (), depends_on: Iterable[str] = (),
) -> str | None:
    """Save the score of a test in MLflow, with the versions of the prompts it measured and of the
    data it depends on: its questions, the models and settings, and DOCUMENTS or DATABASE if the
    answers come from there. Returns the address of the run; None if it wasn't saved."""
    body = {
        "test": test, "name": name, "metrics": metrics, "settings": settings_used or {},
        "prompts": [{"id": p.id, "fingerprint": p.fingerprint} for p in prompts],
        "misses": list(misses), "depends_on": list(depends_on),
        "setup": _setup(),
        "questions": [{"name": q.name, "lines": q.lines} for q in questions],
    }
    try:
        r = httpx.post(f"{settings.PROMPT_TRACKING_URL}/runs", json=body, timeout=120)
        r.raise_for_status()
    except httpx.HTTPStatusError as e:
        print(f"   NOT saved in MLflow: {e.response.text[:300]}")
    except httpx.HTTPError as e:
        print(f"   NOT saved in MLflow: the service is not reachable ({type(e).__name__})")
    else:
        print(f"   saved in MLflow: {r.json()['url']}")
        return r.json()["url"]
    return None
