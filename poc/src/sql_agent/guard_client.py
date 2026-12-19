"""Client of the SQL guard model (Guard Service, SQLQueryShield).

An extra layer on top of the code guardrails. If it can't answer, nothing is executed.
"""

from dataclasses import dataclass
from typing import Protocol

import httpx

from . import settings


class GuardUnavailable(Exception):
    """The guard service can't be reached or gave an unusable answer: fail closed."""


@dataclass(frozen=True)
class GuardVerdict:
    safe: bool
    score: float


class SqlGuard(Protocol):
    async def check(self, sql: str) -> GuardVerdict: ...

    async def health(self) -> str: ...


class HttpSqlGuard:
    def __init__(self, http: httpx.AsyncClient, url: str = settings.SQL_GUARD_URL) -> None:
        self._http = http
        self._url = url

    async def check(self, sql: str) -> GuardVerdict:
        try:
            r = await self._http.post(
                f"{self._url}/sql", json={"sql": sql}, timeout=settings.SQL_GUARD_TIMEOUT_S
            )
            r.raise_for_status()
            body = r.json()
            # Both fields must agree before anything counts as safe.
            safe = body["safe"] is True and body["label"] == "SAFE"
            return GuardVerdict(safe, float(body["score"]))
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as e:
            raise GuardUnavailable(f"SQL guard service unavailable ({type(e).__name__})") from e

    async def health(self) -> str:
        r = await self._http.get(f"{self._url}/health", timeout=5)
        r.raise_for_status()
        return "ok"
