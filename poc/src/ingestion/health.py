"""Health gate: every dependency must be healthy before any ingestion work starts."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from fastapi import HTTPException, status

CHECK_TIMEOUT_S = 8.0


@dataclass(frozen=True)
class CheckResult:
    ok: bool
    detail: str


async def _run(check: Callable[[], Awaitable[str]]) -> CheckResult:
    try:
        return CheckResult(True, await asyncio.wait_for(check(), CHECK_TIMEOUT_S))
    except TimeoutError:
        return CheckResult(False, f"no answer within {CHECK_TIMEOUT_S:.0f}s")
    except Exception as e:  # any failure means "unhealthy"; the detail says why
        return CheckResult(False, f"{type(e).__name__}: {e}"[:300])


async def check_all(checks: dict[str, Callable[[], Awaitable[str]]]) -> dict[str, CheckResult]:
    results = await asyncio.gather(*(_run(c) for c in checks.values()))
    return dict(zip(checks, results))


def require_healthy(results: dict[str, CheckResult]) -> None:
    """Raise 503 naming every failed dependency."""
    failed = {name: r.detail for name, r in results.items() if not r.ok}
    if failed:
        names = ", ".join(failed)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            {"message": f"Ingestion unavailable: {names} not healthy", "failed": failed},
        )
