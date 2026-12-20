"""Numbers of a web service for Prometheus, at GET /metrics.

    app = FastAPI(...)
    measure(app)

Labels are the route as written in the code (/answered/{conversation_id}), never the address that
was called, so that no id or text gets into Prometheus.
"""

import time

from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from starlette.types import ASGIApp, Message, Receive, Scope, Send

PATH = "/metrics"
NOT_COUNTED = {PATH, "/health", "/api/health"}  # asked by programs, all the time
SECONDS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 40, 60, 120, 240)

REQUESTS = Counter("http_requests", "Requests answered", ["method", "route", "status"])
DURATION = Histogram("http_request_seconds", "Until the last byte of the answer", ["method", "route"],
                     buckets=SECONDS)
RUNNING = Gauge("http_requests_running", "Requests being answered now")


class _Measure:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] in NOT_COUNTED:
            return await self.app(scope, receive, send)
        status = 500  # if the service breaks before it answers

        async def note_status(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        start = time.perf_counter()
        RUNNING.inc()
        try:
            await self.app(scope, receive, note_status)
        finally:
            RUNNING.dec()
            route = getattr(scope.get("route"), "path", "unknown")
            REQUESTS.labels(scope["method"], route, status).inc()
            DURATION.labels(scope["method"], route).observe(time.perf_counter() - start)


def measure(app: FastAPI) -> None:
    app.add_middleware(_Measure)

    @app.get(PATH, include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
