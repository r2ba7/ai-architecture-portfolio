"""HTTP clients for the services the Chat Service calls."""

import json
from collections.abc import Callable

import httpx

from models.routes import Route, read_route, route_request
from sql_agent.schemas import AskOut, Example

from . import settings


class ServiceError(RuntimeError):
    """A service this request needs is down or failed."""

    def __init__(self, service: str, cause: Exception) -> None:
        super().__init__(f"{service} unavailable ({type(cause).__name__})")
        self.service = service


class Services:
    def __init__(self, http: httpx.AsyncClient) -> None:
        self.http = http

    async def _post(self, service: str, url: str, body: dict) -> httpx.Response:
        try:
            r = await self.http.post(url, json=body)
            r.raise_for_status()
            return r
        except httpx.HTTPError as e:
            raise ServiceError(service, e) from e

    async def is_safe(self, message: str) -> tuple[bool, float]:
        """(safe, probability of a prompt injection)."""
        r = await self._post("Guard Service", f"{settings.GUARD_URL}/input", {"text": message})
        verdict = r.json()
        return verdict["safe"], verdict["score"]

    async def route(self, message: str) -> tuple[Route, float, str]:
        """(route, probability, provider that decided)."""
        r = await self._post(
            "Decision Gateway", f"{settings.DECISION_GATEWAY_URL}/v1/decisions", route_request(message)
        )
        route, probability = read_route(r.json())
        return route, probability, r.headers.get("X-LLM-Provider", "unknown")

    async def embed_query(self, text: str) -> list[float]:
        r = await self._post(
            "Embedding Service", f"{settings.EMBEDDING_URL}/embed", {"texts": [text], "kind": "query"}
        )
        return r.json()["vectors"][0]

    async def rerank(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        """(position in documents, score), best first."""
        r = await self._post(
            "Reranker Service",
            f"{settings.RERANKER_URL}/rerank",
            {"query": query, "documents": documents, "top_k": len(documents)},
        )
        return [(x["index"], x["score"]) for x in r.json()["results"]]

    async def names(self) -> dict[str, list[str]]:
        """Every name in the sales database, by what it is."""
        try:
            r = await self.http.get(f"{settings.SQL_AGENT_URL}/names")
            r.raise_for_status()
            return r.json()["names"]
        except httpx.HTTPError as e:
            raise ServiceError("SQL Agent", e) from e

    async def ask_database(
        self, question: str, role: str, customer_id: str | None, example: Example | None,
        on_stage: Callable[[str], None],
    ) -> AskOut:
        """Answer from the sales database. role and customer_id decide which rows are visible."""
        body = {"question": question, "role": role, "customer_id": customer_id,
                "example": example.model_dump() if example else None}
        try:
            async with self.http.stream(
                "POST", f"{settings.SQL_AGENT_URL}/ask/stream", json=body,
                timeout=settings.SQL_AGENT_TIMEOUT_S,
            ) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    event = json.loads(line)
                    if event["type"] == "stage":
                        on_stage(event["stage"])
                    elif event["type"] == "done":
                        return AskOut.model_validate(event["result"])
                    else:
                        raise RuntimeError(event["detail"])
            raise RuntimeError("the answer was cut off")
        except (httpx.HTTPError, ValueError, RuntimeError) as e:
            raise ServiceError("SQL Agent", e) from e

    async def health(self, url: str) -> str:
        r = await self.http.get(f"{url}/health", timeout=5)
        r.raise_for_status()
        return r.json().get("status", "ok")
