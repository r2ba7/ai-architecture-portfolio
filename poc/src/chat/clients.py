"""HTTP clients for the services the Chat Service calls."""

import httpx

from models.routes import Route, read_route, route_request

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

    async def health(self, url: str) -> str:
        r = await self.http.get(f"{url}/health", timeout=5)
        r.raise_for_status()
        return r.json().get("status", "ok")
