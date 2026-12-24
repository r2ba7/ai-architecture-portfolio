"""HTTP clients for the services the Chat Service calls."""

import json
from collections.abc import Callable
from datetime import date

import httpx
from prometheus_client import Counter

from monitoring.track import headers
from sql_agent.schemas import AskOut, Example

from . import settings


# Outages: which service a request needed was down. Also when the answer still came (e.g. the
# other parts of a message were answered).
UNAVAILABLE = Counter("chat_service_unavailable", "Calls to a service that was down or failed", ["service"])


class ServiceError(RuntimeError):
    """A service this request needs is down or failed."""

    def __init__(self, service: str, cause: Exception) -> None:
        super().__init__(f"{service} unavailable ({type(cause).__name__})")
        self.service = service
        if not isinstance(cause, ValueError):  # a ValueError is a bad answer, not an outage
            UNAVAILABLE.labels(service).inc()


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

    async def embed_query(self, text: str) -> list[float]:
        r = await self._post(
            "Embedding Service", f"{settings.EMBEDDING_URL}/embed", {"texts": [text], "kind": "query"}
        )
        return r.json()["vectors"][0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        r = await self._post(
            "Embedding Service", f"{settings.EMBEDDING_URL}/embed", {"texts": texts, "kind": "document"}
        )
        return r.json()["vectors"]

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
        return (await self.names_and_today())[0]

    async def names_and_today(self) -> tuple[dict[str, list[str]], date]:
        """The names, and the date that counts as today: the SQL agent decides it for both agents."""
        try:
            r = await self.http.get(f"{settings.SQL_AGENT_URL}/names")
            r.raise_for_status()
            found = r.json()
            return found["names"], date.fromisoformat(found["today"])
        except httpx.HTTPError as e:
            raise ServiceError("SQL Agent", e) from e

    async def recent_messages(
        self, username: str, role: str, customer_id: str | None, conversation_id: str | None
    ) -> list[dict]:
        """The user's latest messages with their answers, from all their conversations, oldest
        first. The identity is the one the Backend sent with the question."""
        params = {"username": username, "role": role, "conversation_id": conversation_id,
                  "customer_id": customer_id}
        try:
            r = await self.http.get(f"{settings.BACKEND_URL}/internal/recent-messages",
                                    params={k: v for k, v in params.items() if v is not None})
            r.raise_for_status()
            return r.json()
        except httpx.HTTPError as e:
            raise ServiceError("Backend", e) from e

    async def summaries(
        self, username: str, role: str, customer_id: str | None, ids: list[str]
    ) -> dict[str, str]:
        """The summaries of these conversations of the user, by id. The vector DB has only the ids."""
        return (await self._backend("POST", "/internal/summaries", {
            "username": username, "role": role, "customer_id": customer_id, "ids": ids})).json()

    async def save_answered(self, role: str, questions: list[dict]) -> None:
        """Keep the texts of answered questions in PostgreSQL; the vector DB gets only their ids."""
        await self._backend("PUT", "/internal/answered", {"role": role, "questions": questions})

    async def answered(self, role: str, ids: list[str]) -> dict[str, dict]:
        """The texts of answered questions, by id: only what this role may be helped by."""
        return (await self._backend("POST", "/internal/answered/read", {"role": role, "ids": ids})).json()

    async def forget_answered(self, conversation_id: str) -> None:
        await self._backend("DELETE", f"/internal/answered/{conversation_id}", None)

    async def _backend(self, method: str, path: str, body: dict | None) -> httpx.Response:
        try:
            r = await self.http.request(method, f"{settings.BACKEND_URL}{path}", json=body)
            r.raise_for_status()
            return r
        except httpx.HTTPError as e:
            raise ServiceError("Backend", e) from e

    async def tables(self, role: str) -> list[dict]:
        """The tables this role may use, with descriptions and columns."""
        try:
            r = await self.http.get(f"{settings.SQL_AGENT_URL}/tables", params={"role": role})
            r.raise_for_status()
            return r.json()["tables"]
        except httpx.HTTPError as e:
            raise ServiceError("SQL Agent", e) from e

    async def documents(self) -> list[dict]:
        """Every document with its latest description, audience and live version."""
        try:
            r = await self.http.get(f"{settings.INGESTION_URL}/documents")
            r.raise_for_status()
            return r.json()
        except httpx.HTTPError as e:
            raise ServiceError("Ingestion Service", e) from e

    async def ask_database(
        self, question: str, role: str, customer_id: str | None, example: Example | None,
        on_stage: Callable[[str], None],
    ) -> AskOut:
        """Answer from the sales database. role and customer_id decide which rows are visible."""
        body = {"question": question, "role": role, "customer_id": customer_id,
                "example": example.model_dump() if example else None}
        try:
            async with self.http.stream(
                "POST", f"{settings.SQL_AGENT_URL}/ask/stream", json=body, headers=headers(),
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
