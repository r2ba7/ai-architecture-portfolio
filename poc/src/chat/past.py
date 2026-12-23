"""The memory the input agent can fetch: one summary per ended conversation of the user.

When a conversation ends, the Backend writes its summary (short lines: what the user said about
themselves, each answered question with its answer) and hands it over here.

save():  the whole summary is stored in Qdrant as ONE point with one vector, with its owner
         (username + role) and the time the conversation ended. A conversation's new summary
         replaces its old one.
fetch(): the ONE conversation that fits best:
         - topic: the MEMORY_CANDIDATES most similar summaries by embedding, reranked against the
           user's own message (a one-word topic barely tells summaries apart; the full question
           does), times a decay that halves every MEMORY_HALF_LIFE_DAYS days, so a newer
           conversation wins a close tie.
         - days: only conversations from the last so many days; without a topic, the newest.
         The conversation still going on is never searched: the input agent gets its older messages
         from the Backend's memory instead (input_agent.py).

Only the owner's own conversations are searched: every search is filtered by username and role,
which come from the login token.
"""

import time
from datetime import datetime
from uuid import UUID

from qdrant_client import AsyncQdrantClient, models

from . import settings
from .clients import ServiceError, Services
from .prompts import MEMORY_TEXTS

INDEXES = {"username": models.PayloadSchemaType.KEYWORD, "role": models.PayloadSchemaType.KEYWORD,
           "conversation_id": models.PayloadSchemaType.KEYWORD, "at": models.PayloadSchemaType.FLOAT}
DAY_S = 86_400


def as_text(payload: dict) -> str:
    return MEMORY_TEXTS["past"].format(
        date=datetime.fromtimestamp(payload["at"]).strftime("%Y-%m-%d"), summary=payload["summary"])


class PastConversations:
    def __init__(
        self, qdrant: AsyncQdrantClient, services: Services,
        collection: str = settings.SUMMARIES_COLLECTION,
    ) -> None:
        self.qdrant, self.services, self.collection = qdrant, services, collection

    async def open(self) -> None:
        if not await self.qdrant.collection_exists(self.collection):
            await self.qdrant.create_collection(self.collection, vectors_config=models.VectorParams(
                size=settings.EMBEDDING_DIM, distance=models.Distance.COSINE))
        info = await self.qdrant.get_collection(self.collection)
        for field, schema in INDEXES.items():
            if field not in info.payload_schema:
                await self.qdrant.create_payload_index(self.collection, field, field_schema=schema)

    # --- save ---

    async def save(self, conversation_id: UUID, username: str, role: str, summary: str,
                   at: datetime) -> None:
        """The conversation's summary replaces the one stored for it before. An empty one (only small
        talk) is not stored."""
        try:
            if not summary.strip():
                await self.qdrant.delete(self.collection, points_selector=models.PointIdsList(
                    points=[str(conversation_id)]), wait=True)
                return
            vector = (await self.services.embed_documents([summary]))[0]
            await self.qdrant.upsert(self.collection, [models.PointStruct(
                id=str(conversation_id), vector=vector,
                payload={"username": username, "role": role, "conversation_id": str(conversation_id),
                         "summary": summary, "at": at.timestamp()})], wait=True)
        except ServiceError:
            raise
        except Exception as e:  # the client raises several unrelated exception types
            raise ServiceError("Vector DB", e) from e

    # --- fetch ---

    async def fetch(self, username: str, role: str, topic: str = "", days: int = 0,
                    exclude: str | None = None, question: str = "") -> str:
        """The best-fitting earlier conversation, as text; empty if there is none.
        exclude: the conversation going on now. question: the user's message, for the reranker
        (the topic if not given)."""
        must = [models.FieldCondition(key="username", match=models.MatchValue(value=username)),
                models.FieldCondition(key="role", match=models.MatchValue(value=role))]
        must_not = [models.FieldCondition(key="conversation_id", match=models.MatchValue(value=exclude))] if exclude else []
        now = time.time()
        if days > 0:
            must.append(models.FieldCondition(key="at", range=models.Range(gte=now - days * DAY_S)))
        owner = models.Filter(must=must, must_not=must_not)
        try:
            if topic.strip():
                points = (await self.qdrant.query_points(
                    self.collection, query=await self.services.embed_query(topic), query_filter=owner,
                    limit=settings.MEMORY_CANDIDATES, with_payload=True)).points
                order = await self.services.rerank(question.strip() or topic,
                                                   [p.payload["summary"] for p in points]) if points else []
                age = lambda i: max(0.0, now - points[i].payload["at"]) / DAY_S  # noqa: E731
                best = sorted(order, reverse=True,
                              key=lambda x: x[1] * 0.5 ** (age(x[0]) / settings.MEMORY_HALF_LIFE_DAYS))
                ranked = [points[i] for i, _ in best]
            else:
                ranked, _ = await self.qdrant.scroll(
                    self.collection, scroll_filter=owner, limit=1,
                    order_by=models.OrderBy(key="at", direction=models.Direction.DESC), with_payload=True)
        except ServiceError:
            raise
        except Exception as e:
            raise ServiceError("Vector DB", e) from e
        return as_text(ranked[0].payload) if ranked else ""
