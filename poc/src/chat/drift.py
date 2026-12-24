"""Question drift: how close each new message is to the questions the tests use.

Every score was measured on the test questions (evals/, evals/questions/whole-system/input_flow.jsonl). If users start to
ask things that are far from all of them, the scores say less about what users get. So each
message is compared, in the background, with its closest test question (cosine of the embeddings),
and only that number goes to Prometheus: no text, no id.

The test questions are put in Qdrant by evals/scripts/index_test_questions.py. Without that collection
nothing is measured.
"""

import asyncio
import logging

from prometheus_client import Histogram
from qdrant_client import AsyncQdrantClient

from . import settings
from .clients import Services

log = logging.getLogger("chat")
NEAREST = Histogram(
    "assistant_question_nearest_test", "Cosine similarity of a message to its closest test question",
    buckets=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1))


class QuestionDrift:
    def __init__(self, qdrant: AsyncQdrantClient, services: Services) -> None:
        self.qdrant, self.services = qdrant, services
        self._running: set[asyncio.Task] = set()  # asyncio keeps only weak references
        self._missing_said = False  # say once that the collection is missing, not at every message

    def observe(self, message: str) -> None:
        """Returns at once: the answer never waits for this."""
        task = asyncio.create_task(self._observe(message))
        self._running.add(task)
        task.add_done_callback(self._running.discard)

    async def _observe(self, message: str) -> None:
        try:
            if not await self.qdrant.collection_exists(settings.TEST_QUESTIONS_COLLECTION):
                if not self._missing_said:
                    log.warning("No question drift: run evals/scripts/index_test_questions.py")
                    self._missing_said = True
                return
            self._missing_said = False
            points = (await self.qdrant.query_points(
                settings.TEST_QUESTIONS_COLLECTION, query=await self.services.embed_query(message),
                limit=1)).points
            if points:
                NEAREST.observe(points[0].score)
        except Exception as e:  # only a measurement: never breaks anything
            log.warning("Question drift not measured: %r", e)
