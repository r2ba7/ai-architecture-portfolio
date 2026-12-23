"""Puts every test question in Qdrant, for question drift (chat/drift.py).

Run it again after any test file changed: the collection is built from scratch each time, so
questions that were taken out of the tests are gone from it too.

    uv run python scripts/index_test_questions.py

Needs the Embedding Service and Qdrant. The questions are the "message", "question" and "text"
of every line of evals/*.jsonl and of data/input_flow.jsonl. Only the text is stored, with the
file it came from.
"""

import asyncio
import json
import sys
import uuid
from pathlib import Path

import httpx
from progress import Progress
from qdrant_client import AsyncQdrantClient, models

from chat import settings

POC = Path(__file__).resolve().parents[1]
FILES = sorted((POC / "evals").glob("*.jsonl")) + [POC / "data" / "input_flow.jsonl"]
FIELDS = ("message", "question", "text")
BATCH = 32


def test_questions() -> dict[str, str]:
    """Question -> the first file it is in. The same question in two files counts once."""
    found: dict[str, str] = {}
    for path in FILES:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for field in FIELDS:
                if isinstance(text := row.get(field), str) and text.strip():
                    found.setdefault(" ".join(text.split()), path.name)
    return found


async def main() -> None:
    questions = test_questions()
    print(f"{len(questions)} different test questions in {len(FILES)} files")
    qdrant = AsyncQdrantClient(url=settings.QDRANT_URL, timeout=30)
    name = settings.TEST_QUESTIONS_COLLECTION
    if await qdrant.collection_exists(name):
        await qdrant.delete_collection(name)
    await qdrant.create_collection(name, vectors_config=models.VectorParams(
        size=settings.EMBEDDING_DIM, distance=models.Distance.COSINE))
    items = list(questions.items())
    progress = Progress("index test questions", len(items))
    async with httpx.AsyncClient(timeout=120) as http:
        for start in range(0, len(items), BATCH):
            batch = items[start:start + BATCH]
            for text, _ in batch:
                progress.step(text)
            # "query" on both sides: a message is compared with questions, not with passages.
            r = await http.post(f"{settings.EMBEDDING_URL}/embed",
                                json={"texts": [t for t, _ in batch], "kind": "query"})
            r.raise_for_status()
            await qdrant.upsert(name, wait=True, points=[
                models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"test-question:{text}")),
                                   vector=vector, payload={"question": text, "file": file})
                for (text, file), vector in zip(batch, r.json()["vectors"], strict=True)])
    progress.finish()
    count = (await qdrant.count(name)).count
    await qdrant.close()
    print(f"{count} test questions in {name}")
    if count != len(items):
        sys.exit(f"Expected {len(items)}")


if __name__ == "__main__":
    asyncio.run(main())
