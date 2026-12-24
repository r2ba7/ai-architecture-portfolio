"""The saved answers the user judge hasn't judged yet."""

from dataclasses import dataclass
from uuid import UUID

from psycopg import AsyncConnection

from . import settings

# Not judged: blocked messages, small talk and failures. They hold no answer a user would rate.
TO_JUDGE = """
SELECT h.conversation_id, h.turn, h.message, h.answer, h.feedback
FROM memory.conversation_history h
JOIN memory.conversations c USING (conversation_id)
WHERE (c.ended_at IS NOT NULL OR c.last_active_at < now() - make_interval(hours => %(hours)s))
  AND h.metadata->>'outcome' IN ('answered', 'not_found', 'refused', 'clarify')
  AND NOT EXISTS (SELECT 1 FROM logs.judgements j
                  WHERE j.conversation_id = h.conversation_id AND j.turn = h.turn
                    AND j.model = %(model)s AND j.prompt_version = %(prompt)s)
ORDER BY h.created_at
LIMIT %(limit)s"""


@dataclass(frozen=True)
class Turn:
    conversation_id: UUID
    turn: int
    message: str
    answer: str
    feedback: str | None


async def to_judge(conn: AsyncConnection, limit: int | None, prompt_version: str) -> list[Turn]:
    rows = await (await conn.execute(TO_JUDGE, {
        "hours": settings.ABANDONED_AFTER_H, "model": settings.MODEL, "prompt": prompt_version,
        "limit": limit})).fetchall()
    return [Turn(*row) for row in rows]
