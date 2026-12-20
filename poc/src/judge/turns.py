"""The saved answers to judge, with the evidence the assistant had when it wrote them."""

import json
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from psycopg import AsyncConnection

from chat.nodes import NodeStore

from . import settings
from .prompts import SCORE

# Not judged: blocked messages, small talk and failures have no answer to compare with anything, and
# an answer from memory alone used summaries that have changed since.
TO_JUDGE = """
SELECT h.conversation_id, h.turn, h.message, h.answer, h.feedback, h.metadata->'parts'
FROM memory.conversation_history h
JOIN memory.conversations c USING (conversation_id)
WHERE (c.ended_at IS NOT NULL OR c.last_active_at < now() - make_interval(hours => %(hours)s))
  AND h.metadata->>'outcome' IN ('answered', 'not_found', 'refused')
  AND EXISTS (SELECT 1 FROM jsonb_array_elements(h.metadata->'parts') p
              WHERE p->>'place' IN ('documents', 'orders'))
  AND NOT EXISTS (SELECT 1 FROM logs.judgements j
                  WHERE j.conversation_id = h.conversation_id AND j.turn = h.turn
                    AND j.model = %(model)s AND j.prompt_version = %(prompt)s)
ORDER BY h.created_at
LIMIT %(limit)s"""

EARLIER = """
SELECT message, answer FROM (
    SELECT turn, message, answer FROM memory.conversation_history
    WHERE conversation_id = %s AND turn < %s ORDER BY turn DESC LIMIT %s) latest
ORDER BY turn"""

STEPS = """
SELECT kind, prompt_id, input, output, error FROM logs.steps
WHERE conversation_id = %s AND turn = %s ORDER BY step"""


@dataclass(frozen=True)
class Turn:
    conversation_id: UUID
    turn: int
    message: str
    answer: str
    feedback: str | None
    questions: list[str]  # the message as the assistant understood it


async def to_judge(conn: AsyncConnection, limit: int | None, prompt_version: str) -> list[Turn]:
    rows = await (await conn.execute(TO_JUDGE, {
        "hours": settings.ABANDONED_AFTER_H, "model": settings.MODEL, "prompt": prompt_version,
        "limit": limit})).fetchall()
    return [Turn(*row[:5], [p["question"] for p in row[5]]) for row in rows]


def shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + SCORE.texts["cut"]


async def earlier(conn: AsyncConnection, turn: Turn) -> str:
    rows = await (await conn.execute(
        EARLIER, (turn.conversation_id, turn.turn, settings.EARLIER_TURNS))).fetchall()
    cut = settings.MAX_EARLIER_CHARS
    return "\n".join(f"User: {shorten(m, cut)}\nAssistant: {shorten(a, cut)}" for m, a in rows)


async def evidence(conn: AsyncConnection, store: NodeStore, turn: Turn) -> str:
    """The passages and the query results of this turn. If they don't all fit, each gets the same
    share, so that a long one can't push out the others."""
    steps = await (await conn.execute(STEPS, (turn.conversation_id, turn.turn))).fetchall()
    pieces = await _passages(store, steps)
    pieces += [_query(inputs, output) for kind, _, inputs, output, error in steps
               if kind == "sql_query" and not error]
    if not pieces:
        return ""
    share, room = {}, settings.MAX_EVIDENCE_CHARS
    for left, i in zip(range(len(pieces), 0, -1), sorted(range(len(pieces)), key=lambda i: len(pieces[i]))):
        share[i] = min(len(pieces[i]), room // left)
        room -= share[i]
    return "\n\n".join(shorten(p, share[i]) for i, p in enumerate(pieces))


async def _passages(store: NodeStore, steps: list[tuple[Any, ...]]) -> list[str]:
    """What the model was shown last in each document call, once."""
    shown: dict[tuple[str, int, tuple[str, ...]], str] = {}
    for kind, _, inputs, _, _ in steps:
        for source in inputs.get("sources", []) if kind == "llm" else []:
            key = (source["document_id"], source["version"], tuple(source["node_ids"]))
            if key in shown:
                continue
            nodes = await store.load(source["document_id"], source["version"])
            found = [nodes[i] for i in source["node_ids"] if i in nodes]
            if found:
                shown[key] = f"[Document] {' > '.join(found[0].heading_path)}\n" + "\n".join(n.text for n in found)
    return list(shown.values())


def _query(inputs: dict[str, Any], output: dict[str, Any]) -> str:
    rows = [" | ".join("NULL" if v is None else str(v) for v in row) for row in output["rows"]]
    more = f", the first {len(rows)} are shown" if output["row_count"] > len(rows) else ""
    return (f"[Database query] {inputs['purpose']}\n{inputs['sql']}\nResult: {output['row_count']} rows{more}\n"
            + "\n".join([" | ".join(output["columns"]), *rows]))


def as_list(questions: list[str]) -> str:
    return json.dumps(questions, ensure_ascii=False) if len(questions) > 1 else "".join(questions)
