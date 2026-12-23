"""What the user said about themselves, kept as single facts (memory.user_facts in the Backend).

Written when a conversation ends or is compacted, in small steps, because a small model does one
plain thing per call better than several at once:

1. find:   one LLM call lists the facts the user said about themselves in the new turns, each with
           a short subject ("name", "job", "date format").
2. match:  code embeds each new fact and finds the closest fact already kept (and the ones found
           before it in this batch, so a correction in the same conversation also counts).
3. same?:  one LLM call per new fact: same subject as that closest fact? same -> the new fact
           replaces it (the latest wins); different -> it is added.

The Backend stores the result and keeps at most 20 facts per user. All of them go to the input
agent with every message, so it never has to search for who the user is.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from . import prompts
from .clients import Services
from .llm_step import LLMStep
from .memory import Turn, format_turns

class Fact(BaseModel):
    subject: str
    fact: str


class NewFacts(BaseModel):
    facts: list[Fact] = Field(max_length=10)  # the limit only stops a runaway output


class SameSubject(BaseModel):
    answer: Literal["same", "different"]


FIND_FACTS = prompts.FACTS_PROMPT.with_output(NewFacts)
SAME_SUBJECT = prompts.SAME_SUBJECT_PROMPT.with_output(SameSubject)


class KeptFact(Fact):
    fact_id: int


class FactChange(Fact):
    replaces: int | None = None  # fact_id of the kept fact it replaces; None: a new fact


@dataclass
class _Known:
    fact: Fact
    kept_id: int | None = None  # None: found in this batch
    change: FactChange | None = None  # what this batch changes about it


class UserFacts:
    def __init__(self, build_llm: Callable[..., ChatOpenAI], services: Services) -> None:
        self._find = LLMStep("find_facts", FIND_FACTS, build_llm, 500)
        self._same = LLMStep("same_subject", SAME_SUBJECT, build_llm, 60)
        self._services = services

    async def changes(self, kept: list[KeptFact], turns: list[Turn]) -> list[FactChange] | None:
        """What to change in the kept facts for the new turns, in order. None if the LLM gave no
        valid list; nothing is changed then."""
        if not turns:
            return []
        found = await self._find({"turns": len(turns), "kept": len(kept)}, turns=format_turns(turns))
        if found is None:
            return None
        new = [f for f in found.facts if f.fact.strip()]
        if not new:
            return []
        known = [_Known(fact=k, kept_id=k.fact_id) for k in kept]
        vectors = await self._services.embed_documents([_text(k.fact) for k in known] + [_text(f) for f in new])
        known_vectors, new_vectors = vectors[:len(known)], vectors[len(known):]
        changes: list[FactChange] = []
        for fact, vector in zip(new, new_vectors, strict=True):
            closest = _closest(vector, known_vectors)
            if closest is not None and await self._is_same(known[closest].fact, fact):
                entry = known[closest]
                if entry.change is None:
                    entry.change = FactChange(subject=fact.subject, fact=fact.fact, replaces=entry.kept_id)
                    changes.append(entry.change)
                else:  # found earlier in this batch: the later one wins
                    entry.change.subject, entry.change.fact = fact.subject, fact.fact
                entry.fact, known_vectors[closest] = fact, vector
            else:
                change = FactChange(subject=fact.subject, fact=fact.fact)
                changes.append(change)
                known.append(_Known(fact=fact, change=change))
                known_vectors.append(vector)
        return changes

    async def _is_same(self, kept: Fact, new: Fact) -> bool:
        """A failed call counts as different: the fact is added, nothing is lost."""
        result = await self._same({"kept": kept.fact, "new": new.fact}, kept=_text(kept), new=_text(new))
        return result is not None and result.answer == "same"


def _text(fact: Fact) -> str:
    return f"{fact.subject}: {fact.fact}"


def _closest(vector: list[float], others: list[list[float]]) -> int | None:
    if not others:
        return None
    matrix, v = np.asarray(others), np.asarray(vector)
    scores = matrix @ v / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(v) + 1e-12)
    return int(np.argmax(scores))
