"""The one-step input flow, kept next to the input agent to compare them (INPUT_FLOW=one_step).

One LLM call with the memory: it rewrites the message so it stands on its own, splits it into
separate questions, and marks each one complete or not, with the question to ask the user if not.
A question that isn't complete goes back to the user, with what it asks for; the router places the
others (graph.py). With the message come the open question, if the assistant asked one, and the
names of the sales database in it. A short reply to the open question never gets here: the code
fills it in (handshake.py). Started as the flow of the 76/100 input test.

A question that needs both facts from the sales database and a company rule comes back as one item
of facts_and_rule: its goal (the user's whole question), the facts question and the rule question.
Code makes them two questions with that goal, so each goes to its own place; the model never has to
copy the goal twice. If the facts half is incomplete, the whole goal is asked back (ask_back_goals).
"""

from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field

from monitoring.track import stage
from sql_agent.llm import GatewayChat

from .llm_step import LLMStep
from .memory import Memory, repeats
from .prompts import ONE_STEP_PROMPT, REPEATS


Missing = Literal["", "product", "order", "customer", "supplier", "shipper", "employee", "date"]


class OneStepQuestion(BaseModel):
    question: str
    heading: str
    # The user's whole question, if this is one half of a facts_and_rule item. Set by code, never by
    # the model (not in its form).
    goal: str = ""
    # Binary: does the question name everything its answer depends on? If not, `ask` is what to
    # ask the user back, and the question goes to no place.
    complete: bool = True
    ask: str = ""
    asks_for: Missing = ""


class Asked(BaseModel):  # what the model fills in for a question: OneStepQuestion without its goal
    question: str
    heading: str
    complete: bool = True
    ask: str = ""
    asks_for: Missing = ""


class FactsAndRule(BaseModel):  # one question that needs facts from the sales database and a company rule
    goal: str
    facts: str
    rule: str
    heading: str
    # of the facts: does the message or the memory say which order, product, ... it is about?
    complete: bool = True
    ask: str = ""
    asks_for: Missing = ""


class Understood(BaseModel):
    refers_to: str  # it works out "it" and "they" before it rewrites
    facts_and_rule: list[FactsAndRule] = Field(default=[], max_length=6)  # first: it decides this before the rest
    questions: list[Asked] = Field(default=[], max_length=12)  # every other question

    def topics(self) -> list[OneStepQuestion]:
        """Each facts_and_rule item as two questions with its goal, then the other questions."""
        topics: list[OneStepQuestion] = []
        for f in self.facts_and_rule:
            facts, rule = f.facts.strip(), f.rule.strip()
            if not facts or not rule or _same(facts, rule):  # one question after all
                topics.append(OneStepQuestion(question=f.goal.strip() or facts or rule, heading=f.heading,
                                              complete=f.complete, ask=f.ask, asks_for=f.asks_for))
                continue
            goal = f.goal.strip() or facts
            topics += [OneStepQuestion(question=facts, heading=f.heading, goal=goal, complete=f.complete,
                                       ask=f.ask, asks_for=f.asks_for),
                       OneStepQuestion(question=rule, heading=f.heading, goal=goal)]
        topics += [OneStepQuestion(**q.model_dump()) for q in self.questions]
        seen: set[str] = set()
        return [t for t in topics if not (_key(t.question) in seen or seen.add(_key(t.question)))]


def _key(question: str) -> str:
    return question.strip(" ?.").lower()


def _same(a: str, b: str) -> bool:
    return _key(a) == _key(b)


ONE_STEP = ONE_STEP_PROMPT.with_output(Understood)


class OneStep:
    def __init__(self, build_llm: Callable[..., GatewayChat]) -> None:
        self._understand = LLMStep("understand", ONE_STEP, build_llm, 900)

    async def __call__(self, message: str, memory: Memory, given: str = "") -> list[OneStepQuestion]:
        """The message as complete questions, one per separate thing asked. If that fails, the message
        itself."""
        with stage("rewrite and split", earlier_turns=len(memory.turns)) as line:
            topics = await self._topics(message, memory, given)
            if repeated := repeats(" ".join(t.question for t in topics), message, memory):
                topics = await self._topics(message, memory, given, REPEATS.format(question=repeated))
                if repeats(" ".join(t.question for t in topics), message, memory):
                    topics = [OneStepQuestion(question=f"{repeated} {message.strip()}", heading="")]
            if not topics:
                line.set("ERROR", "gave no result, so the message is used as it is")
            elif len(topics) == 1:
                line.set("INFO", "not split")
            else:
                line.set("INFO", f"split into {len(topics)} questions")
        return topics or [OneStepQuestion(question=message, heading="")]

    async def _topics(self, message: str, memory: Memory, given: str, note: str = "") -> list[OneStepQuestion]:
        understood = await self._understand(
            {"previous": memory.previous, "earlier": memory.earlier, "turns": len(memory.turns)},
            memory=memory.as_text(), given=given, message=message, note=note)
        return [t for t in understood.topics() if t.question.strip()] if understood else []


def ask_back_goals(questions: list[OneStepQuestion]) -> list[OneStepQuestion]:
    """The halves of one goal are answered together or not at all: if one half is incomplete, the
    user is asked once, about the whole goal, and its other half waits for the reply."""
    waiting = {q.goal: q for q in questions if q.goal and not q.complete and q.ask.strip()}
    kept: list[OneStepQuestion] = []
    for q in questions:
        if q.goal not in waiting:
            kept.append(q)
        elif waiting[q.goal] is q:  # the incomplete half asks, with the whole goal as the request
            kept.append(q.model_copy(update={"question": q.goal}))
    return kept
