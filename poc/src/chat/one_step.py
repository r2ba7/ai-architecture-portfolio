"""The one-step input flow, kept next to the input agent to compare them (INPUT_FLOW=one_step).

One LLM call with the memory: it rewrites the message so it stands on its own, splits it into
separate questions, and marks each one complete or not, with the question to ask the user if not.
A question that isn't complete goes back to the user, with what it asks for; the router places the
others (graph.py). With the message come the open question, if the assistant asked one, and the
names of the sales database in it. A short reply to the open question never gets here: the code
fills it in (handshake.py). Started as the flow of the 76/100 input test.
"""

from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field

from monitoring.track import stage
from sql_agent.llm import GatewayChat

from .llm_step import LLMStep
from .memory import Memory, repeats
from .prompts import ONE_STEP_PROMPT, REPEATS


class OneStepQuestion(BaseModel):
    question: str
    heading: str
    # Binary: does the question name everything its answer depends on? If not, `ask` is what to
    # ask the user back, and the question goes to no place.
    complete: bool = True
    ask: str = ""
    asks_for: Literal["", "product", "order", "customer", "supplier", "shipper", "employee", "date"] = ""


class Understood(BaseModel):
    refers_to: str  # it works out "it" and "they" before it rewrites
    questions: list[OneStepQuestion] = Field(min_length=1, max_length=12)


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
        return [t for t in understood.questions if t.question.strip()] if understood else []
