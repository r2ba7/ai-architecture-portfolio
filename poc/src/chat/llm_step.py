"""One call in which the LLM fills in a form, recorded with the prompt it used."""

import asyncio
import logging
from collections.abc import Callable
from typing import Any

import openai
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from prompt_tracking.prompt import Prompt
from sql_agent.llm import GatewayChat

from .clients import ServiceError
from .trace import llm_use, prompt_log, trace

log = logging.getLogger("chat")


def template(prompt: Prompt) -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("system", prompt.system), ("human", prompt.user)])


class LLMStep:
    def __init__(
        self, name: str, prompt: Prompt, build_llm: Callable[..., GatewayChat], max_tokens: int,
        thinking: bool = False,
    ) -> None:
        if prompt.output is None:
            raise ValueError(f"{prompt.id} has no form to fill in")
        self.name, self.prompt = name, prompt
        self._template = template(prompt)
        self._model = build_llm(max_tokens, temperature=0)
        if thinking:  # Qwen's thinking phase, for this step only
            self._model = self._model.model_copy(
                update={"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}})
        self._llm = self._model.with_structured_output(
            prompt.output, method="json_schema", include_raw=True)

    async def __call__(self, logged: dict[str, Any], **inputs: str) -> BaseModel | None:
        """What the LLM filled in. None if its output was cut off.

        logged: the input as it goes into the trace, without the texts of sources."""
        messages = self._template.format_messages(**inputs)
        with trace().step("llm", self.name, **logged) as step:
            step.prompt = prompt_log(messages, self._model)
            try:
                # Counted while the LLM works, so that nobody waits for it.
                result, memory_tokens = await asyncio.gather(
                    self._llm.ainvoke(messages), self._count(messages, inputs.get("memory")))
            except openai.OpenAIError as e:
                raise ServiceError("LLM Gateway", e) from e
            use = step.llm = llm_use(result["raw"], self.prompt)
            if use.provider == "qwen":  # another model has other tokens
                use.memory_tokens = memory_tokens
            if result["parsed"] is None:
                log.warning("%s gave no valid result: %s", self.name, type(result["parsing_error"]).__name__)
                step.error = "no valid result"
                step.output = {"text": result["raw"].text}
            else:
                step.output = result["parsed"].model_dump(mode="json")
        return result["parsed"]

    async def _count(self, messages: list[BaseMessage], part: str | None) -> int | None:
        return await self._model.count_part(messages, part) if part else None
