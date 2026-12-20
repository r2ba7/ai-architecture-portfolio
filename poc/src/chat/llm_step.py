"""One call in which the LLM fills in a form, recorded with the prompt it used."""

import logging
from collections.abc import Callable
from typing import Any

import openai
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from prompt_tracking.prompt import Prompt

from .clients import ServiceError
from .trace import llm_use, trace

log = logging.getLogger("chat")


def template(prompt: Prompt) -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("system", prompt.system), ("human", prompt.user)])


class LLMStep:
    def __init__(
        self, name: str, prompt: Prompt, build_llm: Callable[..., ChatOpenAI], max_tokens: int
    ) -> None:
        if prompt.output is None:
            raise ValueError(f"{prompt.id} has no form to fill in")
        self.name, self.prompt = name, prompt
        self._template = template(prompt)
        self._llm = build_llm(max_tokens, temperature=0).with_structured_output(
            prompt.output, method="json_schema", include_raw=True)

    async def __call__(self, logged: dict[str, Any], **inputs: str) -> BaseModel | None:
        """What the LLM filled in. None if its output was cut off.

        logged: the input as it goes into the trace, without the texts of sources."""
        messages = self._template.format_messages(**inputs)
        with trace().step("llm", self.name, **logged) as step:
            try:
                result = await self._llm.ainvoke(messages)
            except openai.OpenAIError as e:
                raise ServiceError("LLM Gateway", e) from e
            use = step.llm = llm_use(result["raw"], self.prompt)
            if "memory" in inputs:
                # The provider only counts the whole prompt, so this is the memory's share of it.
                sent = sum(len(m.text) for m in messages)
                use.memory_tokens = round(use.input_tokens * len(inputs["memory"]) / sent)
            if result["parsed"] is None:
                log.warning("%s gave no valid result: %r", self.name, result["parsing_error"])
                step.error = "no valid result"
                step.output = {"text": result["raw"].text}
            else:
                step.output = result["parsed"].model_dump(mode="json")
        return result["parsed"]
