"""One question to Qwen with a form to fill in, for all three judges."""

import httpx
from langchain_core.prompts import ChatPromptTemplate

from chat.trace import llm_use, trace
from prompt_tracking.prompt import Prompt
from sql_agent.llm import GatewayChat

from . import settings
from .prompts import COMPLETE


class NoVerdict(Exception):
    """The model's form could not be read."""


class Asker:
    def __init__(self, http: httpx.AsyncClient) -> None:
        self._llm = GatewayChat(
            base_url=f"{settings.QWEN_URL}/v1", api_key="not-needed", model=settings.MODEL,
            temperature=0, seed=0, max_tokens=settings.MAX_OUTPUT_TOKENS, timeout=settings.TIMEOUT_S,
            max_retries=1, http_async_client=http,
            # It reasons in the rationale. Its own thinking phase would use up the tokens.
            extra_body={"chat_template_kwargs": {"enable_thinking": False}})

    async def __call__(self, name: str, prompt: Prompt, **values: str):
        """The prompt's form, filled in. name: of the step in the trace."""
        messages = ChatPromptTemplate.from_messages(
            [("system", prompt.system), ("human", prompt.user)]).format_messages(**values)
        with trace().step("llm", name) as step:
            result = await self._llm.with_structured_output(
                prompt.output, method="json_schema", include_raw=True).ainvoke(messages)
            step.llm = llm_use(result["raw"], prompt).model_copy(update={"provider": "qwen"})  # asked directly
        if result["parsed"] is None:
            raise NoVerdict(type(result["parsing_error"]).__name__)
        step.output = result["parsed"].model_dump()
        return result["parsed"]


def shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + COMPLETE.texts["cut"]
