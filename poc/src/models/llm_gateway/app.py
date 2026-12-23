"""LLM Gateway: the single entry point to the LLMs.

POST /v1/chat/completions (OpenAI-compatible, so LangChain / LangGraph can use it as a
normal ChatOpenAI endpoint, streaming included):  Qwen (llama-server) -> OpenRouter
    A request with the header X-LLM-Provider: openrouter goes to OpenRouter only (the combine step).

POST /v1/tokens/part  how many tokens of a prompt belong to one part of it, e.g. the memory.

Decision models have their own gateway (models/decision_gateway).

Run: uv run gateway-svc   (port 8003)
"""

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel

from monitoring.metrics import measure

from .. import settings
from ..gateway import Gateway, Provider
from ..openrouter import provider as openrouter
from ..qwen.card import CardWatch
from ..qwen.cache_metrics import measure_qwen_cache
from . import token_count

gateway = Gateway([
    Provider("qwen", f"{settings.QWEN_URL}/v1/chat/completions", settings.QWEN_MODEL_NAME,
             health_url=f"{settings.QWEN_URL}/health", complete=token_count.add_reasoning,
             problem=CardWatch().problem if settings.QWEN_GPU_LAYERS != "0" else None),
    Provider(openrouter.NAME, openrouter.CHAT_URL, openrouter.MODEL, openrouter.HEADERS),
])

app = FastAPI(title="LLM Gateway", lifespan=gateway.lifespan)
measure(app)
measure_qwen_cache()


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    """The X-LLM-Provider header names the one provider to use, for a step with its own model."""
    return await gateway.call(await request.json(), only=request.headers.get("x-llm-provider"))


class PartIn(BaseModel):
    messages: list[dict]
    part: str


@app.post("/v1/tokens/part")
async def tokens_of_part(body: PartIn) -> dict[str, int]:
    """How many tokens of these messages belong to one part of their text, for Qwen."""
    if not body.part:
        return {"tokens": 0}
    try:
        return {"tokens": await token_count.of_part(gateway.client, body.messages, body.part)}
    except httpx.HTTPError as e:
        raise HTTPException(503, f"Qwen can't count now: {type(e).__name__}") from e
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/health")
async def health() -> dict:
    return gateway.health()


def run() -> None:
    import uvicorn

    uvicorn.run("models.llm_gateway.app:app", host="127.0.0.1", port=settings.GATEWAY_PORT)
