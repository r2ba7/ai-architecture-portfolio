"""LLM Gateway: the single entry point to the LLMs.

POST /v1/chat/completions (OpenAI-compatible, so LangChain / LangGraph can use it as a
normal ChatOpenAI endpoint, streaming included):  Qwen (llama-server) -> OpenRouter

Decision models have their own gateway (models/decision_gateway).

Run: uv run gateway-svc   (port 8003)
"""

from fastapi import FastAPI, Request, Response

from .. import settings
from ..gateway import Gateway, Provider
from ..openrouter import provider as openrouter

gateway = Gateway([
    Provider("qwen", f"{settings.QWEN_URL}/v1/chat/completions", settings.QWEN_MODEL_NAME,
             health_url=f"{settings.QWEN_URL}/health"),
    Provider(openrouter.NAME, openrouter.CHAT_URL, openrouter.MODEL, openrouter.HEADERS),
])

app = FastAPI(title="LLM Gateway", lifespan=gateway.lifespan)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    return await gateway.call(await request.json())


@app.get("/health")
async def health() -> dict:
    return gateway.health()


def run() -> None:
    import uvicorn

    uvicorn.run("models.llm_gateway.app:app", host="127.0.0.1", port=settings.GATEWAY_PORT)
