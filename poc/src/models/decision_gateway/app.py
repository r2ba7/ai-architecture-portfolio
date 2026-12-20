"""Decision Gateway: the single entry point to the decision models.

POST /v1/decisions (typed questions, e.g. "is this question about other customers?"):
Decision Service (OpenDecider-nano) -> Jev on OpenRouter

Separate from the LLM Gateway, so each can be deployed, scaled and fail on its own.

Run: uv run decision-gateway-svc   (port 8009)
"""

from typing import Any

from fastapi import FastAPI, Response
from pydantic import BaseModel, Field

from .. import settings
from ..gateway import Gateway, Provider
from ..openrouter import provider as openrouter

gateway = Gateway([
    Provider("decision", f"{settings.DECISION_URL}/decide", settings.DECISION_MODEL_ID,
             health_url=f"{settings.DECISION_URL}/health"),
    Provider(openrouter.NAME, openrouter.DECISION_URL, openrouter.DECISION_MODEL, openrouter.HEADERS),
])

app = FastAPI(title="Decision Gateway", lifespan=gateway.lifespan)


class DecisionsRequest(BaseModel):
    state: str | dict | list  # what to decide about, e.g. the user's message
    # name -> {"type": "choice" | "score" | "noul", "instructions": ..., "criteria": ...}
    questions: dict[str, dict[str, Any]] = Field(min_length=1, max_length=20)


@app.post("/v1/decisions")
async def decisions(body: DecisionsRequest) -> Response:
    return await gateway.call(body.model_dump())


@app.get("/health")
async def health() -> dict:
    return gateway.health()


def run() -> None:
    import uvicorn

    uvicorn.run(
        "models.decision_gateway.app:app", host="127.0.0.1", port=settings.DECISION_GATEWAY_PORT
    )
