"""The routing question: which part of the system should answer a user's message?

Asked through the Decision Gateway's POST /v1/decisions, so the local model and the
OpenRouter fallback get exactly the same wording.

The option names matter: the models read them, not only the descriptions. With the bare
names "documents" / "orders" / "other", OpenDecider-nano got 24 of 34 test messages right;
with these descriptive names, 34 of 34. Short descriptions work best for it: with a complete
overview of every document and table, it dropped from 232 to 181 of 271 questions.
(scripts/test_guard_and_router.py)
"""

from typing import Any, Literal

Route = Literal["documents", "orders", "other"]

# option name shown to the model -> (our route, description shown to the model)
OPTIONS: dict[str, tuple[Route, str]] = {
    "company policy or rules": (
        "documents",
        "what is allowed, required or promised: HR, leave, devices, data handling, returns, shop terms",
    ),
    "sales records lookup": (
        "orders",
        "facts about specific orders, customers, products, stock, revenue or staff sales",
    ),
    "general chat": (
        "other",
        "greetings, small talk, trivia, translation, coding, anything not about this company",
    ),
}


def route_request(message: str) -> dict[str, Any]:
    """Body for POST /v1/decisions."""
    question = {
        "type": "choice",
        "instructions": "Which topic does this message belong to?",
        "criteria": {name: description for name, (_, description) in OPTIONS.items()},
    }
    return {"state": message, "questions": {"route": question}}


def read_route(response: dict[str, Any]) -> tuple[Route, float]:
    """(route, its probability) from the /v1/decisions response."""
    answer = response["answers"]["route"]
    choice = answer["choice"]
    probability = (answer.get("probabilities") or {}).get(choice, answer.get("confidence", 0.0))
    return OPTIONS[choice][0], float(probability)
