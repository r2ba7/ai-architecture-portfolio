"""The scope question: does a customer's question need data of other customers?

Asked through the Decision Gateway's POST /v1/decisions, like the route (see routes.py). Only
wording depends on it: PostgreSQL hides other customers' rows whatever the answer is.

The options matter: with two of them ("own data or product catalog" / "other customers"),
OpenDecider-nano said "own" to nearly everything and got 31 of 58 questions right. With these
four topics it got 53, and was sure of none of the wrong ones (scripts/test_scope.py).
"""

from typing import Any

# option name shown to the model -> (about other customers?, description shown to the model)
OPTIONS: dict[str, tuple[bool, str]] = {
    "my own account": (False, "the person's own orders, spending, shipments or details"),
    "another company": (True, "the orders or details of a named company or person"),
    "statistics over all customers": (
        True,
        "rankings, best customers, number of customers, total company revenue, most popular product",
    ),
    "product catalog": (False, "prices, stock, categories, suppliers and shippers"),
}


def scope_request(question: str) -> dict[str, Any]:
    """Body for POST /v1/decisions."""
    return {
        "state": question,
        "questions": {"scope": {
            "type": "choice",
            "instructions": "Which topic does this message belong to?",
            "criteria": {name: description for name, (_, description) in OPTIONS.items()},
        }},
    }


def read_scope(response: dict[str, Any]) -> tuple[bool, float]:
    """(about other customers, probability of that answer) from the /v1/decisions response."""
    answer = response["answers"]["scope"]
    probabilities = answer.get("probabilities")
    if not probabilities:  # a provider that only names its choice
        return OPTIONS[answer["choice"]][0], float(answer.get("confidence", 0.0))
    others = sum(p for name, p in probabilities.items() if OPTIONS[name][0])
    return others >= 0.5, max(others, 1 - others)
