"""The handshake: the assistant asked the user for something, and the user replies.

When the assistant asks back, it stores the unfinished request and what it asked for: a product,
order, customer, supplier, shipper, employee or date. On the next message, the code looks first:
if the message is a short reply that names a thing of that kind ("Chai", "QUICK", "10248",
"I mean Ikura."), the reply is filled into the unfinished request without any model call:
"Is this item in stock? (product: Chai)". Anything else ("never mind, show me Tofu", "the drinks
one") goes to the model with the unfinished request and the question in front of it.

A reply is short if, without the names and numbers it gives, at most MAX_OTHER_WORDS words are
left and it asks nothing ("I mean", "it's", "the one called").
"""

import re

from .memory import Asked
from .names import FOR_CUSTOMERS, FOR_STAFF, Names

MAX_OTHER_WORDS = 3
ORDER_NUMBER = re.compile(r"(?<!\d)\d{5}(?!\d)")
WORD = re.compile(r"[^\W\d_]+")
# What each kind of question is answered with, as the names list calls it.
NAME_KINDS = {"product": {"product"}, "customer": {"customer"}, "supplier": {"supplier"},
              "shipper": {"shipper"}, "employee": {"person"}}


def fill_reply(message: str, asked: list[Asked], names: Names, role: str) -> str | None:
    """The unfinished request with the reply filled in, or None if the message isn't such a reply."""
    if "?" in message:
        return None
    for open_question in asked:
        values = _values(message, open_question.asks_for, names, role)
        if not values:
            continue
        rest = message
        for value in values:
            rest = rest.replace(value, " ")
        if len([w for w in WORD.findall(rest) if w.lower() not in ("and", "or")]) > MAX_OTHER_WORDS:
            return None
        return f"{open_question.query} ({open_question.asks_for}: {', '.join(values)})"
    return None


def _values(message: str, asks_for: str, names: Names, role: str) -> list[str]:
    """The things of that kind in the message, as written there."""
    if asks_for == "order":
        return ORDER_NUMBER.findall(message)
    kinds = NAME_KINDS.get(asks_for)
    if not kinds:  # a date, or anything else: the model reads it
        return []
    allowed = kinds & (FOR_CUSTOMERS if role == "customer" else FOR_STAFF)
    return list(names.find(message, frozenset(allowed)))
