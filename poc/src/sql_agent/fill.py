"""Put the names, numbers and years of a new question into the queries of an earlier one.

Only for a question that asks the same (reuse.py). Code does it, not a model, and only if everything
fits: the new question has the same kinds of names, as many years and numbers, and the same months
and number words. Each one must have exactly one place in the queries. Otherwise the result is None,
and the model edits the queries itself.
"""

import re
from collections.abc import Callable

import sqlglot
from sqlglot import exp

from .schemas import Example, ExampleQuery

DIALECT = "postgres"
LABEL = re.compile(r"\[([a-z]+)\]")
DATE = re.compile(r"((?:19|20)\d\d)(-\d\d(?:-\d\d)?(?:[ T][\d:.+]+)?)?")
YEARS = range(1900, 2100)
# Words that change the period or the amount, but are not hidden in a stored question.
FIXED_WORDS = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december"
    r"|monday|tuesday|wednesday|thursday|friday|saturday|sunday|q[1-4]|quarters?|halves|half|weeks?|months?"
    r"|today|yesterday|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|fifty|hundred"
    r"|first|second|third|fourth)\b", re.IGNORECASE)


def fixed_words(question: str) -> list[str]:
    return sorted(w.lower() for w in FIXED_WORDS.findall(question))


def fill_in(
    example: Example, question: str, customer: tuple[str, str] | None,
) -> list[ExampleQuery] | None:
    """The queries with the values of the new question.

    customer: (customer_id, company name) of the one customer that the question names, as the user's
    own rows show it; None if there is none or it isn't visible."""
    names = {n.kind: n.value for n in example.names}
    wanted = LABEL.findall(example.question)
    kinds = [k for k in wanted if k not in ("year", "number")]
    if (len(names) != len(example.names) or sorted(kinds) != sorted(names)  # one of each kind, and the same
            or len(example.years) != wanted.count("year") or len(example.numbers) != wanted.count("number")
            or len(example.new_years) != len(example.years) or len(example.new_numbers) != len(example.numbers)
            or fixed_words(example.question) != fixed_words(question)
            or ("customer" in names and customer is None)):
        return None
    year_of = _years(example.years, example.new_years)
    numbers = dict(zip(example.numbers, example.new_numbers))
    if year_of is None or len(numbers) != len(example.numbers):  # two equal or two hidden ones
        return None

    used: list[str] = []
    filled: list[ExampleQuery] = []
    for query in example.queries:
        tree = sqlglot.parse_one(query.sql, read=DIALECT)
        for literal in list(tree.find_all(exp.Literal)):
            if literal.is_string:
                new = _text(literal, names, customer, numbers, year_of, used)
            elif literal.this.isdigit() and int(literal.this) in YEARS:
                year = year_of(int(literal.this))
                used.append("year")
                new = None if year is None else exp.Literal.number(year)
            elif literal.this in numbers:
                used.append(f"number {literal.this}")
                new = exp.Literal.number(numbers[literal.this])
            else:
                continue
            if new is None:
                return None
            literal.replace(new)
        filled.append(ExampleQuery(purpose=_purpose(query.purpose, example, names), sql=tree.sql(dialect=DIALECT)))

    # A value without a place means the queries hold it in a way that code can't see.
    places = [k for k in names if not (k == "customer" and example.by_customer)]
    if any(k not in used for k in places) or (example.years and "year" not in used):
        return None
    if any(used.count(f"number {n}") != 1 for n in numbers):
        return None
    return filled


def _purpose(text: str, example: Example, names: dict[str, str]) -> str:
    """Only shown to staff. Left out if it isn't clear what belongs in it."""
    values = dict(names)
    if len(example.new_years) == 1:
        values["year"] = str(example.new_years[0])
    if len(example.new_numbers) == 1:
        values["number"] = example.new_numbers[0]
    if not set(LABEL.findall(text)) <= set(values):
        return ""
    return LABEL.sub(lambda m: values[m[1]], text)


def _years(old: list[int], new: list[int]) -> Callable[[int], int | None] | None:
    """How a year of the queries changes. One year moves its neighbours too: 2021 is often written
    as "before 2022-01-01". Without a year in the question, a fixed one could be out of date."""
    if len(old) == 1:
        return lambda year: year + new[0] - old[0] if abs(year - old[0]) <= 1 else None
    if len(set(old)) != len(old):
        return None
    if [a < b for a, b in zip(old, old[1:])] != [a < b for a, b in zip(new, new[1:])]:
        return None  # a period would be backwards
    return dict(zip(old, new)).get


def _text(
    literal: exp.Literal, names: dict[str, str], customer: tuple[str, str] | None,
    numbers: dict[str, str], year_of: Callable[[int], int | None], used: list[str],
) -> exp.Literal | None:
    text = literal.this
    if date := DATE.fullmatch(text):
        year = year_of(int(date[1]))
        used.append("year")
        return None if year is None else exp.Literal.string(f"{year}{date[2] or ''}")
    labels = LABEL.findall(text)
    if not labels:
        return literal.copy()
    if text == "[number]":  # an ID
        if "" not in numbers:
            return None
        used.append("number ")
        return exp.Literal.number(numbers[""])
    kind = labels[0]
    if len(labels) > 1 or kind not in names:
        return None
    used.append(kind)
    return exp.Literal.string(text.replace(f"[{kind}]", _name(literal, kind, names[kind], customer)))


def _name(literal: exp.Literal, kind: str, value: str, customer: tuple[str, str] | None) -> str:
    """The part of the name that the column holds."""
    comparison = literal.find_ancestor(exp.Predicate)
    columns = {c.name for c in comparison.find_all(exp.Column)} if comparison else set()
    if kind == "customer" and customer:
        return customer[0] if "customer_id" in columns else customer[1]
    if kind == "person" and columns == {"last_name"}:
        return value.split()[-1]
    if kind == "person" and columns == {"first_name"}:
        return value.split()[0]
    return value
