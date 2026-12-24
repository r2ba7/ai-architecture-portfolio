"""The names in the sales database: what is a name in a question?

For the router, find() says what the names in a question are ("Mayumi's" is a supplier), because a
model can't know our customers and products.

Before a question or query is stored, names, codes and numbers are taken out of it.

"How many orders did Wolski Zajazd place in 2016?" becomes "How many orders did [customer] place in
[year]?". The names come from the sales database (customers, people, suppliers, products, places),
through the SQL agent. Words of the question that its queries searched for are names as well, so a
short or misspelled one goes too. Other names, like a program in a question about a policy, stay:
without them the question means nothing.
"""

import asyncio
import difflib
import logging
import re
import time
import unicodedata
from datetime import date

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from sql_agent.schemas import FoundName

from . import settings
from .clients import ServiceError, Services

log = logging.getLogger("chat")

NUMBER = re.compile(r"(?<![\w\[])\d[\d,.:/-]*\b")
YEAR = re.compile(r"(19|20)\d\d")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
WORD = re.compile(r"[^\W\d_]{3,}")
CODE = re.compile(r"[A-Z]{5}")
# What the router may be told. Places and categories are also everyday words. A customer only hears
# about what they can see: the way a question is handled must not show who our customers are.
FOR_STAFF = frozenset({"customer", "person", "supplier", "shipper", "product"})
FOR_CUSTOMERS = frozenset({"shipper", "product"})
# Text values that name nothing: dates, and the units and formats of date functions (sqlglot turns
# 'YYYY-MM' into '%Y-%m').
HARMLESS = re.compile(
    r"(19|20)\d\d(-\d\d(-\d\d)?)?([ T][\d:.+]+)?|(%-?[A-Za-z]|[:/. -])+"
    r"|(?i:day|week|month|quarter|year|dow|doy)s?|%?")
SIMILAR_SPELLING = 0.8
RETRY_S = 60  # after a failed refresh of the names; the last list stays in use


def fold(text: str) -> str:
    """Lower case, without accents, and as long as before: "Côte" finds "cote"."""
    plain = (unicodedata.normalize("NFD", c)[0] for c in text.replace("’", "'"))
    return "".join(c.lower() if len(c.lower()) == 1 else c for c in plain)


class Names:
    def __init__(self, names: dict[str, list[str]]) -> None:
        # As the database spells them.
        self._written = {fold(" ".join(n.split())): " ".join(n.split()) for all_of in names.values() for n in all_of}
        self._kinds = {fold(" ".join(n.split())): kind for kind, all_of in names.items() for n in all_of}
        # The longest first, so a full name goes as a whole.
        options = "|".join(
            re.escape(n).replace(r"\ ", r"\s+") for n in sorted(self._kinds, key=len, reverse=True))
        self._known = re.compile(rf"(?<!\w)(?:{options})(?!\w)") if options else None
        self._codes = {fold(n) for n in names.get("customer", []) if CODE.fullmatch(n)}

    def _names(self, text: str) -> list[tuple[re.Match, str]]:
        """(match, name) for every name in the text. Some are also words: the code QUICK, the customer
        IT, the employee King. Those count only as written in the database: in capitals, or with a
        capital first letter for a person."""
        found = []
        for match in self._known.finditer(fold(text)) if self._known else ():
            name, written = " ".join(match[0].split()), " ".join(text[match.start():match.end()].split())
            in_capitals = name in self._codes or self._written[name].isupper()
            if (in_capitals and written != self._written[name]) or (
                    self._kinds[name] == "person" and not written[0].isupper()):
                continue
            found.append((match, name))
        return found

    def find(self, text: str, kinds: frozenset[str]) -> dict[str, str]:
        """The names of these kinds in the text, as written there, and what each one is."""
        return {" ".join(text[m.start():m.end()].split()): self._kinds[name]
                for m, name in self._names(text) if self._kinds[name] in kinds}

    def values(self, text: str) -> list[FoundName]:
        """Every name that hide() takes out, in the spelling of the database."""
        return [FoundName(kind=self._kinds[n], value=self._written[n]) for _, n in self._names(text)]

    def hide(self, text: str) -> str:
        """Replace known names, mail addresses and numbers."""
        text = EMAIL.sub("[email]", text)
        if self._known:
            parts, end = [], 0
            for found, name in self._names(text):
                parts += [text[end:found.start()], f"[{self._kinds[name]}]"]
                end = found.end()
            text = "".join(parts) + text[end:]
        return NUMBER.sub(lambda m: "[year]" if YEAR.fullmatch(m[0]) else "[number]", text)

    def hide_in_query(self, query: str) -> tuple[str, set[str]] | None:
        """The query without the values its user asked about, and the words of those values. Dates and
        limits stay. None if it can't be read or still holds a name."""
        try:
            tree = sqlglot.parse_one(query, read="postgres")
        except (SqlglotError, RecursionError):
            return None
        words: set[str] = set()
        for literal in list(tree.find_all(exp.Literal)):
            if literal.is_string:
                if HARMLESS.fullmatch(literal.this) or literal.find_ancestor(exp.Interval):
                    continue
                words |= {fold(w) for w in WORD.findall(literal.this)}
                hidden = self.hide(literal.this.strip("%").strip())
                label = hidden if re.fullmatch(r"\[[a-z]+\]", hidden) else "[value]"
                around = "%" if "%" in literal.this else ""
                literal.replace(exp.Literal.string(f"{around}{label}{around}"))
            elif _compared_with_id(literal):
                literal.replace(exp.Literal.string("[number]"))
        hidden_query = tree.sql(dialect="postgres", comments=False)
        # A name can also be in a column alias, like wolza_orders.
        if self._codes & set(re.findall(r"[a-z]+", fold(hidden_query))):
            return None
        return hidden_query, words

    def hide_words(self, text: str, words: set[str]) -> str:
        """Replace words that a query searched for, also misspelled ones."""

        def replace(found: re.Match[str]) -> str:
            word = fold(found[0])
            inside_label = found.start() > 0 and text[found.start() - 1] == "["
            near = word in words or (len(word) >= 5 and difflib.get_close_matches(
                word, words, n=1, cutoff=SIMILAR_SPELLING))
            return "[value]" if near and not inside_label else found[0]

        return WORD.sub(replace, text)


def _compared_with_id(literal: exp.Literal) -> bool:
    comparison = literal.find_ancestor(exp.Predicate)
    return comparison is not None and any(
        c.name.endswith("_id") for c in comparison.find_all(exp.Column))


def years_and_numbers(text: str) -> tuple[list[int], list[str]]:
    """What hide() replaces by [year] and [number], in order."""
    found = NUMBER.findall(EMAIL.sub("", text))
    return ([int(n) for n in found if YEAR.fullmatch(n)],
            [n.replace(",", "") for n in found if not YEAR.fullmatch(n)])


class NameList:
    """The names, fetched once in a while: new customers and products come rarely."""

    def __init__(self, services: Services) -> None:
        self._services = services
        self._names: Names | None = None
        self._today: date | None = None
        self._until = 0.0
        self._lock = asyncio.Lock()

    async def get(self) -> Names:
        """If the SQL agent can't be reached, the last list stays in use, so document questions still
        work. Raises ServiceError only if there is no list yet."""
        async with self._lock:
            if self._names is None or time.monotonic() > self._until:
                try:
                    names, self._today = await self._services.names_and_today()
                    self._names = Names(names)
                    self._until = time.monotonic() + settings.NAMES_REFRESH_S
                except ServiceError as e:
                    if self._names is None:
                        raise
                    log.warning("The names could not be refreshed, the last list stays in use: %r", e)
                    self._until = time.monotonic() + RETRY_S
            return self._names

    async def today(self) -> date:
        """The date that counts as today, the same one as the SQL agent's."""
        await self.get()
        return self._today
